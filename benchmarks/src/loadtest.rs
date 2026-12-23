// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Runs many queries at once and reports how long each took under load.

use datafusion::error::{DataFusionError, Result};
use futures::FutureExt;
use rand::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::time::Instant;

/// How the requests of a load test arrive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Arrival {
    /// Each client sends its next request as soon as the previous one is done.
    BackToBack,
    /// Requests are due at a fixed rate per second, however long they take. A
    /// request that has to wait for a free client is timed from when it was
    /// due, so a cluster that can't keep up shows growing latencies.
    Rate(f64),
}

/// One request of a load test. Times are in seconds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Request {
    pub query: usize,
    pub client: usize,
    /// When the request was due, from the start of the test.
    pub due: f64,
    /// How long it waited for a free client.
    pub waited: f64,
    /// From when it was due to its last row or its failure.
    pub latency: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Latencies in seconds of the requests that succeeded, or `None` if none did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Latency {
    pub requests: usize,
    pub failed: usize,
    pub mean: Option<f64>,
    pub p50: Option<f64>,
    pub p95: Option<f64>,
    pub p99: Option<f64>,
    pub max: Option<f64>,
}

impl Latency {
    fn of<'a>(requests: impl Iterator<Item = &'a Request>) -> Self {
        let (mut count, mut failed, mut times) = (0, 0, vec![]);
        for request in requests {
            count += 1;
            match request.error {
                Some(_) => failed += 1,
                None => times.push(request.latency),
            }
        }
        times.sort_unstable_by(f64::total_cmp);
        // The smallest time that at least `percent` of the requests are within.
        let percentile = |percent: usize| {
            let rank = (times.len() * percent).div_ceil(100).max(1);
            times.get(rank - 1).copied()
        };
        Self {
            requests: count,
            failed,
            mean: (!times.is_empty())
                .then(|| times.iter().sum::<f64>() / times.len() as f64),
            p50: percentile(50),
            p95: percentile(95),
            p99: percentile(99),
            max: percentile(100),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct LoadTestReport {
    pub datafusion_version: String,
    pub arguments: Vec<String>,
    pub clients: usize,
    /// Requests per second that were asked for, if the test had a fixed rate.
    pub target_rate: Option<f64>,
    /// Seconds from the start to the end of the last request.
    pub elapsed: f64,
    /// Requests that succeeded per second.
    pub throughput: f64,
    pub overall: Latency,
    pub by_query: BTreeMap<usize, Latency>,
    pub requests: Vec<Request>,
}

/// Picks `count` queries from `queries` at random. The same seed gives the same
/// sequence, so two builds can be given the same load.
pub fn pick_queries(queries: &[usize], count: usize, seed: u64) -> Result<Vec<usize>> {
    if queries.is_empty() {
        return Err(DataFusionError::Configuration(
            "the load test needs at least one query".to_owned(),
        ));
    }
    let mut rng = StdRng::seed_from_u64(seed);
    Ok((0..count)
        .map(|_| queries[rng.random_range(0..queries.len())])
        .collect())
}

/// Runs `queries` in order on `clients` clients. `run` executes one query on
/// one client, and `done` gets its result once its time is taken. A query that
/// fails or panics is recorded and does not stop the test.
pub async fn run_load<F, Fut, T>(
    queries: Vec<usize>,
    clients: usize,
    arrival: Arrival,
    run: F,
    done: impl Fn(T) + Clone + Send + 'static,
) -> Result<LoadTestReport>
where
    F: Fn(usize, usize) -> Fut + Clone + Send + 'static,
    Fut: Future<Output = Result<T>> + Send,
    T: Send,
{
    if clients == 0 {
        return Err(DataFusionError::Configuration(
            "the load test needs at least one client".to_owned(),
        ));
    }
    if let Arrival::Rate(rate) = arrival
        && !(rate.is_finite() && rate > 0.0)
    {
        return Err(DataFusionError::Configuration(format!(
            "the request rate must be above zero, got {rate}"
        )));
    }

    let queries = Arc::new(queries);
    let next = Arc::new(AtomicUsize::new(0));
    let start = Instant::now();
    let workers: Vec<_> = (0..clients)
        .map(|client| {
            let (queries, next) = (Arc::clone(&queries), Arc::clone(&next));
            let (run, done) = (run.clone(), done.clone());
            tokio::spawn(async move {
                let mut requests = vec![];
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&query) = queries.get(index) else {
                        return requests;
                    };
                    let due = match arrival {
                        Arrival::BackToBack => Instant::now(),
                        Arrival::Rate(rate) => {
                            start + Duration::from_secs_f64(index as f64 / rate)
                        }
                    };
                    tokio::time::sleep_until(due).await;
                    let waited = due.elapsed().as_secs_f64();
                    let result = AssertUnwindSafe(run(client, query)).catch_unwind();
                    let result = result.await;
                    let latency = due.elapsed().as_secs_f64();
                    let error = match result {
                        Ok(Ok(result)) => {
                            done(result);
                            None
                        }
                        Ok(Err(e)) => Some(e.to_string()),
                        Err(_) => Some("the client panicked".to_owned()),
                    };
                    if let Some(error) = &error {
                        eprintln!("Client {client} query {query} failed: {error}");
                    }
                    requests.push(Request {
                        query,
                        client,
                        due: (due - start).as_secs_f64(),
                        waited,
                        latency,
                        error,
                    });
                }
            })
        })
        .collect();

    let mut requests = vec![];
    for worker in workers {
        requests.extend(
            worker
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))?,
        );
    }
    let elapsed = start.elapsed().as_secs_f64();
    requests.sort_by(|a, b| a.due.total_cmp(&b.due));

    let overall = Latency::of(requests.iter());
    let mut by_query = BTreeMap::new();
    for &query in queries.iter() {
        by_query
            .entry(query)
            .or_insert_with(|| Latency::of(requests.iter().filter(|r| r.query == query)));
    }
    Ok(LoadTestReport {
        datafusion_version: datafusion::DATAFUSION_VERSION.to_owned(),
        arguments: std::env::args().skip(1).collect(),
        clients,
        target_rate: match arrival {
            Arrival::BackToBack => None,
            Arrival::Rate(rate) => Some(rate),
        },
        elapsed,
        throughput: (overall.requests - overall.failed) as f64 / elapsed,
        overall,
        by_query,
        requests,
    })
}

impl LoadTestReport {
    pub fn print(&self) {
        println!(
            "{:>7} {:>8} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9}",
            "query",
            "requests",
            "failed",
            "mean(s)",
            "p50(s)",
            "p95(s)",
            "p99(s)",
            "max(s)"
        );
        let row = |name: &str, l: &Latency| {
            let [mean, p50, p95, p99, max] = [l.mean, l.p50, l.p95, l.p99, l.max]
                .map(|time| time.map_or("-".to_owned(), |t| format!("{t:.3}")));
            println!(
                "{name:>7} {:>8} {:>6} {mean:>9} {p50:>9} {p95:>9} {p99:>9} {max:>9}",
                l.requests, l.failed
            );
        };
        for (query, latency) in &self.by_query {
            row(&format!("q{query}"), latency);
        }
        row("all", &self.overall);
        println!(
            "{} clients, {:.1} s, {:.2} queries/s",
            self.clients, self.elapsed, self.throughput
        );
    }

    /// Writes the report, with every request, to `<dir>/loadtest-<time>.json`.
    pub fn write_json(&self, dir: &Path) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .expect("current time is later than UNIX_EPOCH")
            .as_secs();
        let path = dir.join(format!("loadtest-{now}.json"));
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        std::fs::write(&path, json)?;
        println!("Report written to {}", path.display());
        Ok(())
    }

    /// An error if any request failed, so that the process exits with one.
    pub fn check(&self) -> Result<()> {
        match self.overall.failed {
            0 => Ok(()),
            failed => Err(DataFusionError::Execution(format!(
                "{failed} of {} requests failed",
                self.overall.requests
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(latency: f64, error: Option<&str>) -> Request {
        Request {
            query: 1,
            client: 0,
            due: 0.0,
            waited: 0.0,
            latency,
            error: error.map(str::to_owned),
        }
    }

    #[test]
    fn latency_leaves_failures_out_of_the_percentiles() {
        let mut requests: Vec<_> =
            (1..=100).map(|i| request(f64::from(i), None)).collect();
        requests.push(request(1000.0, Some("boom")));
        let latency = Latency::of(requests.iter());
        assert_eq!(
            latency,
            Latency {
                requests: 101,
                failed: 1,
                mean: Some(50.5),
                p50: Some(50.0),
                p95: Some(95.0),
                p99: Some(99.0),
                max: Some(100.0),
            }
        );
    }

    #[test]
    fn a_query_that_always_failed_has_no_latency() {
        let latency = Latency::of([request(1.0, Some("boom"))].iter());
        assert_eq!((latency.failed, latency.mean, latency.max), (1, None, None));
    }

    #[test]
    fn the_same_seed_picks_the_same_queries() {
        let pick = |seed| pick_queries(&[1, 6, 14], 50, seed).unwrap();
        assert_eq!(pick(7), pick(7));
        assert_ne!(pick(7), pick(8));
        assert!(pick_queries(&[], 1, 0).is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn every_request_runs_and_failures_are_reported() {
        let queries = vec![1, 2, 1, 2, 1, 2, 1];
        let run = |_, query| async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            match query {
                2 => Err(DataFusionError::Execution("boom".to_owned())),
                _ => Ok(()),
            }
        };
        let report = run_load(queries, 3, Arrival::BackToBack, run, |_| {})
            .await
            .unwrap();
        assert_eq!((report.overall.requests, report.overall.failed), (7, 3));
        assert_eq!(report.by_query[&2].failed, 3);
        assert!(report.check().is_err());
        assert_eq!(report.elapsed.round(), 3.0);
    }

    /// One client, a request due every second, and two seconds per request:
    /// each request waits one second longer than the one before.
    #[tokio::test(start_paused = true)]
    async fn a_fixed_rate_counts_the_wait_for_a_client() {
        let run = |_, _| async {
            tokio::time::sleep(Duration::from_secs(2)).await;
            Ok(())
        };
        let report = run_load(vec![1; 4], 1, Arrival::Rate(1.0), run, |_| {})
            .await
            .unwrap();
        let latencies: Vec<f64> =
            report.requests.iter().map(|r| r.latency.round()).collect();
        assert_eq!(latencies, [2.0, 3.0, 4.0, 5.0]);
        assert_eq!(report.requests[3].waited.round(), 3.0);
        assert!(report.check().is_ok());
    }

    #[tokio::test]
    async fn a_panic_is_a_failed_request() {
        let run = |_, query| async move {
            assert_ne!(query, 2, "boom");
            Ok(())
        };
        let report = run_load(vec![1, 2, 1], 1, Arrival::BackToBack, run, |_| {})
            .await
            .unwrap();
        assert_eq!((report.overall.requests, report.overall.failed), (3, 1));
    }

    #[tokio::test]
    async fn latency_leaves_out_what_happens_to_the_result() {
        let slow = |_| std::thread::sleep(Duration::from_millis(200));
        let run = |_, _| async { Ok(()) };
        let report = run_load(vec![1], 1, Arrival::BackToBack, run, slow)
            .await
            .unwrap();
        assert!(report.overall.max < Some(0.2));
        assert!(report.elapsed >= 0.2);
    }

    #[tokio::test]
    async fn a_rate_of_zero_is_an_error() {
        let run = |_, _| async { Ok(()) };
        let result = run_load(vec![1], 1, Arrival::Rate(0.0), run, |_| {});
        assert!(result.await.is_err());
    }
}
