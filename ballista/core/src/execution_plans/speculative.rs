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

//! Races a query's distributed job against a run of the whole query as one task
//! on a single executor.
//!
//! Both sides are ordinary jobs, linked by a race id. The single-executor job
//! is submitted first and has `ballista.execution.speculative.delay_ms` to
//! itself. A side wins once its first batch, or the end of its results, has
//! reached the client; the other side's job is then cancelled.

use super::distributed_query::JobClient;
use crate::JobId;
use crate::config::{
    BALLISTA_EXECUTION_MODE, BALLISTA_SPECULATIVE_RACE_ID,
    BALLISTA_SPECULATIVE_SINGLE_TASK, BallistaConfig, ExecutionMode,
};
use crate::serde::protobuf::{ExecuteQueryParams, KeyValuePair};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::metrics::{
    ExecutionPlanMetricsSet, MetricBuilder, MetricValue,
};
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt};
use log::info;
use parking_lot::Mutex;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

type Results = BoxStream<'static, Result<RecordBatch>>;
type JobIdHandle = Arc<Mutex<Option<JobId>>>;

/// The side of a race that produced the results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Winner {
    SingleExecutor,
    Distributed,
}

/// Whether `plan` can run twice: it only reads. Extension nodes are refused
/// because they may write.
pub(super) fn can_race(plan: &LogicalPlan) -> Result<bool> {
    let mut only_reads = true;
    plan.apply_with_subqueries(|node| {
        Ok(match node {
            LogicalPlan::Dml(_)
            | LogicalPlan::Ddl(_)
            | LogicalPlan::Copy(_)
            | LogicalPlan::Extension(_)
            | LogicalPlan::Explain(_)
            | LogicalPlan::Analyze(_)
            | LogicalPlan::Statement(_) => {
                only_reads = false;
                TreeNodeRecursion::Stop
            }
            _ => TreeNodeRecursion::Continue,
        })
    })?;
    Ok(only_reads)
}

/// Runs `query` as a race and returns the winner's results, with the winner's
/// job id in `job_id`.
pub(super) fn execute(
    client: JobClient,
    query: ExecuteQueryParams,
    config: &BallistaConfig,
    job_id: JobIdHandle,
) -> impl Future<Output = Result<Results>> + Send + 'static {
    let delay = config.speculative_delay();
    let timeout = config.speculative_timeout();
    let vcores = config.speculative_vcores();
    async move {
        let race_id = uuid::Uuid::now_v7().to_string();
        let distributed_query = with_settings(
            query.clone(),
            &[
                (BALLISTA_SPECULATIVE_RACE_ID, &race_id),
                (BALLISTA_SPECULATIVE_SINGLE_TASK, "false"),
            ],
        );
        let single_query = with_settings(
            query,
            &[
                (BALLISTA_SPECULATIVE_RACE_ID, &race_id),
                (BALLISTA_SPECULATIVE_SINGLE_TASK, "true"),
                (BALLISTA_EXECUTION_MODE, &ExecutionMode::Staged.to_string()),
                (
                    "datafusion.execution.target_partitions",
                    &vcores.to_string(),
                ),
            ],
        );

        let metrics = Arc::clone(&client.metrics);
        let partition = client.partition;
        let single_id = JobIdHandle::default();
        let distributed_id = JobIdHandle::default();
        // Each side records into its own set, and only the winner's is kept.
        let single_metrics = Arc::new(ExecutionPlanMetricsSet::new());
        let distributed_metrics = Arc::new(ExecutionPlanMetricsSet::new());
        let single_client = client.clone().with_metrics(Arc::clone(&single_metrics));
        let distributed_client = client.with_metrics(Arc::clone(&distributed_metrics));
        let start = Instant::now();
        let single = Side::new(
            single_client.execute(single_query, Arc::clone(&single_id)),
            Arc::clone(&single_id),
        );
        let raced = race(single, delay, timeout, || {
            Side::new(
                distributed_client
                    .execute(distributed_query, Arc::clone(&distributed_id)),
                Arc::clone(&distributed_id),
            )
        })
        .await;
        let (winner, results) = match raced {
            Ok(won) => won,
            Err(e) => {
                *job_id.lock() = distributed_id.lock().clone();
                return Err(e);
            }
        };

        let (metric, winner_id, winner_metrics) = match winner {
            Winner::SingleExecutor => {
                ("speculative_single_executor_won", single_id, single_metrics)
            }
            Winner::Distributed => (
                "speculative_distributed_won",
                distributed_id,
                distributed_metrics,
            ),
        };
        keep_winner_metrics(&metrics, &winner_metrics, start.elapsed());
        MetricBuilder::new(&metrics)
            .counter(metric, partition)
            .add(1);
        let winner_id = winner_id.lock().clone();
        info!("Speculative query {race_id} won by {winner:?}, job {winner_id:?}");
        *job_id.lock() = winner_id;
        Ok(results)
    }
}

/// Adds the winner's metrics to the query's. The query's total time covers the
/// whole race, while the winner's only starts at its own submission.
fn keep_winner_metrics(
    query: &ExecutionPlanMetricsSet,
    winner: &ExecutionPlanMetricsSet,
    elapsed: Duration,
) {
    for metric in winner.clone_inner().iter() {
        if let MetricValue::Gauge { name, gauge } = metric.value()
            && name == "total_query_time_ms"
        {
            gauge.set(elapsed.as_millis() as usize);
        }
        query.register(Arc::clone(metric));
    }
}

/// Replaces the given settings of `query`.
fn with_settings(
    mut query: ExecuteQueryParams,
    settings: &[(&str, &str)],
) -> ExecuteQueryParams {
    query
        .settings
        .retain(|kv| settings.iter().all(|(key, _)| kv.key != *key));
    query
        .settings
        .extend(settings.iter().map(|(key, value)| KeyValuePair {
            key: key.to_string(),
            value: Some(value.to_string()),
        }));
    query
}

/// One side of a race: a submitted job, up to the first batch of its results.
struct Side {
    /// `None` once the side has finished.
    first_batch: Option<BoxFuture<'static, Result<Results>>>,
    job_id: JobIdHandle,
}

impl Side {
    fn new(
        job: impl Future<Output = Result<Results>> + Send + 'static,
        job_id: JobIdHandle,
    ) -> Self {
        let first_batch = async move {
            let mut results = job.await?;
            match results.next().await {
                Some(Ok(batch)) => {
                    Ok(futures::stream::iter([Ok(batch)]).chain(results).boxed())
                }
                Some(Err(e)) => Err(e),
                None => Ok(futures::stream::empty().boxed()),
            }
        };
        Self {
            first_batch: Some(first_batch.boxed()),
            job_id,
        }
    }

    /// Waits for the side's first batch. Can be dropped and called again until
    /// it returns.
    async fn finish(&mut self) -> Result<Results> {
        let Some(first_batch) = self.first_batch.as_mut() else {
            return Err(DataFusionError::Internal(
                "a side of a speculative query was polled after it finished".to_string(),
            ));
        };
        let result = first_batch.await;
        self.first_batch = None;
        result
    }
}

impl Drop for Side {
    /// Gives up on the job. Dropping its future only cancels a job whose id has
    /// arrived, so a job still being submitted is followed until it has.
    fn drop(&mut self) {
        let Some(mut first_batch) = self.first_batch.take() else {
            return;
        };
        if self.job_id.lock().is_some() {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let job_id = Arc::clone(&self.job_id);
        runtime.spawn(async move {
            let named = async {
                while job_id.lock().is_none() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            };
            tokio::select! {
                _ = &mut first_batch => {}
                _ = named => {}
            }
        });
    }
}

/// Runs `single` alone for up to `delay`, then against the side
/// `start_distributed` submits, and returns the first to succeed. `single` is
/// dropped after `timeout`, and its failure only matters in that the
/// distributed side then starts at once.
async fn race(
    mut single: Side,
    delay: Duration,
    timeout: Duration,
    start_distributed: impl FnOnce() -> Side,
) -> Result<(Winner, Results)> {
    let deadline = tokio::time::Instant::now() + timeout;
    let head_start = tokio::time::timeout(delay.min(timeout), single.finish()).await;
    let mut single = match head_start {
        Ok(Ok(results)) => return Ok((Winner::SingleExecutor, results)),
        Ok(Err(e)) => {
            info!("Single-executor run of a speculative query ended: {e}");
            None
        }
        Err(_) => Some(single),
    };

    let mut distributed = start_distributed();
    let mut distributed_error = None;
    if let Some(side) = single.as_mut() {
        let single_result = tokio::time::timeout_at(deadline, side.finish());
        tokio::pin!(single_result);
        let single_result = tokio::select! {
            biased;
            result = &mut single_result => result,
            result = distributed.finish() => match result {
                Ok(results) => return Ok((Winner::Distributed, results)),
                Err(e) => {
                    distributed_error = Some(e);
                    single_result.await
                }
            },
        };
        match single_result {
            Ok(Ok(results)) => return Ok((Winner::SingleExecutor, results)),
            Ok(Err(e)) => info!("Single-executor run of a speculative query ended: {e}"),
            Err(_) => {
                info!("Single-executor run of a speculative query took over {timeout:?}")
            }
        }
    }
    if let Some(e) = distributed_error {
        return Err(e);
    }
    drop(single);
    let results = distributed.finish().await?;
    Ok((Winner::Distributed, results))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Int32Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::prelude::{CsvReadOptions, SessionContext};
    use std::sync::atomic::{AtomicBool, Ordering};

    const DELAY: Duration = Duration::from_millis(200);
    const TIMEOUT: Duration = Duration::from_millis(1000);

    #[test]
    fn the_query_reports_the_winners_metrics_and_the_time_of_the_whole_race() {
        let gauge = |set: &ExecutionPlanMetricsSet, name: &'static str, value| {
            MetricBuilder::new(set).gauge(name, 0).set(value)
        };
        let query = ExecutionPlanMetricsSet::new();
        let winner = ExecutionPlanMetricsSet::new();
        gauge(&winner, "job_execution_time_ms", 70);
        gauge(&winner, "total_query_time_ms", 80);
        keep_winner_metrics(&query, &winner, Duration::from_millis(280));

        let total = |name| query.clone_inner().sum_by_name(name).unwrap().as_usize();
        assert_eq!(total("job_execution_time_ms"), 70);
        assert_eq!(total("total_query_time_ms"), 280);
    }

    fn batch(value: i32) -> RecordBatch {
        let schema = Schema::new(vec![Field::new("v", DataType::Int32, false)]);
        RecordBatch::try_new(
            Arc::new(schema),
            vec![Arc::new(Int32Array::from(vec![value]))],
        )
        .unwrap()
    }

    fn named() -> JobIdHandle {
        Arc::new(Mutex::new(Some("job".to_string().into())))
    }

    /// Sets its flag when dropped, as cancelling a job would.
    struct OnDrop(Arc<AtomicBool>);

    impl Drop for OnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// A side that takes `millis` to return `value`, or an error for `None`,
    /// and a flag set once its job is dropped.
    fn side(millis: u64, value: Option<i32>) -> (Side, Arc<AtomicBool>) {
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = OnDrop(Arc::clone(&dropped));
        let job = async move {
            let _guard = guard;
            tokio::time::sleep(Duration::from_millis(millis)).await;
            match value {
                Some(value) => {
                    Ok(futures::stream::iter([Ok(batch(value)), Ok(batch(value))])
                        .boxed())
                }
                None => Err(DataFusionError::Execution(format!("failed at {millis}"))),
            }
        };
        (Side::new(job, named()), dropped)
    }

    async fn values(results: Results) -> Vec<i32> {
        results
            .map(|batch| {
                let batch = batch.unwrap();
                let column = batch.column(0).as_any().downcast_ref::<Int32Array>();
                column.unwrap().value(0)
            })
            .collect()
            .await
    }

    #[tokio::test(start_paused = true)]
    async fn a_fast_single_run_never_starts_the_distributed_job() {
        let (single, _) = side(100, Some(1));
        let (winner, results) = race(single, DELAY, TIMEOUT, || {
            panic!("the distributed job should not be submitted")
        })
        .await
        .unwrap();
        assert_eq!(winner, Winner::SingleExecutor);
        assert_eq!(values(results).await, [1, 1]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_single_run_starts_the_distributed_job_at_once() {
        let start = tokio::time::Instant::now();
        let (single, _) = side(10, None);
        let (winner, results) = race(single, DELAY, TIMEOUT, || side(50, Some(2)).0)
            .await
            .unwrap();
        assert_eq!(winner, Winner::Distributed);
        assert_eq!(values(results).await, [2, 2]);
        assert_eq!(start.elapsed(), Duration::from_millis(60));
    }

    #[tokio::test(start_paused = true)]
    async fn the_first_to_finish_wins_and_the_other_is_dropped() {
        let (single, single_dropped) = side(500, Some(1));
        let (distributed, distributed_dropped) = side(1000, Some(2));
        let (winner, results) =
            race(single, DELAY, TIMEOUT, || distributed).await.unwrap();
        assert_eq!(winner, Winner::SingleExecutor);
        assert!(distributed_dropped.load(Ordering::SeqCst));
        assert_eq!(values(results).await, [1, 1]);
        assert!(single_dropped.load(Ordering::SeqCst));

        let (single, single_dropped) = side(900, Some(1));
        let (winner, results) = race(single, DELAY, TIMEOUT, || side(100, Some(2)).0)
            .await
            .unwrap();
        assert_eq!(winner, Winner::Distributed);
        assert!(single_dropped.load(Ordering::SeqCst));
        assert_eq!(values(results).await, [2, 2]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_single_run_is_dropped_at_its_timeout() {
        let start = tokio::time::Instant::now();
        let (single, dropped) = side(60_000, Some(1));
        let (winner, _) = race(single, DELAY, TIMEOUT, || side(5000, Some(2)).0)
            .await
            .unwrap();
        assert_eq!(winner, Winner::Distributed);
        assert!(dropped.load(Ordering::SeqCst));
        assert_eq!(start.elapsed(), Duration::from_millis(5200));
    }

    #[tokio::test(start_paused = true)]
    async fn the_single_run_still_wins_after_the_distributed_job_fails() {
        let (single, _) = side(800, Some(1));
        let (winner, results) = race(single, DELAY, TIMEOUT, || side(50, None).0)
            .await
            .unwrap();
        assert_eq!(winner, Winner::SingleExecutor);
        assert_eq!(values(results).await, [1, 1]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_distributed_error_is_returned_when_both_fail() {
        let (single, _) = side(10, None);
        let Err(e) = race(single, DELAY, TIMEOUT, || side(50, None).0).await else {
            panic!("both sides failed");
        };
        assert!(e.to_string().contains("failed at 50"), "{e}");
    }

    /// A job that is dropped while it is being submitted cannot be cancelled
    /// yet, so it is kept until it has an id.
    #[tokio::test(start_paused = true)]
    async fn a_job_without_an_id_is_followed_until_it_has_one() {
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = OnDrop(Arc::clone(&dropped));
        let job_id = JobIdHandle::default();
        let side = Side::new(
            async move {
                let _guard = guard;
                futures::future::pending().await
            },
            Arc::clone(&job_id),
        );
        drop(side);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(!dropped.load(Ordering::SeqCst));

        *job_id.lock() = Some("job".to_string().into());
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn only_reads_are_raced() {
        let dir = tempfile::tempdir().unwrap();
        let csv = dir.path().join("t.csv");
        std::fs::write(&csv, "a\n1\n").unwrap();
        let ctx = SessionContext::new();
        ctx.register_csv("t", csv.to_str().unwrap(), CsvReadOptions::new())
            .await
            .unwrap();
        let out = dir.path().join("out.csv");
        for (sql, expected) in [
            ("SELECT a FROM t ORDER BY a", true),
            ("SELECT a FROM t WHERE a IN (SELECT max(a) FROM t)", true),
            ("INSERT INTO t SELECT a FROM t", false),
            ("EXPLAIN SELECT a FROM t", false),
            (&format!("COPY t TO '{}'", out.display()), false),
        ] {
            let plan = ctx.state().create_logical_plan(sql).await.unwrap();
            assert_eq!(can_race(&plan).unwrap(), expected, "{sql}");
        }
    }

    #[test]
    fn settings_are_replaced_not_repeated() {
        let setting = |key: &str, value: &str| KeyValuePair {
            key: key.to_string(),
            value: Some(value.to_string()),
        };
        let query = ExecuteQueryParams {
            settings: vec![setting("a", "1"), setting("b", "2")],
            ..Default::default()
        };
        let query = with_settings(query, &[("a", "3")]);
        assert_eq!(query.settings, [setting("b", "2"), setting("a", "3")]);
    }
}
