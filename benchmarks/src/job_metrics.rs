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

//! What a query did on the cluster, as opposed to how long it took: stages,
//! rows and bytes scanned and shuffled, and spills. These come from the
//! metrics the scheduler keeps for each finished job.

use ballista_core::config::ExecutionMode;
use ballista_core::execution_plans::DistributedQueryExec;
use ballista_core::extension::SessionConfigExt;
use ballista_core::serde::protobuf::GetJobMetricsResult;
use ballista_core::serde::protobuf::operator_metric::Metric;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::error::Result;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::SessionContext;
use datafusion_proto::protobuf::LogicalPlanNode;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The work one iteration of a query did, summed over its jobs (a query file
/// can hold several statements, each of which is a job).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct JobMetrics {
    /// Milliseconds from queueing the job to starting it, which is mostly
    /// planning.
    pub planning_ms: u64,
    /// Milliseconds from starting the job to its last stage finishing.
    pub execution_ms: u64,
    pub stages: u64,
    /// Partitions summed over the stages.
    pub partitions: u64,
    /// Rows produced by file scans.
    pub scan_rows: u64,
    /// Bytes read by Parquet scans.
    pub scan_bytes: u64,
    /// Rows written to shuffles. Includes the final stage, which writes the
    /// result the client fetches.
    pub shuffle_rows: u64,
    /// Size of the shuffle data files, after compression.
    pub shuffle_bytes: u64,
    pub spill_count: u64,
    pub spill_bytes: u64,
}

impl JobMetrics {
    /// The fields that measure work rather than time, by name.
    pub fn counters(&self) -> [(&'static str, u64); 8] {
        [
            ("stages", self.stages),
            ("partitions", self.partitions),
            ("scan_rows", self.scan_rows),
            ("scan_bytes", self.scan_bytes),
            ("shuffle_rows", self.shuffle_rows),
            ("shuffle_bytes", self.shuffle_bytes),
            ("spill_count", self.spill_count),
            ("spill_bytes", self.spill_bytes),
        ]
    }

    fn add_job(&mut self, job: &GetJobMetricsResult) {
        for stage in &job.stages {
            self.stages += 1;
            self.partitions += u64::from(stage.partitions);
            for operator in &stage.operators {
                let kind = operator.operator_type.as_str();
                let is_scan = kind == "DataSourceExec";
                let is_shuffle_writer = kind.ends_with("ShuffleWriterExec");
                for metric in operator.metrics.iter().filter_map(|m| m.metric.as_ref()) {
                    match metric {
                        Metric::OutputRows(rows) if is_scan => self.scan_rows += rows,
                        Metric::SpillCount(n) => self.spill_count += n,
                        Metric::SpilledBytes(n) => self.spill_bytes += n,
                        Metric::Count(count) => match count.name.as_str() {
                            "bytes_scanned" => self.scan_bytes += count.value,
                            "input_rows" if is_shuffle_writer => {
                                self.shuffle_rows += count.value
                            }
                            "bytes_written" if is_shuffle_writer => {
                                self.shuffle_bytes += count.value
                            }
                            "spill_count" => self.spill_count += count.value,
                            "spill_bytes" => self.spill_bytes += count.value,
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
        }
    }
}

/// Plans and runs one statement, and returns its result with the physical plan
/// that ran, which [`collect_job_metrics`] reads.
pub async fn run_statement(
    ctx: &SessionContext,
    sql: &str,
) -> Result<(Vec<RecordBatch>, Arc<dyn ExecutionPlan>)> {
    let df = ctx.sql(sql).await?;
    let task_ctx = Arc::new(df.task_ctx());
    let plan = df.create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), task_ctx).await?;
    Ok((batches, plan))
}

/// Fetches from the scheduler what the jobs behind `plans` did. Returns `None`
/// if none of the plans ran on a cluster, or if the scheduler could not say,
/// which is reported but does not fail the query. Pipelined jobs have none
/// either: the client can get its last row before the scheduler has the metrics
/// of the final stage, and their writers don't count bytes.
pub async fn collect_job_metrics(
    ctx: &SessionContext,
    plans: &[Arc<dyn ExecutionPlan>],
) -> Option<JobMetrics> {
    let config = ctx.copied_config();
    if config.ballista_config().execution_mode().ok()? == ExecutionMode::Pipelined {
        return None;
    }
    let mut total: Option<JobMetrics> = None;
    for plan in plans {
        let Some(query) = plan.downcast_ref::<DistributedQueryExec<LogicalPlanNode>>()
        else {
            continue;
        };
        let job = match query.job_metrics(&config).await {
            Ok(job) => job,
            Err(e) => {
                eprintln!("Could not fetch the metrics of the query's job: {e}");
                return None;
            }
        };
        let total = total.get_or_insert_default();
        total.add_job(&job);
        let timings = query.metrics().unwrap_or_default();
        let gauge = |name| timings.sum_by_name(name).map_or(0, |v| v.as_usize() as u64);
        total.planning_ms += gauge("job_scheduling_in_ms");
        total.execution_ms += gauge("job_execution_time_ms");
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballista::prelude::SessionContextExt;
    use ballista_core::serde::protobuf::{
        JobStageMetrics, NamedCount, OperatorMetric, OperatorWithMetrics,
    };

    fn count(name: &str, value: u64) -> Metric {
        Metric::Count(NamedCount {
            name: name.to_owned(),
            value,
        })
    }

    fn operator(kind: &str, metrics: Vec<Metric>) -> OperatorWithMetrics {
        OperatorWithMetrics {
            depth: 0,
            operator_type: kind.to_owned(),
            operator_desc: kind.to_owned(),
            metrics: metrics
                .into_iter()
                .map(|metric| OperatorMetric {
                    metric: Some(metric),
                    partition: Some(0),
                })
                .collect(),
        }
    }

    #[tokio::test]
    async fn collects_what_a_job_did() -> Result<()> {
        let ctx = SessionContext::standalone().await?;
        let sql = "select v % 2, count(*) from (values (1), (2), (3)) t(v) group by 1";
        let (batches, plan) = run_statement(&ctx, sql).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        let metrics = collect_job_metrics(&ctx, &[plan]).await.unwrap();
        assert!(metrics.stages >= 1, "{metrics:?}");
        assert!(metrics.shuffle_rows >= 2, "{metrics:?}");
        assert!(metrics.shuffle_bytes > 0, "{metrics:?}");
        Ok(())
    }

    #[tokio::test]
    async fn a_local_plan_has_no_job_metrics() -> Result<()> {
        let ctx = SessionContext::new();
        let (_, plan) = run_statement(&ctx, "select 1").await?;
        assert_eq!(collect_job_metrics(&ctx, &[plan]).await, None);
        Ok(())
    }

    #[test]
    fn sums_each_counter_from_the_operators_that_own_it() {
        let job = GetJobMetricsResult {
            stages: vec![
                JobStageMetrics {
                    stage_id: 1,
                    partitions: 4,
                    operators: vec![
                        operator(
                            "SortShuffleWriterExec",
                            vec![
                                count("input_rows", 10),
                                count("bytes_written", 600),
                                count("spill_count", 1),
                                count("spill_bytes", 100),
                            ],
                        ),
                        operator("FilterExec", vec![Metric::OutputRows(10)]),
                        operator(
                            "DataSourceExec",
                            vec![Metric::OutputRows(50), count("bytes_scanned", 4096)],
                        ),
                    ],
                },
                JobStageMetrics {
                    stage_id: 2,
                    partitions: 2,
                    operators: vec![
                        operator(
                            "ShuffleWriterExec",
                            vec![count("input_rows", 3), count("bytes_written", 40)],
                        ),
                        operator(
                            "SortExec",
                            vec![Metric::SpillCount(2), Metric::SpilledBytes(200)],
                        ),
                        // `input_rows` of an operator that is not a writer.
                        operator("RangeFilterExec", vec![count("input_rows", 99)]),
                    ],
                },
            ],
        };
        let mut metrics = JobMetrics::default();
        metrics.add_job(&job);
        assert_eq!(
            metrics,
            JobMetrics {
                planning_ms: 0,
                execution_ms: 0,
                stages: 2,
                partitions: 6,
                scan_rows: 50,
                scan_bytes: 4096,
                shuffle_rows: 13,
                shuffle_bytes: 640,
                spill_count: 3,
                spill_bytes: 300,
            }
        );
    }
}
