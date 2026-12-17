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

//! Tests that the copy kept of a finished job describes the job as its graph
//! did while holding next to none of its shuffle locations.

use crate::api::dto_build;
use crate::state::aqe::execution_plan::ExchangeExec;
use crate::state::aqe::{AdaptiveExecutionGraph, SchedulerExtensions};
use crate::state::execution_graph::{ExecutionGraph, ExecutionGraphBox};
use crate::state::execution_stage::{ExecutionStage, TaskInfo};
use crate::test_utils::{
    execution_failure, graph_from_physical, mock_completed_task, mock_executor,
    mock_failed_task, test_cluster_context,
};
use ballista_api_types::dto::PlanFormat;
use ballista_core::execution_plans::{
    PipelinedShuffleReaderExec, RangeShuffleReaderExec, ShuffleReaderExec,
};
use ballista_core::extension::SessionConfigExt;
use ballista_core::serde::protobuf::{
    OperatorMetric, OperatorMetricsSet, operator_metric, task_status,
};
use ballista_core::utils::collect_plan_metrics;
use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use std::sync::Arc;

const PARTITIONS: usize = 8;

const QUERIES: [&str; 3] = [
    "select a, sum(b) from t group by a",
    "select a, sum(b) from t group by a order by a",
    "select x.a, count(*) from t x join t y on x.a = y.a group by x.a",
];

/// A session with the table `t` in `partitions` partitions. Joins and
/// aggregations over it shuffle into as many.
fn context(partitions: usize, reduce: usize) -> SessionContext {
    let config = SessionConfig::new_with_ballista()
        .with_target_partitions(reduce)
        .with_round_robin_repartition(false)
        .set_u64(
            "datafusion.optimizer.hash_join_single_partition_threshold",
            0,
        )
        .set_u64(
            "datafusion.optimizer.hash_join_single_partition_threshold_rows",
            0,
        );
    let ctx = SessionContext::new_with_config(config);
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    let column = Arc::new(Int64Array::from(vec![1, 2, 3]));
    let batch =
        RecordBatch::try_new(schema.clone(), vec![column.clone(), column]).unwrap();
    let table = MemTable::try_new(schema, vec![vec![batch]; partitions]).unwrap();
    ctx.register_table("t", Arc::new(table)).unwrap();
    ctx
}

/// The graph of `sql`, before any of its tasks have run.
async fn plan(ctx: &SessionContext, sql: &str, adaptive: bool) -> ExecutionGraphBox {
    let frame = ctx.sql(sql).await.unwrap();
    if adaptive {
        let job_id = "job".into();
        let graph = AdaptiveExecutionGraph::try_new(
            "localhost:50050",
            &job_id,
            "",
            ctx,
            frame.logical_plan(),
            0,
            SchedulerExtensions::default(),
        );
        Box::new(graph.await.unwrap())
    } else {
        let plan = frame.create_physical_plan().await.unwrap();
        Box::new(graph_from_physical(plan, ctx.copied_config()))
    }
}

/// Completes tasks of `graph` until `limit` have run or the job is done. Each
/// reports output of a size that keeps adaptive planning from merging its
/// partitions, and metrics for every operator.
fn run_tasks(graph: &mut dyn ExecutionGraph, limit: usize) {
    let executor = mock_executor("executor-id1".to_string());
    let mut run = 0;
    while !graph.is_successful() {
        graph.revive();
        let before = run;
        while let Some(task) = graph.pop_next_task(&executor.id).unwrap() {
            let operators =
                collect_plan_metrics(graph.stages()[&task.key.stage_id].plan()).len();
            let mut status = mock_completed_task(task, &executor.id);
            let Some(task_status::Status::Successful(success)) = &mut status.status
            else {
                unreachable!()
            };
            for partition in &mut success.partitions {
                partition.num_rows = 1_000_000;
                partition.num_bytes = 64 << 20;
            }
            let rows = OperatorMetric {
                metric: Some(operator_metric::Metric::OutputRows(7)),
                ..Default::default()
            };
            status.metrics = vec![
                OperatorMetricsSet {
                    metrics: vec![rows],
                };
                operators
            ];
            graph
                .update_task_status(&executor, vec![status], 1, 1)
                .unwrap();
            run += 1;
            if run == limit {
                return;
            }
        }
        assert!(
            run > before,
            "no task to run, but the job has not succeeded"
        );
    }
}

/// The shuffle locations `graph` holds in its stages and its job's plan.
fn held_locations(graph: &dyn ExecutionGraph) -> usize {
    fn in_plan(plan: &dyn ExecutionPlan) -> usize {
        let count = |partitions: &[Vec<_>]| partitions.iter().map(Vec::len).sum();
        let here = if let Some(reader) = plan.downcast_ref::<ShuffleReaderExec>() {
            count(&reader.partition)
        } else if let Some(reader) = plan.downcast_ref::<RangeShuffleReaderExec>() {
            count(&reader.partition)
        } else if let Some(reader) = plan.downcast_ref::<PipelinedShuffleReaderExec>() {
            reader.partition.iter().map(Vec::len).sum()
        } else if let Some(exchange) = plan.downcast_ref::<ExchangeExec>() {
            count(&exchange.shuffle_partitions().unwrap_or_default())
        } else {
            0
        };
        let children = plan.children();
        here + children.iter().map(|c| in_plan(c.as_ref())).sum::<usize>()
    }
    fn written(tasks: &[TaskInfo]) -> usize {
        tasks
            .iter()
            .map(|info| match &info.task_status {
                task_status::Status::Successful(task) => task.partitions.len(),
                _ => 0,
            })
            .sum()
    }
    let stages: usize = graph
        .stages()
        .values()
        .map(|stage| {
            let (inputs, tasks) = match stage {
                ExecutionStage::Successful(s) => (Some(&s.inputs), &s.task_infos[..]),
                ExecutionStage::Failed(s) => (None, &s.task_infos[..]),
                ExecutionStage::Running(s) => (Some(&s.inputs), &s.task_infos[..]),
                ExecutionStage::Resolved(s) => (Some(&s.inputs), &[][..]),
                ExecutionStage::UnResolved(s) => (Some(&s.inputs), &[][..]),
            };
            let inputs: usize = inputs
                .into_iter()
                .flat_map(|inputs| inputs.values())
                .flat_map(|input| input.partition_locations.values())
                .map(Vec::len)
                .sum();
            inputs + written(tasks) + in_plan(stage.plan())
        })
        .sum();
    stages + in_plan(graph.physical_plan().as_ref())
}

/// What the scheduler's APIs say about a job. A graph lists its stages in no
/// fixed order, so the pieces of each answer are sorted.
fn described(graph: &ExecutionGraphBox) -> Vec<Vec<String>> {
    fn pieces(text: &str) -> Vec<String> {
        let mut pieces: Vec<_> = text
            .split("\\n")
            .flat_map(|part| part.split(['\n', '{', ',']))
            .map(|piece| piece.strip_prefix(' ').unwrap_or(piece).to_owned())
            .collect();
        pieces.sort();
        pieces
    }
    /// Which operators have metrics, which is how a job's metrics are matched
    /// to its operators.
    fn operators(plan: &dyn ExecutionPlan, out: &mut Vec<String>) {
        out.push(format!("{} {}", plan.name(), plan.metrics().is_some()));
        for child in plan.children() {
            operators(child.as_ref(), out);
        }
    }

    let mut described = vec![pieces(&dto_build::build_job_dot(graph).unwrap())];
    for format in [PlanFormat::Default, PlanFormat::Metrics, PlanFormat::Tree] {
        let job = dto_build::graph_to_job_response(graph, format);
        described.push(pieces(&serde_json::to_string(&job).unwrap()));
        let mut stages = dto_build::graph_to_query_stages(graph, format, 0).stages;
        stages.sort_by(|a, b| a.stage_id.cmp(&b.stage_id));
        for stage in stages {
            described.push(pieces(&serde_json::to_string(&stage).unwrap()));
        }
    }
    let mut stages: Vec<_> = graph.stages().iter().collect();
    stages.sort_by_key(|(id, _)| **id);
    for (_, stage) in stages {
        let mut out = vec![];
        operators(stage.plan(), &mut out);
        described.push(out);
    }
    described
}

fn assert_copy_describes(graph: &ExecutionGraphBox, context: &str) {
    let held = held_locations(graph.as_ref());
    let before = described(graph);
    let copy = graph.finished_copy();

    for described in [described(&copy), described(graph)] {
        assert_eq!(before.len(), described.len(), "{context}");
        for (before, after) in before.iter().zip(&described) {
            assert_eq!(before, after, "{context}");
        }
    }
    assert_eq!(graph.status(), copy.status());
    assert_eq!(
        graph.output_locations().len(),
        copy.output_locations().len()
    );
    assert_eq!(graph.final_stage_ids(), copy.final_stage_ids());
    // A reader keeps one location.
    let readers = 2 * graph.stage_count();
    let kept = held_locations(copy.as_ref());
    assert!(held > readers, "{context}: {held}");
    assert!(kept <= readers, "{context}: {kept}");
    // The graph being copied is left as it was.
    assert_eq!(held_locations(graph.as_ref()), held, "{context}");
}

#[tokio::test]
async fn describes_a_successful_job() {
    let ctx = context(PARTITIONS, PARTITIONS);
    for sql in QUERIES {
        for adaptive in [false, true] {
            let mut graph = plan(&ctx, sql, adaptive).await;
            run_tasks(graph.as_mut(), usize::MAX);
            graph.succeed_job().unwrap();
            assert_copy_describes(&graph, &format!("adaptive={adaptive} {sql}"));
        }
    }
}

#[tokio::test]
async fn describes_a_failed_job() {
    let ctx = context(PARTITIONS, PARTITIONS);
    let executor = mock_executor("executor-id1".to_string());
    for adaptive in [false, true] {
        let mut graph = plan(&ctx, QUERIES[0], adaptive).await;
        run_tasks(graph.as_mut(), PARTITIONS + 2);
        graph.revive();
        let task = graph.pop_next_task(&executor.id).unwrap().unwrap();
        let status = mock_failed_task(task, execution_failure("boom"));
        graph
            .update_task_status(&executor, vec![status], 1, 1)
            .unwrap();
        graph.abort_running("boom".to_owned());
        assert_copy_describes(&graph, &format!("adaptive={adaptive}"));
    }
}

/// Stages that were still waiting when the job was cancelled go on showing
/// what they waited for.
#[tokio::test]
async fn describes_a_job_cancelled_with_unresolved_stages() {
    let ctx = context(PARTITIONS, PARTITIONS);
    let mut graph = plan(&ctx, QUERIES[1], false).await;
    run_tasks(graph.as_mut(), PARTITIONS - 1);
    graph.abort_running("cancelled".to_owned());

    let children = |graph: &ExecutionGraphBox| {
        let mut children: Vec<_> = graph
            .stages()
            .iter()
            .filter_map(|(id, stage)| match stage {
                ExecutionStage::UnResolved(stage) => {
                    let mut inputs: Vec<_> = stage.inputs.keys().copied().collect();
                    inputs.sort();
                    Some((*id, inputs))
                }
                _ => None,
            })
            .collect();
        children.sort();
        children
    };
    let before = children(&graph);
    assert!(!before.is_empty());
    let copy = graph.finished_copy();
    assert_eq!(children(&copy), before);
    assert_eq!(held_locations(copy.as_ref()), 0);
}

/// The scheduler's job state keeps the copy, not the graph it is given.
#[tokio::test]
async fn the_job_state_keeps_the_copy() {
    let ctx = context(PARTITIONS, PARTITIONS);
    let mut graph = plan(&ctx, QUERIES[0], false).await;
    run_tasks(graph.as_mut(), usize::MAX);
    graph.succeed_job().unwrap();

    let cluster = test_cluster_context();
    let job_id = "job".into();
    cluster.job_state().save_job(&job_id, &graph).await.unwrap();
    let kept = cluster.job_state().get_execution_graph(&job_id).await;
    let kept = kept.unwrap().unwrap();
    assert!(held_locations(kept.as_ref()) <= 2 * graph.stage_count());
}
