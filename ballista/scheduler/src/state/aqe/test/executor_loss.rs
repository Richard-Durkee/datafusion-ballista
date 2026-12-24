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

//! Recovery of the adaptive graph from losing the output of finished stages.

use crate::scheduler_server::event::QueryStageSchedulerEvent;
use crate::state::aqe::test::{mock_batch, mock_context};
use crate::state::aqe::{AdaptiveExecutionGraph, SchedulerExtensions};
use crate::state::execution_graph::{ExecutionGraph, TaskDescription};
use crate::state::execution_stage::ExecutionStage;
use crate::test_utils::{
    fetch_partition_failure, mock_completed_task, mock_executor, mock_failed_task,
    revive_graph_and_complete_next_stage_with_executor,
};
use ballista_core::execution_plans::{RangeShuffleReaderExec, ShuffleReaderExec};
use ballista_core::extension::SessionConfigExt;
use ballista_core::serde::protobuf::{job_status, task_status};
use ballista_core::serde::scheduler::PartitionLocation;
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::ExecutionPlan;
use rstest::rstest;
use std::collections::{HashMap, HashSet, VecDeque};

const AGGREGATE: &str = "select c, sum(a) from t group by c";
const SORTED: &str = "select c, sum(a) as s from t group by c order by s";
const JOIN: &str = "select x.c, sum(y.a) as s from t x join t y on x.a = y.a \
    group by x.c order by s";
const SHARED: &str = "with v as (select c, sum(a) as s from t group by c) \
    select c, s from v union all select c, s from v";
const SHARED_JOIN: &str = "with v as (select c, sum(a) as s from t group by c) \
    select x.c, x.s, y.m from v x join (select max(s) as m from v) y on x.s = y.m";
const WINDOW: &str = "select a, sum(s) over (order by a) from \
    (select a, sum(b) as s from t group by a) order by a";

const MAX_STAGE_FAILURES: usize = 4;

/// How the scheduler finds out that an executor is gone.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Notice {
    /// The executor's heartbeats stop before anything reads its output.
    Heartbeat,
    /// Tasks fail to fetch from it first, and the heartbeats stop only once
    /// nothing else can run.
    FetchFailure,
}

async fn graph(
    sql: &str,
    partitions: usize,
    settings: &[&str],
) -> AdaptiveExecutionGraph {
    let config = mock_context()
        .copied_config()
        .with_target_partitions(partitions)
        .with_ballista_reuse_exchange_enabled(true);
    let ctx = SessionContext::new_with_config(config);
    for setting in settings {
        ctx.sql(&format!("SET {setting}")).await.unwrap();
    }
    // A stage over `t` has more tasks than it writes partitions.
    let batch = mock_batch().unwrap();
    let table = datafusion::datasource::MemTable::try_new(
        batch.schema(),
        vec![vec![batch]; partitions + 2],
    )
    .unwrap();
    ctx.register_table("t", std::sync::Arc::new(table)).unwrap();
    let plan = ctx.sql(sql).await.unwrap().logical_plan().clone();
    AdaptiveExecutionGraph::try_new(
        "scheduler",
        &"job".into(),
        "",
        &ctx,
        &plan,
        0,
        SchedulerExtensions::default(),
    )
    .await
    .unwrap()
}

/// The locations each reader of a launched stage was given.
fn reads(graph: &AdaptiveExecutionGraph, stage_id: usize) -> Vec<Vec<PartitionLocation>> {
    fn collect(plan: &dyn ExecutionPlan, reads: &mut Vec<Vec<PartitionLocation>>) {
        if let Some(reader) = plan.downcast_ref::<ShuffleReaderExec>() {
            reads.push(reader.partition.iter().flatten().cloned().collect());
        }
        if let Some(reader) = plan.downcast_ref::<RangeShuffleReaderExec>() {
            reads.push(reader.partition.iter().flatten().cloned().collect());
        }
        for child in plan.children() {
            collect(child.as_ref(), reads);
        }
    }
    let mut reads = vec![];
    collect(graph.stages[&stage_id].plan(), &mut reads);
    reads
}

/// Runs a graph on executors with one task slot each.
struct Cluster {
    graph: AdaptiveExecutionGraph,
    alive: Vec<&'static str>,
    gone: HashSet<&'static str>,
    running: VecDeque<(TaskDescription, &'static str)>,
    completed: usize,
    handed_out: Vec<(usize, usize)>,
}

impl Cluster {
    fn new(graph: AdaptiveExecutionGraph) -> Self {
        Self {
            graph,
            alive: vec!["a", "b", "c"],
            gone: HashSet::new(),
            running: VecDeque::new(),
            completed: 0,
            handed_out: vec![],
        }
    }

    fn finished(&self) -> bool {
        matches!(
            self.graph.status().status,
            Some(job_status::Status::Successful(_))
        )
    }

    fn update(&mut self, status: ballista_core::serde::protobuf::TaskStatus, on: &str) {
        self.graph
            .update_task_status(
                &mock_executor(on.to_owned()),
                vec![status],
                4,
                MAX_STAGE_FAILURES,
            )
            .unwrap();
        assert!(
            !matches!(
                self.graph.status().status,
                Some(job_status::Status::Failed(_))
            ),
            "{:?}",
            self.graph.status()
        );
    }

    /// Gives each idle executor a task, then finishes the oldest one. Returns
    /// false if there is nothing to run.
    fn step(&mut self) -> bool {
        for executor in self.alive.clone() {
            if !self.running.iter().any(|(_, on)| *on == executor)
                && let Some(task) = self.graph.pop_next_task(executor).unwrap()
            {
                self.handed_out.push((task.key.stage_id, task.key.task_id));
                self.check_inputs(task.key.stage_id);
                self.running.push_back((task, executor));
            }
        }
        let Some((task, on)) = self.running.pop_front() else {
            return false;
        };
        let lost = self
            .graph
            .stages
            .contains_key(&task.key.stage_id)
            .then(|| reads(&self.graph, task.key.stage_id))
            .into_iter()
            .flatten()
            .flatten()
            .find(|location| self.gone.contains(location.executor_meta.id.as_str()));
        match lost {
            Some(location) => self.update(
                mock_failed_task(
                    task,
                    fetch_partition_failure(
                        &location.executor_meta.id,
                        location.partition_id.stage_id as u32,
                        location.partition_id.partition_id as u32,
                    ),
                ),
                on,
            ),
            None => {
                self.update(mock_completed_task(task, on), on);
                self.completed += 1;
            }
        }
        true
    }

    /// Asserts that a launched stage reads every task's output of each stage
    /// it reads, and reads it once.
    fn check_inputs(&self, stage_id: usize) {
        self.graph.planner.check_read_plans();
        for locations in reads(&self.graph, stage_id) {
            let mut by_stage: HashMap<usize, HashSet<usize>> = HashMap::new();
            let mut seen = HashSet::new();
            for location in &locations {
                let id = &location.partition_id;
                by_stage
                    .entry(id.stage_id)
                    .or_default()
                    .insert(location.map_partition_id);
                assert!(
                    seen.insert((
                        id.stage_id,
                        id.partition_id,
                        location.map_partition_id
                    )),
                    "stage {stage_id} reads {location:?} twice"
                );
            }
            for (input, tasks) in by_stage {
                let ExecutionStage::Successful(input_stage) = &self.graph.stages[&input]
                else {
                    panic!(
                        "stage {stage_id} reads stage {input}, which has not finished"
                    );
                };
                let written: HashSet<usize> = input_stage
                    .task_infos
                    .iter()
                    .enumerate()
                    .filter(|(_, info)| {
                        matches!(info.task_status, task_status::Status::Successful(_))
                    })
                    .map(|(task_id, _)| task_id)
                    .collect();
                assert_eq!(tasks, written, "what stage {stage_id} reads of {input}");
            }
        }
    }

    fn stop(&mut self, executor: &'static str) {
        self.alive.retain(|alive| *alive != executor);
        self.gone.insert(executor);
        self.running.retain(|(_, on)| *on != executor);
    }

    /// The scheduler gives up on `executor`. The tasks it cancels finish anyway.
    fn expire(&mut self, executor: &str) {
        let (_, cancelled) = self.graph.reset_stages_on_lost_executor(executor).unwrap();
        for task in cancelled {
            let at = self
                .running
                .iter()
                .position(|(running, on)| {
                    (running.key.stage_id, running.key.task_id, *on)
                        == (task.stage_id, task.task_id, task.executor_id.as_str())
                })
                .expect("only running tasks are cancelled");
            let (task, on) = self.running.remove(at).unwrap();
            self.update(mock_completed_task(task, on), on);
        }
        for id in self.graph.stages.keys() {
            if !matches!(self.graph.stages[id], ExecutionStage::Successful(_)) {
                assert!(
                    reads(&self.graph, *id)
                        .iter()
                        .flatten()
                        .all(|location| location.executor_meta.id != executor),
                    "stage {id} still reads from {executor}"
                );
            }
        }
    }

    /// Loses `executor` once `after` tasks have completed.
    fn lose(&mut self, executor: &'static str, after: usize, notice: Notice) {
        while self.completed < after && self.step() {}
        self.stop(executor);
        if notice == Notice::FetchFailure {
            while self.step() {}
        }
        if !self.finished() {
            self.expire(executor);
        }
    }

    fn run(&mut self) {
        while self.step() {}
        assert!(self.finished(), "the job hangs: {:?}", self.graph);
    }
}

#[rstest]
#[tokio::test]
async fn a_job_survives_losing_executors_at_any_point(
    #[values(AGGREGATE, SORTED, JOIN, SHARED, SHARED_JOIN, WINDOW)] sql: &str,
    #[values(Notice::Heartbeat, Notice::FetchFailure)] notice: Notice,
    #[values(
        &[],
        &["ballista.planner.coalesce.enabled = true"],
        &[
            "ballista.optimizer.broadcast_join_threshold_bytes = 0",
            "ballista.optimizer.broadcast_join_threshold_rows = 0",
        ],
    )]
    settings: &[&str],
) {
    let mut undisturbed = Cluster::new(graph(sql, 4, settings).await);
    undisturbed.run();
    let tasks = undisturbed.completed;
    assert!(tasks > 4, "{tasks} tasks");

    for first in 0..tasks {
        let mut cluster = Cluster::new(graph(sql, 4, settings).await);
        cluster.lose("a", first, notice);
        cluster.run();

        for second in [first, first + 1, first + 3, first + 6] {
            let mut cluster = Cluster::new(graph(sql, 4, settings).await);
            cluster.lose("a", first, notice);
            cluster.lose("b", second, notice);
            cluster.run();
        }
    }
}

/// A graph whose first stage has finished, with its tasks spread over the
/// executors, and whose second stage has a task running on each.
async fn reduce_stage_running() -> Cluster {
    let mut cluster = Cluster::new(graph(AGGREGATE, 4, &[]).await);
    while !cluster.graph.stages.contains_key(&1) {
        assert!(cluster.step());
    }
    for executor in cluster.alive.clone() {
        let task = cluster.graph.pop_next_task(executor).unwrap().unwrap();
        assert_eq!(task.key.stage_id, 1);
        cluster.running.push_back((task, executor));
    }
    cluster
}

#[tokio::test]
async fn only_the_lost_tasks_of_a_finished_stage_run_again() {
    let mut cluster = reduce_stage_running().await;
    let ExecutionStage::Successful(map) = &cluster.graph.stages[&0] else {
        panic!("the map stage has not finished");
    };
    let lost = map
        .task_infos
        .iter()
        .filter(|info| match &info.task_status {
            task_status::Status::Successful(task) => task.executor_id == "a",
            _ => false,
        })
        .count();
    assert!(lost > 0 && lost < map.task_infos.len());

    cluster.stop("a");
    let (changed, cancelled) = cluster.graph.reset_stages_on_lost_executor("a").unwrap();

    assert_eq!(changed, HashSet::from([0, 1]));
    assert_eq!(cancelled.len(), 2, "the reduce tasks on b and c");
    cluster.running.clear();
    cluster.handed_out.clear();
    cluster.run();
    let rerun = cluster.handed_out.iter().filter(|(id, _)| *id == 0).count();
    assert_eq!(rerun, lost);
}

#[tokio::test]
async fn output_no_stage_needs_any_more_is_not_written_again() {
    let mut graph = graph(SORTED, 4, &[]).await;
    for executor in ["a", "b"] {
        revive_graph_and_complete_next_stage_with_executor(
            &mut graph,
            &mock_executor(executor.to_owned()),
        )
        .unwrap();
    }
    assert!(graph.stages.contains_key(&2));

    // Stage 1 has read all that stage 0 wrote on "a".
    let (changed, cancelled) = graph.reset_stages_on_lost_executor("a").unwrap();

    assert!(changed.is_empty(), "{changed:?}");
    assert!(cancelled.is_empty());
    assert!(matches!(graph.stages[&0], ExecutionStage::Successful(_)));

    // Losing what stage 1 wrote needs it, and so stage 0 as well.
    let (changed, _) = graph.reset_stages_on_lost_executor("b").unwrap();

    assert_eq!(changed, HashSet::from([0, 1, 2]));
    let mut cluster = Cluster::new(graph);
    cluster.stop("a");
    cluster.stop("b");
    cluster.run();
}

#[tokio::test]
async fn a_stage_that_keeps_failing_to_fetch_fails_the_job() {
    let mut graph = graph(AGGREGATE, 4, &[]).await;
    let a = mock_executor("a".to_owned());
    let mut failures = 0;
    loop {
        let task = graph.pop_next_task("a").unwrap().expect("a task to run");
        let status = if reads(&graph, task.key.stage_id).is_empty() {
            mock_completed_task(task, "a")
        } else {
            failures += 1;
            mock_failed_task(task, fetch_partition_failure("a", 0, 0))
        };
        graph
            .update_task_status(&a, vec![status], 4, MAX_STAGE_FAILURES)
            .unwrap();
        if let Some(job_status::Status::Failed(job)) = &graph.status().status {
            assert!(
                job.error.contains("times to fetch its input"),
                "{}",
                job.error
            );
            break;
        }
    }
    assert_eq!(failures, MAX_STAGE_FAILURES);
}

#[tokio::test]
async fn losses_reported_together_are_recovered_together() {
    let mut cluster = reduce_stage_running().await;
    let (task, on) = cluster.running.pop_front().unwrap();
    let (other, _) = cluster.running.pop_front().unwrap();
    cluster.stop("a");
    cluster.stop("b");
    cluster.running.clear();

    let events = cluster
        .graph
        .update_task_status(
            &mock_executor(on.to_owned()),
            vec![
                mock_failed_task(task, fetch_partition_failure("a", 0, 0)),
                mock_failed_task(other, fetch_partition_failure("b", 0, 0)),
            ],
            4,
            // A second round of fetch failures would fail the job.
            2,
        )
        .unwrap();

    let cancelled = events.iter().find_map(|event| match event {
        QueryStageSchedulerEvent::CancelTasks(tasks) => Some(tasks.len()),
        _ => None,
    });
    assert_eq!(cancelled, Some(1), "the reduce task that had not failed");
    let ExecutionStage::Running(map) = &cluster.graph.stages[&0] else {
        panic!("the map stage does not run again");
    };
    assert!(map.task_infos.iter().all(|info| match &info.task_status {
        task_status::Status::Successful(task) => task.executor_id == "c",
        _ => true,
    }));
    cluster.run();
}

#[tokio::test]
async fn losing_cached_input_fails_the_recovery() {
    let mut cluster = reduce_stage_running().await;
    let mut cached = crate::state::execution_graph::StageOutput::new();
    cached.add_partition(reads(&cluster.graph, 1)[0][0].clone());
    cached.complete = true;
    let executor = cached
        .partition_locations
        .values()
        .flatten()
        .next()
        .unwrap();
    let executor = executor.executor_meta.id.clone();
    let ExecutionStage::Running(stage) = cluster.graph.stages.get_mut(&1).unwrap() else {
        panic!("the reduce stage is not running");
    };
    stage.inputs.clear();
    stage
        .inputs
        .insert(crate::cache::EXTERNAL_STAGE_ID_BASE, cached);

    let err = cluster
        .graph
        .reset_stages_on_lost_executor(&executor)
        .unwrap_err();

    assert!(
        err.to_string().contains(crate::cache::CACHE_DATA_LOST),
        "{err}"
    );
}

#[tokio::test]
async fn runtime_filters_fail_the_recovery() {
    let mut cluster = Cluster::new(
        graph(
            AGGREGATE,
            4,
            &["ballista.planner.runtime_filter.enabled = true"],
        )
        .await,
    );
    while !cluster.graph.stages.contains_key(&1) {
        assert!(cluster.step());
    }

    let err = cluster
        .graph
        .reset_stages_on_lost_executor("a")
        .unwrap_err();

    assert!(err.to_string().contains("runtime filters"), "{err}");
}
