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

//! Scheduling of speculative single-task jobs.
//!
//! A speculative query is two jobs linked by a race id: the usual distributed
//! job, and a job that runs the whole query as one task. The single-task job may
//! only use vcores nothing else wants. It is placed after every other job, on an
//! executor that has all of its vcores free, and is cancelled rather than left
//! waiting if there is none. Once running, it is cancelled as soon as a job of
//! another query has tasks waiting for vcores. Its own distributed job does not
//! count, since the client decides between those two.

use crate::cluster::BoundTask;
use crate::planner::{DistributedPlanner, create_shuffle_writer_with_config};
use crate::scheduler_server::event::QueryStageSchedulerEvent;
use crate::state::SchedulerState;
use ballista_core::JobId;
use ballista_core::error::Result;
use ballista_core::event_loop::EventSender;
use ballista_core::execution_plans::ShuffleWriter;
use ballista_core::extension::SessionConfigExt;
use ballista_core::serde::protobuf::AvailableVcores;
use datafusion::config::{ConfigOptions, OptimizerOptions};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::context::SessionState;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::prelude::SessionConfig;
use datafusion_proto::logical_plan::AsLogicalPlan;
use datafusion_proto::physical_plan::AsExecutionPlan;
use log::{debug, info};
use std::collections::HashSet;
use std::sync::Arc;

/// A job's part in a speculative query.
#[derive(Debug, Clone, Default)]
pub(crate) struct Speculation {
    /// Shared by the two jobs of one query, and `None` for any other job.
    race_id: Option<String>,
    /// Vcores the job's only task takes, if this is the single-task job.
    single_task_vcores: Option<u32>,
}

impl Speculation {
    pub(crate) fn of(config: &SessionConfig) -> Self {
        let config = config.ballista_config();
        Self {
            race_id: config.speculative_race_id(),
            single_task_vcores: config
                .speculative_single_task()
                .then(|| config.speculative_vcores() as u32),
        }
    }

    pub(crate) fn is_single_task(&self) -> bool {
        self.single_task_vcores.is_some()
    }

    fn races_with(&self, other: &Self) -> bool {
        self.race_id.is_some() && self.race_id == other.race_id
    }
}

/// Plans `logical_plan` to run in one process.
///
/// Ballista's session defaults suit plans that are split into stages. Here the
/// plan stays whole, so it is planned with DataFusion's own join selection and
/// with round-robin repartitioning. The root is always a merge, which makes the
/// task builder give the task every input partition.
pub(crate) async fn create_single_task_plan(
    state: &SessionState,
    logical_plan: &LogicalPlan,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut state = SessionStateBuilder::new_from_existing(state.clone()).build();
    let defaults = OptimizerOptions::default();
    let optimizer = &mut state.config_mut().options_mut().optimizer;
    optimizer.prefer_hash_join = defaults.prefer_hash_join;
    optimizer.enable_round_robin_repartition = defaults.enable_round_robin_repartition;
    optimizer.hash_join_single_partition_threshold =
        defaults.hash_join_single_partition_threshold;
    optimizer.hash_join_single_partition_threshold_rows =
        defaults.hash_join_single_partition_threshold_rows;
    let plan = state.create_physical_plan(logical_plan).await?;
    Ok(Arc::new(CoalescePartitionsExec::new(plan)))
}

/// Keeps the whole plan in one stage.
pub(crate) struct SingleStagePlanner;

impl DistributedPlanner for SingleStagePlanner {
    fn plan_query_stages<'a>(
        &'a mut self,
        job_id: &'a JobId,
        execution_plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Vec<Arc<dyn ShuffleWriter>>> {
        Ok(vec![create_shuffle_writer_with_config(
            job_id,
            1,
            execution_plan,
            None,
            config,
        )?])
    }
}

/// The executor with the most free vcores that has `vcores` of them and runs no
/// other single-task job.
fn pick_executor(
    available: &[AvailableVcores],
    taken: &HashSet<String>,
    vcores: u32,
) -> Option<String> {
    available
        .iter()
        .filter(|executor| {
            executor.vcores >= vcores && !taken.contains(&executor.executor_id)
        })
        .max_by_key(|executor| executor.vcores)
        .map(|executor| executor.executor_id.clone())
}

impl<T: 'static + AsLogicalPlan, U: 'static + AsExecutionPlan> SchedulerState<T, U> {
    /// Places the single-task jobs that fit in the vcores left over by every
    /// other job, returning their tasks to launch, and cancels those that do not
    /// fit or that hold vcores another query waits for.
    ///
    /// At most one running job is cancelled per pass. Its vcores come back with
    /// the cancellation, which also starts the next pass.
    pub(crate) async fn bind_speculative_jobs(
        &self,
        sender: &EventSender<QueryStageSchedulerEvent>,
    ) -> Result<Vec<BoundTask>> {
        let running_jobs = self.task_manager.get_running_job_cache();
        if !running_jobs
            .values()
            .any(|j| j.speculation.is_single_task())
        {
            return Ok(vec![]);
        }

        let mut waiting = vec![];
        let mut placed = vec![];
        let mut unplaced = vec![];
        let mut taken = HashSet::new();
        for (job_id, job_info) in running_jobs.iter() {
            let graph = job_info.execution_graph.read().await;
            let has_waiting_tasks = graph.available_tasks() > 0
                || graph.as_pipelined().is_some_and(|g| g.awaits_placement());
            match job_info.speculation.single_task_vcores {
                None if has_waiting_tasks => waiting.push(&job_info.speculation),
                None => {}
                Some(vcores) if has_waiting_tasks => unplaced.push((job_id, vcores)),
                Some(_) => {
                    let executors = graph.running_tasks();
                    taken.extend(executors.into_iter().map(|task| task.executor_id));
                    placed.push(job_id);
                }
            }
        }
        let outranked = |job_id: &JobId| {
            let speculation = &running_jobs[job_id].speculation;
            waiting.iter().any(|other| !speculation.races_with(other))
        };

        if let Some(job_id) = placed.into_iter().find(|job_id| outranked(job_id)) {
            info!("Cancelling speculative job {job_id}: another query needs its vcores");
            sender
                .post_event(QueryStageSchedulerEvent::JobCancel(job_id.clone()))
                .await?;
        }

        let mut bound = vec![];
        for (job_id, vcores) in unplaced {
            let executor_id = if outranked(job_id) {
                None
            } else {
                let (_, available) = self.executor_manager.placement_candidates().await?;
                pick_executor(&available, &taken, vcores)
            };
            let reservation = executor_id.map(|executor_id| vec![(executor_id, vcores)]);
            let reserved = match &reservation {
                Some(slots) => self.executor_manager.reserve_vcores(slots).await?,
                None => false,
            };
            let Some(reservation) = reservation.filter(|_| reserved) else {
                info!(
                    "Cancelling speculative job {job_id}: no executor has {vcores} spare vcores"
                );
                sender
                    .post_event(QueryStageSchedulerEvent::JobCancel(job_id.clone()))
                    .await?;
                continue;
            };

            let executor_id = reservation[0].0.clone();
            let task = {
                let mut graph = running_jobs[job_id].execution_graph.write().await;
                let session_id = graph.session_id().to_owned();
                graph.fetch_running_stage(&[]).map(|stage| {
                    let partitions = stage.pending.next_slice(usize::MAX);
                    stage.append_task(
                        &session_id,
                        job_id,
                        &executor_id,
                        partitions,
                        vcores,
                    )
                })
            };
            match task {
                Some(task) => {
                    debug!("Placed speculative job {job_id} on executor {executor_id}");
                    taken.insert(executor_id.clone());
                    bound.push((executor_id, task));
                }
                // Ended since the jobs were listed.
                None => self.executor_manager.unbind_tasks(reservation).await?,
            }
        }
        Ok(bound)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::ExecutorSlot;
    use crate::config::SchedulerConfig;
    use crate::scheduler_server::timestamp_millis;
    use crate::test_utils::{
        BlackholeTaskLauncher, aggregation_logical_plan, register_virtual_executor,
        test_cluster_context,
    };
    use ballista_core::config::{
        BALLISTA_SPECULATIVE_RACE_ID, BALLISTA_SPECULATIVE_SINGLE_TASK,
        BALLISTA_SPECULATIVE_VCORES,
    };
    use ballista_core::serde::BallistaCodec;
    use datafusion_proto::protobuf::{LogicalPlanNode, PhysicalPlanNode};
    use tokio::sync::mpsc::Receiver;

    struct Scheduler {
        state: SchedulerState<LogicalPlanNode, PhysicalPlanNode>,
        sender: EventSender<QueryStageSchedulerEvent>,
        events: Receiver<QueryStageSchedulerEvent>,
    }

    impl Scheduler {
        /// A scheduler with one executor per entry of `vcores`.
        async fn new(vcores: &[u32]) -> Self {
            let state = SchedulerState::new_with_task_launcher(
                test_cluster_context(),
                BallistaCodec::default(),
                "localhost:50050".to_owned(),
                Arc::new(SchedulerConfig::default()),
                Arc::new(BlackholeTaskLauncher::default()),
            );
            for (i, vcores) in vcores.iter().enumerate() {
                let id = format!("executor-{i}");
                register_virtual_executor(&state.executor_manager, id, *vcores)
                    .await
                    .unwrap();
            }
            let (tx, events) = tokio::sync::mpsc::channel(100);
            Self {
                state,
                sender: EventSender::new(tx),
                events,
            }
        }

        async fn submit(&self, job: &str, race: &str, single_task: bool) {
            let config = SessionConfig::new_with_ballista()
                .with_target_partitions(4)
                .set_str(BALLISTA_SPECULATIVE_RACE_ID, race)
                .set_bool(BALLISTA_SPECULATIVE_SINGLE_TASK, single_task)
                .set_usize(BALLISTA_SPECULATIVE_VCORES, 4);
            let ctx = self
                .state
                .session_manager
                .create_or_update_session("session", &config)
                .await
                .unwrap();
            let tasks = &self.state.task_manager;
            let job_id = JobId::from(job);
            tasks.queue_job(&job_id, "", timestamp_millis()).unwrap();
            let plan = aggregation_logical_plan(8);
            tasks
                .submit_job(&job_id, "", ctx, &plan, timestamp_millis(), None)
                .await
                .unwrap();
        }

        /// One scheduling pass: places ordinary jobs, then speculative ones.
        /// Returns the placed tasks as (job, executor, vcores).
        async fn pass(&self) -> Vec<(String, String, u32)> {
            let jobs = self.state.task_manager.get_schedulable_job_cache();
            let mut bound = self
                .state
                .executor_manager
                .bind_schedulable_tasks(jobs)
                .await
                .unwrap();
            bound.extend(
                self.state
                    .bind_speculative_jobs(&self.sender)
                    .await
                    .unwrap(),
            );
            bound
                .into_iter()
                .map(|(executor, task)| {
                    (task.key.job_id.to_string(), executor, task.vcores_consumed)
                })
                .collect()
        }

        /// The jobs the passes so far have asked to cancel.
        fn cancelled(&mut self) -> Vec<String> {
            let mut cancelled = vec![];
            while let Ok(event) = self.events.try_recv() {
                match event {
                    QueryStageSchedulerEvent::JobCancel(job) => {
                        cancelled.push(job.to_string())
                    }
                    other => panic!("unexpected event {other:?}"),
                }
            }
            cancelled
        }

        async fn take_vcores(&self, slot: ExecutorSlot) {
            let manager = &self.state.executor_manager;
            assert!(manager.reserve_vcores(&[slot]).await.unwrap());
        }
    }

    fn placed(job: &str, executor: &str) -> (String, String, u32) {
        (job.to_owned(), executor.to_owned(), 4)
    }

    #[tokio::test]
    async fn the_whole_query_is_one_task_on_the_freest_executor() {
        let mut scheduler = Scheduler::new(&[4, 8]).await;
        scheduler.submit("single", "race", true).await;
        assert_eq!(scheduler.pass().await, [placed("single", "executor-1")]);
        assert!(scheduler.pass().await.is_empty());
        assert!(scheduler.cancelled().is_empty());
    }

    #[tokio::test]
    async fn a_single_task_job_that_does_not_fit_is_cancelled_at_once() {
        let mut scheduler = Scheduler::new(&[4]).await;
        scheduler.take_vcores(("executor-0".to_owned(), 1)).await;
        scheduler.submit("single", "race", true).await;
        assert!(scheduler.pass().await.is_empty());
        assert_eq!(scheduler.cancelled(), ["single"]);
    }

    #[tokio::test]
    async fn an_executor_runs_one_single_task_job_at_a_time() {
        let mut scheduler = Scheduler::new(&[16]).await;
        scheduler.submit("first", "race-1", true).await;
        assert_eq!(scheduler.pass().await.len(), 1);
        scheduler.submit("second", "race-2", true).await;
        assert!(scheduler.pass().await.is_empty());
        assert_eq!(scheduler.cancelled(), ["second"]);
    }

    #[tokio::test]
    async fn a_running_single_task_job_yields_to_other_queries() {
        let mut scheduler = Scheduler::new(&[4]).await;
        scheduler.submit("single", "race", true).await;
        assert_eq!(scheduler.pass().await.len(), 1);

        scheduler.submit("other", "", false).await;
        assert!(scheduler.pass().await.is_empty());
        assert_eq!(scheduler.cancelled(), ["single"]);
    }

    #[tokio::test]
    async fn a_running_single_task_job_does_not_yield_to_its_own_query() {
        let mut scheduler = Scheduler::new(&[4]).await;
        scheduler.submit("single", "race", true).await;
        assert_eq!(scheduler.pass().await.len(), 1);

        scheduler.submit("distributed", "race", false).await;
        assert!(scheduler.pass().await.is_empty());
        assert!(scheduler.cancelled().is_empty());
    }

    #[tokio::test]
    async fn other_queries_are_placed_before_single_task_jobs() {
        let mut scheduler = Scheduler::new(&[4]).await;
        scheduler.submit("single", "race", true).await;
        scheduler.submit("other", "", false).await;
        let jobs = scheduler.pass().await;
        assert_eq!(jobs, [placed("other", "executor-0")]);
        assert_eq!(scheduler.cancelled(), ["single"]);
    }
}
