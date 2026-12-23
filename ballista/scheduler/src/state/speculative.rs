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

use crate::cluster::{BoundTask, ExecutorSlot};
use crate::planner::{DistributedPlanner, create_shuffle_writer_with_config};
use crate::scheduler_server::event::QueryStageSchedulerEvent;
use crate::state::SchedulerState;
use crate::state::execution_graph::ExecutionGraph;
use crate::state::execution_stage::ExecutionStage;
use crate::state::task_manager::JobInfoCache;
use ballista_core::JobId;
use ballista_core::error::{BallistaError, Result};
use ballista_core::event_loop::EventSender;
use ballista_core::execution_plans::ShuffleWriter;
use ballista_core::extension::SessionConfigExt;
use ballista_core::serde::protobuf::{AvailableVcores, job_status::Status};
use datafusion::config::{ConfigOptions, OptimizerOptions};
use datafusion::datasource::physical_plan::FileScanConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::context::SessionState;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion_proto::logical_plan::AsLogicalPlan;
use datafusion_proto::physical_plan::AsExecutionPlan;
use log::{debug, error, info};
use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A job's part in a speculative query.
#[derive(Debug, Clone, Default)]
pub(crate) struct Speculation {
    /// Shared by the two jobs of one query, and `None` for any other job.
    race_id: Option<String>,
    /// Vcores the job's only task takes, if this is the single-task job.
    single_task_vcores: Option<u32>,
    /// Whether the single-task job reads more bytes of files than
    /// `ballista.execution.speculative.max_input_bytes` allows.
    over_input_limit: bool,
    /// Set once the job's cancellation has been posted. Several passes can run
    /// before that event is handled.
    cancelled: Arc<AtomicBool>,
}

impl Speculation {
    pub(crate) fn of(graph: &dyn ExecutionGraph) -> Self {
        let config = graph.session_config().ballista_config();
        let single_task = config.speculative_single_task();
        let over_input_limit = single_task
            && config.speculative_max_input_bytes().is_some_and(|limit| {
                let plans = graph.stages().values().map(|stage| stage.plan());
                input_file_bytes(plans) > limit
            });
        Self {
            race_id: config.speculative_race_id(),
            single_task_vcores: single_task.then(|| config.speculative_vcores() as u32),
            over_input_limit,
            cancelled: Arc::default(),
        }
    }

    pub(crate) fn is_single_task(&self) -> bool {
        self.single_task_vcores.is_some()
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    async fn cancel(
        &self,
        job_id: &JobId,
        sender: &EventSender<QueryStageSchedulerEvent>,
    ) {
        self.cancelled.store(true, Ordering::Relaxed);
        let event = QueryStageSchedulerEvent::JobCancel(job_id.clone());
        if let Err(e) = sender.post_event(event).await {
            error!("Failed to cancel speculative job {job_id}: {e}");
        }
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

/// Total size of the files that `plans` scan. A file read by several scans
/// counts once. A file split into byte ranges counts the distinct ranges read,
/// at most its size. Each range counts in full, whatever columns or row groups
/// are read in it.
fn input_file_bytes<'a>(plans: impl IntoIterator<Item = &'a dyn ExecutionPlan>) -> u64 {
    let mut files = HashMap::new();
    for plan in plans {
        collect_file_ranges(plan, &mut files);
    }
    files
        .into_values()
        .map(|(size, ranges): (u64, HashSet<(i64, i64)>)| {
            let read = ranges
                .iter()
                .map(|(start, end)| (end - start).max(0) as u64);
            read.sum::<u64>().min(size)
        })
        .sum()
}

/// Adds the byte ranges each file scan in `plan` reads to `files`, keyed by
/// object store and path, next to the file's size.
fn collect_file_ranges(
    plan: &dyn ExecutionPlan,
    files: &mut HashMap<String, (u64, HashSet<(i64, i64)>)>,
) {
    if let Some(exec) = plan.downcast_ref::<DataSourceExec>() {
        let source: &dyn Any = exec.data_source().as_ref();
        if let Some(config) = source.downcast_ref::<FileScanConfig>() {
            for file in config.file_groups.iter().flat_map(|group| group.files()) {
                let size = file.object_meta.size;
                let range = match &file.range {
                    Some(range) => (range.start, range.end),
                    None => (0, size as i64),
                };
                let path =
                    format!("{}{}", config.object_store_url, file.object_meta.location);
                let (_, ranges) = files.entry(path).or_insert((size, HashSet::new()));
                ranges.insert(range);
            }
        }
    }
    for child in plan.children() {
        collect_file_ranges(child.as_ref(), files);
    }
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

/// The jobs whose tasks may go to any free vcore: all but the single-task ones.
pub(crate) fn without_single_task_jobs(
    running_jobs: &Arc<HashMap<JobId, JobInfoCache>>,
) -> Arc<HashMap<JobId, JobInfoCache>> {
    let mut jobs = Arc::clone(running_jobs);
    if jobs.values().any(|job| job.speculation.is_single_task()) {
        Arc::make_mut(&mut jobs).retain(|_, job| !job.speculation.is_single_task());
    }
    jobs
}

/// Whether `graph` has work that waits for vcores once every free one has been
/// offered to it. A resolved stage counts: it is only left resolved when the
/// vcores ran out before the pass reached it. A pipelined job is placed as a
/// whole instead.
fn waits_for_vcores(graph: &dyn ExecutionGraph) -> bool {
    if let Some(pipelined) = graph.as_pipelined() {
        return pipelined.awaits_placement();
    }
    graph.available_tasks() > 0
        || graph
            .stages()
            .values()
            .any(|stage| matches!(stage, ExecutionStage::Resolved(_)))
}

impl<T: 'static + AsLogicalPlan, U: 'static + AsExecutionPlan> SchedulerState<T, U> {
    /// Places the single-task jobs that fit in the vcores left over by every
    /// other job, returning their tasks to launch, and cancels those that do not
    /// fit or that hold vcores another query waits for.
    ///
    /// One running job is cancelled at a time. Its vcores come back with the
    /// cancellation, which also starts the next pass.
    pub(crate) async fn bind_speculative_jobs(
        &self,
        running_jobs: &HashMap<JobId, JobInfoCache>,
        sender: &EventSender<QueryStageSchedulerEvent>,
    ) -> Vec<BoundTask> {
        if !running_jobs
            .values()
            .any(|j| j.speculation.is_single_task())
        {
            return vec![];
        }

        let mut waiting = vec![];
        let mut placed = vec![];
        let mut unplaced = vec![];
        let mut taken = HashSet::new();
        for (job_id, job) in running_jobs {
            let graph = job.execution_graph.read().await;
            // A job that has ended stays listed until its last event is handled.
            if !matches!(graph.status().status, Some(Status::Running(_))) {
                continue;
            }
            let waits = waits_for_vcores(graph.as_ref());
            match job.speculation.single_task_vcores {
                None if waits => waiting.push(&job.speculation),
                None => {}
                Some(vcores) if waits => unplaced.push((job_id, job, vcores)),
                Some(_) => {
                    let tasks = graph.running_tasks().into_iter();
                    taken.extend(tasks.map(|task| task.executor_id));
                    placed.push((job_id, job));
                }
            }
        }
        let outranked =
            |job: &JobInfoCache| waiting.iter().any(|w| !job.speculation.races_with(w));

        let freeing_vcores = placed.iter().any(|(_, j)| j.speculation.is_cancelled());
        if !freeing_vcores
            && let Some((job_id, job)) = placed.iter().find(|(_, job)| outranked(job))
        {
            info!("Cancelling speculative job {job_id}: another query needs its vcores");
            job.speculation.cancel(job_id, sender).await;
        }

        let mut bound = vec![];
        for (job_id, job, vcores) in unplaced {
            if job.speculation.is_cancelled() {
                continue;
            }
            if job.speculation.over_input_limit {
                info!("Cancelling speculative job {job_id}: it reads too many bytes");
                job.speculation.cancel(job_id, sender).await;
                continue;
            }
            let slot = if outranked(job) {
                None
            } else {
                self.reserve_for_single_task(&taken, vcores).await
            };
            let Some(slot) = slot else {
                info!(
                    "Cancelling speculative job {job_id}: no executor has {vcores} spare vcores"
                );
                job.speculation.cancel(job_id, sender).await;
                continue;
            };

            let executor_id = slot.0.clone();
            let task = {
                let mut graph = job.execution_graph.write().await;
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
                None => {
                    if let Err(e) = self.executor_manager.unbind_tasks(vec![slot]).await {
                        error!("Failed to release the vcores of job {job_id}: {e}");
                    }
                }
            }
        }
        bound
    }

    /// Reserves `vcores` on an executor for a single-task job, or returns `None`
    /// if none has them to spare.
    async fn reserve_for_single_task(
        &self,
        taken: &HashSet<String>,
        vcores: u32,
    ) -> Option<ExecutorSlot> {
        let reserve = async {
            let (_, available) = self.executor_manager.placement_candidates().await?;
            let Some(executor_id) = pick_executor(&available, taken, vcores) else {
                return Ok(None);
            };
            let slot = (executor_id, vcores);
            let reserved = self
                .executor_manager
                .reserve_vcores(std::slice::from_ref(&slot))
                .await?;
            Ok::<_, BallistaError>(reserved.then_some(slot))
        };
        reserve.await.unwrap_or_else(|e| {
            error!("Failed to reserve vcores for a speculative job: {e}");
            None
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SchedulerConfig;
    use crate::scheduler_server::timestamp_millis;
    use crate::test_utils::{
        BlackholeTaskLauncher, aggregation_logical_plan, mock_completed_task,
        register_virtual_executor, test_cluster_context,
    };
    use ballista_core::config::{
        BALLISTA_ADAPTIVE_PLANNER_ENABLED, BALLISTA_SPECULATIVE_RACE_ID,
        BALLISTA_SPECULATIVE_SINGLE_TASK, BALLISTA_SPECULATIVE_VCORES,
    };
    use ballista_core::serde::BallistaCodec;
    use datafusion::prelude::SessionConfig;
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
                .set_usize(BALLISTA_SPECULATIVE_VCORES, 4)
                // The adaptive planner ends a query over empty input early.
                .set_bool(BALLISTA_ADAPTIVE_PLANNER_ENABLED, false);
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

        async fn bind(&self) -> Vec<BoundTask> {
            let jobs = self.state.task_manager.get_running_job_cache();
            let mut bound = self
                .state
                .executor_manager
                .bind_schedulable_tasks(without_single_task_jobs(&jobs))
                .await
                .unwrap();
            bound.extend(self.state.bind_speculative_jobs(&jobs, &self.sender).await);
            bound
        }

        /// Reports `tasks` as successful, as their executors would.
        async fn complete(&self, tasks: Vec<BoundTask>) {
            for (executor_id, task) in tasks {
                let freed = (executor_id.clone(), task.vcores_consumed);
                let status = mock_completed_task(task, &executor_id);
                let state = &self.state;
                state
                    .update_task_statuses(&executor_id, vec![status])
                    .await
                    .unwrap();
                state
                    .executor_manager
                    .unbind_tasks(vec![freed])
                    .await
                    .unwrap();
            }
        }

        /// One scheduling pass: places ordinary jobs, then speculative ones.
        /// Returns the placed tasks as (job, executor, vcores).
        async fn pass(&self) -> Vec<(String, String, u32)> {
            self.bind()
                .await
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

    /// A pass can run between a job's last task and the event that ends the job.
    #[tokio::test]
    async fn a_finished_single_task_job_is_not_cancelled() {
        let mut scheduler = Scheduler::new(&[4]).await;
        scheduler.submit("single", "race", true).await;
        let tasks = scheduler.bind().await;
        scheduler.complete(tasks).await;

        scheduler.submit("first", "", false).await;
        scheduler.submit("second", "", false).await;
        assert_eq!(scheduler.pass().await.len(), 1);
        assert!(scheduler.cancelled().is_empty());
    }

    #[tokio::test]
    async fn passes_before_a_cancellation_is_handled_do_not_repeat_it() {
        let mut scheduler = Scheduler::new(&[4, 4]).await;
        scheduler.submit("single-1", "race-1", true).await;
        scheduler.submit("single-2", "race-2", true).await;
        assert_eq!(scheduler.pass().await.len(), 2);

        scheduler.submit("other", "", false).await;
        for _ in 0..8 {
            assert!(scheduler.pass().await.is_empty());
        }
        assert_eq!(scheduler.cancelled().len(), 1);
    }

    #[tokio::test]
    async fn a_refused_single_task_job_is_not_placed_later() {
        let mut scheduler = Scheduler::new(&[4]).await;
        let slot = ("executor-0".to_owned(), 4);
        scheduler.take_vcores(slot.clone()).await;
        scheduler.submit("single", "race", true).await;
        assert!(scheduler.pass().await.is_empty());

        let manager = &scheduler.state.executor_manager;
        manager.unbind_tasks(vec![slot]).await.unwrap();
        assert!(scheduler.pass().await.is_empty());
        assert_eq!(scheduler.cancelled(), ["single"]);
    }

    /// A stage whose input has just finished is resolved, not yet running, when
    /// the vcores its input freed have already gone to another job.
    #[tokio::test]
    async fn a_stage_that_became_ready_counts_as_waiting() {
        let mut scheduler = Scheduler::new(&[4, 4, 4]).await;
        scheduler.submit("other", "", false).await;
        let first_stage = scheduler.bind().await;
        assert_eq!(first_stage.len(), 2);
        scheduler.submit("single", "race", true).await;
        assert_eq!(scheduler.pass().await.len(), 1);

        // The vcores are not given back, as if another job had taken them.
        for (executor_id, task) in first_stage {
            let status = mock_completed_task(task, &executor_id);
            scheduler
                .state
                .update_task_statuses(&executor_id, vec![status])
                .await
                .unwrap();
        }
        let jobs = scheduler.state.task_manager.get_running_job_cache();
        let graph = jobs[&JobId::from("other")].execution_graph.read().await;
        assert_eq!(graph.available_tasks(), 0);
        drop(graph);

        assert!(scheduler.pass().await.is_empty());
        assert_eq!(scheduler.cancelled(), ["single"]);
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

    #[test]
    fn a_file_scanned_twice_counts_once() {
        use crate::test_utils::scan_with_file_groups;
        use datafusion::physical_plan::union::UnionExec;

        let scan = scan_with_file_groups(3);
        assert_eq!(input_file_bytes([scan.as_ref()]), 300);
        // Both scans read file0 and file1.
        let union = UnionExec::try_new(vec![scan, scan_with_file_groups(2)]).unwrap();
        assert_eq!(input_file_bytes([union.as_ref()]), 300);
    }

    #[test]
    fn files_in_different_stores_count_apart() {
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::datasource::listing::PartitionedFile;
        use datafusion::datasource::physical_plan::{
            FileGroup, FileScanConfigBuilder, ParquetSource,
        };
        use datafusion::execution::object_store::ObjectStoreUrl;
        use datafusion::physical_plan::union::UnionExec;

        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let scan = |store: &str| -> Arc<dyn ExecutionPlan> {
            let config = FileScanConfigBuilder::new(
                ObjectStoreUrl::parse(store).unwrap(),
                Arc::new(ParquetSource::new(Arc::clone(&schema))),
            )
            .with_file_group(FileGroup::new(vec![PartitionedFile::new(
                "data/part-0.parquet",
                100,
            )]))
            .build();
            DataSourceExec::from_data_source(config)
        };
        let union = UnionExec::try_new(vec![scan("s3://a"), scan("s3://b")]).unwrap();
        assert_eq!(input_file_bytes([union.as_ref()]), 200);
    }

    #[test]
    fn a_file_split_into_ranges_counts_once() {
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::datasource::listing::PartitionedFile;
        use datafusion::datasource::physical_plan::{
            FileGroup, FileScanConfigBuilder, ParquetSource,
        };
        use datafusion::execution::object_store::ObjectStoreUrl;

        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let range = |start, end| {
            FileGroup::new(vec![
                PartitionedFile::new("big.parquet", 1000).with_range(start, end),
            ])
        };
        let config = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParquetSource::new(schema)),
        )
        .with_file_group(range(0, 400))
        .with_file_group(range(400, 1000))
        .build();
        let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
        assert_eq!(input_file_bytes([scan.as_ref()]), 1000);
    }
}
