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

use std::time::Duration;

use ballista_core::JobId;
use ballista_core::config::TaskDelivery;
use ballista_core::error::BallistaError;
use ballista_core::error::Result;
use ballista_core::serde::protobuf;
use ballista_core::serde::protobuf::ExecutorMetric;
use ballista_core::serde::protobuf::executor_metric::Metric;
use log::trace;

use crate::cluster::{BoundTask, ClusterState, ClusterStateEventStream, ExecutorSlot};
use crate::config::SchedulerConfig;

use crate::state::execution_graph::RunningTaskInfo;
use crate::state::executor_stream::{CommandItem, ExecutorStream};
use crate::state::task_manager::JobInfoCache;
use ballista_core::extension::SessionConfigExt;
use ballista_core::serde::protobuf::executor_grpc_client::ExecutorGrpcClient;
use ballista_core::serde::protobuf::{
    CancelTasksParams, CancelTasksResult, ExecutorHeartbeat, LaunchMultiTaskParams,
    LaunchMultiTaskResult, MultiTaskDefinition, RemoveJobDataParams, StopExecutorParams,
    executor_command, executor_command_reply, executor_status,
};
use ballista_core::serde::scheduler::{ExecutorData, ExecutorMetadata};

use ballista_core::utils::{
    GrpcClientConfig, create_grpc_client_endpoint, get_time_before,
};

use dashmap::DashMap;
use log::{debug, error, info, warn};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tonic::transport::Channel;

type ExecutorClients = Arc<DashMap<String, ExecutorGrpcClient<Channel>>>;
type ExecutorStreams = Arc<DashMap<String, Arc<ExecutorStream>>>;

/// How the scheduler reaches one executor: by calling its `ExecutorGrpc`
/// server, or down the stream the executor opened.
enum ExecutorConnection {
    Rpc(ExecutorGrpcClient<Channel>),
    Stream(Arc<ExecutorStream>),
}

impl ExecutorConnection {
    async fn launch_multi_task(
        &mut self,
        params: LaunchMultiTaskParams,
    ) -> Result<LaunchMultiTaskResult> {
        match self {
            Self::Rpc(client) => Ok(client.launch_multi_task(params).await?.into_inner()),
            Self::Stream(stream) => {
                match stream
                    .call(executor_command::Command::LaunchMultiTask(params))
                    .await?
                {
                    executor_command_reply::Result::LaunchMultiTask(result) => Ok(result),
                    other => Err(unexpected_reply(other)),
                }
            }
        }
    }

    async fn cancel_tasks(
        &mut self,
        params: CancelTasksParams,
    ) -> Result<CancelTasksResult> {
        match self {
            Self::Rpc(client) => Ok(client.cancel_tasks(params).await?.into_inner()),
            Self::Stream(stream) => {
                match stream
                    .call(executor_command::Command::CancelTasks(params))
                    .await?
                {
                    executor_command_reply::Result::CancelTasks(result) => Ok(result),
                    other => Err(unexpected_reply(other)),
                }
            }
        }
    }

    async fn remove_job_data(&mut self, params: RemoveJobDataParams) -> Result<()> {
        match self {
            Self::Rpc(client) => {
                client.remove_job_data(params).await?;
                Ok(())
            }
            Self::Stream(stream) => {
                match stream
                    .call(executor_command::Command::RemoveJobData(params))
                    .await?
                {
                    executor_command_reply::Result::RemoveJobData(_) => Ok(()),
                    other => Err(unexpected_reply(other)),
                }
            }
        }
    }

    async fn stop_executor(&mut self, params: StopExecutorParams) -> Result<()> {
        match self {
            Self::Rpc(client) => {
                client.stop_executor(params).await?;
                Ok(())
            }
            Self::Stream(stream) => {
                match stream
                    .call(executor_command::Command::StopExecutor(params))
                    .await?
                {
                    executor_command_reply::Result::StopExecutor(_) => Ok(()),
                    other => Err(unexpected_reply(other)),
                }
            }
        }
    }
}

fn unexpected_reply(reply: executor_command_reply::Result) -> BallistaError {
    BallistaError::Internal(format!("unexpected reply from executor: {reply:?}"))
}

/// Manages executor lifecycle and communication for the Ballista scheduler.
///
/// The `ExecutorManager` is responsible for:
/// - Registering and removing executors
/// - Tracking executor health via heartbeats
/// - Binding tasks to available executor slots
/// - Launching tasks on executors
/// - Cleaning up job data on executors
#[derive(Clone)]
pub struct ExecutorManager {
    /// Cluster state for tracking executor registration and vcores.
    cluster_state: Arc<dyn ClusterState>,
    /// Scheduler configuration.
    config: Arc<SchedulerConfig>,
    /// Cached gRPC clients for communicating with executors.
    clients: ExecutorClients,
    /// Open streams of executors that use stream delivery, by executor id.
    streams: ExecutorStreams,
    /// Set once the scheduler shuts down: no stream is attached after that.
    streams_closed: Arc<std::sync::atomic::AtomicBool>,
    /// How each executor receives tasks, when the scheduler accepts more than
    /// one mode. An executor missing here uses the mode of the scheduling
    /// policy.
    deliveries: Arc<DashMap<String, TaskDelivery>>,
    /// The process incarnation each stream executor sent in its hello.
    incarnations: Arc<DashMap<String, String>>,
    /// Per-executor tasks to cancel, for pull executors, sent on their next
    /// poll.
    pending_cancels: Arc<DashMap<String, Vec<protobuf::RunningTaskInfo>>>,
    /// Per-executor pending cleanups: job id -> stage ids to remove
    /// (empty stage ids ⇒ remove the whole job dir).
    pending_cleanup_jobs: Arc<DashMap<String, HashMap<JobId, Vec<u32>>>>,
    /// Configuration for gRPC client connections.
    grpc_client_config: GrpcClientConfig,
}

impl ExecutorManager {
    /// Creates a new `ExecutorManager` with the given cluster state and configuration.
    pub(crate) fn new(
        cluster_state: Arc<dyn ClusterState>,
        config: Arc<SchedulerConfig>,
    ) -> Self {
        // Prefer an explicit override_config_producer if the embedder wired one,
        // so a full BallistaConfig (with all its grpc-client knobs) still takes
        // precedence. Otherwise, use `default()` but override
        // `max_message_size` from the scheduler's `grpc_client_max_message_size`
        // CLI flag so users can raise the ceiling for outbound task-assignment
        // RPCs without having to write a config-producer in Rust.
        let grpc_client_config =
            if let Some(config_producer) = &config.override_config_producer {
                let session_config = config_producer();
                let ballista_config = session_config.ballista_config();
                GrpcClientConfig::from(&ballista_config)
            } else {
                GrpcClientConfig {
                    max_message_size: config.grpc_client_max_message_size as usize,
                    ..GrpcClientConfig::default()
                }
            };
        Self {
            cluster_state,
            config,
            clients: Default::default(),
            streams: Default::default(),
            deliveries: Default::default(),
            incarnations: Default::default(),
            streams_closed: Default::default(),
            pending_cancels: Default::default(),
            pending_cleanup_jobs: Default::default(),
            grpc_client_config,
        }
    }

    /// Initializes the executor manager and underlying cluster state.
    pub async fn init(&self) -> Result<()> {
        self.cluster_state.init().await?;

        Ok(())
    }

    /// Returns a stream of cluster state events from the configured state backend.
    pub async fn cluster_state_events(&self) -> Result<ClusterStateEventStream> {
        self.cluster_state.cluster_state_events().await
    }

    /// Binds ready-to-run tasks from active jobs to available executor slots.
    ///
    /// Returns a list of bound tasks that can be launched on executors.
    pub async fn bind_schedulable_tasks(
        &self,
        running_jobs: Arc<HashMap<JobId, JobInfoCache>>,
    ) -> Result<Vec<BoundTask>> {
        if running_jobs.is_empty() {
            debug!("There's no active jobs for binding tasks");
            return Ok(vec![]);
        }
        let alive_executors = self.get_alive_executors();
        if alive_executors.is_empty() {
            warn!("There are no alive executors to bind tasks");
            return Ok(vec![]);
        }
        self.cluster_state
            .bind_schedulable_tasks(
                self.config.task_distribution.clone(),
                running_jobs,
                Some(alive_executors),
            )
            .await
    }

    /// Returns reserved vcores to the pool of available slots.
    ///
    /// This operation is atomic: either all slots are returned or none are.
    pub async fn unbind_tasks(&self, executor_slots: Vec<ExecutorSlot>) -> Result<()> {
        self.cluster_state.unbind_tasks(executor_slots).await
    }

    /// The executors a pipelined job can be placed on, keyed by id: every
    /// alive executor the scheduler pushes tasks to, with its metadata and
    /// current free vcores. Pull executors are left out: they keep no vcore
    /// inventory, so counting their vcores would make a job wait for room
    /// that never frees.
    pub(crate) async fn placement_candidates(
        &self,
    ) -> Result<(
        HashMap<String, ExecutorMetadata>,
        Vec<protobuf::AvailableVcores>,
    )> {
        let alive = self.get_alive_executors();
        let metadata = self
            .cluster_state
            .registered_executor_metadata()
            .await
            .into_iter()
            .filter(|metadata| alive.contains(&metadata.id))
            .filter(|metadata| self.delivery_of(&metadata.id) != TaskDelivery::Pull)
            .map(|metadata| (metadata.id.clone(), metadata))
            .collect();
        let available = self.cluster_state.available_vcores(Some(&alive)).await?;
        Ok((metadata, available))
    }

    /// Takes the given vcores from their executors all at once, or none at
    /// all. Returns whether the reservation was made.
    pub(crate) async fn reserve_vcores(
        &self,
        reservation: &[ExecutorSlot],
    ) -> Result<bool> {
        self.cluster_state.reserve_vcores(reservation).await
    }

    /// Sends RPC requests to executors to cancel the specified running tasks.
    pub async fn cancel_running_tasks(&self, tasks: Vec<RunningTaskInfo>) -> Result<()> {
        let mut tasks_to_cancel: HashMap<String, Vec<protobuf::RunningTaskInfo>> =
            Default::default();

        for task_info in tasks {
            let infos = tasks_to_cancel.entry(task_info.executor_id).or_default();
            infos.push(protobuf::RunningTaskInfo {
                task_id: task_info.task_id as u32,
                job_id: task_info.job_id.into(),
                stage_id: task_info.stage_id as u32,
            });
        }

        // A pull executor has no server to call; it learns of its cancelled
        // tasks on its next poll.
        tasks_to_cancel.retain(|executor_id, infos| {
            if self.delivery_of(executor_id) != TaskDelivery::Pull {
                return true;
            }
            self.pending_cancels
                .entry(executor_id.clone())
                .or_default()
                .append(infos);
            false
        });

        let executor_manager = self.clone();
        tokio::spawn(async move {
            for (executor_id, infos) in tasks_to_cancel {
                if let Ok(mut client) =
                    executor_manager.get_connection(&executor_id).await
                {
                    if let Err(e) = client
                        .cancel_tasks(CancelTasksParams { task_infos: infos })
                        .await
                    {
                        error!(
                            "Fail to cancel tasks for executor ID {executor_id} due to {e:?}"
                        );
                    }
                } else {
                    error!(
                        "Failed to get client for executor ID {executor_id} to cancel tasks"
                    )
                }
            }
        });

        Ok(())
    }

    /// Send rpc to Executors to clean up the job data by delayed clean_up_interval seconds
    pub(crate) fn clean_up_job_data_delayed(
        &self,
        job_id: JobId,
        clean_up_interval: u64,
    ) {
        if clean_up_interval == 0 {
            info!(
                "The interval is 0 and the clean up for job data {job_id} will not triggered"
            );
            return;
        }

        let executor_manager = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(clean_up_interval)).await;
            executor_manager
                .clean_up_job_data_inner(job_id, vec![])
                .await;
        });
    }

    /// Sends RPC requests to executors to clean up job data in a spawned task.
    pub fn clean_up_job_data(&self, job_id: JobId) {
        let executor_manager = self.clone();
        tokio::spawn(async move {
            executor_manager
                .clean_up_job_data_inner(job_id, vec![])
                .await;
        });
    }

    /// Immediately reclaim intermediate-stage shuffle data for a successful job,
    /// retaining the rest of the job dir (e.g. the final-stage output) for the
    /// existing delayed whole-job cleanup. No-op if `remove_stage_ids` is empty.
    ///
    /// Contract: call this AT MOST ONCE per job, passing the complete set of
    /// intermediate stage ids. It is not designed for per-stage invocation.
    /// In poll-based scheduling the pending-cleanup value is a `Vec<u32>` keyed
    /// by job, and `HashMap::insert` REPLACES on key collision (it does not
    /// merge). One intermediate call followed by the delayed whole-job cleanup
    /// (empty `remove_stage_ids`) is correct: the empty/whole-job entry
    /// supersedes and removes the entire job dir. But two DISTINCT partial calls
    /// for the same job before the executor polls would drop the earlier stage
    /// ids. Do not "fix" this by merging/extending: an empty vec means "remove
    /// the whole job dir", so extending could never represent whole-job
    /// supersession.
    pub(crate) fn clean_up_intermediate_job_data(
        &self,
        job_id: JobId,
        remove_stage_ids: Vec<u32>,
    ) {
        if remove_stage_ids.is_empty() {
            return;
        }
        let executor_manager = self.clone();
        tokio::spawn(async move {
            executor_manager
                .clean_up_job_data_inner(job_id, remove_stage_ids)
                .await;
        });
    }

    /// 1. Push strategy: Send rpc to Executors to clean up the job data
    /// 2. Poll strategy: Save cleanup job ids and send them to executors
    ///
    /// `remove_stage_ids` empty ⇒ remove the whole job dir; non-empty ⇒ remove
    /// only those stage subdirs.
    async fn clean_up_job_data_inner(&self, job_id: JobId, remove_stage_ids: Vec<u32>) {
        let alive_executors = self.get_alive_executors();

        for executor in alive_executors {
            let job_id_clone = job_id.to_owned().into_inner();

            if self.delivery_of(&executor) != TaskDelivery::Pull {
                if let Ok(mut client) = self.get_connection(&executor).await {
                    let remove_stage_ids = remove_stage_ids.clone();
                    tokio::spawn(async move {
                        if let Err(err) = client
                            .remove_job_data(RemoveJobDataParams {
                                job_id: job_id_clone,
                                remove_stage_ids,
                            })
                            .await
                        {
                            warn!(
                                "Failed to call remove_job_data on Executor {executor} due to {err:?}"
                            )
                        }
                    });
                } else {
                    warn!("Failed to get client for Executor {executor}")
                }
            } else {
                self.pending_cleanup_jobs
                    .entry(executor)
                    .or_default()
                    .insert(job_id.clone(), remove_stage_ids.clone());
            }
        }
    }

    /// Returns a list of all executors, the timestamp of the last recorded hearbeat and metrics received from it
    pub async fn get_executors_state(
        &self,
    ) -> Result<Vec<(ExecutorMetadata, Option<Duration>, Vec<ExecutorMetric>)>> {
        let mut state = vec![];
        for metadata in self.cluster_state.registered_executor_metadata().await {
            let heartbeat = self.cluster_state.get_executor_heartbeat(&metadata.id);
            let duration = heartbeat
                .as_ref()
                .map(|hb| hb.timestamp)
                .map(Duration::from_secs);
            let mut metrics = heartbeat
                .as_ref()
                .map(|hb| hb.metrics.clone())
                .unwrap_or_default();

            if let Some(hb) = &heartbeat {
                metrics.push(ExecutorMetric {
                    metric: Some(Metric::PeakPhysicalMemory(
                        hb.peak_proc_physical_memory,
                    )),
                });
                metrics.push(ExecutorMetric {
                    metric: Some(Metric::PeakVirtualMemory(hb.peak_proc_virtual_memory)),
                });
            }

            state.push((metadata, duration, metrics));
        }
        Ok(state)
    }

    /// Returns executor metadata for the provided executor ID.
    ///
    /// Returns an error if the executor does not exist.
    pub async fn get_executor_metadata(
        &self,
        executor_id: &str,
    ) -> Result<ExecutorMetadata> {
        self.cluster_state.get_executor_metadata(executor_id).await
    }

    /// Return executor latest hearbeat, or None if not found
    pub fn get_executor_hearbeat(&self, executor_id: &str) -> Option<ExecutorHeartbeat> {
        self.cluster_state.get_executor_heartbeat(executor_id)
    }

    /// Saves executor metadata for pull-based task scheduling.
    ///
    /// For push-based scheduling, use [`Self::register_executor`] instead.
    pub async fn save_executor_metadata(&self, metadata: ExecutorMetadata) -> Result<()> {
        trace!(
            "save executor metadata {} with {} vcores (pull-based registration)",
            metadata.id, metadata.specification.vcores
        );
        self.cluster_state.save_executor_metadata(metadata).await
    }

    /// Registers the executor with the scheduler for push-based task scheduling.
    ///
    /// This saves both the executor metadata and vcore inventory to persistent state.
    /// For pull-based scheduling, use [`Self::save_executor_metadata`] instead.
    pub async fn register_executor(
        &self,
        metadata: ExecutorMetadata,
        specification: ExecutorData,
    ) -> Result<()> {
        debug!(
            "registering executor {} with {} vcores (push-based registration)",
            metadata.id, specification.total_vcores
        );

        // A stream executor has no server to dial; its open stream is the
        // proof that the scheduler can reach it.
        if !self.streams.contains_key(&metadata.id) {
            ExecutorManager::test_connectivity(&metadata).await?;
        }

        self.cluster_state
            .register_executor(metadata, specification)
            .await?;

        Ok(())
    }

    /// Removes the executor from the cluster state.
    pub async fn remove_executor(
        &self,
        executor_id: &str,
        reason: Option<String>,
    ) -> Result<()> {
        info!("Removing executor {executor_id}: {reason:?}");
        // Drop the cached client, and close the executor's stream if it has
        // one. An executor that is still alive reconnects and registers again.
        self.clients.remove(executor_id);
        self.deliveries.remove(executor_id);
        self.incarnations.remove(executor_id);
        self.pending_cancels.remove(executor_id);
        if let Some((_, stream)) = self.streams.remove(executor_id) {
            stream.close();
        }
        self.cluster_state.remove_executor(executor_id).await
    }

    /// Sends a stop request to the specified executor.
    pub async fn stop_executor(&self, executor_id: &str, stop_reason: String) {
        let executor_id = executor_id.to_string();
        // A stream executor's stop is queued before this returns, so it still
        // goes out if the executor is removed and its stream closed right
        // after. Dialing an RPC executor runs on its own task, so a dead
        // executor doesn't hold up the caller for the connect timeout.
        let stream = self
            .streams
            .get(&executor_id)
            .map(|stream| stream.value().clone());
        if let Some(stream) = stream {
            if let Err(error) = stream.notify(executor_command::Command::StopExecutor(
                StopExecutorParams {
                    executor_id: executor_id.clone(),
                    reason: stop_reason,
                    force: true,
                },
            )) {
                warn!("Failed to send stop_executor to Executor {executor_id}: {error}");
            }
            return;
        }
        let manager = self.clone();
        tokio::task::spawn(async move {
            manager.stop_executor_by_rpc(executor_id, stop_reason).await
        });
    }

    async fn stop_executor_by_rpc(&self, executor_id: String, stop_reason: String) {
        match self.get_connection(&executor_id).await {
            Ok(ExecutorConnection::Stream(stream)) => {
                if let Err(error) = stream.notify(
                    executor_command::Command::StopExecutor(StopExecutorParams {
                        executor_id: executor_id.clone(),
                        reason: stop_reason,
                        force: true,
                    }),
                ) {
                    warn!(
                        "Failed to send stop_executor to Executor {executor_id}: {error}"
                    );
                }
            }
            Ok(mut client) => {
                if let Err(error) = client
                    .stop_executor(StopExecutorParams {
                        executor_id: executor_id.to_string(),
                        reason: stop_reason,
                        force: true,
                    })
                    .await
                {
                    warn!("Failed to send stop_executor rpc due to, {error}");
                }
            }
            Err(_) => {
                warn!(
                    "Executor is already dead, failed to connect to Executor {executor_id}"
                );
            }
        }
    }

    /// Launches multiple tasks on the specified executor.
    ///
    /// `Ok` means the RPC was dispatched; the returned set holds job IDs the
    /// executor rejected (could not decode) and failed individually. `Err` is
    /// only returned for a transport-level failure of the whole RPC.
    pub async fn launch_multi_task(
        &self,
        executor_id: &str,
        multi_tasks: Vec<MultiTaskDefinition>,
        scheduler_endpoint: String,
    ) -> Result<HashSet<JobId>> {
        let mut client = self.get_connection(executor_id).await?;
        let res = client
            .launch_multi_task(LaunchMultiTaskParams {
                multi_tasks,
                scheduler_endpoint,
            })
            .await?;

        Ok(res.failed_jobs.into_iter().map(JobId::from).collect())
    }

    /// The tasks to cancel that wait for `executor_id`'s next poll.
    pub(crate) fn drain_pending_cancels(
        &self,
        executor_id: &str,
    ) -> Vec<protobuf::RunningTaskInfo> {
        self.pending_cancels
            .remove(executor_id)
            .map(|(_, tasks)| tasks)
            .unwrap_or_default()
    }

    pub(crate) fn drain_pending_cleanup_jobs(
        &self,
        executor_id: &str,
    ) -> Vec<(JobId, Vec<u32>)> {
        self.pending_cleanup_jobs
            .remove(executor_id)
            .map(|(_, jobs)| jobs.into_iter().collect())
            .unwrap_or_default()
    }

    pub(crate) async fn save_executor_heartbeat(
        &self,
        heartbeat: ExecutorHeartbeat,
    ) -> Result<()> {
        self.cluster_state
            .save_executor_heartbeat(heartbeat.clone())
            .await?;

        Ok(())
    }

    pub(crate) fn is_dead_executor(&self, executor_id: &str) -> bool {
        self.cluster_state
            .get_executor_heartbeat(executor_id)
            .is_none_or(|heartbeat| {
                matches!(
                    heartbeat.status,
                    Some(ballista_core::serde::generated::ballista::ExecutorStatus {
                        status: Some(executor_status::Status::Dead(_))
                    })
                )
            })
    }

    /// Retrieve the set of all executor IDs where the executor has been observed in the last
    /// `last_seen_ts_threshold` seconds.
    pub(crate) fn get_alive_executors(&self) -> HashSet<String> {
        let last_seen_ts_threshold =
            get_time_before(self.config.executor_timeout_seconds);
        self.cluster_state
            .executor_heartbeats()
            .iter()
            .filter_map(|(exec, heartbeat)| {
                let active = match heartbeat
                    .status
                    .as_ref()
                    .and_then(|status| status.status.as_ref())
                {
                    Some(executor_status::Status::Active(_)) => true,
                    Some(executor_status::Status::Terminating(_))
                    | Some(executor_status::Status::Dead(_)) => false,
                    None => {
                        // A poll saves a heartbeat without a status, so treat a
                        // pull executor with no status as active
                        self.delivery_of(exec) == TaskDelivery::Pull
                    }
                    _ => false,
                };
                let live = heartbeat.timestamp > last_seen_ts_threshold;

                (active && live).then(|| exec.clone())
            })
            .collect()
    }

    /// Return a list of expired executors
    pub(crate) fn get_expired_executors(&self) -> Vec<ExecutorHeartbeat> {
        // Threshold for last heartbeat from Active executor before marking dead
        let last_seen_threshold = get_time_before(self.config.executor_timeout_seconds);

        // Threshold for last heartbeat for Fenced executor before marking dead
        let termination_wait_threshold =
            get_time_before(self.config.executor_termination_grace_period);

        self.cluster_state
            .executor_heartbeats()
            .values()
            .filter_map(|heartbeat| {
                let terminating = matches!(
                    heartbeat
                        .status
                        .as_ref()
                        .and_then(|status| status.status.as_ref()),
                    Some(executor_status::Status::Terminating(_))
                );

                let grace_period_expired =
                    heartbeat.timestamp <= termination_wait_threshold;

                let expired = heartbeat.timestamp <= last_seen_threshold;

                ((terminating && grace_period_expired) || expired)
                    .then(|| heartbeat.clone())
            })
            .collect::<Vec<_>>()
    }

    /// Records how `executor_id` receives tasks.
    pub(crate) fn set_delivery(&self, executor_id: &str, delivery: TaskDelivery) {
        self.deliveries.insert(executor_id.to_owned(), delivery);
    }

    /// How `executor_id` receives tasks: as recorded by [`Self::set_delivery`],
    /// or else the mode of the scheduling policy.
    pub(crate) fn delivery_of(&self, executor_id: &str) -> TaskDelivery {
        self.deliveries
            .get(executor_id)
            .map(|delivery| *delivery)
            .unwrap_or_else(|| TaskDelivery::for_policy(self.config.scheduling_policy))
    }

    /// Closes every open executor stream, for scheduler shutdown. The
    /// executors see their streams end and reconnect to another scheduler or
    /// to this one when it is back.
    pub(crate) fn close_all_streams(&self) {
        self.streams_closed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.streams.retain(|_, stream| {
            stream.close();
            false
        });
    }

    /// Whether `incarnation` is the one the stream executor last attached
    /// with, that is whether the same process reconnected.
    pub(crate) fn same_incarnation(&self, executor_id: &str, incarnation: &str) -> bool {
        !incarnation.is_empty()
            && self
                .incarnations
                .get(executor_id)
                .is_some_and(|previous| previous.as_str() == incarnation)
    }

    pub(crate) fn set_incarnation(&self, executor_id: &str, incarnation: String) {
        self.incarnations
            .insert(executor_id.to_owned(), incarnation);
    }

    /// Whether `stream` is still the open stream of `executor_id`.
    pub(crate) fn is_current_stream(
        &self,
        executor_id: &str,
        stream: &Arc<ExecutorStream>,
    ) -> bool {
        self.streams
            .get(executor_id)
            .is_some_and(|current| Arc::ptr_eq(&current, stream))
    }

    /// Opens a stream for `executor_id`, replacing and closing any stream
    /// it had. Returns the stream and the receiver its commands go out on.
    pub(crate) fn attach_stream(
        &self,
        executor_id: &str,
    ) -> (
        Arc<ExecutorStream>,
        tokio::sync::mpsc::Receiver<CommandItem>,
    ) {
        let (stream, commands) = ExecutorStream::new(std::time::Duration::from_secs(
            self.grpc_client_config.timeout_seconds.max(1),
        ));
        let stream = Arc::new(stream);
        if let Some(old) = self.streams.insert(executor_id.to_owned(), stream.clone()) {
            old.close();
        }
        self.set_delivery(executor_id, TaskDelivery::Stream);
        // After shutdown the stream is closed at once, so the executor
        // reconnects elsewhere instead of holding the server open. Checked
        // after the insert, so a shutdown that clears the map in between is
        // still seen.
        if self
            .streams_closed
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            self.detach_stream(executor_id, &stream);
        }
        (stream, commands)
    }

    /// Forgets `stream` once the executor's call ends, unless the executor
    /// has already opened a newer one.
    pub(crate) fn detach_stream(&self, executor_id: &str, stream: &Arc<ExecutorStream>) {
        stream.close();
        self.streams
            .remove_if(executor_id, |_, current| Arc::ptr_eq(current, stream));
    }

    /// How to reach `executor_id`: down its stream if it opened one,
    /// otherwise through its gRPC server.
    async fn get_connection(&self, executor_id: &str) -> Result<ExecutorConnection> {
        if let Some(stream) = self.streams.get(executor_id) {
            return Ok(ExecutorConnection::Stream(stream.clone()));
        }
        // A stream executor serves no `ExecutorGrpc`, so dialing it could only
        // time out, or reach some other process on that port.
        if self.delivery_of(executor_id) == TaskDelivery::Stream {
            return Err(BallistaError::GrpcConnectionError(format!(
                "executor {executor_id} has no open task stream"
            )));
        }
        Ok(ExecutorConnection::Rpc(
            self.get_client(executor_id, &self.grpc_client_config)
                .await?,
        ))
    }

    async fn get_client(
        &self,
        executor_id: &str,
        grpc_client_config: &GrpcClientConfig,
    ) -> Result<ExecutorGrpcClient<Channel>> {
        let client = self.clients.get(executor_id).map(|value| value.clone());

        if let Some(client) = client {
            Ok(client)
        } else {
            let executor_metadata = self.get_executor_metadata(executor_id).await?;
            let executor_url = format!(
                "http://{}:{}",
                executor_metadata.host, executor_metadata.grpc_port
            );
            let mut endpoint =
                create_grpc_client_endpoint(executor_url, Some(grpc_client_config))?;

            if let Some(ref override_fn) =
                self.config.override_create_grpc_client_endpoint
            {
                endpoint = override_fn(endpoint).map_err(|e| {
                    BallistaError::GrpcConnectionError(format!(
                        "Failed to customize endpoint for executor {executor_id}: {e}"
                    ))
                })?;
            }

            let connection = endpoint.connect().await?;
            // Message-size limits are tonic codec settings, not `Endpoint`
            // settings, so `create_grpc_client_endpoint` cannot apply them.
            // Without this the configured `max_message_size` is silently
            // ignored and task assignment falls back to tonic's own defaults.
            let client = ExecutorGrpcClient::new(connection)
                .max_encoding_message_size(grpc_client_config.max_message_size)
                .max_decoding_message_size(grpc_client_config.max_message_size);

            {
                self.clients.insert(executor_id.to_owned(), client.clone());
            }
            Ok(client)
        }
    }

    #[cfg(not(test))]
    async fn test_connectivity(metadata: &ExecutorMetadata) -> Result<()> {
        let executor_url = format!("http://{}:{}", metadata.host, metadata.grpc_port);
        debug!("Connecting to executor {executor_url:?}");
        let _ = protobuf::executor_grpc_client::ExecutorGrpcClient::connect(executor_url)
            .await
            .map_err(|e| {
                BallistaError::Internal(format!(
                    "Failed to register executor at {}:{}, could not connect: {:?}",
                    metadata.host, metadata.grpc_port, e
                ))
            })?;
        Ok(())
    }

    #[cfg(test)]
    async fn test_connectivity(_metadata: &ExecutorMetadata) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::test_cluster_context;
    use ballista_core::extension::SessionConfigExt;
    use datafusion::prelude::SessionConfig;
    use tonic::transport::Endpoint;

    #[test]
    fn grpc_client_max_message_size_flag_reaches_client_config() {
        let config = Arc::new(
            SchedulerConfig::default()
                .with_grpc_client_max_message_size(64 * 1024 * 1024),
        );
        let manager =
            ExecutorManager::new(test_cluster_context().cluster_state(), config);

        assert_eq!(
            manager.grpc_client_config.max_message_size,
            64 * 1024 * 1024
        );
    }

    #[test]
    fn config_producer_still_wins_over_the_flag() {
        let config = Arc::new(
            SchedulerConfig::default()
                .with_grpc_client_max_message_size(64 * 1024 * 1024)
                .with_override_config_producer(Arc::new(|| {
                    let mut session_config = SessionConfig::new_with_ballista();
                    session_config
                        .options_mut()
                        .set("ballista.client.grpc_max_message_size", "33554432")
                        .expect("valid setting");
                    session_config
                })),
        );
        let manager =
            ExecutorManager::new(test_cluster_context().cluster_state(), config);

        assert_eq!(
            manager.grpc_client_config.max_message_size,
            32 * 1024 * 1024
        );
    }

    #[tokio::test]
    async fn cancelling_goes_down_the_stream_of_a_stream_executor() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );
        let (_stream, mut commands) = manager.attach_stream("executor-1");

        manager
            .cancel_running_tasks(vec![RunningTaskInfo {
                task_id: 3,
                job_id: "job".into(),
                stage_id: 2,
                executor_id: "executor-1".to_owned(),
            }])
            .await
            .expect("cancel dispatched");

        let command =
            tokio::time::timeout(std::time::Duration::from_secs(10), commands.recv())
                .await
                .expect("the cancel should reach the stream")
                .expect("stream open")
                .expect("not an error");
        match command.command {
            Some(executor_command::Command::CancelTasks(params)) => {
                assert_eq!(params.task_infos.len(), 1);
                assert_eq!(params.task_infos[0].task_id, 3);
            }
            other => panic!("unexpected command {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_stream_executor_without_a_stream_is_not_dialed() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );
        let (stream, _commands) = manager.attach_stream("executor-1");
        manager.detach_stream("executor-1", &stream);

        let error = match manager.get_connection("executor-1").await {
            Ok(_) => panic!("a stream executor must not get an RPC client"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("no open task stream"), "{error}");
    }

    #[tokio::test]
    async fn a_removed_executor_stream_is_no_longer_current() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );
        let (stream, _commands) = manager.attach_stream("executor-1");
        assert!(manager.is_current_stream("executor-1", &stream));
        manager
            .remove_executor("executor-1", None)
            .await
            .expect("executor removed");
        assert!(!manager.is_current_stream("executor-1", &stream));
    }

    #[tokio::test]
    async fn only_the_same_process_counts_as_a_reconnect() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );
        assert!(!manager.same_incarnation("executor-1", "first"));
        manager.set_incarnation("executor-1", "first".to_owned());
        assert!(manager.same_incarnation("executor-1", "first"));
        assert!(!manager.same_incarnation("executor-1", "restarted"));
        assert!(!manager.same_incarnation("executor-1", ""));
        manager
            .remove_executor("executor-1", None)
            .await
            .expect("executor removed");
        assert!(!manager.same_incarnation("executor-1", "first"));
    }

    #[tokio::test]
    async fn no_stream_stays_open_after_shutdown() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );
        manager.close_all_streams();
        let (_stream, mut commands) = manager.attach_stream("late");
        assert!(commands.recv().await.is_none(), "a late stream is closed");
    }

    #[tokio::test]
    async fn shutdown_closes_every_stream() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );
        let (_a, mut a_commands) = manager.attach_stream("executor-a");
        let (_b, mut b_commands) = manager.attach_stream("executor-b");
        manager.close_all_streams();
        assert!(a_commands.recv().await.is_none());
        assert!(b_commands.recv().await.is_none());
    }

    #[tokio::test]
    async fn a_reconnected_stream_replaces_the_old_one() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );
        let (old, mut old_commands) = manager.attach_stream("executor-1");
        let (new, _new_commands) = manager.attach_stream("executor-1");

        // The old stream is closed, and forgetting it later leaves the new one.
        assert!(old_commands.recv().await.is_none());
        manager.detach_stream("executor-1", &old);
        assert!(Arc::ptr_eq(
            &manager.streams.get("executor-1").expect("new stream kept"),
            &new
        ));

        manager
            .remove_executor("executor-1", None)
            .await
            .expect("executor removed");
        assert!(manager.streams.is_empty());
    }

    #[tokio::test]
    async fn removing_an_executor_drops_its_cached_client() {
        let manager = ExecutorManager::new(
            test_cluster_context().cluster_state(),
            Arc::new(SchedulerConfig::default()),
        );

        // `get_client` needs an executor to connect to, so cache a client
        // directly. `connect_lazy` gives a `Channel` without a server behind it.
        let channel = Endpoint::from_static("http://localhost:1").connect_lazy();
        manager
            .clients
            .insert("executor-1".to_owned(), ExecutorGrpcClient::new(channel));

        manager
            .remove_executor("executor-1", None)
            .await
            .expect("executor removed");

        // An executor id is a fresh uuid per executor process, so a client left
        // behind here would never be reused, and never dropped either.
        assert!(manager.clients.is_empty());
    }
}
