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

//! The scheduler's side of the dynamic filters of pipelined jobs
//! (`ballista.pipelined.dynamic_filters.enabled`). See
//! `ballista_core::execution_plans::pipelined::dynamic_filters` for the whole
//! flow.
//!
//! A [`DynamicFilterHub`] keeps, per job and filter, the latest snapshot
//! each producer task reported. Pushes are coalesced per filter: a report
//! starts a push only when none is in flight, and the push keeps going until
//! every running task of a stage that reads the filter has taken the newest
//! merge, or does not read it, merging again when more reports come in. A
//! task that has not registered on its executor yet gets the merge again, at
//! most [`MAX_SENDS_PER_TASK`] times per merge (see [`run_push`]).
//!
//! This is separate from the runtime-filter hub of AQE jobs
//! (`ballista.planner.runtime_filter.enabled`). That hub merges summaries
//! that completed build tasks report with their status, and bakes them into
//! the probe stage's plan when it is dispatched. A pipelined job's stages
//! are all running already, so its filters are pushed into running tasks as
//! they change.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use ballista_core::JobId;
use ballista_core::execution_plans::pipelined::dynamic_filters::{
    TaskSlot, consumed_filter_ids, intersect_snapshots, produced_filters, record_merge,
};
use ballista_core::serde::protobuf::{
    ApplyDynamicFilterParams, ApplyDynamicFilterResult, job_status,
};
use datafusion::physical_expr::PhysicalExpr;
use datafusion_proto::logical_plan::AsLogicalPlan;
use datafusion_proto::physical_plan::AsExecutionPlan;
use datafusion_proto::protobuf::PhysicalExprNode;
use log::warn;
use parking_lot::Mutex;

use crate::state::SchedulerState;
use crate::state::execution_graph::ExecutionGraph;

/// How many removed jobs the hub remembers, to drop their late reports.
const REMOVED_JOB_MEMORY: usize = 1024;

/// How many times one merge is sent for a task that has not taken it. A task
/// that never registers the filter on its executor stops the resends here.
pub const MAX_SENDS_PER_TASK: u32 = 10;

/// A version recorded for a task that does not read the filter: newer than
/// any merge.
const NOT_READING: u64 = u64::MAX;

#[derive(Default)]
struct JobFilters {
    /// `ballista.job.name`, for diagnostics.
    job_name: String,
    /// The id and operator of the filter each (stage, producer index)
    /// produces.
    filter_ids: HashMap<(u32, u32), (u64, &'static str)>,
    filters: HashMap<u64, FilterState>,
    /// An executor did not know the `ApplyDynamicFilter` call, so this job
    /// pushes no more.
    unsupported: bool,
}

#[derive(Default)]
struct FilterState {
    /// The latest snapshot from each producer task, by (stage, task), with
    /// the report sequence number it arrived at.
    snapshots: HashMap<(u32, u32), (u64, PhysicalExprNode)>,
    /// Reports received.
    received: u64,
    /// Reports covered by `latest`.
    merged: u64,
    /// The newest merge.
    latest: Option<ApplyDynamicFilterParams>,
    /// The newest merge version each consumer task took, or [`NOT_READING`].
    delivered: HashMap<TaskSlot, u64>,
    /// How many times the merge of a version was sent for each task.
    sends: HashMap<TaskSlot, (u64, u32)>,
    /// A push of this filter is in flight.
    pushing: bool,
    /// Stages whose plans read the filter. Plans do not change, so this is
    /// found once.
    consumer_stages: Option<HashSet<u32>>,
}

/// A running task of a job, as the push loop sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningTask {
    /// The task's stage and task id.
    pub slot: TaskSlot,
    /// The executor running it.
    pub executor_id: String,
}

/// One round of a push: the newest merge, and for each executor the tasks
/// there it is sent for.
#[derive(Debug)]
pub struct Push {
    /// The merge.
    pub params: ApplyDynamicFilterParams,
    /// Executors and the tasks on each that have not taken the merge.
    pub targets: Vec<(String, Vec<TaskSlot>)>,
}

type SharedJobFilters = Arc<Mutex<JobFilters>>;

/// Merges the dynamic filter snapshots that pipelined tasks report.
#[derive(Default)]
pub struct DynamicFilterHub {
    /// Jobs, and the jobs removed lately, under one lock so a report cannot
    /// bring back a job being removed.
    jobs: Mutex<(HashMap<JobId, SharedJobFilters>, VecDeque<JobId>)>,
}

impl DynamicFilterHub {
    fn job(&self, job_id: &JobId, create: bool) -> Option<SharedJobFilters> {
        let mut guard = self.jobs.lock();
        let (jobs, removed) = &mut *guard;
        if let Some(job) = jobs.get(job_id) {
            return Some(Arc::clone(job));
        }
        if !create || removed.contains(job_id) {
            return None;
        }
        Some(Arc::clone(jobs.entry(job_id.clone()).or_default()))
    }

    /// Records a producer task's snapshot of the `producer_index`th filter its
    /// stage produces. The filter's id, as its consumers know it, comes from
    /// the scheduler's copy of the producer stage's plan in `graph`. Returns
    /// the filter's id if the caller should start pushing it, which is when
    /// no push of it is in flight already.
    #[allow(clippy::too_many_arguments)]
    pub fn report(
        &self,
        job_id: &JobId,
        stage_id: u32,
        task_id: u32,
        producer_index: u32,
        producer_kind: &str,
        snapshot: PhysicalExprNode,
        graph: &dyn ExecutionGraph,
    ) -> Option<u64> {
        let job = self.job(job_id, true)?;
        let mut job = job.lock();
        if job.unsupported {
            return None;
        }
        if job.job_name.is_empty() {
            job.job_name = graph.job_name().to_owned();
        }
        let (filter_id, kind) = match job.filter_ids.get(&(stage_id, producer_index)) {
            Some(known) => *known,
            None => {
                let known = produced_filter_id(graph, stage_id, producer_index)?;
                job.filter_ids.insert((stage_id, producer_index), known);
                known
            }
        };
        if kind != producer_kind {
            warn!(
                "Job {job_id} stage {stage_id} reported a dynamic filter of a \
                 {producer_kind} at position {producer_index}, where the plan has a \
                 {kind}; dropping it"
            );
            return None;
        }
        let state = job.filters.entry(filter_id).or_default();
        if state.consumer_stages.is_none() {
            state.consumer_stages = Some(consumer_stages(graph, filter_id));
        }
        state.received += 1;
        let received = state.received;
        state
            .snapshots
            .insert((stage_id, task_id), (received, snapshot));
        if state.pushing {
            return None;
        }
        state.pushing = true;
        Some(filter_id)
    }

    /// The next round of the push of `filter_id`: the newest merge, merged
    /// again first if reports came in since the last, and the `running`
    /// consumer tasks that have not taken it and have not been sent it
    /// [`MAX_SENDS_PER_TASK`] times. `running` is `None` once the job stopped
    /// running. Returns `None`, ending the push, when there is nothing to
    /// send.
    pub fn next_push(
        &self,
        job_id: &JobId,
        filter_id: u64,
        running: Option<&[RunningTask]>,
    ) -> Option<Push> {
        let job = self.job(job_id, false)?;
        let mut job = job.lock();
        let unsupported = job.unsupported;
        let job_name = job.job_name.clone();
        let state = job.filters.get_mut(&filter_id)?;
        let Some(running) = running.filter(|_| !unsupported) else {
            state.pushing = false;
            return None;
        };
        if state.received > state.merged || state.latest.is_none() {
            let mut snapshots: Vec<_> = state.snapshots.values().collect();
            snapshots.sort_by_key(|(received, _)| std::cmp::Reverse(*received));
            let (merged, count) =
                match intersect_snapshots(filter_id, snapshots.iter().map(|(_, s)| s)) {
                    Ok(merged) => merged,
                    Err(e) => {
                        warn!(
                            "Cannot merge dynamic filter {filter_id} of job {job_id}: {e}"
                        );
                        state.pushing = false;
                        return None;
                    }
                };
            record_merge(job_id.as_ref(), &job_name, count);
            let version = state.latest.as_ref().map_or(0, |latest| latest.version) + 1;
            state.merged = state.received;
            state.latest = Some(ApplyDynamicFilterParams {
                job_id: job_id.to_string(),
                filter_id,
                version,
                snapshots: count as u32,
                filter: Some(merged),
            });
        }
        let params = state.latest.clone().expect("merged above");
        let consumer_stages = state.consumer_stages.clone().unwrap_or_default();
        let mut targets: Vec<(String, Vec<TaskSlot>)> = vec![];
        for task in running {
            if !consumer_stages.contains(&task.slot.0)
                || state
                    .delivered
                    .get(&task.slot)
                    .is_some_and(|version| *version >= params.version)
            {
                continue;
            }
            let sends = state.sends.entry(task.slot).or_insert((params.version, 0));
            if sends.0 != params.version {
                *sends = (params.version, 0);
            }
            if sends.1 >= MAX_SENDS_PER_TASK {
                continue;
            }
            sends.1 += 1;
            match targets
                .iter_mut()
                .find(|(executor, _)| executor == &task.executor_id)
            {
                Some((_, slots)) => slots.push(task.slot),
                None => targets.push((task.executor_id.clone(), vec![task.slot])),
            }
        }
        if targets.is_empty() {
            state.pushing = false;
            return None;
        }
        Some(Push { params, targets })
    }

    /// Records what an executor did with merge `version` of `filter_id`.
    pub fn record_outcome(
        &self,
        job_id: &JobId,
        filter_id: u64,
        version: u64,
        outcome: &ApplyDynamicFilterResult,
    ) {
        let Some(job) = self.job(job_id, false) else {
            return;
        };
        let mut job = job.lock();
        let Some(state) = job.filters.get_mut(&filter_id) else {
            return;
        };
        for task in &outcome.applied {
            let delivered = state
                .delivered
                .entry((task.stage_id, task.task_id))
                .or_default();
            *delivered = (*delivered).max(version);
        }
        for task in &outcome.not_reading {
            state
                .delivered
                .insert((task.stage_id, task.task_id), NOT_READING);
        }
    }

    /// Stops pushing `job_id`'s filters. Returns `true` the first time.
    pub fn mark_unsupported(&self, job_id: &JobId) -> bool {
        self.job(job_id, false)
            .map(|job| !std::mem::replace(&mut job.lock().unsupported, true))
            .unwrap_or(false)
    }

    /// Forgets the filters of `job_id`, and drops its later reports.
    pub fn remove_job(&self, job_id: &JobId) {
        let mut guard = self.jobs.lock();
        let (jobs, removed) = &mut *guard;
        jobs.remove(job_id);
        if removed.len() == REMOVED_JOB_MEMORY {
            removed.pop_front();
        }
        removed.push_back(job_id.clone());
    }

    #[cfg(test)]
    fn job_count(&self) -> usize {
        self.jobs.lock().0.len()
    }
}

/// How a push waits and gives up.
#[derive(Debug, Clone)]
pub struct PushPolicy {
    /// The wait before sending again to tasks that did not take a merge,
    /// doubled after each such round up to `max_delay`.
    pub first_delay: Duration,
    /// The longest wait between rounds.
    pub max_delay: Duration,
    /// How long one send may take.
    pub send_timeout: Duration,
}

impl Default for PushPolicy {
    fn default() -> Self {
        Self {
            first_delay: Duration::from_millis(20),
            max_delay: Duration::from_secs(1),
            send_timeout: Duration::from_secs(5),
        }
    }
}

/// Pushes the merges of `filter_id` until [`DynamicFilterHub::next_push`]
/// has nothing more to send: one push in flight per filter, each round sent
/// to its executors concurrently with a timeout per send. A round that left a
/// task without the merge, because a send failed or the task has not
/// registered on its executor yet, is followed by another after a backoff.
/// `running` lists the job's running tasks, or `None` once the job stopped;
/// `send` delivers a merge to one executor.
pub async fn run_push<R, RF, S, SF>(
    hub: &DynamicFilterHub,
    job_id: &JobId,
    filter_id: u64,
    policy: &PushPolicy,
    running: R,
    send: S,
) where
    R: Fn() -> RF,
    RF: Future<Output = Option<Vec<RunningTask>>>,
    S: Fn(String, ApplyDynamicFilterParams) -> SF,
    SF: Future<Output = Result<ApplyDynamicFilterResult, tonic::Status>>,
{
    let mut delay = policy.first_delay;
    loop {
        let tasks = running().await;
        let Some(Push { params, targets }) =
            hub.next_push(job_id, filter_id, tasks.as_deref())
        else {
            return;
        };
        let version = params.version;
        let sends = targets.into_iter().map(|(executor_id, slots)| {
            let sent = send(executor_id.clone(), params.clone());
            async move {
                let result = tokio::time::timeout(policy.send_timeout, sent).await;
                (executor_id, slots, result)
            }
        });
        let mut complete = true;
        for (executor_id, slots, result) in futures::future::join_all(sends).await {
            match result {
                Ok(Ok(outcome)) => {
                    hub.record_outcome(job_id, filter_id, version, &outcome);
                    let answered: HashSet<TaskSlot> = outcome
                        .applied
                        .iter()
                        .chain(&outcome.not_reading)
                        .map(|task| (task.stage_id, task.task_id))
                        .collect();
                    complete &= slots.iter().all(|slot| answered.contains(slot));
                }
                Ok(Err(status)) if status.code() == tonic::Code::Unimplemented => {
                    if hub.mark_unsupported(job_id) {
                        warn!(
                            "Executor {executor_id} does not accept dynamic filters; \
                             job {job_id} stops pushing them"
                        );
                    }
                    complete = false;
                }
                Ok(Err(e)) => {
                    warn!(
                        "Failed to push dynamic filter {filter_id} to executor {executor_id}: {e}"
                    );
                    complete = false;
                }
                Err(_) => {
                    warn!(
                        "Pushing dynamic filter {filter_id} to executor {executor_id} timed out"
                    );
                    complete = false;
                }
            }
        }
        if complete {
            delay = policy.first_delay;
        } else {
            tokio::time::sleep(delay).await;
            delay = (delay * 2).min(policy.max_delay);
        }
    }
}

/// [`run_push`] against the scheduler's job graph and executors. Started by
/// the report that found no push of `filter_id` in flight.
pub(crate) async fn push_dynamic_filter<T, U>(
    state: Arc<SchedulerState<T, U>>,
    job_id: JobId,
    filter_id: u64,
) where
    T: 'static + AsLogicalPlan,
    U: 'static + AsExecutionPlan,
{
    let running = || async {
        let graph = state.task_manager.get_active_execution_graph(&job_id)?;
        let graph = graph.read().await;
        matches!(graph.status().status, Some(job_status::Status::Running(_))).then(|| {
            graph
                .running_tasks()
                .into_iter()
                .map(|task| RunningTask {
                    slot: (task.stage_id as u32, task.task_id as u32),
                    executor_id: task.executor_id,
                })
                .collect()
        })
    };
    let send = |executor_id: String, params| {
        let state = Arc::clone(&state);
        async move {
            state
                .executor_manager
                .send_dynamic_filter(&executor_id, params)
                .await
        }
    };
    run_push(
        &state.dynamic_filters,
        &job_id,
        filter_id,
        &PushPolicy::default(),
        running,
        send,
    )
    .await;
}

/// The id and operator of the `producer_index`th filter that stage
/// `stage_id` produces.
fn produced_filter_id(
    graph: &dyn ExecutionGraph,
    stage_id: u32,
    producer_index: u32,
) -> Option<(u64, &'static str)> {
    let stage = graph.stages().get(&(stage_id as usize))?;
    let produced = produced_filters(&stage.plan_arc()).ok()?;
    let produced = produced.get(producer_index as usize)?;
    Some((produced.filter.expression_id()?, produced.kind))
}

/// The stages whose plans read `filter_id`.
fn consumer_stages(graph: &dyn ExecutionGraph, filter_id: u64) -> HashSet<u32> {
    graph
        .stages()
        .iter()
        .filter(|(_, stage)| {
            consumed_filter_ids(&stage.plan_arc())
                .map(|ids| ids.contains(&filter_id))
                .unwrap_or(false)
        })
        .map(|(stage_id, _)| *stage_id as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballista_core::serde::protobuf::DynamicFilterTask;
    use datafusion::physical_expr::expressions::{DynamicFilterPhysicalExpr, lit};
    use datafusion_proto::physical_plan::DefaultPhysicalExtensionCodec;
    use datafusion_proto::physical_plan::to_proto::serialize_physical_expr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const FILTER: u64 = 7;

    /// A hub with one reported snapshot of filter [`FILTER`], read by stage 2,
    /// and a push of it in flight.
    fn hub_with_report(job_id: &JobId) -> DynamicFilterHub {
        let hub = DynamicFilterHub::default();
        let filter: Arc<dyn PhysicalExpr> =
            Arc::new(DynamicFilterPhysicalExpr::new(vec![], lit(true)));
        let snapshot =
            serialize_physical_expr(&filter, &DefaultPhysicalExtensionCodec {}).unwrap();
        let job = hub.job(job_id, true).unwrap();
        let mut job = job.lock();
        let state = job.filters.entry(FILTER).or_default();
        state.snapshots.insert((1, 0), (1, snapshot));
        state.received = 1;
        state.consumer_stages = Some(HashSet::from([2]));
        state.pushing = true;
        drop(job);
        hub
    }

    fn consumers() -> Option<Vec<RunningTask>> {
        Some(vec![
            RunningTask {
                slot: (2, 0),
                executor_id: "e1".to_owned(),
            },
            RunningTask {
                slot: (2, 1),
                executor_id: "e2".to_owned(),
            },
            // A producer task: not a consumer.
            RunningTask {
                slot: (1, 0),
                executor_id: "e1".to_owned(),
            },
        ])
    }

    fn policy() -> PushPolicy {
        PushPolicy {
            first_delay: Duration::ZERO,
            max_delay: Duration::ZERO,
            send_timeout: Duration::from_secs(5),
        }
    }

    fn task(slot: TaskSlot) -> DynamicFilterTask {
        DynamicFilterTask {
            stage_id: slot.0,
            task_id: slot.1,
        }
    }

    fn pushing(hub: &DynamicFilterHub, job_id: &JobId) -> bool {
        hub.job(job_id, false).unwrap().lock().filters[&FILTER].pushing
    }

    /// Executor `e2`'s task has not registered on the first send, so the
    /// merge goes to `e2` again, and the push ends once it took it.
    #[tokio::test]
    async fn an_undelivered_merge_is_sent_again() {
        let job_id = JobId::from("job");
        let hub = hub_with_report(&job_id);
        let sends = Arc::new(Mutex::new(vec![]));
        let log = Arc::clone(&sends);
        run_push(
            &hub,
            &job_id,
            FILTER,
            &policy(),
            || async { consumers() },
            move |executor_id: String, _params| {
                let log = Arc::clone(&log);
                async move {
                    let mut log = log.lock();
                    let e2_before = log.iter().filter(|e| *e == "e2").count();
                    log.push(executor_id.clone());
                    let applied = match executor_id.as_str() {
                        "e1" => vec![task((2, 0))],
                        _ if e2_before == 0 => vec![],
                        _ => vec![task((2, 1))],
                    };
                    Ok(ApplyDynamicFilterResult {
                        applied,
                        not_reading: vec![],
                    })
                }
            },
        )
        .await;
        let mut sends = sends.lock().clone();
        sends.sort();
        assert_eq!(sends, vec!["e1", "e2", "e2"]);
        assert!(!pushing(&hub, &job_id));
    }

    /// A task that never registers the filter is sent the merge
    /// [`MAX_SENDS_PER_TASK`] times, then the push ends. A task that does
    /// not read the filter is sent it once.
    #[tokio::test]
    async fn resends_stop_at_the_cap() {
        let job_id = JobId::from("job");
        let hub = hub_with_report(&job_id);
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        run_push(
            &hub,
            &job_id,
            FILTER,
            &policy(),
            || async { consumers() },
            move |executor_id: String, _params| {
                counter.fetch_add(1, Ordering::Relaxed);
                async move {
                    Ok(ApplyDynamicFilterResult {
                        applied: vec![],
                        not_reading: if executor_id == "e1" {
                            vec![task((2, 0))]
                        } else {
                            vec![]
                        },
                    })
                }
            },
        )
        .await;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            MAX_SENDS_PER_TASK as usize + 1
        );
        assert!(!pushing(&hub, &job_id));
    }

    #[tokio::test]
    async fn a_push_ends_when_the_job_stops() {
        let job_id = JobId::from("job");
        let hub = hub_with_report(&job_id);
        run_push(
            &hub,
            &job_id,
            FILTER,
            &policy(),
            || async { None },
            |_: String, _| async { panic!("nothing is sent for a stopped job") },
        )
        .await;
        assert!(!pushing(&hub, &job_id));
    }

    /// An executor that does not know the call stops the job's pushes after
    /// one round.
    #[tokio::test]
    async fn unimplemented_stops_the_jobs_pushes() {
        let job_id = JobId::from("job");
        let hub = hub_with_report(&job_id);
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        run_push(
            &hub,
            &job_id,
            FILTER,
            &policy(),
            || async { consumers() },
            move |_: String, _| {
                counter.fetch_add(1, Ordering::Relaxed);
                async { Err(tonic::Status::unimplemented("old executor")) }
            },
        )
        .await;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "one round to both executors"
        );
        assert!(!pushing(&hub, &job_id));
        assert!(!hub.mark_unsupported(&job_id), "already marked");
    }

    #[test]
    fn a_removed_job_is_forgotten_and_stays_removed() {
        let hub = DynamicFilterHub::default();
        let job_id = JobId::from("job");
        hub.job(&job_id, true).unwrap();
        assert_eq!(hub.job_count(), 1);
        hub.remove_job(&job_id);
        assert_eq!(hub.job_count(), 0);
        assert!(hub.job(&job_id, true).is_none());
    }
}
