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

//! DataFusion dynamic filters carried between the tasks of a pipelined job
//! (`ballista.pipelined.dynamic_filters.enabled`).
//!
//! DataFusion pushes a dynamic filter from the operator that produces it
//! (a TopK `SortExec`, a min/max `AggregateExec`) down to the scans below it,
//! and the producer updates it as it runs. Ballista executes each task from
//! its own decoded copy of its stage's plan, so a scan never sees updates made
//! by a producer in another task, whether that task runs the same stage or
//! another one. Every copy of a filter keeps its
//! [`PhysicalExpr::expression_id`] through serialization, though, so the
//! copies can be matched up:
//!
//! 1. A producer task watches each filter it produces and reports every new
//!    snapshot to the scheduler ([`FilterReporters`]).
//! 2. The scheduler merges the latest snapshot of every producer task
//!    ([`intersect_snapshots`]) and pushes the merge to each executor
//!    running a task that reads the filter.
//! 3. The executor's [`DynamicFilterRegistry`] applies the merge to every
//!    copy of the filter held by the job's tasks there, with
//!    [`DynamicFilterPhysicalExpr::update_from`].
//!
//! TopK and min/max filters are merged by intersecting them (see
//! [`intersect_snapshots`]). Join dynamic filters are not carried: a hash join
//! finalizes its filter behind a barrier that waits for all of its
//! partitions, which one Ballista task never runs, so they stay disabled.
//!
//! No scan waits for a filter. A filter that never arrives leaves the scan's
//! copy at its initial `true`, which filters nothing.
//!
//! Ballista decodes plans without DataFusion's `DeduplicatingProtoConverter`,
//! so a producer and a consumer in one task hold separate copies of a filter.
//! This module relies on that: a producer's reporter watches its own copy, and
//! merges are applied only to consumers' copies. Decoding with deduplication
//! would make the producer and its task's consumers share one copy, so every
//! merge applied to the consumers would wake the producer's reporter and be
//! reported back, an echo loop. Do not switch the decoder without a guard
//! against that.

use std::any::Any;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::hash::{Hash, Hasher};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::LazyLock;
use std::time::Duration;

use datafusion::arrow::datatypes::Schema;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, internal_datafusion_err};
use datafusion::config::ConfigOptions;
use datafusion::prelude::SessionConfig;
use prost::Message;

use crate::config::ExecutionMode;
use crate::extension::SessionConfigExt;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use datafusion_proto::physical_plan::from_proto::parse_physical_expr;
use datafusion_proto::physical_plan::to_proto::serialize_physical_expr;
use datafusion_proto::protobuf::physical_expr_node::ExprType;
use datafusion_proto::protobuf::{PhysicalBinaryExprNode, PhysicalExprNode};
use log::{debug, warn};
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio::task::JoinHandle;

/// How long a producer task waits after reporting a filter before it
/// reports that filter again, so a TopK whose threshold moves on every batch
/// does not send a message per batch.
const REPORT_INTERVAL: Duration = Duration::from_millis(10);

fn as_dynamic_filter(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<Arc<DynamicFilterPhysicalExpr>> {
    (Arc::clone(expr) as Arc<dyn Any + Send + Sync>)
        .downcast::<DynamicFilterPhysicalExpr>()
        .ok()
}

/// A dynamic filter an operator produces, with the operator's name.
#[derive(Debug, Clone)]
pub struct ProducedFilter {
    /// `"SortExec"` or `"AggregateExec"`.
    pub kind: &'static str,
    /// The filter.
    pub filter: Arc<DynamicFilterPhysicalExpr>,
}

/// The dynamic filters produced by operators in `plan` whose filters can be
/// intersected across tasks: TopK sorts and min/max aggregates, in plan
/// order. A producer task identifies a filter to the scheduler by its
/// position in this list, since the executor's reset of a `SortExec` gives
/// its filter a new id, and the operator's name guards that position.
pub fn produced_filters(plan: &Arc<dyn ExecutionPlan>) -> Result<Vec<ProducedFilter>> {
    let mut produced = vec![];
    plan.apply(|node| {
        let kind = if node.downcast_ref::<SortExec>().is_some() {
            Some("SortExec")
        } else if node.downcast_ref::<AggregateExec>().is_some() {
            Some("AggregateExec")
        } else {
            None
        };
        if let Some(kind) = kind {
            produced.extend(
                node.dynamic_expressions_produced()
                    .iter()
                    .filter_map(as_dynamic_filter)
                    .map(|filter| ProducedFilter { kind, filter }),
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(produced)
}

/// Every copy of a dynamic filter that a node of `plan` reads but does not
/// produce, such as a scan's pushed-down predicate.
pub fn consumed_filters(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Vec<Arc<DynamicFilterPhysicalExpr>>> {
    let mut consumed = vec![];
    plan.apply(|node| {
        let produced: HashSet<u64> = node
            .dynamic_expressions_produced()
            .iter()
            .filter_map(|expr| expr.expression_id())
            .collect();
        node.apply_expressions(&mut |root| {
            root.apply(|expr| {
                if let Some(filter) = as_dynamic_filter(expr)
                    && filter
                        .expression_id()
                        .is_some_and(|id| !produced.contains(&id))
                {
                    consumed.push(filter);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(consumed)
}

/// The ids of the dynamic filters [`consumed_filters`] finds in `plan`.
pub fn consumed_filter_ids(plan: &Arc<dyn ExecutionPlan>) -> Result<HashSet<u64>> {
    Ok(consumed_filters(plan)?
        .iter()
        .filter_map(|filter| filter.expression_id())
        .collect())
}

fn filter_id(filter: &DynamicFilterPhysicalExpr) -> u64 {
    filter
        .expression_id()
        .expect("a DynamicFilterPhysicalExpr always has an expression id")
}

/// Sets the DataFusion options of a pipelined job that carries dynamic
/// filters: TopK and min/max aggregate filters on, join filters off.
///
/// The umbrella `datafusion.optimizer.enable_dynamic_filter_pushdown` stays
/// off and each operator's option is set on its own. Setting the umbrella
/// sets all three operator options with it, and a task's options reach its
/// executor as key-value pairs that are applied in order, so an umbrella of
/// `true` would turn join filters back on there.
///
/// Join filters must stay off. A hash join finalizes its filter behind a
/// barrier that waits for every partition of the join to report its build
/// side, and a Ballista task executes only some of those partitions, so the
/// barrier would never open.
pub fn set_pipelined_dynamic_filter_options(options: &mut ConfigOptions) {
    options.optimizer.enable_dynamic_filter_pushdown = false;
    options.optimizer.enable_join_dynamic_filter_pushdown = false;
    options.optimizer.enable_topk_dynamic_filter_pushdown = true;
    options.optimizer.enable_aggregate_dynamic_filter_pushdown = true;
}

/// Whether `config` is a pipelined job's that asks for dynamic filters.
pub fn pipelined_dynamic_filters_enabled(config: &SessionConfig) -> bool {
    let ballista = config.ballista_config();
    ballista.pipelined_dynamic_filters_enabled()
        && ballista.execution_mode().ok() == Some(ExecutionMode::Pipelined)
}

/// Applies [`set_pipelined_dynamic_filter_options`] to a task's configuration
/// if its job is pipelined and asks for dynamic filters. Executors call this
/// after restoring a task's options from its key-value pairs.
pub fn with_pipelined_dynamic_filter_options(mut config: SessionConfig) -> SessionConfig {
    if pipelined_dynamic_filters_enabled(&config) {
        set_pipelined_dynamic_filter_options(config.options_mut());
    }
    config
}

/// The most snapshots a merge intersects. Each snapshot alone is a valid
/// filter, so leaving some out only loosens the merge; capping keeps the
/// merged expression from growing with the number of producer tasks.
pub const MAX_MERGED_SNAPSHOTS: usize = 8;

/// Merges snapshots of dynamic filter `filter_id` from its producer tasks
/// into one filter that keeps only rows every merged snapshot keeps.
/// `snapshots` comes newest first. Identical snapshots are merged once, and
/// at most [`MAX_MERGED_SNAPSHOTS`] distinct ones are kept, the newest.
/// Returns the merge and how many snapshots it intersects.
///
/// This is DataFusion Distributed's `IntersectOnUpdate` policy, and it is
/// sound for the filters Ballista carries because each producer's snapshot
/// alone is a valid filter for every row of the job:
///
/// - A TopK producer's threshold comes from `k` rows it already holds, so a
///   row it rejects cannot be among the job's top `k`, whichever task would
///   have sorted it.
/// - A min/max producer rejects only rows that cannot lower its minimum or
///   raise its maximum, so they cannot change the job's either.
///
/// The merge is built on the protobuf form, so the scheduler never decodes an
/// expression. It reuses the first snapshot's node, whose children every
/// snapshot of the filter shares, gives it the id `filter_id` its consumers
/// know, and never marks it complete.
pub fn intersect_snapshots<'a>(
    filter_id: u64,
    snapshots: impl IntoIterator<Item = &'a PhysicalExprNode>,
) -> Result<(PhysicalExprNode, usize)> {
    let mut snapshots = snapshots.into_iter().peekable();
    let mut merged = (*snapshots.peek().ok_or_else(|| {
        internal_datafusion_err!("no dynamic filter snapshot to merge")
    })?)
    .clone();
    let mut seen = HashSet::new();
    let mut operands: Vec<PhysicalExprNode> = vec![];
    for snapshot in snapshots {
        let Some(ExprType::DynamicFilter(node)) = snapshot.expr_type.as_ref() else {
            return Err(internal_datafusion_err!(
                "dynamic filter snapshot is not a DynamicFilterPhysicalExpr"
            ));
        };
        let inner = node.inner_expr.as_deref().ok_or_else(|| {
            internal_datafusion_err!("dynamic filter snapshot without an expression")
        })?;
        let mut hasher = DefaultHasher::new();
        inner.encode_to_vec().hash(&mut hasher);
        if seen.insert(hasher.finish()) {
            operands.push(inner.clone());
            if operands.len() == MAX_MERGED_SNAPSHOTS {
                break;
            }
        }
    }
    let count = operands.len();
    let Some(ExprType::DynamicFilter(node)) = merged.expr_type.as_mut() else {
        unreachable!("checked above");
    };
    node.inner_expr = Some(Box::new(if count == 1 {
        operands.remove(0)
    } else {
        PhysicalExprNode {
            expr_id: None,
            expr_type: Some(ExprType::BinaryExpr(Box::new(PhysicalBinaryExprNode {
                l: None,
                r: None,
                op: "And".to_owned(),
                operands,
                fail_on_overflow: false,
            }))),
        }
    }));
    node.is_complete = false;
    merged.expr_id = Some(filter_id);
    Ok((merged, count))
}

/// Sends one snapshot of a produced filter to the scheduler, with the
/// filter's position in [`produced_filters`] and its operator's name.
pub type ReportFn = Arc<
    dyn Fn(
            u32,
            &'static str,
            PhysicalExprNode,
        ) -> Pin<Box<dyn Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

/// How often a reporter checks its filter's generation even without a
/// wake-up, in case an update landed between its check and its
/// subscription.
const RECHECK_INTERVAL: Duration = Duration::from_millis(50);

/// Watches the filters a pipelined task produces and reports each new
/// snapshot while the task runs, plus a last one when it finishes.
pub struct FilterReporters {
    stop: watch::Sender<bool>,
    handles: Vec<JoinHandle<()>>,
}

impl FilterReporters {
    /// Starts one reporter per filter. Dropping the result without calling
    /// [`Self::finish`] stops them too.
    pub fn start(
        filters: Vec<ProducedFilter>,
        codec: Arc<dyn PhysicalExtensionCodec>,
        report: ReportFn,
    ) -> Self {
        let (stop, _) = watch::channel(false);
        let handles = filters
            .into_iter()
            .enumerate()
            .map(|(index, ProducedFilter { kind, filter })| {
                // Read before the task can run, so an update made while the
                // reporter is being spawned still counts as new.
                let initial = filter.snapshot_generation();
                tokio::spawn(report_filter(
                    index as u32,
                    kind,
                    filter,
                    initial,
                    Arc::clone(&codec),
                    Arc::clone(&report),
                    stop.subscribe(),
                ))
            })
            .collect();
        Self { stop, handles }
    }

    /// Stops the reporters once each has reported its filter's final state.
    pub async fn finish(self) {
        let _ = self.stop.send(true);
        for handle in self.handles {
            let _ = handle.await;
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn report_filter(
    index: u32,
    kind: &'static str,
    filter: Arc<DynamicFilterPhysicalExpr>,
    initial_generation: u64,
    codec: Arc<dyn PhysicalExtensionCodec>,
    report: ReportFn,
    mut stop: watch::Receiver<bool>,
) {
    let id = filter_id(&filter);
    // The initial `true` filters nothing, so it is never reported.
    let mut reported = initial_generation;
    // Set once `FilterReporters` asks to stop, or is dropped.
    let mut stopping = false;
    loop {
        stopping |= *stop.borrow();
        let generation = filter.snapshot_generation();
        if generation != reported {
            let expr: Arc<dyn PhysicalExpr> = Arc::clone(&filter) as _;
            match serialize_physical_expr(&expr, codec.as_ref()) {
                Ok(node) => report(index, kind, node).await,
                Err(e) => {
                    warn!("Cannot serialize dynamic filter {id}, not reporting it: {e}");
                    return;
                }
            }
            reported = generation;
        }
        if stopping {
            return;
        }
        tokio::select! {
            _ = filter.wait_update() => {}
            changed = stop.changed() => stopping |= changed.is_err(),
            _ = tokio::time::sleep(RECHECK_INTERVAL) => {}
        }
        if !stopping && !*stop.borrow() {
            tokio::select! {
                _ = tokio::time::sleep(REPORT_INTERVAL) => {}
                changed = stop.changed() => stopping |= changed.is_err(),
            }
        }
    }
}

/// How many jobs the snapshot diagnostics remember.
const STATS_JOB_MEMORY: usize = 1024;

#[derive(Default)]
struct JobStats {
    name: Option<String>,
    /// The most producer snapshots a merge applied in this process
    /// intersected.
    applied: usize,
    /// The most producer snapshots a merge built in this process
    /// intersected.
    merged: usize,
}

#[derive(Default)]
struct SnapshotStats {
    jobs: HashMap<String, JobStats>,
    order: VecDeque<String>,
}

static SNAPSHOT_STATS: LazyLock<Mutex<SnapshotStats>> = LazyLock::new(Default::default);

fn update_stats(job_id: &str, update: impl FnOnce(&mut JobStats)) {
    let mut stats = SNAPSHOT_STATS.lock();
    if !stats.jobs.contains_key(job_id) {
        if stats.order.len() == STATS_JOB_MEMORY
            && let Some(oldest) = stats.order.pop_front()
        {
            stats.jobs.remove(&oldest);
        }
        stats.order.push_back(job_id.to_owned());
    }
    update(stats.jobs.entry(job_id.to_owned()).or_default());
}

fn record_job(job_id: &str, name: Option<String>, applied: usize) {
    update_stats(job_id, |stats| {
        if name.is_some() {
            stats.name = name;
        }
        stats.applied = stats.applied.max(applied);
    });
}

/// Records, for diagnostics and tests, that the scheduler built a merge of
/// `snapshots` producer snapshots for job `job_id`, named `job_name`.
pub fn record_merge(job_id: &str, job_name: &str, snapshots: usize) {
    update_stats(job_id, |stats| {
        if !job_name.is_empty() {
            stats.name = Some(job_name.to_owned());
        }
        stats.merged = stats.merged.max(snapshots);
    });
}

fn max_for_job_name(job_name: &str, field: impl Fn(&JobStats) -> usize) -> usize {
    SNAPSHOT_STATS
        .lock()
        .jobs
        .values()
        .filter(|stats| stats.name.as_deref() == Some(job_name))
        .map(field)
        .max()
        .unwrap_or(0)
}

/// The most producer snapshots that a merge applied in this process for a
/// job named `job_name` (`ballista.job.name`) intersected. For diagnostics
/// and tests.
pub fn max_snapshots_applied_for_job_name(job_name: &str) -> usize {
    max_for_job_name(job_name, |stats| stats.applied)
}

/// The most producer snapshots that a merge built in this process for a job
/// named `job_name` intersected. For diagnostics and tests.
pub fn max_snapshots_merged_for_job_name(job_name: &str) -> usize {
    max_for_job_name(job_name, |stats| stats.merged)
}

/// How many jobs removed from a registry it remembers, to drop merges that
/// arrive after their job's clean-up.
const REMOVED_JOB_MEMORY: usize = 1024;

/// A pipelined task, as the scheduler names it: its stage and its task id
/// within the stage.
pub type TaskSlot = (u32, u32);

/// A registered task: its [`TaskSlot`] and attempt number.
type TaskKey = (TaskSlot, u32);

/// The copies of one filter that a job's tasks on this executor read, by
/// task, and the newest merge the scheduler sent for it. Locked on its own,
/// so merges are applied in version order.
#[derive(Default)]
struct RegisteredFilter {
    consumers: Vec<(TaskKey, Arc<DynamicFilterPhysicalExpr>, Arc<TaskContext>)>,
    latest: Option<(u64, PhysicalExprNode)>,
}

#[derive(Default)]
struct RegistryState {
    filters: HashMap<(String, u64), Arc<Mutex<RegisteredFilter>>>,
    /// Tasks registered per job, whether or not they read a filter, with the
    /// ids of the filters each reads. Recorded under this lock before the
    /// task's copies join their filters' entries, so [`DynamicFilterRegistry::apply`]
    /// never calls a task that is still joining one `not_reading`.
    tasks: HashMap<String, HashMap<TaskKey, HashSet<u64>>>,
    removed: VecDeque<String>,
    /// Jobs whose scheduler does not accept dynamic filter reports.
    reports_unsupported: HashSet<String>,
}

/// Executor-wide registry of the dynamic filters that pipelined tasks read,
/// keyed by job and filter id. Every pipelined task that carries dynamic
/// filters registers, whether or not it reads one, so [`Self::apply`] can
/// tell the scheduler which tasks took a merge, which do not read the
/// filter, and, by leaving them out, which have not registered yet.
#[derive(Default)]
pub struct DynamicFilterRegistry {
    state: Mutex<RegistryState>,
}

impl std::fmt::Debug for DynamicFilterRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicFilterRegistry")
            .field("filters", &self.state.lock().filters.len())
            .finish()
    }
}

/// The filters one task registered. Pass it to
/// [`DynamicFilterRegistry::unregister`] when the task ends.
#[derive(Debug)]
pub struct FilterRegistration {
    job_id: String,
    task: TaskKey,
    filter_ids: Vec<u64>,
}

/// A task whose filter ids are recorded but whose copies have not joined
/// their filters' entries yet.
struct PendingRegistration {
    job_id: String,
    key: TaskKey,
    entries: Vec<(Arc<DynamicFilterPhysicalExpr>, Arc<Mutex<RegisteredFilter>>)>,
}

impl PendingRegistration {
    /// The second phase of [`DynamicFilterRegistry::register`]: each copy
    /// joins its filter's entry, under that entry's lock, taking any merge
    /// already received.
    fn finish(
        self,
        ctx: &Arc<TaskContext>,
        codec: &dyn PhysicalExtensionCodec,
    ) -> FilterRegistration {
        let mut filter_ids = vec![];
        for (consumer, entry) in self.entries {
            filter_ids.push(filter_id(&consumer));
            let mut entry = entry.lock();
            if let Some((_, node)) = &entry.latest {
                apply(std::slice::from_ref(&consumer), node, ctx, codec);
            }
            entry.consumers.push((self.key, consumer, Arc::clone(ctx)));
        }
        FilterRegistration {
            job_id: self.job_id,
            task: self.key,
            filter_ids,
        }
    }
}

/// What [`DynamicFilterRegistry::apply`] did with a merge.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ApplyOutcome {
    /// Tasks here that hold the merge, or a newer one, now.
    pub applied: Vec<TaskSlot>,
    /// Tasks here that do not read the filter.
    pub not_reading: Vec<TaskSlot>,
}

impl DynamicFilterRegistry {
    /// Registers attempt `attempt` of task `task` of `job_id`, with the
    /// filters it reads (possibly none), and applies to them any merge
    /// already received. Returns `None` for a job already removed.
    pub fn register(
        &self,
        job_id: &str,
        task: TaskSlot,
        attempt: u32,
        consumers: Vec<Arc<DynamicFilterPhysicalExpr>>,
        ctx: &Arc<TaskContext>,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Option<FilterRegistration> {
        record_job(job_id, ctx.session_config().ballista_config().job_name(), 0);
        let pending = self.begin_registration(job_id, (task, attempt), consumers)?;
        Some(pending.finish(ctx, codec))
    }

    /// The first phase of [`Self::register`]: records the task and the
    /// filters it reads, under the registry lock.
    fn begin_registration(
        &self,
        job_id: &str,
        key: TaskKey,
        consumers: Vec<Arc<DynamicFilterPhysicalExpr>>,
    ) -> Option<PendingRegistration> {
        let mut state = self.state.lock();
        if state.removed.iter().any(|removed| removed == job_id) {
            return None;
        }
        state
            .tasks
            .entry(job_id.to_owned())
            .or_default()
            .insert(key, consumers.iter().map(|c| filter_id(c)).collect());
        let entries = consumers
            .into_iter()
            .map(|consumer| {
                let entry = state
                    .filters
                    .entry((job_id.to_owned(), filter_id(&consumer)))
                    .or_default();
                (consumer, Arc::clone(entry))
            })
            .collect();
        Some(PendingRegistration {
            job_id: job_id.to_owned(),
            key,
            entries,
        })
    }

    /// Forgets the filters a task registered, once it has ended. The last
    /// task of a job to end takes the job's merges with it.
    pub fn unregister(&self, registration: FilterRegistration) {
        let FilterRegistration {
            job_id,
            task,
            filter_ids,
        } = registration;
        let entries: Vec<_> = {
            let mut state = self.state.lock();
            let Some(tasks) = state.tasks.get_mut(&job_id) else {
                return;
            };
            tasks.remove(&task);
            if tasks.is_empty() {
                state.tasks.remove(&job_id);
                state.filters.retain(|(job, _), _| job != &job_id);
                return;
            }
            filter_ids
                .iter()
                .filter_map(|id| state.filters.get(&(job_id.clone(), *id)).cloned())
                .collect()
        };
        for entry in entries {
            entry
                .lock()
                .consumers
                .retain(|(registered, _, _)| registered != &task);
        }
    }

    /// Applies merge `version` of filter `filter_id`, which intersects
    /// `snapshots` producer snapshots, to every copy the job's tasks here
    /// read, unless a newer merge was already applied, and says which tasks
    /// hold it now and which do not read the filter. A task of the job that
    /// is in neither list has not registered here yet.
    pub fn apply(
        &self,
        job_id: &str,
        filter_id: u64,
        version: u64,
        snapshots: usize,
        node: PhysicalExprNode,
        codec: &dyn PhysicalExtensionCodec,
    ) -> ApplyOutcome {
        let (entry, tasks) = {
            let mut state = self.state.lock();
            let Some(tasks) = state.tasks.get(job_id).cloned() else {
                return ApplyOutcome::default();
            };
            let entry = Arc::clone(
                state
                    .filters
                    .entry((job_id.to_owned(), filter_id))
                    .or_default(),
            );
            (entry, tasks)
        };
        let mut entry = entry.lock();
        let newer = entry
            .latest
            .as_ref()
            .is_none_or(|(applied, _)| *applied < version);
        if newer {
            if let Some((_, _, ctx)) = entry.consumers.first() {
                let consumers: Vec<_> = entry
                    .consumers
                    .iter()
                    .map(|(_, consumer, _)| Arc::clone(consumer))
                    .collect();
                // A merge that fails to decode would fail again, so the
                // tasks count as holding it either way.
                if apply(&consumers, &node, &Arc::clone(ctx), codec) > 0 {
                    record_job(job_id, None, snapshots);
                }
            }
            entry.latest = Some((version, node));
        }
        // Tasks whose copies have joined the entry hold the merge now. A task
        // that reads the filter but is still joining is in neither list, so
        // the scheduler sends the merge again.
        let reading: HashSet<TaskKey> =
            entry.consumers.iter().map(|(key, _, _)| *key).collect();
        let slots = |keys: &mut dyn Iterator<Item = &TaskKey>| {
            let mut slots: Vec<TaskSlot> = keys.map(|(slot, _)| *slot).collect();
            slots.sort();
            slots.dedup();
            slots
        };
        let applied = slots(&mut reading.iter());
        let not_reading = slots(
            &mut tasks
                .iter()
                .filter(|(_, filters)| !filters.contains(&filter_id))
                .map(|(key, _)| key),
        )
        .into_iter()
        .filter(|slot| !applied.contains(slot))
        .collect();
        ApplyOutcome {
            applied,
            not_reading,
        }
    }

    /// Forgets the filters of `job_id`, and drops merges for it that arrive
    /// later.
    pub fn remove_job(&self, job_id: &str) {
        let mut state = self.state.lock();
        state.filters.retain(|(job, _), _| job != job_id);
        state.tasks.remove(job_id);
        state.reports_unsupported.remove(job_id);
        if state.removed.len() == REMOVED_JOB_MEMORY {
            state.removed.pop_front();
        }
        state.removed.push_back(job_id.to_owned());
    }

    /// Records that the scheduler does not accept reports for `job_id`.
    /// Returns `true` the first time.
    pub fn mark_reports_unsupported(&self, job_id: &str) -> bool {
        self.state
            .lock()
            .reports_unsupported
            .insert(job_id.to_owned())
    }

    /// Whether the scheduler does not accept reports for `job_id`.
    pub fn reports_unsupported(&self, job_id: &str) -> bool {
        self.state.lock().reports_unsupported.contains(job_id)
    }
}

fn apply(
    consumers: &[Arc<DynamicFilterPhysicalExpr>],
    node: &PhysicalExprNode,
    ctx: &TaskContext,
    codec: &dyn PhysicalExtensionCodec,
) -> usize {
    // A filter's expressions reference columns by index and decode without
    // a schema.
    let decoded = parse_physical_expr(node, ctx, &Schema::empty(), codec)
        .map_err(|e| e.to_string())
        .and_then(|expr| {
            as_dynamic_filter(&expr)
                .ok_or_else(|| "not a DynamicFilterPhysicalExpr".to_owned())
        });
    let source = match decoded {
        Ok(source) => source,
        Err(e) => {
            warn!("Cannot decode a dynamic filter merge, ignoring it: {e}");
            return 0;
        }
    };
    let mut applied = 0;
    for consumer in consumers {
        match consumer.update_from(&source) {
            Ok(()) => applied += 1,
            Err(e) => warn!("Cannot apply a dynamic filter merge: {e}"),
        }
    }
    debug!(
        "Applied dynamic filter {:?} to {applied} consumers",
        source.expression_id()
    );
    applied
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{Int32Array, RecordBatch};
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, col, lit};
    use datafusion::prelude::SessionContext;
    use datafusion_proto::physical_plan::DefaultPhysicalExtensionCodec;

    fn schema() -> Schema {
        Schema::new(vec![Field::new("a", DataType::Int32, false)])
    }

    fn filter() -> Arc<DynamicFilterPhysicalExpr> {
        Arc::new(DynamicFilterPhysicalExpr::new(
            vec![col("a", &schema()).unwrap()],
            lit(true),
        ))
    }

    fn a_lt(value: i32) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(
            col("a", &schema()).unwrap(),
            Operator::Lt,
            lit(value),
        ))
    }

    fn snapshot(filter: &Arc<DynamicFilterPhysicalExpr>) -> PhysicalExprNode {
        let expr: Arc<dyn PhysicalExpr> = Arc::clone(filter) as _;
        serialize_physical_expr(&expr, &DefaultPhysicalExtensionCodec {}).unwrap()
    }

    /// A copy of `filter` as another task decodes it: same id, its own state.
    fn copy(filter: &Arc<DynamicFilterPhysicalExpr>) -> Arc<DynamicFilterPhysicalExpr> {
        let ctx = SessionContext::new().task_ctx();
        let expr = parse_physical_expr(
            &snapshot(filter),
            &ctx,
            &schema(),
            &DefaultPhysicalExtensionCodec {},
        )
        .unwrap();
        as_dynamic_filter(&expr).unwrap()
    }

    fn kept(filter: &Arc<DynamicFilterPhysicalExpr>) -> Vec<i32> {
        let values = Int32Array::from((0..10).collect::<Vec<_>>());
        let batch =
            RecordBatch::try_new(Arc::new(schema()), vec![Arc::new(values.clone())])
                .unwrap();
        let mask = filter.evaluate(&batch).unwrap().into_array(10).unwrap();
        let mask = mask
            .as_any()
            .downcast_ref::<datafusion::arrow::array::BooleanArray>()
            .unwrap()
            .clone();
        (0..10).filter(|i| mask.value(*i as usize)).collect()
    }

    /// A consumer decoded before any update: same id, initial `true`.
    fn filter_with_id_of(
        filter: &Arc<DynamicFilterPhysicalExpr>,
    ) -> Arc<DynamicFilterPhysicalExpr> {
        let fresh = copy(filter);
        fresh.reset();
        fresh
    }

    const CODEC: DefaultPhysicalExtensionCodec = DefaultPhysicalExtensionCodec {};

    fn register(
        registry: &DynamicFilterRegistry,
        task: TaskSlot,
        consumer: &Arc<DynamicFilterPhysicalExpr>,
    ) -> FilterRegistration {
        register_attempt(registry, task, 0, vec![Arc::clone(consumer)])
    }

    fn register_attempt(
        registry: &DynamicFilterRegistry,
        task: TaskSlot,
        attempt: u32,
        consumers: Vec<Arc<DynamicFilterPhysicalExpr>>,
    ) -> FilterRegistration {
        let ctx = SessionContext::new().task_ctx();
        registry
            .register("job", task, attempt, consumers, &ctx, &CODEC)
            .unwrap()
    }

    fn merge_of(producer: &Arc<DynamicFilterPhysicalExpr>) -> PhysicalExprNode {
        intersect_snapshots(filter_id(producer), [&snapshot(producer)])
            .unwrap()
            .0
    }

    fn apply_merge(
        registry: &DynamicFilterRegistry,
        producer: &Arc<DynamicFilterPhysicalExpr>,
        version: u64,
    ) -> bool {
        !registry
            .apply(
                "job",
                filter_id(producer),
                version,
                1,
                merge_of(producer),
                &CODEC,
            )
            .applied
            .is_empty()
    }

    #[test]
    fn intersection_keeps_rows_every_snapshot_keeps() {
        let producer = filter();
        let other = copy(&producer);
        producer.update(a_lt(7)).unwrap();
        other.update(a_lt(4)).unwrap();
        let (merged, count) = intersect_snapshots(
            filter_id(&producer),
            [
                &snapshot(&producer),
                &snapshot(&other),
                &snapshot(&producer),
            ],
        )
        .unwrap();
        assert_eq!(count, 2, "identical snapshots are merged once");

        let consumer = filter_with_id_of(&producer);
        let registry = DynamicFilterRegistry::default();
        let _registration = register(&registry, (1, 0), &consumer);
        assert_eq!(kept(&consumer), (0..10).collect::<Vec<_>>());
        assert_eq!(
            registry
                .apply("job", filter_id(&producer), 1, count, merged, &CODEC)
                .applied,
            vec![(1, 0)]
        );
        assert_eq!(kept(&consumer), vec![0, 1, 2, 3]);
    }

    #[test]
    fn a_merge_keeps_at_most_the_newest_snapshots() {
        let producer = filter();
        let snapshots: Vec<_> = (0..20)
            .map(|i| {
                let copy = copy(&producer);
                copy.update(a_lt(i)).unwrap();
                snapshot(&copy)
            })
            .rev()
            .collect();
        let (merged, count) =
            intersect_snapshots(filter_id(&producer), &snapshots).unwrap();
        assert_eq!(count, MAX_MERGED_SNAPSHOTS);
        let consumer = filter_with_id_of(&producer);
        let registry = DynamicFilterRegistry::default();
        let _registration = register(&registry, (1, 0), &consumer);
        registry.apply("job", filter_id(&producer), 1, count, merged, &CODEC);
        // The newest snapshots are a < 19 .. a < 12: the tightest kept is 12.
        assert_eq!(kept(&consumer), (0..10).collect::<Vec<_>>());
        let (merged, _) =
            intersect_snapshots(filter_id(&producer), snapshots.iter().rev()).unwrap();
        registry.apply("job", filter_id(&producer), 2, 8, merged, &CODEC);
        assert_eq!(kept(&consumer), Vec::<i32>::new());
    }

    #[test]
    fn a_merge_received_before_a_task_registers_is_applied_on_registration() {
        let producer = filter();
        let registry = DynamicFilterRegistry::default();
        // Another task of the job is already registered.
        let _first = register(&registry, (1, 0), &filter_with_id_of(&producer));
        producer.update(a_lt(3)).unwrap();
        assert!(apply_merge(&registry, &producer, 1));
        let late = filter_with_id_of(&producer);
        let _second = register(&registry, (1, 1), &late);
        assert_eq!(kept(&late), vec![0, 1, 2]);
    }

    /// A merge that arrives before any task reading the filter registers is
    /// reported undelivered, and reaches the task when the scheduler sends
    /// it again.
    #[test]
    fn a_merge_before_its_consumer_registers_is_undelivered_until_resent() {
        let producer = filter();
        producer.update(a_lt(3)).unwrap();
        let registry = DynamicFilterRegistry::default();
        assert!(!apply_merge(&registry, &producer, 1));
        assert!(registry.state.lock().filters.is_empty());

        let consumer = filter_with_id_of(&producer);
        let _registration = register(&registry, (1, 0), &consumer);
        assert_eq!(kept(&consumer), (0..10).collect::<Vec<_>>());
        assert!(apply_merge(&registry, &producer, 1));
        assert_eq!(kept(&consumer), vec![0, 1, 2]);
    }

    #[test]
    fn a_merge_for_an_ended_or_removed_job_is_dropped() {
        let producer = filter();
        producer.update(a_lt(3)).unwrap();
        let registry = DynamicFilterRegistry::default();
        let consumer = filter_with_id_of(&producer);
        registry.unregister(register(&registry, (1, 0), &consumer));
        assert!(!apply_merge(&registry, &producer, 2));
        assert!(registry.state.lock().filters.is_empty());
        assert_eq!(kept(&consumer), (0..10).collect::<Vec<_>>());

        registry.remove_job("job");
        let ctx = SessionContext::new().task_ctx();
        assert!(
            registry
                .register("job", (1, 1), 0, vec![consumer], &ctx, &CODEC)
                .is_none(),
            "a removed job does not register again"
        );
    }

    /// Tasks of one launch can share a scan's filter; one ending leaves the
    /// others registered.
    #[test]
    fn an_ended_task_leaves_a_shared_filter_to_the_others() {
        let producer = filter();
        let registry = DynamicFilterRegistry::default();
        let shared = filter_with_id_of(&producer);
        let _stays = register(&registry, (1, 0), &shared);
        registry.unregister(register(&registry, (1, 1), &shared));
        producer.update(a_lt(5)).unwrap();
        assert!(apply_merge(&registry, &producer, 1));
        assert_eq!(kept(&shared), vec![0, 1, 2, 3, 4]);
    }

    /// The scheduler learns which tasks took a merge and which do not read
    /// the filter; a task it does not hear about has not registered yet.
    #[test]
    fn apply_tells_applied_not_reading_and_unregistered_tasks_apart() {
        let producer = filter();
        producer.update(a_lt(3)).unwrap();
        let registry = DynamicFilterRegistry::default();
        let _reads = register(&registry, (1, 0), &filter_with_id_of(&producer));
        let _other = register_attempt(&registry, (2, 0), 0, vec![]);
        let outcome = registry.apply(
            "job",
            filter_id(&producer),
            1,
            1,
            merge_of(&producer),
            &CODEC,
        );
        assert_eq!(
            outcome,
            ApplyOutcome {
                applied: vec![(1, 0)],
                not_reading: vec![(2, 0)],
            }
        );
    }

    /// A merge that lands while a task reading the filter is between the two
    /// phases of registering does not report it as `not_reading`, which
    /// would stop the scheduler from sending it later merges.
    #[test]
    fn a_task_still_registering_is_not_reported_as_not_reading() {
        let producer = filter();
        producer.update(a_lt(6)).unwrap();
        let registry = DynamicFilterRegistry::default();
        let consumer = filter_with_id_of(&producer);
        let pending = registry
            .begin_registration("job", ((1, 0), 0), vec![Arc::clone(&consumer)])
            .unwrap();
        let outcome = registry.apply(
            "job",
            filter_id(&producer),
            1,
            1,
            merge_of(&producer),
            &CODEC,
        );
        assert_eq!(outcome, ApplyOutcome::default());
        let ctx = SessionContext::new().task_ctx();
        let _registration = pending.finish(&ctx, &CODEC);
        // The merge that arrived meanwhile was kept and taken on joining.
        assert_eq!(kept(&consumer), vec![0, 1, 2, 3, 4, 5]);
        producer.update(a_lt(2)).unwrap();
        assert!(apply_merge(&registry, &producer, 2));
        assert_eq!(kept(&consumer), vec![0, 1]);
    }

    /// A retried task registers under its new attempt, so the earlier
    /// attempt ending does not take its filters.
    #[test]
    fn a_retry_keeps_its_filters_when_the_earlier_attempt_ends() {
        let producer = filter();
        let registry = DynamicFilterRegistry::default();
        let first = filter_with_id_of(&producer);
        let retry = filter_with_id_of(&producer);
        let earlier = register_attempt(&registry, (1, 0), 0, vec![first]);
        let _later = register_attempt(&registry, (1, 0), 1, vec![Arc::clone(&retry)]);
        registry.unregister(earlier);
        producer.update(a_lt(2)).unwrap();
        assert!(apply_merge(&registry, &producer, 1));
        assert_eq!(kept(&retry), vec![0, 1]);
    }

    #[test]
    fn an_older_merge_is_ignored() {
        let producer = filter();
        let consumer = filter_with_id_of(&producer);
        let registry = DynamicFilterRegistry::default();
        let _registration = register(&registry, (1, 0), &consumer);
        producer.update(a_lt(3)).unwrap();
        assert!(apply_merge(&registry, &producer, 2));
        producer.update(a_lt(8)).unwrap();
        // Already delivered a newer one.
        assert!(apply_merge(&registry, &producer, 1));
        assert_eq!(kept(&consumer), vec![0, 1, 2]);
    }

    /// A task's options reach its executor as key-value pairs applied in
    /// order. Whatever that order, join filters end up off.
    #[test]
    fn join_filters_stay_off_on_the_executor() {
        use crate::config::{
            BALLISTA_EXECUTION_MODE, BALLISTA_PIPELINED_DYNAMIC_FILTERS_ENABLED,
        };
        use crate::extension::SessionConfigHelperExt;
        let mut planned = SessionConfig::new_with_ballista()
            .set_str(BALLISTA_EXECUTION_MODE, "pipelined")
            .set_str(BALLISTA_PIPELINED_DYNAMIC_FILTERS_ENABLED, "true");
        set_pipelined_dynamic_filter_options(planned.options_mut());
        let pairs = planned.to_key_value_pairs();
        for pairs in [pairs.clone(), pairs.into_iter().rev().collect()] {
            let restored = SessionConfig::new_with_ballista()
                // The umbrella turned on last, as an untouched default would.
                .set_bool("datafusion.optimizer.enable_dynamic_filter_pushdown", true)
                .update_from_key_value_pair(&pairs);
            let restored = with_pipelined_dynamic_filter_options(restored);
            let optimizer = &restored.options().optimizer;
            assert!(!optimizer.enable_join_dynamic_filter_pushdown);
            assert!(optimizer.enable_topk_dynamic_filter_pushdown);
            assert!(optimizer.enable_aggregate_dynamic_filter_pushdown);
        }
        // Without the fix-up, restoring the umbrella after the operator
        // options turns join filters back on.
        let mut umbrella_last = planned.to_key_value_pairs();
        let umbrella = umbrella_last
            .iter()
            .position(|pair| {
                pair.key == "datafusion.optimizer.enable_dynamic_filter_pushdown"
            })
            .unwrap();
        let mut pair = umbrella_last.remove(umbrella);
        pair.value = Some("true".to_owned());
        umbrella_last.push(pair);
        let restored =
            SessionConfig::new_with_ballista().update_from_key_value_pair(&umbrella_last);
        assert!(
            restored
                .options()
                .optimizer
                .enable_join_dynamic_filter_pushdown
        );
        let restored = with_pipelined_dynamic_filter_options(restored);
        assert!(
            !restored
                .options()
                .optimizer
                .enable_join_dynamic_filter_pushdown
        );
        // A staged job is left alone.
        let staged = with_pipelined_dynamic_filter_options(
            SessionConfig::new_with_ballista()
                .set_str(BALLISTA_PIPELINED_DYNAMIC_FILTERS_ENABLED, "true"),
        );
        assert!(
            !staged
                .options()
                .optimizer
                .enable_topk_dynamic_filter_pushdown
        );
    }

    fn produced(filter: &Arc<DynamicFilterPhysicalExpr>) -> ProducedFilter {
        ProducedFilter {
            kind: "SortExec",
            filter: Arc::clone(filter),
        }
    }

    /// An update made between starting the reporters and the reporter task
    /// running is still reported.
    #[tokio::test]
    async fn an_update_right_after_start_is_reported() {
        let producer = filter();
        let (report, reports) = recording_reporter();
        let reporters =
            FilterReporters::start(vec![produced(&producer)], Arc::new(CODEC), report);
        producer.update(a_lt(4)).unwrap();
        reporters.finish().await;
        assert_eq!(reports.lock().len(), 1);
    }

    type Reports = Arc<Mutex<Vec<(u32, PhysicalExprNode)>>>;

    fn recording_reporter() -> (ReportFn, Reports) {
        let reports = Arc::new(Mutex::new(vec![]));
        let sink = Arc::clone(&reports);
        let report: ReportFn = Arc::new(move |index, _, node| {
            sink.lock().push((index, node));
            Box::pin(async {})
        });
        (report, reports)
    }

    #[tokio::test]
    async fn reporters_report_updates_and_the_final_state() {
        let producer = filter();
        let (report, reports) = recording_reporter();
        let reporters =
            FilterReporters::start(vec![produced(&producer)], Arc::new(CODEC), report);
        producer.update(a_lt(5)).unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        producer.update(a_lt(2)).unwrap();
        reporters.finish().await;
        let reports = reports.lock();
        assert!(!reports.is_empty());
        let (index, last) = reports.last().unwrap();
        assert_eq!(*index, 0);
        let consumer = filter_with_id_of(&producer);
        let ctx = SessionContext::new().task_ctx();
        apply(std::slice::from_ref(&consumer), last, &ctx, &CODEC);
        assert_eq!(kept(&consumer), vec![0, 1]);
    }

    #[tokio::test]
    async fn dropped_reporters_stop() {
        let producer = filter();
        let (report, _) = recording_reporter();
        let reporters =
            FilterReporters::start(vec![produced(&producer)], Arc::new(CODEC), report);
        let handles: Vec<_> =
            reporters.handles.iter().map(|h| h.abort_handle()).collect();
        drop(reporters.stop);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(handles.iter().all(|h| h.is_finished()));
    }

    #[tokio::test]
    async fn a_filter_never_updated_is_never_reported() {
        let report: ReportFn = Arc::new(|_, _, _| panic!("nothing to report"));
        FilterReporters::start(vec![produced(&filter())], Arc::new(CODEC), report)
            .finish()
            .await;
    }
}
