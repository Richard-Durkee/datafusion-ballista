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

//! Measures the scheduler on its own, at the scale of a large cluster, on one
//! machine.
//!
//! It runs a real scheduler in this process and gives it mock executors. A
//! mock executor receives a task, waits `--task-ms`, and reports success with
//! as many operator metrics, shuffle partitions and column statistics as a real
//! one would, without reading or computing anything. What is left is the
//! scheduler's own work: planning, binding, encoding and launching tasks, and
//! handling their status updates. The scheduler is called directly, so the cost
//! of decoding requests is left out.
//!
//! `--partitions` takes a list of sizes. The report shows the scheduler's time
//! per task at each size, which stays flat if the scheduler scales linearly
//! with the number of tasks in a stage.

use ballista_core::JobId;
use ballista_core::config::TaskSchedulingPolicy;
use ballista_core::error::{BallistaError, Result};
use ballista_core::execution_plans::{
    RangeShuffleReaderExec, RangeShuffleWriterExec, ShuffleReaderExec, ShuffleWriter,
    ShuffleWriterExec, SortShuffleWriterExec,
};
use ballista_core::extension::SessionConfigExt;
use ballista_core::hll::{DEFAULT_PRECISION, HyperLogLog, HyperLogLogUnion};
use ballista_core::serde::BallistaCodec;
use ballista_core::serde::protobuf::executor_grpc_server::{
    ExecutorGrpc, ExecutorGrpcServer,
};
use ballista_core::serde::protobuf::scheduler_grpc_server::SchedulerGrpc;
use ballista_core::serde::protobuf::{
    CancelTasksParams, CancelTasksResult, ColumnSketch, JobStatus, LaunchMultiTaskParams,
    LaunchMultiTaskResult, LaunchTaskParams, LaunchTaskResult, MultiTaskDefinition,
    NamedCount, OperatorMetric, OperatorMetricsSet, RemoveJobDataParams,
    RemoveJobDataResult, ShuffleWritePartition, SketchType, StopExecutorParams,
    StopExecutorResult, SuccessfulTask, TaskColumnStats, TaskStatus,
    UpdateTaskStatusParams, job_status, operator_metric, task_status,
};
use ballista_core::serde::scheduler::{
    ExecutorData, ExecutorMetadata, ExecutorOperatingSystemSpecification,
    ExecutorSpecification,
};
use ballista_core::utils::{default_config_producer, default_session_builder};
use ballista_scheduler::cluster::BallistaCluster;
use ballista_scheduler::config::SchedulerConfig;
use ballista_scheduler::metrics::NoopMetricsCollector;
use ballista_scheduler::scheduler_server::{SchedulerServer, timestamp_millis};
use ballista_scheduler::state::executor_manager::ExecutorManager;
use ballista_scheduler::state::task_manager::TaskLauncher;
use datafusion::arrow::array::Int64Array;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_expr::Partitioning;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use datafusion::prelude::{CsvReadOptions, SessionConfig, SessionContext};
use datafusion_proto::physical_plan::AsExecutionPlan;
use datafusion_proto::protobuf::{LogicalPlanNode, PhysicalPlanNode};
use futures::future::try_join_all;
use serde::Serialize;
use std::alloc::{GlobalAlloc, Layout};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use structopt::StructOpt;
use tokio::sync::mpsc;
use tonic::{Request, Response, Status};

/// Counts the bytes that are allocated and not yet freed.
struct CountingAllocator<A>(A);

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

unsafe impl<A: GlobalAlloc> GlobalAlloc for CountingAllocator<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        unsafe { self.0.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { self.0.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE_BYTES.fetch_add(
            new_size as isize - layout.size() as isize,
            Ordering::Relaxed,
        );
        unsafe { self.0.realloc(ptr, layout, new_size) }
    }
}

#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOC: CountingAllocator<mimalloc::MiMalloc> =
    CountingAllocator(mimalloc::MiMalloc);

#[cfg(not(feature = "mimalloc"))]
#[global_allocator]
static ALLOC: CountingAllocator<std::alloc::System> =
    CountingAllocator(std::alloc::System);

type Scheduler = SchedulerServer<LogicalPlanNode, PhysicalPlanNode>;

/// Joins, aggregates and sorts, so a job has scans, a shuffle join, a two-phase
/// aggregate and a final merge.
const DEFAULT_SQL: &str = "select a.g, sum(a.v) as s, count(b.v) as c \
     from a join b on a.k = b.k group by a.g order by s";

#[derive(Debug, StructOpt, Clone)]
#[structopt(
    name = "scheduler_bench",
    about = "Benchmark the scheduler with mock executors."
)]
struct Opt {
    /// Partitions of each table scan and shuffle, as a comma-separated list of
    /// sizes to run one after the other.
    #[structopt(long, use_delimiter = true, default_value = "64,256,1024")]
    partitions: Vec<usize>,

    #[structopt(long, default_value = "32")]
    executors: usize,

    #[structopt(long, default_value = "8")]
    vcores: u32,

    /// Jobs to run at each size.
    #[structopt(long, default_value = "4")]
    jobs: usize,

    /// Jobs in flight at the same time.
    #[structopt(long, default_value = "1")]
    concurrency: usize,

    /// How long a mock executor takes to run a task, in milliseconds.
    #[structopt(long, default_value = "0")]
    task_ms: u64,

    /// Metrics each operator reports for each partition of a task.
    #[structopt(long, default_value = "8")]
    metrics_per_operator: usize,

    /// The query to plan and run, over tables `a` and `b`, which each have the
    /// Int64 columns `k`, `g` and `v`.
    #[structopt(long, default_value = DEFAULT_SQL)]
    sql: String,

    /// Session setting for the jobs, as key=value (repeatable).
    #[structopt(short = "c", long = "config", number_of_values = 1)]
    config_overrides: Vec<String>,

    /// Write the results as JSON to this file.
    #[structopt(short = "o", long, parse(from_os_str))]
    output: Option<PathBuf>,
}

/// The parts of a task's plan that its report depends on.
struct TaskShape {
    /// How many partitions each operator that reports metrics has, in the
    /// order of `collect_plan_metrics`.
    operator_partitions: Vec<usize>,
    /// Partitions the task writes, or `None` if it writes one for each
    /// partition it reads.
    output_partitions: Option<usize>,
    is_sort_shuffle: bool,
    /// Columns the task writes, and which of them the output is hashed on.
    columns: usize,
    hashed_columns: Vec<usize>,
    /// The stages whose shuffles the task reads.
    input_stages: Vec<u32>,
}

#[derive(Default)]
struct StageTimes {
    launched: Option<Instant>,
    last_report: Option<Instant>,
    input_stages: Vec<u32>,
}

/// What the mock executors saw, shared by all of them.
#[derive(Default)]
struct Observed {
    stages: HashMap<(String, u32), StageTimes>,
    tasks: usize,
    plan_bytes: usize,
}

impl Observed {
    fn launched(&mut self, task: &MultiTaskDefinition) {
        self.tasks += task.task_ids.len();
        self.plan_bytes += task.plan.len();
        self.stage(task).launched.get_or_insert_with(Instant::now);
    }

    fn stage(&mut self, task: &MultiTaskDefinition) -> &mut StageTimes {
        let key = (task.job_id.clone(), task.stage_id);
        self.stages.entry(key).or_default()
    }

    /// For each stage that reads shuffles, the time from the last task report
    /// of the stages it reads to its first launch.
    fn handoffs(&self) -> Vec<Duration> {
        let handoff = |((job, _), stage): (&(String, u32), &StageTimes)| {
            let inputs_done = stage
                .input_stages
                .iter()
                .filter_map(|input| self.stages.get(&(job.clone(), *input))?.last_report)
                .max()?;
            Some(stage.launched?.saturating_duration_since(inputs_done))
        };
        self.stages.iter().filter_map(handoff).collect()
    }
}

/// Answers the calls the scheduler makes to its executors when a job is done.
struct MockExecutorService;

#[async_trait::async_trait]
impl ExecutorGrpc for MockExecutorService {
    async fn launch_task(
        &self,
        _: Request<LaunchTaskParams>,
    ) -> std::result::Result<Response<LaunchTaskResult>, Status> {
        Err(Status::unimplemented("tasks go through MockLauncher"))
    }

    async fn launch_multi_task(
        &self,
        _: Request<LaunchMultiTaskParams>,
    ) -> std::result::Result<Response<LaunchMultiTaskResult>, Status> {
        Err(Status::unimplemented("tasks go through MockLauncher"))
    }

    async fn stop_executor(
        &self,
        _: Request<StopExecutorParams>,
    ) -> std::result::Result<Response<StopExecutorResult>, Status> {
        Ok(Response::new(StopExecutorResult {}))
    }

    async fn cancel_tasks(
        &self,
        _: Request<CancelTasksParams>,
    ) -> std::result::Result<Response<CancelTasksResult>, Status> {
        Ok(Response::new(CancelTasksResult { cancelled: true }))
    }

    async fn remove_job_data(
        &self,
        _: Request<RemoveJobDataParams>,
    ) -> std::result::Result<Response<RemoveJobDataResult>, Status> {
        Ok(Response::new(RemoveJobDataResult {}))
    }
}

/// Starts the service that all mock executors share, and returns its port.
async fn start_executor_service() -> Result<u16> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let service = ExecutorGrpcServer::new(MockExecutorService);
    let connections = futures::stream::unfold(listener, |listener| async move {
        let connection = listener.accept().await.map(|(stream, _)| stream);
        Some((connection, listener))
    });
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(connections),
    );
    Ok(port)
}

/// Hands launched tasks to the mock executors, which run on their own runtime.
struct MockLauncher {
    tasks: mpsc::UnboundedSender<(String, Vec<MultiTaskDefinition>)>,
    observed: Arc<Mutex<Observed>>,
}

#[async_trait::async_trait]
impl TaskLauncher for MockLauncher {
    async fn launch_tasks(
        &self,
        executor: &ExecutorMetadata,
        tasks: Vec<MultiTaskDefinition>,
        _executor_manager: &ExecutorManager,
    ) -> Result<HashSet<JobId>> {
        {
            let mut observed = self.observed.lock().unwrap();
            tasks.iter().for_each(|task| observed.launched(task));
        }
        self.tasks
            .send((executor.id.clone(), tasks))
            .map_err(|e| BallistaError::Internal(e.to_string()))?;
        Ok(HashSet::new())
    }
}

fn as_shuffle_writer(plan: &dyn ExecutionPlan) -> Option<&dyn ShuffleWriter> {
    if let Some(writer) = plan.downcast_ref::<SortShuffleWriterExec>() {
        Some(writer)
    } else if let Some(writer) = plan.downcast_ref::<RangeShuffleWriterExec>() {
        Some(writer)
    } else {
        plan.downcast_ref::<ShuffleWriterExec>()
            .map(|writer| writer as &dyn ShuffleWriter)
    }
}

/// Adds the partition count of each operator that reports metrics. A hash
/// writer reports for the partitions it reads.
fn add_operator_partitions(plan: &Arc<dyn ExecutionPlan>, counts: &mut Vec<usize>) {
    if plan.metrics().is_some() {
        let is_hash_writer =
            plan.is::<SortShuffleWriterExec>() || plan.is::<ShuffleWriterExec>();
        let source = if is_hash_writer {
            plan.children()[0]
        } else {
            plan
        };
        counts.push(source.output_partitioning().partition_count());
    }
    for child in plan.children() {
        add_operator_partitions(child, counts);
    }
}

fn add_input_stages(plan: &Arc<dyn ExecutionPlan>, stages: &mut Vec<u32>) {
    if let Some(reader) = plan.downcast_ref::<ShuffleReaderExec>() {
        stages.push(reader.stage_id as u32);
    } else if let Some(reader) = plan.downcast_ref::<RangeShuffleReaderExec>() {
        stages.push(reader.stage_id as u32);
    }
    for child in plan.children() {
        add_input_stages(child, stages);
    }
}

/// Decodes a task's plan the way an executor does.
fn task_shape(
    task: &MultiTaskDefinition,
    codec: &BallistaCodec,
    ctx: &TaskContext,
) -> Result<TaskShape> {
    let plan: Arc<dyn ExecutionPlan> = PhysicalPlanNode::try_decode(&task.plan)?
        .try_into_physical_plan(ctx, codec.physical_extension_codec())?;
    let mut operator_partitions = vec![];
    add_operator_partitions(&plan, &mut operator_partitions);
    let mut input_stages = vec![];
    add_input_stages(&plan, &mut input_stages);
    let Some(writer) = as_shuffle_writer(plan.as_ref()) else {
        return Err(BallistaError::Internal(format!(
            "the mock executors don't know how to run a {}",
            plan.name()
        )));
    };
    let output = writer.shuffle_output_partitioning();
    // A task that keeps the partitions of its input also keeps their hash keys.
    let hashed_columns =
        match output.unwrap_or_else(|| plan.children()[0].output_partitioning()) {
            Partitioning::Hash(keys, _) => keys
                .iter()
                .filter_map(|key| Some(key.downcast_ref::<Column>()?.index()))
                .collect(),
            _ => vec![],
        };
    Ok(TaskShape {
        operator_partitions,
        output_partitions: output.map(|partitioning| partitioning.partition_count()),
        is_sort_shuffle: plan.is::<SortShuffleWriterExec>(),
        columns: plan.children()[0].schema().fields().len(),
        hashed_columns,
        input_stages,
    })
}

/// A sketch of many distinct values, encoded the way an executor sends it.
fn distinct_count_sketch() -> Result<Vec<u8>> {
    let mut sketch = HyperLogLog::new(DEFAULT_PRECISION);
    let values = Int64Array::from_iter_values(0..100_000);
    sketch.update(&values, &mut vec![])?;
    // A task merges the sketches of its partitions, which also packs them.
    let mut union = HyperLogLogUnion::new(DEFAULT_PRECISION);
    union.update(&sketch);
    Ok(union.to_sketch().to_bytes())
}

/// The reports of `task`'s tasks, as an executor sends them on success.
fn successful_statuses(
    executor_id: &str,
    task: &MultiTaskDefinition,
    shape: &TaskShape,
    metrics_per_operator: usize,
    sketch: &[u8],
) -> Vec<TaskStatus> {
    let now = timestamp_millis();
    task.task_ids
        .iter()
        .map(|id| {
            let partitions: Vec<u64> = match shape.output_partitions {
                Some(n) => (0..n as u64).collect(),
                None => id
                    .global_output_partition_ids
                    .iter()
                    .map(|p| u64::from(*p))
                    .collect(),
            };
            let metrics = shape.operator_partitions.iter().map(|partitions| {
                let metrics = (0..*partitions as u32).flat_map(|partition| {
                    (0..metrics_per_operator).map(move |i| OperatorMetric {
                        partition: Some(partition),
                        metric: Some(if i == 0 {
                            operator_metric::Metric::OutputRows(1000)
                        } else {
                            operator_metric::Metric::Count(NamedCount {
                                name: format!("metric_{i}"),
                                value: 1,
                            })
                        }),
                    })
                });
                OperatorMetricsSet {
                    metrics: metrics.collect(),
                }
            });
            TaskStatus {
                task_id: id.task_id,
                job_id: task.job_id.clone(),
                stage_id: task.stage_id,
                stage_attempt_num: task.stage_attempt_num,
                launch_time: task.launch_time,
                start_exec_time: now,
                end_exec_time: now,
                metrics: metrics.collect(),
                status: Some(task_status::Status::Successful(SuccessfulTask {
                    executor_id: executor_id.to_owned(),
                    partitions: partitions
                        .into_iter()
                        .map(|partition_id| ShuffleWritePartition {
                            partition_id,
                            num_batches: 1,
                            num_rows: 1000,
                            num_bytes: MOCK_PARTITION_BYTES,
                            file_id: Some(u64::from(id.task_id)),
                            is_sort_shuffle: shape.is_sort_shuffle,
                        })
                        .collect(),
                    runtime_stats: vec![],
                    task_column_stats: (0..shape.columns)
                        .map(|column| TaskColumnStats {
                            column: column as u32,
                            null_count: 0,
                            sketches: shape
                                .hashed_columns
                                .iter()
                                .filter(|hashed| **hashed == column)
                                .map(|_| ColumnSketch {
                                    r#type: SketchType::Hll as i32,
                                    data: sketch.to_vec(),
                                })
                                .collect(),
                        })
                        .collect(),
                    runtime_filters: vec![],
                    window_state: vec![],
                })),
            }
        })
        .collect()
}

/// The reported size of each shuffle partition a task writes. Large enough
/// that the adaptive planner neither merges partitions nor turns the join into
/// a broadcast, so a stage keeps the requested number of partitions.
const MOCK_PARTITION_BYTES: u64 = 64 * 1024 * 1024;

/// Ends the program, because a job whose tasks don't report never finishes.
fn fail(error: impl std::fmt::Display) -> ! {
    eprintln!("Error in a mock executor: {error}");
    std::process::exit(1)
}

/// Runs the tasks that arrive on `tasks`.
async fn run_mock_executors(
    scheduler: Scheduler,
    mut tasks: mpsc::UnboundedReceiver<(String, Vec<MultiTaskDefinition>)>,
    observed: Arc<Mutex<Observed>>,
    opt: Opt,
) {
    let codec = Arc::new(BallistaCodec::default());
    let ctx =
        SessionContext::new_with_config(SessionConfig::new_with_ballista()).task_ctx();
    let sketch: Arc<[u8]> = distinct_count_sketch().unwrap_or_else(|e| fail(e)).into();
    while let Some((executor_id, tasks)) = tasks.recv().await {
        for task in tasks {
            let scheduler = scheduler.clone();
            let observed = Arc::clone(&observed);
            let (codec, ctx) = (Arc::clone(&codec), Arc::clone(&ctx));
            let (executor_id, sketch) = (executor_id.clone(), Arc::clone(&sketch));
            let (task_ms, per_operator) = (opt.task_ms, opt.metrics_per_operator);
            tokio::spawn(async move {
                let mut shape =
                    task_shape(&task, &codec, &ctx).unwrap_or_else(|e| fail(e));
                if task_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(task_ms)).await;
                }
                let task_status = successful_statuses(
                    &executor_id,
                    &task,
                    &shape,
                    per_operator,
                    &sketch,
                );
                {
                    let mut observed = observed.lock().unwrap();
                    let stage = observed.stage(&task);
                    stage.input_stages = std::mem::take(&mut shape.input_stages);
                    stage.last_report = Some(Instant::now());
                }
                let result = SchedulerGrpc::update_task_status(
                    &scheduler,
                    Request::new(UpdateTaskStatusParams {
                        executor_id,
                        task_status,
                    }),
                )
                .await;
                if let Err(e) = result {
                    fail(e);
                }
            });
        }
    }
}

#[derive(Debug, Serialize)]
struct SizeResult {
    partitions: usize,
    jobs: usize,
    tasks: usize,
    elapsed_ms: f64,
    /// Time the scheduler's threads were busy, divided by tasks, in
    /// microseconds. Leaves out the time spent waiting for the mock executors.
    busy_us_per_task: f64,
    job_ms_p50: f64,
    job_ms_max: f64,
    /// Time from the last task report of the stages that a stage reads to its
    /// first launch, or `None` if no stage reads another.
    handoff_ms_p50: Option<f64>,
    handoff_ms_max: Option<f64>,
    handoffs: usize,
    plan_mib_sent: f64,
    /// Heap the scheduler still holds for each finished job.
    retained_kib_per_job: f64,
}

#[derive(Serialize)]
struct Report {
    ballista_version: &'static str,
    arguments: Vec<String>,
    results: Vec<SizeResult>,
}

fn millis(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// The value `fraction` of the way through `values` in ascending order.
fn quantile(mut values: Vec<Duration>, fraction: f64) -> f64 {
    values.sort_unstable();
    let index = (values.len().saturating_sub(1) as f64 * fraction).round() as usize;
    values.get(index).copied().map_or(0.0, millis)
}

/// Writes `files` one-row CSV files, so a scan has that many partitions.
fn write_table(dir: &Path, files: usize) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for i in 0..files {
        std::fs::write(dir.join(format!("{i:06}.csv")), "1,1,1\n")?;
    }
    Ok(())
}

async fn logical_plan(
    ctx: &SessionContext,
    dir: &Path,
    sql: &str,
) -> Result<LogicalPlan> {
    let schema = Schema::new(
        ["k", "g", "v"]
            .map(|name| Field::new(name, DataType::Int64, false))
            .to_vec(),
    );
    for table in ["a", "b"] {
        let path = dir.join(table);
        let options = CsvReadOptions::new().schema(&schema).has_header(false);
        ctx.register_csv(table, path.to_str().expect("a UTF-8 path"), options)
            .await?;
    }
    Ok(ctx.sql(sql).await?.into_unoptimized_plan())
}

/// Submits one job and waits for it to finish.
async fn run_job(
    scheduler: &Scheduler,
    ctx: Arc<SessionContext>,
    plan: &LogicalPlan,
) -> Result<Duration> {
    let (sender, mut statuses) = mpsc::channel::<JobStatus>(16);
    let start = Instant::now();
    scheduler
        .submit_job("scheduler_bench", ctx, plan, Some(sender))
        .await?;
    while let Some(status) = statuses.recv().await {
        match status.status {
            Some(job_status::Status::Successful(_)) => return Ok(start.elapsed()),
            Some(job_status::Status::Failed(failed)) => {
                return Err(BallistaError::General(failed.error));
            }
            _ => {}
        }
    }
    Err(BallistaError::Internal(
        "the scheduler dropped the job without a final status".to_owned(),
    ))
}

async fn run_size(
    opt: &Opt,
    partitions: usize,
    executor_runtime: &tokio::runtime::Handle,
) -> Result<SizeResult> {
    let dir = tempfile::tempdir()?;
    write_table(&dir.path().join("a"), partitions)?;
    write_table(&dir.path().join("b"), partitions)?;

    let observed = Arc::new(Mutex::new(Observed::default()));
    let (sender, receiver) = mpsc::unbounded_channel();
    let config = SchedulerConfig {
        // The mock executors send no heartbeats.
        executor_timeout_seconds: u64::from(u32::MAX),
        ..SchedulerConfig::default()
            .with_scheduler_policy(TaskSchedulingPolicy::PushStaged)
    };
    let cluster = BallistaCluster::new_memory(
        "localhost:50050",
        Arc::new(default_session_builder),
        Arc::new(default_config_producer),
    );
    let cluster_state = cluster.cluster_state();
    let executor_port = executor_runtime
        .spawn(start_executor_service())
        .await
        .map_err(|e| BallistaError::Internal(e.to_string()))??;
    let mut scheduler = Scheduler::new_with_task_launcher(
        "localhost:50050".to_owned(),
        cluster,
        BallistaCodec::default(),
        Arc::new(config),
        Arc::new(NoopMetricsCollector::default()),
        Arc::new(MockLauncher {
            tasks: sender,
            observed: Arc::clone(&observed),
        }),
    );
    scheduler.init().await?;
    for i in 0..opt.executors {
        let id = format!("mock-executor-{i}");
        let metadata = ExecutorMetadata {
            id: id.clone(),
            host: "127.0.0.1".to_owned(),
            port: 0,
            grpc_port: executor_port,
            specification: ExecutorSpecification::default().with_vcores(opt.vcores),
            os_info: ExecutorOperatingSystemSpecification::default(),
        };
        let data = ExecutorData {
            executor_id: id,
            total_vcores: opt.vcores,
            available_vcores: opt.vcores,
        };
        cluster_state.register_executor(metadata, data).await?;
    }
    executor_runtime.spawn(run_mock_executors(
        scheduler.clone(),
        receiver,
        Arc::clone(&observed),
        opt.clone(),
    ));

    let mut session =
        SessionConfig::new_with_ballista().with_target_partitions(partitions);
    for kv in &opt.config_overrides {
        let (key, value) = kv.split_once('=').ok_or_else(|| {
            BallistaError::Configuration(format!("expected key=value, got '{kv}'"))
        })?;
        session.options_mut().set(key.trim(), value.trim())?;
    }
    let ctx = scheduler
        .state
        .session_manager
        .create_or_update_session("scheduler_bench", &session)
        .await?;
    let plan = logical_plan(&ctx, dir.path(), &opt.sql).await?;

    // Not measured: fills the caches that later jobs share.
    run_job(&scheduler, Arc::clone(&ctx), &plan).await?;
    settle().await;
    *observed.lock().unwrap() = Observed::default();

    let live_before = LIVE_BYTES.load(Ordering::Relaxed);
    let next_job = Arc::new(Mutex::new(0..opt.jobs));
    let busy_before = busy_time();
    let start = Instant::now();
    let clients = (0..opt.concurrency.max(1)).map(|_| {
        let (scheduler, ctx, plan) = (scheduler.clone(), Arc::clone(&ctx), plan.clone());
        let next_job = Arc::clone(&next_job);
        tokio::spawn(async move {
            let mut times = vec![];
            while { next_job.lock().unwrap().next() }.is_some() {
                times.push(run_job(&scheduler, Arc::clone(&ctx), &plan).await?);
            }
            Ok::<_, BallistaError>(times)
        })
    });
    let job_times: Vec<Duration> = try_join_all(clients)
        .await
        .map_err(|e| BallistaError::Internal(e.to_string()))?
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .concat();
    let elapsed = start.elapsed();

    // After the pause, since a thread only updates its busy time when it runs
    // out of work.
    settle().await;
    let busy = busy_time() - busy_before;
    let observed = std::mem::take(&mut *observed.lock().unwrap());
    let (tasks, plan_bytes) = (observed.tasks, observed.plan_bytes);
    let handoffs = observed.handoffs();
    let handoff =
        |fraction| (!handoffs.is_empty()).then(|| quantile(handoffs.clone(), fraction));
    let handoff_count = handoffs.len();
    let (handoff_ms_p50, handoff_ms_max) = (handoff(0.5), handoff(1.0));
    drop((observed, handoffs));
    let retained = LIVE_BYTES.load(Ordering::Relaxed) - live_before;
    Ok(SizeResult {
        partitions,
        jobs: job_times.len(),
        tasks,
        elapsed_ms: millis(elapsed),
        busy_us_per_task: busy.as_secs_f64() * 1e6 / tasks.max(1) as f64,
        job_ms_p50: quantile(job_times.clone(), 0.5),
        job_ms_max: quantile(job_times, 1.0),
        handoff_ms_p50,
        handoff_ms_max,
        handoffs: handoff_count,
        plan_mib_sent: plan_bytes as f64 / (1024.0 * 1024.0),
        retained_kib_per_job: retained as f64 / 1024.0 / opt.jobs.max(1) as f64,
    })
}

/// How long the threads of the scheduler's runtime have been busy so far.
fn busy_time() -> Duration {
    let metrics = tokio::runtime::Handle::current().metrics();
    (0..metrics.num_workers())
        .map(|worker| metrics.worker_total_busy_duration(worker))
        .sum()
}

/// Gives the scheduler time to finish what it does after a job's final status.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(500)).await;
}

fn main() -> Result<()> {
    env_logger::init();
    let opt = Opt::from_args();
    if opt.executors == 0 || opt.vcores == 0 || opt.jobs == 0 {
        return Err(BallistaError::Configuration(
            "--executors, --vcores and --jobs must be at least 1".to_owned(),
        ));
    }
    // The mock executors get their own threads, so that they don't take turns
    // with the scheduler on its runtime.
    let runtime = || {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
    };
    let scheduler_runtime = runtime()?;
    let executor_runtime = runtime()?;

    println!(
        "{:>10} {:>5} {:>8} {:>12} {:>11} {:>11} {:>11} {:>13} {:>13} {:>14}",
        "partitions",
        "jobs",
        "tasks",
        "busy us/task",
        "job p50 ms",
        "job max ms",
        "plans MiB",
        "handoff p50",
        "handoff max",
        "retained KiB"
    );
    let handoff = |ms: Option<f64>| ms.map_or("-".to_owned(), |ms| format!("{ms:.2}"));
    let mut results = vec![];
    for &partitions in &opt.partitions {
        let r = scheduler_runtime.block_on(run_size(
            &opt,
            partitions,
            executor_runtime.handle(),
        ))?;
        println!(
            "{:>10} {:>5} {:>8} {:>12.1} {:>11.1} {:>11.1} {:>11.1} {:>13} {:>13} {:>14.0}",
            r.partitions,
            r.jobs,
            r.tasks,
            r.busy_us_per_task,
            r.job_ms_p50,
            r.job_ms_max,
            r.plan_mib_sent,
            handoff(r.handoff_ms_p50),
            handoff(r.handoff_ms_max),
            r.retained_kib_per_job
        );
        results.push(r);
    }

    if let Some(path) = &opt.output {
        let report = Report {
            ballista_version: env!("CARGO_PKG_VERSION"),
            arguments: std::env::args().skip(1).collect(),
            results,
        };
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| BallistaError::General(e.to_string()))?;
        std::fs::write(path, json)?;
        println!("Results written to {}", path.display());
    }
    // The scheduler's background tasks never end, so don't wait for them.
    scheduler_runtime.shutdown_background();
    executor_runtime.shutdown_background();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::repartition::RepartitionExec;

    async fn run(sql: &str, metrics_per_operator: usize) -> Result<SizeResult> {
        let opt = Opt::from_iter([
            "scheduler_bench",
            "--executors=2",
            "--vcores=4",
            "--jobs=2",
            "--metrics-per-operator",
            &metrics_per_operator.to_string(),
            "--config=ballista.scheduler.max_partitions_per_task=1",
            "--sql",
            sql,
        ]);
        run_size(&opt, 8, &tokio::runtime::Handle::current()).await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn runs_a_join_with_mock_executors() -> Result<()> {
        let result = run(DEFAULT_SQL, 1).await?;
        // Each job scans two tables, joins them and sums the groups, with 8
        // tasks in every stage but the last, which merges the groups.
        assert_eq!((result.jobs, result.tasks), (2, 2 * 33));
        // The scans read no shuffle, so they have no handoff.
        assert_eq!(result.handoffs, 2 * 3);
        assert!(result.handoff_ms_max > Some(0.0), "{result:?}");
        assert!(result.busy_us_per_task > 0.0, "{result:?}");

        // The scheduler skips metrics that don't match the plan of the stage,
        // so more of them only take more memory if the mock executors send them
        // in the right shape.
        let more = run(DEFAULT_SQL, 101).await?;
        let added = more.retained_kib_per_job - result.retained_kib_per_job;
        let metrics = (result.tasks / result.jobs * 100) as f64;
        assert!(added * 1024.0 > metrics * 50.0, "{result:?} {more:?}");
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_job_without_a_shuffle_has_no_handoff() -> Result<()> {
        let result = run("select v + 1 from a", 1).await?;
        assert_eq!((result.handoffs, result.handoff_ms_p50), (0, None));
        Ok(())
    }

    /// The size that the documentation of
    /// `ballista.shuffle.collect_distinct_counts` gives for a real sketch.
    #[test]
    fn a_sketch_is_as_large_as_a_real_one() -> Result<()> {
        let size = distinct_count_sketch()?.len();
        assert!((2048..2300).contains(&size), "{size}");
        Ok(())
    }

    #[test]
    fn a_task_that_keeps_its_partitions_reports_their_hash_keys() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("v", DataType::Int64, false),
            Field::new("k", DataType::Int64, false),
        ]));
        let keys = vec![Arc::new(Column::new("k", 1)) as _];
        let input = RepartitionExec::try_new(
            Arc::new(EmptyExec::new(schema)),
            Partitioning::Hash(keys, 4),
        )?;
        let plan: Arc<dyn ExecutionPlan> = Arc::new(ShuffleWriterExec::try_new(
            JobId::new("job"),
            1,
            Arc::new(input),
            String::new(),
        )?);
        let codec = BallistaCodec::default();
        let node = PhysicalPlanNode::try_from_physical_plan(
            plan,
            codec.physical_extension_codec(),
        )?;
        let mut bytes = vec![];
        node.try_encode(&mut bytes)?;
        let task = MultiTaskDefinition {
            plan: bytes,
            ..Default::default()
        };
        let ctx = SessionContext::new().task_ctx();
        let shape = task_shape(&task, &codec, &ctx)?;
        assert_eq!(shape.output_partitions, None);
        assert_eq!((shape.columns, shape.hashed_columns), (2, vec![1]));
        Ok(())
    }

    #[test]
    fn a_handoff_starts_when_the_inputs_are_done() {
        let start = Instant::now();
        let at = |ms| Some(start + Duration::from_millis(ms));
        let stage = |launched, last_report, input_stages: &[u32]| StageTimes {
            launched,
            last_report,
            input_stages: input_stages.to_vec(),
        };
        let job = "job".to_owned();
        let observed = Observed {
            stages: HashMap::from([
                ((job.clone(), 1), stage(at(0), at(10), &[])),
                // Runs at the same time as the others, and reports last.
                ((job.clone(), 2), stage(at(5), at(100), &[])),
                ((job, 3), stage(at(13), at(50), &[1])),
            ]),
            ..Default::default()
        };
        assert_eq!(observed.handoffs(), [Duration::from_millis(3)]);
    }

    #[test]
    fn quantile_takes_the_nearest_value() {
        let values: Vec<_> = (1..=4).rev().map(Duration::from_millis).collect();
        assert_eq!(quantile(values.clone(), 1.0), 4.0);
        assert_eq!(quantile(values, 0.0), 1.0);
        assert_eq!(quantile(vec![], 0.5), 0.0);
    }
}
