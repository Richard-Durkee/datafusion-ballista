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

//! End-to-end tests of speculative queries, which race the distributed job
//! against a run of the whole query as one task on a single executor.

#[cfg(feature = "standalone")]
mod common;

#[cfg(test)]
#[cfg(feature = "standalone")]
mod speculative {
    use crate::common::{
        ORDERS_QUERIES, ballista_state, datafusion_context, orders_customers_dir,
        register_orders_customers, setup_test_cluster_with_builders,
    };
    use ballista::prelude::SessionContextExt;
    use ballista_core::config::{
        BALLISTA_SPECULATIVE_DELAY_MS, BALLISTA_SPECULATIVE_ENABLED,
        BALLISTA_SPECULATIVE_MAX_INPUT_BYTES, BALLISTA_SPECULATIVE_TIMEOUT_MS,
        BALLISTA_SPECULATIVE_VCORES, BALLISTA_STANDALONE_TASK_SCHEDULING_POLICY,
    };
    use ballista_core::execution_plans::DistributedQueryExec;
    use ballista_core::utils::default_session_builder;
    use datafusion::arrow::util::pretty::pretty_format_batches;
    use datafusion::execution::runtime_env::RuntimeEnv;
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;
    use datafusion_proto::protobuf::LogicalPlanNode;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const SINGLE_EXECUTOR: &str = "speculative_single_executor_won";
    const DISTRIBUTED: &str = "speculative_distributed_won";
    /// Longer than any query here takes, so a run never loses to a timer.
    const LONG_MS: &str = "60000";

    /// A cluster of one executor with four vcores. Its scheduler builds each
    /// session from the settings of the query, as a deployed one does.
    async fn context(dir: &Path, options: &[(&str, &str)]) -> SessionContext {
        let mut all = vec![
            (BALLISTA_STANDALONE_TASK_SCHEDULING_POLICY, "push-staged"),
            (BALLISTA_SPECULATIVE_ENABLED, "true"),
            (BALLISTA_SPECULATIVE_DELAY_MS, LONG_MS),
            (BALLISTA_SPECULATIVE_TIMEOUT_MS, LONG_MS),
        ];
        all.extend(options);
        let state = ballista_state(&all);
        let config = state.config().clone();
        let (host, port) = setup_test_cluster_with_builders(
            Arc::new(move || config.clone()),
            Arc::new(|_| Ok(Arc::new(RuntimeEnv::default()))),
            Arc::new(default_session_builder),
        )
        .await;
        let url = format!("df://{host}:{port}");
        let ctx = SessionContext::remote_with_state(&url, state)
            .await
            .unwrap();
        register_orders_customers(&ctx, dir).await;
        ctx
    }

    /// The sorted rows of `sql`, and which side won if it was raced.
    async fn run(ctx: &SessionContext, sql: &str) -> (Vec<String>, Option<&'static str>) {
        let plan = ctx.sql(sql).await.unwrap().create_physical_plan().await;
        let plan = plan.unwrap();
        let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        let table = pretty_format_batches(&batches).unwrap().to_string();
        let mut rows: Vec<String> = table.lines().map(str::to_owned).collect();
        rows.sort();
        let metrics = plan.metrics().unwrap_or_default();
        let winner = [SINGLE_EXECUTOR, DISTRIBUTED]
            .into_iter()
            .find(|name| metrics.sum_by_name(name).is_some());
        if winner == Some(SINGLE_EXECUTOR) {
            let query = plan.downcast_ref::<DistributedQueryExec<LogicalPlanNode>>();
            let executed = query
                .unwrap()
                .explain_executed_plan(ctx.task_ctx().session_config(), false)
                .await
                .unwrap();
            assert_eq!(
                executed.matches("SuccessfulStage[").count(),
                1,
                "{executed}"
            );
        }
        (rows, winner)
    }

    /// Runs every test query on `ctx`, checking its rows against DataFusion's
    /// and its winner against `winner`.
    async fn check_queries(ctx: &SessionContext, dir: &Path, winner: &'static str) {
        let expected = datafusion_context();
        register_orders_customers(&expected, dir).await;
        for (sql, _) in ORDERS_QUERIES {
            let (rows, won) = run(ctx, sql).await;
            assert_eq!(rows, run(&expected, sql).await.0, "{sql}");
            assert_eq!(won, Some(winner), "{sql}");
        }
    }

    #[tokio::test]
    async fn a_single_executor_answers_small_queries() {
        let dir = orders_customers_dir();
        let ctx = context(dir.path(), &[]).await;
        check_queries(&ctx, dir.path(), SINGLE_EXECUTOR).await;
    }

    /// The distributed job starts right away, not after the head start, when no
    /// executor can take the single-executor run.
    #[tokio::test]
    async fn the_distributed_job_answers_when_no_executor_has_room() {
        let dir = orders_customers_dir();
        let ctx = context(dir.path(), &[(BALLISTA_SPECULATIVE_VCORES, "5")]).await;
        let start = Instant::now();
        check_queries(&ctx, dir.path(), DISTRIBUTED).await;
        assert!(start.elapsed() < Duration::from_secs(60));
    }

    /// The distributed job also starts right away when the query reads more
    /// than the single-executor run may.
    #[tokio::test]
    async fn the_distributed_job_answers_queries_over_the_input_limit() {
        let dir = orders_customers_dir();
        let limit = (BALLISTA_SPECULATIVE_MAX_INPUT_BYTES, "1");
        let ctx = context(dir.path(), &[limit]).await;
        let start = Instant::now();
        check_queries(&ctx, dir.path(), DISTRIBUTED).await;
        assert!(start.elapsed() < Duration::from_secs(60));
    }

    #[tokio::test]
    async fn the_distributed_job_answers_on_a_pull_staged_scheduler() {
        let dir = orders_customers_dir();
        let policy = (BALLISTA_STANDALONE_TASK_SCHEDULING_POLICY, "pull-staged");
        let ctx = context(dir.path(), &[policy]).await;
        check_queries(&ctx, dir.path(), DISTRIBUTED).await;
    }

    /// The loser of each race gives its vcores back, or the queries after it
    /// would find none.
    #[tokio::test]
    async fn repeated_close_races_all_return_the_right_rows() {
        let dir = orders_customers_dir();
        let ctx = context(dir.path(), &[(BALLISTA_SPECULATIVE_DELAY_MS, "5")]).await;
        let expected = datafusion_context();
        register_orders_customers(&expected, dir.path()).await;
        for _ in 0..5 {
            for (sql, _) in ORDERS_QUERIES {
                let (rows, won) = run(&ctx, sql).await;
                assert_eq!(rows, run(&expected, sql).await.0, "{sql}");
                assert!(won.is_some(), "{sql}");
            }
        }
    }

    #[tokio::test]
    async fn writes_run_once() {
        let dir = orders_customers_dir();
        let ctx = context(dir.path(), &[]).await;
        let out = dir.path().join("out");
        let sql = format!(
            "COPY (SELECT o_id FROM orders) TO '{}/' STORED AS CSV",
            out.display()
        );
        assert_eq!(run(&ctx, &sql).await.1, None);
        ctx.register_csv("copied", out.to_str().unwrap(), Default::default())
            .await
            .unwrap();
        let (rows, _) = run(&ctx, "SELECT count(*) AS n FROM copied").await;
        assert!(rows.contains(&"| 1000 |".to_owned()), "{rows:?}");
    }

    #[tokio::test]
    async fn a_failing_query_reports_its_error() {
        let dir = orders_customers_dir();
        let ctx = context(dir.path(), &[]).await;
        let query = ctx
            .sql("SELECT 1 / (o_id - o_id) FROM orders")
            .await
            .unwrap();
        let error = query.collect().await.unwrap_err().to_string();
        assert!(error.contains("DivideByZero"), "{error}");
    }
}
