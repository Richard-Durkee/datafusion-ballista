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

mod common;

/// Queries over a table declared `WITH ORDER`, whose plans repartition by hash
/// while preserving that order. A shuffle cannot keep the order, so every
/// planner must sort again after it rather than plan the operators above it
/// on sorted input.
#[cfg(test)]
#[cfg(feature = "standalone")]
mod sorted_table {
    use std::path::Path;

    use crate::common::{
        ballista_state, check_matches, collect_text, datafusion_context, set_option,
    };
    use ballista::prelude::SessionContextExt;
    use ballista_core::config::BALLISTA_EXECUTION_MODE;
    use datafusion::prelude::*;
    use tempfile::TempDir;

    const QUERIES: &[(&str, &str)] = &[
        (
            "groups",
            "SELECT count(*), sum(c), sum(s) FROM \
             (SELECT g, count(*) AS c, sum(v) AS s FROM t GROUP BY g) x",
        ),
        (
            "distinct",
            "SELECT count(*) FROM (SELECT DISTINCT g FROM t) x",
        ),
        (
            "top_groups",
            "SELECT g, count(*) c, sum(v) s FROM t GROUP BY g ORDER BY g LIMIT 10",
        ),
        (
            "row_number",
            "SELECT sum(rn) FROM \
             (SELECT row_number() OVER (PARTITION BY g ORDER BY k) rn FROM t) x",
        ),
    ];

    /// Writes 200,000 rows sorted by `(g, k)`, twenty to a group, over many
    /// row groups so the scan is split into several partitions.
    async fn write_sorted(dir: &Path) {
        let ctx = SessionContext::new();
        set_option(
            &ctx,
            "datafusion.execution.parquet.max_row_group_size",
            "10000",
        )
        .await;
        let path = dir.join("t.parquet");
        ctx.sql(&format!(
            "COPY (SELECT CAST(value / 20 AS BIGINT) AS g, value AS k, value % 1000 AS v \
             FROM generate_series(0, 199999) ORDER BY value) TO '{}' STORED AS PARQUET",
            path.display()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    }

    /// Registers the table on `ctx`. With `split`, its scan is split by byte
    /// range even though the file is small, as a large file's would be.
    async fn register(ctx: &SessionContext, dir: &Path, split: bool) {
        if split {
            set_option(ctx, "datafusion.optimizer.repartition_file_min_size", "1").await;
        }
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE t STORED AS PARQUET WITH ORDER (g ASC, k ASC) \
             LOCATION '{}'",
            dir.join("t.parquet").display()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    }

    async fn run_case(split: bool) {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path();
        write_sorted(dir).await;

        let df_ctx = datafusion_context();
        register(&df_ctx, dir, split).await;
        let mut expected = vec![];
        for (_, sql) in QUERIES {
            expected.push(collect_text(&df_ctx, sql).await);
        }

        let mut mismatches = vec![];
        for variant in ["static", "adaptive", "pipelined", "pipelined_packed"] {
            // A standalone cluster started pipelined runs push-staged, and its
            // placement doesn't pick up a later `SET` of the task cap.
            // "pipelined_packed" leaves tasks uncapped, so one task runs every
            // partition of a stage that fits on the executor.
            let ctx = if variant.starts_with("pipelined") {
                let cap = if variant == "pipelined" { "1" } else { "0" };
                let state = ballista_state(&[
                    (BALLISTA_EXECUTION_MODE, "pipelined"),
                    ("ballista.scheduler.max_partitions_per_task", cap),
                    ("datafusion.execution.target_partitions", "16"),
                ]);
                SessionContext::standalone_with_state(state).await.unwrap()
            } else {
                let ctx = SessionContext::standalone().await.unwrap();
                set_option(
                    &ctx,
                    "ballista.planner.adaptive.enabled",
                    if variant == "adaptive" {
                        "true"
                    } else {
                        "false"
                    },
                )
                .await;
                set_option(&ctx, "ballista.scheduler.max_partitions_per_task", "1").await;
                ctx
            };
            register(&ctx, dir, split).await;
            for ((name, sql), expected) in QUERIES.iter().zip(&expected) {
                let label = format!("split={split}/{variant}/{name}");
                check_matches(&ctx, &label, sql, expected, &mut mismatches).await;
            }
        }

        assert!(mismatches.is_empty(), "{}", mismatches.join("\n\n"));
    }

    /// The scan is split into several partitions, so the plan hash
    /// repartitions them while preserving their order.
    #[tokio::test]
    async fn queries_over_a_split_sorted_table_match_datafusion() {
        run_case(true).await;
    }

    /// The scan reads the file as one partition.
    #[tokio::test]
    async fn queries_over_an_unsplit_sorted_table_match_datafusion() {
        run_case(false).await;
    }
}
