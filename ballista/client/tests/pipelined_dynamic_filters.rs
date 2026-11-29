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

/// End-to-end tests of `ballista.pipelined.dynamic_filters.enabled`: a
/// pipelined job's TopK and min/max dynamic filters reach scans in other
/// tasks and stages through the scheduler.
#[cfg(test)]
#[cfg(feature = "standalone")]
mod pipelined_dynamic_filters {
    use crate::common::{
        ORDERS_QUERIES, ballista_state, collect_lines, collect_text,
        orders_customers_context, orders_customers_dir, set_option,
        setup_test_cluster_with_executors,
    };
    use ballista::prelude::SessionContextExt;
    use ballista_core::config::BALLISTA_JOB_NAME;
    use ballista_core::config::{
        BALLISTA_EXECUTION_MODE, BALLISTA_PIPELINED_DYNAMIC_FILTERS_ENABLED,
        BALLISTA_PIPELINED_QUEUE_CAPACITY,
    };
    use ballista_core::execution_plans::pipelined::dynamic_filters::{
        max_snapshots_applied_for_job_name, max_snapshots_merged_for_job_name,
    };
    use datafusion::arrow::array::{Int64Array, RecordBatch, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::parquet::arrow::ArrowWriter;
    use datafusion::parquet::file::properties::WriterProperties;
    use datafusion::prelude::{ParquetReadOptions, SessionContext};
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    const FILES: i64 = 4;
    const ROWS_PER_FILE: i64 = 400_000;
    const FACT_ROWS: i64 = FILES * ROWS_PER_FILE;

    fn write_parquet(path: &Path, batch: &RecordBatch) {
        let file = std::fs::File::create(path).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1000))
            .build();
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
    }

    /// `fact(k, v, w)`: four files whose `v` ascends through row groups of
    /// 1000 rows, so a TopK or a minimum on `v` settles in the first row
    /// group of each and every later row group can be skipped. `k` is
    /// `v % 100`, so it has many ties, and `w` is `v` with every seventh value
    /// null. `dim(k, name)`: 100 keys.
    fn write_tables(dir: &Path) {
        let fact = dir.join("fact");
        std::fs::create_dir(&fact).unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("w", DataType::Int64, true),
        ]));
        for file in 0..FILES {
            let v: Vec<i64> = (0..ROWS_PER_FILE).map(|i| i * FILES + file).collect();
            let k: Vec<i64> = v.iter().map(|v| v % 100).collect();
            let w: Vec<Option<i64>> =
                v.iter().map(|v| (v % 7 != 0).then_some(*v)).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(k)),
                    Arc::new(Int64Array::from(v)),
                    Arc::new(Int64Array::from(w)),
                ],
            )
            .unwrap();
            write_parquet(&fact.join(format!("{file}.parquet")), &batch);
        }
        let dim = dir.join("dim");
        std::fs::create_dir(&dim).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int64, false),
                Field::new("name", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(Int64Array::from((0..100).collect::<Vec<_>>())),
                Arc::new(StringArray::from(
                    (0..100).map(|k| format!("name{k}")).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        write_parquet(&dim.join("0.parquet"), &batch);
    }

    /// A cluster of two executors of two vcores each, so every four-partition
    /// stage runs as tasks on both, and hash joins planned as partitioned, so
    /// the `fact` scan runs in a stage of its own, upstream of the join and of
    /// the TopK or aggregate above it.
    async fn context(dir: &Path, options: &[(&str, &str)]) -> SessionContext {
        let mut all = vec![
            ("datafusion.execution.batch_size", "128"),
            ("datafusion.optimizer.prefer_hash_join", "true"),
            (
                "datafusion.optimizer.hash_join_single_partition_threshold",
                "0",
            ),
            (
                "datafusion.optimizer.hash_join_single_partition_threshold_rows",
                "0",
            ),
            ("ballista.optimizer.broadcast_join_threshold_bytes", "0"),
            ("ballista.optimizer.broadcast_join_threshold_rows", "0"),
            (BALLISTA_PIPELINED_QUEUE_CAPACITY, "1"),
        ];
        all.extend_from_slice(options);
        let state = ballista_state(&all);
        let (host, port) = setup_test_cluster_with_executors(&state, 2, 2).await;
        let ctx =
            SessionContext::remote_with_state(&format!("df://{host}:{port}"), state)
                .await
                .unwrap();
        for table in ["fact", "dim"] {
            ctx.register_parquet(
                table,
                dir.join(table).to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await
            .unwrap();
        }
        ctx
    }

    fn mode(pipelined: bool, filters: bool) -> Vec<(&'static str, &'static str)> {
        vec![
            (
                BALLISTA_EXECUTION_MODE,
                if pipelined { "pipelined" } else { "staged" },
            ),
            (
                BALLISTA_PIPELINED_DYNAMIC_FILTERS_ENABLED,
                if filters { "true" } else { "false" },
            ),
        ]
    }

    async fn run(ctx: &SessionContext, sql: &str) -> String {
        tokio::time::timeout(Duration::from_secs(120), collect_text(ctx, sql))
            .await
            .unwrap_or_else(|_| panic!("query hung: {sql}"))
    }

    /// The `fact` scan's line of the `EXPLAIN ANALYZE` of `sql`.
    async fn fact_scan(ctx: &SessionContext, sql: &str) -> String {
        let plan = run(ctx, &format!("EXPLAIN ANALYZE {sql}")).await;
        plan.lines()
            .find(|line| line.contains("DataSourceExec") && line.contains("fact"))
            .unwrap_or_else(|| panic!("no fact scan in {plan}"))
            .to_owned()
    }

    fn rows_scanned(scan: &str) -> f64 {
        let rows = scan
            .split("output_rows=")
            .nth(1)
            .unwrap_or_else(|| panic!("no output_rows in {scan}"));
        let rows: String = rows.chars().take_while(|c| *c != ',').collect();
        let rows = rows.trim();
        match rows.split_once(' ') {
            Some((n, "K")) => n.parse::<f64>().unwrap() * 1e3,
            Some((n, "M")) => n.parse::<f64>().unwrap() * 1e6,
            _ => rows.parse().unwrap(),
        }
    }

    const TOPK_JOIN: &str = "SELECT f.v, d.name FROM fact f JOIN dim d ON f.k = d.k \
                             ORDER BY f.v LIMIT 5";
    const MIN_JOIN: &str = "SELECT min(f.v) FROM fact f JOIN dim d ON f.k = d.k";

    /// Runs `sql` in staged mode, and pipelined with the option off and on,
    /// the last as jobs named `job_name`.
    async fn check_filter_reaches_the_scan(sql: &str, job_name: &str) {
        let dir = tempfile::tempdir().unwrap();
        write_tables(dir.path());
        let staged = context(dir.path(), &mode(false, false)).await;
        let expected = run(&staged, sql).await;

        let unfiltered = context(dir.path(), &mode(true, false)).await;
        assert_eq!(run(&unfiltered, sql).await, expected);
        assert_eq!(
            rows_scanned(&fact_scan(&unfiltered, sql).await),
            FACT_ROWS as f64,
            "without the option the scan reads every row"
        );

        let mut options = mode(true, true);
        options.push((BALLISTA_JOB_NAME, job_name));
        let filtered = context(dir.path(), &options).await;
        assert_eq!(run(&filtered, sql).await, expected);
        let scan = fact_scan(&filtered, sql).await;
        // Only the producer's filter reaches the scan: the join's stays off.
        assert_eq!(scan.matches("DynamicFilter").count(), 1, "{scan}");
        let scanned = rows_scanned(&scan);
        assert!(
            scanned < (FACT_ROWS / 4) as f64,
            "the filter must reach the scan in the upstream stage, which read {scanned} of {FACT_ROWS} rows"
        );
    }

    /// The TopK above a partitioned join produces a filter on `fact.v`. The
    /// scheduler merges the filters of the TopK's tasks on both executors
    /// and forwards them to the `fact` scan, two stages upstream, which then
    /// skips the row groups that cannot reach the top five.
    #[tokio::test]
    async fn topk_filter_reaches_a_scan_in_another_stage() {
        let job_name = "topk_filter_reaches_a_scan_in_another_stage";
        check_filter_reaches_the_scan(TOPK_JOIN, job_name).await;
        // The TopK stage runs as a task on each executor, and the scheduler
        // merged both tasks' filters. Whether that merge, rather than an
        // earlier one, reaches the scan depends on timing, so only that some
        // merge did is asserted.
        assert_eq!(max_snapshots_merged_for_job_name(job_name), 2);
        assert!(max_snapshots_applied_for_job_name(job_name) >= 1);
    }

    /// The same for the partial `min` aggregate's filter.
    #[tokio::test]
    async fn min_max_filter_reaches_a_scan_in_another_stage() {
        check_filter_reaches_the_scan(
            MIN_JOIN,
            "min_max_filter_reaches_a_scan_in_another_stage",
        )
        .await;
    }

    /// Queries whose TopK or aggregate produces a filter, with the option on,
    /// match staged mode: descending and multi-key orders, nulls first and
    /// last, ties at the threshold, an offset, and min and max together.
    #[tokio::test]
    async fn filtered_results_match_staged() {
        let dir = tempfile::tempdir().unwrap();
        write_tables(dir.path());
        let staged = context(dir.path(), &mode(false, false)).await;
        let filtered = context(dir.path(), &mode(true, true)).await;
        let join = "FROM fact f JOIN dim d ON f.k = d.k";
        // Queries whose filter must be seen applied: ties at the threshold,
        // and nulls first.
        // The top 7 all have `k = 0` and differ in `v`, which breaks the tie,
        // so dropping any tied row changes the result.
        let ties = format!("SELECT f.k, f.v {join} ORDER BY f.k, f.v LIMIT 7");
        let nulls_first = format!("SELECT f.w {join} ORDER BY f.w NULLS FIRST LIMIT 5");
        for (i, sql) in [
            ties.clone(),
            nulls_first.clone(),
            format!("SELECT f.v {join} ORDER BY f.v DESC LIMIT 5"),
            format!("SELECT f.k, f.v {join} ORDER BY f.k DESC, f.v LIMIT 5"),
            format!("SELECT f.w {join} ORDER BY f.w DESC NULLS FIRST LIMIT 5"),
            format!("SELECT f.w {join} ORDER BY f.w NULLS LAST LIMIT 5"),
            format!("SELECT f.w {join} ORDER BY f.w DESC NULLS LAST LIMIT 5"),
            format!("SELECT f.k {join} ORDER BY f.k DESC LIMIT 7"),
            format!("SELECT f.v {join} ORDER BY f.v LIMIT 5 OFFSET 10"),
            format!("SELECT max(f.v) {join}"),
            format!("SELECT min(f.w), max(f.w) {join}"),
            "SELECT v FROM fact ORDER BY v DESC LIMIT 3".to_owned(),
            "SELECT min(v), max(v) FROM fact".to_owned(),
        ]
        .into_iter()
        .enumerate()
        {
            let job_name = format!("filtered_results_match_staged_{i}");
            set_option(&filtered, BALLISTA_JOB_NAME, &job_name).await;
            assert_eq!(
                run(&filtered, &sql).await,
                run(&staged, &sql).await,
                "{sql}"
            );
            if sql == ties || sql == nulls_first {
                assert!(
                    max_snapshots_applied_for_job_name(&job_name) >= 1,
                    "a filter reached the scan for: {sql}"
                );
            }
        }
    }

    /// A TopK that never holds its `k` rows never produces a filter. Its
    /// consumers do not wait for one.
    #[tokio::test]
    async fn a_producer_without_a_filter_does_not_hold_up_the_scan() {
        let dir = tempfile::tempdir().unwrap();
        write_tables(dir.path());
        let sql = "SELECT f.v, d.name FROM fact f JOIN dim d ON f.k = d.k \
                   WHERE f.v < 3 ORDER BY f.v LIMIT 10";
        let staged = context(dir.path(), &mode(false, false)).await;
        let filtered = context(dir.path(), &mode(true, true)).await;
        assert_eq!(run(&filtered, sql).await, run(&staged, sql).await);
    }

    /// A query that fails in the stage producing the filter, the join and
    /// TopK stage 3, fails rather than leaving the scan waiting.
    #[tokio::test]
    async fn a_failing_producer_fails_the_query() {
        let dir = tempfile::tempdir().unwrap();
        write_tables(dir.path());
        let sql = "SELECT f.v / (f.k - f.k) AS x FROM fact f JOIN dim d ON f.k = d.k \
                   ORDER BY x LIMIT 5";
        let filtered = context(dir.path(), &mode(true, true)).await;
        let plan = run(&filtered, &format!("EXPLAIN {sql}")).await;
        assert!(
            plan.contains("UnResolvedStage[stage_id=3.0")
                && plan
                    .split("UnResolvedStage[stage_id=3.0")
                    .nth(1)
                    .is_some_and(|stage| stage
                        .split("Stage[")
                        .next()
                        .is_some_and(|stage| stage.contains("TopK"))),
            "stage 3 runs the TopK: {plan}"
        );
        let result = tokio::time::timeout(Duration::from_secs(120), async {
            filtered.sql(sql).await.unwrap().collect().await
        })
        .await
        .expect("query hung");
        let error = result.expect_err("division by zero").to_string();
        assert!(
            error.contains("DivideByZero") || error.contains("Divide by zero"),
            "{error}"
        );
        // Stage 3 fails, or its consumer reports that it did.
        assert!(
            error.contains("of stage 3 failed") || error.contains("/3/0 failed"),
            "{error}"
        );
    }

    /// Every pipelined test query, with the option on, matches staged mode.
    /// They include joins, whose dynamic filters must stay off.
    #[tokio::test]
    async fn results_match_staged_with_dynamic_filters() {
        let dir = orders_customers_dir();
        let staged = orders_customers_context(dir.path(), &[]).await;
        let filtered = orders_customers_context(
            dir.path(),
            &[
                (BALLISTA_EXECUTION_MODE, "pipelined"),
                (BALLISTA_PIPELINED_DYNAMIC_FILTERS_ENABLED, "true"),
                ("datafusion.optimizer.prefer_hash_join", "true"),
            ],
        )
        .await;
        for (sql, sorted) in ORDERS_QUERIES {
            let mut expected = collect_lines(&staged, sql).await;
            let mut actual = tokio::time::timeout(
                Duration::from_secs(60),
                collect_lines(&filtered, sql),
            )
            .await
            .unwrap_or_else(|_| panic!("query hung: {sql}"));
            if *sorted {
                expected.sort();
                actual.sort();
            }
            assert_eq!(actual, expected, "result differs for: {sql}");
        }
    }
}
