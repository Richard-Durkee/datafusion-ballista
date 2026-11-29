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

//! `ballista.planner.scan_bytes_per_partition` sizes a leaf stage's task count
//! from the bytes its scan reads, under the static and adaptive planners.

#![cfg(feature = "standalone")]

mod common;

use ballista::prelude::{SessionConfigExt, SessionContextExt};
use ballista_core::config::{
    BALLISTA_SCAN_BYTES_PER_PARTITION, BALLISTA_STANDALONE_PARALLELISM,
};
use common::{collect_text, state_with_config, write_parquet_file};
use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::prelude::*;
use std::path::Path;
use std::sync::Arc;

const FILES: i64 = 8;
const QUERY: &str = "SELECT k % 3 AS g, count(*) AS n, sum(v) AS s FROM t WHERE v > 3 GROUP BY g ORDER BY g";

/// Writes `FILES` Parquet files of equal size to `dir` and returns their total
/// size in bytes.
fn write_files(dir: &Path) -> u64 {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let mut total = 0;
    for f in 0..FILES {
        let k: Vec<i64> = (0..1000).map(|i| f * 1000 + i).collect();
        let v: Vec<i64> = k.iter().map(|k| k * 7 % 101).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(k)), Arc::new(Int64Array::from(v))],
        )
        .unwrap();
        let path = dir.join(format!("part-{f}.parquet"));
        write_parquet_file(&path, &batch);
        total += std::fs::metadata(&path).unwrap().len();
    }
    total
}

/// The partition count of the stage whose plan scans the files, from the
/// `[stage_id=.., partitions=N]` header above its `DataSourceExec`.
fn scan_stage_partitions(plan: &str) -> Vec<usize> {
    let mut current = None;
    let mut found = vec![];
    for line in plan.lines() {
        if let Some(rest) = line.split("partitions=").nth(1)
            && line.contains("Stage[")
        {
            current = rest
                .split(']')
                .next()
                .and_then(|n| n.trim().parse::<usize>().ok());
        }
        if line.contains("DataSourceExec") && line.contains("part-") {
            found.push(current.expect("a stage header above the scan"));
        }
    }
    found
}

async fn explain_analyze(ctx: &SessionContext) -> String {
    let batches = ctx
        .sql(&format!("EXPLAIN ANALYZE {QUERY}"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    pretty_format_batches(&batches).unwrap().to_string()
}

async fn check(adaptive: bool, partitions: u64) {
    let dir = tempfile::tempdir().unwrap();
    let total = write_files(dir.path());
    let table = dir.path().to_str().unwrap();

    let expected = {
        let ctx = SessionContext::new();
        ctx.register_parquet("t", table, ParquetReadOptions::default())
            .await
            .unwrap();
        collect_text(&ctx, QUERY).await
    };

    // Eight files and eight target partitions: DataFusion gives the scan one
    // file per partition. The scan is sized to `partitions` tasks instead.
    let config = SessionConfig::new_with_ballista()
        .with_target_partitions(FILES as usize)
        // Fewer rows per batch than the table holds and no minimum scan size,
        // so DataFusion's `EnsureRequirements`, which the distributed planner
        // runs again on each stage, would split the scan back to
        // `target_partitions` if the scan were not sized again after it.
        .with_batch_size(1000)
        .set_u64("datafusion.optimizer.repartition_file_min_size", 0)
        .set_str(BALLISTA_STANDALONE_PARALLELISM, "4")
        .set_bool("ballista.planner.adaptive.enabled", adaptive)
        .set_u64(
            BALLISTA_SCAN_BYTES_PER_PARTITION,
            total.div_ceil(partitions),
        );
    let ctx = SessionContext::standalone_with_state(state_with_config(config))
        .await
        .unwrap();
    ctx.register_parquet("t", table, ParquetReadOptions::default())
        .await
        .unwrap();

    assert_eq!(collect_text(&ctx, QUERY).await, expected);

    let plan = explain_analyze(&ctx).await;
    let partitions = partitions as usize;
    assert_eq!(
        scan_stage_partitions(&plan),
        vec![partitions],
        "plan:\n{plan}"
    );
    assert!(
        plan.contains(&format!("file_groups={{{partitions} groups")),
        "plan:\n{plan}"
    );
}

#[tokio::test]
async fn sizes_leaf_stage_by_input_bytes_static() {
    check(false, 2).await;
}

#[tokio::test]
async fn sizes_leaf_stage_by_input_bytes_adaptive() {
    check(true, 2).await;
}

// Each file holds one row group, so splitting it in two leaves one range
// without a row group. That task reads no rows, and results stay the same.
#[tokio::test]
async fn splits_files_into_ranges_smaller_than_a_row_group_static() {
    check(false, 16).await;
}

#[tokio::test]
async fn splits_files_into_ranges_smaller_than_a_row_group_adaptive() {
    check(true, 16).await;
}
