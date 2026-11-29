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

//! Sizes the partition count of file scans from their input bytes.
//!
//! A Ballista stage runs one task per partition of its plan, so a leaf stage
//! runs as many tasks as its scan has file groups. DataFusion builds those
//! groups to match `datafusion.execution.target_partitions`, whatever the
//! size of the input: a 10 MB table and a 100 GB table both get 16 tasks by
//! default. [`SizeScanPartitionsByBytes`] regroups each eligible scan into
//! about `total bytes / ballista.planner.scan_bytes_per_partition` groups,
//! clamped to `[scan_min_partitions, scan_max_partitions]`. Large files are
//! split by byte range when the file source supports it, and small files are
//! packed together otherwise.
//!
//! Only the scan's own partition count changes. A `RepartitionExec` or shuffle
//! above the scan keeps its output partition count, so hash-partitioned joins
//! and aggregates still see matching partition counts on both sides.

use ballista_core::config::BallistaConfig;
use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{
    FileGroup, FileScanConfig, FileScanConfigBuilder,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use log::debug;
use std::sync::Arc;

/// Physical optimizer rule that regroups file scans so each partition reads
/// about `ballista.planner.scan_bytes_per_partition` bytes.
///
/// It does nothing unless that setting is non-zero. A scan is left untouched
/// when any of the following holds:
///
/// * it has a single file group: a parent may rely on it producing one
///   partition (for example a sort or final aggregate that DataFusion did not
///   put a `CoalescePartitionsExec` under),
/// * it declares an output partitioning (files are grouped by partition value),
/// * it declares an output ordering, or must preserve file order,
/// * any of its files has a size of 0, which a table provider may use for an
///   unknown size: splitting by byte range would drop such a file,
/// * the sized partition count equals the current one.
///
/// The rule is deterministic in the total bytes and file order, so running it
/// again on its own output changes nothing.
#[derive(Debug, Default)]
pub struct SizeScanPartitionsByBytes;

impl SizeScanPartitionsByBytes {
    /// Creates a new `SizeScanPartitionsByBytes` rule.
    pub fn new() -> Self {
        Self
    }
}

/// The settings that drive the rule.
#[derive(Debug, Clone, Copy)]
struct Sizing {
    bytes_per_partition: u64,
    min_partitions: usize,
    max_partitions: usize,
    /// Whether files may be split by byte range, from
    /// `datafusion.optimizer.repartition_file_scans`.
    split_files: bool,
}

impl Sizing {
    fn from_config(config: &ConfigOptions) -> Option<Self> {
        let ballista = config.extensions.get::<BallistaConfig>()?;
        let bytes_per_partition = ballista.scan_bytes_per_partition() as u64;
        if bytes_per_partition == 0 {
            return None;
        }
        let min_partitions = ballista.scan_min_partitions().max(1);
        let max_partitions = match ballista.scan_max_partitions() {
            0 => usize::MAX,
            max => max.max(min_partitions),
        };
        Some(Self {
            bytes_per_partition,
            min_partitions,
            max_partitions,
            split_files: config.optimizer.repartition_file_scans,
        })
    }

    /// The partition count for a scan of `total_bytes`.
    fn partitions_for(&self, total_bytes: u64) -> usize {
        let wanted = total_bytes.div_ceil(self.bytes_per_partition);
        let wanted = usize::try_from(wanted).unwrap_or(usize::MAX);
        wanted.clamp(self.min_partitions, self.max_partitions)
    }
}

impl PhysicalOptimizerRule for SizeScanPartitionsByBytes {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Some(sizing) = Sizing::from_config(config) else {
            return Ok(plan);
        };

        plan.transform_up(|plan| {
            let Some(exec) = plan.downcast_ref::<DataSourceExec>() else {
                return Ok(Transformed::no(plan));
            };
            let Some(config) = exec.data_source().downcast_ref::<FileScanConfig>() else {
                return Ok(Transformed::no(plan));
            };
            let Some(file_groups) = size_file_groups(config, sizing)? else {
                return Ok(Transformed::no(plan));
            };
            let config = FileScanConfigBuilder::from(config.clone())
                .with_file_groups(file_groups)
                .build();
            Ok(Transformed::yes(DataSourceExec::from_data_source(config)))
        })
        .map(|t| t.data)
    }

    fn name(&self) -> &str {
        "SizeScanPartitionsByBytes"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Returns the resized file groups for `config`, or `None` when the scan
/// should keep its current groups.
fn size_file_groups(
    config: &FileScanConfig,
    sizing: Sizing,
) -> Result<Option<Vec<FileGroup>>> {
    let current = config.file_groups.len();
    if current <= 1
        || config.output_partitioning.is_some()
        || config.preserve_order
        || !config.output_ordering.is_empty()
    {
        return Ok(None);
    }

    let files = || config.file_groups.iter().flat_map(|group| group.iter());
    if files().any(|file| file.effective_size() == 0) {
        return Ok(None);
    }
    let total_bytes: u64 = files().map(|file| file.effective_size()).sum();
    let wanted = sizing.partitions_for(total_bytes);
    if wanted == current {
        return Ok(None);
    }

    // The file source decides whether its files may be split by byte range:
    // compressed files and some CSV settings may not.
    let split = if sizing.split_files {
        config
            .file_source()
            .repartitioned(wanted, 0, None, config)?
    } else {
        None
    };
    let groups = match split {
        Some(split) => split
            .file_groups
            .into_iter()
            .map(merge_adjacent_ranges)
            .collect(),
        None => pack_whole_files(&config.file_groups, wanted),
    };

    if groups.len() == current || groups.is_empty() {
        return Ok(None);
    }
    debug!(
        "Sized scan of {total_bytes} bytes from {current} to {} partitions",
        groups.len()
    );
    Ok(Some(groups))
}

/// Joins pieces of one file that sit next to each other in a group and cover
/// adjacent byte ranges, so the task opens that file once.
fn merge_adjacent_ranges(group: FileGroup) -> FileGroup {
    let mut merged: Vec<PartitionedFile> = Vec::with_capacity(group.len());
    for file in group.into_inner() {
        if let Some(last) = merged.last_mut()
            && last.path() == file.path()
            && let (Some(prev), Some(next)) = (&mut last.range, &file.range)
            && prev.end == next.start
        {
            prev.end = next.end;
            continue;
        }
        merged.push(file);
    }
    FileGroup::new(merged)
}

/// Packs whole files into at most `wanted` groups of similar size, for file
/// sources that cannot be split by byte range, or when
/// `datafusion.optimizer.repartition_file_scans` is off. Each file goes to the lightest
/// group so far, largest file first, and files keep their relative order
/// within a group.
fn pack_whole_files(groups: &[FileGroup], wanted: usize) -> Vec<FileGroup> {
    let files: Vec<&PartitionedFile> = groups.iter().flat_map(|g| g.iter()).collect();
    let bins = wanted.min(files.len()).max(1);

    let mut by_size: Vec<usize> = (0..files.len()).collect();
    // Stable, so equal-sized files keep their order.
    by_size.sort_by_key(|&idx| std::cmp::Reverse(files[idx].effective_size()));

    let mut loads = vec![0u64; bins];
    let mut assigned: Vec<Vec<usize>> = vec![vec![]; bins];
    for idx in by_size {
        let (bin, _) = loads
            .iter()
            .enumerate()
            .min_by_key(|(bin, load)| (**load, *bin))
            .expect("at least one bin");
        loads[bin] += files[idx].effective_size();
        assigned[bin].push(idx);
    }
    assigned
        .into_iter()
        .map(|mut idxs| {
            idxs.sort_unstable();
            FileGroup::new(idxs.into_iter().map(|idx| files[idx].clone()).collect())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballista_core::config::{
        BALLISTA_SCAN_BYTES_PER_PARTITION, BALLISTA_SCAN_MAX_PARTITIONS,
        BALLISTA_SCAN_MIN_PARTITIONS,
    };
    use ballista_core::extension::SessionConfigExt;
    use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion::datasource::file_format::file_compression_type::FileCompressionType;
    use datafusion::datasource::listing::FileRange;
    use datafusion::datasource::physical_plan::ParquetSource;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::{ExecutionPlanProperties, Partitioning};
    use datafusion::prelude::SessionConfig;
    use std::collections::BTreeMap;

    const MIB: u64 = 1024 * 1024;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("d", DataType::Int64, false)]))
    }

    fn file(name: &str, size: u64) -> PartitionedFile {
        PartitionedFile::new(name.to_string(), size)
    }

    /// A Parquet scan over `groups`.
    fn scan(groups: Vec<Vec<PartitionedFile>>) -> FileScanConfigBuilder {
        let mut builder = FileScanConfigBuilder::new(
            ObjectStoreUrl::local_filesystem(),
            Arc::new(ParquetSource::new(schema())),
        );
        for group in groups {
            builder = builder.with_file_group(FileGroup::new(group));
        }
        builder
    }

    /// `n` groups of one file of `size` bytes each.
    fn one_file_per_group(n: usize, size: u64) -> Vec<Vec<PartitionedFile>> {
        (0..n)
            .map(|i| vec![file(&format!("f{i:02}"), size)])
            .collect()
    }

    fn config(bytes: u64, min: usize, max: usize) -> SessionConfig {
        SessionConfig::new_with_ballista()
            .set_u64(BALLISTA_SCAN_BYTES_PER_PARTITION, bytes)
            .set_u64(BALLISTA_SCAN_MIN_PARTITIONS, min as u64)
            .set_u64(BALLISTA_SCAN_MAX_PARTITIONS, max as u64)
    }

    fn optimize_with(
        plan: Arc<dyn ExecutionPlan>,
        config: &SessionConfig,
    ) -> Arc<dyn ExecutionPlan> {
        SizeScanPartitionsByBytes::new()
            .optimize(plan, config.options())
            .unwrap()
    }

    fn optimize(
        builder: FileScanConfigBuilder,
        config: &SessionConfig,
    ) -> Arc<dyn ExecutionPlan> {
        optimize_with(DataSourceExec::from_data_source(builder.build()), config)
    }

    fn scan_config(plan: &Arc<dyn ExecutionPlan>) -> &FileScanConfig {
        let exec = plan.downcast_ref::<DataSourceExec>().unwrap();
        exec.data_source().downcast_ref::<FileScanConfig>().unwrap()
    }

    fn group_names(plan: &Arc<dyn ExecutionPlan>) -> Vec<Vec<String>> {
        scan_config(plan)
            .file_groups
            .iter()
            .map(|g| g.iter().map(|f| f.path().to_string()).collect())
            .collect()
    }

    /// Asserts every byte of every file in `files` is read exactly once.
    fn assert_covers_each_byte_once(
        plan: &Arc<dyn ExecutionPlan>,
        files: &[(&str, u64)],
    ) {
        let mut ranges: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
        for group in &scan_config(plan).file_groups {
            for f in group.iter() {
                ranges
                    .entry(f.path().to_string())
                    .or_default()
                    .push(f.range());
            }
        }
        assert_eq!(ranges.len(), files.len());
        for (name, size) in files {
            let mut pieces = ranges.remove(*name).unwrap();
            pieces.sort();
            let mut next = 0;
            for (start, end) in pieces {
                assert_eq!(start, next, "gap or overlap in {name}");
                assert!(end > start);
                next = end;
            }
            assert_eq!(next, *size, "{name} not read to the end");
        }
    }

    #[test]
    fn merges_small_files_into_fewer_partitions() {
        // 16 files of 1 MiB at 4 MiB per partition: 4 partitions.
        let plan = optimize(scan(one_file_per_group(16, MIB)), &config(4 * MIB, 1, 0));
        assert_eq!(
            group_names(&plan),
            (0..4)
                .map(|g| (0..4).map(|i| format!("f{:02}", g * 4 + i)).collect())
                .collect::<Vec<Vec<String>>>()
        );
        assert_eq!(plan.output_partitioning().partition_count(), 4);
        let files: Vec<(String, u64)> =
            (0..16).map(|i| (format!("f{i:02}"), MIB)).collect();
        let files: Vec<(&str, u64)> =
            files.iter().map(|(n, s)| (n.as_str(), *s)).collect();
        assert_covers_each_byte_once(&plan, &files);
    }

    #[test]
    fn splits_large_files_by_byte_range() {
        // 2 files of 64 MiB at 16 MiB per partition: 8 partitions, each a
        // quarter of one file.
        let plan = optimize(
            scan(one_file_per_group(2, 64 * MIB)),
            &config(16 * MIB, 1, 0),
        );
        assert_eq!(plan.output_partitioning().partition_count(), 8);
        for group in &scan_config(&plan).file_groups {
            assert_eq!(group.len(), 1);
            assert_eq!(group[0].effective_size(), 16 * MIB);
        }
        assert_covers_each_byte_once(&plan, &[("f00", 64 * MIB), ("f01", 64 * MIB)]);
    }

    #[test]
    fn rejoins_ranges_of_a_file_split_by_datafusion() {
        // DataFusion split one 8 MiB file into 4 ranges. At 8 MiB per
        // partition the scan becomes one partition reading the file once.
        let pieces: Vec<Vec<PartitionedFile>> = (0..4)
            .map(|i| {
                let mut f = file("big", 8 * MIB);
                f.range = Some(FileRange {
                    start: (i * 2 * MIB) as i64,
                    end: ((i + 1) * 2 * MIB) as i64,
                });
                vec![f]
            })
            .collect();
        let plan = optimize(scan(pieces), &config(8 * MIB, 1, 0));
        let groups = &scan_config(&plan).file_groups;
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 1);
        assert_eq!(groups[0][0].range(), (0, 8 * MIB));
    }

    #[test]
    fn clamps_to_min_and_max() {
        // 16 MiB at 1 MiB per partition wants 16, capped at 6.
        let plan = optimize(scan(one_file_per_group(4, 4 * MIB)), &config(MIB, 1, 6));
        assert_eq!(plan.output_partitioning().partition_count(), 6);
        // 4 MiB at 64 MiB per partition wants 1, raised to 2.
        let plan = optimize(scan(one_file_per_group(4, MIB)), &config(64 * MIB, 2, 0));
        assert_eq!(plan.output_partitioning().partition_count(), 2);
    }

    #[test]
    fn packs_whole_files_when_the_source_cannot_split() {
        // Compressed files cannot be split by byte range.
        let groups = vec![
            vec![file("a", 6 * MIB)],
            vec![file("b", MIB)],
            vec![file("c", 3 * MIB)],
            vec![file("d", 2 * MIB)],
            vec![file("e", 2 * MIB)],
        ];
        let builder = scan(groups).with_file_compression_type(FileCompressionType::GZIP);
        let plan = optimize(builder, &config(7 * MIB, 1, 0));
        // 14 MiB at 7 MiB per partition: 2 groups of 7 MiB.
        assert_eq!(
            group_names(&plan),
            vec![vec!["a", "b"], vec!["c", "d", "e"]]
        );
        for group in &scan_config(&plan).file_groups {
            assert!(group.iter().all(|f| f.range.is_none()));
        }
    }

    #[test]
    fn packs_whole_files_when_file_scan_repartitioning_is_off() {
        let mut config = config(16 * MIB, 1, 0);
        config.options_mut().optimizer.repartition_file_scans = false;
        let plan = optimize(scan(one_file_per_group(2, 64 * MIB)), &config);
        // 128 MiB wants 8 partitions, but whole files only make 2: unchanged.
        assert_eq!(group_names(&plan), vec![vec!["f00"], vec!["f01"]]);
        let plan = optimize(scan(one_file_per_group(16, MIB)), &config);
        assert_eq!(plan.output_partitioning().partition_count(), 1);
        assert!(
            scan_config(&plan).file_groups[0]
                .iter()
                .all(|f| f.range.is_none())
        );
    }

    #[test]
    fn leaves_scan_alone_when_a_file_has_no_size() {
        let mut groups = one_file_per_group(4, 64 * MIB);
        groups.push(vec![file("unknown", 0)]);
        let plan = optimize(scan(groups), &config(MIB, 1, 0));
        assert_eq!(scan_config(&plan).file_groups.len(), 5);
    }

    #[test]
    fn never_makes_more_groups_than_files_when_the_source_cannot_split() {
        let builder = scan(one_file_per_group(3, 64 * MIB))
            .with_file_compression_type(FileCompressionType::GZIP);
        let plan = optimize(builder, &config(MIB, 1, 0));
        // Already one file per group: nothing to change.
        assert_eq!(plan.output_partitioning().partition_count(), 3);
    }

    #[test]
    fn is_idempotent() {
        let config = config(10 * MIB, 1, 0);
        let groups = vec![
            vec![file("a", 7 * MIB), file("b", 13 * MIB)],
            vec![file("c", 30 * MIB)],
            vec![file("d", 3 * MIB)],
        ];
        let once = optimize(scan(groups), &config);
        let twice = optimize_with(Arc::clone(&once), &config);
        let layout = |plan: &Arc<dyn ExecutionPlan>| -> Vec<Vec<(String, (u64, u64))>> {
            scan_config(plan)
                .file_groups
                .iter()
                .map(|g| {
                    g.iter()
                        .map(|f| (f.path().to_string(), f.range()))
                        .collect()
                })
                .collect()
        };
        assert_eq!(layout(&once), layout(&twice));
        assert_eq!(once.output_partitioning().partition_count(), 6);
    }

    #[test]
    fn updates_the_parents_of_the_scan() {
        let scan =
            DataSourceExec::from_data_source(scan(one_file_per_group(16, MIB)).build());
        let plan: Arc<dyn ExecutionPlan> = Arc::new(CoalescePartitionsExec::new(scan));
        let plan = optimize_with(plan, &config(8 * MIB, 1, 0));
        let child = Arc::clone(plan.children()[0]);
        assert_eq!(child.output_partitioning().partition_count(), 2);
        assert_eq!(plan.output_partitioning().partition_count(), 1);
    }

    #[test]
    fn leaves_a_single_group_alone() {
        let plan = optimize(scan(one_file_per_group(1, 64 * MIB)), &config(MIB, 1, 0));
        assert_eq!(group_names(&plan), vec![vec!["f00"]]);
    }

    #[test]
    fn leaves_scan_alone_with_declared_output_partitioning() {
        let key: Arc<dyn PhysicalExpr> = Arc::new(Column::new("d", 0));
        let builder = scan(one_file_per_group(16, MIB))
            .with_output_partitioning(Some(Partitioning::Hash(vec![key], 16)));
        let plan = optimize(builder, &config(4 * MIB, 1, 0));
        assert_eq!(scan_config(&plan).file_groups.len(), 16);
    }

    #[test]
    fn leaves_scan_alone_when_order_must_be_preserved() {
        let builder = scan(one_file_per_group(16, MIB)).with_preserve_order(true);
        let plan = optimize(builder, &config(4 * MIB, 1, 0));
        assert_eq!(scan_config(&plan).file_groups.len(), 16);
    }

    #[test]
    fn leaves_scan_alone_by_default() {
        let plan = optimize(
            scan(one_file_per_group(16, MIB)),
            &SessionConfig::new_with_ballista(),
        );
        assert_eq!(scan_config(&plan).file_groups.len(), 16);
        // And without a Ballista config at all.
        let plan = optimize(scan(one_file_per_group(16, MIB)), &SessionConfig::new());
        assert_eq!(scan_config(&plan).file_groups.len(), 16);
    }
}
