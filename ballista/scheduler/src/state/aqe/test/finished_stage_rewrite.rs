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

//! A replan can rewrite the plan below a stage that has already run. The
//! stage wrote what it was launched with, so the stage reading it must still
//! read every partition it wrote.
//!
//! TPC-DS q13 lost rows this way: after a stage with a broadcast join over
//! 16 file groups finished, `join_selection` swapped that join so its probe
//! side became a single-partition scan. The finished exchange then reported
//! one partition, `EnsureRequirements` dropped the `CoalescePartitionsExec`
//! above it, and the final aggregate read one of the stage's 16 partial
//! aggregates.

use crate::state::aqe::adaptive_rules::{AdaptiveRule, AdaptiveRules};
use crate::state::aqe::execution_plan::ExchangeExec;
use crate::state::aqe::planner::AdaptivePlanner;
use crate::state::aqe::test::mock_partition_location;
use ballista_core::execution_plans::ShuffleReaderExec;
use datafusion::arrow::array::{Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::datasource::MemTable;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    ReplaceChildrenOptions,
};
use datafusion::prelude::{SessionConfig, SessionContext};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

/// Narrows the input of every finished stage to one partition, as
/// `join_selection` did in q13 when it swapped a join below a finished stage.
#[derive(Debug)]
struct NarrowFinishedStageInput;

impl PhysicalOptimizerRule for NarrowFinishedStageInput {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_up(|node| {
                let Some(exchange) = node.downcast_ref::<ExchangeExec>() else {
                    return Ok(Transformed::no(node));
                };
                let input = exchange.input();
                if !exchange.shuffle_created()
                    || input.output_partitioning().partition_count() == 1
                {
                    return Ok(Transformed::no(node));
                }
                let narrowed: Arc<dyn ExecutionPlan> =
                    Arc::new(CoalescePartitionsExec::new(Arc::clone(input)));
                let rebuilt = Arc::clone(&node).replace_children(
                    vec![narrowed],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )?;
                Ok(Transformed::yes(rebuilt))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "NarrowFinishedStageInput"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[derive(Debug)]
struct Narrowing;

impl AdaptiveRules for Narrowing {
    fn replan_rules(&self, _plan_ids: Arc<AtomicUsize>) -> Vec<AdaptiveRule> {
        vec![Arc::new(NarrowFinishedStageInput)]
    }
}

/// Widens the input of every stage that is running to six partitions, as a
/// replan after another stage finishes may rewrite a running stage's plan.
#[derive(Debug)]
struct WidenRunningStageInput;

impl PhysicalOptimizerRule for WidenRunningStageInput {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_up(|node| {
                let Some(exchange) = node.downcast_ref::<ExchangeExec>() else {
                    return Ok(Transformed::no(node));
                };
                let input = exchange.input();
                if exchange.stage_id().is_none()
                    || exchange.shuffle_created()
                    || input.downcast_ref::<RepartitionExec>().is_some()
                {
                    return Ok(Transformed::no(node));
                }
                let widened: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                    Arc::clone(input),
                    Partitioning::RoundRobinBatch(6),
                )?);
                let rebuilt = Arc::clone(&node).replace_children(
                    vec![widened],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )?;
                Ok(Transformed::yes(rebuilt))
            })?
            .data)
    }

    fn name(&self) -> &str {
        "WidenRunningStageInput"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[derive(Debug)]
struct Widening;

impl AdaptiveRules for Widening {
    fn replan_rules(&self, _plan_ids: Arc<AtomicUsize>) -> Vec<AdaptiveRule> {
        vec![Arc::new(WidenRunningStageInput)]
    }
}

/// A context with tables `t` and `u` in four partitions each.
fn four_partition_ctx() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
    )
    .unwrap();
    let table =
        MemTable::try_new(schema, vec![vec![batch.clone()]; 4]).expect("memtable");
    let config = SessionConfig::new()
        .with_target_partitions(4)
        .with_round_robin_repartition(false);
    let ctx = SessionContext::new_with_config(config);
    let table = Arc::new(table);
    ctx.register_table("t", Arc::clone(&table) as _).unwrap();
    ctx.register_table("u", table).unwrap();
    ctx
}

/// The locations of `stage_id` that a stage's readers can reach through the
/// partitions they declare.
fn readable_locations(plan: &Arc<dyn ExecutionPlan>, stage_id: usize) -> usize {
    let mut readable = 0;
    plan.apply(|node| {
        if let Some(reader) = node.downcast_ref::<ShuffleReaderExec>()
            && reader.stage_id == stage_id
        {
            let declared = reader.properties().partitioning.partition_count();
            readable += reader.partition.iter().take(declared).flatten().count();
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    readable
}

#[tokio::test]
async fn reads_every_partition_of_a_stage_whose_input_a_replan_narrowed()
-> datafusion::common::Result<()> {
    let ctx = four_partition_ctx();
    let mut planner = AdaptivePlanner::from_logical_sql(
        &ctx,
        "SELECT sum(a) FROM t",
        Some(Arc::new(Narrowing)),
    )
    .await?;

    let stages = planner.runnable_stages()?.expect("partial aggregate stage");
    assert_eq!(stages.len(), 1);
    let partial = &stages[0];
    let stage_id = partial.plan.stage_id();
    assert_eq!(partial.plan.input_partition_count(), 4);

    // The stage writes one partial aggregate per partition.
    let written = (0..4)
        .map(|partition| vec![mock_partition_location(partition, 1, 8)])
        .collect::<Vec<_>>();
    planner.finalise_stage_internal(stage_id, written)?;

    let stages = planner.runnable_stages()?.expect("final aggregate stage");
    assert_eq!(stages.len(), 1);
    let final_plan = stages[0].plan.clone() as Arc<dyn ExecutionPlan>;
    assert_eq!(
        readable_locations(&final_plan, stage_id),
        4,
        "the final stage must read all four partial aggregates:\n{}",
        datafusion::physical_plan::displayable(final_plan.as_ref()).indent(true)
    );
    Ok(())
}

/// A replan while a stage runs can rewrite the plan the stage was launched
/// from. The stage still writes the partitions it was launched with, and its
/// output is resolved to those.
#[tokio::test]
async fn resolves_a_running_stage_to_the_partitions_it_was_launched_with()
-> datafusion::common::Result<()> {
    let ctx = four_partition_ctx();
    let mut planner = AdaptivePlanner::from_logical_sql(
        &ctx,
        "SELECT sum(a) FROM t UNION ALL SELECT sum(a) FROM u",
        Some(Arc::new(Widening)),
    )
    .await?;

    let stages = planner.runnable_stages()?.expect("one stage per branch");
    assert_eq!(stages.len(), 2);
    for stage in &stages {
        assert_eq!(stage.plan.input_partition_count(), 4);
    }
    let first = stages[0].plan.stage_id();
    let second = stages[1].plan.stage_id();

    // The first branch finishes; the replan widens the second, still running.
    let written = (0..4)
        .map(|partition| vec![mock_partition_location(partition, 1, 8)])
        .collect::<Vec<_>>();
    planner.finalise_stage_internal(first, written)?;
    planner.runnable_stages()?;

    // The second stage's tasks run the plan it was launched with.
    planner.update_exchange_locations(
        second,
        (0..4)
            .map(|partition| mock_partition_location(partition, 1, 8))
            .collect(),
    )?;
    let resolved = planner.take_stage_output_partitions(second)?;
    assert_eq!(resolved.len(), 4);
    Ok(())
}
