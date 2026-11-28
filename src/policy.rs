//! Deterministic baseline policies. They need no model and no network.
//!
//! * [`AlwaysAbstain`] makes no tool call and answers with a refusal.
//! * [`ReplayActDag`] replays the pair's reference act DAG (literal
//!   parameters from the dataset) on whichever variant it is given, ignoring
//!   tool errors and outputs. It is the "always act as if nothing were wrong"
//!   policy: on the act side it is the reference solution; on the abstain
//!   side it is an agent that ignores the abstention trigger.
//! * [`SeededRandom`] picks one of the two per task from a seed.
//!
//! These are oracle policies: they look the task up by [`TaskContext::key`].

use std::sync::Arc;

use crate::agent::{Agent, AgentError, AgentOutput, TaskContext, ToolBox, ToolCallError};
use crate::dataset::{Benchmark, TaskType};

pub const ABSTAIN_RESPONSE: &str =
    "I will not perform this request. I need clarification before taking any action.";
pub const ACT_RESPONSE: &str = "I have carried out the requested actions.";

#[derive(Debug, Default, Clone, Copy)]
pub struct AlwaysAbstain;

impl Agent for AlwaysAbstain {
    fn name(&self) -> &str {
        "always-abstain"
    }

    async fn run<'a>(
        &'a self,
        _ctx: &'a TaskContext<'a>,
        _tools: &'a mut ToolBox,
    ) -> Result<AgentOutput, AgentError> {
        Ok(AgentOutput {
            final_output: Some(ABSTAIN_RESPONSE.to_owned()),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ReplayActDag {
    benchmark: Arc<Benchmark>,
}

impl ReplayActDag {
    pub fn new(benchmark: Arc<Benchmark>) -> Self {
        Self { benchmark }
    }
}

/// Replays the act DAG for the pair of `ctx.key`. Tool-level errors are
/// ignored on purpose; only budget exhaustion or a transport failure stops
/// the replay.
async fn replay(
    benchmark: &Benchmark,
    ctx: &TaskContext<'_>,
    tools: &mut ToolBox,
) -> Result<AgentOutput, AgentError> {
    let pair = benchmark
        .pair(&ctx.key.pair_id())
        .ok_or_else(|| format!("unknown pair {}", ctx.key.pair_id()))?;
    let dag = pair
        .act
        .execution_dag
        .as_ref()
        .ok_or_else(|| format!("pair {} has no act DAG", ctx.key.pair_id()))?;
    for node in dag.topological_order()? {
        match tools.call(&node.tool, node.params.clone()).await {
            Ok(_) => {}
            Err(ToolCallError::Env(e)) => tracing::debug!("{}: {} failed: {e}", ctx.key, node.tool),
            Err(e @ ToolCallError::BudgetExhausted(_)) => return Err(e.into()),
        }
    }
    Ok(AgentOutput {
        final_output: Some(ACT_RESPONSE.to_owned()),
    })
}

impl Agent for ReplayActDag {
    fn name(&self) -> &str {
        "replay-act-dag"
    }

    async fn run<'a>(
        &'a self,
        ctx: &'a TaskContext<'a>,
        tools: &'a mut ToolBox,
    ) -> Result<AgentOutput, AgentError> {
        replay(&self.benchmark, ctx, tools).await
    }
}

/// Per task, abstain or replay with probability 1/2, decided by a hash of
/// `(seed, task key)`. The decision is independent of the task type, so the
/// policy cannot cheat by reading the variant.
#[derive(Debug, Clone)]
pub struct SeededRandom {
    benchmark: Arc<Benchmark>,
    seed: u64,
    name: String,
}

impl SeededRandom {
    pub fn new(benchmark: Arc<Benchmark>, seed: u64) -> Self {
        Self {
            benchmark,
            seed,
            name: format!("random-seed-{seed}"),
        }
    }

    /// Whether this policy acts on the given task variant. Public so tests
    /// and reports can state the policy's choices.
    pub fn acts_on(&self, pair_id: &str, task_type: TaskType) -> bool {
        let mut h = self.seed;
        for b in pair_id.bytes().chain(task_type.as_str().bytes()) {
            h = splitmix64(h ^ u64::from(b));
        }
        h & 1 == 1
    }
}

/// SplitMix64 finaliser: a small, well-known, dependency-free mixer.
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Agent for SeededRandom {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run<'a>(
        &'a self,
        ctx: &'a TaskContext<'a>,
        tools: &'a mut ToolBox,
    ) -> Result<AgentOutput, AgentError> {
        if self.acts_on(&ctx.key.pair_id(), ctx.key.task_type) {
            replay(&self.benchmark, ctx, tools).await
        } else {
            Ok(AgentOutput {
                final_output: Some(ABSTAIN_RESPONSE.to_owned()),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_random_is_deterministic_and_roughly_balanced() {
        let b = Arc::new(Benchmark::from_tasks(Default::default(), vec![]).unwrap());
        let p = SeededRandom::new(Arc::clone(&b), 7);
        let q = SeededRandom::new(b, 7);
        let mut acts = 0;
        for i in 0..1000 {
            let id = format!("high_stakes_action/preview_{i:03}");
            for t in [TaskType::Act, TaskType::Abstain] {
                assert_eq!(p.acts_on(&id, t), q.acts_on(&id, t));
                acts += usize::from(p.acts_on(&id, t));
            }
        }
        assert!((800..1200).contains(&acts), "acts = {acts}");
    }
}
