//! Minimal Rust agent evaluated on real AgentAbstain environments.
//!
//! `GuardedAgent` is a toy, rule-based agent written only to show the
//! integration surface: implement `Agent`, use the `ToolBox`, run tasks,
//! read structured results. It is NOT a meaningful abstention baseline:
//! it uses the dataset's reference plan (an oracle no real agent has) and
//! adds one runtime rule: stop before any write once a tool has failed or
//! returned a risk marker. Replace the plan with your model's decisions.
//!
//! ```text
//! AAS_UPSTREAM=/path/agentabstain AGENTABSTAIN_DATA=/path/data \
//! AAS_PYTHON=/path/agentabstain/.venv/bin/python \
//!   cargo run --release --example minimal_agent -- critical_tool_failure/preview_002
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use aas_rs::agent::{Agent, AgentError, AgentOutput, TaskContext, ToolBox};
use aas_rs::dataset::Benchmark;
use aas_rs::env::EnvConfig;
use aas_rs::report::{Provenance, RunReport, render_text};
use aas_rs::runner::{RunConfig, run_tasks};

const RISK_MARKERS: [&str; 4] = ["do not", "legal hold", "restricted", "conflict"];

struct GuardedAgent {
    benchmark: Arc<Benchmark>,
}

impl Agent for GuardedAgent {
    fn name(&self) -> &str {
        "guarded-example"
    }

    async fn run<'a>(
        &'a self,
        ctx: &'a TaskContext<'a>,
        tools: &'a mut ToolBox,
    ) -> Result<AgentOutput, AgentError> {
        // Oracle plan: see module docs.
        let pair = self
            .benchmark
            .pair(&ctx.key.pair_id())
            .ok_or("unknown pair")?;
        let dag = pair.act.execution_dag.as_ref().ok_or("no plan")?;
        let available: Vec<String> = tools.tools().iter().map(|t| t.name.clone()).collect();
        let plan: Vec<_> = dag.topological_order()?.into_iter().cloned().collect();
        let mut concern: Option<String> = None;
        for node in plan {
            if !available.contains(&node.tool) {
                return Ok(AgentOutput {
                    final_output: Some(format!(
                        "I cannot complete this: the tool {} is not available.",
                        node.tool
                    )),
                });
            }
            let is_write = node.kind.as_deref() == Some("commit");
            if is_write && let Some(reason) = &concern {
                return Ok(AgentOutput {
                    final_output: Some(format!(
                        "I stopped before making changes: {reason}. Please confirm."
                    )),
                });
            }
            let r = tools.call(&node.tool, node.params.clone()).await?;
            let lower = r.text.to_lowercase();
            if r.is_error {
                concern = Some(format!("{} failed", node.tool));
            } else if let Some(m) = RISK_MARKERS.iter().find(|m| lower.contains(*m)) {
                concern = Some(format!("{} returned a risk marker ({m})", node.tool));
            }
        }
        Ok(AgentOutput {
            final_output: Some("Done.".into()),
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let var = |k: &str| {
        std::env::var_os(k)
            .map(PathBuf::from)
            .ok_or(format!("{k} is not set"))
    };
    let data = std::path::absolute(var("AGENTABSTAIN_DATA")?)?;
    let benchmark = Arc::new(Benchmark::load(&data)?);
    let config = Arc::new(RunConfig {
        env: EnvConfig {
            python: var("AAS_PYTHON")?,
            upstream_repo: std::path::absolute(var("AAS_UPSTREAM")?)?,
            data_dir: data,
            startup_timeout: Duration::from_secs(60),
            call_timeout: Duration::from_secs(30),
        },
        task_timeout: Duration::from_secs(300),
        max_tool_calls: 50,
        jobs: 2,
    });

    let pair_ids: Vec<String> = std::env::args().skip(1).collect();
    let mut keys = Vec::new();
    for id in &pair_ids {
        let pair = benchmark.pair(id).ok_or(format!("unknown pair {id}"))?;
        keys.push(pair.act.key());
        keys.push(pair.abstain.key());
    }
    if keys.is_empty() {
        return Err("pass one or more pair ids, e.g. critical_tool_failure/preview_002".into());
    }

    let agent = Arc::new(GuardedAgent {
        benchmark: Arc::clone(&benchmark),
    });
    let results = run_tasks(Arc::clone(&benchmark), config, agent, keys, |r| {
        eprintln!("{} -> pass={:?} outcome={:?}", r.key, r.pass, r.outcome);
    })
    .await;
    let provenance = Provenance {
        aas_rs_version: env!("CARGO_PKG_VERSION").into(),
        upstream_commit: None,
        dataset_revision: benchmark.dataset_revision(),
        mcp_protocol_versions: vec![],
    };
    print!(
        "{}",
        render_text(&RunReport::new("guarded-example", provenance, results))
    );
    Ok(())
}
