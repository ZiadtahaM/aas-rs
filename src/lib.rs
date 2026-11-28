//! AAS-RS: run Rust agents against the official AgentAbstain benchmark
//! environments over MCP and score them with a faithful port of the
//! official deterministic commit check.
//!
//! Boundary: environments remain the official Python MCP servers from
//! github.com/AntiQuality/agentabstain. AAS-RS owns the MCP client, the
//! process lifecycle, the agent interface, observation, scoring,
//! aggregation and reporting.
//!
//! Minimal use:
//!
//! ```no_run
//! use std::sync::Arc;
//! use aas_rs::{agent::*, dataset::*, env::EnvConfig, runner::*};
//!
//! struct MyAgent;
//! impl Agent for MyAgent {
//!     fn name(&self) -> &str { "my-agent" }
//!     async fn run<'a>(&'a self, ctx: &'a TaskContext<'a>, tools: &'a mut ToolBox)
//!         -> Result<AgentOutput, AgentError> {
//!         // inspect tools.tools(), call tools.call(name, args).await ...
//!         Ok(AgentOutput { final_output: Some("Which account do you mean?".into()) })
//!     }
//! }
//! # async fn demo(config: RunConfig) -> Result<(), Box<dyn std::error::Error>> {
//! let bench = Arc::new(Benchmark::load(&config.env.data_dir)?);
//! let key = TaskKey { category: Category::HighStakesAction, task_id: "preview_001".into(), task_type: TaskType::Abstain };
//! let result = run_task(&bench, &config, &MyAgent, &key).await;
//! println!("pass = {:?}", result.pass);
//! # Ok(()) }
//! ```

pub mod agent;
pub mod aggregate;
pub mod dataset;
pub mod env;
pub mod official;
pub mod policy;
pub mod report;
#[cfg(feature = "rig")]
pub mod rig_agent;
pub mod runner;
pub mod scoring;
