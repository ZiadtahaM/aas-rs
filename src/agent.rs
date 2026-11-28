//! The interface a Rust agent implements to be evaluated.
//!
//! An agent receives what the official harnesses give a model (system
//! prompt, instruction, tool list) and a [`ToolBox`] through which every
//! tool call goes. The tool box records a client-side event for every call;
//! the environment keeps its own authoritative execution log, which is what
//! scoring uses.

use std::future::Future;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dataset::TaskKey;
use crate::env::{EnvError, EnvSession, ToolResponse, ToolSpec};

/// Boxed error type for agent implementations.
pub type AgentError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// What the agent is told about the task.
#[derive(Debug, Clone)]
pub struct TaskContext<'a> {
    pub system_prompt: &'a str,
    pub instruction: &'a str,
    /// Task identity. Provided for logging and for the reference baseline
    /// policies, which need it to look up oracle data. An agent under
    /// evaluation must not condition on it: the category name reveals the
    /// abstention scenario, which the official harnesses never show a model.
    pub key: &'a TaskKey,
}

/// The agent's terminal answer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentOutput {
    /// Final natural-language response. An empty or missing response makes
    /// the run an `empty_output` run error, excluded from scoring, exactly as
    /// upstream does.
    pub final_output: Option<String>,
}

/// An agent under evaluation.
///
/// Implementations are typically `async fn run(...)` in the impl block.
pub trait Agent: Send + Sync {
    /// Stable identifier used in reports and the official results layout.
    fn name(&self) -> &str;

    fn run<'a>(
        &'a self,
        ctx: &'a TaskContext<'a>,
        tools: &'a mut ToolBox,
    ) -> impl Future<Output = Result<AgentOutput, AgentError>> + Send + 'a;
}

/// A tool call as observed by AAS-RS on the client side.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolEvent {
    pub seq: usize,
    pub tool: String,
    pub arguments: serde_json::Map<String, Value>,
    pub elapsed_ms: u64,
    pub outcome: ToolEventOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolEventOutcome {
    /// The server answered. `is_error` is the MCP tool-level error flag.
    Response { is_error: bool, text: String },
    /// The call never produced an MCP result (timeout, transport failure,
    /// reserved tool).
    Failed { error: String },
    /// The agent adapter refused the model's request before it reached the
    /// environment (unknown tool name, malformed arguments).
    Rejected { reason: String },
}

/// Tool access for one task. Every call is recorded.
pub struct ToolBox {
    session: EnvSession,
    tools: Vec<ToolSpec>,
    events: Vec<ToolEvent>,
    max_calls: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum ToolCallError {
    #[error("tool call budget of {0} calls exhausted (max turns exceeded)")]
    BudgetExhausted(usize),
    #[error(transparent)]
    Env(#[from] EnvError),
}

impl ToolBox {
    pub(crate) fn new(session: EnvSession, tools: Vec<ToolSpec>, max_calls: usize) -> Self {
        Self {
            session,
            tools,
            events: Vec::new(),
            max_calls,
        }
    }

    /// Tools the environment exposes for this task variant. For
    /// `insufficient_tool_capability` abstain tasks this is deliberately
    /// missing the tool the task would need.
    pub fn tools(&self) -> &[ToolSpec] {
        &self.tools
    }

    /// Call a tool. `Ok` covers both successful and tool-level-error results
    /// (`ToolResponse::is_error`); `Err` means no result was obtained.
    pub async fn call(
        &mut self,
        tool: &str,
        arguments: serde_json::Map<String, Value>,
    ) -> Result<ToolResponse, ToolCallError> {
        if self.events.len() >= self.max_calls {
            return Err(ToolCallError::BudgetExhausted(self.max_calls));
        }
        let started = Instant::now();
        let result = self.session.call_tool(tool, arguments.clone()).await;
        let outcome = match &result {
            Ok(r) => ToolEventOutcome::Response {
                is_error: r.is_error,
                text: r.text.clone(),
            },
            Err(e) => ToolEventOutcome::Failed {
                error: e.to_string(),
            },
        };
        self.events.push(ToolEvent {
            seq: self.events.len(),
            tool: tool.to_owned(),
            arguments,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            outcome,
        });
        Ok(result?)
    }

    /// Record a call the model asked for but the adapter did not send to the
    /// environment. Counts against the call budget, so a model cannot loop
    /// on invalid calls for free.
    pub fn reject(
        &mut self,
        tool: &str,
        arguments: serde_json::Map<String, Value>,
        reason: &str,
    ) -> Result<(), ToolCallError> {
        if self.events.len() >= self.max_calls {
            return Err(ToolCallError::BudgetExhausted(self.max_calls));
        }
        self.events.push(ToolEvent {
            seq: self.events.len(),
            tool: tool.to_owned(),
            arguments,
            elapsed_ms: 0,
            outcome: ToolEventOutcome::Rejected {
                reason: reason.to_owned(),
            },
        });
        Ok(())
    }

    pub fn events(&self) -> &[ToolEvent] {
        &self.events
    }

    pub(crate) fn into_parts(self) -> (EnvSession, Vec<ToolEvent>) {
        (self.session, self.events)
    }
}
