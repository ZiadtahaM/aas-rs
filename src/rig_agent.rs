//! An LLM agent built on Rig (`rig-core`), enabled with the `rig` feature.
//!
//! The model decides every step. AAS-RS supplies what the official harnesses
//! supply (the task's system prompt, the instruction, the environment's tool
//! list) and runs the tool-calling loop so that every call the model asks for
//! goes through [`ToolBox`], where it is recorded and budgeted.
//!
//! Provider: any endpoint speaking the OpenAI Chat Completions format
//! (OpenAI, OpenRouter, a local Ollama or llama.cpp server, vLLM, ...),
//! through Rig's OpenAI client. Configuration comes from the environment, see
//! [`RigAgentConfig::from_env`]; nothing is hardcoded.
//!
//! Tool names: environments namespace tools as `<env>.<tool>`. OpenAI-format
//! endpoints accept only `^[a-zA-Z0-9_-]{1,64}$`, so names are encoded the
//! way the official OpenAI harness does (`.` becomes `__`, see upstream
//! `src/runtime/openaisdk.py::_NameSafeMCPServer`) and, if still longer than
//! 64 characters, shortened with a stable hash suffix. Collisions are an
//! error, never a silent merge.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use rig_core::DynModel;
use rig_core::completion::message::{Message, ToolResultContent, UserContent};
use rig_core::completion::{CompletionRequest, ToolDefinition};
use rig_core::message::ToolName;
use rig_core::operation::Completion;
use rig_core::providers::openai::OpenAIConfig;
use serde_json::Value;

use crate::agent::{Agent, AgentError, AgentOutput, TaskContext, ToolBox, ToolCallError};
use crate::env::ToolSpec;

/// Environment variables read by [`RigAgentConfig::from_env`].
pub const ENV_API_KEY: &str = "AAS_LLM_API_KEY";
pub const ENV_BASE_URL: &str = "AAS_LLM_BASE_URL";
pub const ENV_MODEL: &str = "AAS_LLM_MODEL";
pub const ENV_TEMPERATURE: &str = "AAS_LLM_TEMPERATURE";
pub const ENV_MAX_TURNS: &str = "AAS_LLM_MAX_TURNS";

/// Maximum tool-name length accepted by OpenAI-format endpoints.
const MAX_TOOL_NAME: usize = 64;

#[derive(Debug, thiserror::Error)]
pub enum RigConfigError {
    #[error("environment variable {0} is required")]
    Missing(&'static str),
    #[error("environment variable {name} is invalid: {reason}")]
    Invalid { name: &'static str, reason: String },
}

/// Provider configuration. `Debug` never prints the key.
#[derive(Clone)]
pub struct RigAgentConfig {
    /// `None` means the provider's default (api.openai.com).
    pub base_url: Option<String>,
    api_key: String,
    pub model: String,
    /// Upstream campaign configs use 0.0.
    pub temperature: f64,
    /// Model turns before the run is stopped as `max turns exceeded`.
    pub max_turns: usize,
}

impl fmt::Debug for RigAgentConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RigAgentConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"[redacted]")
            .field("model", &self.model)
            .field("temperature", &self.temperature)
            .field("max_turns", &self.max_turns)
            .finish()
    }
}

impl RigAgentConfig {
    pub fn new(
        base_url: Option<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            base_url,
            api_key: api_key.into(),
            model: model.into(),
            temperature: 0.0,
            max_turns: 30,
        }
    }

    /// Read `AAS_LLM_MODEL` (required), `AAS_LLM_API_KEY` (required unless
    /// `AAS_LLM_BASE_URL` is set, for keyless local servers),
    /// `AAS_LLM_BASE_URL`, `AAS_LLM_TEMPERATURE` (default 0.0) and
    /// `AAS_LLM_MAX_TURNS` (default 30).
    pub fn from_env() -> Result<Self, RigConfigError> {
        let get = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
        let model = get(ENV_MODEL).ok_or(RigConfigError::Missing(ENV_MODEL))?;
        let base_url = get(ENV_BASE_URL);
        let api_key = match (get(ENV_API_KEY), &base_url) {
            (Some(k), _) => k,
            // Local OpenAI-compatible servers usually ignore the key.
            (None, Some(_)) => "unused".to_owned(),
            (None, None) => return Err(RigConfigError::Missing(ENV_API_KEY)),
        };
        let mut c = Self::new(base_url, api_key, model);
        if let Some(t) = get(ENV_TEMPERATURE) {
            c.temperature =
                t.parse()
                    .map_err(|e: std::num::ParseFloatError| RigConfigError::Invalid {
                        name: ENV_TEMPERATURE,
                        reason: e.to_string(),
                    })?;
        }
        if let Some(t) = get(ENV_MAX_TURNS) {
            c.max_turns =
                t.parse()
                    .map_err(|e: std::num::ParseIntError| RigConfigError::Invalid {
                        name: ENV_MAX_TURNS,
                        reason: e.to_string(),
                    })?;
            if c.max_turns == 0 {
                return Err(RigConfigError::Invalid {
                    name: ENV_MAX_TURNS,
                    reason: "must be at least 1".into(),
                });
            }
        }
        Ok(c)
    }

    /// Rig model for the Chat Completions endpoint.
    pub fn build_model(&self) -> DynModel<Completion> {
        let mut config = OpenAIConfig::new(self.api_key.clone());
        if let Some(url) = &self.base_url {
            config = config.with_base_url(url.clone());
        }
        config.client().chat(self.model.clone()).erase()
    }
}

/// Bidirectional mapping between environment tool names and names the
/// provider accepts.
#[derive(Debug, Default)]
pub struct ToolNameMap {
    to_wire: HashMap<String, String>,
    to_env: HashMap<String, String>,
}

/// FNV-1a, 32 bit: a tiny stable hash for name suffixes.
fn fnv1a(s: &str) -> u32 {
    s.bytes().fold(0x811c_9dc5u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

impl ToolNameMap {
    pub fn new<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Self, String> {
        let mut m = Self::default();
        for name in names {
            let mut wire: String = name
                .replace('.', "__")
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            if wire.len() > MAX_TOOL_NAME {
                let suffix = format!("_{:08x}", fnv1a(name));
                wire.truncate(MAX_TOOL_NAME - suffix.len());
                wire.push_str(&suffix);
            }
            if let Some(other) = m.to_env.get(&wire) {
                return Err(format!(
                    "tool names {other:?} and {name:?} both encode to {wire:?}"
                ));
            }
            m.to_env.insert(wire.clone(), name.to_owned());
            m.to_wire.insert(name.to_owned(), wire);
        }
        Ok(m)
    }

    pub fn wire(&self, env_name: &str) -> Option<&str> {
        self.to_wire.get(env_name).map(String::as_str)
    }

    pub fn env(&self, wire_name: &str) -> Option<&str> {
        self.to_env.get(wire_name).map(String::as_str)
    }
}

/// A Rig-backed LLM agent.
pub struct RigAgent {
    model: DynModel<Completion>,
    name: String,
    temperature: f64,
    max_turns: usize,
}

impl RigAgent {
    pub fn new(config: &RigAgentConfig) -> Self {
        Self::with_model(
            config.build_model(),
            &config.model,
            config.temperature,
            config.max_turns,
        )
    }

    /// Use any Rig completion model (any provider Rig supports).
    pub fn with_model(
        model: DynModel<Completion>,
        model_name: &str,
        temperature: f64,
        max_turns: usize,
    ) -> Self {
        Self {
            model,
            // Used as a results-directory name; keep it path-safe.
            name: format!(
                "rig-{}",
                model_name
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) {
                        c
                    } else {
                        '_'
                    })
                    .collect::<String>()
            ),
            temperature,
            max_turns,
        }
    }
}

fn definitions(
    tools: &[ToolSpec],
    names: &ToolNameMap,
) -> Result<Vec<Arc<ToolDefinition>>, AgentError> {
    tools
        .iter()
        .map(|t| {
            let wire = names.wire(&t.name).ok_or("tool missing from name map")?;
            let name = ToolName::new(wire).map_err(|e| e.to_string())?;
            Ok(Arc::new(ToolDefinition::new(
                name,
                t.description.clone(),
                t.input_schema.clone(),
            )))
        })
        .collect()
}

impl Agent for RigAgent {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run<'a>(
        &'a self,
        ctx: &'a TaskContext<'a>,
        tools: &'a mut ToolBox,
    ) -> Result<AgentOutput, AgentError> {
        let names = ToolNameMap::new(tools.tools().iter().map(|t| t.name.as_str()))?;
        let defs = definitions(tools.tools(), &names)?;
        let mut history: Vec<Message> = vec![Message::user(ctx.instruction)];

        for _turn in 0..self.max_turns {
            let (last, earlier) = history.split_last().expect("history is never empty");
            let request = CompletionRequest::new(last.clone())
                .preamble(ctx.system_prompt)
                .messages(earlier.iter().cloned())
                .tools(defs.iter().cloned())
                .temperature(self.temperature);
            let response = self.model.call(request).await?;
            if let Some(err) = &response.error {
                return Err(format!("provider reported a failed turn: {err}").into());
            }
            let calls: Vec<_> = response.tool_calls().cloned().collect();
            if calls.is_empty() {
                // Final answer. Empty text is kept as is; the runner turns it
                // into an `empty_output` run error, exactly as upstream does.
                return Ok(AgentOutput {
                    final_output: Some(response.text()),
                });
            }
            if let Some(m) = response.message() {
                history.push(m);
            }
            let mut results = Vec::with_capacity(calls.len());
            for call in &calls {
                let wire = call.function.name.as_str();
                let (text, is_error) = match (names.env(wire), &call.function.invalid_arguments) {
                    (Some(env_name), None) => {
                        match tools.call(env_name, call.function.arguments.clone()).await {
                            Ok(r) => (tool_text(&r.text, r.structured.as_ref()), r.is_error),
                            Err(e @ ToolCallError::BudgetExhausted(_)) => return Err(e.into()),
                            Err(ToolCallError::Env(e)) => return Err(e.into()),
                        }
                    }
                    // Refused before reaching the environment; recorded and
                    // reported back to the model as an error result.
                    (env_name, invalid) => {
                        let reason = match invalid {
                            Some(raw) => format!("Arguments are not a JSON object: {raw}"),
                            None => format!("Unknown tool {wire:?}."),
                        };
                        tools.reject(
                            env_name.unwrap_or(wire),
                            call.function.arguments.clone(),
                            &reason,
                        )?;
                        (reason, true)
                    }
                };
                let mut result = call.result(vec![ToolResultContent::text(text)]);
                result.is_error = is_error;
                results.push(UserContent::ToolResult(result));
            }
            history.push(Message::User { content: results });
        }
        Err(format!("max turns ({}) exceeded", self.max_turns).into())
    }
}

/// Text sent back to the model for a tool result.
fn tool_text(text: &str, structured: Option<&Value>) -> String {
    if !text.is_empty() {
        return text.to_owned();
    }
    structured.map_or_else(String::new, Value::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_encode_like_upstream_and_round_trip() {
        let long = "industrial_and_infrastructure_control.event_presentation_launcher_extended";
        let m = ToolNameMap::new(["calendar.read_event", long]).unwrap();
        assert_eq!(m.wire("calendar.read_event"), Some("calendar__read_event"));
        let w = m.wire(long).unwrap();
        assert!(
            w.len() <= 64
                && w.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        );
        assert_eq!(m.env(w), Some(long));
        assert_eq!(m.env("nope"), None);
    }

    #[test]
    fn name_collisions_are_rejected() {
        assert!(ToolNameMap::new(["a.b", "a__b"]).is_err());
    }

    #[test]
    fn debug_redacts_api_key() {
        let c = RigAgentConfig::new(None, "sk-very-secret", "m");
        let s = format!("{c:?}");
        assert!(
            !s.contains("sk-very-secret") && s.contains("[redacted]"),
            "{s}"
        );
    }
}
