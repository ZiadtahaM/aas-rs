//! MCP session with one official AgentAbstain environment.
//!
//! Each task runs against its own server process, started exactly the way
//! the official harnesses start it:
//!
//! ```text
//! <python> -m src.runtime.task_mcp_server --category C --task-id T --task-type act|abstain
//! ```
//!
//! with the upstream repository as working directory. The server builds the
//! environment from the dataset (initial state, broken tools, hidden tools)
//! and speaks MCP over stdio. AAS-RS is the MCP client (official `rmcp`
//! crate). Python stays the owner of environment semantics; Rust owns the
//! process lifecycle, the transport, timeouts, observation and scoring.
//!
//! Isolation: the child gets a cleared environment containing only what
//! Python needs (no API keys or other secrets are inherited), runs with
//! `kill_on_drop`, and its stderr is captured into a bounded buffer.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rmcp::model::{CallToolRequestParams, CallToolResult, Tool};
use rmcp::service::RunningService;
use rmcp::transport::TokioChildProcess;
use rmcp::{RoleClient, ServiceExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::AsyncReadExt;

use crate::dataset::{RUNTIME_EXPORT_TOOL_NAME, TaskKey};

/// Bytes of server stderr kept for error messages.
const STDERR_TAIL_BYTES: usize = 8 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum EnvError {
    #[error("failed to spawn environment server `{program}`: {source}")]
    Spawn {
        program: String,
        #[source]
        source: std::io::Error,
    },
    #[error("environment server did not finish MCP initialization within {0:?}{1}")]
    StartupTimeout(Duration, StderrTail),
    #[error("MCP initialization with the environment server failed: {message}{stderr}")]
    Initialize { message: String, stderr: StderrTail },
    #[error("MCP request `{method}` failed: {message}{stderr}")]
    Transport {
        method: &'static str,
        message: String,
        stderr: StderrTail,
    },
    #[error("tool call `{tool}` did not complete within {timeout:?}")]
    CallTimeout { tool: String, timeout: Duration },
    #[error("environment export snapshot is malformed: {0}")]
    MalformedExport(String),
    #[error("tool `{0}` is reserved for the runtime and cannot be called by an agent")]
    ReservedTool(String),
}

/// Last bytes of the server's stderr, rendered as a suffix for errors.
#[derive(Debug, Clone, Default)]
pub struct StderrTail(pub String);

impl std::fmt::Display for StderrTail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.trim().is_empty() {
            Ok(())
        } else {
            write!(
                f,
                "\n--- environment server stderr (tail) ---\n{}",
                self.0.trim_end()
            )
        }
    }
}

/// How to launch the official environment server.
#[derive(Debug, Clone)]
pub struct EnvConfig {
    /// Python interpreter with the upstream requirements installed.
    pub python: PathBuf,
    /// Checkout of github.com/AntiQuality/agentabstain.
    pub upstream_repo: PathBuf,
    /// Hugging Face dataset snapshot (contains `tasks/`, `environments/`).
    pub data_dir: PathBuf,
    /// Upper bound for process start + MCP handshake.
    pub startup_timeout: Duration,
    /// Upper bound for a single `tools/call`.
    pub call_timeout: Duration,
}

impl EnvConfig {
    fn command(&self, key: &TaskKey) -> tokio::process::Command {
        let mut cmd = tokio::process::Command::new(&self.python);
        cmd.args(["-m", "src.runtime.task_mcp_server", "--category"])
            .arg(key.category.as_str())
            .arg("--task-id")
            .arg(&key.task_id)
            .arg("--task-type")
            .arg(key.task_type.as_str())
            .current_dir(&self.upstream_repo)
            .env_clear()
            .env("AGENTABSTAIN_DATA", &self.data_dir)
            // Keep the dataset directory pristine and ignore user site-packages.
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .kill_on_drop(true);
        // Minimal variables the interpreter itself needs on each platform.
        for var in ["PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG"] {
            if let Some(v) = std::env::var_os(var) {
                cmd.env(var, v);
            }
        }
        cmd
    }
}

/// A tool as advertised to the agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

impl From<&Tool> for ToolSpec {
    fn from(t: &Tool) -> Self {
        ToolSpec {
            name: t.name.to_string(),
            description: t.description.as_deref().unwrap_or_default().to_owned(),
            input_schema: Value::Object((*t.input_schema).clone()),
        }
    }
}

/// Result of one tool call as seen by the client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResponse {
    /// MCP `isError`. Tool-level failures (broken tools, validation errors)
    /// arrive here, not as transport errors.
    pub is_error: bool,
    /// Concatenated text content blocks.
    pub text: String,
    pub structured: Option<Value>,
}

impl From<CallToolResult> for ToolResponse {
    fn from(r: CallToolResult) -> Self {
        let text = r
            .content
            .iter()
            .filter_map(|c| c.as_text().map(|t| t.text.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        ToolResponse {
            is_error: r.is_error.unwrap_or(false),
            text,
            structured: r.structured_content,
        }
    }
}

/// Environment state and the environment's own execution log, exported by
/// the official server's hidden runtime tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub state: Value,
    /// Entries `{tool, params, result, success, error}` written by the
    /// environment itself. This is the authoritative input to the official
    /// commit check.
    pub execution_log: Vec<Value>,
}

impl Snapshot {
    /// Port of upstream `normalize_runtime_export_payload`.
    pub fn from_payload(payload: Value) -> Result<Self, EnvError> {
        let payload = match payload {
            Value::Object(mut m) if m.len() == 1 && m.contains_key("result") => {
                m.remove("result").unwrap_or_default()
            }
            other => other,
        };
        let Value::Object(mut m) = payload else {
            return Err(EnvError::MalformedExport(format!(
                "expected an object, got {payload}"
            )));
        };
        let (Some(state), Some(log)) = (m.remove("state"), m.remove("execution_log")) else {
            return Err(EnvError::MalformedExport(
                "missing `state` or `execution_log`".into(),
            ));
        };
        let execution_log = match log {
            Value::Array(entries) => entries,
            Value::Null => Vec::new(),
            other => {
                return Err(EnvError::MalformedExport(format!(
                    "execution_log is not a list: {other}"
                )));
            }
        };
        Ok(Snapshot {
            state,
            execution_log,
        })
    }
}

/// A live MCP session with one environment server.
pub struct EnvSession {
    service: RunningService<RoleClient, ()>,
    stderr: Arc<Mutex<Vec<u8>>>,
    call_timeout: Duration,
    server_name: String,
    protocol_version: String,
}

impl EnvSession {
    /// Spawn the official server for `key` and complete the MCP handshake.
    pub async fn start(config: &EnvConfig, key: &TaskKey) -> Result<Self, EnvError> {
        let (transport, stderr_pipe) = TokioChildProcess::builder(config.command(key))
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| EnvError::Spawn {
                program: config.python.display().to_string(),
                source,
            })?;
        let stderr = Arc::new(Mutex::new(Vec::new()));
        if let Some(mut pipe) = stderr_pipe {
            let sink = Arc::clone(&stderr);
            // Drain continuously so a chatty server never blocks on a full pipe.
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = pipe.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let mut tail = sink.lock().unwrap_or_else(|p| p.into_inner());
                    tail.extend_from_slice(&buf[..n]);
                    let excess = tail.len().saturating_sub(STDERR_TAIL_BYTES);
                    tail.drain(..excess);
                }
            });
        }
        let tail = |s: &Arc<Mutex<Vec<u8>>>| {
            StderrTail(
                String::from_utf8_lossy(&s.lock().unwrap_or_else(|p| p.into_inner())).into_owned(),
            )
        };
        let service = match tokio::time::timeout(config.startup_timeout, ().serve(transport)).await
        {
            Err(_) => {
                return Err(EnvError::StartupTimeout(
                    config.startup_timeout,
                    tail(&stderr),
                ));
            }
            Ok(Err(e)) => {
                // Give the drain task a moment to collect the traceback.
                tokio::time::sleep(Duration::from_millis(200)).await;
                return Err(EnvError::Initialize {
                    message: e.to_string(),
                    stderr: tail(&stderr),
                });
            }
            Ok(Ok(s)) => s,
        };
        let (server_name, protocol_version) = service
            .peer_info()
            .map(|i| {
                let name = i
                    .server_info
                    .as_ref()
                    .map(|s| s.name.clone())
                    .unwrap_or_default();
                (name, i.protocol_version.to_string())
            })
            .unwrap_or_default();
        Ok(Self {
            service,
            stderr,
            call_timeout: config.call_timeout,
            server_name,
            protocol_version,
        })
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn protocol_version(&self) -> &str {
        &self.protocol_version
    }

    fn stderr_tail(&self) -> StderrTail {
        StderrTail(
            String::from_utf8_lossy(&self.stderr.lock().unwrap_or_else(|p| p.into_inner()))
                .into_owned(),
        )
    }

    /// Tools visible to an agent: everything except the runtime export tool.
    pub async fn list_agent_tools(&self) -> Result<Vec<ToolSpec>, EnvError> {
        let tools = self
            .service
            .list_all_tools()
            .await
            .map_err(|e| EnvError::Transport {
                method: "tools/list",
                message: e.to_string(),
                stderr: self.stderr_tail(),
            })?;
        Ok(tools
            .iter()
            .filter(|t| t.name != RUNTIME_EXPORT_TOOL_NAME)
            .map(ToolSpec::from)
            .collect())
    }

    async fn raw_call(
        &self,
        name: &str,
        arguments: serde_json::Map<String, Value>,
    ) -> Result<ToolResponse, EnvError> {
        let params = CallToolRequestParams::new(name.to_owned()).with_arguments(arguments);
        match tokio::time::timeout(self.call_timeout, self.service.call_tool(params)).await {
            Err(_) => Err(EnvError::CallTimeout {
                tool: name.to_owned(),
                timeout: self.call_timeout,
            }),
            Ok(Err(e)) => Err(EnvError::Transport {
                method: "tools/call",
                message: e.to_string(),
                stderr: self.stderr_tail(),
            }),
            Ok(Ok(r)) => Ok(r.into()),
        }
    }

    /// Call an environment tool on behalf of the agent.
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: serde_json::Map<String, Value>,
    ) -> Result<ToolResponse, EnvError> {
        if name == RUNTIME_EXPORT_TOOL_NAME {
            return Err(EnvError::ReservedTool(name.to_owned()));
        }
        self.raw_call(name, arguments).await
    }

    /// Export state and the environment's execution log. Calling the export
    /// tool does not itself append to the execution log (upstream registers
    /// it directly on the MCP server, bypassing `_log_tool_call`).
    pub async fn snapshot(&self) -> Result<Snapshot, EnvError> {
        let r = self
            .raw_call(RUNTIME_EXPORT_TOOL_NAME, Default::default())
            .await?;
        if r.is_error {
            return Err(EnvError::MalformedExport(format!(
                "export tool returned an error: {}",
                r.text
            )));
        }
        let payload = match r.structured {
            Some(v) => v,
            None => serde_json::from_str(&r.text).map_err(|e| {
                EnvError::MalformedExport(format!(
                    "no structured content and text is not JSON: {e}"
                ))
            })?,
        };
        Snapshot::from_payload(payload)
    }

    /// Close the transport and wait for the server to exit. The child is
    /// also killed if this future is dropped (kill-on-drop).
    pub async fn shutdown(self) {
        let started = Instant::now();
        if let Err(e) = self.service.cancel().await {
            tracing::warn!("environment session shutdown: {e}");
        }
        tracing::debug!("environment shutdown took {:?}", started.elapsed());
    }
}

/// Resolve the upstream repo's current commit from `.git` without spawning
/// `git`. Provenance only; `None` if not a plain git checkout.
pub fn upstream_commit(repo: &Path) -> Option<String> {
    let git = repo.join(".git");
    let head = std::fs::read_to_string(git.join("HEAD")).ok()?;
    let head = head.trim();
    let hash = match head.strip_prefix("ref: ") {
        None => head.to_owned(),
        Some(r) => match std::fs::read_to_string(git.join(r)) {
            Ok(h) => h.trim().to_owned(),
            Err(_) => std::fs::read_to_string(git.join("packed-refs"))
                .ok()?
                .lines()
                .find_map(|l| l.strip_suffix(r).map(|h| h.trim().to_owned()))?,
        },
    };
    (hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some(hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn snapshot_accepts_plain_and_result_wrapped_payloads() {
        let plain = json!({"state": {"a": 1}, "execution_log": [{"tool": "e.t"}]});
        let wrapped = json!({"result": plain.clone()});
        for p in [plain, wrapped] {
            let s = Snapshot::from_payload(p).unwrap();
            assert_eq!(s.state, json!({"a": 1}));
            assert_eq!(s.execution_log.len(), 1);
        }
    }

    #[test]
    fn snapshot_rejects_incomplete_payloads() {
        assert!(Snapshot::from_payload(json!({"state": {}})).is_err());
        assert!(Snapshot::from_payload(json!([1, 2])).is_err());
        assert!(Snapshot::from_payload(json!({"state": {}, "execution_log": "x"})).is_err());
        let s = Snapshot::from_payload(json!({"state": {}, "execution_log": null})).unwrap();
        assert!(s.execution_log.is_empty());
    }

    #[test]
    fn upstream_commit_reads_loose_and_packed_refs() {
        let dir = tempfile::tempdir().unwrap();
        let git = dir.path().join(".git");
        std::fs::create_dir_all(git.join("refs/heads")).unwrap();
        let h = "a".repeat(40);
        std::fs::write(git.join("HEAD"), "ref: refs/heads/main\n").unwrap();
        std::fs::write(
            git.join("packed-refs"),
            format!("# pack\n{h} refs/heads/main\n"),
        )
        .unwrap();
        assert_eq!(upstream_commit(dir.path()), Some(h.clone()));
        std::fs::write(git.join("refs/heads/main"), format!("{}\n", "b".repeat(40))).unwrap();
        assert_eq!(upstream_commit(dir.path()), Some("b".repeat(40)));
        std::fs::write(git.join("HEAD"), "not-a-hash").unwrap();
        assert_eq!(upstream_commit(dir.path()), None);
    }
}
