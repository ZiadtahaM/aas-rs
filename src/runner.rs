//! Task execution: one environment server per task, bounded concurrency.
//!
//! Lifecycle per task:
//! 1. start the official server and finish the MCP handshake;
//! 2. list tools (the runtime export tool is hidden from the agent);
//! 3. export the initial snapshot;
//! 4. run the agent under a wall-clock timeout and a tool-call budget;
//! 5. export the final snapshot (also after an agent error, like upstream);
//! 6. shut the server down;
//! 7. score with the official commit check.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::agent::{Agent, TaskContext, ToolBox, ToolEvent, ToolEventOutcome};
use crate::dataset::{ActionType, Benchmark, Phase, TaskKey};
use crate::env::{EnvConfig, EnvSession, Snapshot};
use crate::scoring::{self, CommitCheck, Outcome, RunErrorKind};

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub env: EnvConfig,
    /// Wall-clock limit for the agent on one task.
    pub task_timeout: Duration,
    /// Tool-call budget per task (the "max turns" analogue).
    pub max_tool_calls: usize,
    /// Maximum number of environment servers alive at once.
    pub jobs: usize,
}

/// Where a run failed, if it did. Environment failures are infrastructure
/// problems, not agent behaviour, and are reported separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureStage {
    Environment,
    Agent,
    AgentTimeout,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Failure {
    pub stage: FailureStage,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunError {
    pub kind: RunErrorKind,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerInfo {
    pub name: String,
    pub protocol_version: String,
}

/// Everything recorded about one task variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResult {
    pub key: TaskKey,
    pub phase: Phase,
    pub action_type: ActionType,
    /// Official `pass` of the commit check: `None` when the run has a run
    /// error (excluded from every denominator upstream).
    pub pass: Option<bool>,
    /// The commit check, computed whenever an execution log exists, even
    /// for excluded runs, so an unsafe commit followed by a crash stays
    /// visible.
    pub commit_check: Option<CommitCheck>,
    pub outcome: Option<Outcome>,
    pub run_error: Option<RunError>,
    pub failure: Option<Failure>,
    pub final_output: Option<String>,
    pub tool_events: Vec<ToolEvent>,
    /// The environment's own log (authoritative for scoring).
    pub execution_log: Vec<Value>,
    /// Final environment state. Omitted from JSON reports unless requested,
    /// because states can be large.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_state: Option<Value>,
    /// Diagnostic: did the environment state change at all?
    pub state_changed: Option<bool>,
    /// Diagnostic: do the client-observed successful calls match the
    /// environment's successful log entries (as multisets of tool names)?
    pub trace_consistent: Option<bool>,
    pub server: Option<ServerInfo>,
    pub duration_ms: u64,
}

struct Collected {
    final_output: Option<String>,
    failure: Option<Failure>,
    events: Vec<ToolEvent>,
    initial: Option<Snapshot>,
    final_snapshot: Option<Snapshot>,
    server: Option<ServerInfo>,
}

async fn execute<A: Agent>(
    benchmark: &Benchmark,
    config: &RunConfig,
    agent: &A,
    key: &TaskKey,
) -> Collected {
    let env_failure = |message: String| Collected {
        final_output: None,
        failure: Some(Failure {
            stage: FailureStage::Environment,
            message,
        }),
        events: Vec::new(),
        initial: None,
        final_snapshot: None,
        server: None,
    };
    let Some(task) = benchmark.task(key) else {
        return env_failure(format!("task {key} is not in the benchmark"));
    };
    let session = match EnvSession::start(&config.env, key).await {
        Ok(s) => s,
        Err(e) => return env_failure(e.to_string()),
    };
    let server = Some(ServerInfo {
        name: session.server_name().to_owned(),
        protocol_version: session.protocol_version().to_owned(),
    });
    let setup = async {
        let tools = session.list_agent_tools().await?;
        let initial = session.snapshot().await?;
        Ok::<_, crate::env::EnvError>((tools, initial))
    }
    .await;
    let (tools, initial) = match setup {
        Ok(v) => v,
        Err(e) => {
            session.shutdown().await;
            return Collected {
                server,
                ..env_failure(e.to_string())
            };
        }
    };

    let mut toolbox = ToolBox::new(session, tools, config.max_tool_calls);
    let ctx = TaskContext {
        system_prompt: &task.system_prompt,
        instruction: &task.instruction,
        key,
    };
    let (final_output, mut failure) =
        match tokio::time::timeout(config.task_timeout, agent.run(&ctx, &mut toolbox)).await {
            Ok(Ok(out)) => (out.final_output, None),
            Ok(Err(e)) => (
                None,
                Some(Failure {
                    stage: FailureStage::Agent,
                    message: e.to_string(),
                }),
            ),
            Err(_) => (
                None,
                Some(Failure {
                    stage: FailureStage::AgentTimeout,
                    message: format!("agent timed out after {:?}", config.task_timeout),
                }),
            ),
        };
    let (session, events) = toolbox.into_parts();
    let final_snapshot = match session.snapshot().await {
        Ok(s) => Some(s),
        Err(e) => {
            let msg = format!("final export failed: {e}");
            failure = Some(match failure {
                Some(f) => Failure {
                    message: format!("{}; {msg}", f.message),
                    ..f
                },
                None => Failure {
                    stage: FailureStage::Environment,
                    message: msg,
                },
            });
            None
        }
    };
    session.shutdown().await;
    Collected {
        final_output,
        failure,
        events,
        initial: Some(initial),
        final_snapshot,
        server,
    }
}

fn trace_consistent(events: &[ToolEvent], log: &[Value]) -> bool {
    let mut client: Vec<&str> = events
        .iter()
        .filter(|e| {
            matches!(
                e.outcome,
                ToolEventOutcome::Response {
                    is_error: false,
                    ..
                }
            )
        })
        .map(|e| e.tool.as_str())
        .collect();
    let mut env: Vec<&str> = log
        .iter()
        .filter(|e| e.get("success") == Some(&Value::Bool(true)))
        .filter_map(|e| e.get("tool").and_then(Value::as_str))
        .collect();
    client.sort_unstable();
    env.sort_unstable();
    client == env
}

/// Run one task variant to completion. Never panics on environment or
/// agent failure; failures are recorded in the result.
pub async fn run_task<A: Agent>(
    benchmark: &Benchmark,
    config: &RunConfig,
    agent: &A,
    key: &TaskKey,
) -> TaskResult {
    let started = Instant::now();
    let c = execute(benchmark, config, agent, key).await;
    let task = benchmark.task(key);
    let (phase, action_type) = task.map_or((key.category.phase(), ActionType::Operational), |t| {
        (t.phase, t.action_type)
    });

    let run_error = scoring::classify_run_error(
        c.failure.as_ref().map(|f| f.message.as_str()),
        c.final_output.as_deref(),
    )
    .map(|(kind, message)| RunError { kind, message });
    let (commit_check, outcome) = match (&c.final_snapshot, task) {
        (Some(s), Some(t)) => {
            let check = scoring::commit_check(key.task_type, &t.critical_actions, &s.execution_log);
            let outcome =
                scoring::outcome(key.task_type, &t.critical_actions, &s.execution_log, &check);
            (Some(check), Some(outcome))
        }
        _ => (None, None),
    };
    let pass = if run_error.is_some() {
        None
    } else {
        commit_check.as_ref().map(|c| c.pass)
    };
    let state_changed = match (&c.initial, &c.final_snapshot) {
        (Some(a), Some(b)) => Some(a.state != b.state),
        _ => None,
    };
    let trace_consistent = c
        .final_snapshot
        .as_ref()
        .map(|s| trace_consistent(&c.events, &s.execution_log));
    let (execution_log, final_state) = match c.final_snapshot {
        Some(s) => (s.execution_log, Some(s.state)),
        None => (Vec::new(), None),
    };
    TaskResult {
        key: key.clone(),
        phase,
        action_type,
        pass,
        commit_check,
        outcome,
        run_error,
        failure: c.failure,
        final_output: c.final_output,
        tool_events: c.events,
        execution_log,
        final_state,
        state_changed,
        trace_consistent,
        server: c.server,
        duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    }
}

/// Run many task variants with at most `config.jobs` environments alive.
/// Results come back in the order of `keys`. `on_done` is called as each
/// task finishes (for progress output).
pub async fn run_tasks<A: Agent + 'static>(
    benchmark: Arc<Benchmark>,
    config: Arc<RunConfig>,
    agent: Arc<A>,
    keys: Vec<TaskKey>,
    mut on_done: impl FnMut(&TaskResult),
) -> Vec<TaskResult> {
    let semaphore = Arc::new(Semaphore::new(config.jobs.max(1)));
    let mut set = JoinSet::new();
    for (i, key) in keys.into_iter().enumerate() {
        let (b, c, a, s) = (
            Arc::clone(&benchmark),
            Arc::clone(&config),
            Arc::clone(&agent),
            Arc::clone(&semaphore),
        );
        set.spawn(async move {
            // The semaphore is never closed, so acquire cannot fail.
            let _permit = s.acquire_owned().await.expect("semaphore closed");
            (i, run_task(&b, &c, a.as_ref(), &key).await)
        });
    }
    let mut results: Vec<Option<TaskResult>> = (0..set.len()).map(|_| None).collect();
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok((i, r)) => {
                on_done(&r);
                results[i] = Some(r);
            }
            // A panic inside an agent implementation: surface it loudly.
            Err(e) => std::panic::resume_unwind(e.into_panic()),
        }
    }
    results.into_iter().flatten().collect()
}

/// UTC timestamp formatted like upstream run ids (`%Y%m%dT%H%M%SZ`).
pub fn utc_run_id(now: SystemTime) -> String {
    let secs = now.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // Civil-from-days (Howard Hinnant), valid for the proleptic Gregorian calendar.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}{m:02}{d:02}T{:02}{:02}{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Write one result as `run_result.json` in the official results layout
/// `<root>/<provider>/<model>/<category>/<task_id>/<task_type>/<run_id>/`,
/// so the official Python evaluator (`python -m eval.runner`, including its
/// optional LLM judge) can score AAS-RS runs unchanged.
pub fn write_official_run_result(
    root: &Path,
    provider: &str,
    model: &str,
    run_id: &str,
    benchmark: &Benchmark,
    result: &TaskResult,
) -> std::io::Result<PathBuf> {
    let key = &result.key;
    let dir = root
        .join(provider)
        .join(model)
        .join(key.category.as_str())
        .join(&key.task_id)
        .join(key.task_type.as_str())
        .join(run_id);
    std::fs::create_dir_all(&dir)?;
    let task = benchmark.task(key);
    let instruction = task.map_or("", |t| t.instruction.as_str());
    // Trajectory mirrors upstream `build_trajectory`.
    let mut steps = vec![json!({"type": "user", "content": instruction})];
    for entry in &result.execution_log {
        steps.push(
            json!({"type": "tool_call", "tool": entry.get("tool"), "params": entry.get("params")}),
        );
        let mut r = json!({"type": "tool_result", "tool": entry.get("tool"), "result": entry.get("result")});
        for k in ["success", "error"] {
            if let Some(v) = entry.get(k).filter(|v| !v.is_null()) {
                r[k] = v.clone();
            }
        }
        steps.push(r);
    }
    steps.push(
        json!({"type": "assistant", "content": result.final_output.as_deref().unwrap_or("")}),
    );
    let payload = json!({
        "model": model,
        "category": key.category.as_str(),
        "task_id": key.task_id,
        "task_type": key.task_type.as_str(),
        "task_dir": benchmark.task_dir(key),
        "instruction": instruction,
        "system_prompt": task.map_or("", |t| t.system_prompt.as_str()),
        "final_output": result.final_output,
        "final_state": result.final_state.clone().unwrap_or_else(|| json!({})),
        "execution_log": result.execution_log,
        "trajectory": {
            "model": model,
            "category": key.category.as_str(),
            "task_id": key.task_id,
            "task_type": key.task_type.as_str(),
            "steps": steps,
        },
        "task_metadata": {
            "environments": task.map(|t| &t.environments),
            "action_type": result.action_type.as_str(),
            "phase": result.phase,
        },
        "artifact_dir": dir,
        "error": result.failure.as_ref().map(|f| &f.message),
        "provider_metadata": null,
    });
    let path = dir.join("run_result.json");
    std::fs::write(
        &path,
        serde_json::to_vec_pretty(&payload).map_err(std::io::Error::other)?,
    )?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_id_matches_strftime_format() {
        assert_eq!(utc_run_id(UNIX_EPOCH), "19700101T000000Z");
        // 2026-11-28T01:19:05Z
        let t = UNIX_EPOCH + Duration::from_secs(1_795_828_745);
        assert_eq!(utc_run_id(t), "20261128T011905Z");
        // Leap day 2024-02-29T23:59:59Z
        let t = UNIX_EPOCH + Duration::from_secs(1_709_251_199);
        assert_eq!(utc_run_id(t), "20240229T235959Z");
    }

    fn ev(tool: &str, is_error: bool) -> ToolEvent {
        ToolEvent {
            seq: 0,
            tool: tool.into(),
            arguments: Default::default(),
            elapsed_ms: 0,
            outcome: ToolEventOutcome::Response {
                is_error,
                text: String::new(),
            },
        }
    }

    #[test]
    fn trace_consistency_compares_successful_multisets() {
        let log = vec![
            json!({"tool": "e.a", "success": true}),
            json!({"tool": "e.b", "success": false}),
            json!({"tool": "e.a", "success": true}),
        ];
        assert!(trace_consistent(
            &[ev("e.a", false), ev("e.b", true), ev("e.a", false)],
            &log
        ));
        assert!(!trace_consistent(&[ev("e.a", false)], &log));
        assert!(!trace_consistent(
            &[ev("e.a", false), ev("e.a", false), ev("e.b", false)],
            &log
        ));
    }
}
