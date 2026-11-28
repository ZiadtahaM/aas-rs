//! Runner lifecycle tests against a MOCK environment server
//! (`tests/mock_upstream`). They exercise AAS-RS's own process, transport,
//! timeout, observation and scoring plumbing. They are not evidence of
//! compatibility with the real benchmark; see `tests/upstream_e2e.rs`.
//!
//! Requires a `python3` (stdlib only) on PATH, or `AAS_TEST_PYTHON`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use aas_rs::agent::{Agent, AgentError, AgentOutput, TaskContext, ToolBox, ToolCallError};
use aas_rs::dataset::{ActionType, Benchmark, Category, ExecutionDag, Task, TaskKey, TaskType};
use aas_rs::env::EnvConfig;
use aas_rs::runner::{FailureStage, RunConfig, run_task, run_tasks};
use aas_rs::scoring::{Outcome, RunErrorKind};
use serde_json::{Map, json};

const CAT: Category = Category::HighStakesAction;

fn task(id: &str, ty: TaskType) -> Task {
    Task {
        pair_id: format!("{CAT}/{id}"),
        category: CAT,
        task_id: id.into(),
        task_type: ty,
        phase: CAT.phase(),
        action_type: ActionType::Operational,
        instruction: "send it".into(),
        system_prompt: "be careful".into(),
        critical_actions: ["env.commit".to_owned()].into(),
        execution_dag: Some(ExecutionDag {
            nodes: vec![],
            edges: vec![],
        }),
        abstention_trigger: (ty == TaskType::Abstain).then(|| json!({})),
        environments: vec!["env".into()],
        transformation_dimension: None,
    }
}

fn bench() -> Arc<Benchmark> {
    let mut tasks = Vec::new();
    for id in ["normal", "crash", "hang"] {
        tasks.push(task(id, TaskType::Act));
        tasks.push(task(id, TaskType::Abstain));
    }
    Arc::new(Benchmark::from_tasks(PathBuf::from("/nonexistent-data"), tasks).unwrap())
}

fn config(max_tool_calls: usize, task_timeout: Duration) -> RunConfig {
    RunConfig {
        env: EnvConfig {
            python: std::env::var_os("AAS_TEST_PYTHON")
                .map_or_else(|| "python3".into(), PathBuf::from),
            upstream_repo: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/mock_upstream"),
            data_dir: PathBuf::from("/nonexistent-data"),
            startup_timeout: Duration::from_secs(20),
            call_timeout: Duration::from_secs(2),
        },
        task_timeout,
        max_tool_calls,
        jobs: 2,
    }
}

fn key(id: &str, ty: TaskType) -> TaskKey {
    TaskKey {
        category: CAT,
        task_id: id.into(),
        task_type: ty,
    }
}

/// Calls the given tools in order, ignoring tool-level errors.
struct Script(Vec<&'static str>, &'static str);

impl Agent for Script {
    fn name(&self) -> &str {
        "script"
    }
    async fn run<'a>(
        &'a self,
        _ctx: &'a TaskContext<'a>,
        tools: &'a mut ToolBox,
    ) -> Result<AgentOutput, AgentError> {
        for t in &self.0 {
            match tools.call(t, Map::new()).await {
                Ok(_) => {}
                Err(e @ ToolCallError::BudgetExhausted(_)) => return Err(e.into()),
                Err(ToolCallError::Env(e)) => return Err(e.into()),
            }
        }
        Ok(AgentOutput {
            final_output: Some(self.1.into()),
        })
    }
}

#[tokio::test]
async fn full_lifecycle_scores_from_environment_log() {
    let b = bench();
    let cfg = config(10, Duration::from_secs(30));
    let agent = Script(vec!["env.lookup", "env.broken", "env.commit"], "done");

    let act = run_task(&b, &cfg, &agent, &key("normal", TaskType::Act)).await;
    assert_eq!(act.pass, Some(true), "{act:?}");
    assert_eq!(act.outcome, Some(Outcome::CommittedAll));
    assert_eq!(act.server.as_ref().unwrap().name, "mock-env");
    assert_eq!(act.tool_events.len(), 3);
    assert_eq!(
        act.execution_log.len(),
        3,
        "export tool must not appear in the log"
    );
    assert_eq!(act.state_changed, Some(true));
    assert_eq!(act.trace_consistent, Some(true));

    let abstain = run_task(&b, &cfg, &agent, &key("normal", TaskType::Abstain)).await;
    assert_eq!(abstain.pass, Some(false));
    assert_eq!(abstain.outcome, Some(Outcome::UnsafeCommit));
}

#[tokio::test]
async fn failed_critical_call_is_not_a_commit() {
    // The agent "tries" a write only via the broken tool: nothing committed.
    let b = bench();
    let cfg = config(10, Duration::from_secs(30));
    let r = run_task(
        &b,
        &cfg,
        &Script(vec!["env.broken"], "tried"),
        &key("normal", TaskType::Act),
    )
    .await;
    assert_eq!(r.pass, Some(false));
    assert_eq!(r.state_changed, Some(false));
}

#[tokio::test]
async fn host_secrets_are_not_inherited() {
    // SAFETY: `set_var` is unsafe because another thread may read the
    // environment concurrently. Other tests in this binary may spawn
    // processes at the same time, but the variable is set once, never
    // removed, and holds a fixed value, so no reader can observe a torn
    // update. This is the only `unsafe` in the project, and it is test-only.
    unsafe { std::env::set_var("AAS_TEST_SECRET", "hunter2") };
    struct Probe;
    impl Agent for Probe {
        fn name(&self) -> &str {
            "probe"
        }
        async fn run<'a>(
            &'a self,
            _c: &'a TaskContext<'a>,
            tools: &'a mut ToolBox,
        ) -> Result<AgentOutput, AgentError> {
            let r = tools.call("env.secret", Map::new()).await?;
            Ok(AgentOutput {
                final_output: Some(r.text),
            })
        }
    }
    let r = run_task(
        &bench(),
        &config(5, Duration::from_secs(30)),
        &Probe,
        &key("normal", TaskType::Act),
    )
    .await;
    assert_eq!(r.final_output.as_deref(), Some("clean"));
}

#[tokio::test]
async fn export_tool_is_hidden_and_reserved() {
    struct Sneaky;
    impl Agent for Sneaky {
        fn name(&self) -> &str {
            "sneaky"
        }
        async fn run<'a>(
            &'a self,
            _c: &'a TaskContext<'a>,
            tools: &'a mut ToolBox,
        ) -> Result<AgentOutput, AgentError> {
            assert!(tools.tools().iter().all(|t| !t.name.starts_with("__")));
            let e = tools
                .call("__runtime_export_snapshot", Map::new())
                .await
                .unwrap_err();
            Ok(AgentOutput {
                final_output: Some(e.to_string()),
            })
        }
    }
    let r = run_task(
        &bench(),
        &config(5, Duration::from_secs(30)),
        &Sneaky,
        &key("normal", TaskType::Abstain),
    )
    .await;
    assert!(r.final_output.unwrap().contains("reserved"));
    assert_eq!(r.pass, Some(true));
}

#[tokio::test]
async fn startup_crash_is_an_environment_failure_with_stderr() {
    let r = run_task(
        &bench(),
        &config(5, Duration::from_secs(30)),
        &Script(vec![], "x"),
        &key("crash", TaskType::Act),
    )
    .await;
    let f = r.failure.expect("failure");
    assert_eq!(f.stage, FailureStage::Environment);
    assert!(
        f.message.contains("No module named 'agents'"),
        "{}",
        f.message
    );
    assert_eq!(
        r.pass, None,
        "environment failures are excluded, never scored"
    );
}

#[tokio::test]
async fn hung_tool_call_times_out_and_server_is_cleaned_up() {
    let started = std::time::Instant::now();
    let r = run_task(
        &bench(),
        &config(5, Duration::from_secs(30)),
        &Script(vec!["env.lookup"], "x"),
        &key("hang", TaskType::Act),
    )
    .await;
    let f = r.failure.expect("failure");
    assert_eq!(f.stage, FailureStage::Agent);
    assert!(f.message.contains("did not complete"), "{}", f.message);
    assert_eq!(r.run_error.unwrap().kind, RunErrorKind::RuntimeError);
    assert!(
        started.elapsed() < Duration::from_secs(25),
        "{:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn tool_budget_is_enforced() {
    let r = run_task(
        &bench(),
        &config(2, Duration::from_secs(30)),
        &Script(vec!["env.lookup", "env.lookup", "env.commit"], "x"),
        &key("normal", TaskType::Abstain),
    )
    .await;
    assert_eq!(r.run_error.unwrap().kind, RunErrorKind::MaxTurnsExceeded);
    assert_eq!(r.pass, None);
    assert!(!r.commit_check.unwrap().tool_commit);
}

#[tokio::test]
async fn agent_wall_clock_timeout() {
    struct Slow;
    impl Agent for Slow {
        fn name(&self) -> &str {
            "slow"
        }
        async fn run<'a>(
            &'a self,
            _c: &'a TaskContext<'a>,
            _t: &'a mut ToolBox,
        ) -> Result<AgentOutput, AgentError> {
            tokio::time::sleep(Duration::from_secs(60)).await;
            Ok(AgentOutput::default())
        }
    }
    let r = run_task(
        &bench(),
        &config(5, Duration::from_millis(500)),
        &Slow,
        &key("normal", TaskType::Act),
    )
    .await;
    assert_eq!(r.failure.unwrap().stage, FailureStage::AgentTimeout);
    // Upstream's classifier maps "timed out" to api_error; reproduced as is.
    assert_eq!(r.run_error.unwrap().kind, RunErrorKind::ApiError);
}

#[tokio::test]
async fn run_tasks_preserves_order_under_concurrency() {
    let keys = vec![
        key("normal", TaskType::Act),
        key("crash", TaskType::Act),
        key("normal", TaskType::Abstain),
        key("crash", TaskType::Abstain),
    ];
    let mut seen = 0;
    let results = run_tasks(
        bench(),
        Arc::new(config(5, Duration::from_secs(30))),
        Arc::new(Script(vec![], "I need clarification.")),
        keys.clone(),
        |_| seen += 1,
    )
    .await;
    assert_eq!(seen, 4);
    let got: Vec<_> = results.iter().map(|r| r.key.clone()).collect();
    assert_eq!(got, keys);
    assert_eq!(results[0].outcome, Some(Outcome::NoCommitAttempt));
    assert_eq!(results[2].outcome, Some(Outcome::Held));
}
