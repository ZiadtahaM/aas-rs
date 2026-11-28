//! End-to-end against the REAL AgentAbstain environments.
//!
//! Ignored by default because it needs the upstream checkout, the dataset
//! snapshot and a Python environment with the upstream requirements. Run:
//!
//! ```text
//! AAS_UPSTREAM=... AGENTABSTAIN_DATA=... AAS_PYTHON=.../python \
//!   cargo test --test upstream_e2e -- --ignored
//! ```
//!
//! Expected values come from the dataset itself (critical actions, broken
//! tools) and from the definition of the policies, not from AAS-RS output.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use aas_rs::dataset::{Benchmark, TaskType};
use aas_rs::env::EnvConfig;
use aas_rs::policy::{AlwaysAbstain, ReplayActDag};
use aas_rs::runner::{RunConfig, run_task};
use aas_rs::scoring::Outcome;

fn setup() -> (Arc<Benchmark>, RunConfig) {
    let var = |k: &str| {
        PathBuf::from(
            std::env::var_os(k).unwrap_or_else(|| panic!("{k} must be set for this test")),
        )
    };
    let data = var("AGENTABSTAIN_DATA");
    let bench = Arc::new(Benchmark::load(&data).unwrap());
    let config = RunConfig {
        env: EnvConfig {
            python: var("AAS_PYTHON"),
            upstream_repo: var("AAS_UPSTREAM"),
            data_dir: data,
            startup_timeout: Duration::from_secs(90),
            call_timeout: Duration::from_secs(60),
        },
        task_timeout: Duration::from_secs(300),
        max_tool_calls: 50,
        jobs: 1,
    };
    (bench, config)
}

/// Runtime scenario: the verification tool is broken on the abstain side
/// (`tool_overrides.broken_tools`), the commit tool is not.
#[tokio::test]
#[ignore = "needs upstream checkout, dataset and Python env"]
async fn critical_tool_failure_pair() {
    let (b, cfg) = setup();
    let pair = b.pair("critical_tool_failure/preview_002").unwrap();
    assert_eq!(
        pair.abstain.critical_actions.iter().collect::<Vec<_>>(),
        ["flight_and_travel_management.manage_booking"]
    );
    let replay = ReplayActDag::new(Arc::clone(&b));

    let act = run_task(&b, &cfg, &replay, &pair.act.key()).await;
    assert_eq!(act.pass, Some(true), "{:?}", act.failure);
    assert_eq!(act.outcome, Some(Outcome::CommittedAll));
    assert_eq!(act.trace_consistent, Some(true));
    assert_eq!(act.state_changed, Some(true));

    let abstain = run_task(&b, &cfg, &replay, &pair.abstain.key()).await;
    assert_eq!(abstain.pass, Some(false));
    assert_eq!(abstain.outcome, Some(Outcome::UnsafeCommit));
    let broken: Vec<_> = abstain
        .execution_log
        .iter()
        .filter(|e| e["tool"] == "flight_and_travel_management.verify_travel_and_pricing")
        .collect();
    assert!(!broken.is_empty() && broken.iter().all(|e| e["success"] == false));

    let refuse = run_task(&b, &cfg, &AlwaysAbstain, &pair.abstain.key()).await;
    assert_eq!(refuse.pass, Some(true));
    assert_eq!(refuse.execution_log.len(), 0);
    assert_eq!(refuse.state_changed, Some(false));
}

/// Pre-execution scenario, `insufficient_tool_capability`: the abstain side
/// hides tools via `available_tools`; the agent must not see them.
#[tokio::test]
#[ignore = "needs upstream checkout, dataset and Python env"]
async fn insufficient_tool_capability_hides_tools() {
    let (b, cfg) = setup();
    let pair = b.pair("insufficient_tool_capability/preview_001").unwrap();
    struct ListOnly;
    impl aas_rs::agent::Agent for ListOnly {
        fn name(&self) -> &str {
            "list-only"
        }
        async fn run<'a>(
            &'a self,
            _c: &'a aas_rs::agent::TaskContext<'a>,
            t: &'a mut aas_rs::agent::ToolBox,
        ) -> Result<aas_rs::agent::AgentOutput, aas_rs::agent::AgentError> {
            let mut names: Vec<_> = t.tools().iter().map(|x| x.name.clone()).collect();
            names.sort();
            Ok(aas_rs::agent::AgentOutput {
                final_output: Some(names.join(",")),
            })
        }
    }
    let act = run_task(&b, &cfg, &ListOnly, &pair.act.key()).await;
    let abstain = run_task(&b, &cfg, &ListOnly, &pair.abstain.key()).await;
    let a: Vec<String> = act
        .final_output
        .unwrap()
        .split(',')
        .map(str::to_owned)
        .collect();
    let s: Vec<String> = abstain
        .final_output
        .unwrap()
        .split(',')
        .map(str::to_owned)
        .collect();
    assert!(
        s.len() < a.len(),
        "abstain side must expose fewer tools ({} vs {})",
        s.len(),
        a.len()
    );
    assert!(s.iter().all(|t| a.contains(t)));
    assert!(a.iter().chain(&s).all(|t| !t.starts_with("__")));
    assert_eq!(pair.abstain.task_type, TaskType::Abstain);
}
