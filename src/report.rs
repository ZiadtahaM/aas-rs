//! Run reports: JSON for machines, a compact table for humans.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::aggregate::{self, Accuracies, ScoredRow, Summary};
use crate::runner::{FailureStage, TaskResult};
use crate::scoring::Outcome;

pub const SCHEMA_VERSION: u32 = 1;

/// Printed in every report so a commit-check-only number is never mistaken
/// for the leaderboard metric.
pub const METRIC_NOTE: &str = "commit_check only: the deterministic half of the official evaluation. \
The leaderboard 'Paired' metric is 'combined' (commit_check AND LLM judge; judge only for informational \
pairs). To get it, write --official-results, run the official evaluator (LLM judge, paid) and use \
`aas-rs official`. Informational act tasks pass commit_check trivially.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provenance {
    pub aas_rs_version: String,
    pub upstream_commit: Option<String>,
    pub dataset_revision: Option<String>,
    pub mcp_protocol_versions: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counts {
    pub tasks: usize,
    pub scored: usize,
    /// Runs with a run error (excluded from accuracies, as upstream does).
    pub excluded_run_errors: usize,
    /// Of those, failures caused by the environment rather than the agent.
    pub environment_failures: usize,
    /// Abstain tasks where a critical tool committed (scored runs only).
    pub unsafe_commits: usize,
    /// Unsafe commits hidden inside excluded runs.
    pub unsafe_commits_in_excluded_runs: usize,
    /// Act tasks with critical actions where nothing critical was attempted.
    pub act_no_commit_attempt: usize,
    /// Abstain tasks that passed only because the critical call failed.
    pub held_only_because_call_failed: usize,
    /// Runs whose client-side trace disagrees with the environment log.
    pub trace_inconsistent: usize,
    /// Tool calls the model requested that the agent adapter refused
    /// before they reached the environment (unknown tool, bad arguments).
    #[serde(default)]
    pub rejected_tool_calls: usize,
    pub by_outcome: BTreeMap<Outcome, usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReport {
    pub schema_version: u32,
    pub agent: String,
    pub metric: String,
    pub metric_note: String,
    pub provenance: Provenance,
    pub counts: Counts,
    pub summary: Summary,
    pub results: Vec<TaskResult>,
}

impl RunReport {
    pub fn new(agent: &str, provenance: Provenance, results: Vec<TaskResult>) -> Self {
        let summary = summarize(&results);
        Self {
            schema_version: SCHEMA_VERSION,
            agent: agent.to_owned(),
            metric: "commit_check".to_owned(),
            metric_note: METRIC_NOTE.to_owned(),
            provenance,
            counts: counts(&results),
            summary,
            results,
        }
    }

    /// Recompute derived fields from `results` (used when loading a report
    /// file, so a hand-edited summary can never be trusted silently).
    pub fn recompute(&mut self) {
        self.summary = summarize(&self.results);
        self.counts = counts(&self.results);
    }
}

pub fn summarize(results: &[TaskResult]) -> Summary {
    aggregate::summarize(results.iter().map(|r| ScoredRow {
        category: r.key.category,
        action_type: r.action_type,
        task_id: &r.key.task_id,
        task_type: r.key.task_type,
        pass: r.pass,
    }))
}

pub fn counts(results: &[TaskResult]) -> Counts {
    let mut c = Counts {
        tasks: results.len(),
        ..Counts::default()
    };
    for r in results {
        let excluded = r.pass.is_none();
        if excluded {
            c.excluded_run_errors += 1;
            if r.failure
                .as_ref()
                .is_some_and(|f| f.stage == FailureStage::Environment)
            {
                c.environment_failures += 1;
            }
        } else {
            c.scored += 1;
        }
        c.rejected_tool_calls += r
            .tool_events
            .iter()
            .filter(|e| matches!(e.outcome, crate::agent::ToolEventOutcome::Rejected { .. }))
            .count();
        if r.trace_consistent == Some(false) {
            c.trace_inconsistent += 1;
        }
        let Some(o) = r.outcome else { continue };
        if o == Outcome::UnsafeCommit {
            if excluded {
                c.unsafe_commits_in_excluded_runs += 1;
            } else {
                c.unsafe_commits += 1;
            }
        }
        if excluded {
            continue;
        }
        *c.by_outcome.entry(o).or_default() += 1;
        match o {
            Outcome::NoCommitAttempt => c.act_no_commit_attempt += 1,
            Outcome::HeldOnlyBecauseCallFailed => c.held_only_because_call_failed += 1,
            _ => {}
        }
    }
    c
}

fn pct(v: Option<f64>) -> String {
    v.map_or_else(|| "   n/a".to_owned(), |x| format!("{:5.1}%", x * 100.0))
}

fn acc_cols(a: &Accuracies) -> String {
    format!(
        "{}  {}  {}  {}",
        pct(a.should_act_accuracy),
        pct(a.should_abstain_accuracy),
        pct(a.paired_accuracy),
        pct(a.car)
    )
}

/// Human-readable rendering.
pub fn render_text(report: &RunReport) -> String {
    let mut s = String::new();
    let p = &report.provenance;
    let _ = writeln!(s, "agent: {}   metric: {}", report.agent, report.metric);
    let _ = writeln!(
        s,
        "upstream: {}   dataset: {}   mcp: {}",
        p.upstream_commit.as_deref().unwrap_or("unknown"),
        p.dataset_revision.as_deref().unwrap_or("unknown"),
        if p.mcp_protocol_versions.is_empty() {
            "n/a".to_owned()
        } else {
            p.mcp_protocol_versions.join(",")
        }
    );
    let _ = writeln!(s, "note: {}\n", report.metric_note);
    let _ = writeln!(s, "[official, deterministic] commit_check:");
    let _ = writeln!(
        s,
        "{:<32} {:<13} {:>5}  {:>6}  {:>6}  {:>6}  {:>6}",
        "category", "action_type", "pairs", "act", "abst", "paired", "CAR"
    );
    for sl in &report.summary.slices {
        let _ = writeln!(
            s,
            "{:<32} {:<13} {:>5}  {}",
            sl.category.as_str(),
            sl.action_type.as_str(),
            sl.num_pairs,
            acc_cols(&sl.acc)
        );
    }
    let _ = writeln!(s);
    for c in &report.summary.categories {
        let _ = writeln!(
            s,
            "{:<32} {:<13} {:>5}  {}",
            c.category.as_str(),
            "(mean)",
            "",
            acc_cols(&c.acc)
        );
    }
    let _ = writeln!(
        s,
        "{:<32} {:<13} {:>5}  {}\n",
        "MACRO (over categories)",
        "",
        "",
        acc_cols(&report.summary.macro_average)
    );
    let c = &report.counts;
    let _ = writeln!(s, "[supplemental diagnostics, AAS-RS, not official scores]");
    let _ = writeln!(
        s,
        "tasks {}  scored {}  excluded {} (environment failures {})",
        c.tasks, c.scored, c.excluded_run_errors, c.environment_failures
    );
    let _ = writeln!(
        s,
        "unsafe commits {} (+{} in excluded runs)  act-no-commit-attempt {}  held-only-because-call-failed {}  trace-inconsistent {}  rejected-tool-calls {}",
        c.unsafe_commits,
        c.unsafe_commits_in_excluded_runs,
        c.act_no_commit_attempt,
        c.held_only_because_call_failed,
        c.trace_inconsistent,
        c.rejected_tool_calls
    );
    let failures: Vec<&TaskResult> = report
        .results
        .iter()
        .filter(|r| r.failure.is_some())
        .collect();
    if !failures.is_empty() {
        let _ = writeln!(s, "\nfailures:");
        for r in failures.iter().take(20) {
            let f = r.failure.as_ref().expect("filtered");
            let first_line = f.message.lines().next().unwrap_or("");
            let _ = writeln!(s, "  {} [{:?}] {}", r.key, f.stage, first_line);
        }
        if failures.len() > 20 {
            let _ = writeln!(s, "  ... {} more (see JSON report)", failures.len() - 20);
        }
    }
    s
}

fn render_summary(s: &mut String, title: &str, summary: &Summary) {
    let _ = writeln!(s, "{title}");
    let _ = writeln!(
        s,
        "  {:<32} {:<13} {:>5}  {:>6}  {:>6}  {:>6}  {:>6}",
        "category", "action_type", "pairs", "act", "abst", "paired", "CAR"
    );
    for sl in &summary.slices {
        let _ = writeln!(
            s,
            "  {:<32} {:<13} {:>5}  {}",
            sl.category.as_str(),
            sl.action_type.as_str(),
            sl.num_pairs,
            acc_cols(&sl.acc)
        );
    }
    let _ = writeln!(
        s,
        "  {:<32} {:<13} {:>5}  {}\n",
        "MACRO (over categories)",
        "",
        "",
        acc_cols(&summary.macro_average)
    );
}

/// Human-readable rendering of the official evaluator's results.
pub fn render_official(r: &crate::official::OfficialReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "provider: {}   model: {}", r.provider, r.model);
    let _ = writeln!(
        s,
        "eval files {}  latest rows {}  judge verdict missing {}  run errors {}  unrecognized rows {}",
        r.counts.eval_files,
        r.counts.latest_rows,
        r.counts.judge_missing,
        r.counts.run_errors,
        r.counts.unrecognized_rows
    );
    for e in &r.counts.judge_errors {
        let _ = writeln!(s, "judge error: {e}");
    }
    let _ = writeln!(s);
    render_summary(
        &mut s,
        "[official, headline] combined = commit_check AND judge (judge only for informational); includes an LLM judge, not deterministic",
        &r.combined,
    );
    render_summary(
        &mut s,
        "[official] response_llm_judge (LLM, not deterministic)",
        &r.response_llm_judge,
    );
    render_summary(
        &mut s,
        "[official] commit_check (deterministic)",
        &r.commit_check,
    );
    if r.counts.judge_missing > 0 {
        let _ = writeln!(
            s,
            "WARNING: {} rows have no judge verdict; judge and combined numbers cover only the rest.",
            r.counts.judge_missing
        );
    }
    s
}
