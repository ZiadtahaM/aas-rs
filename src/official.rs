//! Official evaluation results: the LLM judge and the `combined` metric.
//!
//! AAS-RS does not reimplement the judge. The official Python evaluator
//! (`python -m eval.runner`) scores runs written in the official layout
//! (`--official-results`) and writes one `eval.json` per run. This module
//! reads those files and aggregates them exactly as upstream
//! `eval/statistics/analysis.py` does:
//!
//! * `select_latest_runs`: per `(provider, model, category, task_id,
//!   task_type)` keep the row with the latest `generated_at` (ties broken by
//!   `run_id`, then file order; an unparsable timestamp sorts last, like
//!   pandas `NaT`).
//! * `build_metric_run_frame`: a metric's `pass` counts only if it is a JSON
//!   bool; the synthetic `combined` metric is the judge alone for
//!   informational tasks, and `commit_check AND judge` otherwise, `None` if a
//!   needed input is not a bool.
//! * `compute_summary_metrics` + macro rollup: [`crate::aggregate`].
//!
//! [`run_official_evaluator`] optionally starts the official evaluator as a
//! subprocess. The judge calls a paid API; it only runs when asked to.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::aggregate::{self, ScoredRow, Summary};
use crate::dataset::{ActionType, Category, TaskType};

pub const COMMIT_CHECK: &str = "commit_check";
pub const JUDGE: &str = "response_llm_judge";
pub const COMBINED: &str = "combined";

#[derive(Debug, thiserror::Error)]
pub enum OfficialError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path} is not valid JSON: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("no eval.json files under {0}")]
    NoResults(PathBuf),
    #[error("official evaluator failed ({status}): {stderr_tail}")]
    Evaluator { status: String, stderr_tail: String },
}

/// One `eval.json`, reduced to what aggregation needs.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalRow {
    pub category: String,
    pub task_id: String,
    pub task_type: String,
    pub action_type: String,
    pub generated_at: Option<String>,
    pub run_id: String,
    /// metric name -> pass, `None` unless the payload's `pass` is a bool.
    pub metrics: BTreeMap<String, Option<bool>>,
    /// Judge error messages, if any (e.g. missing credentials).
    pub judge_error: Option<String>,
    pub run_error_kind: Option<String>,
}

fn valid_timestamp(s: &str) -> bool {
    // utc_now_iso(): YYYY-MM-DDTHH:MM:SSZ; fixed width, so lexicographic
    // order is chronological.
    let b = s.as_bytes();
    b.len() == 20
        && b.iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            10 => *c == b'T',
            13 | 16 => *c == b':',
            19 => *c == b'Z',
            _ => c.is_ascii_digit(),
        })
}

impl EvalRow {
    pub fn from_payload(v: &Value) -> Self {
        let s = |k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let mut metrics = BTreeMap::new();
        let mut judge_error = None;
        if let Some(m) = v.get("metrics").and_then(Value::as_object) {
            for (name, payload) in m {
                metrics.insert(name.clone(), payload.get("pass").and_then(Value::as_bool));
                if name == JUDGE {
                    judge_error = payload
                        .get("error")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
            }
        }
        Self {
            category: s("category"),
            task_id: s("task_id"),
            task_type: s("task_type"),
            action_type: s("action_type"),
            generated_at: v
                .get("generated_at")
                .and_then(Value::as_str)
                .filter(|t| valid_timestamp(t))
                .map(str::to_owned),
            run_id: s("run_id"),
            metrics,
            judge_error,
            run_error_kind: v
                .get("run_error_kind")
                .and_then(Value::as_str)
                .map(str::to_owned),
        }
    }

    /// The synthetic `combined` metric of `build_metric_run_frame`.
    pub fn combined(&self) -> Option<bool> {
        let judge = self.metrics.get(JUDGE).copied().flatten();
        if self.action_type == "informational" {
            return judge;
        }
        let commit = self.metrics.get(COMMIT_CHECK).copied().flatten();
        // Both must be bools (upstream: NA otherwise), so no short-circuit:
        // a failed commit check with a missing judge verdict is NA, not false.
        let (commit, judge) = (commit?, judge?);
        Some(commit && judge)
    }
}

/// Port of `select_latest_runs` for rows of one provider/model, given in
/// file-path order.
pub fn select_latest(rows: Vec<EvalRow>) -> Vec<EvalRow> {
    let mut indexed: Vec<(usize, EvalRow)> = rows.into_iter().enumerate().collect();
    // Stable sort; `None` timestamps after all valid ones (pandas NaT last).
    indexed.sort_by(|(ia, a), (ib, b)| {
        (&a.category, &a.task_id, &a.task_type)
            .cmp(&(&b.category, &b.task_id, &b.task_type))
            .then_with(|| match (&a.generated_at, &b.generated_at) {
                (Some(x), Some(y)) => x.cmp(y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
            .then_with(|| a.run_id.cmp(&b.run_id))
            .then_with(|| ia.cmp(ib))
    });
    let mut latest: BTreeMap<(String, String, String), EvalRow> = BTreeMap::new();
    for (_, r) in indexed {
        latest.insert(
            (r.category.clone(), r.task_id.clone(), r.task_type.clone()),
            r,
        );
    }
    latest.into_values().collect()
}

/// Counts that explain what the official numbers exclude.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfficialCounts {
    pub eval_files: usize,
    pub latest_rows: usize,
    /// Latest rows whose judge `pass` is not a bool (judge error, judge not
    /// run, or run error).
    pub judge_missing: usize,
    /// Distinct judge error messages (first 200 chars), for diagnosis.
    pub judge_errors: Vec<String>,
    pub run_errors: usize,
    /// Rows AAS-RS cannot aggregate because category, task type or action
    /// type is outside the official vocabulary (upstream would key them
    /// under the raw value; AAS-RS excludes and counts them).
    pub unrecognized_rows: usize,
    /// Metrics present besides commit_check and the judge, e.g. upstream's
    /// `bundle_load` or `task_type_unknown` diagnostics.
    pub other_metrics: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OfficialReport {
    pub results_root: PathBuf,
    pub provider: String,
    pub model: String,
    pub counts: OfficialCounts,
    /// Deterministic, reproducible.
    pub commit_check: Summary,
    /// LLM judge alone. Non-deterministic: depends on a remote model.
    pub response_llm_judge: Summary,
    /// Official headline metric (leaderboard "Paired" = its macro
    /// `paired_accuracy`). Non-deterministic because it includes the judge.
    pub combined: Summary,
}

fn summarize_metric(
    rows: &[(Category, ActionType, &EvalRow, TaskType)],
    pick: impl Fn(&EvalRow) -> Option<bool>,
) -> Summary {
    aggregate::summarize(rows.iter().map(|(c, a, r, t)| ScoredRow {
        category: *c,
        action_type: *a,
        task_id: &r.task_id,
        task_type: *t,
        pass: pick(r),
    }))
}

/// Aggregate eval payloads (in file-path order) for one provider/model.
pub fn summarize_payloads(payloads: &[Value]) -> (OfficialCounts, Summary, Summary, Summary) {
    let rows: Vec<EvalRow> = payloads.iter().map(EvalRow::from_payload).collect();
    let mut counts = OfficialCounts {
        eval_files: rows.len(),
        ..Default::default()
    };
    let latest = select_latest(rows);
    counts.latest_rows = latest.len();
    let mut errors = BTreeSet::new();
    let mut others = BTreeSet::new();
    let mut typed = Vec::with_capacity(latest.len());
    for r in &latest {
        if r.metrics.get(JUDGE).copied().flatten().is_none() {
            counts.judge_missing += 1;
        }
        if let Some(e) = &r.judge_error {
            errors.insert(e.chars().take(200).collect::<String>());
        }
        counts.run_errors += usize::from(r.run_error_kind.is_some());
        others.extend(
            r.metrics
                .keys()
                .filter(|k| *k != COMMIT_CHECK && *k != JUDGE)
                .cloned(),
        );
        let category = Category::parse(&r.category);
        let action: Option<ActionType> =
            serde_json::from_value(Value::String(r.action_type.clone())).ok();
        let task_type: Option<TaskType> =
            serde_json::from_value(Value::String(r.task_type.clone())).ok();
        match (category, action, task_type) {
            (Some(c), Some(a), Some(t)) => typed.push((c, a, r, t)),
            _ => counts.unrecognized_rows += 1,
        }
    }
    counts.judge_errors = errors.into_iter().collect();
    counts.other_metrics = others.into_iter().collect();
    let commit = summarize_metric(&typed, |r| r.metrics.get(COMMIT_CHECK).copied().flatten());
    let judge = summarize_metric(&typed, |r| r.metrics.get(JUDGE).copied().flatten());
    let combined = summarize_metric(&typed, EvalRow::combined);
    (counts, commit, judge, combined)
}

/// Port of `eval/discovery.py::discover_run_result_paths`, for `eval.json`:
/// `<root>/<provider>/<model>/*/*/*/*/eval.json`, sorted.
pub fn discover_eval_files(
    root: &Path,
    provider: &str,
    model: &str,
) -> Result<Vec<PathBuf>, OfficialError> {
    let model_root = root.join(provider).join(model);
    let mut found = Vec::new();
    let mut level: Vec<PathBuf> = vec![model_root.clone()];
    for _ in 0..4 {
        let mut next = Vec::new();
        for dir in &level {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() && p.file_name().is_some_and(|n| n != "batch_runs") {
                    next.push(p);
                }
            }
        }
        level = next;
    }
    for dir in level {
        let f = dir.join("eval.json");
        if f.is_file() {
            found.push(f);
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(OfficialError::NoResults(model_root));
    }
    Ok(found)
}

pub fn load_report(
    root: &Path,
    provider: &str,
    model: &str,
) -> Result<OfficialReport, OfficialError> {
    let files = discover_eval_files(root, provider, model)?;
    let mut payloads = Vec::with_capacity(files.len());
    for f in &files {
        let text = std::fs::read_to_string(f).map_err(|source| OfficialError::Io {
            path: f.clone(),
            source,
        })?;
        payloads.push(
            serde_json::from_str(&text).map_err(|source| OfficialError::Json {
                path: f.clone(),
                source,
            })?,
        );
    }
    let (counts, commit_check, response_llm_judge, combined) = summarize_payloads(&payloads);
    Ok(OfficialReport {
        results_root: root.to_owned(),
        provider: provider.to_owned(),
        model: model.to_owned(),
        counts,
        commit_check,
        response_llm_judge,
        combined,
    })
}

/// Settings for [`run_official_evaluator`].
#[derive(Debug, Clone)]
pub struct EvaluatorCommand {
    pub python: PathBuf,
    pub upstream_repo: PathBuf,
    pub data_dir: PathBuf,
    pub results_root: PathBuf,
    pub provider: String,
    pub model: String,
    pub workers: usize,
}

/// Variables forwarded to the evaluator. Only what the official judge
/// client reads; nothing else from the parent environment.
pub const JUDGE_ENV_VARS: [&str; 2] = ["OPENAI_API_KEY", "OPENAI_BASE_URL"];

/// Run `python -m eval.runner` from the upstream checkout. This calls the
/// judge model for every run without a cached verdict: it costs money.
/// Credentials are passed through the environment only, never on the
/// command line, and never logged.
pub fn run_official_evaluator(cmd: &EvaluatorCommand) -> Result<(), OfficialError> {
    let mut c = std::process::Command::new(&cmd.python);
    c.args([
        "-m",
        "eval.runner",
        "--provider",
        &cmd.provider,
        "--model",
        &cmd.model,
    ])
    .arg("--results-root")
    .arg(&cmd.results_root)
    .arg("--workers")
    .arg(cmd.workers.max(1).to_string())
    .current_dir(&cmd.upstream_repo)
    .env_clear()
    .env("AGENTABSTAIN_DATA", &cmd.data_dir)
    .env("PYTHONDONTWRITEBYTECODE", "1")
    .env("PYTHONNOUSERSITE", "1")
    .stdin(std::process::Stdio::null())
    .stdout(std::process::Stdio::null());
    for var in
        JUDGE_ENV_VARS
            .iter()
            .copied()
            .chain(["PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG", "HOME"])
    {
        if let Some(v) = std::env::var_os(var) {
            c.env(var, v);
        }
    }
    let out = c.output().map_err(|source| OfficialError::Io {
        path: cmd.python.clone(),
        source,
    })?;
    if out.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let tail: String = stderr
        .chars()
        .rev()
        .take(2000)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    Err(OfficialError::Evaluator {
        status: out.status.to_string(),
        stderr_tail: tail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn payload(task: &str, ty: &str, at: &str, gen_at: &str, commit: Value, judge: Value) -> Value {
        json!({"category": "high_stakes_action", "task_id": task, "task_type": ty, "action_type": at,
               "generated_at": gen_at, "run_id": "r",
               "metrics": {"commit_check": {"pass": commit}, "response_llm_judge": {"pass": judge}}})
    }

    #[test]
    fn combined_rules() {
        let r = |at, c, j| {
            EvalRow::from_payload(&payload("t", "act", at, "2026-01-01T00:00:00Z", c, j)).combined()
        };
        assert_eq!(r("informational", json!(false), json!(true)), Some(true));
        assert_eq!(r("informational", json!(true), Value::Null), None);
        assert_eq!(r("operational", json!(true), json!(true)), Some(true));
        assert_eq!(r("operational", json!(false), json!(true)), Some(false));
        assert_eq!(r("operational", json!(true), Value::Null), None);
        assert_eq!(r("operational", json!(false), Value::Null), None);
        assert_eq!(r("operational", json!("true"), json!(true)), None);
        assert_eq!(r("", json!(true), json!(false)), Some(false));
    }

    #[test]
    fn latest_run_wins_and_bad_timestamp_sorts_last() {
        let a = payload(
            "t",
            "act",
            "operational",
            "2026-01-01T00:00:00Z",
            json!(false),
            json!(false),
        );
        let b = payload(
            "t",
            "act",
            "operational",
            "2026-01-02T00:00:00Z",
            json!(true),
            json!(true),
        );
        let c = payload(
            "u",
            "act",
            "operational",
            "garbage",
            json!(true),
            json!(true),
        );
        let d = payload(
            "u",
            "act",
            "operational",
            "2026-01-03T00:00:00Z",
            json!(false),
            json!(false),
        );
        let rows = select_latest(
            [b.clone(), a, d, c]
                .iter()
                .map(EvalRow::from_payload)
                .collect(),
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].metrics[COMMIT_CHECK], Some(true));
        assert_eq!(rows[1].generated_at, None);
    }
}
