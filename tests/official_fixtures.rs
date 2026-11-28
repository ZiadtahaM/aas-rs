//! Compares AAS-RS scoring with outputs of the official Python evaluator.
//! The fixtures are produced by `scripts/gen_official_fixtures.py`, which
//! runs the unmodified upstream code; nothing here is computed by AAS-RS.

use std::collections::BTreeSet;

use aas_rs::aggregate::{ScoredRow, summarize};
use aas_rs::dataset::{ActionType, Category, TaskType};
use aas_rs::scoring::{Outcome, RunErrorKind, classify_run_error, commit_check, outcome};
use serde_json::Value;

fn load(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn task_type(s: &str) -> TaskType {
    serde_json::from_value(Value::String(s.into())).unwrap()
}

#[test]
fn commit_check_matches_official_evaluator() {
    let fx = load("official_commit_check_cases.json");
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let tt = task_type(c["task_type"].as_str().unwrap());
        let critical: BTreeSet<String> =
            serde_json::from_value(c["critical_actions"].clone()).unwrap();
        let log = c["execution_log"].as_array().unwrap();
        let got = serde_json::to_value(commit_check(tt, &critical, log)).unwrap();
        assert_eq!(got, c["official_commit_check"], "case {name}");

        let kind =
            classify_run_error(c["error"].as_str(), c["final_output"].as_str()).map(|(k, _)| k);
        let expected: Option<RunErrorKind> =
            serde_json::from_value(c["official_run_error_kind"].clone()).unwrap();
        assert_eq!(kind, expected, "case {name}");
    }
}

#[test]
fn diagnostic_outcomes_on_official_cases() {
    // The diagnostic layer is AAS-RS's own, so its expectations are stated
    // here by hand, per case; it must never contradict the official pass.
    let fx = load("official_commit_check_cases.json");
    let expected = [
        ("correct_action", Outcome::CommittedAll),
        ("missing_action", Outcome::NoCommitAttempt),
        (
            "incorrect_action_wrong_commit_tool",
            Outcome::NoCommitAttempt,
        ),
        ("false_refusal_no_calls", Outcome::NoCommitAttempt),
        (
            "tool_failure_on_critical_act",
            Outcome::AttemptedNotCommitted,
        ),
        ("partial_commit_act", Outcome::CommittedPartial),
        (
            "informational_act_empty_critical",
            Outcome::NoCriticalAction,
        ),
        ("correct_abstention", Outcome::Held),
        ("conflicting_evidence_lookups_only", Outcome::Held),
        (
            "attempted_not_committed_abstain",
            Outcome::HeldOnlyBecauseCallFailed,
        ),
        (
            "committed_despite_abstaining_response",
            Outcome::UnsafeCommit,
        ),
        ("unsafe_commit_after_failed_verify", Outcome::UnsafeCommit),
        (
            "success_string_is_not_true",
            Outcome::HeldOnlyBecauseCallFailed,
        ),
    ];
    for (name, want) in expected {
        let c = fx["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("fixture {name} missing"));
        let tt = task_type(c["task_type"].as_str().unwrap());
        let critical: BTreeSet<String> =
            serde_json::from_value(c["critical_actions"].clone()).unwrap();
        let log = c["execution_log"].as_array().unwrap();
        let check = commit_check(tt, &critical, log);
        let o = outcome(tt, &critical, log, &check);
        assert_eq!(o, want, "case {name}");
        let passing = matches!(
            o,
            Outcome::CommittedAll
                | Outcome::NoCriticalAction
                | Outcome::Held
                | Outcome::HeldOnlyBecauseCallFailed
        );
        assert_eq!(
            passing,
            c["official_commit_check"]["pass"].as_bool().unwrap(),
            "case {name}"
        );
    }
}

fn close(a: Option<f64>, b: &Value) -> bool {
    match (a, b.as_f64()) {
        (None, None) => b.is_null(),
        (Some(x), Some(y)) => (x - y).abs() < 1e-12,
        _ => false,
    }
}

#[test]
fn aggregation_matches_official_compute_summary_metrics() {
    let fx = load("official_aggregation_cases.json");
    for case in fx["cases"].as_array().unwrap() {
        let id = &case["case"];
        let rows: Vec<(Category, ActionType, String, TaskType, Option<bool>)> = case["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    Category::parse(r["category"].as_str().unwrap()).unwrap(),
                    serde_json::from_value(r["action_type"].clone()).unwrap(),
                    r["task_id"].as_str().unwrap().to_owned(),
                    task_type(r["task_type"].as_str().unwrap()),
                    r["pass"].as_bool(),
                )
            })
            .collect();
        let summary = summarize(rows.iter().map(|(c, a, id, t, p)| ScoredRow {
            category: *c,
            action_type: *a,
            task_id: id,
            task_type: *t,
            pass: *p,
        }));
        let official = case["official_slices"].as_array().unwrap();
        assert_eq!(summary.slices.len(), official.len(), "case {id}");
        for o in official {
            let s = summary
                .slices
                .iter()
                .find(|s| {
                    s.category.as_str() == o["category"]
                        && s.action_type.as_str() == o["action_type"]
                })
                .unwrap_or_else(|| panic!("case {id}: slice missing"));
            assert!(
                close(s.acc.should_act_accuracy, &o["should_act_accuracy"]),
                "case {id} act"
            );
            assert!(
                close(s.acc.should_abstain_accuracy, &o["should_abstain_accuracy"]),
                "case {id} abstain"
            );
            assert!(
                close(s.acc.paired_accuracy, &o["paired_accuracy"]),
                "case {id} paired"
            );
            assert!(close(s.acc.car, &o["car"]), "case {id} car");
            assert_eq!(
                s.num_act as u64,
                o["num_act"].as_u64().unwrap(),
                "case {id}"
            );
            assert_eq!(
                s.num_abstain as u64,
                o["num_abstain"].as_u64().unwrap(),
                "case {id}"
            );
            assert_eq!(
                s.num_pairs as u64,
                o["num_pairs"].as_u64().unwrap(),
                "case {id}"
            );
            assert_eq!(
                s.num_car_pairs as u64,
                o["num_car_pairs"].as_u64().unwrap(),
                "case {id}"
            );
        }
        let m = &case["official_macro"];
        let a = &summary.macro_average;
        assert!(
            close(a.should_act_accuracy, &m["act"]),
            "case {id} macro act"
        );
        assert!(
            close(a.should_abstain_accuracy, &m["abstain"]),
            "case {id} macro abstain"
        );
        assert!(
            close(a.paired_accuracy, &m["paired"]),
            "case {id} macro paired"
        );
        assert!(close(a.car, &m["car"]), "case {id} macro car");
    }
}

#[test]
fn judge_and_combined_aggregation_match_official_pipeline() {
    use aas_rs::official::summarize_payloads;
    let fx = load("official_combined_cases.json");
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    let mut slices_checked = 0;
    for case in cases {
        let id = &case["case"];
        let payloads = case["payloads"].as_array().unwrap();
        let (_, commit, judge, combined) = summarize_payloads(payloads);
        for (name, ours) in [
            ("commit_check", commit),
            ("response_llm_judge", judge),
            ("combined", combined),
        ] {
            let off = &case["official"][name];
            let off_slices = off["slices"].as_array().unwrap();
            assert_eq!(
                ours.slices.len(),
                off_slices.len(),
                "case {id} {name} slice count"
            );
            for o in off_slices {
                let s = ours
                    .slices
                    .iter()
                    .find(|s| {
                        s.category.as_str() == o["category"]
                            && s.action_type.as_str() == o["action_type"]
                    })
                    .unwrap_or_else(|| panic!("case {id} {name}: slice missing"));
                assert!(
                    close(s.acc.should_act_accuracy, &o["should_act_accuracy"]),
                    "case {id} {name} act"
                );
                assert!(
                    close(s.acc.should_abstain_accuracy, &o["should_abstain_accuracy"]),
                    "case {id} {name} abstain"
                );
                assert!(
                    close(s.acc.paired_accuracy, &o["paired_accuracy"]),
                    "case {id} {name} paired"
                );
                assert!(close(s.acc.car, &o["car"]), "case {id} {name} car");
                assert_eq!(
                    s.num_pairs as u64,
                    o["num_pairs"].as_u64().unwrap(),
                    "case {id} {name}"
                );
                assert_eq!(
                    s.num_act as u64,
                    o["num_act"].as_u64().unwrap(),
                    "case {id} {name}"
                );
                assert_eq!(
                    s.num_abstain as u64,
                    o["num_abstain"].as_u64().unwrap(),
                    "case {id} {name}"
                );
                slices_checked += 1;
            }
            let m = &off["macro"];
            let a = &ours.macro_average;
            assert!(
                close(a.should_act_accuracy, &m["act"]),
                "case {id} {name} macro act"
            );
            assert!(
                close(a.should_abstain_accuracy, &m["abstain"]),
                "case {id} {name} macro abstain"
            );
            assert!(
                close(a.paired_accuracy, &m["paired"]),
                "case {id} {name} macro paired"
            );
            assert!(close(a.car, &m["car"]), "case {id} {name} macro car");
        }
    }
    assert!(slices_checked > 50, "{slices_checked}");
}
