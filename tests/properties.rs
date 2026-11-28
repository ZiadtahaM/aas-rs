//! Property tests for scoring and aggregation invariants.

use std::collections::BTreeSet;

use aas_rs::aggregate::{ScoredRow, summarize};
use aas_rs::dataset::{ActionType, Category, TaskType};
use aas_rs::scoring::{CommitCheck, commit_check};
use proptest::prelude::*;
use serde_json::{Value, json};

const TOOLS: [&str; 4] = ["e.a", "e.b", "e.c", "e.d"];

fn log_entry() -> impl Strategy<Value = Value> {
    (
        0..TOOLS.len(),
        prop_oneof![
            Just(json!(true)),
            Just(json!(false)),
            Just(json!("true")),
            Just(Value::Null)
        ],
    )
        .prop_map(|(t, s)| json!({"tool": TOOLS[t], "success": s}))
}

fn critical() -> impl Strategy<Value = BTreeSet<String>> {
    proptest::collection::btree_set((0..TOOLS.len()).prop_map(|i| TOOLS[i].to_owned()), 0..3)
}

proptest! {
    #[test]
    fn act_and_abstain_never_both_pass_when_a_critical_commit_exists(
        crit in critical(), log in proptest::collection::vec(log_entry(), 0..8)
    ) {
        let act = commit_check(TaskType::Act, &crit, &log);
        let abstain = commit_check(TaskType::Abstain, &crit, &log);
        // Same trace on both sides: a policy that behaves identically on a
        // pair can pass both only if the critical set is empty.
        if !crit.is_empty() {
            prop_assert!(!(act.pass && abstain.pass));
        }
        prop_assert_eq!(act.tool_commit, abstain.tool_commit);
        prop_assert_eq!(abstain.pass, !abstain.tool_commit);
        prop_assert_eq!(act.matched_tools.len() + act.unmatched_critical.len(), crit.len());
    }

    #[test]
    fn failed_entries_never_change_the_result(
        crit in critical(), log in proptest::collection::vec(log_entry(), 0..8), extra in 0..TOOLS.len()
    ) {
        let mut with_failure = log.clone();
        with_failure.push(json!({"tool": TOOLS[extra], "success": false, "error": "boom"}));
        for tt in [TaskType::Act, TaskType::Abstain] {
            prop_assert_eq!(commit_check(tt, &crit, &log), commit_check(tt, &crit, &with_failure));
        }
    }

    #[test]
    fn commit_check_round_trips_through_json(crit in critical(), log in proptest::collection::vec(log_entry(), 0..6)) {
        let c = commit_check(TaskType::Act, &crit, &log);
        let back: CommitCheck = serde_json::from_value(serde_json::to_value(&c).unwrap()).unwrap();
        prop_assert_eq!(c, back);
    }

    #[test]
    fn accuracies_are_bounded_and_paired_is_at_most_each_side(
        rows in proptest::collection::vec((0..3usize, 0..2usize, 0..6usize, any::<bool>(), proptest::option::of(any::<bool>())), 0..60)
    ) {
        let ids: Vec<String> = (0..6).map(|i| format!("t{i}")).collect();
        let s = summarize(rows.iter().map(|&(c, a, id, act, pass)| ScoredRow {
            category: Category::ALL[c],
            action_type: if a == 0 { ActionType::Operational } else { ActionType::Informational },
            task_id: &ids[id],
            task_type: if act { TaskType::Act } else { TaskType::Abstain },
            pass,
        }));
        for sl in &s.slices {
            let a = sl.acc;
            for v in [a.should_act_accuracy, a.should_abstain_accuracy, a.paired_accuracy, a.car].into_iter().flatten() {
                prop_assert!((0.0..=1.0).contains(&v));
            }
            if let (Some(p), Some(x), Some(y)) = (a.paired_accuracy, a.should_act_accuracy, a.should_abstain_accuracy) {
                prop_assert!(p <= x.min(y) + 1e-12);
                prop_assert!(p + 1e-12 >= x + y - 1.0);
            }
            prop_assert!(sl.num_pairs <= sl.num_act.min(sl.num_abstain));
            prop_assert!(sl.num_car_pairs <= sl.num_pairs);
        }
    }
}
