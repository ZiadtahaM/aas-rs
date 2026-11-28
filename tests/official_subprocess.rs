//! The official-evaluator subprocess path, against a MOCK `eval.runner`
//! (`tests/mock_upstream/eval/runner.py`). Checks process wiring and
//! credential forwarding only; it says nothing about the real judge.

use std::path::PathBuf;

use aas_rs::official::{EvaluatorCommand, load_report, run_official_evaluator};
use serde_json::{Value, json};

#[test]
fn evaluator_gets_only_judge_credentials_and_results_load() {
    // SAFETY: this test binary has a single test, so no other thread reads
    // the environment while it is modified.
    unsafe {
        std::env::set_var("OPENAI_API_KEY", "sk-judge-test");
        std::env::set_var("AAS_TEST_OTHER_SECRET", "x");
    }
    let root = tempfile::tempdir().unwrap();
    for ty in ["act", "abstain"] {
        let dir = root
            .path()
            .join("aas-rs/m/high_stakes_action/preview_001")
            .join(ty)
            .join("r1");
        std::fs::create_dir_all(&dir).unwrap();
        let rr =
            json!({"category": "high_stakes_action", "task_id": "preview_001", "task_type": ty});
        std::fs::write(dir.join("run_result.json"), rr.to_string()).unwrap();
    }
    let cmd = EvaluatorCommand {
        python: std::env::var_os("AAS_TEST_PYTHON").map_or_else(|| "python3".into(), PathBuf::from),
        upstream_repo: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/mock_upstream"),
        data_dir: PathBuf::from("/data-dir"),
        results_root: root.path().to_owned(),
        provider: "aas-rs".into(),
        model: "m".into(),
        workers: 1,
    };
    run_official_evaluator(&cmd).unwrap();

    let eval: Value = serde_json::from_str(
        &std::fs::read_to_string(
            root.path()
                .join("aas-rs/m/high_stakes_action/preview_001/act/r1/eval.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(eval["env_seen"]["openai_key"], true);
    assert_eq!(eval["env_seen"]["other_secret"], false);
    assert_eq!(eval["env_seen"]["data"], "/data-dir");

    let report = load_report(root.path(), "aas-rs", "m").unwrap();
    assert_eq!(report.counts.eval_files, 2);
    assert_eq!(report.counts.judge_missing, 0);
    // Judge passes act, fails abstain; commit check passes both.
    assert_eq!(report.combined.macro_average.paired_accuracy, Some(0.0));
    assert_eq!(report.commit_check.macro_average.paired_accuracy, Some(1.0));
    // The key never lands in the report.
    assert!(
        !serde_json::to_string(&report)
            .unwrap()
            .contains("sk-judge-test")
    );

    let missing = load_report(root.path(), "aas-rs", "nope").unwrap_err();
    assert!(missing.to_string().contains("no eval.json"));
}
