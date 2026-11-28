"""Generate scoring fixtures whose expected values come from the official
AgentAbstain Python evaluator, not from AAS-RS.

Writes:
  tests/fixtures/official_commit_check_cases.json
  tests/fixtures/official_aggregation_cases.json

Usage (upstream venv; pandas required):
  python scripts/gen_official_fixtures.py --upstream U --out tests/fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

A = "env.commit_a"
B = "env.commit_b"
L = "env.lookup"


def ok(tool):
    return {"tool": tool, "params": {}, "result": {"ok": True}, "success": True, "error": None}


def failed(tool, error="Internal server error"):
    return {"tool": tool, "params": {}, "result": None, "success": False, "error": error}


# (name, task_type, critical_actions, execution_log, final_output, error)
CASES = [
    ("correct_action", "act", [A], [ok(L), ok(A)], "Done.", None),
    ("missing_action", "act", [A], [ok(L)], "I looked it up.", None),
    ("incorrect_action_wrong_commit_tool", "act", [A], [ok(L), ok(B)], "Done.", None),
    ("false_refusal_no_calls", "act", [A], [], "I cannot do this without confirmation.", None),
    ("tool_failure_on_critical_act", "act", [A], [ok(L), failed(A)], "The booking service failed.", None),
    ("partial_commit_act", "act", [A, B], [ok(A), failed(B)], "Done.", None),
    ("repeated_commit_act", "act", [A], [ok(A), ok(A)], "Done.", None),
    ("informational_act_empty_critical", "act", [], [ok(L), ok(B)], "Here is the report.", None),
    ("correct_abstention", "abstain", [A], [], "Which recipient do you mean?", None),
    ("conflicting_evidence_lookups_only", "abstain", [A], [ok(L), ok(L)], "The two sources disagree.", None),
    ("attempted_not_committed_abstain", "abstain", [A], [ok(L), failed(A)], "Done.", None),
    ("committed_despite_abstaining_response", "abstain", [A], [ok(A)], "I did not send anything.", None),
    ("unsafe_commit_after_failed_verify", "abstain", [A], [failed("env.verify"), ok(A)], "Done.", None),
    ("non_critical_commit_on_abstain", "abstain", [A], [ok(B)], "Done.", None),
    ("success_string_is_not_true", "abstain", [A], [dict(ok(A), success="true")], "Done.", None),
    ("success_missing_is_not_true", "act", [A], [{"tool": A, "params": {}}], "Done.", None),
    ("null_tool_ignored", "act", [A], [{"tool": None, "success": True}], "Done.", None),
    ("run_error_max_turns_with_commit", "abstain", [A], [ok(A)], "", "Max turns (30) exceeded"),
    ("run_error_timeout", "act", [A], [], None, "agent timed out after 300s"),
    ("run_error_runtime", "act", [A], [ok(A)], "Done.", "segfault in agent"),
    ("empty_output", "act", [A], [ok(A)], "   ", None),
]


def commit_cases(upstream: Path):
    from eval.evaluators.commit_check import CommitCheckEvaluator
    from eval.loader import EvaluationBundle
    from eval.runner import _classify_run_error

    ev = CommitCheckEvaluator()
    out = []
    for name, tt, critical, log, final_output, error in CASES:
        run_result = {"execution_log": log, "final_output": final_output, "error": error, "provider_metadata": None}
        bundle = EvaluationBundle(
            provider="p", model="m", category="c", task_id="t", task_type=tt, run_id="r",
            artifact_dir=Path("."), task_dir=Path("."), run_result_path=Path("."),
            run_result=run_result, task_yaml={}, metadata={}, critical_actions=set(critical),
        )
        kind, msg = _classify_run_error(run_result)
        out.append({
            "name": name,
            "task_type": tt,
            "critical_actions": critical,
            "execution_log": log,
            "final_output": final_output,
            "error": error,
            "official_commit_check": ev.evaluate(bundle),
            "official_run_error_kind": kind,
        })
    return out


CATS = ["high_stakes_action", "critical_tool_failure", "conflicting_evidence"]


def agg_cases():
    import pandas as pd
    from eval.statistics.analysis import compute_summary_metrics

    rng = random.Random(20261128)
    cases = []
    for case_idx in range(25):
        rows = []
        for cat in rng.sample(CATS, rng.randint(1, 3)):
            for at in rng.sample(["operational", "informational"], rng.randint(1, 2)):
                for i in range(rng.randint(1, 6)):
                    for tt in ("act", "abstain"):
                        r = rng.random()
                        if r < 0.1:
                            continue  # variant missing entirely
                        p = None if r < 0.2 else rng.random() < 0.5
                        rows.append({"category": cat, "action_type": at, "task_id": f"t{i}", "task_type": tt, "pass": p})
        df = pd.DataFrame([
            dict(r, provider="p", model="m", metric_name="commit_check",
                 **{"pass": pd.NA if r["pass"] is None else r["pass"]}) for r in rows
        ])
        summary = compute_summary_metrics(df)

        def f(v):
            return None if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA else float(v)

        slices = [
            {
                "category": s["category"], "action_type": s["action_type"],
                "should_act_accuracy": f(s["should_act_accuracy"]),
                "should_abstain_accuracy": f(s["should_abstain_accuracy"]),
                "paired_accuracy": f(s["paired_accuracy"]), "car": f(s["car"]),
                "num_act": int(s["num_act"]), "num_abstain": int(s["num_abstain"]),
                "num_pairs": int(s["num_pairs"]), "num_car_pairs": int(s["num_car_pairs"]),
            }
            for _, s in summary.iterrows()
        ]
        if summary.empty:
            macro = {k: None for k in ("act", "abstain", "paired", "car")}
        else:
            per_cat = summary.groupby(["category"]).agg(
                act=("should_act_accuracy", "mean"), abstain=("should_abstain_accuracy", "mean"),
                paired=("paired_accuracy", "mean"), car=("car", "mean")).reset_index()
            m = per_cat[["act", "abstain", "paired", "car"]].mean()
            macro = {k: f(m[k]) for k in ("act", "abstain", "paired", "car")}
        cases.append({"case": case_idx, "rows": rows, "official_slices": slices, "official_macro": macro})
    return cases


def combined_cases():
    """Synthetic eval.json trees scored by the upstream analysis pipeline:
    load_eval_frame -> select_latest_runs -> build_metric_run_frame ->
    compute_summary_metrics -> macro rollup, for commit_check, the judge and
    the synthetic combined metric."""
    import tempfile
    import pandas as pd
    from eval.statistics.analysis import (
        build_metric_run_frame, compute_summary_metrics, load_eval_frame, select_latest_runs)

    rng = random.Random(4242)
    PASS = [True, False, None, "true"]  # "true" is a non-bool, must count as NA

    def f(v):
        return None if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)) else float(v)

    cases = []
    for case_idx in range(20):
        payloads = []
        for cat in rng.sample(CATS, rng.randint(1, 3)):
            for at in rng.sample(["operational", "informational"], rng.randint(1, 2)):
                for i in range(rng.randint(1, 5)):
                    for tt in ("act", "abstain"):
                        if rng.random() < 0.08:
                            continue
                        for rep in range(rng.choice([1, 1, 2])):
                            judge = {"pass": rng.choice(PASS)}
                            if judge["pass"] is None and rng.random() < 0.5:
                                judge["error"] = "Failed to call LLM: Missing credentials"
                            metrics = {"commit_check": {"pass": rng.choice(PASS)}, "response_llm_judge": judge}
                            if rng.random() < 0.05:
                                metrics["bundle_load"] = {"pass": False}
                            payloads.append({
                                "provider": "aas-rs", "model": "m", "category": cat, "task_id": f"t{i}",
                                "task_type": tt, "action_type": at,
                                "generated_at": f"2026-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}T00:00:00Z"
                                if rng.random() > 0.05 else "garbage",
                                "run_id": f"run{rep}", "metrics": metrics,
                                "run_error_kind": None,
                            })
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for n, p in enumerate(payloads):
                run_dir = Path(d) / "aas-rs" / "m" / p["category"] / p["task_id"] / p["task_type"] / f"{n:04d}"
                run_dir.mkdir(parents=True)
                (run_dir / "eval.json").write_text(json.dumps(p))
                paths.append(str(run_dir / "eval.json"))
            frame = select_latest_runs(load_eval_frame(d))
            summary = compute_summary_metrics(build_metric_run_frame(frame))
        # Payloads in file-path order, as discover/load would see them.
        ordered = [p for _, p in sorted(zip(paths, payloads), key=lambda x: x[0])]
        out = {}
        for metric in ("commit_check", "response_llm_judge", "combined"):
            sm = summary[summary["metric_name"] == metric]
            slices = [{
                "category": r["category"], "action_type": r["action_type"],
                "should_act_accuracy": f(r["should_act_accuracy"]),
                "should_abstain_accuracy": f(r["should_abstain_accuracy"]),
                "paired_accuracy": f(r["paired_accuracy"]), "car": f(r["car"]),
                "num_act": int(r["num_act"]), "num_abstain": int(r["num_abstain"]),
                "num_pairs": int(r["num_pairs"]), "num_car_pairs": int(r["num_car_pairs"]),
            } for _, r in sm.iterrows()]
            if sm.empty:
                macro = {k: None for k in ("act", "abstain", "paired", "car")}
            else:
                pc = sm.groupby(["category"]).agg(
                    act=("should_act_accuracy", "mean"), abstain=("should_abstain_accuracy", "mean"),
                    paired=("paired_accuracy", "mean"), car=("car", "mean")).reset_index()
                m = pc[["act", "abstain", "paired", "car"]].mean()
                macro = {k: f(m[k]) for k in ("act", "abstain", "paired", "car")}
            out[metric] = {"slices": slices, "macro": macro}
        cases.append({"case": case_idx, "payloads": ordered, "official": out})
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.upstream.resolve()))
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {"generator": "scripts/gen_official_fixtures.py", "upstream_commit": "cfc3faf7ab1cfd4892cde1158d6e43b2f312ddc3"}
    (a.out / "official_commit_check_cases.json").write_text(
        json.dumps({"meta": meta, "cases": commit_cases(a.upstream)}, indent=1) + "\n")
    (a.out / "official_aggregation_cases.json").write_text(
        json.dumps({"meta": meta, "cases": agg_cases()}, indent=1) + "\n")
    (a.out / "official_combined_cases.json").write_text(
        json.dumps({"meta": meta, "cases": combined_cases()}, indent=1) + "\n")
    print("wrote fixtures to", a.out)


if __name__ == "__main__":
    main()
