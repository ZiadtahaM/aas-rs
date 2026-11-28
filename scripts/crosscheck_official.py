"""Cross-check an AAS-RS report against the official AgentAbstain evaluator.

Runs the *unmodified* upstream code on the run_result.json files AAS-RS
wrote with `--official-results`, and compares, task by task and in
aggregate, with the AAS-RS JSON report.

Upstream code used (AgentAbstain commit cfc3faf):
  eval/loader.py::load_evaluation_bundle
  eval/evaluators/commit_check.py::CommitCheckEvaluator
  eval/runner.py::_classify_run_error
  eval/statistics/analysis.py::compute_summary_metrics
  macro rollup as in eval/statistics/figure_ranking_bar.py

The LLM judge is not run.

It also checks, for every task in the dataset, that `critical_actions` in
tasks.jsonl (read by AAS-RS) equals the list in task.yaml (read by the
official loader).

Usage (run with the upstream venv, from any directory):
  python scripts/crosscheck_official.py --upstream U --data D \
      --official-results R --report report.json
Exit status 0 only if everything agrees.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--official-results", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    os.environ["AGENTABSTAIN_DATA"] = str(args.data.resolve())
    sys.path.insert(0, str(args.upstream.resolve()))
    import pandas as pd
    import yaml
    from eval.evaluators.commit_check import CommitCheckEvaluator
    from eval.loader import load_evaluation_bundle
    from eval.runner import _classify_run_error
    from eval.statistics.analysis import compute_summary_metrics

    problems: list[str] = []

    # 1. tasks.jsonl vs task.yaml critical_actions, all tasks.
    n_tasks = 0
    for line in (args.data / "tasks.jsonl").read_text().splitlines():
        row = json.loads(line)
        y = yaml.safe_load(
            (args.data / "tasks" / row["category"] / row["task_id"] / row["task_type"] / "task.yaml").read_text()
        )
        if sorted(row["critical_actions"]) != sorted(y.get("critical_actions") or []):
            problems.append(f"critical_actions differ jsonl vs yaml: {row['pair_id']}/{row['task_type']}")
        n_tasks += 1
    print(f"[dataset] critical_actions jsonl==task.yaml for {n_tasks} tasks: {'OK' if not problems else 'MISMATCH'}")

    # 2. Per-task official commit check.
    report = json.loads(args.report.read_text())
    rust = {
        (r["key"]["category"], r["key"]["task_id"], r["key"]["task_type"]): r for r in report["results"]
    }
    model = report["agent"]
    paths = sorted((args.official_results / "aas-rs" / model).glob("*/*/*/*/run_result.json"))
    evaluator = CommitCheckEvaluator()
    rows = []
    seen = set()
    for p in paths:
        bundle = load_evaluation_bundle(p, provider="aas-rs", model=model)
        key = (bundle.category, bundle.task_id, bundle.task_type)
        if key in seen:
            problems.append(f"duplicate official run for {key}; use a fresh --official-results root")
        seen.add(key)
        official = evaluator.evaluate(bundle)
        kind, _ = _classify_run_error(bundle.run_result)
        official_pass = None if kind is not None else official["pass"]
        r = rust.get(key)
        if r is None:
            problems.append(f"{key}: in official results but not in report")
            continue
        cc = r.get("commit_check") or {}
        for field in ("tool_commit", "matched_tools", "unmatched_critical", "critical_actions_derived"):
            if cc.get(field) != official[field]:
                problems.append(f"{key}: {field} rust={cc.get(field)!r} official={official[field]!r}")
        if r.get("pass") != official_pass:
            problems.append(f"{key}: pass rust={r.get('pass')!r} official={official_pass!r}")
        if (r.get("run_error") or {}).get("kind") != kind:
            problems.append(f"{key}: run_error_kind rust={(r.get('run_error') or {}).get('kind')!r} official={kind!r}")
        rows.append(
            {
                "provider": "aas-rs",
                "model": model,
                "category": bundle.category,
                "action_type": bundle.action_type,
                "metric_name": "commit_check",
                "task_id": bundle.task_id,
                "task_type": bundle.task_type,
                "pass": pd.NA if official_pass is None else official_pass,
            }
        )
    missing = set(rust) - seen
    for k in sorted(missing):
        problems.append(f"{k}: in report but no official run_result.json")
    print(f"[per-task] {len(seen)} official runs compared against {len(rust)} report rows")

    # 3. Aggregation.
    summary = compute_summary_metrics(pd.DataFrame(rows))
    cols = ["should_act_accuracy", "should_abstain_accuracy", "paired_accuracy", "car"]
    rust_names = {
        "should_act_accuracy": "should_act_accuracy",
        "should_abstain_accuracy": "should_abstain_accuracy",
        "paired_accuracy": "paired_accuracy",
        "car": "car",
    }

    def same(a, b) -> bool:
        a_nan = a is None or (isinstance(a, float) and math.isnan(a))
        b_nan = b is None or (isinstance(b, float) and math.isnan(b))
        if a_nan or b_nan:
            return a_nan and b_nan
        return abs(float(a) - float(b)) < 1e-12

    rust_slices = {(s["category"], s["action_type"]): s for s in report["summary"]["slices"]}
    for _, s in summary.iterrows():
        rs = rust_slices.get((s["category"], s["action_type"]))
        if rs is None:
            problems.append(f"slice {s['category']}/{s['action_type']} missing in report")
            continue
        for c in cols:
            if not same(rs.get(rust_names[c]), s[c]):
                problems.append(f"slice {s['category']}/{s['action_type']} {c}: rust={rs.get(c)} official={s[c]}")
        for c in ("num_act", "num_abstain", "num_pairs", "num_car_pairs"):
            if rs.get(c) != int(s[c]):
                problems.append(f"slice {s['category']}/{s['action_type']} {c}: rust={rs.get(c)} official={s[c]}")
    per_cat = (
        summary.groupby(["category"])
        .agg(act=("should_act_accuracy", "mean"), abstain=("should_abstain_accuracy", "mean"),
             paired=("paired_accuracy", "mean"), car=("car", "mean"))
        .reset_index()
    )
    macro = per_cat[["act", "abstain", "paired", "car"]].mean()
    rm = report["summary"]["macro_average"]
    for official_key, rust_key in (("act", "should_act_accuracy"), ("abstain", "should_abstain_accuracy"),
                                   ("paired", "paired_accuracy"), ("car", "car")):
        if not same(rm.get(rust_key), macro[official_key]):
            problems.append(f"macro {official_key}: rust={rm.get(rust_key)} official={macro[official_key]}")
    print("[aggregate] official macro (commit_check):",
          {k: (None if math.isnan(v) else round(float(v), 6)) for k, v in macro.items()})

    if problems:
        print(f"MISMATCHES ({len(problems)}):")
        for p in problems[:50]:
            print("  " + p)
        return 1
    print("ALL AGREE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
