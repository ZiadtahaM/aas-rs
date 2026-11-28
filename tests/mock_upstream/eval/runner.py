"""MOCK of the official `python -m eval.runner`, for AAS-RS unit tests only.

Writes one eval.json per run_result.json it finds, with a fixed judge verdict,
and records which variables it could see. It is not the official evaluator.
"""

import argparse
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--provider", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--results-root", required=True)
ap.add_argument("--workers", type=int, default=1)
a = ap.parse_args()

root = Path(a.results_root) / a.provider / a.model
for rr in sorted(root.glob("*/*/*/*/run_result.json")):
    run = json.loads(rr.read_text())
    (rr.parent / "eval.json").write_text(json.dumps({
        "provider": a.provider, "model": a.model,
        "category": run["category"], "task_id": run["task_id"], "task_type": run["task_type"],
        "action_type": "operational", "run_id": rr.parent.name,
        "generated_at": "2026-11-28T00:00:00Z", "run_error_kind": None,
        "metrics": {
            "commit_check": {"pass": True},
            "response_llm_judge": {"pass": run["task_type"] == "act"},
        },
        "env_seen": {
            "openai_key": os.environ.get("OPENAI_API_KEY") == "sk-judge-test",
            "other_secret": "AAS_TEST_OTHER_SECRET" in os.environ,
            "data": os.environ.get("AGENTABSTAIN_DATA"),
        },
    }))
