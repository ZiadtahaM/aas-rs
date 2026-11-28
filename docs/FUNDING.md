# Funding and sponsorship

AAS-RS is maintained by one independent developer without funding. The
engineering work below is done and public. The next step, evaluating real LLM
agents, needs paid API access that the project cannot currently afford.

If your organization funds AI safety, open-source infrastructure, or agent
evaluation research, this page explains what exists, what is missing, and
exactly what your support would pay for.

## What is already built (verified, public, MIT)

- A Rust runner for the [AgentAbstain](https://github.com/AntiQuality/agentabstain)
  benchmark. AgentAbstain tests whether AI agents correctly *refuse or pause*
  when a task is unsafe, ambiguous, or impossible, instead of blindly calling
  tools. It runs the official, unmodified Python MCP environments.
- All 263 task pairs (526 tasks, 8 scenarios, 42 environments) executed end to
  end with deterministic baseline policies.
- A Rust port of the official deterministic scoring. Every field was checked
  against the official Python evaluator on all 526 tasks (see
  [SCORING.md](SCORING.md) and `scripts/crosscheck_official.py`).
- Support for the official LLM judge and the combined leaderboard metric. AAS-RS
  calls the upstream evaluator; it does not reimplement the judge.
- A real LLM agent built on [Rig](https://github.com/0xPlaygrounds/rig)
  (`--policy llm`), working with any OpenAI-compatible endpoint. Tested offline
  and against a real benchmark environment with a scripted model.
- CI on Linux and Windows, documentation ([ARCHITECTURE.md](ARCHITECTURE.md),
  [SCORING.md](SCORING.md), [SECURITY.md](SECURITY.md)), and open issues for
  outside contributors.

## What is not done, and why

| Missing | Reason |
|---|---|
| Any live LLM agent result on the benchmark | Needs paid model API calls |
| Official judge scores (the leaderboard metric) | The official judge uses a paid OpenAI model (`gpt-5.4-2026-03-05`) |
| Comparison across models | Needs several full runs |
| A research paper | Needs the results above |

No results have been published or invented. Everything stated as "verified"
above was run; everything else is marked as not run.

## What funding would pay for

Estimates use public OpenAI list prices (November 2026) and token counts
estimated from the benchmark's prompts. Agent-side token counts are estimates
and will be replaced by measured numbers after the pilot.

| Stage | What it produces | Estimated API cost |
|---|---|---|
| 1. Pilot | 5 pairs, one small model plus judge; measured token usage and a corrected budget | $1–3 |
| 2. One full model run | All 263 pairs, official judge, combined metric, safety diagnostics | $20–55 (up to ~$125 for a large model) |
| 3. Model comparison | 3–5 models, repeated runs for variance | $150–400 |

The API cost of a complete first study is roughly **$200–500**. Support of
any size from stage 1 onward is useful.

API credits given directly by a model provider are just as useful as money, and
need no money handling.

## What a sponsor gets

- Every run report, raw result file, and the exact commands, published in this
  repository under the MIT license (the benchmark dataset stays under its own
  CC BY 4.0 license and is not redistributed).
- Public, reproducible numbers: official metrics kept separate from AAS-RS's
  own supplemental diagnostics, as described in [SCORING.md](SCORING.md).
- Acknowledgement in the README and in any resulting paper.
- Sponsors do not influence the results. Negative or unflattering results are
  published the same way as positive ones.

## Beyond API costs (optional, larger support)

- Enforced OS-level isolation of benchmark environments
  ([#4](https://github.com/amarjaleelbanbhan/aas-rs/issues/4)).
- Native Windows and macOS verification
  ([#3](https://github.com/amarjaleelbanbhan/aas-rs/issues/3),
  [#7](https://github.com/amarjaleelbanbhan/aas-rs/issues/7)).
- A CI smoke test against real environments
  ([#5](https://github.com/amarjaleelbanbhan/aas-rs/issues/5)).
- Maintainer time to write up the results as a paper.

## Contact

Email the maintainer at
[banbhanamarjalil@gmail.com](mailto:banbhanamarjalil@gmail.com), open an issue
titled "Funding / sponsorship" in this repository, or reach out through the
maintainer's [GitHub profile](https://github.com/amarjaleelbanbhan).
