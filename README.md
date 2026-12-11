# holderlock-research

Who learns when you ask an agent to forget? Privacy leakage during distributed memory deletion in multi-agent LLM
systems, and HolderLock: holder-only deletion with metered oblivious tags.

When a user asks a team of LLM agents to forget a fact, the coordinator has to tell the agents what to forget. A
message that carries the value can give it to agents that never held it; a message that carries only ids reaches only
the copies the coordinator knows about. HolderLock posts tags computed from the value with a rate-limited oblivious
pseudorandom function (RFC 9497 POPRF), so only agents that already hold the value can match them.

## Layout

- `src/` code: suite, world, arms, probes, scoring, POPRF and tags, sweeps, guessing bounds, statistics
- `tests/` CPU tests, including the RFC 9497 test vectors and the acceptance cases of plan v2, Section 17.3
- `notebooks/` numbered notebooks; each ends with the standard commit cell
- `reports/` outputs of the notebooks
- `docs/` plan v1, plan v2 and amendments
- `suite_data/` generated users
- `tools/commit_cell.py` the single commit step

## Notebooks

| Notebook | What it does | Hardware |
|---|---|---|
| 00 | Setup, suite, POPRF and tags, admissibility, acceptance cases, stand-in dry run | CPU, no model calls |
| 01 | Pilot on development users with Qwen and Llama worlds: forget threshold, reader validation, gates, pilot rules, decision and frozen margins | GPU, resumable |

## Licence

MIT
