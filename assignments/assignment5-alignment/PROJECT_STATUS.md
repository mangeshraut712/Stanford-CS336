# Assignment 5 — Project Status

**Status:** Complete (self-study)  
**Last verified:** 2026-12-16

## Test results

| Suite | Result |
|-------|--------|
| `tests/test_data.py` | 2/2 pass |
| `tests/test_dpo.py` | 1/1 pass |
| `tests/test_grpo.py` | 19/19 pass |
| `tests/test_impl_correctness.py` | 8/8 pass |
| `tests/test_metrics.py` | 6/6 pass |
| **Total** | **36/36 pass** |

Reproduce from this directory with `uv run --locked pytest -q tests --junitxml=results.xml`.

## Implemented

- `cs336_alignment/grpo.py` — full GRPO stack
- `tests/adapters.py` — wired to staff tests
- Optional vLLM/GPU and Modal examples removed; local unit-test environment retained.

## Not implemented (optional / enrolled)

- Modal GRPO training run on GSM8K
- AlpacaEval / safety eval pipelines
- DPO training loop (full HH training not run; per-instance loss test passes)

## Verify

```bash
bash scripts/finalize_assignment.sh
```
