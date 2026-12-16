# CS336 Spring 2026 Assignment 5: Alignment

> **Portfolio status:** Complete (self-study). See [`PROJECT_STATUS.md`](./PROJECT_STATUS.md), [`SOLUTION.md`](./SOLUTION.md), [`LEARNINGS.md`](./LEARNINGS.md). Verify: `bash scripts/finalize_assignment.sh` → [Verified results](PROJECT_STATUS.md#test-results).

For a full description of the assignment, see the assignment handout at
[cs336_spring2026_assignment5_alignment.pdf](./cs336_spring2026_assignment5_alignment.pdf)

We will include a supplemental (and completely optional) assignment on safety alignment, instruction tuning, and RLHF at [cs336_spring2026_assignment5_supplement_safety_rlhf.pdf](./cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

As in previous assignments, we use `uv` to manage dependencies.

This self-study checkout supports the local unit-test environment and optional
`plots` extra. The optional vLLM/GPU extra, its Modal launchers, local safety
evaluation script and AlpacaEval configuration have been removed because their
dependency constraints prevented installing patched setuptools. GPU rollouts
and the corresponding handout examples are no longer supported by this checkout.
The original course handouts are retained for reference.

1. Install dependencies
```
uv sync
```

2. Run all unit tests:

``` sh
bash scripts/finalize_assignment.sh
# or: uv run pytest tests/
```

Implementation lives in [`cs336_alignment/grpo.py`](./cs336_alignment/grpo.py) and [`tests/adapters.py`](./tests/adapters.py).

