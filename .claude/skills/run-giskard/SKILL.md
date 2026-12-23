---
name: run-giskard
description: Run giskard-oss from this checkout to prove a library change works by executing it, not only by tests. Use after changing code under libs/, or when asked to run, try, smoke-test or verify a change.
---

# run-giskard

giskard-oss is a set of Python libraries: no server or CLI. "Running it" means
calling the public API from a script. All commands run from the repo root.

## 1. Install

Needs `uv` >= 0.11.8 and network access to install packages.

```bash
uv sync
```

This installs every `libs/*` package in editable mode, so runs use your edits.

## 2. Smoke run (offline, no keys)

```bash
GISKARD_QUIET=true GISKARD_TELEMETRY_DISABLED=true \
  uv run --no-env-file python .claude/skills/run-giskard/smoke.py
```

Expected output, exit code 0:

```
smoke OK (source: libs/giskard-checks/src/giskard/checks/__init__.py)
```

[`smoke.py`](smoke.py) runs a `Suite` over a synthetic order bot with
`StringMatching` and `LLMJudge` (stubbed model). It includes negative cases: a
wrong expectation and a rejecting judge must both come out as `FAIL`.

## 3. Exercise your change

The smoke run only shows that the basic `giskard.checks` path works. For your
change, start from a copy (`.scratch/` is git-ignored):

```bash
mkdir -p .scratch && cp .claude/skills/run-giskard/smoke.py .scratch/try.py
```

Run it with the command from step 2, using `.scratch/try.py` as the path. Edit
the copy to:

- call the code you changed through the public API (`giskard.checks`,
  `giskard.agents`, `giskard.scan`, ...), with synthetic data;
- assert on the result, not just on "no exception";
- add a negative case: an input that must fail, error or raise;
- confirm the run goes red without your change, or with the assertion inverted.

For `giskard-scan`, start from
`examples/scan_custom_generators/test_scan_custom_generators.py`;
`make test-examples` runs all examples offline.

## Limits

- A run proves only what it exercises. Say what you ran and what you did not.
- Stubbed model responses show that the plumbing works. They prove nothing about
  model quality, prompt quality or how a real provider behaves.
- **Never start paid live model calls unasked.** That includes
  `make test-functional`, `make test`, and any script that uses a real model.
  Your shell or `.env` may already hold provider keys. `set_default_generator`
  in `smoke.py` covers LLM checks without an explicit model, not embeddings
  (`SemanticSimilarity`) or generators you construct yourself.
- Running is in addition to the gate in `AGENTS.md`, not a replacement.
