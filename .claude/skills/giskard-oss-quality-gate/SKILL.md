---
name: giskard-oss-quality-gate
description: Run the full code quality gate for the giskard-oss monorepo—format, lint, typecheck, and unit tests across all packages. Use when finishing a feature, before opening a PR, or when the user asks to check quality or run the gate.
disable-model-invocation: true
allowed-tools: Bash(make *)
---

# giskard-oss — quality gate

## Run

```bash
make format && make check && make test-unit
```

Report pass/fail for each step. Fix root causes on failure — no `# type: ignore`, no skips. Re-run after fixing.
