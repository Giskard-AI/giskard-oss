# Giskard Scan

Generates test scenarios that probe an agent for vulnerabilities and quality problems, runs them against a target, and reports pass or fail.

## Language

**Refusal**:
The outcome where the model that writes a scenario's input declines to produce it. The attack never ran, so the scenario is recorded as errored with the reason, not failed, and the scan continues.
_Avoid_: Generation failure, blocked scenario
