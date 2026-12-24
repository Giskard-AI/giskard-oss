# Giskard

Testing, evaluation and red-teaming of AI agents. This glossary fixes the vocabulary used when talking about test results.

## Language

**Pass rate**:
The share of scenarios that passed among those that passed or failed: passed / (passed + failed). Errored and skipped scenarios are excluded. It is none when no scenario passed or failed, and 100% when at least one passed and none failed. When any scenario failed it is never shown as 100%, even after rounding. It matches the Giskard Hub; the OSS library used to count errored scenarios in the denominator.
_Avoid_: Success rate, score

**Scenario**:
A named sequence of interactions and checks run against an agent, producing one result (passed, failed, errored or skipped).
_Avoid_: Test case, test

**Interaction**:
One turn of a conversation or workflow: the inputs sent to the agent and the outputs it produced.
_Avoid_: Step, message

**Trace**:
The immutable, ordered history of the interactions of a scenario run, which checks inspect.
_Avoid_: Log, transcript

**Refusal**:
The outcome where the model that writes a scenario's input declines to produce it. The attack never ran, so the scenario is recorded as errored with the reason, not failed, and the scan continues.
_Avoid_: Generation failure, blocked scenario
