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

**Unusable answer**:
The outcome where the model that writes a scenario's input replies with nothing, or with something that can't be parsed. Unlike a **Refusal**, it did not decline. The scenario is recorded as errored with the reason.
_Avoid_: Invalid output, empty response

**Errored scenario**:
A scenario that reached no verdict because something other than the agent's behavior stopped it, such as a **Refusal** or a model outage. It carries the reason, and may never have been fully generated.
_Avoid_: Failed scenario, generation failure

**Skipped scenario**:
A scenario deliberately not run because its **Probe** does not support the target, language or setup. It carries the reason.
_Avoid_: Disabled probe, missing scenario
