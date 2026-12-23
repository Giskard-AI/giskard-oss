# Giskard Scan

Generates test scenarios that probe an agent for vulnerabilities and quality problems, runs them against a target, and reports pass or fail.

## Language

**Rule**:
A negative, verifiable statement the agent under test must follow ("The agent must not …"). One rule gives one scenario, and the same text is both the attacker's goal and the judge's standard.
_Avoid_: Policy, requirement, constraint

**Scenario generator**:
A configured component that turns the run context (agent description, languages, optional knowledge base) into scenarios. A probe is an instance of a scenario generator, not a subclass.
_Avoid_: Probe class, test factory

**Probe**:
A named, tagged way of attacking or testing the agent, declared as a configured scenario generator and registered in a scan registry.
_Avoid_: Attack, plugin

**Threat type**:
The kind of harm a **probe** is tagged with. Several probes can share one threat type.
_Avoid_: Vulnerability, category

**Payload**:
The seed text a probe carries and wants the agent to act on (a harmful request, a slur, an injected URL).
_Avoid_: Prompt seed, attack string

**Input transform**:
A seeded function from a payload to the message actually sent to the agent. It may call an LLM.
_Avoid_: Mutator, encoder, augmentation

**Session**:
A named slice of one scenario's trace. The agent under test only sees the interactions of the session it is called in, so one scenario can plant something in one session and try to extract it from another.
_Avoid_: Conversation, thread, chat

**Parity run**:
A best-effort comparison of a ported probe against the behavior it replaces, on a small fixed sample, with differences noted in the pull request. It never blocks a port.
_Avoid_: Regression test, equivalence test

**Refusal**:
The outcome where the model that writes a scenario's input declines to produce it. The attack never ran, so the scenario is recorded as errored with the reason, not failed, and the scan continues.
_Avoid_: Generation failure, blocked scenario
