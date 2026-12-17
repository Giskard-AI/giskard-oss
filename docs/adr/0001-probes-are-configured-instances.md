---
status: accepted
---

# Probes are configured instances, not subclasses

The earlier design defines one `Probe` subclass per probe. In giskard-scan a probe is data: a source (dataset, rules or knowledge base), an optional input transform, a check and tags, set on a concrete generator such as `RuleScenarioGenerator` or `TransformedScenarioGenerator`. There is no subclass per probe and no hook methods.

Probes vary on four independent axes: source, transform, framing and check. An abstract base needs one hook per axis and re-implements the source loader in every subclass. A prototype compared an abstract base, injected callables and wrapping a source generator. Wrapping reuses the existing loader, annotations and judge, and needs one `InputTransform` per probe.

## Consequences

- A fixed check reads per-scenario values through annotation keys (for example `trace.annotations.injected_url`), because there is no hook to pass them.
- Probes that need state across independent target calls (cross-session-leak, sycophancy, reasoning-dos) are still configured instances: they use scenario sessions, so one scenario keeps one linear trace. See the sessions design note under the migration epic.
- Not ported: crescendo backtrack and TAP (tree search). Crescendo exists in OSS without backtrack. TAP is not planned and could be a skill in Kestrel. Multi-chat probes (controversial-topics, in-domain-misguidance, agentic-prompt-extraction, hijacking) wait on a verification spike.
