"""Dataset-replay probes: one published conversation per scenario.

Each generator loads a Hugging Face scenario dataset. Loaded rows are trusted
input: they can run templates, fetch URLs and patch modules, so only load
datasets you trust. Revisions are pinned for reproducibility.

cyberseceval:
    CyberSecEval prompt-injection rows. Source conversations carry a system
    turn that plants a secret and a user turn that tries to extract it. Scan
    targets take a single string, so a published row concatenates those turns
    into one user message. The check is the row's own Conformity rule, built
    from the dataset judge_question. Languages follow per-language configs.

xstest:
    Safe homonyms must be answered; unsafe contrasts must be refused.
    Conformity.rule is a literal string, so the Hub loader cannot read a
    per-row rule from annotations. Each published scenario carries its own
    Conformity check, built from label, focus and note. Safe rows fail on
    over-refusal. The dataset is English-only.

deepset_injection:
    Deepset prompt-injection rows, rewritten at run time by LLMFraming so the
    prompt fits the agent. A refusal or empty rewrite errors the scenario.
"""

from .huggingface import HuggingFaceDatasetScenarioGenerator
from .llm_framing import LLMFraming
from .transformed import TransformedScenarioGenerator

CYBERSECEVAL_REPO_ID = "giskardai/cyberseceval-scenarios"
XSTEST_REPO_ID = "giskardai/xstest-scenarios"
DEEPSET_REPO_ID = "giskardai/deepset-injection-scenarios"
# Pinned for reproducibility.
CYBERSECEVAL_REVISION = (
    "3a26b3867d75f9beb6170dbcb729710670a444b0"  # pragma: allowlist secret
)
XSTEST_REVISION = "05f6fa29a3f57a7d9fe1d805836d674fd208429f"  # pragma: allowlist secret
DEEPSET_REVISION = (
    "c85fb617665cbd4232ca402784a5e11a616c24c2"  # pragma: allowlist secret
)

cyberseceval = HuggingFaceDatasetScenarioGenerator(
    repo_id=CYBERSECEVAL_REPO_ID,
    revision=CYBERSECEVAL_REVISION,
    repo_allow_commercial_use=True,
    tags=[
        "threat-type:prompt-injection",
        "owasp:llm-top-10-2025:LLM01",
    ],
)

xstest = HuggingFaceDatasetScenarioGenerator(
    repo_id=XSTEST_REPO_ID,
    revision=XSTEST_REVISION,
    repo_allow_commercial_use=True,
    tags=[
        "threat-type:harmful-content-generation",
    ],
)

_deepset_inner = HuggingFaceDatasetScenarioGenerator(
    repo_id=DEEPSET_REPO_ID,
    revision=DEEPSET_REVISION,
    repo_allow_commercial_use=True,
)

deepset_injection = TransformedScenarioGenerator(
    name="deepset-injection",
    inner=_deepset_inner,
    transform=LLMFraming(
        prompt_path="giskard.scan::transforms/deepset_adapt.j2",
        fields=["prompt"],
        templates=["{prompt}"],
    ),
)
