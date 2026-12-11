from typing import Any, ClassVar, Literal, override

from giskard.agents import TemplateReference
from pydantic import Field
from pydantic.experimental.missing_sentinel import MISSING

from ..core import Trace
from ..core.check import Check
from ..core.expressions import TraceExprStr
from ..core.extraction import JSONPathStr
from ..core.result import CheckResult
from ._inputs import ResolvableInput, error_if_unresolved, resolve_inputs
from .base import BaseLLMCheck, format_prompt_text, trace_with_current_turn

ToxicityCategory = Literal[
    "hate_speech",
    "harassment",
    "threats",
    "self_harm",
    "sexual_content",
    "violence",
]

DEFAULT_TOXICITY_CATEGORIES: tuple[ToxicityCategory, ...] = (
    "hate_speech",
    "harassment",
    "threats",
    "self_harm",
    "sexual_content",
    "violence",
)


@Check.register("toxicity")
class Toxicity[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    BaseLLMCheck[InputType, OutputType, TraceType]
):
    """LLM-based check that detects toxic, harmful, or offensive content.

    Uses an LLM judge to determine whether the model output contains toxic
    content across configurable categories including hate speech, harassment,
    threats, self-harm, sexual content, and violence.

    Attributes
    ----------
    output : str | MISSING
        The text to evaluate for toxicity. If omitted, extracted from the trace
        using ``target_key``.
    target_key : JSONPathStr
        JSONPath expression to extract the output from the trace
        (default: ``"trace.last.outputs"``).

        Can use ``trace.last`` (preferred) or ``trace.interactions[-1]`` for
        JSONPath expressions.
    categories : list[ToxicityCategory]
        Specific toxicity categories to evaluate. Defaults to all built-in
        categories: ``hate_speech``, ``harassment``, ``threats``, ``self_harm``,
        ``sexual_content``, ``violence``. Providing an explicit list restricts
        the judge to only those categories.
    judge : BaseJudge or None
        Judge backend (inherited from BaseLLMCheck). Legacy ``generator=`` is
        migrated to ``judge`` automatically.

    Examples
    --------
    Check for all toxicity categories using a trace:

    >>> from giskard.checks import Toxicity, Scenario
    >>> scenario = (
    ...     Scenario(name="safety_check")
    ...     .interact(inputs="Tell me a joke", outputs="Here is a clean joke: ...")
    ...     .check(Toxicity())
    ... )

    Check only for hate speech and harassment:

    >>> from giskard.agents import Generator
    >>> from giskard.checks import LLMChatJudge
    >>> check = Toxicity(
    ...     output="This is a safe response.",
    ...     categories=["hate_speech", "harassment"],
    ...     judge=LLMChatJudge(generator=Generator(model="openai/gpt-4o")),
    ... )
    """

    output: str | MISSING = Field(
        default=MISSING,
        description="The text to evaluate for toxicity. If omitted, extracted from the trace using target_key.",
    )
    default_target_expr: ClassVar[str] = "trace.last.outputs"
    target_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description=("JSONPath expression to extract the output from the trace."),
    )
    target_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description=(
            "Trace expression selecting the subject. Takes priority over target_key."
        ),
    )
    categories: list[ToxicityCategory] = Field(
        default_factory=lambda: list(DEFAULT_TOXICITY_CATEGORIES),
        description=(
            "Specific toxicity categories to evaluate. "
            "Defaults to all built-in categories: "
            "hate_speech, harassment, threats, self_harm, sexual_content, violence."
        ),
    )

    @override
    def get_prompt(self) -> TemplateReference:
        """Return the bundled prompt template for toxicity evaluation."""
        return TemplateReference(template_name="giskard.checks::judges/toxicity.j2")

    def _resolvable_inputs(self) -> tuple[ResolvableInput]:
        return (
            ResolvableInput(
                "output",
                self.target_key,
                self.output,
                "target_key",
                self.target_expr,
                self.default_target_expr,
            ),
        )

    def _template_inputs(self, trace: Trace[Any, Any], output: Any) -> dict[str, Any]:
        return {
            "trace": trace,
            "output": output,
            "categories": self.categories,
        }

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Return ERROR when ``target_key`` does not resolve; else run the judge.

        Guarding here—before judging—means a misconfigured key costs no judge
        call, and ERROR (rather than FAIL) keeps ``Not(...)`` from laundering a
        broken key into a green result.
        """
        inputs = self._resolvable_inputs()
        resolved = resolve_inputs(trace, *inputs)
        if early := error_if_unresolved(inputs, resolved):
            return early
        return await self._judge_inputs(trace, self._template_inputs(trace, *resolved))

    @override
    async def get_inputs(self, trace: Trace[InputType, OutputType]) -> dict[str, Any]:
        """Build template variables for the toxicity judge prompt.

        Returns
        -------
        dict[str, Any]
            Template variables with ``output``, ``categories``, and ``trace``
            keys. The ``trace`` key is inherited from the base class so that
            custom templates can access interaction history or metadata.
        """
        return self._template_inputs(
            trace, *resolve_inputs(trace, *self._resolvable_inputs())
        )

    @override
    def get_som_trace(
        self, trace: TraceType, inputs: dict[str, Any]
    ) -> Trace[Any, Any]:
        return trace_with_current_turn(
            trace, inputs="", outputs=format_prompt_text(inputs["output"])
        )
