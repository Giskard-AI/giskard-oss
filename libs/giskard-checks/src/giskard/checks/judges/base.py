from typing import Any, override

from giskard.agents import (
    MessageTemplate,
    TemplateReference,
)
from giskard.llm.types import ChatMessage
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from .._judge_result import LLMCheckResult as LLMCheckResult
from ..core import Interaction, Trace
from ..core.check import Check
from ..core.judge import MissingJudgeEvidenceError, SOMJudge
from ..core.mixin import WithJudgeMixin
from ..core.result import CheckResult


def format_prompt_text(value: Any) -> str:
    """Stringify a resolved value for a SOM conversation turn.

    Judge prompt templates receive raw values and join lists themselves; the SOM
    conversation needs plain turn text, so lists are joined by newline here
    (``str(list)`` would leak Python repr syntax) and anything else is stringified.
    """
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value)


def serializable_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Plain-data copy of template ``inputs`` for ``CheckResult.details``.

    Templates receive the live resolved values; only what is recorded is
    converted (models dumped, anything non-JSON-able reduced to its ``repr``).
    """
    return {k: _jsonable(v) for k, v in inputs.items()}


def _jsonable(value: Any) -> Any:
    try:
        return to_jsonable_python(value, fallback=repr)
    except UnicodeDecodeError:  # non-UTF8 bytes inside: record the repr instead
        return repr(value)


class BaseLLMCheck[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType], WithJudgeMixin
):
    """Abstract base class for LLM-based checks.

    Provides a framework for creating checks that use a :class:`BaseJudge`
    backend (LLM chat or System One Model) to evaluate interactions.
    Subclasses must implement the `get_prompt` method to define how the
    evaluation prompt is built.

    Attributes
    ----------
    judge : BaseJudge or None
        Judge backend. Defaults to the global default judge when unset.
        Legacy ``generator=`` kwargs are migrated to ``judge`` automatically.
    """

    @property
    def output_type(self) -> type[BaseModel] | None:
        return LLMCheckResult

    def get_prompt(self) -> str | ChatMessage | MessageTemplate | TemplateReference:
        """Get the prompt for the LLM evaluation.

        Returns
        -------
        str | ChatMessage | MessageTemplate | TemplateReference
            The prompt to send to the LLM. Can be:
            - A string (converted to MessageTemplate)
            - A ChatMessage object
            - A MessageTemplate object
            - A TemplateReference for file-based templates
        """
        raise NotImplementedError

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Execute the LLM-based check.

        Parameters
        ----------
        trace : Trace
            The trace containing interaction history. Access the current
            interaction via `trace.last` (preferred in prompt templates) or
            `trace.interactions[-1]` if available.

        Returns
        -------
        CheckResult
            The result of the check evaluation.
        """
        return await self._judge_inputs(trace, await self.get_inputs(trace))

    async def _judge_inputs(
        self, trace: TraceType, inputs: dict[str, Any]
    ) -> CheckResult:
        """Run the judge on already-built template ``inputs``.

        Lets a check that resolves its inputs itself (to report unresolved ones
        first) skip :meth:`get_inputs` and so avoid resolving a second time.
        """
        judge = self._judge
        if isinstance(judge, SOMJudge):
            inputs["trace"] = self.get_som_trace(trace, inputs)
        try:
            output = await judge.judge(
                self.get_prompt(), inputs, output_type=self.output_type
            )
        except MissingJudgeEvidenceError as error:
            return CheckResult.error(
                message=str(error), details={"inputs": serializable_inputs(inputs)}
            )
        return await self._handle_output(output, inputs, trace)

    async def get_inputs(self, trace: TraceType) -> dict[str, Any]:
        """Get template inputs for the LLM prompt.

        Parameters
        ----------
        trace : Trace
            The trace containing interaction history.

        Returns
        -------
        dict[str, Any]
            Template variables available in the prompt. Default implementation
            provides the trace object under the 'trace' key, allowing templates
            to access properties like `trace.interactions` and `trace.last`.
        """
        return {"trace": trace}

    def get_som_trace(
        self, trace: TraceType, inputs: dict[str, Any]
    ) -> Trace[Any, Any]:
        """Return the conversation evidence to send to a SOM judge."""
        candidate = inputs.get("trace", trace)
        return candidate if isinstance(candidate, Trace) else trace

    async def _handle_output(
        self,
        output_value: BaseModel,
        template_inputs: dict[str, Any],
        trace: TraceType,
    ) -> CheckResult:
        """Convert LLM output to CheckResult.

        Default implementation handles LLMCheckResult. Override for
        custom output types.

        Parameters
        ----------
        output_value : BaseModel
            The structured output from the LLM.
        template_inputs : dict[str, Any]
            The template inputs used for the evaluation.
        trace : Trace
            The original trace.

        Returns
        -------
        CheckResult
            Success or failure based on LLM output.
        """
        _ = trace  # Not used in base implementation
        if isinstance(output_value, LLMCheckResult):
            if output_value.passed:
                return CheckResult.success(
                    message=output_value.reason,
                    details={
                        "reason": output_value.reason,
                        "inputs": serializable_inputs(template_inputs),
                    },
                )
            else:
                return CheckResult.failure(
                    message=output_value.reason,
                    details={
                        "reason": output_value.reason,
                        "inputs": serializable_inputs(template_inputs),
                    },
                )

        raise NotImplementedError(
            f"Custom output type {type(output_value)} requires overriding _handle_output"
        )


def trace_with_current_turn(
    trace: Trace[Any, Any], *, inputs: Any, outputs: Any
) -> Trace[Any, Any]:
    """Use existing evidence or build a minimal current-turn trace."""
    if trace.interactions:
        return trace
    return Trace(interactions=[Interaction(inputs=inputs, outputs=outputs)])
