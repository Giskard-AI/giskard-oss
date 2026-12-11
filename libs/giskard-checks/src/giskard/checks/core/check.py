from typing import TYPE_CHECKING, Any, ClassVar, Self

from giskard.core import Discriminated, discriminated_base
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from .interaction import Trace

if TYPE_CHECKING:
    from .result import CheckResult


def omit_defaulted_keys_beside_expr(
    model: BaseModel, data: dict[str, Any]
) -> dict[str, Any]:
    """Drop a never-set ``X_key`` from a dump when ``X_expr`` is set.

    While ``X_key`` still has a default it would be dumped next to the
    expression, and that dump would fail to load (both would count as set).
    Every ``model_serializer`` on a check must route through this, because
    pydantic keeps only one serializer per class.
    """
    for name in model.model_fields_set:
        key = f"{name[:-5]}_key"
        if name.endswith("_expr") and key not in model.model_fields_set:
            data.pop(key, None)
    return data


@discriminated_base
class Check[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Discriminated
):
    """Base class for checks.

    Subclasses should be registered using the @Check.register("kind") decorator
    to enable polymorphic serialization and deserialization.

    Unknown fields are rejected (``extra="forbid"``). Without this, pydantic
    silently drops unrecognized keys: a persisted suite referencing a renamed
    field would fall back to that field's default and the check would run
    green while evaluating the wrong value.

    """

    # Rationale and the subclass rule: see ``Discriminated`` in giskard-core.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, description="Check name")
    description: str | None = Field(default=None, description="Check description")

    @model_validator(mode="after")
    def _reject_expr_and_key_together(self) -> Self:
        """``X_expr`` and ``X_key`` select the same input: set at most one.

        Checked on fields explicitly set, not on values, so an explicit
        ``target_key`` equal to its default still conflicts.
        """
        for name in self.model_fields_set:
            if name.endswith("_expr") and f"{name[:-5]}_key" in self.model_fields_set:
                raise ValueError(
                    f"Cannot set both '{name}' and '{name[:-5]}_key': use one or the other"
                )
        return self

    @model_serializer(mode="wrap")
    def _serialize_without_defaulted_key(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        return omit_defaulted_keys_beside_expr(self, handler(self))

    @classmethod
    def _resolve_unregistered_kind(cls, kind: str, value: dict[str, Any]) -> Any:
        """Load unregistered Hub checks (``hub_*``) as skipped placeholders.

        Any other unregistered kind (e.g. a custom check whose module was not
        imported) still raises.
        """
        from .unavailable import HUB_KIND_PREFIX, UnavailableHubCheck

        if not kind.startswith(HUB_KIND_PREFIX):
            return None
        return UnavailableHubCheck.from_payload(kind, value)

    def to_spec(self) -> dict[str, Any]:
        """Return the check configuration in the Giskard Hub wire format."""
        return self.model_dump(
            mode="json",
            exclude={"name", "description"},
            exclude_none=True,
            fallback=str,
        )

    async def run(self, trace: TraceType) -> "CheckResult":
        """Execute the check against the provided trace.

        Subclasses must override this method and return a `CheckResult`. The
        implementation may be async.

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
        raise NotImplementedError
