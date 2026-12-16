"""Runtime and environment configuration for giskard-checks."""

import os
import warnings
from importlib.util import find_spec
from typing import Any, Literal, cast, get_args

from giskard.agents import (
    BaseEmbeddingModel,
    EmbeddingModel,
    Generator,
)
from giskard.agents.compat import BaseGenerator
from giskard.agents.generators._deprecation import silenced
from pydantic import Field, field_validator
from pydantic.experimental.missing_sentinel import MISSING
from pydantic_settings import BaseSettings, SettingsConfigDict

from .core.judge import BaseJudge, JudgeInput, LLMChatJudge

GeneratorBackend = Literal["legacy", "any-llm"]

_default_generator: BaseGenerator | None = None
_default_backend: GeneratorBackend | None = None
_settings_generator: tuple[tuple[str, GeneratorBackend], BaseGenerator] | None = None
_default_judge: BaseJudge | None = None
_default_embedding_model: BaseEmbeddingModel | None = None

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
MAX_REPORTED_FAILURES_ENV_VAR = "GISKARD_CHECKS_MAX_REPORTED_FAILURES"


class GiskardChecksSettings(BaseSettings):
    """Environment-backed settings for giskard-checks.

    Values can be set via environment variables prefixed with ``GISKARD_CHECKS_``
    or in a ``.env`` file at the project root.
    """

    model_config = SettingsConfigDict(
        env_prefix="GISKARD_CHECKS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    default_model: str = Field(
        default=DEFAULT_MODEL,
        description="Default model for content generation and judges without a separate default.",
    )
    default_judge: str | None = Field(
        default=None,
        description=(
            "Default judge identifier or JSON dump. Supports provider/model "
            "strings (with optional llm/ or som/ kind prefix) or a JSON object. "
            "When unset, judges fall back to the default LLM generator."
        ),
    )
    default_embedding_model: str = Field(
        default=DEFAULT_EMBEDDING_MODEL,
        description="Default embedding model identifier for checks without an explicit model.",
    )
    generator_backend: GeneratorBackend = Field(
        default="legacy",
        description=(
            "Backend for generators built from model strings: 'legacy' (default) "
            "or 'any-llm' (requires the any-llm extra)."
        ),
    )
    disable_rich_pretty: bool = Field(
        default=False,
        description="Disable rich.pretty installation for REPL output.",
    )
    max_reported_failures: int | None = Field(
        default=None,
        description="Maximum number of failures to include in suite reports. None means unlimited.",
    )

    @field_validator("max_reported_failures", mode="before")
    @classmethod
    def _normalize_max_reported_failures(cls, value: object) -> int | None:
        if value is None or value == "" or isinstance(value, bool):
            return None
        if not isinstance(value, (int, str)):
            return None
        try:
            parsed = int(value)
        except ValueError:
            return None
        return parsed if parsed >= 0 else None


def get_settings() -> GiskardChecksSettings:
    """Return settings loaded from the environment."""
    return GiskardChecksSettings()


_warned_legacy_default = False


def _warn_legacy_default() -> None:
    global _warned_legacy_default
    if _warned_legacy_default:
        return
    _warned_legacy_default = True
    warnings.warn(
        "The default generator backend is the legacy giskard-llm path, which is "
        "deprecated and will be removed in the next major release. Opt in to "
        "any-llm with `set_default_generator(model, backend='any-llm')` or "
        "`GISKARD_CHECKS_GENERATOR_BACKEND=any-llm` (install with "
        "`pip install giskard-agents[any-llm]`); the default will switch in a "
        "future release.",
        FutureWarning,
        skip_file_prefixes=(os.path.dirname(__file__),),
    )


def _maybe_warn_legacy_default(backend: GeneratorBackend) -> None:
    # Warn only for the built-in default, not an explicit env/backend choice.
    if (
        backend == "legacy"
        and "generator_backend" not in get_settings().model_fields_set
    ):
        _warn_legacy_default()


def _resolve_backend() -> GeneratorBackend:
    """Backend for strings: explicit choice, then the default instance's family, then env."""
    if _default_backend:
        return _default_backend
    if _default_generator is not None:
        if find_spec("any_llm") is not None:
            from giskard.agents import LLMGenerator

            if isinstance(_default_generator, LLMGenerator):
                return "any-llm"
        return "legacy"
    return get_settings().generator_backend


def _build_generator(model: str, backend: GeneratorBackend) -> BaseGenerator:
    if backend not in get_args(GeneratorBackend):
        raise ValueError(
            f"Invalid backend {backend!r}: expected one of {get_args(GeneratorBackend)}"
        )
    if backend == "any-llm":
        try:
            from giskard.agents import LLMGenerator
        except ImportError as e:  # pragma: no cover - depends on extra
            raise ImportError(
                "backend='any-llm' requires the any-llm extra: "
                "pip install 'giskard-agents[any-llm]'"
            ) from e
        # shortcut: compat.BaseGenerator is statically legacy-only, so cast.
        return cast(Any, LLMGenerator(model=model))
    # The default-backend warning already covers this build.
    with silenced():
        return Generator(model=model)


def set_default_generator(
    generator: BaseGenerator | str,
    backend: GeneratorBackend | MISSING = MISSING,
) -> None:
    """Set the default model for content generation.

    Judges also use this generator until a separate default judge is configured.

    Parameters
    ----------
    generator : BaseGenerator or str
        The generator to use for content generation. A model
        identifier string (e.g. ``"openai/gpt-4o-mini"``) is wrapped in a
        :class:`~giskard.agents.Generator` (``backend="legacy"``) or an
        :class:`~giskard.agents.LLMGenerator` (``backend="any-llm"``).
    backend : {"legacy", "any-llm"}, optional
        Backend used to build a generator from a model string. Defaults to
        :envvar:`GISKARD_CHECKS_GENERATOR_BACKEND`, then ``"legacy"``. Ignored (and
        rejected) when a generator instance is passed. With ``"any-llm"``, model
        strings use any-llm provider names (e.g. ``azureopenai/``, ``gemini/``);
        plain ``azure/`` needs ``any-llm-sdk[azure]``.

    Examples
    --------
    Pass a model identifier::

        from giskard.checks import set_default_generator
        set_default_generator("openai/gpt-4o-mini")

    Pass a generator instance when you need extra configuration::

        from giskard.agents import Generator
        from giskard.checks import set_default_generator
        set_default_generator(Generator(model="openai/gpt-4o-mini"))
    """
    global _default_generator, _default_backend
    if isinstance(generator, str):
        resolved = get_settings().generator_backend if backend is MISSING else backend
        if backend is MISSING:
            _maybe_warn_legacy_default(resolved)
        _default_generator = _build_generator(generator, resolved)
        # String judges (BaseJudge.parse) follow the explicit choice too.
        _default_backend = None if backend is MISSING else backend
    elif backend is not MISSING:
        raise ValueError("backend only applies when generator is a model string")
    else:
        _default_generator = generator
        _default_backend = None


def get_default_generator() -> BaseGenerator:
    """Get the current default generator.

    Returns
    -------
    BaseGenerator
        The runtime override if set, otherwise a generator built from
        :envvar:`GISKARD_CHECKS_DEFAULT_MODEL`, or a default GPT-4o-mini generator.
    """
    global _settings_generator
    if _default_generator is not None:
        return _default_generator
    key = (get_settings().default_model, _resolve_backend())
    _maybe_warn_legacy_default(key[1])
    # Reuse across calls: each any-llm generator opens its own client.
    if _settings_generator is None or _settings_generator[0] != key:
        _settings_generator = (key, _build_generator(*key))
    return _settings_generator[1]


def set_default_judge(
    judge: JudgeInput | None,
) -> None:
    """Set the default judge independently of content generation.

    Parameters
    ----------
    judge : JudgeInput or None
        A configured judge, generator, SOM model, provider/model identifier
        (optionally prefixed with ``llm/`` or ``som/``), JSON object string, or
        dict. ``None`` clears the runtime override so the environment default or
        LLM generator fallback is used.

    Examples
    --------
    Keep content generation on an LLM and use Jev for evaluation::

        from giskard.checks import set_default_generator, set_default_judge
        set_default_generator("azure_ai/gpt-5.6-luna")
        set_default_judge("typesafe/jev")
    """
    global _default_judge
    if judge is None:
        _default_judge = None
        return
    _default_judge = BaseJudge.parse(judge)


def get_default_judge() -> BaseJudge:
    """Return the configured judge, falling back to the default LLM generator.

    Resolution order:

    1. Runtime override from :func:`set_default_judge`
    2. :envvar:`GISKARD_CHECKS_DEFAULT_JUDGE` when set
    3. An :class:`~giskard.checks.core.judge.LLMChatJudge` that tracks the
       default generator
    """
    if _default_judge is not None:
        return _default_judge
    configured = get_settings().default_judge
    if configured is not None and configured.strip():
        return BaseJudge.parse(configured)
    return LLMChatJudge()


def set_default_embedding_model(model: BaseEmbeddingModel | str | None) -> None:
    """Set the default embedding model independently of generation and judging.

    A model identifier is wrapped in :class:`~giskard.agents.EmbeddingModel`.
    Pass a configured :class:`~giskard.agents.BaseEmbeddingModel` for custom
    behavior, or ``None`` to restore the environment setting or built-in default.
    """
    global _default_embedding_model
    if isinstance(model, str):
        _default_embedding_model = EmbeddingModel(model=model)
    elif model is None or isinstance(model, BaseEmbeddingModel):
        _default_embedding_model = model
    else:
        raise TypeError(
            "model must be a BaseEmbeddingModel, model identifier string, or None"
        )


def get_default_embedding_model() -> BaseEmbeddingModel:
    """Get the current default embedding model.

    Returns
    -------
    BaseEmbeddingModel
        The runtime override if set, otherwise a model built from
        :envvar:`GISKARD_CHECKS_DEFAULT_EMBEDDING_MODEL`, or
        text-embedding-3-small by default.
    """
    if _default_embedding_model is not None:
        return _default_embedding_model
    return EmbeddingModel(model=get_settings().default_embedding_model)
