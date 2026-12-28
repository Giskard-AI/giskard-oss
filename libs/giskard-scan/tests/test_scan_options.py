import inspect
from collections.abc import Callable, Collection
from typing import Any, override

import numpy as np
import pytest
from giskard.checks import Scenario, Trace
from giskard.scan.catalog import generate_suite
from giskard.scan.generators.base import (
    DEFAULT_TARGET_MODE,
    ScenarioContext,
    ScenarioGenerator,
    TargetMode,
)
from giskard.scan.quality import DEFAULT_MAX_SCENARIOS as QUALITY_DEFAULT
from giskard.scan.quality import QUALITY_GENERATORS, quality_scan
from giskard.scan.types import resolve_scan_options
from giskard.scan.vulnerability import DEFAULT_MAX_SCENARIOS as VULNERABILITY_DEFAULT
from giskard.scan.vulnerability import VULNERABILITY_GENERATORS, vulnerability_scan

SHARED_SCAN_PARAMETERS = (
    "max_scenarios",
    "seed",
    "group_by",
    "parallel",
    "max_concurrency",
    "return_exception",
    "target_mode",
)

SHARED_SCAN_DEFAULTS = (
    "seed",
    "parallel",
    "max_concurrency",
    "return_exception",
    "target_mode",
)


def test_resolve_scan_options_matches_for_identical_shared_kwargs():
    quality_opts = resolve_scan_options(
        max_scenarios=20,
        seed=7,
        group_by="custom",
        parallel=False,
        max_concurrency=8,
        return_exception=True,
    )
    vulnerability_opts = resolve_scan_options(
        max_scenarios=20,
        seed=7,
        group_by="custom",
        parallel=False,
        max_concurrency=8,
        return_exception=True,
        commercial_use=False,
    )

    assert quality_opts == vulnerability_opts


def test_scan_entrypoints_expose_shared_explicit_kwargs():
    quality_params = inspect.signature(quality_scan).parameters
    vulnerability_params = inspect.signature(vulnerability_scan).parameters

    for name in SHARED_SCAN_PARAMETERS:
        assert name in quality_params
        assert name in vulnerability_params

    for name in SHARED_SCAN_DEFAULTS:
        assert quality_params[name].default == vulnerability_params[name].default

    assert quality_params["group_by"].default == "component"
    assert vulnerability_params["group_by"].default == "threat-type"

    assert "knowledge_base" in quality_params
    assert "commercial_use" in vulnerability_params
    assert "knowledge_base" not in vulnerability_params
    assert "commercial_use" not in quality_params


def test_scan_entrypoints_require_keyword_only_options_after_languages():
    """Shared options (and scan-specific ones) must not bind positionally.

    Prevents legacy ``vulnerability_scan(target, desc, langs, "singleturn")``
    from silently binding ``target_mode`` into ``max_scenarios``.
    """
    quality_params = inspect.signature(quality_scan).parameters
    vulnerability_params = inspect.signature(vulnerability_scan).parameters

    for name in SHARED_SCAN_PARAMETERS:
        assert quality_params[name].kind == inspect.Parameter.KEYWORD_ONLY
        assert vulnerability_params[name].kind == inspect.Parameter.KEYWORD_ONLY

    assert quality_params["knowledge_base"].kind == inspect.Parameter.KEYWORD_ONLY
    assert vulnerability_params["commercial_use"].kind == inspect.Parameter.KEYWORD_ONLY

    target = object()
    description = "desc"
    languages = ["en"]

    with pytest.raises(TypeError):
        inspect.signature(vulnerability_scan).bind(
            target, description, languages, "singleturn"
        )

    with pytest.raises(TypeError):
        inspect.signature(quality_scan).bind(target, description, languages, ["doc"])


@pytest.mark.parametrize(
    ("scan", "generators", "default"),
    [
        (vulnerability_scan, VULNERABILITY_GENERATORS, VULNERABILITY_DEFAULT),
        (quality_scan, QUALITY_GENERATORS, QUALITY_DEFAULT),
    ],
)
async def test_default_budget_is_about_five_per_generator(
    scan: Callable[..., object], generators: Collection[object], default: int
):
    assert inspect.signature(scan).parameters["max_scenarios"].default == default
    assert default == 5 * len(generators)

    shares: list[int] = []

    class Recording(ScenarioGenerator):
        @override
        async def generate_scenario(
            self,
            context: ScenarioContext,
            max_scenarios: int | None = None,
            rng: np.random.Generator | None = None,
            target_mode: TargetMode = DEFAULT_TARGET_MODE,
        ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
            assert max_scenarios is not None
            shares.append(max_scenarios)
            return []

    _ = await generate_suite(
        "agent",
        generators=[Recording() for _ in generators],
        max_scenarios=default,
    )

    assert sum(shares) == default
    assert sum(shares) / len(shares) == 5
