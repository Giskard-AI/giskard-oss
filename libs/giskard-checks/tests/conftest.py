import importlib.util
import os

import giskard.checks.settings as settings_module
import pytest
from giskard.core import disable_telemetry

GISKARD_ENV_PREFIX = "GISKARD_"


@pytest.fixture(autouse=True)
def isolate_giskard_env(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    """Isolate tests from ambient ``GISKARD_*`` configuration.

    Removes every ``GISKARD_``-prefixed environment variable and disables the
    ``.env`` file lookup so that tests observe the built-in defaults regardless
    of the developer's local environment (see issue #2734).

    Tests that genuinely depend on the ambient environment can opt out with the
    ``uses_ambient_env`` marker.
    """
    if request.node.get_closest_marker("uses_ambient_env"):
        yield
        return

    for name in [k for k in os.environ if k.startswith(GISKARD_ENV_PREFIX)]:
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setitem(
        settings_module.GiskardChecksSettings.model_config, "env_file", None
    )
    yield


@pytest.fixture(autouse=True)
def reset_runtime_defaults():
    """Restore runtime defaults after each test."""
    original_generator = settings_module._default_generator
    original_backend = settings_module._default_backend
    original_judge = settings_module._default_judge
    original_cache = settings_module._settings_generator
    original_embedding = settings_module._default_embedding_model
    yield
    settings_module._default_generator = original_generator
    settings_module._default_backend = original_backend
    settings_module._default_judge = original_judge
    settings_module._settings_generator = original_cache
    settings_module._default_embedding_model = original_embedding


def pytest_configure(config: pytest.Config) -> None:
    """Disable telemetry for tests."""
    disable_telemetry()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add CLI toggle for integration tests."""
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run tests marked as integration.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip integration tests and optional-dependency doctests when needed."""
    if importlib.util.find_spec("regorus") is None:
        skip_rego_doctest = pytest.mark.skip(
            reason="regorus not installed (optional RegoPolicy dependency)"
        )
        for item in items:
            if item.nodeid.endswith(
                "rego_policy.py::giskard.checks.builtin.rego_policy.RegoPolicy"
            ):
                item.add_marker(skip_rego_doctest)

    if config.getoption("--run-integration"):
        return

    skip_integration = pytest.mark.skip(
        reason="Pass --run-integration to include integration tests."
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


def pytest_sessionfinish(session, exitstatus):
    # If no tests were collected, set the exit status to 0 to avoid failure.
    # This is a workaround for packages not having any functional tests.
    if exitstatus == 5:
        session.exitstatus = 0
