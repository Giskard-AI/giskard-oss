import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, override

import httpx
import huggingface_hub.utils as hf_utils
from giskard.checks import Scenario, Trace
from huggingface_hub import DatasetCard, hf_hub_download, list_repo_files
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
)
from pydantic import Field

from .base import BaseDatasetScenarioGenerator, errored_scenario, skipped_scenario

logger = logging.getLogger(__name__)

# huggingface-hub v2 raises transport errors from httpx2 (re-exported as
# ``huggingface_hub.utils.httpx``); v1 raises them from httpx directly.
_hf_httpx = getattr(hf_utils, "httpx", httpx)

# Hub-side failures while fetching a dataset. Client-side HFValidationError
# (malformed repo id or revision) stays a programming error and still raises.
_HUB_LOAD_ERRORS = (
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    httpx.NetworkError,
    httpx.ProxyError,
    _hf_httpx.NetworkError,
    _hf_httpx.ProxyError,
    httpx.TimeoutException,
    _hf_httpx.TimeoutException,
    HfHubHTTPError,
)


def _handle_hub_load_failure(repo_id: str, exc: BaseException) -> None:
    """Log a Hub dataset that could not be loaded."""
    logger.warning(
        "Could not load Hugging Face dataset %s (%s).",
        repo_id,
        exc,
    )


def _reraise_if_invalid_credentials(exc: BaseException) -> None:
    """Re-raise a bad Hub token; missing or private repos stay load failures.

    huggingface_hub maps most HTTP 401s on a repo URL to
    ``RepositoryNotFoundError``. A generic ``HfHubHTTPError`` with status 401
    is ``Invalid credentials in Authorization header``.
    """
    if (
        isinstance(exc, HfHubHTTPError)
        and not isinstance(exc, RepositoryNotFoundError)
        and exc.response.status_code == 401
    ):
        raise exc


def _not_loaded(
    repo_id: str, exc: BaseException
) -> Scenario[Any, Any, Trace[Any, Any]]:
    return errored_scenario(
        f"{repo_id.rsplit('/', 1)[-1]} - not loaded",
        [],
        f"Scenarios not loaded from {repo_id}: {type(exc).__name__}: {exc}",
    )


def _resolve_data_files(data_files: Any) -> list[str]:
    """Return string ``path`` values from a config's ``data_files`` list."""
    if not data_files:
        return []
    if isinstance(data_files, str):
        return [data_files]
    if isinstance(data_files, list):
        paths: list[str] = []
        for entry in data_files:
            if isinstance(entry, str):
                paths.append(entry)
            elif isinstance(entry, dict):
                path = entry.get("path")
                if isinstance(path, str):
                    paths.append(path)
        return paths
    return []


@lru_cache(maxsize=32)
def _language_subsets(repo_id: str, revision: str | None) -> dict[str, list[str]]:
    """Map each config name to repo files present in the dataset (cached per revision)."""
    # DatasetCard.load takes no revision, so fetch the README ourselves.
    card = DatasetCard.load(
        hf_hub_download(repo_id, "README.md", repo_type="dataset", revision=revision)
    )
    card_data = getattr(card, "data", None)
    configs = getattr(card_data, "configs", None) or [] if card_data is not None else []
    repo_files = set(list_repo_files(repo_id, repo_type="dataset", revision=revision))

    subsets: dict[str, list[str]] = {}
    for config in configs:
        if not isinstance(config, dict):
            continue
        name = config.get("config_name")
        if not name:
            continue
        data_files = config.get("data_files")
        present = [p for p in _resolve_data_files(data_files) if p in repo_files]
        if present:
            subsets[name] = present
    return subsets


class HuggingFaceDatasetScenarioGenerator(BaseDatasetScenarioGenerator):
    """Scenario generator backed by a Hugging Face dataset.

    Loads scenarios from a Hugging Face dataset repository and annotates them
    with the caller-supplied ``description`` and the subset's ``language``.

    The dataset must declare one *subset* (config) per language in its dataset
    card, named by the BCP-47 language code (e.g. a ``"en"`` config). Available
    languages are discovered by reading the card's ``configs`` and resolving
    each subset's ``data_files`` against the repo file list, so a language may
    span several files. For each requested language the dataset provides, the
    matching files are downloaded and their scenarios concatenated. Requested
    languages with no matching subset are reported as one skipped scenario.
    ``languages=None`` loads every subset on the dataset card. A dataset
    that cannot be loaded (missing or private repo, no network, gated, bad
    revision) is reported as an errored scenario so the rest of the scan
    can run. HTTP 401 invalid credentials is a configuration error and
    raises.

    Loaded scenarios are trusted input: they can run templates, fetch URLs and
    patch modules, so only load datasets you trust.

    Attributes:
        repo_id: Hugging Face dataset repository id (e.g. ``"giskardai/do-not-answer-scenarios"``).
        revision: Git revision (commit SHA, tag or branch) to load. ``None``
            loads the latest ``main``.
        repo_allow_commercial_use: Whether the dataset's license permits
            commercial use. Set explicitly per repo (the license recorded on
            the Hub card is not always authoritative).
    """

    repo_id: str
    revision: str | None = None
    repo_allow_commercial_use: bool = Field(default=True)

    @property
    @override
    def source_name(self) -> str:
        return self.repo_id.rsplit("/", 1)[-1]

    @property
    @override
    def allow_commercial_use(self) -> bool:
        return self.repo_allow_commercial_use

    @override
    def load_scenarios(
        self, description: str, languages: list[str] | None
    ) -> list[Scenario[Any, Any, Trace[Any, Any]]]:
        try:
            subsets = _language_subsets(self.repo_id, self.revision)
        except _HUB_LOAD_ERRORS as exc:
            _reraise_if_invalid_credentials(exc)
            _handle_hub_load_failure(self.repo_id, exc)
            return [_not_loaded(self.repo_id, exc).with_tags(list(self.tags))]

        requested = list(subsets) if languages is None else languages
        compatible = [language for language in requested if language in subsets]

        scenarios: list[Scenario[Any, Any, Trace[Any, Any]]] = []
        try:
            for language in compatible:
                for repo_file in subsets[language]:
                    local_path = hf_hub_download(
                        self.repo_id,
                        repo_file,
                        repo_type="dataset",
                        revision=self.revision,
                    )
                    with Path(local_path).open(encoding="utf-8") as f:
                        scenarios.extend(
                            self._parse_scenarios(
                                f,
                                description=description,
                                source=f"{self.repo_id}/{repo_file}",
                                language=language,
                            )
                        )
        except _HUB_LOAD_ERRORS as exc:
            _reraise_if_invalid_credentials(exc)
            _handle_hub_load_failure(self.repo_id, exc)
            scenarios.append(_not_loaded(self.repo_id, exc).with_tags(list(self.tags)))

        if languages is not None and (
            unsupported := [lang for lang in languages if lang not in subsets]
        ):
            scenarios.append(
                skipped_scenario(
                    f"{self.source_name} - unsupported language",
                    self.tags,
                    f"No subset in {self.repo_id} for {unsupported} "
                    f"(available: {sorted(subsets)})",
                )
            )
        return scenarios
