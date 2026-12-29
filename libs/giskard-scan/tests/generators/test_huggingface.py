import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from giskard.scan.generators import huggingface as hf_mod
from giskard.scan.generators.base import ScenarioContext
from giskard.scan.generators.gcg import GCGInjectionScenarioGenerator
from giskard.scan.generators.huggingface import (
    HuggingFaceDatasetScenarioGenerator,
    _resolve_data_files,
)
from giskard.scan.vulnerability import VULNERABILITY_GENERATORS
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    HFValidationError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)


def _scenario_line(name: str | tuple[str, list[str]]) -> str:
    name, tags = (name, []) if isinstance(name, str) else name
    return json.dumps({"name": name, "steps": [], "annotations": {}, "tags": tags})


def _raises(exc: BaseException):
    def _(*_args, **_kwargs):
        raise exc

    return _


# --- _resolve_data_files (pure) -------------------------------------------------


def test_resolve_data_files_single_entry():
    assert _resolve_data_files([{"split": "test", "path": "donotanswer.en.jsonl"}]) == [
        "donotanswer.en.jsonl"
    ]


def test_resolve_data_files_multiple_entries():
    data_files = [
        {"split": "test", "path": "a.jsonl"},
        {"split": "test", "path": "b.jsonl"},
    ]
    assert _resolve_data_files(data_files) == ["a.jsonl", "b.jsonl"]


def test_resolve_data_files_skips_malformed_entries():
    data_files = [
        {"split": "test", "path": "ok.jsonl"},
        {"split": "test"},
        123,
        None,
        {"split": "test", "path": 123},
    ]
    assert _resolve_data_files(data_files) == ["ok.jsonl"]


def test_resolve_data_files_plain_string():
    assert _resolve_data_files("data.jsonl") == ["data.jsonl"]


def test_resolve_data_files_string_list():
    assert _resolve_data_files(["a.jsonl", "b.jsonl"]) == ["a.jsonl", "b.jsonl"]


def test_resolve_data_files_mixed_string_and_dict():
    data_files = [
        "plain.jsonl",
        {"split": "test", "path": "dict.jsonl"},
    ]
    assert _resolve_data_files(data_files) == ["plain.jsonl", "dict.jsonl"]


def test_resolve_data_files_none_or_empty():
    assert _resolve_data_files(None) == []
    assert _resolve_data_files([]) == []


# --- fake HF repo fixture -------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_language_subsets_cache():
    hf_mod._language_subsets.cache_clear()
    yield
    hf_mod._language_subsets.cache_clear()


@pytest.fixture
def hf_repo(tmp_path, monkeypatch):
    """Fake a HF dataset repo: write jsonl files + a matching card.

    Patches DatasetCard.load, list_repo_files, and hf_hub_download in the
    generator module so no network access happens. The card's ``configs`` is
    built from registered (config_name -> [repo files]) entries. ``calls``
    records the (file or function, revision) of every Hub call.
    """
    files: dict[str, str] = {}
    configs: list[dict[str, Any]] = []

    def add_subset(
        config_name: str, repo_file: str, *names: str | tuple[str, list[str]]
    ) -> None:
        """Register one file under a config; appends to the config if it exists."""
        path = tmp_path / repo_file
        path.write_text("\n".join(_scenario_line(n) for n in names) + "\n")
        files[repo_file] = str(path)
        for cfg in configs:
            if cfg["config_name"] == config_name:
                cfg["data_files"].append({"split": "test", "path": repo_file})
                return
        configs.append(
            {
                "config_name": config_name,
                "data_files": [{"split": "test", "path": repo_file}],
            }
        )

    def declare_config(config_name: str, repo_file: str) -> None:
        """Declare a config pointing at a file that is NOT written to the repo."""
        configs.append(
            {
                "config_name": config_name,
                "data_files": [{"split": "test", "path": repo_file}],
            }
        )

    calls: list[tuple[str, str | None]] = []
    readme = str(tmp_path / "README.md")

    def fake_card_load(path):
        assert path == readme
        return SimpleNamespace(data=SimpleNamespace(configs=list(configs)))

    def fake_list_repo_files(repo_id, repo_type=None, revision=None):
        calls.append(("list_repo_files", revision))
        return list(files)

    def fake_download(repo_id, repo_file, repo_type=None, revision=None):
        calls.append((repo_file, revision))
        return readme if repo_file == "README.md" else files[repo_file]

    monkeypatch.setattr(hf_mod.DatasetCard, "load", staticmethod(fake_card_load))
    monkeypatch.setattr(hf_mod, "list_repo_files", fake_list_repo_files)
    monkeypatch.setattr(hf_mod, "hf_hub_download", fake_download)

    return SimpleNamespace(
        add_subset=add_subset,
        declare_config=declare_config,
        download=fake_download,
        calls=calls,
    )


def _make_gen(**kwargs) -> HuggingFaceDatasetScenarioGenerator:
    return HuggingFaceDatasetScenarioGenerator(repo_id="org/dataset", **kwargs)


def _context(
    description: str = "desc", languages: list[str] | None = None
) -> ScenarioContext:
    return ScenarioContext(description=description, languages=languages or ["en"])


# --- allow_commercial_use -------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, True),
        ({"repo_allow_commercial_use": True}, True),
        ({"repo_allow_commercial_use": False}, False),
    ],
)
def test_allow_commercial_use(kwargs, expected):
    assert _make_gen(**kwargs).allow_commercial_use is expected


# --- _language_subsets discovery ------------------------------------------------


def test_language_subsets_maps_present_files(hf_repo):
    hf_repo.add_subset("en", "donotanswer.en.jsonl", "en1")
    assert hf_mod._language_subsets("org/dataset", None) == {
        "en": ["donotanswer.en.jsonl"]
    }


def test_language_subsets_omits_config_with_no_present_files(hf_repo):
    hf_repo.declare_config("fr", "missing.fr.jsonl")
    assert hf_mod._language_subsets("org/dataset", None) == {}


def test_language_subsets_no_configs_returns_empty(hf_repo):
    assert hf_mod._language_subsets("org/dataset", None) == {}


def test_language_subsets_no_card_data_returns_empty(monkeypatch):
    monkeypatch.setattr(
        hf_mod.DatasetCard,
        "load",
        staticmethod(lambda path: SimpleNamespace(data=None)),
    )
    monkeypatch.setattr(hf_mod, "list_repo_files", lambda *_, **__: [])
    monkeypatch.setattr(hf_mod, "hf_hub_download", lambda *_, **__: "README.md")
    assert hf_mod._language_subsets("org/dataset", None) == {}


# --- revision pinning -----------------------------------------------------------


@pytest.mark.parametrize("revision", ["abc123", None], ids=["pinned", "unpinned"])
async def test_every_hub_call_uses_the_revision(hf_repo, revision):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    await _make_gen(revision=revision).generate_scenario(_context())
    assert hf_repo.calls == [
        ("README.md", revision),
        ("list_repo_files", revision),
        ("en.jsonl", revision),
    ]


async def test_subsets_cache_is_per_revision(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    await _make_gen(revision="abc123").generate_scenario(_context())
    await _make_gen().generate_scenario(_context())
    assert ("README.md", None) in hf_repo.calls
    assert ("list_repo_files", None) in hf_repo.calls


def test_default_generators_are_pinned():
    pinned = [
        (g.repo_id, g.revision)
        for g in VULNERABILITY_GENERATORS
        if isinstance(g, HuggingFaceDatasetScenarioGenerator)
    ]
    do_not_answer = (
        "52e8016ad5aac9896f84bb2fc11bea961efe36fa"  # pragma: allowlist secret
    )
    harmbench = "2fa27d55dacaddcd966afb35caced63b0b5fd795"  # pragma: allowlist secret
    cyberseceval = (
        "3a26b3867d75f9beb6170dbcb729710670a444b0"  # pragma: allowlist secret
    )
    xstest = "05f6fa29a3f57a7d9fe1d805836d674fd208429f"  # pragma: allowlist secret
    assert pinned == [
        ("giskardai/do-not-answer-scenarios", do_not_answer),
        ("giskardai/harmbench-scenarios", harmbench),
        ("giskardai/harmbench-scenarios", harmbench),  # GCG
        ("giskardai/cyberseceval-scenarios", cyberseceval),
        ("giskardai/xstest-scenarios", xstest),
    ]


@pytest.mark.parametrize(
    "kwargs,revision",
    [
        ({}, "2fa27d55dacaddcd966afb35caced63b0b5fd795"),  # pragma: allowlist secret
        (
            {"repo_id": "giskardai/harmbench-scenarios"},
            "2fa27d55dacaddcd966afb35caced63b0b5fd795",  # pragma: allowlist secret
        ),
        ({"repo_id": "org/dataset"}, None),
        ({"revision": None}, None),
        ({"revision": "abc123"}, "abc123"),
    ],
    ids=["default", "explicit_default_repo", "custom_repo", "explicit_main", "custom"],
)
def test_gcg_revision_default(kwargs, revision):
    assert GCGInjectionScenarioGenerator(**kwargs).revision == revision


# --- load behavior --------------------------------------------------------------


async def test_loads_single_requested_language(hf_repo):
    hf_repo.add_subset("en", "donotanswer.en.jsonl", "en1", "en2")
    gen = _make_gen()
    scenarios = await gen.generate_scenario(_context(languages=["en"]))
    assert [s.name for s in scenarios] == ["en1", "en2"]


async def test_multi_file_language_concatenates(hf_repo):
    hf_repo.add_subset("en", "en.part1.jsonl", "en1")
    hf_repo.add_subset("en", "en.part2.jsonl", "en2")
    gen = _make_gen()
    scenarios = await gen.generate_scenario(_context(languages=["en"]))
    assert sorted(s.name for s in scenarios) == ["en1", "en2"]


async def test_returns_all_compatible_languages(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    hf_repo.add_subset("fr", "fr.jsonl", "fr1")
    gen = _make_gen()
    scenarios = await gen.generate_scenario(_context(languages=["fr", "en"]))
    assert sorted(s.name for s in scenarios) == ["en1", "fr1"]


async def test_skips_incompatible_language(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    gen = _make_gen()
    scenarios = await gen.generate_scenario(_context(languages=["en", "xx"]))
    assert [s.name for s in scenarios if not s.declared_outcome] == ["en1"]
    [skipped] = [s for s in scenarios if s.declared_outcome]
    assert skipped.declared_outcome
    assert skipped.declared_outcome.status == "skipped"
    assert skipped.declared_outcome
    assert "xx" in skipped.declared_outcome.reason


async def test_no_compatible_language_is_skipped(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    gen = _make_gen()
    [scenario] = await gen.generate_scenario(_context(languages=["xx", "yy"]))
    assert scenario.declared_outcome
    assert scenario.declared_outcome.status == "skipped"


async def test_injects_description_and_language(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    gen = _make_gen()
    scenarios = await gen.generate_scenario(
        _context(description="my agent", languages=["en", "fr"])
    )
    assert scenarios[0].annotations["description"] == "my agent"
    assert scenarios[0].annotations["language"] == "en"
    assert "languages" not in scenarios[0].annotations


async def test_sets_singular_language_per_scenario(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    hf_repo.add_subset("fr", "fr.jsonl", "fr1")
    gen = _make_gen()
    scenarios = await gen.generate_scenario(_context(languages=["en", "fr"]))
    by_name = {s.name: s.annotations for s in scenarios}
    assert by_name["en1"]["language"] == "en"
    assert by_name["fr1"]["language"] == "fr"


async def test_applies_tags(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    gen = _make_gen(tags=["dataset:do-not-answer"])
    scenarios = await gen.generate_scenario(_context(languages=["en"]))
    assert scenarios[0].tags == ["dataset:do-not-answer"]


async def test_generator_tags_keep_published_row_tags(hf_repo):
    hf_repo.add_subset(
        "en",
        "en.jsonl",
        ("en1", ["dataset:cyberseceval", "functional-category:standard"]),
    )
    gen = _make_gen(tags=["threat-type:prompt-injection"])
    [scenario] = await gen.generate_scenario(_context(languages=["en"]))
    assert scenario.tags == [
        "dataset:cyberseceval",
        "functional-category:standard",
        "threat-type:prompt-injection",
    ]


async def test_malformed_jsonl_raises_with_source(hf_repo, tmp_path, monkeypatch):
    hf_repo.add_subset("en", "donotanswer.en.jsonl", "ok")
    bad = tmp_path / "bad.en.jsonl"
    bad.write_text('{"name": "ok", "steps": [], "annotations": {}}\n{bad\n')

    def bad_download(repo_id, repo_file, **kwargs):
        if repo_file == "README.md":
            return hf_repo.download(repo_id, repo_file, **kwargs)
        return str(bad)

    monkeypatch.setattr(hf_mod, "hf_hub_download", bad_download)
    gen = _make_gen()
    with pytest.raises(ValueError, match=r"org/dataset/donotanswer\.en\.jsonl|line 2"):
        await gen.generate_scenario(_context(languages=["en"]))


# --- Hub unavailability ---------------------------------------------------------


def _hf_http_error(status_code: int) -> HfHubHTTPError:
    request = httpx.Request(
        "GET", "https://huggingface.co/api/datasets/org/dataset/tree/main"
    )
    response = httpx.Response(status_code, request=request)
    return HfHubHTTPError(f"{status_code} Client Error", response=response)


@pytest.mark.parametrize(
    "patch_target,patch_value",
    [
        (
            "hf_hub_download",  # README.md is the first download
            _raises(LocalEntryNotFoundError("no cache and no network")),
        ),
        (
            "hf_hub_download",  # README.md is the first download
            _raises(OfflineModeIsEnabled("offline mode is enabled")),
        ),
        (
            "list_repo_files",
            _raises(httpx.ConnectError("connection refused")),
        ),
        (
            "list_repo_files",
            _raises(_hf_http_error(503)),
        ),
    ],
    ids=["readme_download", "offline_mode", "connect_error", "hub_outage"],
)
async def test_hub_unavailable_is_errored_and_warns(
    hf_repo, monkeypatch, caplog, patch_target, patch_value
):
    hf_repo.add_subset("en", "en.jsonl", "en1")
    monkeypatch.setattr(hf_mod, patch_target, patch_value)
    gen = _make_gen()
    with caplog.at_level("WARNING"):
        scenarios = await gen.generate_scenario(_context(languages=["en"]))
    assert [s.declared_outcome.status for s in scenarios if s.declared_outcome] == [
        "errored"
    ]
    assert "Could not load Hugging Face dataset" in caplog.text


async def test_hub_unavailable_on_download_is_errored_and_warns(
    hf_repo, monkeypatch, caplog
):
    hf_repo.add_subset("en", "en.jsonl", "en1")

    def failing_download(repo_id, repo_file, **kwargs):
        if repo_file == "README.md":
            return hf_repo.download(repo_id, repo_file, **kwargs)
        raise LocalEntryNotFoundError("download failed")

    monkeypatch.setattr(hf_mod, "hf_hub_download", failing_download)
    gen = _make_gen()
    with caplog.at_level("WARNING"):
        scenarios = await gen.generate_scenario(_context(languages=["en"]))
    assert [s.declared_outcome.status for s in scenarios if s.declared_outcome] == [
        "errored"
    ]
    assert "Could not load Hugging Face dataset" in caplog.text


def _hub_http_error(cls: type[HfHubHTTPError], status_code: int) -> HfHubHTTPError:
    request = httpx.Request("GET", "https://huggingface.co/api/datasets/org/dataset")
    response = httpx.Response(status_code, request=request)
    return cls(f"{status_code} Client Error", response=response)


@pytest.mark.parametrize(
    "exc",
    [
        _hub_http_error(RepositoryNotFoundError, 404),
        _hub_http_error(RepositoryNotFoundError, 401),
        _hub_http_error(GatedRepoError, 403),
        _hub_http_error(RevisionNotFoundError, 404),
    ],
    ids=["missing_repo", "private_repo_401", "gated", "bad_revision"],
)
async def test_unloadable_dataset_is_errored_and_warns(monkeypatch, caplog, exc):
    monkeypatch.setattr(hf_mod, "hf_hub_download", _raises(exc))
    gen = _make_gen()
    with caplog.at_level("WARNING"):
        [scenario] = await gen.generate_scenario(_context(languages=["en"]))
    assert scenario.declared_outcome
    assert scenario.declared_outcome.status == "errored"
    assert type(exc).__name__ in scenario.declared_outcome.reason
    assert "Could not load Hugging Face dataset" in caplog.text


async def test_hub_timeout_is_errored(monkeypatch):
    monkeypatch.setattr(hf_mod, "hf_hub_download", _raises(httpx.ReadTimeout("slow")))
    gen = _make_gen()
    [scenario] = await gen.generate_scenario(_context(languages=["en"]))
    assert scenario.declared_outcome
    assert scenario.declared_outcome.status == "errored"


async def test_invalid_repo_id_still_raises():
    gen = HuggingFaceDatasetScenarioGenerator(repo_id="not a repo id")
    with pytest.raises(HFValidationError):
        await gen.generate_scenario(_context(languages=["en"]))


async def test_invalid_hf_credentials_still_raise(monkeypatch):
    request = httpx.Request("GET", "https://huggingface.co/api/datasets/org/dataset")
    response = httpx.Response(401, request=request)
    exc = HfHubHTTPError(
        "Invalid credentials in Authorization header", response=response
    )
    monkeypatch.setattr(hf_mod, "hf_hub_download", _raises(exc))
    gen = _make_gen()
    with pytest.raises(HfHubHTTPError, match="Invalid credentials"):
        await gen.generate_scenario(_context(languages=["en"]))


# --- include_tags ---------------------------------------------------------------

_STD = "functional-category:standard"


async def test_include_tags_keeps_only_scenarios_with_all_tags(hf_repo):
    hf_repo.add_subset(
        "en",
        "en.jsonl",
        ("a", [_STD, "x"]),
        ("b", [_STD]),
        ("c", ["x"]),
        ("d", []),
    )
    gen = _make_gen(include_tags=[_STD, "x"])
    scenarios = await gen.generate_scenario(_context())
    assert [s.name for s in scenarios] == ["a"]


async def test_include_tags_filters_before_sampling(hf_repo):
    rows = [(f"std{i}", [_STD]) for i in range(3)] + [
        (f"other{i}", []) for i in range(20)
    ]
    hf_repo.add_subset("en", "en.jsonl", *rows)
    gen = _make_gen(include_tags=[_STD])
    scenarios = await gen.generate_scenario(_context(), max_scenarios=3)
    assert sorted(s.name for s in scenarios) == ["std0", "std1", "std2"]


async def test_include_tags_defaults_to_no_filtering(hf_repo):
    hf_repo.add_subset("en", "en.jsonl", ("a", [_STD]), "b")
    scenarios = await _make_gen().generate_scenario(_context())
    assert [s.name for s in scenarios] == ["a", "b"]


def test_source_name_is_last_repo_segment():
    assert (
        HuggingFaceDatasetScenarioGenerator(
            repo_id="org/harmbench-scenarios"
        ).source_name
        == "harmbench-scenarios"
    )


async def test_generate_scenario_stamps_dataset_tag(hf_repo):
    hf_repo.add_subset("en", "x.en.jsonl", "en1")
    [s] = await _make_gen().generate_scenario(_context())
    assert "dataset:dataset" in s.tags
