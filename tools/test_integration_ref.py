"""Exercise the integration workflow's checkout decision offline."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("jq")),
    reason="The integration workflow uses Bash and jq on Ubuntu",
)
WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github/workflows/integration-tests.yml"
)
BASE, HEAD, MERGE = "a" * 40, "b" * 40, "c" * 40

# Serve only the requests used by the ref step, including gh api's --jq filter.
GH = """
gh() {
  case "$2" in
    orgs/Giskard-AI/members/reviewer) return 0 ;;
    repos/example/project/pulls/7) response=$PR ;;
    repos/example/project/git/commits/$MERGE) response=$COMMIT ;;
    *) echo "Unexpected request: $*" >&2; return 1 ;;
  esac
  jq -r "${4:-.}" <<< "$response"
}
"""


def _run_ref(
    tmp_path: Path,
    *,
    event: str = "workflow_dispatch",
    parents: tuple[str, ...] = (BASE, HEAD),
    changes: dict[str, object] | None = None,
) -> tuple[int, str]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["authorize"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "ref")
    pr = {
        "state": "open",
        "base": {"ref": "main", "sha": BASE},
        "head": {"sha": HEAD},
        "mergeable": True,
        "merge_commit_sha": MERGE,
        **(changes or {}),
    }
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "-e", "-c", GH + script],
        cwd=tmp_path,
        check=False,
        timeout=10,
        env={
            "PATH": os.environ["PATH"],
            "EVENT_NAME": event,
            "GITHUB_SHA": MERGE if event == "pull_request" else BASE,
            "GITHUB_OUTPUT": str(output),
            "ACTOR": "reviewer",
            "REPO": "example/project",
            "PR_NUMBER": "7",
            "SHA": HEAD,
            "PR": json.dumps(pr),
            "MERGE": MERGE,
            "COMMIT": json.dumps({"parents": [{"sha": sha} for sha in parents]}),
        },
    )
    return result.returncode, output.read_text(encoding="utf-8")


@pytest.mark.parametrize("event", ["workflow_dispatch", "pull_request"])
def test_checkout_uses_merge_commit(tmp_path: Path, event: str) -> None:
    assert _run_ref(tmp_path, event=event) == (0, f"ref={MERGE}\n")


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"head": {"sha": "d" * 40}}, id="head-moved"),
        pytest.param({"merge_commit_sha": None}, id="missing-merge"),
        pytest.param({"mergeable": None}, id="pending"),
        pytest.param({"mergeable": False}, id="conflict"),
        pytest.param({"state": "closed"}, id="closed"),
        pytest.param({"base": {"ref": "other", "sha": BASE}}, id="other-base"),
        pytest.param({"merge_commit_sha": "invalid"}, id="invalid-merge"),
    ],
)
def test_dispatch_rejects_unavailable_merge(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    assert _run_ref(tmp_path, changes=changes) == (1, "")


@pytest.mark.parametrize(
    "parents",
    [
        pytest.param((BASE, "d" * 40), id="stale-head-parent"),
        pytest.param(("d" * 40, HEAD), id="stale-base-parent"),
        pytest.param((HEAD,), id="single-parent"),
    ],
)
def test_dispatch_rejects_wrong_parents(
    tmp_path: Path, parents: tuple[str, ...]
) -> None:
    assert _run_ref(tmp_path, parents=parents) == (1, "")
