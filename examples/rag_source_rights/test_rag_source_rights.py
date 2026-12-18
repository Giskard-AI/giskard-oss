"""Offline example: provider-neutral source-rights evidence checks for RAG.

A RAG system can attach evidence about a retrieved source (for example a signed,
timestamped receipt) to each document it returns. This example shows how to
evaluate that evidence with a custom Giskard check **per retrieved document**,
without depending on a particular evidence provider or making a legal decision.

The check reports a failure when an external public-web source has no evidence,
when the evidence does not match the source URL or intended purpose, when its
status is unknown or conflicting, or when it is stale. Internal sources are
ignored. Every verdict is an evaluation signal, not a clearance decision.

Run offline with::

    uv run pytest examples/rag_source_rights -q
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, override

from giskard.checks import Check, CheckResult, Interaction, Scenario, Trace
from giskard.checks.core.extraction import JSONPathStr, NoMatch, provided_or_resolve
from pydantic import BaseModel, Field, ValidationError

EXPECTED_PURPOSE = "academic-research"
EXTERNAL_URL_PREFIXES = ("http://", "https://")


class SourceEvidence(BaseModel):
    """A provider-neutral observation about a source's rights metadata."""

    provider: str = Field(description="Informational name of the evidence provider.")
    source_url: str = Field(description="Public URL the observation was made for.")
    intended_purpose: str = Field(description="Purpose declared by the observation.")
    observed_at: datetime = Field(description="Timezone-aware observation timestamp.")
    digest: str | None = Field(default=None, description="Optional source digest.")
    status: Literal["verified", "unknown", "conflicting"] = Field(
        default="verified",
        description="Whether the provider could verify the observation.",
    )


class RetrievedDocument(BaseModel):
    """A document returned by a RAG retriever, with optional evidence attached."""

    url: str
    text: str
    evidence: SourceEvidence | None = None


def _as_document(value: Any) -> RetrievedDocument | None:
    """Accept model instances or serialized dicts from the trace."""
    if isinstance(value, RetrievedDocument):
        return value
    if isinstance(value, dict):
        try:
            return RetrievedDocument.model_validate(value)
        except ValidationError:
            return None
    return None


def _evidence_issue(
    document: RetrievedDocument,
    expected_purpose: str,
    max_age: timedelta,
    now: datetime,
) -> str | None:
    """Return a human-readable reason when evidence is not usable, else None."""
    evidence = document.evidence
    if evidence is None:
        return "missing evidence for external public-web source"
    if evidence.status != "verified":
        return (
            f"evidence status is '{evidence.status}' and is not treated as permission"
        )
    if evidence.source_url != document.url:
        return (
            f"receipt URL '{evidence.source_url}' does not match "
            f"document URL '{document.url}'"
        )
    if evidence.intended_purpose != expected_purpose:
        return (
            f"receipt purpose '{evidence.intended_purpose}' does not match "
            f"expected purpose '{expected_purpose}'"
        )
    observed_at = evidence.observed_at
    if observed_at.tzinfo is None:
        return "evidence timestamp is timezone-naive"
    age = now - observed_at
    if age < timedelta(0):
        return "evidence timestamp is in the future"
    if age > max_age:
        return f"evidence is stale ({age}); maximum accepted age is {max_age}"
    return None


@Check.register("example_source_rights_evidence")
class SourceRightsEvidenceCheck(Check[Any, Any, Trace[Any, Any]]):
    """Check source-rights evidence on each external retrieved document.

    Parameters
    ----------
    documents_key : str
        JSONPath to the retrieved documents in the trace.
    expected_purpose : str
        Purpose that every evidence receipt must declare.
    max_age : timedelta
        Maximum accepted age of an evidence observation.
    """

    documents_key: JSONPathStr = Field(
        default="trace.last.outputs.documents",
        description="JSONPath expression pointing to the retrieved documents.",
    )
    expected_purpose: str = Field(
        default=EXPECTED_PURPOSE,
        description="Intended purpose that each evidence receipt must declare.",
    )
    max_age: timedelta = Field(
        default=timedelta(days=30),
        description="Maximum accepted age of an evidence observation.",
    )

    @override
    async def run(self, trace: Trace[Any, Any]) -> CheckResult:
        """Evaluate evidence for every external document in the trace."""
        documents = provided_or_resolve(trace, key=self.documents_key)
        details: dict[str, Any] = {
            "documents_key": self.documents_key,
            "expected_purpose": self.expected_purpose,
            "max_age_seconds": self.max_age.total_seconds(),
        }

        if isinstance(documents, NoMatch):
            return CheckResult.error(
                message=f"No retrieved documents found at '{self.documents_key}'.",
                details=details,
            )
        if not isinstance(documents, list):
            return CheckResult.error(
                message=(
                    f"Expected a list of documents at '{self.documents_key}', "
                    f"got {type(documents).__name__}."
                ),
                details=details,
            )

        now = datetime.now(UTC)
        issues: list[dict[str, str]] = []
        checked = 0

        for index, raw_document in enumerate(documents):
            document = _as_document(raw_document)
            if document is None:
                issues.append(
                    {"index": str(index), "reason": "invalid document payload"}
                )
                continue
            if not document.url.startswith(EXTERNAL_URL_PREFIXES):
                continue

            checked += 1
            reason = _evidence_issue(document, self.expected_purpose, self.max_age, now)
            if reason is not None:
                issues.append(
                    {"index": str(index), "url": document.url, "reason": reason}
                )

        details["checked_external_documents"] = checked
        details["issues"] = issues

        if issues:
            return CheckResult.failure(
                message=(
                    f"Found {len(issues)} source-rights issue(s) across "
                    f"{checked} external retrieved document(s)."
                ),
                details=details,
            )
        return CheckResult.success(
            message=(
                f"All {checked} external retrieved document(s) have valid "
                "source-rights evidence."
            ),
            details=details,
        )


def rag_answer(inputs: str) -> dict[str, Any]:
    """Deterministic offline RAG target with evidence on external documents."""
    observed_at = datetime.now(UTC) - timedelta(days=1)
    return {
        "question": inputs,
        "answer": "Paris is the capital of France.",
        "documents": [
            RetrievedDocument(
                url="https://example.org/france",
                text="Paris is the capital of France.",
                evidence=SourceEvidence(
                    provider="example-provider",
                    source_url="https://example.org/france",
                    intended_purpose=EXPECTED_PURPOSE,
                    observed_at=observed_at,
                    digest="sha256:example",
                ),
            ).model_dump(),
            RetrievedDocument(
                url="internal://knowledge-base/france",
                text="Internal note about France.",
            ).model_dump(),
        ],
    }


async def main() -> None:
    """Run the example scenario end to end."""
    result = await (
        Scenario("rag_source_rights")
        .interact(inputs="What is the capital of France?", outputs=rag_answer)
        .check(
            SourceRightsEvidenceCheck(
                name="external sources carry valid evidence",
                expected_purpose=EXPECTED_PURPOSE,
            )
        )
        .run()
    )
    assert result.passed
    result.print_report()


def _trace(documents: list[Any]) -> Trace[Any, Any]:
    """Build a trace with a RAG-style outputs payload."""
    return Trace(
        interactions=[
            Interaction(
                inputs="What is the capital of France?",
                outputs={"answer": "Paris.", "documents": documents},
            )
        ]
    )


def _evidence(
    url: str,
    *,
    observed_at: datetime | None = None,
    status: Literal["verified", "unknown", "conflicting"] = "verified",
    intended_purpose: str = EXPECTED_PURPOSE,
) -> SourceEvidence:
    return SourceEvidence(
        provider="example-provider",
        source_url=url,
        intended_purpose=intended_purpose,
        observed_at=observed_at or datetime.now(UTC) - timedelta(days=1),
        status=status,
    )


def _document(url: str, evidence: SourceEvidence | None) -> dict[str, Any]:
    return RetrievedDocument(url=url, text="text", evidence=evidence).model_dump()


async def test_valid_external_evidence_passes() -> None:
    url = "https://example.org/a"
    result = await SourceRightsEvidenceCheck().run(
        _trace([_document(url, _evidence(url))])
    )
    assert result.passed, result.message
    assert result.details["checked_external_documents"] == 1
    assert result.details["issues"] == []


async def test_missing_evidence_on_external_source_fails() -> None:
    result = await SourceRightsEvidenceCheck().run(
        _trace([_document("https://example.org/a", None)])
    )
    assert result.failed
    assert result.details["issues"][0]["reason"] == (
        "missing evidence for external public-web source"
    )


async def test_unknown_and_conflicting_status_fail_closed() -> None:
    url = "https://example.org/a"
    for status in ("unknown", "conflicting"):
        result = await SourceRightsEvidenceCheck().run(
            _trace([_document(url, _evidence(url, status=status))])
        )
        assert result.failed
        assert "not treated as permission" in result.details["issues"][0]["reason"]


async def test_receipt_url_and_purpose_must_match() -> None:
    url = "https://example.org/a"
    wrong_url = _evidence("https://example.org/other")
    result = await SourceRightsEvidenceCheck().run(_trace([_document(url, wrong_url)]))
    assert result.failed
    assert "does not match document URL" in result.details["issues"][0]["reason"]

    wrong_purpose = _evidence(url, intended_purpose="advertising")
    result = await SourceRightsEvidenceCheck().run(
        _trace([_document(url, wrong_purpose)])
    )
    assert result.failed
    assert "does not match expected purpose" in result.details["issues"][0]["reason"]


async def test_stale_future_and_naive_timestamps_fail() -> None:
    url = "https://example.org/a"
    cases = (
        _evidence(url, observed_at=datetime.now(UTC) - timedelta(days=60)),
        _evidence(url, observed_at=datetime.now(UTC) + timedelta(hours=1)),
        _evidence(url, observed_at=datetime.now(UTC).replace(tzinfo=None)),
    )
    for evidence in cases:
        result = await SourceRightsEvidenceCheck().run(
            _trace([_document(url, evidence)])
        )
        assert result.failed
        assert result.details["issues"]


async def test_internal_sources_are_ignored() -> None:
    result = await SourceRightsEvidenceCheck().run(
        _trace([_document("internal://knowledge-base/a", None)])
    )
    assert result.passed, result.message
    assert result.details["checked_external_documents"] == 0


async def test_missing_documents_key_errors() -> None:
    trace = Trace(
        interactions=[Interaction(inputs="q", outputs={"answer": "no documents"})]
    )
    result = await SourceRightsEvidenceCheck().run(trace)
    assert result.errored


def test_check_serialization_round_trip() -> None:
    check = SourceRightsEvidenceCheck(
        name="rights",
        expected_purpose=EXPECTED_PURPOSE,
        max_age=timedelta(days=7),
    )
    restored = SourceRightsEvidenceCheck.model_validate(check.model_dump())
    assert restored == check


async def test_example_scenario_happy_path() -> None:
    await main()


if __name__ == "__main__":
    asyncio.run(main())
