"""Unit tests for JSONPath validation in extraction.py."""

import pytest
from giskard.checks.core.extraction import (
    JSONPathStr,
    NoMatch,
    _validate_jsonpath_syntax,
    resolve,
)
from giskard.checks.core.interaction import Interaction, Trace
from pydantic import BaseModel, ValidationError


class TestValidateJsonpathSyntax:
    """Tests for the _validate_jsonpath_syntax validator function."""

    def test_valid_simple_path(self):
        assert _validate_jsonpath_syntax("trace.last.outputs") == "trace.last.outputs"

    def test_valid_index_path(self):
        assert (
            _validate_jsonpath_syntax("trace.interactions[-1].outputs")
            == "trace.interactions[-1].outputs"
        )

    def test_valid_wildcard_path(self):
        assert (
            _validate_jsonpath_syntax("trace.interactions[*].outputs")
            == "trace.interactions[*].outputs"
        )

    def test_valid_nested_path(self):
        assert (
            _validate_jsonpath_syntax("trace.last.metadata.context")
            == "trace.last.metadata.context"
        )

    def test_valid_metadata_reference(self):
        assert (
            _validate_jsonpath_syntax("trace.last.metadata.reference_text")
            == "trace.last.metadata.reference_text"
        )

    def test_syntax_error_unclosed_bracket(self):
        with pytest.raises(ValueError, match="Invalid JSONPath expression"):
            _validate_jsonpath_syntax("trace.last.outputs[")

    def test_syntax_error_double_bracket(self):
        with pytest.raises(ValueError, match="Invalid JSONPath expression"):
            _validate_jsonpath_syntax("trace.last.outputs[[")

    def test_missing_trace_prefix(self):
        with pytest.raises(ValueError, match="path must start with 'trace\\.'"):
            _validate_jsonpath_syntax("last.outputs")

    def test_root_typo(self):
        with pytest.raises(ValueError, match="path must start with 'trace\\.'"):
            _validate_jsonpath_syntax("tras.last.outputs")

    def test_empty_string_missing_prefix(self):
        with pytest.raises(ValueError, match="path must start with 'trace\\.'"):
            _validate_jsonpath_syntax("")

    def test_just_prefix_is_invalid(self):
        """JSONPath 'trace.' alone should fail parsing as it's incomplete."""
        with pytest.raises(ValueError, match="Invalid JSONPath expression"):
            _validate_jsonpath_syntax("trace.")

    def test_prefix_is_case_sensitive(self):
        """Prefix must be lowercase 'trace.', not 'Trace.' or 'TRACE.'"""
        with pytest.raises(ValueError, match="path must start with 'trace\\.'"):
            _validate_jsonpath_syntax("Trace.last.outputs")

    def test_whitespace_prefix_is_invalid(self):
        """Leading whitespace should be rejected."""
        with pytest.raises(ValueError, match="path must start with 'trace\\.'"):
            _validate_jsonpath_syntax(" trace.last.outputs")

    def test_valid_descendants_operator(self):
        """JSONPath descendants operator (..) should be valid."""
        assert _validate_jsonpath_syntax("trace..outputs") == "trace..outputs"


class TestResolveDotWildcard:
    """Tests for resolve()'s handling of dot-wildcard/multi-field JSONPath expressions.

    A dot-wildcard (``trace.last.metadata.*``) or multi-field selector must always
    resolve to a list, regardless of how many keys it actually matches -- otherwise
    ComparisonCheck's match=any/all/none (which requires list/set/tuple) breaks
    whenever the matched dict happens to have exactly one key.
    """

    def test_wildcard_with_single_match_returns_a_list_not_a_bare_scalar(self):
        trace = Trace[str, str](
            interactions=[
                Interaction(inputs="hi", outputs="hello", metadata={"only_key": "v1"})
            ]
        )
        assert resolve(trace, "trace.last.metadata.*") == ["v1"]

    def test_wildcard_with_multiple_matches_returns_a_list(self):
        trace = Trace[str, str](
            interactions=[
                Interaction(
                    inputs="hi",
                    outputs="hello",
                    metadata={"k1": "v1", "k2": "v2"},
                )
            ]
        )
        result = resolve(trace, "trace.last.metadata.*")
        assert isinstance(result, list)
        assert sorted(result) == ["v1", "v2"]

    def test_non_wildcard_single_field_still_returns_a_bare_scalar(self):
        trace = Trace[str, str](
            interactions=[Interaction(inputs="hi", outputs="hello")]
        )
        assert resolve(trace, "trace.last.outputs") == "hello"


class TestJSONPathStrAnnotatedType:
    """Tests for JSONPathStr as a Pydantic Annotated field type."""

    def test_valid_path_accepted(self):
        class Model(BaseModel):
            key: JSONPathStr

        m = Model(key="trace.last.outputs")
        assert m.key == "trace.last.outputs"

    def test_invalid_syntax_raises_validation_error(self):
        class Model(BaseModel):
            key: JSONPathStr

        with pytest.raises(ValidationError, match="Invalid JSONPath expression"):
            Model(key="trace.last.outputs[")

    def test_missing_trace_prefix_raises_validation_error(self):
        class Model(BaseModel):
            key: JSONPathStr

        with pytest.raises(ValidationError, match="path must start with 'trace\\.'"):
            Model(key="last.outputs")

    def test_optional_jsonpath_str_accepts_none(self):
        class Model(BaseModel):
            key: JSONPathStr | None = None

        m = Model(key=None)
        assert m.key is None

    def test_optional_jsonpath_str_validates_when_provided(self):
        """Optional fields should still validate when a string value is provided."""

        class Model(BaseModel):
            key: JSONPathStr | None

        with pytest.raises(ValidationError, match="Invalid JSONPath expression"):
            Model(key="trace.last.outputs[")


class TestResolveDescendants:
    """Tests for resolve()'s handling of the descendants operator (``..``).

    ``trace..ctx`` searches the whole trace, so the number of values it finds
    depends on the data, not on the expression. It must always resolve to a
    list -- otherwise ComparisonCheck's match=any/all/none rejects the value
    with a type error whenever exactly one interaction happens to carry the
    field.
    """

    @staticmethod
    def _trace(*metadata: dict[str, str]) -> Trace[str, str]:
        return Trace[str, str](
            interactions=[
                Interaction(inputs=f"q{i}", outputs=f"a{i}", metadata=m)
                for i, m in enumerate(metadata)
            ]
        )

    def test_descendants_with_single_match_returns_a_list_not_a_bare_scalar(self):
        trace = self._trace({"ctx": "doc-1"}, {})
        assert resolve(trace, "trace..ctx") == ["doc-1"]

    def test_descendants_with_multiple_matches_returns_a_list(self):
        trace = self._trace({"ctx": "doc-1"}, {"ctx": "doc-2"}, {})
        result = resolve(trace, "trace..ctx")
        assert isinstance(result, list)
        assert sorted(result) == ["doc-1", "doc-2"]

    def test_descendants_with_no_match_returns_an_empty_list(self):
        """Consistent with `*`, which already returns [] rather than NoMatch."""
        trace = self._trace({})
        assert resolve(trace, "trace..missing") == []

    def test_child_expression_without_wildcard_still_returns_a_bare_scalar(self):
        trace = self._trace({})
        assert resolve(trace, "trace.last.outputs") == "a0"


class TestResolveRepeatedLookups:
    """Repeated lookups of the same key behave exactly like the first one."""

    def test_repeated_resolve_returns_identical_results(self):
        trace = Trace(interactions=[Interaction(inputs="hi", outputs="hello")])
        first = resolve(trace, "trace.last.outputs")
        assert [resolve(trace, "trace.last.outputs") for _ in range(3)] == [first] * 3
        assert first == "hello"

    def test_same_key_is_evaluated_against_each_trace_given(self):
        a = Trace(interactions=[Interaction(inputs="q", outputs="from-a")])
        b = Trace(interactions=[Interaction(inputs="q", outputs="from-b")])
        assert resolve(a, "trace.last.outputs") == "from-a"
        assert resolve(b, "trace.last.outputs") == "from-b"
        assert resolve(a, "trace.last.outputs") == "from-a"

    def test_same_key_reflects_a_trace_changing_between_calls(self):
        trace = Trace(interactions=[Interaction(inputs="q", outputs="a0")])
        assert resolve(trace, "trace.interactions[*].outputs") == ["a0"]
        extended = Trace(
            interactions=[
                Interaction(inputs="q", outputs="a0"),
                Interaction(inputs="q", outputs="a1"),
            ]
        )
        assert resolve(extended, "trace.interactions[*].outputs") == ["a0", "a1"]

    def test_no_match_is_still_reported_on_repeated_lookups(self):
        trace = Trace(interactions=[Interaction(inputs="q", outputs="a")])
        for _ in range(2):
            result = resolve(trace, "trace.last.metadata.missing")
            assert isinstance(result, NoMatch)
            assert result.key == "trace.last.metadata.missing"

    def test_many_distinct_keys_all_resolve_correctly(self):
        metadata = {f"k{i}": i for i in range(1000)}
        trace = Trace(
            interactions=[Interaction(inputs="q", outputs="a", metadata=metadata)]
        )
        for _ in range(2):
            for i in range(1000):
                assert resolve(trace, f"trace.last.metadata.k{i}") == i

    def test_invalid_syntax_is_rejected_every_time(self):
        for _ in range(2):
            with pytest.raises(ValueError, match="Invalid JSONPath"):
                _validate_jsonpath_syntax("trace.interactions[")
