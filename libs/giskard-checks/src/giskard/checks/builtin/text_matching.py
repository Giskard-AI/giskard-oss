"""Text matching check implementations.

This module provides checks for text matching:
- StringMatching: Literal substring matching with normalization
- RegexMatching: Regular expression pattern matching
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self, override

import regex
from pydantic import Field, model_validator
from pydantic.experimental.missing_sentinel import MISSING

from ..core import Trace
from ..core.check import Check
from ..core.expressions import TraceExprStr
from ..core.extraction import JSONPathStr, NoMatch, key_or_expr, provided_or_resolve
from ..core.result import CheckResult
from ..utils.normalization import NormalizationForm, normalize_string


class TextBasedCheck[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    Check[InputType, OutputType, TraceType], ABC
):
    """Base class for checks that validate text against a target value.

    This abstract class handles the common pattern of:
    1. Extracting text from a trace or direct value
    2. Extracting a target value (keyword/pattern) from trace or direct value
    3. Validating both values exist and are strings
    4. Delegating to subclass for specific matching logic

    Attributes
    ----------
    text : str | MISSING
        The text string to search within. If omitted, extracted from
        trace using ``target_expr``.
    target_expr : TraceExprStr | MISSING
        Trace expression selecting the text. (``target_key`` is deprecated.) Defaults to
        "trace.last.outputs" which extracts the last interaction's outputs.
    """

    text: str | MISSING = Field(
        default=MISSING,
        description="The text string to search within.",
    )
    default_target_expr: ClassVar[str] = "trace.last.outputs"
    target_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description=("JSONPath expression to extract text from trace."),
    )
    target_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description=(
            "Trace expression selecting the subject. Takes priority over target_key."
        ),
    )

    def _extract_and_validate(
        self,
        trace: TraceType,
        matcher_value: str | MISSING,
        matcher_key: JSONPathStr | MISSING,
        matcher_expr: TraceExprStr | MISSING,
        matcher_name: str,
    ) -> tuple[str, str, dict[str, Any]] | tuple[None, None, CheckResult]:
        """Extract and validate the text and the matcher it is checked against.

        The matcher parameters are deliberately *not* named ``target_*``: on
        this check ``target_key`` is the field naming the subject text, so
        reusing that word for the keyword/pattern side would invert its meaning.

        Parameters
        ----------
        trace : TraceType
            The trace to extract values from.
        matcher_value : str | MISSING
            Direct matcher value (keyword/pattern).
        matcher_key : JSONPathStr | MISSING
            JSONPath key to extract the matcher from the trace (deprecated).
        matcher_expr : TraceExprStr | MISSING
            Trace expression to extract the matcher from the trace.
        matcher_name : str
            Name of the matcher parameter (for error messages).

        Returns
        -------
        tuple[str, str, dict] | tuple[None, None, CheckResult]
            Either (text, matcher, details) on success, or (None, None, error_result) on failure.
        """
        # Extract text and matcher
        text = provided_or_resolve(
            trace,
            key=self.target_key,
            value=self.text,
            expr=self.target_expr,
            default=self.default_target_expr,
        )
        matcher = provided_or_resolve(
            trace,
            key=matcher_key,
            value=matcher_value,
            expr=matcher_expr,
        )

        details = {"text": text, matcher_name: matcher}

        # Validate matcher
        if isinstance(matcher, NoMatch):
            return (
                None,
                None,
                CheckResult.error(
                    message=f"No value found for {matcher_name} key '{matcher_expr if matcher_expr is not MISSING else matcher_key}'.",
                    details={"text": repr(text), matcher_name: repr(matcher)},
                ),
            )

        if not isinstance(matcher, str):
            return (
                None,
                None,
                CheckResult.error(
                    message=f"Value for {matcher_name} is not a string, expected string but got {type(matcher).__name__}.",
                    details={"text": repr(text), matcher_name: repr(matcher)},
                ),
            )

        # Validate text
        if isinstance(text, NoMatch):
            return (
                None,
                None,
                CheckResult.error(
                    message=f"No value found for text key '{key_or_expr(self.target_key, self.target_expr, self.default_target_expr)}'.",
                    details={"text": repr(text), matcher_name: repr(matcher)},
                ),
            )

        if not isinstance(text, str):
            return (
                None,
                None,
                CheckResult.error(
                    message=f"Value for text is not a string, expected string but got {type(text).__name__}.",
                    details={"text": repr(text), matcher_name: repr(matcher)},
                ),
            )

        return text, matcher, details

    @abstractmethod
    async def run(self, trace: TraceType) -> CheckResult:
        """Execute the check. Must be implemented by subclasses."""
        ...


@Check.register("string_matching")
class StringMatching[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    TextBasedCheck[InputType, OutputType, TraceType]
):
    """Check that validates if a keyword appears within a text string.

    This check performs substring matching between a keyword and text, with
    support for Unicode normalization and case sensitivity control. Both the
    text and keyword can be provided directly or extracted from a trace using
    JSONPath expressions.

    The matching process:
    1. Extracts text and keyword (from provided values or trace)
    2. Applies Unicode normalization if specified
    3. Normalizes case if case-insensitive matching is enabled
    4. Normalizes whitespace (collapses multiple spaces, trims)
    5. Checks if the formatted keyword appears in the formatted text

    Attributes
    ----------
    text : str | MISSING
        The text string to search within. If omitted, extracted from
        trace using ``target_expr``.
    target_expr : TraceExprStr | MISSING
        Trace expression selecting the text. (``target_key`` is deprecated.) Defaults to
        "trace.last.outputs" which extracts the last interaction's outputs.
    keyword : str | MISSING
        The keyword to search for within the text.
    keyword_expr : TraceExprStr | MISSING
        Trace expression selecting the keyword.
    keyword_key : JSONPathStr | MISSING
        Deprecated: use ``keyword_expr``. JSONPath expression selecting the
        keyword. Exactly one of ``keyword``, ``keyword_expr`` or
        ``keyword_key`` must be provided.
    normalization_form : NormalizationForm | None
        Unicode normalization form to apply before matching. Options:
        - "NFC": Canonical Composition
        - "NFD": Canonical Decomposition
        - "NFKC": Compatibility Composition (default)
        - "NFKD": Compatibility Decomposition
        If None, no normalization is applied. Defaults to "NFKC".
    case_sensitive : bool
        If True, matching is case-sensitive. If False, both text and keyword
        are converted to lowercase before comparison. Defaults to True.

    Examples
    --------
    Direct text and keyword::

        check = StringMatching(
            text="Hello World",
            keyword="world",
            case_sensitive=False
        )

    Extract text from trace::

        check = StringMatching(
            keyword="Paris",
            target_expr="trace.last.outputs.response"
        )

    Extract both from trace::

        check = StringMatching(
            target_expr="trace.last.outputs.answer",
            keyword_expr="trace.last.inputs.expected_keyword"
        )
    """

    keyword: str | MISSING = Field(
        default=MISSING,
        description="The keyword to search for within the text. Exactly one of keyword, keyword_expr or keyword_key must be provided.",
    )
    keyword_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description="Trace expression selecting the keyword (e.g., 'trace.last.metadata.expected'). Exactly one of keyword, keyword_expr or keyword_key must be provided.",
    )
    keyword_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description="Deprecated: use keyword_expr. JSONPath expression to extract the keyword from the trace.",
    )
    normalization_form: NormalizationForm | None = Field(
        default="NFKC",
        description="Unicode normalization form to apply (NFC, NFD, NFKC, NFKD). Defaults to NFKC.",
    )
    case_sensitive: bool = Field(
        default=True,
        description="If True, matching is case-sensitive. If False, both strings are lowercased before comparison.",
    )

    @model_validator(mode="after")
    def validate_exactly_one_keyword_source(self) -> Self:
        """Validate that exactly one of keyword, keyword_expr or keyword_key is provided.

        Returns
        -------
        Self
            The validated instance.

        Raises
        ------
        ValueError
            If none or several of keyword, keyword_expr and keyword_key are provided.
        """
        sources = (self.keyword, self.keyword_expr, self.keyword_key)
        if sum(v is not MISSING for v in sources) != 1:
            raise ValueError(
                "Exactly one of 'keyword_expr' (preferred), 'keyword' or "
                "'keyword_key' must be provided, not several or none."
            )

        return self

    def _format_str(self, value: str) -> str:
        """Format a string for matching by applying normalization and case handling.

        This method:
        1. Applies Unicode normalization if specified
        2. Converts to lowercase if case-insensitive matching is enabled
        3. Normalizes whitespace (collapses multiple spaces to single space, trims)

        Parameters
        ----------
        value : str
            The string to format.

        Returns
        -------
        str
            The formatted string ready for comparison.
        """
        value = normalize_string(value, self.normalization_form)

        if not self.case_sensitive:
            value = value.lower()

        return value

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Execute the string matching check.

        Extracts text and keyword (from provided values or trace), formats them,
        and checks if the keyword appears within the text.

        Parameters
        ----------
        trace : TraceType
            The trace containing interaction history. Used to extract text/keyword
            if not provided directly.

        Returns
        -------
        CheckResult
            Success if keyword is found in text, failure otherwise. Includes
            details about the text, keyword, normalization form, and case sensitivity.
        """
        # Extract and validate using base class
        result = self._extract_and_validate(
            trace, self.keyword, self.keyword_key, self.keyword_expr, "keyword"
        )

        # Check if extraction failed
        if result[0] is None:
            # Error occurred during extraction, return the error result
            return result[2]  # type: ignore[return-value]

        # Extract successful values
        text, keyword, details = result[0], result[1], result[2]

        # Add StringMatching-specific details
        details["normalization_form"] = self.normalization_form
        details["case_sensitive"] = self.case_sensitive

        # Format both strings for comparison
        formatted_text = self._format_str(text)
        formatted_keyword = self._format_str(keyword)

        # Check if keyword appears in text
        if formatted_keyword in formatted_text:
            return CheckResult.success(
                message=f"The answer contains the keyword '{keyword}'.",
                details=details,
            )

        return CheckResult.failure(
            message=f"The answer does not contain the keyword '{keyword}'",
            details=details,
        )


@Check.register("regex_matching")
class RegexMatching[InputType, OutputType, TraceType: Trace](  # pyright: ignore[reportMissingTypeArgument]
    TextBasedCheck[InputType, OutputType, TraceType]
):
    r"""Check that validates if a regex pattern matches within text.

    Matching uses the PyPI :mod:`regex` package, which is largely compatible
    with Python's standard :mod:`re` module.

    The matching process:
    1. Extracts text and pattern (from provided values or trace)
    2. Searches the text for the pattern

    Attributes
    ----------
    text : str | MISSING
        The text string to search within. If omitted, extracted from
        trace using ``target_expr``.
    target_expr : TraceExprStr | MISSING
        Trace expression selecting the text. (``target_key`` is deprecated.) Defaults to
        "trace.last.outputs" which extracts the last interaction's outputs.
    pattern : str | MISSING
        The regex pattern to search for.
    pattern_expr : TraceExprStr | MISSING
        Trace expression selecting the pattern.
    pattern_key : JSONPathStr | MISSING
        Deprecated: use ``pattern_expr``. JSONPath expression selecting the
        pattern. Exactly one of ``pattern``, ``pattern_expr`` or
        ``pattern_key`` must be provided.
    match_timeout_seconds : float
        Upper bound on how long matching may take before the check raises an error.

    Examples
    --------
    Basic regex matching for prices:

        check = RegexMatching(
            text="Price: $10.99",
            pattern=r"\$\d+\.\d{2}"
        )

    Email validation:

        check = RegexMatching(
            text="Contact: user@example.com",
            pattern=r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
        )

    Case-insensitive matching (using inline modifier):

        check = RegexMatching(
            text="The ANSWER is 42",
            pattern=r"(?i)answer.*\d+"
        )


    Multiline matching with anchors (using inline modifier):

        check = RegexMatching(
            text="Line 1\nLine 2\nLine 3",
            pattern=r"(?m)^Line 2$"
        )

    Extract from trace:

        check = RegexMatching(
            target_expr="trace.last.outputs.response",
            pattern_expr="trace.last.inputs.expected_pattern"
        )

    Phone number matching::

        check = RegexMatching(
            text="Call me at 555-123-4567",
            pattern=r"\d{3}-\d{3}-\d{4}"
        )
    """

    pattern: str | MISSING = Field(
        default=MISSING,
        description="The regex pattern to search for within the text.",
    )
    pattern_expr: TraceExprStr | MISSING = Field(
        default=MISSING,
        description="Trace expression selecting the pattern. Exactly one of pattern, pattern_expr or pattern_key must be provided.",
    )
    pattern_key: JSONPathStr | MISSING = Field(
        default=MISSING,
        description="Deprecated: use pattern_expr. JSONPath expression to extract the pattern from the trace.",
    )
    match_timeout_seconds: float = Field(
        default=2.0,
        gt=0,
        description="Maximum time allowed for matching, in seconds.",
    )

    @model_validator(mode="after")
    def validate_exactly_one_pattern_source(self) -> Self:
        """Validate that exactly one of pattern, pattern_expr or pattern_key is provided.

        Returns
        -------
        Self
            The validated instance.

        Raises
        ------
        ValueError
            If none or several of pattern, pattern_expr and pattern_key are provided.
        """
        sources = (self.pattern, self.pattern_expr, self.pattern_key)
        if sum(v is not MISSING for v in sources) != 1:
            raise ValueError(
                "Exactly one of 'pattern_expr' (preferred), 'pattern' or "
                "'pattern_key' must be provided, not several or none."
            )
        return self

    @override
    async def run(self, trace: TraceType) -> CheckResult:
        """Execute the regex matching check.

        Parameters
        ----------
        trace : TraceType
            The trace containing interaction history. Used to extract text/pattern
            if not provided directly.

        Returns
        -------
        CheckResult
            Success if pattern matches text, failure if it doesn't or if regex is invalid.
            Includes details about the text and pattern.
        """
        # Extract and validate using base class
        result = self._extract_and_validate(
            trace, self.pattern, self.pattern_key, self.pattern_expr, "pattern"
        )

        # Check if extraction failed
        if result[0] is None:
            # Error occurred during extraction, return the error result
            return result[2]  # type: ignore[return-value]

        # Extract successful values
        text, pattern, details = result[0], result[1], result[2]

        try:
            matched = regex.search(pattern, text, timeout=self.match_timeout_seconds)
        except TimeoutError:
            return CheckResult.error(
                message=(
                    f"Regex matching exceeded timeout of "
                    f"{self.match_timeout_seconds}s for pattern '{pattern}'."
                ),
                details=details,
            )
        except regex.error as e:
            return CheckResult.error(
                message=f"Invalid regex pattern '{pattern}': {str(e)}",
                details=details,
            )

        if matched:
            return CheckResult.success(
                message=f"Text matches the regex pattern '{pattern}'.",
                details=details,
            )
        return CheckResult.failure(
            message=f"Text does not match the regex pattern '{pattern}'.",
            details=details,
        )
