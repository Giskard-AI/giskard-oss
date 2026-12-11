"""Enforcement test: every ``*_expr`` field in a Check must use ``TraceExprStr``.

Parallel to ``test_jsonpath_enforcement`` (which guards ``*_key`` /
``JSONPathStr``). It reuses that module's class walk by path so both guards
cover exactly the same set of classes.
"""

import importlib.util
import re
import types
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Union, cast, get_args, get_origin

from giskard.checks.core.expressions import _TraceExprStrMarker
from pydantic import BaseModel
from pydantic.fields import FieldInfo

EXPR_FIELD = re.compile(r"^(expr|.+_expr)$")


def _load_library_check_classes() -> Callable[[], Mapping[tuple[str, str], type]]:
    path = Path(__file__).with_name("test_jsonpath_enforcement.py")
    spec = importlib.util.spec_from_file_location("_jsonpath_enforcement", path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(
        Callable[[], Mapping[tuple[str, str], type]], module._library_check_classes
    )


_library_check_classes = _load_library_check_classes()


def _annotation_has_marker(annotation: object) -> bool:
    if get_origin(annotation) is Annotated:
        return any(isinstance(m, _TraceExprStrMarker) for m in get_args(annotation)[1:])
    if get_origin(annotation) is Union or isinstance(annotation, types.UnionType):
        return any(_annotation_has_marker(arg) for arg in get_args(annotation))
    return False


def _has_trace_expr_marker(info: FieldInfo) -> bool:
    return any(
        isinstance(m, _TraceExprStrMarker) for m in info.metadata
    ) or _annotation_has_marker(info.annotation)


def test_all_expr_fields_use_trace_expr_str():
    classes = _library_check_classes()
    expr_fields = 0
    violations: list[str] = []
    for (module, qualname), cls in sorted(classes.items()):
        assert issubclass(cls, BaseModel)
        for name, info in cls.model_fields.items():
            if EXPR_FIELD.match(name):
                expr_fields += 1
                if not _has_trace_expr_marker(info):
                    violations.append(
                        f"{module}.{qualname}.{name}: annotation={info.annotation!r}"
                    )
    assert expr_fields, "the walk found no *_expr field: the guard would be vacuous"
    assert not violations, (
        "These *_expr fields do not use TraceExprStr "
        "(or TraceExprStr | MISSING):\n" + "\n".join(f"  - {v}" for v in violations)
    )
