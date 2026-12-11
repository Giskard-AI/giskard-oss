"""``to_json_like`` turns live resolved values into plain data."""

from giskard.checks.core.extraction import to_json_like
from pydantic import BaseModel


class Doc(BaseModel):
    title: str


def test_model_becomes_dict():
    assert to_json_like(Doc(title="a")) == {"title": "a"}


def test_recurses_through_containers():
    value = {
        "docs": [Doc(title="a"), (Doc(title="b"),)],
        "n": 1,
        "s": {Doc(title="c").title},
    }
    assert to_json_like(value) == {
        "docs": [{"title": "a"}, [{"title": "b"}]],
        "n": 1,
        "s": ["c"],
    }


def test_scalars_pass_through():
    assert to_json_like(None) is None
    assert to_json_like("x") == "x"
    assert to_json_like(2.5) == 2.5
