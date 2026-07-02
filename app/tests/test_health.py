"""Smoke test for the JSON extraction helper (no network required)."""
from app.agent.llm import _extract_json


def test_extract_plain_json():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_fenced_json():
    raw = "```json\n{\"sub_questions\": [\"q1\"]}\n```"
    assert _extract_json(raw) == {"sub_questions": ["q1"]}


def test_extract_json_with_prose():
    raw = 'Here is the result: {"complete": true, "missing_sub_questions": []} done.'
    assert _extract_json(raw) == {"complete": True, "missing_sub_questions": []}


def test_extract_returns_none_on_garbage():
    assert _extract_json("no json here at all") is None
    assert _extract_json("") is None
