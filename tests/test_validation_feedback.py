"""Tests for format_validation_feedback (your Phase 1 TODO in src/agent/llm.py)."""

import pytest
from pydantic import BaseModel, ValidationError

from agent.llm import format_validation_feedback


class Quote(BaseModel):
    supporting_quote: str


class Extraction(BaseModel):
    claims: list[Quote]
    count: int


def validation_error(raw_json: str) -> ValidationError:
    with pytest.raises(ValidationError) as excinfo:
        Extraction.model_validate_json(raw_json)
    return excinfo.value


def test_nested_missing_field_uses_dotted_path():
    error = validation_error('{"claims": [{}], "count": 1}')
    assert format_validation_feedback(error) == "- claims.0.supporting_quote: Field required"


def test_one_line_per_error_in_order():
    error = validation_error('{"claims": [{}], "count": "many"}')
    assert format_validation_feedback(error).splitlines() == [
        "- claims.0.supporting_quote: Field required",
        "- count: Input should be a valid integer, unable to parse string as an integer",
    ]


def test_invalid_json_is_reported_at_root():
    error = validation_error("Sure! Here is your JSON.")
    feedback = format_validation_feedback(error)
    assert feedback.startswith("- <root>: Invalid JSON")
    assert len(feedback.splitlines()) == 1


def test_no_urls_or_input_dumps():
    error = validation_error('{"claims": [{"supporting_quote": 42}], "count": "many"}')
    feedback = format_validation_feedback(error)
    assert "errors.pydantic.dev" not in feedback
    assert "input_value" not in feedback
    assert "many" not in feedback  # the bad value itself is not echoed back
