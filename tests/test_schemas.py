import pytest
from pydantic import ValidationError

from agent.schemas import (
    Claim,
    Report,
    ReportStats,
    Source,
    SummarySection,
    Usage,
    VerifiedClaim,
)


def make_source(**overrides):
    data = {"id": "arxiv:2101.00001", "title": "A paper", "origin": "arxiv"}
    return Source(**{**data, **overrides})


def make_claim(**overrides):
    data = {
        "id": "C1",
        "text": "X improves Y.",
        "source_id": "arxiv:2101.00001",
        "sub_question_id": "Q1",
        "supporting_quote": "X improves Y by 3 points",
    }
    return Claim(**{**data, **overrides})


def make_report(sections, claims, references):
    stats = ReportStats(
        sources_used=len(references),
        claims_kept=len(claims),
        claims_dropped=0,
        usage=Usage(),
        latency_s=1.0,
    )
    return Report(
        question="q",
        summary_sections=sections,
        claims=claims,
        references=references,
        stats=stats,
    )


def test_source_id_must_be_prefixed():
    with pytest.raises(ValidationError):
        make_source(id="2101.00001")
    assert make_source(id="s2:abc123", origin="semantic_scholar").id == "s2:abc123"


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        make_source(citations=5)


def test_unknown_origin_rejected():
    with pytest.raises(ValidationError):
        make_source(origin="google_scholar")


def test_empty_quote_rejected():
    with pytest.raises(ValidationError):
        make_claim(supporting_quote="")


def test_verdict_typo_rejected():
    with pytest.raises(ValidationError):
        VerifiedClaim(claim=make_claim(), quote_found=True, verdict="supportd", reason="r")


def test_usage_adds_up():
    a = Usage(calls=1, input_tokens=10, output_tokens=5, cost_usd=0.5)
    b = Usage(calls=2, input_tokens=1, output_tokens=1, cost_usd=0.25, unpriced_calls=1)
    assert a + b == Usage(
        calls=3, input_tokens=11, output_tokens=6, cost_usd=0.75, unpriced_calls=1
    )


def test_report_with_resolvable_citations_is_valid():
    section = SummarySection(heading="H", text="t [C1]", claim_ids=["C1"])
    report = make_report([section], [make_claim()], [make_source()])
    assert report.claims[0].id == "C1"


def test_report_rejects_unknown_claim_id():
    section = SummarySection(heading="H", text="t [C9]", claim_ids=["C9"])
    with pytest.raises(ValidationError, match="unknown claim ids"):
        make_report([section], [make_claim()], [make_source()])


def test_report_rejects_claim_whose_source_is_not_referenced():
    section = SummarySection(heading="H", text="t", claim_ids=["C1"])
    with pytest.raises(ValidationError, match="not in references"):
        make_report([section], [make_claim(source_id="s2:missing")], [make_source()])
