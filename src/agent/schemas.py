"""Domain models shared by every node.

Principles:
- ``extra="forbid"``: a misspelt or unexpected field is an error, not silently dropped.
- Ids are assigned by our code, never by the LLM. What an LLM returns is parsed into
  smaller per-node output models (Phase 3) and then converted into these, so a model
  cannot invent a ``source_id`` that does not exist.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Origin = Literal["semantic_scholar", "arxiv"]
Verdict = Literal["supported", "partially_supported", "unsupported"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SubQuestion(StrictModel):
    id: str = Field(pattern=r"^Q\d+$", examples=["Q1"])
    text: str = Field(min_length=1)
    rationale: str


class Source(StrictModel):
    # Prefixed by origin, e.g. "s2:<paperId>" or "arxiv:2101.00001", so ids are stable
    # across runs and you can see where a source came from.
    id: str = Field(pattern=r"^(s2|arxiv):\S+$")
    title: str = Field(min_length=1)
    authors: list[str] = Field(default_factory=list)
    year: int | None = Field(default=None, ge=1900, le=2100)
    venue: str | None = None
    url: str | None = None
    abstract: str | None = None  # some papers have none; extract skips them
    origin: Origin
    doi: str | None = None  # used for cross-API deduplication (Phase 2)
    arxiv_id: str | None = None  # used for cross-API deduplication (Phase 2)


class Claim(StrictModel):
    id: str = Field(pattern=r"^C\d+$", examples=["C1"])
    text: str = Field(min_length=1)
    source_id: str
    sub_question_id: str
    supporting_quote: str = Field(min_length=1)  # must be an exact span of the source text


class VerifiedClaim(StrictModel):
    claim: Claim
    quote_found: bool  # cheap check: the quote appears verbatim in the source text
    verdict: Verdict  # LLM judge: does the quote support the claim?
    reason: str


class Usage(StrictModel):
    """Token and cost totals. Add two together with ``+``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    unpriced_calls: int = Field(default=0, ge=0)  # calls to a model with no known price

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            unpriced_calls=self.unpriced_calls + other.unpriced_calls,
        )


class SummarySection(StrictModel):
    heading: str
    text: str
    claim_ids: list[str]


class ReportStats(StrictModel):
    sources_used: int = Field(ge=0)
    claims_kept: int = Field(ge=0)
    claims_dropped: int = Field(ge=0)
    usage: Usage
    latency_s: float = Field(ge=0)


class Report(StrictModel):
    question: str
    summary_sections: list[SummarySection]
    claims: list[Claim]  # the claims cited in the summary; resolves claim id -> source
    references: list[Source]
    stats: ReportStats

    @model_validator(mode="after")
    def _citations_resolve(self) -> Report:
        """Every cited claim id must exist, and every claim's source must be a reference."""
        claim_ids = {c.id for c in self.claims}
        for section in self.summary_sections:
            unknown = sorted(set(section.claim_ids) - claim_ids)
            if unknown:
                raise ValueError(f"section {section.heading!r} cites unknown claim ids: {unknown}")
        source_ids = {s.id for s in self.references}
        for claim in self.claims:
            if claim.source_id not in source_ids:
                raise ValueError(f"claim {claim.id} cites {claim.source_id}, not in references")
        return self
