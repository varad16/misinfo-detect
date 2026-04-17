"""Pydantic schemas — the structured outputs every agent produces."""
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class SentimentOutput(BaseModel):
    label: Literal["positive", "negative", "neutral"]
    score: float = Field(ge=0.0, le=1.0)


class BiasOutput(BaseModel):
    label: Literal["low", "medium", "high"]
    score: float = Field(ge=0.0, le=1.0)
    features: List[str] = []


class ClaimExtractionOutput(BaseModel):
    claims: List[str]


class EvidenceItem(BaseModel):
    text: str
    source: str
    similarity: float


class FactCheckOutput(BaseModel):
    verdict: Literal["TRUE", "FALSE", "PARTIALLY_TRUE", "UNVERIFIED"]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: List[EvidenceItem]
    reasoning: str


class PipelineOutput(BaseModel):
    claim: str
    sentiment: SentimentOutput
    bias: BiasOutput
    extracted_claims: ClaimExtractionOutput
    fact_check: FactCheckOutput
