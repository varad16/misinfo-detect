"""Tests for misinformation detection pipeline."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import Pipeline
from src.agents.sentiment import SentimentAgent
from src.agents.bias import BiasAgent
from src.agents.claim_extractor import ClaimExtractorAgent
from src.rag.fact_checker import FactChecker


def test_sentiment_mock():
    a = SentimentAgent(mock_mode=True)
    out = a.analyze("This is a dangerous fake hoax")
    assert out.label == "negative"
    assert 0.0 <= out.score <= 1.0


def test_bias_mock_structured_output():
    a = BiasAgent(mock_mode=True)
    out = a.analyze("Shocking hoax destroys the narrative, elites are lying!")
    assert out.label in {"low", "medium", "high"}
    assert 0.0 <= out.score <= 1.0


def test_claim_extractor_splits():
    a = ClaimExtractorAgent(mock_mode=True)
    out = a.extract("The earth is flat. Vaccines cause autism. Water is wet.")
    assert len(out.claims) >= 1


def test_fact_checker_returns_verdict():
    fc = FactChecker(mock_mode=True)
    out = fc.check("Drinking bleach cures viruses")
    assert out.verdict in {"TRUE", "FALSE", "PARTIALLY_TRUE", "UNVERIFIED"}
    assert len(out.evidence) == 3


def test_pipeline_end_to_end():
    p = Pipeline(mock_mode=True)
    out = p.run("Drinking bleach cures viruses")
    assert out.claim == "Drinking bleach cures viruses"
    assert out.sentiment is not None
    assert out.bias is not None
    assert len(out.extracted_claims.claims) >= 1
    assert out.fact_check.verdict in {"TRUE", "FALSE", "PARTIALLY_TRUE", "UNVERIFIED"}


def test_pipeline_json_serializable():
    p = Pipeline(mock_mode=True)
    out = p.run("Vaccines are confirmed effective")
    data = out.model_dump()
    import json
    json.dumps(data)  # should not raise
