"""Pipeline — runs all four agents and assembles the final structured output."""
import os
import sys
import json

from dotenv import load_dotenv

from src.schemas import PipelineOutput
from src.agents.sentiment import SentimentAgent
from src.agents.bias import BiasAgent
from src.agents.claim_extractor import ClaimExtractorAgent
from src.rag.fact_checker import FactChecker


load_dotenv()


class Pipeline:
    def __init__(self, mock_mode: bool = None):
        if mock_mode is None:
            mock_mode = os.getenv("MOCK_MODE", "true").lower() == "true"
        self.mock_mode = mock_mode
        self.sentiment = SentimentAgent(mock_mode=mock_mode)
        self.bias = BiasAgent(mock_mode=mock_mode)
        self.claim_extractor = ClaimExtractorAgent(mock_mode=mock_mode)
        self.fact_checker = FactChecker(mock_mode=mock_mode)

    def run(self, text: str) -> PipelineOutput:
        sentiment = self.sentiment.analyze(text)
        bias = self.bias.analyze(text)
        extracted = self.claim_extractor.extract(text)
        # Fact-check the first extracted claim (or full text if none)
        target = extracted.claims[0] if extracted.claims else text
        fact_check = self.fact_checker.check(target)

        return PipelineOutput(
            claim=text,
            sentiment=sentiment,
            bias=bias,
            extracted_claims=extracted,
            fact_check=fact_check,
        )


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.pipeline 'your claim here'")
        sys.exit(1)
    text = " ".join(sys.argv[1:])
    pipeline = Pipeline()
    result = pipeline.run(text)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
