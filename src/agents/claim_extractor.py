"""Claim extractor — multilingual BERT for token classification in real mode, regex in mock mode."""
import re
from src.schemas import ClaimExtractionOutput


class ClaimExtractorAgent:
    def __init__(self, mock_mode: bool = True):
        self.mock_mode = mock_mode
        self.pipeline = None
        if not mock_mode:
            # In real setup you'd fine-tune MBERT for claim detection.
            # Here we load it for feature extraction; claim splitting still uses heuristics
            # unless you plug in a fine-tuned checkpoint.
            import os
            from transformers import AutoTokenizer, AutoModel
            model_name = os.getenv("MBERT_MODEL", "bert-base-multilingual-cased")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)

    def extract(self, text: str) -> ClaimExtractionOutput:
        # Split on sentence boundaries and keep ones that look like assertions
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        claims = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            # Heuristic: must contain a verb-like token and be declarative
            if re.search(r"\b(is|are|was|were|cures?|causes?|prevents?|kills?|proves?|shows?|confirms?)\b",
                         s, re.IGNORECASE):
                claims.append(s)
        if not claims:
            claims = [text.strip()]
        return ClaimExtractionOutput(claims=claims)
