"""RAG fact-checker — Sentence-BERT + FAISS in real mode, hashed embeddings + cosine in mock mode."""
import os
import hashlib
from pathlib import Path
from typing import List, Tuple

import numpy as np

from src.schemas import FactCheckOutput, EvidenceItem


def _hash_embed(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic pseudo-embedding for mock mode. Not semantic, but stable."""
    v = np.zeros(dim, dtype=np.float32)
    for token in text.lower().split():
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


class FactChecker:
    def __init__(self, mock_mode: bool = True, corpus_path: str = None):
        self.mock_mode = mock_mode
        corpus_path = corpus_path or str(
            Path(__file__).resolve().parents[2] / "data" / "evidence_corpus.txt"
        )
        self.corpus: List[str] = []
        if Path(corpus_path).exists():
            with open(corpus_path) as f:
                self.corpus = [line.strip() for line in f if line.strip()]
        else:
            self.corpus = _DEFAULT_CORPUS

        if not mock_mode:
            from sentence_transformers import SentenceTransformer
            import faiss
            self.encoder = SentenceTransformer(
                os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            )
            embs = self.encoder.encode(self.corpus, convert_to_numpy=True, normalize_embeddings=True)
            self.index = faiss.IndexFlatIP(embs.shape[1])
            self.index.add(embs.astype(np.float32))
        else:
            self.encoder = None
            self.index = None
            self.corpus_embs = np.vstack([_hash_embed(t) for t in self.corpus])

    def _search(self, claim: str, k: int = 3) -> List[Tuple[str, float]]:
        if self.mock_mode:
            q = _hash_embed(claim)
            sims = self.corpus_embs @ q
            top = np.argsort(-sims)[:k]
            return [(self.corpus[i], float(sims[i])) for i in top]

        q = self.encoder.encode([claim], convert_to_numpy=True, normalize_embeddings=True)
        scores, idxs = self.index.search(q.astype(np.float32), k)
        return [(self.corpus[i], float(scores[0][j])) for j, i in enumerate(idxs[0])]

    def check(self, claim: str) -> FactCheckOutput:
        results = self._search(claim, k=3)
        evidence = [
            EvidenceItem(text=txt, source="local_corpus", similarity=sim)
            for txt, sim in results
        ]

        # Simple verdict heuristic: top evidence negation/affirmation
        top_text, top_score = results[0]
        claim_lower = claim.lower()
        top_lower = top_text.lower()

        # Look for contradiction signals
        contradict = any(w in top_lower for w in ["no evidence", "false", "debunked", "myth", "not effective"])
        affirm = any(w in top_lower for w in ["confirmed", "proven", "effective", "supported by"])

        if top_score < 0.1:
            verdict, conf = "UNVERIFIED", 0.3
            reasoning = "No strong evidence found in the corpus."
        elif contradict and not affirm:
            verdict, conf = "FALSE", min(0.5 + top_score, 0.95)
            reasoning = f"Top evidence contradicts the claim: '{top_text[:120]}...'"
        elif affirm and not contradict:
            verdict, conf = "TRUE", min(0.5 + top_score, 0.95)
            reasoning = f"Top evidence supports the claim: '{top_text[:120]}...'"
        else:
            verdict, conf = "PARTIALLY_TRUE", 0.5
            reasoning = "Mixed evidence."

        return FactCheckOutput(
            verdict=verdict,
            confidence=conf,
            evidence=evidence,
            reasoning=reasoning,
        )


_DEFAULT_CORPUS = [
    "Vaccines have been confirmed effective at preventing infectious diseases by peer-reviewed studies.",
    "There is no evidence that drinking bleach cures or treats any virus; it is dangerous and toxic.",
    "The earth is an oblate spheroid, supported by centuries of astronomical observation.",
    "Climate change is supported by strong scientific consensus across multiple independent lines of evidence.",
    "Claims that 5G networks cause illness have been debunked by health authorities worldwide.",
    "The moon landing in 1969 is confirmed by multiple independent verification sources including lunar laser ranging.",
    "No evidence supports the myth that cracking knuckles causes arthritis.",
    "Regular handwashing has been proven effective at reducing the spread of respiratory and gastrointestinal infections.",
]
