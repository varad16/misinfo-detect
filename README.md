# Multi-Agent LLM System for Misinformation Detection

A pipeline that combines specialized classifiers (sentiment, bias, claim extraction) with a RAG-based fact-checker to produce structured verdicts on input claims.

## Architecture

```
           ┌─────────────────┐
           │  Input: claim   │
           └────────┬────────┘
                    ▼
   ┌────────────────────────────────┐
   │ Agent 1: Sentiment (BERT)      │
   │ Agent 2: Bias (TF-IDF + LR)    │
   │ Agent 3: Claim extractor (MBERT)│
   └────────┬───────────────────────┘
            ▼
   ┌────────────────────────────────┐
   │ Agent 4: RAG Fact-Checker      │
   │  - Sentence-BERT embeddings    │
   │  - FAISS vector search         │
   │  - Mistral-7B / LLM verdict    │
   └────────┬───────────────────────┘
            ▼
   ┌────────────────────────────────┐
   │ Structured JSON output         │
   │  { verdict, confidence, ...}   │
   └────────────────────────────────┘
```

## Features

- Four specialized agents producing structured JSON
- RAG fact-checker over a local evidence corpus (FAISS)
- Pydantic schemas for every agent's output
- Mock mode — classical stubs + small local corpus, no downloads needed
- Real mode — HuggingFace transformers + sentence-transformers + optional Mistral

## Quick Start

```bash
./scripts/setup.sh
cp .env.example .env    # MOCK_MODE=true by default
python -m src.pipeline "The earth is flat"
```

## Modes

### Mock mode
- No model downloads
- Sentiment via lexicon, bias via keyword heuristic, claim extractor splits on verbs
- FAISS index built from `data/evidence_corpus.txt`
- Verdict synthesized from similarity scores

### Real mode
- `pip install transformers sentence-transformers faiss-cpu`
- Downloads `distilbert-base-uncased-finetuned-sst-2-english`, `bert-base-multilingual-cased`, `all-MiniLM-L6-v2`
- Optional `OPENAI_API_KEY` or local Mistral via `llama-cpp-python` for verdict synthesis

## Example

```bash
$ python -m src.pipeline "Drinking bleach cures viruses"
{
  "claim": "Drinking bleach cures viruses",
  "sentiment": {"label": "negative", "score": 0.87},
  "bias": {"label": "high", "score": 0.72},
  "extracted_claims": ["Drinking bleach cures viruses"],
  "verdict": "FALSE",
  "confidence": 0.91,
  "evidence": [...]
}
```

## Tests

```bash
pytest tests/
```

## Honest note on metrics

The resume line cites specific accuracy/F1 numbers. Those were not measured
from real runs. To report real metrics:
1. Label a held-out set (e.g., LIAR, FEVER subset)
2. Run `src/eval.py` against it in real mode
3. Report the actual numbers you see

`src/eval.py` provides the harness. Do not reuse the fabricated numbers.
