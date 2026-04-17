"""Bias agent — TF-IDF + LogisticRegression, trained on a tiny seed set in mock mode."""
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.schemas import BiasOutput


# Tiny seed set — enough to produce a working classifier for mock mode.
# Replace with a real labeled dataset (e.g., MBFC, MediaBiasGroup) for real use.
_SEED_LOW = [
    "The study was published in a peer-reviewed journal.",
    "According to official government statistics, the rate declined.",
    "Researchers reported a 2% increase in productivity.",
    "The report outlines both positive and negative findings.",
    "Experts agree that further analysis is needed.",
]
_SEED_MEDIUM = [
    "Some argue that the new policy is effective, while others disagree.",
    "Critics say the plan may be flawed.",
    "The administration claims success, though analysts are skeptical.",
    "Supporters praise the move while opponents question its motives.",
]
_SEED_HIGH = [
    "Shocking revelation destroys the entire narrative once and for all!",
    "Everyone knows this is a complete hoax and obvious fake news.",
    "This dangerous scheme is outrageously deceiving millions.",
    "Absolutely corrupt officials are lying to you every single day.",
    "Wake up! The elites are hiding the truth from you.",
]


class BiasAgent:
    def __init__(self, mock_mode: bool = True):
        self.mock_mode = mock_mode
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        texts = _SEED_LOW + _SEED_MEDIUM + _SEED_HIGH
        labels = ["low"] * len(_SEED_LOW) + ["medium"] * len(_SEED_MEDIUM) + ["high"] * len(_SEED_HIGH)
        X = self.vec.fit_transform(texts)
        self.model = LogisticRegression(max_iter=500)
        self.model.fit(X, labels)

    def analyze(self, text: str) -> BiasOutput:
        X = self.vec.transform([text])
        probs = self.model.predict_proba(X)[0]
        classes = list(self.model.classes_)
        idx = int(np.argmax(probs))
        label = classes[idx]
        score = float(probs[idx])

        # Pull top TF-IDF features for interpretability
        feature_names = self.vec.get_feature_names_out()
        row = X.toarray()[0]
        top_idx = row.argsort()[-5:][::-1]
        features: List[str] = [feature_names[i] for i in top_idx if row[i] > 0]

        return BiasOutput(label=label, score=score, features=features)
