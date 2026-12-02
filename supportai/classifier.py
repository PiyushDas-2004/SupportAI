"""Intent classification: TF-IDF (word + character n-grams) with logistic regression."""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

DATA = Path(__file__).resolve().parent.parent / "data" / "intents.json"


class IntentClassifier:
    def __init__(self, path: Path = DATA) -> None:
        examples: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8"))
        texts = [t for items in examples.values() for t in items]
        labels = [label for label, items in examples.items() for _ in items]
        features = make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        )
        self.model = make_pipeline(features, LogisticRegression(C=20, max_iter=2000))
        self.model.fit(texts, labels)

    def predict(self, text: str) -> tuple[str, float]:
        probs = self.model.predict_proba([text])[0]
        best = int(probs.argmax())
        return str(self.model.classes_[best]), float(probs[best])
