"""Retrieval over the markdown knowledge base (one passage per '## ' section)."""

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB = Path(__file__).resolve().parent.parent / "data" / "kb"


@dataclass(frozen=True)
class Passage:
    source: str
    title: str
    text: str


def load_passages(folder: Path = KB) -> list[Passage]:
    passages = []
    for path in sorted(folder.glob("*.md")):
        for section in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = section.partition("\n")
            passages.append(Passage(path.name, title.strip(), body.strip()))
    return passages


class Retriever:
    def __init__(self, passages: list[Passage] | None = None) -> None:
        self.passages = passages or load_passages()
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(f"{p.title}. {p.title}. {p.text}" for p in self.passages)

    def search(self, query: str, k: int = 3) -> list[tuple[Passage, float]]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        order = scores.argsort()[::-1][:k]
        return [(self.passages[i], float(scores[i])) for i in order if scores[i] > 0]
