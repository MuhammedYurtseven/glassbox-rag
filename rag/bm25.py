"""BM25: the classic keyword search, as a baseline for the dense retriever.

The RAG paper compares its learned dense retriever (DPR) with BM25 (Table 6): BM25 is far behind on
open-domain QA but slightly ahead on FEVER, whose claims name entities word for word. The Evaluation
stage repeats that comparison on your own documents. Written out here (about 30 lines) instead of
adding a package, so every step of the score can be read.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    """Okapi BM25 over a fixed list of texts. k1 limits how much repeating a word helps;
    b scales the score down for long texts (which contain more words by chance)."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for doc in self.docs:
            document_frequency.update(doc.keys())
        n = len(self.docs)
        # Rare words weigh more than common ones (inverse document frequency, never negative)
        self.idf = {word: math.log(1 + (n - df + 0.5) / (df + 0.5)) for word, df in document_frequency.items()}

    def scores(self, query: str) -> list[float]:
        words = [w for w in tokenize(query) if w in self.idf]
        result = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / (self.average_length or 1))
            result.append(sum(self.idf[w] * doc[w] * (self.k1 + 1) / (doc[w] + norm) for w in words if w in doc))
        return result

    def search(self, query: str, k: int) -> list[int]:
        """Positions of the k best texts; texts that share no word with the query are left out."""
        scores = self.scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in ranked[:k] if scores[i] > 0]
