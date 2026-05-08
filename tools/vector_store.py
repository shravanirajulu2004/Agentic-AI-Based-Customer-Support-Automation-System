"""
tools/vector_store.py
Pure-Python knowledge base using TF-IDF + cosine similarity.
No ChromaDB, no Pinecone – runs fully offline.
"""

import os
import json
import math
import re
from typing import Optional
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def _chunk_text(text: str, chunk_words: int = 400, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start: start + chunk_words]))
        start += chunk_words - overlap
    return chunks


class VectorStore:
    """
    Lightweight TF-IDF vector store.
    Documents are stored in memory after `build_from_directory()`.
    A serialised index is written to `kb_index.json` for persistence.
    """

    INDEX_FILE = "kb_index.json"

    def __init__(self):
        self.documents: list[dict] = []   # [{text, metadata}]
        self.tfidf_matrix: list[dict] = [] # per-doc {term: tfidf}
        self.idf: dict = {}
        self._loaded = False

    # ── Build ─────────────────────────────────────────────────────────────────

    def build_from_directory(self, directory: str = config.KB_DIR) -> None:
        raw_docs: list[dict] = []

        for fname in os.listdir(directory):
            fpath = os.path.join(directory, fname)
            if fname.endswith(".json"):
                with open(fpath, encoding="utf-8") as f:
                    items = json.load(f)
                for item in items:
                    text = f"Q: {item.get('question','')} A: {item.get('answer','')}"
                    raw_docs.append({"text": text, "source": fname,
                                     "category": item.get("category", "")})
            elif fname.endswith(".txt"):
                with open(fpath, encoding="utf-8") as f:
                    content = f.read()
                for chunk in _chunk_text(content, config.KB_CHUNK_WORDS, config.KB_CHUNK_OVERLAP):
                    raw_docs.append({"text": chunk, "source": fname, "category": ""})

        self.documents = raw_docs
        self._build_tfidf()
        self._save_index()
        self._loaded = True

    def _build_tfidf(self) -> None:
        N = len(self.documents)
        tf_list: list[dict] = []

        for doc in self.documents:
            tokens = _tokenize(doc["text"])
            tf: dict = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            total = max(len(tokens), 1)
            tf = {t: c / total for t, c in tf.items()}
            tf_list.append(tf)

        # IDF
        df: dict = {}
        for tf in tf_list:
            for term in tf:
                df[term] = df.get(term, 0) + 1
        self.idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in df.items()}

        # TF-IDF vectors
        self.tfidf_matrix = [
            {t: tf_val * self.idf.get(t, 1) for t, tf_val in tf.items()}
            for tf in tf_list
        ]

    def _cosine(self, vec_a: dict, vec_b: dict) -> float:
        dot = sum(vec_a.get(t, 0) * v for t, v in vec_b.items())
        norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values())) or 1
        norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values())) or 1
        return dot / (norm_a * norm_b)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_index(self) -> None:
        with open(self.INDEX_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "documents": self.documents,
                "tfidf_matrix": self.tfidf_matrix,
                "idf": self.idf,
            }, f)

    def load_index(self) -> bool:
        if not os.path.exists(self.INDEX_FILE):
            return False
        with open(self.INDEX_FILE, encoding="utf-8") as f:
            data = json.load(f)
        self.documents = data["documents"]
        self.tfidf_matrix = data["tfidf_matrix"]
        self.idf = data["idf"]
        self._loaded = True
        return True

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = config.KB_TOP_K) -> list[dict]:
        if not self._loaded:
            if not self.load_index():
                return []

        tokens = _tokenize(query)
        total = max(len(tokens), 1)
        tf_q = {}
        for t in tokens:
            tf_q[t] = tf_q.get(t, 0) + 1
        tf_q = {t: c / total for t, c in tf_q.items()}
        vec_q = {t: tf_val * self.idf.get(t, 1) for t, tf_val in tf_q.items()}

        scores = [
            (i, self._cosine(vec_q, vec_doc))
            for i, vec_doc in enumerate(self.tfidf_matrix)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for i, score in scores[:top_k]:
            if score > 0:
                results.append({
                    "text": self.documents[i]["text"],
                    "source": self.documents[i]["source"],
                    "category": self.documents[i]["category"],
                    "score": round(score, 4),
                })
        return results
