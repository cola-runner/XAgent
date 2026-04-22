"""Pluggable tool discovery.

    Retriever protocol — any object with .search(query) → [tool_name, ...]
    KeywordRetriever   — the dumb default
    TfidfRetriever     — pure-stdlib, good up to ~a few hundred tools
    EmbeddingRetriever — optional; uses an embedding function you supply
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Iterable, Protocol

from .registry import ToolRegistry, ToolSpec


class Retriever(Protocol):
    def search(self, query: str, limit: int = 5) -> list[str]: ...


_TOK = re.compile(r"[a-z0-9一-鿿]+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def _doc_for(spec: ToolSpec) -> str:
    return " ".join([spec.name, spec.summary, *spec.tags])


class KeywordRetriever:
    def __init__(self, registry: ToolRegistry) -> None:
        self._reg = registry

    def search(self, query: str, limit: int = 5) -> list[str]:
        q = set(_tokens(query))
        scored: list[tuple[int, str]] = []
        for name in self._reg.names():
            doc = _tokens(_doc_for(self._reg.get(name)))
            score = sum(1 for t in doc if t in q)
            if score:
                scored.append((score, name))
        scored.sort(key=lambda x: -x[0])
        return [n for _, n in scored[:limit]]


class TfidfRetriever:
    """TF-IDF over the tool index. Zero deps, surprisingly effective."""
    def __init__(self, registry: ToolRegistry) -> None:
        self._reg = registry
        self._docs: dict[str, Counter[str]] = {}
        self._idf: dict[str, float] = {}
        self.rebuild()

    def rebuild(self) -> None:
        self._docs.clear()
        df: Counter[str] = Counter()
        for name in self._reg.names():
            toks = _tokens(_doc_for(self._reg.get(name)))
            self._docs[name] = Counter(toks)
            for t in set(toks):
                df[t] += 1
        n = max(1, len(self._docs))
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def search(self, query: str, limit: int = 5) -> list[str]:
        qtoks = _tokens(query)
        if not qtoks:
            return []
        scored: list[tuple[float, str]] = []
        for name, tf in self._docs.items():
            score = sum(tf[t] * self._idf.get(t, 0.0) for t in qtoks)
            if score > 0:
                scored.append((score, name))
        scored.sort(key=lambda x: -x[0])
        return [n for _, n in scored[:limit]]


EmbedFn = Callable[[Iterable[str]], list[list[float]]]


class EmbeddingRetriever:
    """BYO embedding function. Index is built at construction time.

    Example (sentence-transformers):
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("all-MiniLM-L6-v2")
        retriever = EmbeddingRetriever(registry, lambda xs: m.encode(list(xs)).tolist())
    """
    def __init__(self, registry: ToolRegistry, embed: EmbedFn) -> None:
        self._reg = registry
        self._embed = embed
        self._names: list[str] = []
        self._vecs: list[list[float]] = []
        self.rebuild()

    def rebuild(self) -> None:
        self._names = self._reg.names()
        docs = [_doc_for(self._reg.get(n)) for n in self._names]
        self._vecs = self._embed(docs) if docs else []

    def search(self, query: str, limit: int = 5) -> list[str]:
        if not self._vecs:
            return []
        q = self._embed([query])[0]
        qn = _norm(q)
        scored = [(_cos(v, q, qn), n) for v, n in zip(self._vecs, self._names)]
        scored.sort(key=lambda x: -x[0])
        return [n for _, n in scored[:limit]]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v)) or 1.0


def _cos(a: list[float], b: list[float], bn: float) -> float:
    an = _norm(a)
    return sum(x * y for x, y in zip(a, b)) / (an * bn)
