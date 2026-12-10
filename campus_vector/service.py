from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from .domain import DIMENSIONS, MODEL_ID, Embedder, Hit, Passage, SearchMode, SearchQuery

DEFAULT_THRESHOLD = 0.45


class IndexStore(Protocol):
    def snapshot(self) -> tuple[int, str | None, dict[str, str]]: ...
    def sync(
        self, revision: int, updates: list[tuple[Passage, list[float]]], remove: list[str]
    ) -> None: ...


class SearchStore(Protocol):
    def search(self, query: SearchQuery, mode: SearchMode, limit: int) -> list[Hit]: ...


@dataclass(frozen=True)
class IndexReport:
    updated: int
    unchanged: int
    removed: int


@dataclass(frozen=True)
class Citation:
    slug: str
    title: str
    url: str
    score: float


@dataclass(frozen=True)
class Answer:
    found: bool
    answer: str
    sources: list[Citation]


def checked_embeddings(embedder: Embedder, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = embedder.embed(texts)
    if len(vectors) != len(texts) or any(
        len(vector) != DIMENSIONS or not all(isfinite(x) for x in vector) or not any(vector)
        for vector in vectors
    ):
        raise ValueError(f"Модель должна возвращать конечные ненулевые векторы длины {DIMENSIONS}.")
    return vectors


def index_corpus(store: IndexStore, embedder: Embedder, passages: list[Passage]) -> IndexReport:
    if not passages:
        raise ValueError("Пустой корпус не индексируется.")
    revision, old_model, fingerprints = store.snapshot()
    submitted = {item.slug for item in passages}
    changed = [
        item
        for item in passages
        if old_model != MODEL_ID or fingerprints.get(item.slug) != item.fingerprint
    ]
    removed = sorted(fingerprints.keys() - submitted)
    if changed or removed:
        vectors = checked_embeddings(embedder, [item.embedding_text for item in changed])
        store.sync(revision, list(zip(changed, vectors, strict=True)), removed)
    return IndexReport(len(changed), len(passages) - len(changed), len(removed))


def search(
    store: SearchStore, embedder: Embedder, question: str, mode: SearchMode, limit: int
) -> list[Hit]:
    if mode == "keyword":
        return store.search(question, mode, limit)
    vector = checked_embeddings(embedder, [question])[0]
    query = (vector, question) if mode == "hybrid" else vector
    return store.search(query, mode, limit)


def cite(hit: Hit) -> Citation:
    item = hit.passage
    return Citation(item.slug, item.title, f"/sources/{item.slug}", round(hit.score, 4))


def compose_answer(hits: list[Hit], threshold: float = DEFAULT_THRESHOLD) -> Answer:
    if hits and hits[0].score >= threshold:
        first = hits[0]
        return Answer(True, first.passage.text, [cite(first)])
    return Answer(False, "В учебной базе не нашлось достаточно близкого ответа.", [])
