import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol

DIMENSIONS = 384
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REPOSITORY = "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q"
MODEL_REVISION = "faf4aa4225822f3bc6376869cb1164e8e3feedd0"
MODEL_ID = f"{MODEL_REPOSITORY}@{MODEL_REVISION}:fastembed-0.9.1:title-and-text-v1"
SearchMode = Literal["semantic", "exact", "keyword", "hybrid"]
SearchQuery = str | list[float] | tuple[list[float], str]
SLUG_PATTERN = r"[a-z][a-z0-9-]{1,63}"


@dataclass(frozen=True)
class Passage:
    slug: str
    title: str
    text: str

    @property
    def embedding_text(self) -> str:
        return f"{self.title}\n{self.text}"

    @property
    def fingerprint(self) -> str:
        return sha256(self.embedding_text.encode()).hexdigest()


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def load_corpus(path: Path) -> list[Passage]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not 1 <= len(data) <= 5000:
        raise ValueError("Ожидается непустой список из 1–5000 разделов.")
    existing: set[str] = set()
    passages = []
    for row in data:
        if not isinstance(row, dict) or set(row) != {"slug", "title", "text"}:
            raise ValueError("У каждого раздела должны быть поля slug, title и text.")
        if not all(isinstance(value, str) for value in row.values()):
            raise ValueError("Все поля раздела должны быть строками.")
        slug, title, body = row["slug"], row["title"].strip(), row["text"].strip()
        if not re.fullmatch(SLUG_PATTERN, slug) or slug in existing:
            raise ValueError("Идентификаторы разделов должны быть уникальными и состоять из ASCII.")
        if not 1 <= len(title) <= 120 or not 1 <= len(body) <= 900:
            raise ValueError(f"Слишком длинный или пустой раздел {slug}.")
        existing.add(slug)
        passages.append(Passage(slug, title, body))
    return passages
