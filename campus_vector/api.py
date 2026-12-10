from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .database import CorpusUnavailable, PgVectorStore, database_url
from .domain import SLUG_PATTERN, Embedder, Passage, SearchMode
from .embeddings import LocalEmbeddings
from .service import Answer, Citation, cite, compose_answer, search

Question = Annotated[str, Field(min_length=3, max_length=400)]


class AskInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: Question


class SearchInput(AskInput):
    mode: SearchMode = "semantic"
    limit: Annotated[int, Field(ge=1, le=10, strict=True)] = 3


@dataclass(frozen=True)
class SearchResult:
    source: Citation
    text: str


def create_app(store: PgVectorStore, embedder: Embedder) -> FastAPI:
    app = FastAPI(title="Campus Vector", description="Учебный ассистент на PostgreSQL и pgvector")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    @app.exception_handler(CorpusUnavailable)
    @app.exception_handler(PoolTimeout)
    @app.exception_handler(OperationalError)
    async def unavailable(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": "База знаний временно недоступна."}, status_code=503)

    @app.get("/health/ready")
    def ready() -> dict[str, str]:
        if not store.ready():
            raise HTTPException(503, "База знаний ещё не проиндексирована.")
        return {"status": "ready"}

    @app.post("/ask", response_model=Answer)
    def ask(body: AskInput) -> Answer:
        return compose_answer(search(store, embedder, body.question, "hybrid", 3))

    @app.post("/search")
    def find(body: SearchInput) -> list[SearchResult]:
        return [
            SearchResult(cite(hit), hit.passage.text)
            for hit in search(store, embedder, body.question, body.mode, body.limit)
        ]

    @app.get("/sources/{slug}")
    def source(slug: Annotated[str, Path(pattern=f"^{SLUG_PATTERN}$")]) -> Passage:
        passage = store.source(slug)
        if passage is None:
            raise HTTPException(404, "Раздел не найден.")
        return passage

    return app


def app_factory() -> FastAPI:
    store = PgVectorStore(database_url())
    app = create_app(store, LocalEmbeddings())

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        with store:
            yield

    app.router.lifespan_context = lifespan
    return app
