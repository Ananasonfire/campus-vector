import os
import re
from importlib.resources import files

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from .domain import MODEL_ID, Hit, Passage, SearchMode, SearchQuery

SEMANTIC_SQL = """
    SELECT slug, title, body, 1 - (embedding <=> %(query)s) AS score
    FROM passages
    ORDER BY embedding <=> %(query)s
    LIMIT %(limit)s
"""

KEYWORD_SQL = """
    WITH input AS (
        SELECT to_tsquery('simple', string_agg(quote_literal(term), ' | ')) AS query
        FROM unnest(tsvector_to_array(to_tsvector('russian', %(text)s))) AS token(term)
    )
    SELECT slug, title, body, ts_rank(search_document, query) AS score
    FROM passages CROSS JOIN input
    WHERE search_document @@ query
    ORDER BY score DESC, slug
    LIMIT %(limit)s
"""

HYBRID_SQL = f"""
    WITH nearest AS MATERIALIZED ({SEMANTIC_SQL}),
         terms AS MATERIALIZED ({KEYWORD_SQL}),
         ranks AS (SELECT slug, row_number() OVER (ORDER BY score DESC, slug) AS rank FROM terms)
    SELECT nearest.slug, nearest.title, nearest.body, nearest.score
    FROM nearest LEFT JOIN ranks USING (slug)
    ORDER BY nearest.score + COALESCE(0.16 / ranks.rank, 0) DESC, nearest.slug
    LIMIT %(result_limit)s
"""

UPSERT_SQL = """
    INSERT INTO passages (slug, title, body, fingerprint, embedding)
    VALUES (%s, %s, %s, %s, %s)
    ON CONFLICT (slug) DO UPDATE SET
        title = EXCLUDED.title, body = EXCLUDED.body,
        fingerprint = EXCLUDED.fingerprint, embedding = EXCLUDED.embedding
"""


class CorpusUnavailable(RuntimeError):
    pass


class CorpusChanged(RuntimeError):
    pass


def database_url() -> str:
    return os.environ.get(
        "DATABASE_URL", "postgresql://campus:local_demo_only@127.0.0.1:55448/campus"
    )


def migrate(url: str) -> None:
    sql = files("campus_vector").joinpath("resources", "001_vector.sql").read_text(encoding="utf-8")
    with psycopg.connect(url, connect_timeout=5) as conn:
        conn.execute(sql)


class PgVectorStore:
    def __init__(self, url: str) -> None:
        self.pool = ConnectionPool(
            conninfo=url,
            kwargs={"autocommit": True, "connect_timeout": 5},
            configure=register_vector,
            min_size=1,
            max_size=4,
            timeout=5,
            open=False,
        )

    def __enter__(self):
        try:
            self.pool.open(wait=True, timeout=8)
        except Exception:
            self.pool.close()
            raise
        return self

    def __exit__(self, *_):
        self.pool.close()

    def snapshot(self) -> tuple[int, str | None, dict[str, str]]:
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            state = conn.execute("SELECT revision, model_id FROM corpus_state WHERE id").fetchone()
            if state is None:
                raise CorpusUnavailable("Выполните миграцию.")
            fingerprints = dict(conn.execute("SELECT slug, fingerprint FROM passages").fetchall())
            return state[0], state[1], fingerprints

    def sync(
        self, revision: int, updates: list[tuple[Passage, list[float]]], remove: list[str]
    ) -> None:
        with self.pool.connection() as conn, conn.transaction():
            state = conn.execute("SELECT revision FROM corpus_state WHERE id FOR UPDATE").fetchone()
            if state != (revision,):
                raise CorpusChanged("База изменилась во время индексации. Повторите команду.")
            with conn.cursor() as cursor:
                if updates:
                    cursor.executemany(
                        UPSERT_SQL,
                        [
                            (item.slug, item.title, item.text, item.fingerprint, Vector(vector))
                            for item, vector in updates
                        ],
                    )
            if remove:
                conn.execute("DELETE FROM passages WHERE slug = ANY(%s)", (remove,))
            conn.execute(
                "UPDATE corpus_state SET model_id = %s, revision = revision + 1 WHERE id",
                (MODEL_ID,),
            )

    def ready(self) -> bool:
        with self.pool.connection() as conn:
            return conn.execute("SELECT model_id FROM corpus_state WHERE id").fetchone() == (
                MODEL_ID,
            )

    def source(self, slug: str) -> Passage | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT slug, title, body FROM passages WHERE slug = %s", (slug,)
            ).fetchone()
            return Passage(*row) if row else None

    def _query(
        self,
        query: SearchQuery,
        mode: SearchMode,
        limit: int,
        *,
        explain: bool = False,
        force_index: bool = False,
    ) -> list:
        if not 1 <= limit <= 10:
            raise ValueError("Лимит должен быть от 1 до 10.")
        if mode == "keyword" and isinstance(query, str):
            statement, params = KEYWORD_SQL, {"text": query, "limit": limit}
        elif mode == "hybrid" and isinstance(query, tuple):
            vector, question = query
            statement = HYBRID_SQL
            params = {"query": Vector(vector), "text": question, "limit": 10, "result_limit": limit}
        elif mode in {"semantic", "exact"} and isinstance(query, list):
            statement, params = SEMANTIC_SQL, {"query": Vector(query), "limit": limit}
        else:
            raise ValueError("Тип запроса не соответствует режиму поиска.")
        with self.pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '4s'")
            if conn.execute("SELECT model_id FROM corpus_state WHERE id").fetchone() != (MODEL_ID,):
                raise CorpusUnavailable("Сначала загрузите корпус текущей версией модели.")
            if mode == "exact":
                conn.execute("SET LOCAL enable_indexscan = off")
                conn.execute("SET LOCAL enable_bitmapscan = off")
            elif mode in {"semantic", "hybrid"}:
                conn.execute("SET LOCAL hnsw.ef_search = 64")
                if explain or force_index:
                    conn.execute("SET LOCAL enable_seqscan = off")
            if explain:
                statement = "EXPLAIN (ANALYZE, BUFFERS) " + statement
            return conn.execute(statement, params).fetchall()

    def search(
        self, query: SearchQuery, mode: SearchMode, limit: int, *, force_index: bool = False
    ) -> list[Hit]:
        return [
            Hit(Passage(slug, title, body), float(score))
            for slug, title, body, score in self._query(query, mode, limit, force_index=force_index)
        ]

    def explain(self, query: list[float], mode: SearchMode, limit: int = 3) -> str:
        if mode not in {"semantic", "exact"}:
            raise ValueError("EXPLAIN демонстрирует только векторные режимы.")
        plan = "\n".join(row[0] for row in self._query(query, mode, limit, explain=True))
        return re.sub(r"'\[[^\]\n]+\]'::vector", "'<query embedding>'::vector", plan)
