import os
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo
from test_service import TestEmbedder, unit_vector

from campus_vector.api import create_app
from campus_vector.database import CorpusChanged, CorpusUnavailable, PgVectorStore, migrate
from campus_vector.domain import Passage
from campus_vector.service import index_corpus

pytestmark = pytest.mark.postgres


@pytest.fixture
def store():
    url = os.environ.get("CAMPUS_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set CAMPUS_TEST_DATABASE_URL to use a real PostgreSQL server")
    schema = f"test_{uuid4().hex}"
    identifier = sql.Identifier(schema)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        try:
            test_url = make_conninfo(url, options=f"-c search_path={schema},public")
            migrate(test_url)
            with PgVectorStore(test_url) as store:
                yield store
        finally:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


def test_vector_search_uses_index_and_exact_scan_returns_same_neighbors(store):
    passages = [
        Passage("certificate", "Справка", "Как заказать документ"),
        Passage("timetable", "Расписание", "Аудитории и время занятий"),
    ]
    embedder = TestEmbedder()
    assert index_corpus(store, embedder, passages).updated == 2
    assert index_corpus(store, embedder, passages).unchanged == 2
    assert len(embedder.batches) == 1
    vector = unit_vector()
    assert store.search(vector, "semantic", 1, force_index=True)[0].passage.slug == "certificate"
    assert store.search(vector, "exact", 1)[0].score == pytest.approx(1.0)
    assert store.search("расписание", "keyword", 1)[0].passage.slug == "timetable"
    assert "passages_embedding_hnsw" in store.explain(vector, "semantic")
    assert "Seq Scan on passages" in store.explain(vector, "exact")


def test_write_rejects_stale_snapshot_and_reindex_removes_old_passage(store):
    data = [
        Passage("old-doc", "Справка", "Старое содержание"),
        Passage("keep-doc", "Расписание", "Аудитории"),
    ]
    revision, _, _ = store.snapshot()
    index_corpus(store, TestEmbedder(), data)
    with pytest.raises(CorpusChanged):
        store.sync(revision, [], ["keep-doc"])
    assert store.source("keep-doc") is not None
    assert index_corpus(store, TestEmbedder(), data[1:]).removed == 1
    assert store.source("old-doc") is None


def test_api_flow_against_postgres(store):
    embedder = TestEmbedder()
    with TestClient(create_app(store, embedder)) as app:
        assert app.get("/health/ready").status_code == 503
        with pytest.raises(CorpusUnavailable):
            store.search(unit_vector(), "semantic", 1)
        passage = Passage("certificate", "Справка", "Закажите документ в кабинете.")
        index_corpus(store, embedder, [passage])
        answer = app.post("/ask", json={"question": "Где моя справка?"}).json()
        assert answer["found"] and answer["answer"] == passage.text
        assert app.get(answer["sources"][0]["url"]).json()["text"] == passage.text
        assert not app.post("/ask", json={"question": "Как сварить суп?"}).json()["found"]
        assert app.post("/search", json={"question": "Справка", "limit": 100}).status_code == 422
