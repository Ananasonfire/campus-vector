CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE IF NOT EXISTS corpus_state (
    id boolean PRIMARY KEY DEFAULT true CHECK (id),
    model_id text,
    revision bigint NOT NULL DEFAULT 0
);

INSERT INTO corpus_state (id) VALUES (true) ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS passages (
    slug text PRIMARY KEY,
    title text NOT NULL,
    body text NOT NULL,
    fingerprint char(64) NOT NULL,
    embedding vector(384) NOT NULL,
    search_document tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('russian', title), 'A') ||
        setweight(to_tsvector('russian', body), 'B')
    ) STORED,
    CHECK (vector_norm(embedding) > 0)
);

CREATE INDEX IF NOT EXISTS passages_embedding_hnsw
    ON passages USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS passages_search_gin ON passages USING gin (search_document);
