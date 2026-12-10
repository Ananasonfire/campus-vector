import json

import pytest

from campus_vector.domain import DIMENSIONS, MODEL_ID, Hit, Passage, load_corpus
from campus_vector.service import checked_embeddings, compose_answer, index_corpus


def unit_vector(position=0):
    result = [0.0] * DIMENSIONS
    result[position] = 1.0
    return result


class TestEmbedder:
    __test__ = False

    def __init__(self):
        self.batches = []

    def embed(self, texts):
        self.batches.append(texts)
        return [unit_vector(0 if "справк" in text.lower() else 1) for text in texts]


def test_extract_quotes_source_and_omits_low_scoring_passage():
    passage = Passage("source-a", "Справка", "Ответ берётся из этого раздела.")
    answer = compose_answer([Hit(passage, 0.67)])
    assert answer.found and answer.answer == passage.text
    assert answer.sources[0].url == "/sources/source-a"
    assert not compose_answer([Hit(passage, 0.2)]).found
    assert not compose_answer([]).sources


def test_reindex_calculates_only_changed_sections_and_tracks_deletions():
    saved = Passage("source-a", "Справка", "Текст прежний.")
    changed = Passage("source-b", "Расписание", "Новый текст.")

    class Store:
        def snapshot(self):
            return 7, MODEL_ID, {saved.slug: saved.fingerprint, changed.slug: "old", "gone": "old"}

        def sync(self, revision, updates, remove):
            assert revision == 7
            assert updates == [(changed, unit_vector(1))]
            assert remove == ["gone"]

    embedder = TestEmbedder()
    report = index_corpus(Store(), embedder, [saved, changed])
    assert (report.updated, report.unchanged, report.removed) == (1, 1, 1)
    assert embedder.batches == [[changed.embedding_text]]


def test_bad_vector_is_rejected_before_it_reaches_the_database():
    class InvalidEmbedder:
        def embed(self, texts):
            return [[0.0] * DIMENSIONS]

    with pytest.raises(ValueError, match="384"):
        checked_embeddings(InvalidEmbedder(), ["тест"])


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text(
        json.dumps([{"slug": "same-id", "title": "A", "text": "B"}] * 2), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="уникальными"):
        load_corpus(path)
