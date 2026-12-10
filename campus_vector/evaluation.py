from statistics import median
from time import perf_counter
from typing import TypedDict

from .database import PgVectorStore
from .domain import Embedder
from .service import checked_embeddings, compose_answer


class Example(TypedDict):
    question: str
    expected: str | None


def evaluate(store: PgVectorStore, embedder: Embedder, examples: list[Example]) -> dict:
    vectors = checked_embeddings(embedder, [example["question"] for example in examples])
    semantic_correct = keyword_correct = hybrid_correct = answers_correct = abstained = 0
    overlap = []
    hnsw_times, exact_times = [], []
    outcomes = []
    for example, vector in zip(examples, vectors, strict=True):
        start = perf_counter()
        semantic = store.search(vector, "semantic", 3, force_index=True)
        hnsw_times.append((perf_counter() - start) * 1000)
        start = perf_counter()
        exact = store.search(vector, "exact", 3)
        exact_times.append((perf_counter() - start) * 1000)
        keyword = store.search(example["question"], "keyword", 3)
        hybrid = store.search((vector, example["question"]), "hybrid", 3)
        semantic_ids = [hit.passage.slug for hit in semantic]
        exact_ids = [hit.passage.slug for hit in exact]
        keyword_ids = [hit.passage.slug for hit in keyword]
        hybrid_ids = [hit.passage.slug for hit in hybrid]
        overlap.append(
            len(set(semantic_ids) & set(exact_ids)) / len(exact_ids) if exact_ids else 1.0
        )
        answer = compose_answer(hybrid)
        cited = answer.sources[0].slug if answer.sources else None
        expected = example["expected"]
        if expected is not None:
            semantic_correct += expected in semantic_ids
            keyword_correct += expected in keyword_ids
            hybrid_correct += expected in hybrid_ids
            answers_correct += cited == expected
        else:
            abstained += not answer.found
        outcomes.append(
            {
                **example,
                "semantic": semantic_ids,
                "keyword": keyword_ids,
                "hybrid": hybrid_ids,
                "cited": cited,
                "top_similarity": round(hybrid[0].score, 4) if hybrid else None,
            }
        )
    known = sum(example["expected"] is not None for example in examples)
    return {
        "answerable": known,
        "out_of_scope": len(examples) - known,
        "semantic_hit_at_3": semantic_correct,
        "keyword_hit_at_3": keyword_correct,
        "hybrid_hit_at_3": hybrid_correct,
        "correct_citation": answers_correct,
        "correct_abstention": abstained,
        "ann_recall_at_3": round(sum(overlap) / len(overlap), 3),
        "hnsw_median_ms": round(median(hnsw_times), 3),
        "exact_median_ms": round(median(exact_times), 3),
        "outcomes": outcomes,
    }
