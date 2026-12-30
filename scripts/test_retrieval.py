"""Evaluate semantic retrieval against the ChurnGuard knowledge base."""

import json
from pathlib import Path

import numpy as np

from fastembed import TextEmbedding
from qdrant_client import QdrantClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VECTOR_DIR = (
    PROJECT_ROOT / "data" / "vector_store"
)

CACHE_DIR = (
    PROJECT_ROOT / "data" / "embedding_cache"
)

REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

COLLECTION_NAME = "churnguard_knowledge"

TOP_K = 3


TEST_QUERIES = [

    {
        "id": "Q01",
        "question": (
            "How can I temporarily pause automatic payments?"
        ),
        "expected_chunk": "DOC01_CH02"
    },

    {
        "id": "Q02",
        "question": (
            "How can I update my billing email address?"
        ),
        "expected_chunk": "DOC02_CH02"
    },

    {
        "id": "Q03",
        "question": (
            "How do I restart my Wi-Fi gateway?"
        ),
        "expected_chunk": "DOC03_CH01"
    },

    {
        "id": "Q04",
        "question": (
            "What is the difference between "
            "download and upload speeds?"
        ),
        "expected_chunk": "DOC04_CH02"
    },

    {
        "id": "Q05",
        "question": (
            "What is network jitter and how does "
            "it affect online gaming?"
        ),
        "expected_chunk": "DOC04_CH04"
    }
]


def main():

    print("=" * 70)

    print("CHURNGUARD SEMANTIC RETRIEVAL EVALUATION")

    print("=" * 70)

    model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(CACHE_DIR),
        threads=4,
        providers=["CPUExecutionProvider"]
    )

    client = QdrantClient(
        path=str(VECTOR_DIR)
    )

    results = []

    try:

        if not client.collection_exists(
            collection_name=COLLECTION_NAME
        ):

            raise RuntimeError(
                "Knowledge collection not found."
            )

        count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        print("Collection:", COLLECTION_NAME)

        print("Available knowledge chunks:", count)

        print("Retrieval depth:", TOP_K)

        for query in TEST_QUERIES:

            question = query["question"]

            expected = query["expected_chunk"]

            query_vector = next(
                model.query_embed([question])
            )

            response = client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector.tolist(),
                limit=TOP_K,
                with_payload=True
            )

            matches = response.points

            retrieved_ids = [
                point.payload["chunk_id"]
                for point in matches
            ]

            rank = (
                retrieved_ids.index(expected) + 1
                if expected in retrieved_ids
                else None
            )

            top_1_hit = rank == 1

            top_3_hit = rank is not None

            reciprocal_rank = (
                1.0 / rank
                if rank is not None
                else 0.0
            )

            print("\n" + "-" * 70)

            print(
                f"{query['id']}: {question}"
            )

            print("Expected chunk:", expected)

            print("\nRetrieved chunks:")

            retrieved_records = []

            for position, point in enumerate(
                matches,
                start=1
            ):

                payload = point.payload

                print(
                    f"{position}. "
                    f"{payload['chunk_id']} | "
                    f"{point.score:.4f} | "
                    f"{payload['section']}"
                )

                retrieved_records.append({

                    "rank": position,

                    "chunk_id": payload["chunk_id"],

                    "section": payload["section"],

                    "score": float(point.score),

                    "source_url": payload["source_url"],

                    "text": payload["text"]
                })

            print(
                "\nTop-1 match:",
                "Passed" if top_1_hit else "Missed"
            )

            print(
                "Top-3 match:",
                "Passed" if top_3_hit else "Missed"
            )

            results.append({

                "query_id": query["id"],

                "question": question,

                "expected_chunk": expected,

                "retrieved_chunks": retrieved_records,

                "expected_chunk_rank": rank,

                "top_1_hit": top_1_hit,

                "top_3_hit": top_3_hit,

                "reciprocal_rank": reciprocal_rank
            })

    finally:

        client.close()

    # Aggregate retrieval metrics
    top_1_accuracy = float(
        np.mean([
            item["top_1_hit"]
            for item in results
        ])
    )

    hit_rate_at_3 = float(
        np.mean([
            item["top_3_hit"]
            for item in results
        ])
    )

    mrr_at_3 = float(
        np.mean([
            item["reciprocal_rank"]
            for item in results
        ])
    )

    report = {

        "embedding_model": MODEL_NAME,

        "collection_name": COLLECTION_NAME,

        "available_chunks": count,

        "evaluation_queries": len(results),

        "top_k": TOP_K,

        "top_1_accuracy": top_1_accuracy,

        "hit_rate_at_3": hit_rate_at_3,

        "mrr_at_3": mrr_at_3,

        "results": results
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR
        / "initial_retrieval_evaluation.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print("INITIAL RETRIEVAL EVALUATION SUMMARY")

    print("=" * 70)

    print("Evaluation queries:", len(results))

    print(
        f"Top-1 Accuracy: {top_1_accuracy:.2%}"
    )

    print(
        f"Hit Rate@3: {hit_rate_at_3:.2%}"
    )

    print(
        f"MRR@3: {mrr_at_3:.4f}"
    )

    print("\nReport saved to:", report_path)

    print("\nRetrieval evaluation completed.")


if __name__ == "__main__":

    main()
