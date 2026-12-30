"""Extended semantic retrieval evaluation for ChurnGuard."""

import json
import time

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from fastembed import TextEmbedding
from qdrant_client import QdrantClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VECTOR_DIR = PROJECT_ROOT / "data" / "vector_store"
CACHE_DIR = PROJECT_ROOT / "data" / "embedding_cache"
REPORT_DIR = PROJECT_ROOT / "reports"

CHUNK_FILE = (
    PROJECT_ROOT
    / "documents"
    / "chunks"
    / "knowledge_chunks.json"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "churnguard_knowledge"

TOP_K = 3


# ---------------------------------------------------------
# Evaluation dataset
# ---------------------------------------------------------

TEST_CASES = [

    # Direct retrieval: 10 questions

    (
        "D01", "Direct",
        "Which payment methods can I use to set up AutoPay?",
        ["DOC01_CH01"]
    ),
    (
        "D02", "Direct",
        "How can I update my paperless billing email address?",
        ["DOC02_CH02"]
    ),
    (
        "D03", "Direct",
        "How do I restart my Wi-Fi gateway?",
        ["DOC03_CH01"]
    ),
    (
        "D04", "Direct",
        "What is the difference between download and upload speeds?",
        ["DOC04_CH02"]
    ),
    (
        "D05", "Direct",
        "Why might my first AT&T bill include one-time fees?",
        ["DOC05_CH01"]
    ),
    (
        "D06", "Direct",
        "How can I change my wireless or internet service online?",
        ["DOC06_CH01"]
    ),
    (
        "D07", "Direct",
        "What devices are protected by ActiveArmor internet security?",
        ["DOC07_CH01"]
    ),
    (
        "D08", "Direct",
        "What are the alternatives to cancelling my internet service?",
        ["DOC08_CH02"]
    ),
    (
        "D09", "Direct",
        "How can I check whether there is an internet outage?",
        ["DOC09_CH01", "DOC03_CH02"]
    ),
    (
        "D10", "Direct",
        "What phone number should I call to cancel U-verse TV?",
        ["DOC08_CH04"]
    ),

    # Paraphrased retrieval: 10 questions

    (
        "P01", "Paraphrased",
        "Can I skip the automatic withdrawal this month "
        "and have it resume next month?",
        ["DOC01_CH02"]
    ),
    (
        "P02", "Paraphrased",
        "I want physical invoices delivered to my mailbox "
        "instead of electronic statements.",
        ["DOC02_CH01"]
    ),
    (
        "P03", "Paraphrased",
        "Can paying automatically and receiving digital "
        "invoices reduce my monthly costs?",
        ["DOC02_CH03"]
    ),
    (
        "P04", "Paraphrased",
        "My web pages take forever to load. "
        "Where can I get help?",
        ["DOC03_CH03"]
    ),
    (
        "P05", "Paraphrased",
        "Why does my connection become slower when "
        "many household devices are online?",
        ["DOC04_CH03", "DOC03_CH03"]
    ),
    (
        "P06", "Paraphrased",
        "I joined halfway through the billing cycle. "
        "Why am I charged for those extra days?",
        ["DOC05_CH02"]
    ),
    (
        "P07", "Paraphrased",
        "Where can I compare mobile packages and find "
        "faster broadband available near my home?",
        ["DOC06_CH02"]
    ),
    (
        "P08", "Paraphrased",
        "Which application lets me activate the "
        "provider's home network protection?",
        ["DOC07_CH02"]
    ),
    (
        "P09", "Paraphrased",
        "I'm relocating but would prefer to keep "
        "my existing broadband subscription.",
        ["DOC08_CH02"]
    ),
    (
        "P10", "Paraphrased",
        "Where can I monitor my usage before "
        "the monthly invoice is issued?",
        ["DOC05_CH03"]
    ),

    # Challenging retrieval: 5 questions

    (
        "C01", "Challenging",
        "I want to permanently disable automatic payments. "
        "Will I lose the associated discount?",
        ["DOC01_CH03"]
    ),
    (
        "C02", "Challenging",
        "Which speed test measures the connection entering "
        "my home rather than my smartphone's connection?",
        ["DOC04_CH01"]
    ),
    (
        "C03", "Challenging",
        "Can fluctuating packet delays cause choppy audio "
        "during video conferences?",
        ["DOC04_CH04"]
    ),
    (
        "C04", "Challenging",
        "Does network security warn me about default device "
        "passwords, and should I still use antivirus software?",
        ["DOC07_CH03"]
    ),
    (
        "C05", "Challenging",
        "If I remove Internet Air from a bundled account, "
        "could I lose discounts and when will service end?",
        ["DOC08_CH03"]
    ),

    # Out-of-scope: 5 questions

    (
        "O01", "Out-of-Scope",
        "What is the current share price of AT&T?",
        []
    ),
    (
        "O02", "Out-of-Scope",
        "What exact retention discount is customer "
        "7590-VHVEG eligible to receive?",
        []
    ),
    (
        "O03", "Out-of-Scope",
        "How can I apply for a mortgage in Malaysia?",
        []
    ),
    (
        "O04", "Out-of-Scope",
        "What is the exact monthly price of a new "
        "AT&T unlimited mobile plan today?",
        []
    ),
    (
        "O05", "Out-of-Scope",
        "What medication should I take for a headache?",
        []
    )
]


def calculate_metrics(records):
    """Calculate retrieval metrics for answerable questions."""

    if not records:
        return {}

    return {
        "queries": len(records),
        "top_1_accuracy": mean(
            item["top_1_hit"] for item in records
        ),
        "hit_rate_at_3": mean(
            item["top_3_hit"] for item in records
        ),
        "mrr_at_3": mean(
            item["reciprocal_rank"] for item in records
        ),
        "average_retrieval_ms": mean(
            item["retrieval_ms"] for item in records
        ),
        "average_top_score": mean(
            item["top_score"] for item in records
        )
    }


def print_metrics(label, metrics):

    print(f"\n{label}")
    print("Queries:", metrics["queries"])

    print(
        f"Top-1 Accuracy: "
        f"{metrics['top_1_accuracy']:.2%}"
    )

    print(
        f"Hit Rate@3: "
        f"{metrics['hit_rate_at_3']:.2%}"
    )

    print(
        f"MRR@3: {metrics['mrr_at_3']:.4f}"
    )

    print(
        f"Average retrieval time: "
        f"{metrics['average_retrieval_ms']:.2f} ms"
    )


def main():

    print("=" * 70)
    print("CHURNGUARD EXTENDED RETRIEVAL EVALUATION")
    print("=" * 70)

    chunks = json.loads(
        CHUNK_FILE.read_text(encoding="utf-8")
    )

    known_ids = {
        chunk["chunk_id"] for chunk in chunks
    }

    # Validate the evaluation dataset before testing.

    assert len(TEST_CASES) == 30

    assert len({
        case[0] for case in TEST_CASES
    }) == 30

    for query_id, category, question, expected in TEST_CASES:

        if not set(expected).issubset(known_ids):
            raise ValueError(
                f"Unknown expected chunk in {query_id}"
            )

        if category != "Out-of-Scope" and not expected:
            raise ValueError(
                f"Missing expected answer in {query_id}"
            )

    print("Evaluation dataset validation: Passed")

    model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(CACHE_DIR),
        threads=4,
        providers=["CPUExecutionProvider"]
    )

    # Warm up the embedding model before measuring latency.
    next(model.query_embed(["Warm-up query"]))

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

        if count != len(chunks):
            raise RuntimeError(
                "Vector database and chunk file counts differ."
            )

        print("Collection:", COLLECTION_NAME)
        print("Available chunks:", count)
        print("Evaluation questions:", len(TEST_CASES))
        print("Retrieval depth:", TOP_K)

        for query_id, category, question, expected in TEST_CASES:

            start_time = time.perf_counter()

            vector = next(
                model.query_embed([question])
            )

            response = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector.tolist(),
                limit=TOP_K,
                with_payload=True
            )

            retrieval_ms = (
                time.perf_counter() - start_time
            ) * 1000

            points = response.points

            if not points:
                raise RuntimeError(
                    f"No retrieval results for {query_id}"
                )

            retrieved = []

            for position, point in enumerate(
                points, start=1
            ):

                payload = point.payload

                retrieved.append({
                    "rank": position,
                    "chunk_id": payload["chunk_id"],
                    "section": payload["section"],
                    "score": float(point.score),
                    "source_url": payload["source_url"],
                    "text": payload["text"]
                })

            relevant_ranks = [
                item["rank"]
                for item in retrieved
                if item["chunk_id"] in expected
            ]

            rank = (
                min(relevant_ranks)
                if relevant_ranks
                else None
            )

            answerable = category != "Out-of-Scope"

            record = {
                "query_id": query_id,
                "category": category,
                "question": question,
                "answerable": answerable,
                "expected_chunks": expected,
                "retrieved_chunks": retrieved,
                "first_relevant_rank": rank,
                "top_1_hit": (
                    rank == 1 if answerable else None
                ),
                "top_3_hit": (
                    rank is not None if answerable else None
                ),
                "reciprocal_rank": (
                    (1.0 / rank if rank else 0.0)
                    if answerable else None
                ),
                "top_score": retrieved[0]["score"],
                "retrieval_ms": retrieval_ms
            }

            results.append(record)

            print("\n" + "-" * 70)
            print(f"{query_id} | {category}")
            print("Question:", question)

            print(
                "Expected:",
                ", ".join(expected)
                if expected else "No supported answer"
            )

            for item in retrieved:

                print(
                    f"{item['rank']}. "
                    f"{item['chunk_id']} | "
                    f"{item['score']:.4f} | "
                    f"{item['section']}"
                )

            if answerable:

                print(
                    "Top-1:",
                    "Passed" if rank == 1 else "Missed"
                )

                print(
                    "Top-3:",
                    "Passed" if rank else "Missed"
                )

            else:

                print(
                    "Out-of-scope top score:",
                    f"{record['top_score']:.4f}"
                )

                print(
                    "Rejection assessment: "
                    "Pending answer-generation evaluation"
                )

            print(
                f"Retrieval time: {retrieval_ms:.2f} ms"
            )

    finally:

        client.close()

    answerable_results = [
        item for item in results
        if item["answerable"]
    ]

    out_of_scope_results = [
        item for item in results
        if not item["answerable"]
    ]

    overall = calculate_metrics(answerable_results)

    category_metrics = {}

    for category in [
        "Direct",
        "Paraphrased",
        "Challenging"
    ]:

        category_metrics[category] = calculate_metrics([
            item for item in answerable_results
            if item["category"] == category
        ])

    in_scope_scores = [
        item["top_score"]
        for item in answerable_results
    ]

    out_scope_scores = [
        item["top_score"]
        for item in out_of_scope_results
    ]

    score_analysis = {
        "in_scope_min": min(in_scope_scores),
        "in_scope_max": max(in_scope_scores),
        "in_scope_mean": mean(in_scope_scores),
        "out_of_scope_min": min(out_scope_scores),
        "out_of_scope_max": max(out_scope_scores),
        "out_of_scope_mean": mean(out_scope_scores)
    }

    # Exploratory threshold analysis.
    # These results are descriptive, not independent validation.

    threshold_analysis = []

    for threshold in [
        0.40, 0.45, 0.50, 0.55,
        0.60, 0.65, 0.70, 0.75, 0.80
    ]:

        accepted = sum(
            score >= threshold
            for score in in_scope_scores
        )

        rejected = sum(
            score < threshold
            for score in out_scope_scores
        )

        threshold_analysis.append({
            "threshold": threshold,
            "in_scope_acceptance_rate": (
                accepted / len(in_scope_scores)
            ),
            "out_of_scope_rejection_rate": (
                rejected / len(out_scope_scores)
            )
        })

    report = {
        "evaluated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "embedding_model": MODEL_NAME,
        "collection_name": COLLECTION_NAME,
        "available_chunks": count,
        "total_queries": len(results),
        "answerable_queries": len(answerable_results),
        "out_of_scope_queries": len(out_of_scope_results),
        "top_k": TOP_K,
        "overall_metrics": overall,
        "category_metrics": category_metrics,
        "score_analysis": score_analysis,
        "exploratory_threshold_analysis": threshold_analysis,
        "limitations": [
            "Questions were manually designed from the knowledge base.",
            "Some questions overlap with the initial evaluation.",
            "Retrieval accuracy does not establish answer correctness.",
            "Out-of-scope rejection requires further RAG evaluation.",
            "Threshold analysis uses the same evaluation questions.",
            "Latency includes query embedding and vector search."
        ],
        "results": results
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "extended_retrieval_evaluation.json"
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
    print("EXTENDED RETRIEVAL EVALUATION SUMMARY")
    print("=" * 70)

    print("Total questions:", len(results))
    print("Answerable questions:", len(answerable_results))
    print("Out-of-scope questions:", len(out_of_scope_results))

    print_metrics("OVERALL RETRIEVAL PERFORMANCE", overall)

    for category, metrics in category_metrics.items():
        print_metrics(category.upper(), metrics)

    print("\nSIMILARITY SCORE ANALYSIS")

    for key, value in score_analysis.items():
        print(f"{key}: {value:.4f}")

    print("\nEXPLORATORY THRESHOLD ANALYSIS")
    print("Threshold | In-scope accepted | Out-of-scope rejected")

    for item in threshold_analysis:

        print(
            f"{item['threshold']:.2f}      | "
            f"{item['in_scope_acceptance_rate']:.2%}            | "
            f"{item['out_of_scope_rejection_rate']:.2%}"
        )

    print("\nReport saved to:", report_path)
    print("Extended retrieval evaluation completed.")


if __name__ == "__main__":

    main()
