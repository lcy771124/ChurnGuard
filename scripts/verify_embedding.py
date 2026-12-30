"""Verify the local embedding model for ChurnGuard RAG."""

import time
from pathlib import Path

import numpy as np

from fastembed import TextEmbedding


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CACHE_DIR = PROJECT_ROOT / "data" / "embedding_cache"

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def main():

    print("=" * 65)
    print("CHURNGUARD EMBEDDING MODEL VERIFICATION")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Cache directory:", CACHE_DIR)
    print("Execution provider: CPU")

    print("\nLoading embedding model...")

    start_time = time.perf_counter()

    model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(CACHE_DIR),
        threads=4,
        providers=["CPUExecutionProvider"]
    )

    loading_time = time.perf_counter() - start_time

    print(
        f"Model loading time: "
        f"{loading_time:.2f} seconds"
    )

    documents = [
        (
            "Customers can configure automatic monthly "
            "payments using a bank account or credit card."
        ),
        (
            "Restarting a Wi-Fi gateway may resolve "
            "internet connectivity problems."
        ),
        (
            "Paperless billing allows customers to "
            "receive electronic billing notifications."
        ),
        (
            "A network speed test measures download "
            "and upload performance."
        )
    ]

    queries = [
        "How can I set up automatic payment?",
        "How do I restart my internet router?",
        "How can I receive my bill electronically?",
        "How can I check my download speed?"
    ]

    print("\nGenerating document embeddings...")

    document_vectors = np.asarray(
        list(model.embed(documents)),
        dtype=np.float32
    )

    query_vectors = np.asarray(
        list(model.query_embed(queries)),
        dtype=np.float32
    )

    print(
        "Document embedding shape:",
        document_vectors.shape
    )

    print(
        "Query embedding shape:",
        query_vectors.shape
    )

    assert document_vectors.shape == (4, 384)

    assert query_vectors.shape == (4, 384)

    assert np.isfinite(document_vectors).all()

    assert np.isfinite(query_vectors).all()

    # Normalise vectors for cosine similarity
    document_norms = np.linalg.norm(
        document_vectors,
        axis=1,
        keepdims=True
    )

    query_norms = np.linalg.norm(
        query_vectors,
        axis=1,
        keepdims=True
    )

    assert np.all(document_norms > 0)

    assert np.all(query_norms > 0)

    document_vectors /= document_norms

    query_vectors /= query_norms

    # Calculate semantic similarities
    similarities = (
        query_vectors @ document_vectors.T
    )

    print("\nCosine Similarity Matrix")

    print(
        np.round(similarities, 4)
    )

    print("\nSemantic Retrieval Tests")
    print("-" * 65)

    correct = 0

    for index, query in enumerate(queries):

        best_match = int(
            np.argmax(similarities[index])
        )

        score = float(
            similarities[index, best_match]
        )

        passed = best_match == index

        if passed:
            correct += 1

        print(f"\nQuery {index + 1}: {query}")

        print(
            f"Expected document: {index + 1}"
        )

        print(
            f"Retrieved document: {best_match + 1}"
        )

        print(
            f"Cosine similarity: {score:.4f}"
        )

        print(
            "Status:",
            "Passed" if passed else "Review Required"
        )

    print("\n" + "=" * 65)

    print("EMBEDDING VERIFICATION SUMMARY")

    print("=" * 65)

    print("Model:", MODEL_NAME)

    print(
        "Embedding dimension:",
        document_vectors.shape[1]
    )

    print(
        f"Correct top-1 matches: "
        f"{correct}/{len(queries)}"
    )

    print(
        f"Top-1 accuracy: "
        f"{correct / len(queries):.2%}"
    )

    print("\nEmbedding verification completed.")


if __name__ == "__main__":
    main()
