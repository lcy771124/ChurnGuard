"""Build the local Qdrant vector database for ChurnGuard."""

import hashlib
import json
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fastembed import TextEmbedding

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNK_PATH = (
    PROJECT_ROOT
    / "documents"
    / "chunks"
    / "knowledge_chunks.json"
)

VECTOR_DIR = (
    PROJECT_ROOT
    / "data"
    / "vector_store"
)

CACHE_DIR = (
    PROJECT_ROOT
    / "data"
    / "embedding_cache"
)

METADATA_DIR = (
    PROJECT_ROOT
    / "documents"
    / "metadata"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"

VECTOR_SIZE = 384

COLLECTION_NAME = "churnguard_knowledge"

VECTOR_DIR.mkdir(
    parents=True,
    exist_ok=True
)

METADATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def load_chunks():
    """Load and validate the processed knowledge chunks."""

    if not CHUNK_PATH.is_file():

        raise FileNotFoundError(
            "Knowledge chunk file not found."
        )

    with CHUNK_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:

        raise ValueError(
            "No knowledge chunks were found."
        )

    required_fields = {
        "chunk_id",
        "document_id",
        "title",
        "section",
        "category",
        "provider",
        "source_url",
        "text"
    }

    chunk_ids = set()

    for chunk in chunks:

        if not required_fields.issubset(chunk):

            raise ValueError(
                "Required chunk metadata is missing."
            )

        if not chunk["text"].strip():

            raise ValueError(
                f"Empty chunk: {chunk['chunk_id']}"
            )

        if chunk["chunk_id"] in chunk_ids:

            raise ValueError(
                f"Duplicate chunk: {chunk['chunk_id']}"
            )

        chunk_ids.add(
            chunk["chunk_id"]
        )

    return chunks


def generate_point_id(chunk_id):
    """Generate a stable UUID for each knowledge chunk."""

    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"churnguard/{chunk_id}"
        )
    )


def main():

    start_time = time.perf_counter()

    print("=" * 70)

    print("CHURNGUARD VECTOR DATABASE CONSTRUCTION")

    print("=" * 70)

    # Step 1: Load knowledge chunks
    chunks = load_chunks()

    document_ids = sorted({
        chunk["document_id"]
        for chunk in chunks
    })

    print("\n1. Knowledge Base")

    print("Documents:", len(document_ids))

    print("Knowledge chunks:", len(chunks))

    print("Collection:", COLLECTION_NAME)

    # Step 2: Load the embedding model
    print("\n2. Loading Embedding Model")

    embedding_model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(CACHE_DIR),
        threads=4,
        providers=["CPUExecutionProvider"]
    )

    print("Model:", MODEL_NAME)

    print("Execution provider: CPU")

    # Step 3: Generate document embeddings
    print("\n3. Generating Document Embeddings")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embedding_start = time.perf_counter()

    vectors = np.asarray(
        list(
            embedding_model.embed(
                texts,
                batch_size=16
            )
        ),
        dtype=np.float32
    )

    embedding_time = (
        time.perf_counter()
        - embedding_start
    )

    if vectors.shape != (
        len(chunks),
        VECTOR_SIZE
    ):

        raise ValueError(
            f"Unexpected embedding shape: {vectors.shape}"
        )

    if not np.isfinite(vectors).all():

        raise ValueError(
            "Invalid embedding values detected."
        )

    vector_norms = np.linalg.norm(
        vectors,
        axis=1
    )

    if np.any(vector_norms <= 0):

        raise ValueError(
            "Zero-length embedding detected."
        )

    print("Embedding matrix shape:", vectors.shape)

    print(
        f"Embedding generation time: "
        f"{embedding_time:.3f} seconds"
    )

    print(
        f"Minimum vector norm: "
        f"{vector_norms.min():.6f}"
    )

    print(
        f"Maximum vector norm: "
        f"{vector_norms.max():.6f}"
    )

    # Step 4: Connect to persistent Qdrant storage
    print("\n4. Initialising Qdrant")

    client = QdrantClient(
        path=str(VECTOR_DIR)
    )

    try:

        if not client.collection_exists(
            collection_name=COLLECTION_NAME
        ):

            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=Distance.COSINE
                )
            )

            print("New Qdrant collection created.")

        else:

            existing_info = client.get_collection(
                collection_name=COLLECTION_NAME
            )

            existing_config = (
                existing_info.config.params.vectors
            )

            if (
                existing_config.size != VECTOR_SIZE
                or existing_config.distance
                != Distance.COSINE
            ):

                raise ValueError(
                    "Existing collection configuration mismatch."
                )

            print("Existing Qdrant collection detected.")

        # Step 5: Construct vector points
        points = []

        for chunk, vector in zip(
            chunks,
            vectors,
            strict=True
        ):

            payload = {
                **chunk,
                "embedding_model": MODEL_NAME
            }

            point = PointStruct(
                id=generate_point_id(
                    chunk["chunk_id"]
                ),
                vector=vector.tolist(),
                payload=payload
            )

            points.append(point)

        # Step 6: Store vectors and metadata
        print("\n5. Storing Knowledge Vectors")

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        print("Points submitted:", len(points))

        # Step 7: Verify stored records
        stored_count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        collection_info = client.get_collection(
            collection_name=COLLECTION_NAME
        )

        stored_records = client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[
                point.id
                for point in points
            ],
            with_payload=True,
            with_vectors=True
        )

        expected_ids = {
            chunk["chunk_id"]
            for chunk in chunks
        }

        retrieved_ids = {
            record.payload["chunk_id"]
            for record in stored_records
        }

        if retrieved_ids != expected_ids:

            raise ValueError(
                "Stored chunk ID verification failed."
            )

        for record in stored_records:

            if len(record.vector) != VECTOR_SIZE:

                raise ValueError(
                    "Stored vector dimension mismatch."
                )

            if not record.payload.get("source_url"):

                raise ValueError(
                    "Source URL is missing."
                )

        if stored_count != len(chunks):

            raise ValueError(
                "Collection contains unexpected additional "
                "records. Review the existing vector store."
            )

        print("\n6. Vector Database Verification")

        print("Stored vectors:", stored_count)

        print("Vector dimension:", VECTOR_SIZE)

        print("Similarity metric: Cosine")

        print("Collection status:", collection_info.status)

        print(
            "Verified metadata records:",
            len(stored_records)
        )

        print("Chunk ID verification: Passed")

        print("Source URL verification: Passed")

        print("Vector dimension verification: Passed")

        print("\n7. Indexed Knowledge Chunks")

        for chunk in chunks:

            print(
                f"{chunk['chunk_id']} | "
                f"{chunk['section']}"
            )

        # Step 8: Save index metadata
        total_time = (
            time.perf_counter()
            - start_time
        )

        index_metadata = {

            "project": "ChurnGuard",

            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "collection_name": COLLECTION_NAME,

            "embedding_model": MODEL_NAME,

            "embedding_dimension": VECTOR_SIZE,

            "distance_metric": "Cosine",

            "document_count": len(document_ids),

            "chunk_count": len(chunks),

            "stored_vectors": stored_count,

            "document_ids": document_ids,

            "chunk_file_sha256": hashlib.sha256(
                CHUNK_PATH.read_bytes()
            ).hexdigest(),

            "embedding_generation_seconds": round(
                embedding_time, 4
            ),

            "total_execution_seconds": round(
                total_time, 4
            )
        }

        metadata_path = (
            METADATA_DIR
            / "vector_store_metadata.json"
        )

        metadata_path.write_text(
            json.dumps(
                index_metadata,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print("\n" + "=" * 70)

        print("VECTOR DATABASE CONSTRUCTION SUMMARY")

        print("=" * 70)

        print("Collection:", COLLECTION_NAME)

        print("Total documents:", len(document_ids))

        print("Total chunks:", len(chunks))

        print("Stored vectors:", stored_count)

        print("Embedding dimension:", VECTOR_SIZE)

        print("Distance metric: Cosine")

        print(
            f"Total execution time: "
            f"{total_time:.3f} seconds"
        )

        print("\nDatabase location:", VECTOR_DIR)

        print("Index metadata:", metadata_path)

        print(
            "\nVector database construction completed successfully."
        )

    finally:

        client.close()


if __name__ == "__main__":

    main()
