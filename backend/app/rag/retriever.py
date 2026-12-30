"""Semantic knowledge retrieval for the ChurnGuard RAG system."""

import json
import logging
import time

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from backend.app.rag import config


logger = logging.getLogger(__name__)


class KnowledgeRetriever:
    """Retrieve relevant telecommunications knowledge chunks."""

    def __init__(self):

        self.embedding_model = None
        self.client = None
        self.chunk_count = 0
        self.is_loaded = False

    def load(self):
        """Load the embedding model and vector database."""

        if self.is_loaded:
            return

        if not config.CHUNK_FILE.is_file():
            raise FileNotFoundError(
                "Knowledge chunk file is missing."
            )

        if not config.VECTOR_STORE_DIR.is_dir():
            raise FileNotFoundError(
                "Vector database directory is missing."
            )

        chunks = json.loads(
            config.CHUNK_FILE.read_text(
                encoding="utf-8"
            )
        )

        expected_ids = {
            chunk["chunk_id"] for chunk in chunks
        }

        if not chunks or len(expected_ids) != len(chunks):
            raise ValueError(
                "Invalid knowledge chunk identifiers."
            )

        try:

            self.embedding_model = TextEmbedding(
                model_name=config.EMBEDDING_MODEL_NAME,
                cache_dir=str(
                    config.EMBEDDING_CACHE_DIR
                ),
                threads=config.EMBEDDING_THREADS,
                providers=["CPUExecutionProvider"]
            )

            self.client = QdrantClient(
                path=str(config.VECTOR_STORE_DIR)
            )

            if not self.client.collection_exists(
                collection_name=config.COLLECTION_NAME
            ):
                raise RuntimeError(
                    "Knowledge collection does not exist."
                )

            self.chunk_count = self.client.count(
                collection_name=config.COLLECTION_NAME,
                exact=True
            ).count

            if self.chunk_count != len(chunks):
                raise RuntimeError(
                    "Knowledge base and vector database "
                    "contain different numbers of chunks."
                )

            stored_ids = set()
            offset = None

            while True:

                points, offset = self.client.scroll(
                    collection_name=config.COLLECTION_NAME,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )

                for point in points:

                    stored_ids.add(
                        point.payload["chunk_id"]
                    )

                if offset is None:
                    break

            if stored_ids != expected_ids:
                raise RuntimeError(
                    "Vector database chunk IDs do not "
                    "match the knowledge base."
                )

            self.is_loaded = True

            logger.info(
                "Knowledge retriever loaded with %d chunks.",
                self.chunk_count
            )

        except Exception:

            self.close()
            raise

    @staticmethod
    def classify_confidence(score):
        """Classify retrieval confidence using provisional thresholds."""

        if score < config.LOW_CONFIDENCE_THRESHOLD:
            return "low"

        if score < config.HIGH_CONFIDENCE_THRESHOLD:
            return "medium"

        return "high"

    def retrieve(self, question, top_k=None):
        """Retrieve ranked knowledge chunks for a customer question."""

        if not self.is_loaded:
            raise RuntimeError(
                "Knowledge retriever has not been loaded."
            )

        if not isinstance(question, str):
            raise TypeError(
                "Question must be a string."
            )

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        if len(question) > 1000:
            raise ValueError(
                "Question must not exceed 1000 characters."
            )

        if top_k is None:
            top_k = config.TOP_K

        if (
            type(top_k) is not int
            or not 1 <= top_k <= self.chunk_count
        ):
            raise ValueError(
                "Invalid retrieval depth."
            )

        start_time = time.perf_counter()

        query_vector = next(
            self.embedding_model.query_embed(
                [question]
            )
        )

        if len(query_vector) != config.EMBEDDING_DIMENSION:
            raise RuntimeError(
                "Unexpected query embedding dimension."
            )

        response = self.client.query_points(
            collection_name=config.COLLECTION_NAME,
            query=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )

        results = []

        for rank, point in enumerate(
            response.points,
            start=1
        ):

            payload = point.payload

            results.append({

                "rank": rank,

                "chunk_id": payload["chunk_id"],

                "document_id": payload["document_id"],

                "title": payload["title"],

                "section": payload["section"],

                "category": payload["category"],

                "provider": payload["provider"],

                "source_url": payload["source_url"],

                "text": payload["text"],

                "similarity_score": float(
                    point.score
                )
            })

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        if not results:
            return {
                "question": question,
                "top_k": top_k,
                "top_score": None,
                "confidence": "low",
                "retrieval_ms": round(elapsed_ms, 3),
                "results": []
            }

        top_score = results[0]["similarity_score"]

        return {
            "question": question,
            "top_k": top_k,
            "top_score": top_score,
            "confidence": self.classify_confidence(
                top_score
            ),
            "retrieval_ms": round(elapsed_ms, 3),
            "results": results
        }

    def get_info(self):
        """Return non-sensitive retrieval service information."""

        return {
            "retriever_loaded": self.is_loaded,
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "embedding_dimension": config.EMBEDDING_DIMENSION,
            "collection_name": config.COLLECTION_NAME,
            "knowledge_chunks": self.chunk_count,
            "top_k": config.TOP_K,
            "low_threshold": config.LOW_CONFIDENCE_THRESHOLD,
            "high_threshold": config.HIGH_CONFIDENCE_THRESHOLD
        }

    def close(self):
        """Release local vector database resources."""

        if self.client is not None:
            self.client.close()

        self.client = None
        self.embedding_model = None
        self.is_loaded = False
        self.chunk_count = 0
