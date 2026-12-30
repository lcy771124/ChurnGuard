"""Grounded question answering. Use one instance per local Qdrant store."""
import json
import re
import time
from threading import RLock

from .llm_client import GroqLLMClient, LLMServiceError
from .retriever import KnowledgeRetriever
from .prompts import (RAG_SYSTEM_PROMPT, build_rag_prompt,
                      GENERATION_UNAVAILABLE_MESSAGE, INSUFFICIENT_KNOWLEDGE_MESSAGE)


def redact(text):
    """Best-effort masking for common formats, not general anonymisation."""
    for pattern, label in [
        (r"(?i)\bgsk_[\w-]+", "KEY"),
        (r"[\w.+-]+@[\w.-]+\.\w+", "EMAIL"),
        (r"(?i)\b\d{4}-[a-z]{5}\b", "CUSTOMER_ID"),
        (r"(?i)\b(?:account|customer)\s*(?:id|number|no\.?)\s*[:#=]?\s*[\w-]*\d[\w-]*", "ID"),
        (r"(?<!\w)\+?\d(?:[ ().-]*\d){6,}(?!\w)", "NUMBER"),
    ]:
        text = re.sub(pattern, f"[{label}]", text)
    return text


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def validate(raw, hits):
    """Verify shape and citation membership. Entailment still needs evaluation."""
    obj = json.loads(raw, object_pairs_hook=unique_fields)
    if not isinstance(obj, dict) or set(obj) != {"answer", "status", "citations"}:
        raise ValueError("Unexpected response structure")
    status, answer, ids = obj["status"], obj["answer"], obj["citations"]
    if status not in ("answered", "partial", "insufficient_knowledge"):
        raise ValueError("Unknown status")
    if (not isinstance(answer, str) or not 1 <= len(answer.split()) <= 120
            or re.search(r"(?i)https?://|www\.|DOC\d+_CH\d+", answer)):
        raise ValueError("Invalid answer")
    sources = {hit["chunk_id"]: hit for hit in hits}
    if (not isinstance(ids, list)
            or not all(isinstance(i, str) and i in sources for i in ids)
            or len(set(ids)) != len(ids)
            or bool(ids) != (status != "insufficient_knowledge")):
        raise ValueError("Invalid citations")
    if not ids:
        answer = INSUFFICIENT_KNOWLEDGE_MESSAGE
    citations = [{k: sources[i][k] for k in ("chunk_id", "title", "section", "source_url")}
                 for i in ids]
    return status, answer.strip(), citations


class RAGService:
    """Synchronous service. Serialize local retrieval, release lock before HTTP."""

    def __init__(self, retriever=None, client=None):
        self.retriever = retriever if retriever is not None else KnowledgeRetriever()
        self.client = client
        self.lock = RLock()
        self.ready = False

    def load(self):
        with self.lock:
            if self.ready:
                return
            try:
                self.retriever.load()
                if self.client is None:
                    self.client = GroqLLMClient()
                self.ready = True
            except Exception:
                self.close()
                raise

    def close(self):
        with self.lock:
            self.ready = False
            try:
                self.retriever.close()
            finally:
                if self.client is not None:
                    self.client.close()
                    self.client = None

    def ask(self, question):
        start = time.perf_counter()
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1000:
            raise ValueError("Enter a question of 1 to 1000 characters.")
        safe = redact(question.strip())
        with self.lock:
            if not self.ready:
                raise RuntimeError("Call load() before asking questions.")
            retrieval = self.retriever.retrieve(safe)
            client = self.client
        hits = retrieval["results"]
        out = dict(status="insufficient_knowledge", answer=INSUFFICIENT_KNOWLEDGE_MESSAGE,
                   citations=[], confidence=retrieval["confidence"], top_score=retrieval["top_score"],
                   retrieved_ids=[h["chunk_id"] for h in hits], retrieval_ms=retrieval["retrieval_ms"],
                   llm_called=False, model=None, fallback_used=None, usage=None,
                   generation_ms=None, error_code=None)
        if hits and retrieval["confidence"] != "low":
            prompt = build_rag_prompt(safe, retrieval)
            out["llm_called"] = True
            before = time.perf_counter()
            try:
                gen = client.generate(system_prompt=RAG_SYSTEM_PROMPT, user_prompt=prompt)
                out.update(model=gen["model"], fallback_used=gen["fallback_used"], usage=gen["usage"])
                status, answer, citations = validate(gen["answer"], hits)
                out.update(status=status, answer=answer, citations=citations)
            except LLMServiceError as exc:
                out.update(status="unavailable", answer=GENERATION_UNAVAILABLE_MESSAGE,
                           error_code=f"http_{exc.status_code}" if exc.status_code else "generation_failed")
            except (ValueError, TypeError, KeyError, RecursionError):
                out.update(status="unavailable", answer=GENERATION_UNAVAILABLE_MESSAGE,
                           error_code="invalid_response")
            finally:
                out["generation_ms"] = round((time.perf_counter()-before)*1000, 2)
        else:
            out["usage"] = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        out["total_ms"] = round((time.perf_counter()-start)*1000, 2)
        return out
