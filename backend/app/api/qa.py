"""ChurnGuard knowledge-based question answering endpoint."""
from typing import Literal
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(tags=["Knowledge Q&A"])


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000,
                          examples=["What are the alternatives to cancelling my AT&T internet service?"])


class Citation(BaseModel):
    chunk_id: str
    title: str
    section: str
    source_url: str


class Answer(BaseModel):
    status: Literal["answered", "partial", "insufficient_knowledge"]
    answer: str
    citations: list[Citation]
    confidence: Literal["low", "medium", "high"]
    top_score: float | None
    retrieved_ids: list[str]
    retrieval_ms: float
    llm_called: bool
    model: str | None
    fallback_used: bool | None
    usage: dict[str, int | None] | None
    generation_ms: float | None
    total_ms: float


@router.post("/qa", response_model=Answer, summary="Answer a question using the telecom knowledge base",
             responses={503: {"description": "Retrieval or generation unavailable"}})
def ask_question(body: Question, request: Request):
    service = getattr(request.app.state, "rag_service", None)
    if service is None:
        raise HTTPException(503, "Knowledge service unavailable.")
    try:
        result = service.ask(body.question)
    except RuntimeError as exc:
        raise HTTPException(503, "Knowledge service unavailable.") from exc
    if result["status"] == "unavailable":
        raise HTTPException(503, "Answer generation unavailable.")
    from backend.app.services.history_db import record_history
    return record_history(request, "/qa", result, body.question)
