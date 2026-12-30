"""ChurnGuard prediction and knowledge QA API."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.app.api.prediction import router as prediction_router
from backend.app.api.qa import router as qa_router
from backend.app.api.agent import router as agent_router
from backend.app.core.config import APP_DESCRIPTION, APP_NAME, APP_VERSION
from backend.app.services.prediction_service import PredictionService

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Keep prediction available if optional QA resources cannot load."""
    prediction = PredictionService()
    prediction.load_model()
    application.state.prediction_service = prediction
    application.state.rag_service = None
    logger.info("Prediction service initialised successfully.")
    try:
        # Defer optional imports so missing RAG dependencies do not block prediction.
        from backend.app.rag.rag_service import RAGService

        rag = RAGService()
        # RAGService.load closes partially loaded resources on failure.
        rag.load()
        application.state.rag_service = rag
        logger.info("Knowledge service ready with %d chunks.",
                    rag.retriever.chunk_count)
    except Exception as exc:
        logger.error("QA unavailable (%s). Check RAG dependencies, .env, files and Qdrant lock.",
                     type(exc).__name__)

    from backend.app.services.history_db import start_history
    application.state.history = start_history()
    try:
        yield
    finally:
        history = application.state.history
        if history is not None:
            history.close()
        service = application.state.rag_service
        application.state.rag_service = None
        if service is not None:
            service.close()
        logger.info("Shutting down ChurnGuard API.")


app = FastAPI(title=APP_NAME, version=APP_VERSION, description=APP_DESCRIPTION,
              lifespan=lifespan, docs_url="/docs", redoc_url="/redoc")
app.include_router(prediction_router)
app.include_router(qa_router)
app.include_router(agent_router)
from backend.app.api.history_routes import router as history_router
app.include_router(history_router)


@app.get("/", tags=["System"], summary="Get application information")
def root():
    """List application endpoints."""
    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "description": "Explainable customer churn prediction and intelligent retention support.",
        "status": "running",
        "documentation": "/docs",
        "health_check": "/health",
        "prediction_endpoint": "/predict",
        "qa_endpoint": "/qa",
        "agent_endpoint": "/agent",
    }


@app.get("/health", tags=["System"], summary="Check prediction and local QA readiness")
def health_check(request: Request):
    """Preserve prediction health fields. No hosted model call is made."""
    prediction = request.app.state.prediction_service
    rag = request.app.state.rag_service
    ready = bool(rag and rag.ready)
    history = request.app.state.history
    extra = {"database_ready": bool(history and history.ready()), "rag_ready": ready,
             "knowledge_chunks": rag.retriever.chunk_count if ready else 0}
    if not prediction.is_loaded:
        return JSONResponse(status_code=503, content={
            "status": "unhealthy", "model_loaded": False, **extra})
    return {"status": "healthy", "service": APP_NAME, **prediction.get_model_info(), **extra}
