from __future__ import annotations

import os
import signal
import threading
import time

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.core.bm25_store import BM25Store
from app.core.embeddings import EmbeddingModel
from app.core.evaluator import RAGASEvaluator
from app.core.vector_store import VectorStore
from app.schemas import ChatRequest, ChatResponse, DocumentRecord, EvaluateResponse, HealthResponse, UploadResponse
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.utils.logger import setup_logger


settings = get_settings()
logger = setup_logger(settings.log_level, settings.data_path / "logs" / "app.log")
embedding_model = EmbeddingModel(settings)
vector_store = VectorStore(settings, embedding_model)
bm25_store = BM25Store(settings)
document_service = DocumentService(settings, vector_store, bm25_store)
chat_service = ChatService(settings, vector_store, bm25_store)
evaluator = RAGASEvaluator(settings, chat_service.rag_chain)

app = FastAPI(title=settings.app_name, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name, vector_backend=vector_store.backend)


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    try:
        content = await file.read()
        result = document_service.ingest_upload(file.filename or "uploaded", content)
        return UploadResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Upload failed")
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = chat_service.chat(request.query, request.top_k)
        return ChatResponse(**result)
    except Exception as exc:
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc


@app.get("/documents", response_model=list[DocumentRecord])
def documents() -> list[DocumentRecord]:
    return [DocumentRecord(**record) for record in document_service.list_documents()]


@app.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, str]:
    if not document_service.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "success", "document_id": document_id}


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate() -> EvaluateResponse:
    result = evaluator.run()
    return EvaluateResponse(**result)


@app.post("/shutdown")
def shutdown(request: Request) -> dict[str, str]:
    client_host = request.client.host if request.client else ""
    if client_host not in {"127.0.0.1", "::1", "localhost"}:
        raise HTTPException(status_code=403, detail="Shutdown is only allowed from localhost.")

    def stop_server() -> None:
        time.sleep(0.5)
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except Exception:
            os._exit(0)

    threading.Thread(target=stop_server, daemon=True).start()
    return {"status": "shutting_down"}
