import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any

from fastapi import FastAPI, File, Query, UploadFile
from pydantic import BaseModel, Field

from app.config import DEFAULT_TOP_K, STORAGE_DIR, configure_logging
from app.embeddings import FaissEmbeddingStore
from app.services import KnowledgeBaseService, RagService


configure_logging()


# Global FAISS store loaded once at startup
store = FaissEmbeddingStore()
knowledge_base_service = KnowledgeBaseService(store)
rag_service = RagService(store)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Lifespan event handler:
    - Startup: load FAISS index + metadata once
    - Shutdown: (optional) cleanup
    """
    try:
        knowledge_base_service.load_persisted_store()
    except FileNotFoundError:
        # Allow the API to boot before the first index is built.
        logger.warning("No persisted FAISS store found at %s", STORAGE_DIR)
    yield
    # shutdown cleanup (if needed)


app = FastAPI(
    title="Knowledge-Grounded AI Assistant API",
    version="1.1.0",
    lifespan=lifespan
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=10, description="Number of chunks to retrieve")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[Dict[str, Any]]


class ReindexResponse(BaseModel):
    message: str
    doc_count: int
    chunk_count: int
    files: List[str]


class IndexedDocument(BaseModel):
    doc_id: str
    source: str
    chunk_count: int


class IndexedDocumentsResponse(BaseModel):
    document_count: int
    chunk_count: int
    documents: List[IndexedDocument]


@app.get("/")
def root():
    return {"message": "Knowledge-Grounded AI Assistant API is running. Use /docs to test."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/documents", response_model=IndexedDocumentsResponse)
def list_indexed_documents():
    knowledge_base_service.ensure_ready()
    result = knowledge_base_service.summarize_documents()
    logger.info(
        "Returned indexed document summary documents=%s chunks=%s",
        result["document_count"],
        result["chunk_count"],
    )
    return result

@app.get("/ask")
def ask_via_query_params(q: str = Query(..., min_length=3), top_k: int = DEFAULT_TOP_K):
    """
    Browser friendly: /ask?q=What%20is%20RAG&top_k=3
    """
    knowledge_base_service.ensure_ready()
    result = rag_service.ask(q, top_k=top_k)
    return result


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """
    RAG endpoint:
    - retrieves top_k chunks from FAISS
    - builds context/prompt
    - calls OpenAI
    - returns answer + sources
    """
    knowledge_base_service.ensure_ready()
    result = rag_service.ask(req.question, top_k=req.top_k)
    return result


@app.post("/reindex", response_model=ReindexResponse)
def reindex(files: List[UploadFile] = File(...)):
    """
    Upload .txt/.pdf files, rebuild the combined sample+upload knowledge base,
    and swap the active store.
    """
    build_result = knowledge_base_service.reindex_uploaded_files(files)

    return {
        "message": "Index rebuilt successfully.",
        "doc_count": build_result["doc_count"],
        "chunk_count": build_result["chunk_count"],
        "files": build_result["files"],
    }
