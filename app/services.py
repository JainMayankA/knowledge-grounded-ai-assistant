import logging
from typing import Any, Dict, List

from fastapi import HTTPException

from app.config import STORAGE_DIR
from app.embeddings import FaissEmbeddingStore
from app.ingest import build_live_store, save_uploaded_files
from app.persistence import load_faiss_store
from app.rag import answer_with_rag


EMPTY_KNOWLEDGE_BASE_MESSAGE = (
    "Knowledge base is empty. Upload documents and rebuild the index first."
)


class KnowledgeBaseService:
    def __init__(self, store: FaissEmbeddingStore):
        self.store = store
        self.logger = logging.getLogger(__name__)

    def load_persisted_store(self) -> None:
        load_faiss_store(self.store, folder=str(STORAGE_DIR))
        self.logger.info("Loaded persisted FAISS store from %s", STORAGE_DIR)

    def ensure_ready(self) -> None:
        if self.store.index is None:
            raise HTTPException(status_code=400, detail=EMPTY_KNOWLEDGE_BASE_MESSAGE)

    def summarize_documents(self) -> Dict[str, Any]:
        documents: Dict[str, Dict[str, Any]] = {}
        for chunk in self.store.chunk_metadata:
            doc_id = chunk["doc_id"]
            if doc_id not in documents:
                documents[doc_id] = {
                    "doc_id": doc_id,
                    "source": chunk["source"],
                    "chunk_count": 0,
                }
            documents[doc_id]["chunk_count"] += 1

        sorted_documents = sorted(documents.values(), key=lambda item: item["doc_id"])
        return {
            "document_count": len(sorted_documents),
            "chunk_count": len(self.store.chunk_metadata),
            "documents": sorted_documents,
        }

    def reindex_uploaded_files(self, files: List[object]) -> Dict[str, Any]:
        save_uploaded_files(files)
        build_result = build_live_store()
        self.store.index = build_result["store"].index
        self.store.chunk_metadata = build_result["store"].chunk_metadata
        self.logger.info(
            "Rebuilt live knowledge base from sample+upload sources docs=%s chunks=%s",
            build_result["doc_count"],
            build_result["chunk_count"],
        )
        return build_result


class RagService:
    def __init__(self, store: FaissEmbeddingStore):
        self.store = store
        self.logger = logging.getLogger(__name__)

    def ask(self, question: str, top_k: int) -> Dict[str, Any]:
        self.logger.info("Handling RAG request question_length=%s top_k=%s", len(question), top_k)
        return answer_with_rag(self.store, question, top_k=top_k)
