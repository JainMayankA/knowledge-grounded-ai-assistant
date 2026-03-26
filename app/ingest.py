import logging
from pathlib import Path
from typing import Dict, List, Sequence
import shutil

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, SAMPLE_DOCS_DIR, STORAGE_DIR, UPLOADS_DIR
from app.chunking import chunk_text
from app.embeddings import FaissEmbeddingStore
from app.loader import load_documents
from app.persistence import save_faiss_store


SUPPORTED_UPLOAD_SUFFIXES = {".txt", ".pdf"}
logger = logging.getLogger(__name__)


def build_store_from_folders(folder_paths: Sequence[str], persist: bool = True) -> Dict[str, object]:
    docs: List[Dict[str, str]] = []
    files: List[str] = []
    source_counter = 0

    for folder_path in folder_paths:
        folder = Path(folder_path)
        if not folder.exists():
            logger.info("Skipping missing folder during index build: %s", folder_path)
            continue

        folder_docs = load_documents(str(folder))
        for doc in folder_docs:
            source_counter += 1
            docs.append({
                "doc_id": f"doc_{source_counter}",
                "source": doc["source"],
                "text": doc["text"],
            })
            files.append(doc["source"])

    if not docs:
        raise ValueError("No supported documents found in the configured source folders.")

    all_chunks: List[Dict[str, str]] = []
    chunk_counter = 0
    for doc in docs:
        chunks = chunk_text(doc["text"], chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        for chunk in chunks:
            chunk_counter += 1
            all_chunks.append({
                "chunk_id": f"chunk_{chunk_counter}",
                "doc_id": doc["doc_id"],
                "source": doc["source"],
                "text": chunk,
            })

    store = FaissEmbeddingStore()
    store.add_chunks(all_chunks)
    if persist:
        save_faiss_store(store, folder=str(STORAGE_DIR))

    logger.info(
        "Built embedding store from folder=%s docs=%s chunks=%s persist=%s",
        ",".join(folder_paths),
        len(docs),
        len(all_chunks),
        persist,
    )

    return {
        "store": store,
        "doc_count": len(docs),
        "chunk_count": len(all_chunks),
        "files": files,
    }


def build_store_from_folder(folder_path: str, persist: bool = True) -> Dict[str, object]:
    return build_store_from_folders([folder_path], persist=persist)


def build_live_store(persist: bool = True) -> Dict[str, object]:
    return build_store_from_folders(
        [str(SAMPLE_DOCS_DIR), str(UPLOADS_DIR)],
        persist=persist,
    )


def save_uploaded_files(files: List[object], upload_dir: Path = UPLOADS_DIR) -> List[str]:
    from fastapi import HTTPException

    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    for file in files:
        filename = Path(file.filename or "").name
        if not filename:
            raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"Only .txt and .pdf files are supported: {filename}",
            )

        destination = upload_dir / filename
        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        saved_files.append(str(destination))
        file.file.close()

    return saved_files
