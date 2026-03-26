from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader


def _read_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def load_documents(folder_path: str) -> List[Dict]:
    """
    Loads all supported files from a folder and returns a list of docs.
    Each doc has: doc_id, source, text
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    files = sorted([
        *folder.glob("*.txt"),
        *folder.glob("*.pdf"),
    ])
    if not files:
        raise ValueError(f"No supported files (.txt, .pdf) found in: {folder_path}")

    docs = []
    for i, file_path in enumerate(files, start=1):
        if file_path.suffix.lower() == ".pdf":
            text = _read_pdf_text(file_path)
        else:
            text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        docs.append({
            "doc_id": f"doc_{i}",
            "source": str(file_path),
            "text": text
        })

    return docs


def load_txt_documents(folder_path: str) -> List[Dict]:
    """
    Backward-compatible alias for older callers.
    """
    return load_documents(folder_path)
