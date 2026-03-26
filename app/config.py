import logging
import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
CHAT_MODEL_NAME = os.getenv("CHAT_MODEL_NAME", "gpt-4o-mini")

DEFAULT_TOP_K = _int_env("DEFAULT_TOP_K", 3)
CHUNK_SIZE = _int_env("CHUNK_SIZE", 450)
CHUNK_OVERLAP = _int_env("CHUNK_OVERLAP", 80)

SAMPLE_DOCS_DIR = Path(os.getenv("SAMPLE_DOCS_DIR", "data/sample_docs"))
UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", "data/uploads"))
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "storage"))
EVAL_REPORT_PATH = Path(os.getenv("EVAL_REPORT_PATH", "storage/eval_report.json"))
EVAL_CASES_PATH = Path(os.getenv("EVAL_CASES_PATH", "data/evals/sample_eval_set.json"))

APP_LOG_LEVEL = os.getenv("APP_LOG_LEVEL", "INFO").upper()


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, APP_LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
