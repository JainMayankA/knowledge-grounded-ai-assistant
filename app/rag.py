import logging
from typing import Dict, Any
from app.prompts import build_context, build_prompt
from app.llm import generate_answer


logger = logging.getLogger(__name__)


def answer_with_rag(store, question: str, top_k: int = 3) -> Dict[str, Any]:
    retrieved_chunks = store.search(question, top_k=top_k)
    logger.info(
        "RAG retrieval complete top_k=%s retrieved=%s refs=%s",
        top_k,
        len(retrieved_chunks),
        [f"{chunk['doc_id']}/{chunk['chunk_id']}" for chunk in retrieved_chunks],
    )
    context = build_context(retrieved_chunks)
    prompt = build_prompt(question, context)
    answer = generate_answer(prompt)

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks
    }
