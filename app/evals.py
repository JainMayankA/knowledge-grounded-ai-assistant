import json
import re
from pathlib import Path
from typing import Any, Dict, List

from app.config import DEFAULT_TOP_K
from app.ingest import build_store_from_folder
from app.rag import answer_with_rag


NO_ANSWER_TEXT = "i don't know based on the provided context."
CITATION_PATTERN = re.compile(r"\[(doc_\d+/chunk_\d+)\]")


def load_eval_cases(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _score_keywords(answer: str, expected_keywords: List[str]) -> float:
    if not expected_keywords:
        return 1.0

    normalized_answer = _normalize(answer)
    matches = sum(1 for keyword in expected_keywords if _normalize(keyword) in normalized_answer)
    return matches / len(expected_keywords)


def _score_case_retrieval(case: Dict[str, Any], retrieved: List[Dict[str, Any]]) -> Dict[str, Any]:
    expected_doc_ids = set(case.get("expected_doc_ids", []))
    retrieved_doc_ids = {chunk["doc_id"] for chunk in retrieved}
    retrieval_hit = expected_doc_ids.issubset(retrieved_doc_ids) if expected_doc_ids else True

    return {
        "retrieval_hit": retrieval_hit,
        "retrieved_doc_ids": sorted(retrieved_doc_ids),
        "retrieved_refs": [f"{chunk['doc_id']}/{chunk['chunk_id']}" for chunk in retrieved],
    }


def _score_case_answer(case: Dict[str, Any], answer_text: str, retrieved_refs: List[str]) -> Dict[str, Any]:
    citations = CITATION_PATTERN.findall(answer_text)
    has_citation = bool(citations)
    citations_valid = set(citations).issubset(set(retrieved_refs))
    keyword_score = _score_keywords(answer_text, case.get("expected_keywords", []))
    expects_no_answer = case.get("expected_behavior") == "no_answer"
    no_answer_ok = NO_ANSWER_TEXT in _normalize(answer_text)

    grounded = citations_valid and (has_citation or expects_no_answer)
    if expects_no_answer:
        case_pass = no_answer_ok
    else:
        case_pass = grounded and keyword_score >= case.get("min_keyword_score", 0.5)

    return {
        "answer": answer_text,
        "citations": citations,
        "has_citation": has_citation,
        "citations_valid": citations_valid,
        "keyword_score": round(keyword_score, 3),
        "grounded": grounded,
        "case_pass": case_pass,
        "no_answer_ok": no_answer_ok,
    }


def run_eval_suite(
    docs_folder: str,
    eval_cases_path: str,
    top_k: int = DEFAULT_TOP_K,
    include_answers: bool = False,
) -> Dict[str, Any]:
    build_result = build_store_from_folder(docs_folder, persist=False)
    store = build_result["store"]
    eval_cases = load_eval_cases(eval_cases_path)

    results: List[Dict[str, Any]] = []
    retrieval_passes = 0
    answer_passes = 0

    for case in eval_cases:
        retrieved = store.search(case["question"], top_k=case.get("top_k", top_k))
        retrieval_result = _score_case_retrieval(case, retrieved)

        case_result: Dict[str, Any] = {
            "id": case["id"],
            "question": case["question"],
            "expected_doc_ids": case.get("expected_doc_ids", []),
            **retrieval_result,
        }

        if retrieval_result["retrieval_hit"]:
            retrieval_passes += 1

        if include_answers:
            answer_payload = answer_with_rag(store, case["question"], top_k=case.get("top_k", top_k))
            answer_result = _score_case_answer(
                case,
                answer_payload["answer"],
                retrieval_result["retrieved_refs"],
            )
            case_result.update(answer_result)
            if answer_result["case_pass"]:
                answer_passes += 1

        results.append(case_result)

    summary = {
        "docs_folder": docs_folder,
        "eval_cases_path": eval_cases_path,
        "case_count": len(eval_cases),
        "retrieval_pass_count": retrieval_passes,
        "retrieval_pass_rate": round(retrieval_passes / len(eval_cases), 3) if eval_cases else 0.0,
        "answer_pass_count": answer_passes if include_answers else None,
        "answer_pass_rate": round(answer_passes / len(eval_cases), 3) if include_answers and eval_cases else None,
        "include_answers": include_answers,
    }

    return {
        "summary": summary,
        "results": results,
    }


def save_eval_report(report: Dict[str, Any], output_path: str) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
