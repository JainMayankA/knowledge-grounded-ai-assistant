import argparse
import json

from app.config import DEFAULT_TOP_K, EVAL_CASES_PATH, EVAL_REPORT_PATH, SAMPLE_DOCS_DIR
from app.evals import run_eval_suite, save_eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed RAG evaluation cases.")
    parser.add_argument(
        "--docs-folder",
        default=str(SAMPLE_DOCS_DIR),
        help="Folder containing documents to index for evaluation.",
    )
    parser.add_argument(
        "--eval-cases",
        default=str(EVAL_CASES_PATH),
        help="Path to the JSON file containing evaluation cases.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Default number of chunks to retrieve per evaluation case.",
    )
    parser.add_argument(
        "--with-answers",
        action="store_true",
        help="Call the LLM and score answer grounding and citations.",
    )
    parser.add_argument(
        "--output",
        default=str(EVAL_REPORT_PATH),
        help="Path to save the evaluation report JSON.",
    )
    args = parser.parse_args()

    report = run_eval_suite(
        docs_folder=args.docs_folder,
        eval_cases_path=args.eval_cases,
        top_k=args.top_k,
        include_answers=args.with_answers,
    )
    save_eval_report(report, args.output)

    print("Evaluation complete.")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
