"""Run the golden-set evaluation against the existing RAG pipeline."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from openai import OpenAI

from rag_demo.services import build_pipeline
from rag_demo.config import get_settings
from evals.judge import score_response


ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "evals" / "golden.json"
REPORT_DIR = ROOT / "evals" / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate rag-demo against its golden set.")
    parser.add_argument("--save-baseline", action="store_true", help="Save this run as the new baseline.")
    parser.add_argument("--baseline", type=Path, default=ROOT / "evals" / "baseline.json")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is required to run RAG generation and judging.")

    judge_model = os.getenv("EVAL_JUDGE_MODEL", settings.llm_model)
    pipeline = build_pipeline()
    indexed = pipeline.index_directory(str(settings.data_dir))
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)

    results = []
    for case in cases:
        answer, retrieved = pipeline.answer(case["question"])
        evidence = [
            {
                "text": item.chunk.text,
                "metadata": item.chunk.metadata,
                "distance": item.distance,
            }
            for item in retrieved
        ]
        scores = score_response(
            client,
            judge_model,
            question=case["question"],
            reference_answer=case["reference_answer"],
            answer=answer,
            evidence=evidence,
            unanswerable=case["unanswerable"],
        )
        results.append({
            "id": case["id"],
            "question": case["question"],
            "answer": answer,
            "retrieved_sources": [item["metadata"].get("filename", "unknown") for item in evidence],
            **scores,
        })
        print(
            f'{case["id"]}: correctness={scores["correctness"]}/2 '
            f'groundedness={scores["groundedness"]}/2 '
            f'citation_quality={scores["citation_quality"]}/1'
        )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge_model,
        "indexed_chunks": indexed,
        "case_count": len(results),
        "averages": {
            "correctness": mean(item["correctness"] for item in results),
            "groundedness": mean(item["groundedness"] for item in results),
            "citation_quality": mean(item["citation_quality"] for item in results),
        },
        "results": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "latest.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nAverage scores:")
    for metric, value in summary["averages"].items():
        print(f"  {metric}: {value:.2f}")
    print(f"\nReport: {report_path.relative_to(ROOT)}")

    if args.baseline.exists() and not args.save_baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        print("\nChange from baseline:")
        for metric, value in summary["averages"].items():
            previous = baseline["averages"][metric]
            print(f"  {metric}: {value - previous:+.2f} (current {value:.2f}, baseline {previous:.2f})")

    if args.save_baseline:
        args.baseline.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Baseline saved: {args.baseline}")


if __name__ == "__main__":
    main()
