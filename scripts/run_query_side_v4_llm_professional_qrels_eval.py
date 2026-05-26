#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qrels_llm_professional_annotation import annotate_qrels_with_llm  # noqa: E402
from scripts.annotate_query_side_v4_qrels_llm_professional import _resolve_llm_call  # noqa: E402
from scripts.evaluate_query_side_v4_retrieval import main as evaluate_main  # noqa: E402
from scripts.summarize_query_side_v4_evaluation import summarize_evaluation  # noqa: E402
from scripts.validate_query_side_v4_qrels import main as validate_qrels_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One-command LLM professional qrels annotation, validation, evaluation, and summary for query-side v4."
    )
    parser.add_argument("--artifact-root", default="artifacts/query_side_v4_intended/full_run_2026_05_25")
    parser.add_argument("--llm-mode", choices=["uva", "openai", "fake"], default="uva")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--env-file", default=".env.local")
    parser.add_argument("--api-key-env", help="Environment variable containing the API key for the selected provider.")
    parser.add_argument("--api-base", help="OpenAI-compatible API base URL for the selected provider.")
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh"],
        help="Optional reasoning effort for models that support it, e.g. gpt-5.5.",
    )
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--ks", default="10,12,15,20,50,100,200")
    parser.add_argument("--relevance-threshold", type=int, default=2)
    args = parser.parse_args(argv)

    root = Path(args.artifact_root)
    qrels_dir = root / "qrels_pool_depth10"
    input_csv = qrels_dir / "annotation_template.csv"
    qrels_csv = qrels_dir / "qrels_annotated.llm_professional_draft.csv"
    qrels_summary = qrels_dir / "qrels_annotated.llm_professional_draft.summary.json"
    evaluation_json = root / "evaluation/evaluation_results.llm_professional_draft.grade2.json"

    llm_call = _resolve_llm_call(
        args.llm_mode,
        args.model,
        args.env_file,
        args.api_key_env,
        args.api_base,
        args.reasoning_effort,
    )
    annotation_report = annotate_qrels_with_llm(
        input_csv,
        qrels_csv,
        llm_call=llm_call,
        model=args.model if args.llm_mode in {"uva", "openai"} else "fake-professional",
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        force=args.force,
        progress_every=args.progress_every,
        summary_json=qrels_summary,
    )

    validate_code = validate_qrels_main(
        [
            "--qrels-csv",
            str(qrels_csv),
            "--queries-jsonl",
            str(root / "queries/new_normative_queries.jsonl"),
            "--old-chunks-jsonl",
            str(root / "old_corpus/chunks.jsonl"),
            "--max-errors",
            "20",
        ]
    )
    if validate_code != 0:
        raise SystemExit(validate_code)

    evaluate_main(
        [
            "--retrieval-root",
            str(root / "retrieval_matrix"),
            "--qrels-csv",
            str(qrels_csv),
            "--output-json",
            str(evaluation_json),
            "--ks",
            args.ks,
            "--relevance-threshold",
            str(args.relevance_threshold),
        ]
    )
    run_report = {
        "status": "completed_llm_professional_qrels_evaluation",
        "artifact_root": str(root),
        "qrels_csv": str(qrels_csv),
        "qrels_summary": str(qrels_summary),
        "evaluation_json": str(evaluation_json),
        "annotation_report": annotation_report,
        "summary_command": f"python3 scripts/summarize_query_side_v4_evaluation.py --evaluation-json {evaluation_json}",
    }
    print(json.dumps(run_report, indent=2, ensure_ascii=False))
    print(summarize_evaluation(evaluation_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
