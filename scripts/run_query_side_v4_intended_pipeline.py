#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from query_side_v4 import (  # noqa: E402
    build_llm_normative_query_decision,
    build_llm_normative_queries_from_chunks,
    build_split_corpora,
    default_pair_specs,
    llm_query_decision_fingerprint,
    load_jsonl,
    validate_pair_specs,
    write_jsonl,
    write_pair_manifest,
)
from query_side_v4_llm_metadata import build_llm_metadata_summaries  # noqa: E402
from rag_retrieval_experiments import ChunkRecord  # noqa: E402
from scripts.annotate_query_side_v4_qrels_ai_draft import main as annotate_qrels_main  # noqa: E402
from scripts.build_query_side_v4_qrels_pool import main as build_qrels_pool_main  # noqa: E402
from scripts.evaluate_query_side_v4_retrieval import main as evaluate_main  # noqa: E402
from scripts.run_v4_query_retrieval_matrix import main as retrieval_matrix_main  # noqa: E402
from scripts.summarize_query_side_v4_evaluation import summarize_evaluation  # noqa: E402
from scripts.validate_query_side_v4_qrels import main as validate_qrels_main  # noqa: E402
from uva_llm_proxy import call_uva_proxy, load_env_file  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the intended query-side v4 experiment end-to-end: LLM summaries, LLM query generation, A1-A4 retrieval, depth-10 draft qrels, validation, evaluation."
    )
    parser.add_argument("--artifact-root", default="artifacts/query_side_v4_intended")
    parser.add_argument("--use-existing-corpus", action="store_true", help="Use existing old_corpus/new_query_source under artifact-root.")
    parser.add_argument("--max-pages-per-doc", type=int)
    parser.add_argument("--expected-old-doc-count", type=int, default=6)
    parser.add_argument("--llm-mode", choices=["uva", "fake"], default="uva")
    parser.add_argument("--model", default="gpt-4.1-nano")
    parser.add_argument("--env-file", default=".env.local")
    parser.add_argument("--force-llm", action="store_true", help="Regenerate LLM summaries and query artifacts.")
    parser.add_argument("--embedding-mode", choices=["fake", "bge"], default="bge")
    parser.add_argument("--bge-model-name", default="BAAI/bge-m3")
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--pool-depth", type=int, default=10)
    parser.add_argument("--ks", default="10,12,15,20,50,100,200")
    parser.add_argument("--relevance-threshold", type=int, default=2)
    args = parser.parse_args(argv)

    root = Path(args.artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    llm_call = _resolve_llm_call(args.llm_mode, args.model, args.env_file)

    if not args.use_existing_corpus:
        pairs = default_pair_specs()
        validation = validate_pair_specs(pairs)
        if validation["errors"]:
            raise SystemExit(f"pair manifest validation failed: {validation['errors'][:10]}")
        write_pair_manifest(pairs, root / "pair_manifest.json")
        build_split_corpora(
            pairs,
            root,
            max_pages_per_doc=args.max_pages_per_doc,
            expected_pair_count=6,
        )

    old_chunks_path = root / "old_corpus/chunks.jsonl"
    new_chunks_path = root / "new_query_source/chunks.jsonl"
    if not old_chunks_path.exists() or not new_chunks_path.exists():
        raise SystemExit(
            "old_corpus/chunks.jsonl and new_query_source/chunks.jsonl are required. "
            "Remove --use-existing-corpus or build the corpus first."
        )

    old_chunk_rows = load_jsonl(old_chunks_path)
    new_chunk_rows = load_jsonl(new_chunks_path)
    old_chunks = [_chunk_record_from_row(row) for row in old_chunk_rows]

    summary_dir = root / "llm_metadata_summaries"
    if args.force_llm:
        _unlink_if_exists(summary_dir / "document_summaries.jsonl")
        _unlink_if_exists(summary_dir / "section_summaries.jsonl")
    summary_report = build_llm_metadata_summaries(
        old_chunks,
        output_dir=summary_dir,
        llm_call=llm_call,
        model=args.model if args.llm_mode == "uva" else "fake",
        force=False,
    )

    query_dir = root / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = query_dir / "normative_candidates.jsonl"
    queries_path = query_dir / "new_normative_queries.jsonl"
    if args.force_llm:
        _unlink_if_exists(candidates_path)
        _unlink_if_exists(queries_path)
    query_report = _build_or_resume_llm_queries(
        new_chunk_rows,
        candidates_path=candidates_path,
        queries_path=queries_path,
        decisions_path=query_dir / "llm_query_decisions.jsonl",
        llm_call=llm_call,
        model=args.model if args.llm_mode == "uva" else "fake",
    )

    retrieval_root = root / "retrieval_matrix"
    retrieval_matrix_main(
        [
            "--old-corpus-dir",
            str(root / "old_corpus"),
            "--queries-jsonl",
            str(queries_path),
            "--output-dir",
            str(retrieval_root),
            "--embedding-cache-dir",
            str(root / "embedding_cache"),
            "--embedding-mode",
            args.embedding_mode,
            "--bge-model-name",
            args.bge_model_name,
            "--top-k",
            str(args.top_k),
            "--expected-old-doc-count",
            str(args.expected_old_doc_count),
            "--llm-summary-dir",
            str(summary_dir),
        ]
    )

    qrels_dir = root / f"qrels_pool_depth{args.pool_depth}"
    build_qrels_pool_main(
        [
            "--retrieval-root",
            str(retrieval_root),
            "--queries-jsonl",
            str(queries_path),
            "--old-chunks-jsonl",
            str(old_chunks_path),
            "--output-dir",
            str(qrels_dir),
            "--pool-depth",
            str(args.pool_depth),
        ]
    )
    qrels_csv = qrels_dir / "qrels_annotated.ai_draft.csv"
    annotate_qrels_main(
        [
            "--input-csv",
            str(qrels_dir / "annotation_template.csv"),
            "--output-csv",
            str(qrels_csv),
            "--summary-json",
            str(qrels_dir / "qrels_annotated.ai_draft.summary.json"),
        ]
    )
    validate_qrels_main(
        [
            "--qrels-csv",
            str(qrels_csv),
            "--queries-jsonl",
            str(queries_path),
            "--old-chunks-jsonl",
            str(old_chunks_path),
            "--max-errors",
            "20",
        ]
    )
    evaluation_path = root / "evaluation/evaluation_results.ai_draft.grade2.json"
    evaluate_main(
        [
            "--retrieval-root",
            str(retrieval_root),
            "--qrels-csv",
            str(qrels_csv),
            "--output-json",
            str(evaluation_path),
            "--ks",
            args.ks,
            "--relevance-threshold",
            str(args.relevance_threshold),
        ]
    )

    manifest = {
        "artifact_root": str(root),
        "status": "completed_pipeline_run",
        "llm_mode": args.llm_mode,
        "model": args.model if args.llm_mode == "uva" else "fake",
        "summary_report": summary_report,
        "query_report": query_report,
        "retrieval_root": str(retrieval_root),
        "qrels_csv": str(qrels_csv),
        "evaluation_json": str(evaluation_path),
        "terminal_summary_command": f"python3 scripts/summarize_query_side_v4_evaluation.py --evaluation-json {evaluation_path}",
    }
    (root / "intended_pipeline_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(summarize_evaluation(evaluation_path))
    return 0


def _build_or_resume_llm_queries(
    new_chunk_rows: list[dict[str, Any]],
    *,
    candidates_path: Path,
    queries_path: Path,
    decisions_path: Path,
    llm_call: Callable[[str], str],
    model: str,
) -> dict[str, Any]:
    existing_decisions = _load_existing_jsonl(decisions_path)
    decisions_by_chunk = {str(row.get("new_chunk_id", "")): dict(row) for row in existing_decisions}
    decisions: list[dict[str, Any]] = []
    skipped_existing = 0
    for chunk in new_chunk_rows:
        chunk_id = str(chunk.get("chunk_id"))
        fingerprint = llm_query_decision_fingerprint(chunk, model=model)
        existing = decisions_by_chunk.get(chunk_id)
        if existing and existing.get("fingerprint") == fingerprint:
            decisions.append(existing)
            skipped_existing += 1
            continue
        decision = build_llm_normative_query_decision(chunk, llm_call=llm_call)
        decision["fingerprint"] = fingerprint
        decision["model"] = model
        decisions.append(decision)
        write_jsonl(decisions_path, decisions)
    candidates = [dict(row["candidate"]) for row in decisions if row.get("status") == "accepted" and row.get("candidate")]
    queries: list[dict[str, Any]] = []
    for row in decisions:
        if row.get("status") == "accepted":
            queries.extend(dict(query) for query in row.get("queries", []))
    write_jsonl(decisions_path, decisions)
    write_jsonl(candidates_path, candidates)
    write_jsonl(queries_path, queries)
    return {
        "candidate_count": len(candidates),
        "query_count": len(queries),
        "decision_count": len(decisions),
        "skipped_existing_chunk_count": skipped_existing,
        "decisions": str(decisions_path),
        "candidates": str(candidates_path),
        "queries": str(queries_path),
    }


def _resolve_llm_call(mode: str, model: str, env_file: str) -> Callable[[str], str]:
    if mode == "fake":
        return _fake_llm
    load_env_file(env_file)
    return lambda prompt: call_uva_proxy(prompt=prompt, model=model, json_mode=True)


def _fake_llm(prompt: str) -> str:
    if "Summary target: SECTION" in prompt:
        return json.dumps({"summary_text": "Fake LLM section summary preserving regulatory obligations and scope."})
    if "Summary target: DOCUMENT" in prompt:
        return json.dumps({"summary_text": "Fake LLM document summary preserving comparable prior regulatory obligations."})
    if "Task:" in prompt and "is_normative" in prompt:
        return json.dumps(
            {
                "is_normative": True,
                "deontic_class": "OBLIGATION",
                "literal_query": "institutions assess climate-related risks annually",
                "hyde_prior_obligation": "Institutions should identify, assess, and monitor climate-related risks on a periodic basis.",
                "rationale": "fake LLM normative classification for test execution",
            }
        )
    return json.dumps({"summary_text": "Fake LLM summary."})


def _chunk_record_from_row(row: dict[str, Any]) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=str(row["chunk_id"]),
        document_id=str(row["document_id"]),
        text=str(row.get("text", "")),
        metadata=dict(row.get("metadata", {}) or {}),
    )


def _load_existing_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return load_jsonl(path)


def _unlink_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
