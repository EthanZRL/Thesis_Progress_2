#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hierarchical_indexing import build_hierarchical_indexes, write_hierarchical_indexes  # noqa: E402
from hierarchical_multi_index_retrieval import (  # noqa: E402
    HierarchicalRetrievalConfig,
    build_a1_a4_hierarchical_rankings,
    write_rankings_by_system,
)
from query_side_v4 import SYSTEMS_A1_A4, build_q3_fused_rankings, load_jsonl  # noqa: E402
from query_side_v4 import validate_query_side_chunks  # noqa: E402
from query_side_v4_llm_metadata import load_llm_summary_overrides  # noqa: E402
from rag_retrieval_experiments import ChunkRecord  # noqa: E402
from scripts.run_hierarchical_multi_index_retrieval import _build_embedding_maps  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run A1-A4 retrieval for Q1/Q2 and Q3 literal-HyDE fusion.")
    parser.add_argument("--old-corpus-dir", default="artifacts/query_side_v4/old_corpus")
    parser.add_argument("--queries-jsonl", default="artifacts/query_side_v4/queries/new_normative_queries.jsonl")
    parser.add_argument("--output-dir", default="artifacts/query_side_v4/retrieval_matrix")
    parser.add_argument("--embedding-cache-dir", default="artifacts/query_side_v4/embedding_cache")
    parser.add_argument("--embedding-mode", choices=["fake", "bge"], default="bge")
    parser.add_argument("--bge-model-name", default="BAAI/bge-m3")
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--bm25-pool-k", type=int, default=500)
    parser.add_argument("--chunk-dense-pool-k", type=int, default=500)
    parser.add_argument("--document-pool-k", type=int, default=50)
    parser.add_argument("--section-pool-k", type=int, default=100)
    parser.add_argument("--chunks-per-document-hit", type=int, default=40)
    parser.add_argument("--chunks-per-section-hit", type=int, default=30)
    parser.add_argument("--bundle-similarity-threshold", type=float, default=0.78)
    parser.add_argument("--max-chunks-per-bundle", type=int, default=4)
    parser.add_argument("--expected-old-doc-count", type=int, default=6)
    parser.add_argument("--llm-summary-dir", help="Directory containing LLM document_summaries.jsonl and section_summaries.jsonl.")
    args = parser.parse_args(argv)

    raw_old_chunks = load_jsonl(Path(args.old_corpus_dir) / "chunks.jsonl")
    validation = validate_query_side_chunks(raw_old_chunks, allowed_role="old_corpus")
    if args.expected_old_doc_count and validation["document_count"] != args.expected_old_doc_count:
        validation["errors"].append(
            f"expected_old_doc_count:{args.expected_old_doc_count}:actual:{validation['document_count']}"
        )
    if validation["errors"]:
        raise SystemExit(f"old corpus validation failed: {validation['errors'][:10]}")
    old_chunks = [
        ChunkRecord(
            chunk_id=str(row["chunk_id"]),
            document_id=str(row["document_id"]),
            text=str(row.get("text", "")),
            metadata=dict(row.get("metadata", {}) or {}),
        )
        for row in raw_old_chunks
    ]
    queries = load_jsonl(args.queries_jsonl)
    document_summaries: dict[str, str] = {}
    section_summaries: dict[str, str] = {}
    if args.llm_summary_dir:
        document_summaries, section_summaries = load_llm_summary_overrides(args.llm_summary_dir)
    indexes = build_hierarchical_indexes(
        old_chunks,
        document_summaries=document_summaries,
        section_summaries=section_summaries,
    )
    output_dir = Path(args.output_dir)
    write_hierarchical_indexes(indexes, output_dir / "indexes")
    config = HierarchicalRetrievalConfig(
        top_k=args.top_k,
        bm25_pool_k=args.bm25_pool_k,
        chunk_dense_pool_k=args.chunk_dense_pool_k,
        document_pool_k=args.document_pool_k,
        section_pool_k=args.section_pool_k,
        chunks_per_document_hit=args.chunks_per_document_hit,
        chunks_per_section_hit=args.chunks_per_section_hit,
        bundle_similarity_threshold=args.bundle_similarity_threshold,
        max_chunks_per_bundle=args.max_chunks_per_bundle,
    )

    manifest: dict[str, object] = {
        "systems": list(SYSTEMS_A1_A4),
        "query_variants": ["Q1_LITERAL", "Q2_HYDE_PRIOR", "Q3_LITERAL_HYDE_FUSED"],
        "old_chunk_count": len(old_chunks),
        "query_count": len(queries),
        "llm_summary_dir": str(args.llm_summary_dir) if args.llm_summary_dir else None,
        "document_summary_count": len(document_summaries),
        "section_summary_count": len(section_summaries),
        "rankings": {},
    }
    q1_rankings: dict[str, list[dict]] | None = None
    q2_rankings: dict[str, list[dict]] | None = None
    for variant in ("Q1_LITERAL", "Q2_HYDE_PRIOR"):
        variant_queries = [query for query in queries if query.get("query_variant") == variant]
        embeddings = _build_embedding_maps(
            indexes=indexes,
            queries=variant_queries,
            cache_dir=Path(args.embedding_cache_dir) / variant,
            mode=args.embedding_mode,
            bge_model_name=args.bge_model_name,
        )
        rankings = build_a1_a4_hierarchical_rankings(indexes=indexes, queries=variant_queries, embeddings=embeddings, config=config)
        ranking_paths = write_rankings_by_system(rankings, output_dir / variant)
        manifest["rankings"][variant] = {system: str(path) for system, path in ranking_paths.items()}
        if variant == "Q1_LITERAL":
            q1_rankings = rankings
        else:
            q2_rankings = rankings

    if q1_rankings is None or q2_rankings is None:
        raise RuntimeError("Both Q1_LITERAL and Q2_HYDE_PRIOR rankings are required to build Q3.")
    q3_rankings = build_q3_fused_rankings(q1_rankings, q2_rankings, systems=SYSTEMS_A1_A4, top_k=args.top_k)
    q3_paths = write_rankings_by_system(q3_rankings, output_dir / "Q3_LITERAL_HYDE_FUSED")
    manifest["rankings"]["Q3_LITERAL_HYDE_FUSED"] = {system: str(path) for system, path in q3_paths.items()}
    (output_dir / "retrieval_matrix_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
