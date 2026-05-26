#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from query_side_v4 import (  # noqa: E402
    SYSTEMS_A1_A4,
    QUERY_VARIANTS,
    build_qrels_pool_rows,
    load_jsonl,
    query_side_qrels_rows_to_csv,
    write_jsonl,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build qrels annotation pool from A1-A4 x Q1/Q2/Q3 rankings.")
    parser.add_argument("--retrieval-root", default="artifacts/query_side_v4/retrieval_matrix")
    parser.add_argument("--queries-jsonl", default="artifacts/query_side_v4/queries/new_normative_queries.jsonl")
    parser.add_argument("--old-chunks-jsonl", default="artifacts/query_side_v4/old_corpus/chunks.jsonl")
    parser.add_argument("--output-dir", default="artifacts/query_side_v4/qrels_pool_depth10")
    parser.add_argument("--pool-depth", type=int, default=10)
    args = parser.parse_args(argv)

    queries = load_jsonl(args.queries_jsonl)
    queries_by_base = {}
    for query in queries:
        if query.get("query_variant") == "Q1_LITERAL":
            queries_by_base[str(query["base_query_id"])] = query
    old_chunks = load_jsonl(args.old_chunks_jsonl)
    old_chunks_by_id = {str(row["chunk_id"]): row for row in old_chunks}
    rankings = []
    for variant in QUERY_VARIANTS:
        for system in SYSTEMS_A1_A4:
            path = Path(args.retrieval_root) / variant / f"{system}.jsonl"
            if path.exists():
                rankings.extend(load_jsonl(path))
    rows = build_qrels_pool_rows(rankings, queries_by_base_id=queries_by_base, old_chunks_by_id=old_chunks_by_id, pool_depth=args.pool_depth)
    output_dir = Path(args.output_dir)
    write_jsonl(output_dir / "pooled_candidates.jsonl", rows)
    csv_text = query_side_qrels_rows_to_csv(rows)
    (output_dir / "pooled_candidates.csv").write_text(csv_text, encoding="utf-8")
    (output_dir / "annotation_template.csv").write_text(csv_text, encoding="utf-8")
    print(
        json.dumps(
            {
                "ranking_count": len(rankings),
                "pooled_candidate_count": len(rows),
                "outputs": {
                    "pooled_candidates_jsonl": str(output_dir / "pooled_candidates.jsonl"),
                    "annotation_template_csv": str(output_dir / "annotation_template.csv"),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
