#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from query_side_v4 import ensure_large_csv_field_limit, load_jsonl, validate_query_side_qrels_rows  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate query-side v4 qrels annotations.")
    parser.add_argument("--qrels-csv", required=True)
    parser.add_argument("--queries-jsonl")
    parser.add_argument("--old-chunks-jsonl")
    parser.add_argument("--max-errors", type=int, default=50)
    args = parser.parse_args(argv)

    ensure_large_csv_field_limit()
    with Path(args.qrels_csv).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    queries_by_base_id = None
    if args.queries_jsonl:
        queries_by_base_id = {}
        for query in load_jsonl(args.queries_jsonl):
            if query.get("query_variant") == "Q1_LITERAL":
                queries_by_base_id[str(query["base_query_id"])] = query
    old_chunks_by_id = None
    if args.old_chunks_jsonl:
        old_chunks_by_id = {str(row["chunk_id"]): row for row in load_jsonl(args.old_chunks_jsonl)}
    report = validate_query_side_qrels_rows(
        rows,
        queries_by_base_id=queries_by_base_id,
        old_chunks_by_id=old_chunks_by_id,
    )
    printable = dict(report)
    errors = list(report["errors"])
    printable["errors"] = errors[: args.max_errors]
    printable["truncated_error_count"] = max(0, len(errors) - args.max_errors)
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
