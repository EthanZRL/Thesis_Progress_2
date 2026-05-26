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
    QUERY_VARIANTS,
    SYSTEMS_A1_A4,
    evaluate_query_side_rankings,
    load_jsonl,
    load_query_side_qrels_csv,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate query-side v4 retrieval rankings against frozen qrels.")
    parser.add_argument("--retrieval-root", default="artifacts/query_side_v4/retrieval_matrix")
    parser.add_argument("--qrels-csv", required=True)
    parser.add_argument("--output-json", default="artifacts/query_side_v4/evaluation/evaluation_results.json")
    parser.add_argument("--ks", default="10,12,15,20,50,100,200")
    parser.add_argument("--relevance-threshold", type=int, default=2)
    args = parser.parse_args(argv)

    rankings = []
    for variant in QUERY_VARIANTS:
        for system in SYSTEMS_A1_A4:
            path = Path(args.retrieval_root) / variant / f"{system}.jsonl"
            if path.exists():
                rankings.extend(load_jsonl(path))
    qrels = load_query_side_qrels_csv(args.qrels_csv)
    ks = [int(item.strip()) for item in str(args.ks).split(",") if item.strip()]
    result = evaluate_query_side_rankings(rankings, qrels, ks=ks, relevance_threshold=args.relevance_threshold)
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ranking_count": len(rankings), "qrels_query_count": len(qrels), "output_json": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
