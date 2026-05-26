#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print compact A1-A4/Q1-Q3 metrics from query-side v4 evaluation JSON.")
    parser.add_argument("--evaluation-json", required=True)
    parser.add_argument("--ks", default="")
    args = parser.parse_args(argv)

    ks = [int(item.strip()) for item in args.ks.split(",") if item.strip()] if args.ks else None
    print(summarize_evaluation(Path(args.evaluation_json), ks=ks))
    return 0


def summarize_evaluation(path: str | Path, *, ks: Sequence[int] | None = None) -> str:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    by_k = payload.get("by_k", {})
    selected_ks = [str(k) for k in ks] if ks else sorted(by_k, key=lambda item: int(item))
    lines = [
        f"Evaluation JSON: {path}",
        f"relevance_threshold={payload.get('relevance_threshold', 'unknown')}",
    ]
    for k_text in selected_ks:
        block = by_k.get(str(k_text), {}).get("macro_by_variant_system", {})
        if not block:
            continue
        lines.append(f"K={k_text}")
        for variant in sorted(block):
            for system in sorted(block[variant]):
                metrics = block[variant][system]
                lines.append(
                    f"  {variant}/{system}: "
                    f"P={_metric(metrics, f'precision_at_{k_text}'):.3f} "
                    f"R={_metric(metrics, f'recall_at_{k_text}'):.3f} "
                    f"nDCG={_metric(metrics, f'ndcg_at_{k_text}'):.3f} "
                    f"MAP={_metric(metrics, f'map_at_{k_text}'):.3f} "
                    f"MRR={_metric(metrics, f'mrr_at_{k_text}'):.3f} "
                    f"Tok/rel={_metric(metrics, 'token_cost_per_relevant_chunk'):.0f}"
                )
    return "\n".join(lines)


def _metric(metrics: dict, key: str) -> float:
    value = metrics.get(key, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
