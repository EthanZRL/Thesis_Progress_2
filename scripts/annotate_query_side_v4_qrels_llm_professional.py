#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qrels_llm_professional_annotation import annotate_qrels_with_llm  # noqa: E402
from uva_llm_proxy import (  # noqa: E402
    DEFAULT_OPENAI_API_BASE,
    DEFAULT_UVA_API_BASE,
    call_uva_proxy,
    load_env_file,
    resolve_api_key_from_env,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotate query-side qrels with an LLM professional compliance rubric.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--summary-json")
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
    args = parser.parse_args(argv)

    llm_call = _resolve_llm_call(
        args.llm_mode,
        args.model,
        args.env_file,
        args.api_key_env,
        args.api_base,
        args.reasoning_effort,
    )
    report = annotate_qrels_with_llm(
        args.input_csv,
        args.output_csv,
        llm_call=llm_call,
        model=args.model if args.llm_mode in {"uva", "openai"} else "fake-professional",
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        force=args.force,
        progress_every=args.progress_every,
        summary_json=args.summary_json,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _resolve_llm_call(
    mode: str,
    model: str,
    env_file: str,
    api_key_env: str | None = None,
    api_base: str | None = None,
    reasoning_effort: str | None = None,
):
    if mode == "fake":
        return _fake_professional_llm
    load_env_file(env_file)
    settings = resolve_llm_provider_settings(mode, api_key_env=api_key_env, api_base=api_base)
    if mode == "uva":
        return lambda prompt: call_uva_proxy(
            prompt=prompt,
            model=model,
            api_base=settings["api_base"],
            json_mode=True,
            provider_label=settings["provider_label"],
            reasoning_effort=reasoning_effort,
        )
    api_key = resolve_api_key_from_env(settings["api_key_env"], purpose=settings["provider_label"])
    return lambda prompt: call_uva_proxy(
        prompt=prompt,
        api_key=api_key,
        model=model,
        api_base=settings["api_base"],
        json_mode=True,
        provider_label=settings["provider_label"],
        reasoning_effort=reasoning_effort,
    )


def resolve_llm_provider_settings(mode: str, *, api_key_env: str | None, api_base: str | None) -> dict[str, str]:
    if mode == "uva":
        return {
            "api_key_env": api_key_env or "UVA_API_KEY",
            "api_base": api_base or DEFAULT_UVA_API_BASE,
            "provider_label": "UvA proxy",
        }
    if mode == "openai":
        return {
            "api_key_env": api_key_env or "OPENAI_DIRECT_API_KEY",
            "api_base": api_base or DEFAULT_OPENAI_API_BASE,
            "provider_label": "OpenAI API",
        }
    raise ValueError(f"Unsupported llm mode: {mode}")


def _fake_professional_llm(prompt: str) -> str:
    row_ids = []
    for row_id in re.findall(r'"row_id":\s*"(row_\d+)"', prompt):
        if row_id not in row_ids:
            row_ids.append(row_id)
    if not row_ids:
        row_ids = ["row_1"]
    return json.dumps(
        {
            "annotations": [
                {
                    "row_id": row_id,
                    "grade": 3,
                    "evidence_role": "comparable_obligation",
                    "change_relation": "same",
                    "notes": "Fake professional annotation for CLI smoke testing only.",
                }
                for row_id in row_ids
            ]
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
