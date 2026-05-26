from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable


DEFAULT_UVA_API_BASE = "https://llmproxy.uva.nl/v1/"
DEFAULT_OPENAI_API_BASE = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-5.1"
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
QUOTE_WRAPPER_CHARS = "\"'‘’“”`"


def load_env_file(path: str | Path = ".env.local") -> dict[str, str]:
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = _unquote_env_value(value.strip())
        loaded[name] = value
        os.environ.setdefault(name, value)
    return loaded


def resolve_uva_api_key() -> str:
    key = os.environ.get("UVA_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "UVA_API_KEY or OPENAI_API_KEY must be set. Run scripts/setup_local_env.py, "
            "then load it with: set -a; source .env.local; set +a"
        )
    return _unquote_env_value(key.strip())


def resolve_api_key_from_env(env_name: str, *, purpose: str) -> str:
    key = os.environ.get(env_name)
    if not key:
        raise RuntimeError(
            f"{env_name} must be set for {purpose}. Store it in .env.local or export it in your shell; "
            "do not put API keys in source files."
        )
    return _unquote_env_value(key.strip())


def build_uva_completion_request(
    *,
    prompt: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    api_base: str = DEFAULT_UVA_API_BASE,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    json_mode: bool = False,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "api_base": api_base,
        "api_key": api_key,
    }
    if json_mode:
        request["response_format"] = {"type": "json_object"}
    if reasoning_effort:
        request["reasoning_effort"] = reasoning_effort
    return request


def call_uva_proxy(
    *,
    prompt: str,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    api_base: str = DEFAULT_UVA_API_BASE,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    completion_fn: Callable[..., Any] | None = None,
    json_mode: bool = False,
    provider_label: str = "UvA proxy",
    reasoning_effort: str | None = None,
) -> str:
    if completion_fn is None:
        try:
            from litellm import completion as completion_fn
        except ModuleNotFoundError as exc:
            raise RuntimeError("litellm is not installed. Install it with: python3 -m pip install litellm") from exc
    request = build_uva_completion_request(
        prompt=prompt,
        api_key=api_key or resolve_uva_api_key(),
        model=model,
        api_base=api_base,
        system_prompt=system_prompt,
        json_mode=json_mode,
        reasoning_effort=reasoning_effort,
    )
    try:
        response = completion_fn(**request)
    except Exception as exc:
        message = _sanitize_error_message(str(exc), [request["api_key"]])
        raise RuntimeError(f"{provider_label} call failed: {message}") from None
    return _extract_message_content(response)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the UvA OpenAI-compatible LLM proxy via LiteLLM.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="This is a test. What is 1 + 1?")
    parser.add_argument("--env-file", default=".env.local")
    parser.add_argument("--api-base", default=DEFAULT_UVA_API_BASE)
    args = parser.parse_args(argv)

    try:
        load_env_file(args.env_file)
        text = call_uva_proxy(prompt=args.prompt, model=args.model, api_base=args.api_base)
        print(text)
        return 0
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _extract_message_content(response: Any) -> str:
    if isinstance(response, dict):
        return str(response["choices"][0]["message"]["content"])
    return str(response.choices[0].message.content)


def _unquote_env_value(value: str) -> str:
    while len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    value = value.strip().strip(QUOTE_WRAPPER_CHARS).strip()
    return value.replace('\\"', '"').replace("\\$", "$").replace("\\\\", "\\")


def _sanitize_error_message(message: str, secrets: list[str]) -> str:
    sanitized = message
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED_API_KEY]")
    return sanitized


if __name__ == "__main__":
    raise SystemExit(main())
