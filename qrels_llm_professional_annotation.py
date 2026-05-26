from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from query_side_v4 import QRELS_FIELDS, build_json_retry_prompt, ensure_large_csv_field_limit, parse_llm_json_object


EVIDENCE_ROLES = {
    "comparable_obligation",
    "condition",
    "exception",
    "scope",
    "legal_basis",
    "definition",
    "supervisory_context",
    "background",
    "not_relevant",
}

CHANGE_RELATIONS = {
    "same",
    "expanded",
    "narrowed",
    "replaced",
    "reinterpreted",
    "unclear",
    "not_relevant",
}


def annotate_qrels_with_llm(
    input_csv: str | Path,
    output_csv: str | Path,
    *,
    llm_call: Callable[[str], str],
    model: str,
    batch_size: int = 3,
    max_rows: int | None = None,
    force: bool = False,
    progress_every: int = 10,
    summary_json: str | Path | None = None,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    rows = load_qrels_template_rows(input_csv)
    if max_rows is not None:
        rows = rows[:max_rows]

    existing_by_key: dict[tuple[str, str], dict[str, str]] = {}
    target = Path(output_csv)
    if target.exists() and not force:
        existing_by_key = {
            _row_key(row): row
            for row in load_qrels_template_rows(target)
            if str(row.get("grade", "")).strip() in {"0", "1", "2", "3"}
            and str(row.get("annotator", "")).strip()
        }

    completed_rows: list[dict[str, str]] = []
    pending: list[dict[str, str]] = []
    for row in rows:
        key = _row_key(row)
        if key in existing_by_key and not force:
            completed_rows.append(existing_by_key[key])
        else:
            pending.append(row)

    annotated_count = len(completed_rows)
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset : offset + batch_size]
        annotations = annotate_batch_with_llm(batch, llm_call=llm_call, model=model)
        for row, annotation in zip(batch, annotations):
            completed_rows.append(apply_annotation(row, annotation, model=model))
            annotated_count += 1
        write_qrels_rows(target, completed_rows)
        if progress_every and annotated_count % progress_every == 0:
            print(json.dumps({"annotated_rows": annotated_count, "total_rows": len(rows), "output_csv": str(target)}))

    write_qrels_rows(target, completed_rows)
    report = build_annotation_summary(completed_rows, input_csv=input_csv, output_csv=target, model=model)
    if summary_json:
        summary_path = Path(summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def annotate_batch_with_llm(
    rows: Sequence[dict[str, str]],
    *,
    llm_call: Callable[[str], str],
    model: str,
    max_attempts: int = 3,
) -> list[dict[str, Any]]:
    prompt = build_professional_annotation_prompt(rows, model=model)
    current_prompt = prompt
    last_response = ""
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        last_response = str(llm_call(current_prompt))
        try:
            payload = parse_llm_json_object(last_response)
            annotations = validate_annotation_payload(payload, expected_count=len(rows))
            return annotations
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            if attempt >= max_attempts:
                break
            current_prompt = build_json_retry_prompt(
                original_prompt=prompt,
                invalid_response=last_response,
                error=exc,
                expected_fields=("annotations",),
            )
    raise ValueError(f"LLM professional qrels annotation failed after {max_attempts} attempts: {last_error}")


def build_professional_annotation_prompt(rows: Sequence[dict[str, str]], *, model: str) -> str:
    payload_rows = []
    for index, row in enumerate(rows, start=1):
        payload_rows.append(
            {
                "row_id": f"row_{index}",
                "base_query_id": row.get("base_query_id", ""),
                "new_doc_id": row.get("new_doc_id", ""),
                "new_chunk_id": row.get("new_chunk_id", ""),
                "new_normative_chunk": _compact(row.get("new_chunk_text", ""), limit=4500),
                "query_text": _compact(row.get("query_text", ""), limit=1200),
                "old_doc_id": row.get("old_doc_id", ""),
                "old_chunk_id": row.get("old_chunk_id", ""),
                "candidate_old_chunk": _compact(row.get("old_chunk_text", ""), limit=4500),
                "retrieval_sources": row.get("retrieval_sources", ""),
                "pooled_from_systems": row.get("pooled_from_systems", ""),
            }
        )
    return f"""
You are a senior European banking compliance professional annotating qrels for obligation-level regulatory change retrieval.

You must judge whether each candidate old-version chunk is useful evidence for comparing the prior regulatory/supervisory obligation, condition, scope, exception, definition, legal basis, or supervisory expectation against the new normative chunk that generated the query.

Do not use lexical overlap alone. Use legal/regulatory substance, addressee, modality, obligation object, scope, conditions, exceptions, risk domain, supervisory function, and document hierarchy. Be conservative where evidence is weak. The purpose is high-quality retrieval evaluation, where annotation mistakes can distort compliance-change detection.

Grades:
3 = direct comparable prior obligation/supervisory expectation or directly matching legal/scope/condition evidence; strong basis for change comparison.
2 = same obligation family or important supporting condition, scope, exception, definition, legal basis, or supervisory context needed for comparison.
1 = useful background only; not enough for direct obligation comparison.
0 = not useful for comparing the new normative chunk with prior obligations.

Allowed evidence_role values:
{", ".join(sorted(EVIDENCE_ROLES))}

Allowed change_relation values:
{", ".join(sorted(CHANGE_RELATIONS))}

Rules:
- If grade is 0, evidence_role must be "not_relevant" and change_relation must be "not_relevant".
- If grade is 1, prefer evidence_role "background" unless a more precise weak-support role applies; change_relation is usually "unclear".
- If grade is 2 or 3, evidence_role must not be "not_relevant".
- Notes must be specific and concise, maximum 35 words.
- Return only strict JSON. No markdown.

Return one JSON object:
{{
  "annotations": [
    {{
      "row_id": "row_1",
      "grade": 0,
      "evidence_role": "not_relevant",
      "change_relation": "not_relevant",
      "notes": "brief professional reason"
    }}
  ]
}}

Rows to annotate:
{json.dumps(payload_rows, ensure_ascii=False)}
""".strip()


def validate_annotation_payload(payload: dict[str, Any], *, expected_count: int) -> list[dict[str, Any]]:
    annotations = payload.get("annotations")
    if not isinstance(annotations, list):
        raise ValueError("LLM response missing annotations list")
    if len(annotations) != expected_count:
        raise ValueError(f"expected {expected_count} annotations, got {len(annotations)}")
    validated: list[dict[str, Any]] = []
    for index, item in enumerate(annotations, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"annotation {index} is not an object")
        row_id = str(item.get("row_id", "")).strip()
        expected_row_id = f"row_{index}"
        if row_id != expected_row_id:
            raise ValueError(f"annotation {index} row_id mismatch: expected {expected_row_id}, got {row_id}")
        try:
            grade = int(item.get("grade"))
        except (TypeError, ValueError):
            raise ValueError(f"annotation {index} has invalid grade: {item.get('grade')}") from None
        if grade not in {0, 1, 2, 3}:
            raise ValueError(f"annotation {index} grade out of range: {grade}")
        evidence_role = str(item.get("evidence_role", "")).strip()
        change_relation = str(item.get("change_relation", "")).strip()
        if evidence_role not in EVIDENCE_ROLES:
            raise ValueError(f"annotation {index} invalid evidence_role: {evidence_role}")
        if change_relation not in CHANGE_RELATIONS:
            raise ValueError(f"annotation {index} invalid change_relation: {change_relation}")
        if grade == 0 and (evidence_role != "not_relevant" or change_relation != "not_relevant"):
            raise ValueError(f"annotation {index} grade 0 must be not_relevant/not_relevant")
        if grade >= 2 and evidence_role == "not_relevant":
            raise ValueError(f"annotation {index} grade {grade} cannot use not_relevant evidence_role")
        notes = _compact(str(item.get("notes", "")).strip(), limit=500)
        if not notes:
            raise ValueError(f"annotation {index} missing notes")
        validated.append(
            {
                "row_id": row_id,
                "grade": grade,
                "evidence_role": evidence_role,
                "change_relation": change_relation,
                "notes": notes,
            }
        )
    return validated


def apply_annotation(row: dict[str, str], annotation: dict[str, Any], *, model: str) -> dict[str, str]:
    output = {field: str(row.get(field, "")) for field in QRELS_FIELDS}
    output["grade"] = str(int(annotation["grade"]))
    output["evidence_role"] = str(annotation["evidence_role"])
    output["change_relation"] = str(annotation["change_relation"])
    output["annotator"] = f"LLM professional draft ({model}); not final human-reviewed qrels"
    output["notes"] = str(annotation["notes"])
    return output


def load_qrels_template_rows(path: str | Path) -> list[dict[str, str]]:
    ensure_large_csv_field_limit()
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_qrels_rows(path: str | Path, rows: Sequence[dict[str, str]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QRELS_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: str(row.get(field, "")) for field in QRELS_FIELDS})


def build_annotation_summary(
    rows: Sequence[dict[str, str]],
    *,
    input_csv: str | Path,
    output_csv: str | Path,
    model: str,
) -> dict[str, Any]:
    return {
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "row_count": len(rows),
        "annotated_row_count": sum(1 for row in rows if str(row.get("grade", "")).strip() in {"0", "1", "2", "3"}),
        "annotator": f"LLM professional draft ({model}); not final human-reviewed qrels",
        "status": "LLM professional draft only; not final human-reviewed qrels.",
        "method": "LLM professional regulatory compliance annotation; no rule-based grading.",
        "grade_counts": dict(Counter(str(row.get("grade", "")).strip() for row in rows if str(row.get("grade", "")).strip())),
        "evidence_role_counts": dict(Counter(str(row.get("evidence_role", "")).strip() for row in rows if str(row.get("evidence_role", "")).strip())),
        "change_relation_counts": dict(Counter(str(row.get("change_relation", "")).strip() for row in rows if str(row.get("change_relation", "")).strip())),
    }


def _row_key(row: dict[str, str]) -> tuple[str, str]:
    return (str(row.get("base_query_id", "")).strip(), str(row.get("old_chunk_id", "")).strip())


def _compact(text: str, *, limit: int) -> str:
    compact = " ".join(str(text or "").split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."
