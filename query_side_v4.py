from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from rag_retrieval_experiments import reciprocal_rank_fusion
from regulatory_retrieval_pipeline import chunk_pages_with_hierarchy, extract_pdf_pages_with_pymupdf


TRAINING_PAIR_ROOT = Path("/Users/ethanlu/Documents/ING_thesis/data/Training_data_in_pairs")
QUERY_VARIANTS = ("Q1_LITERAL", "Q2_HYDE_PRIOR", "Q3_LITERAL_HYDE_FUSED")
SYSTEMS_A1_A4 = ("A1", "A2", "A3", "A4")
QRELS_FIELDS = [
    "base_query_id",
    "query_id",
    "query_variant",
    "new_doc_id",
    "new_chunk_id",
    "new_chunk_text",
    "query_text",
    "old_doc_id",
    "old_chunk_id",
    "old_chunk_text",
    "retrieval_sources",
    "pooled_from_systems",
    "grade",
    "evidence_role",
    "change_relation",
    "annotator",
    "notes",
]

DEONTIC_PATTERNS = (
    "shall not",
    "should not",
    "must not",
    "is required to",
    "are required to",
    "is expected to",
    "are expected to",
    "shall",
    "should",
    "must",
    "prohibited",
    "may",
    "permitted",
)

_CSV_FIELD_LIMIT_SET = False


@dataclass(frozen=True)
class DocumentPairSpec:
    pair_id: str
    topic: str
    old_doc_path: Path
    old_doc_id: str
    new_doc_path: Path
    new_doc_id: str
    old_role: str = "old_corpus"
    new_role: str = "new_query_source"
    old_document_type: str = "UNKNOWN"
    new_document_type: str = "UNKNOWN"
    notes: str = ""

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["old_doc_path"] = str(self.old_doc_path)
        payload["new_doc_path"] = str(self.new_doc_path)
        return payload


def default_pair_specs(root: str | Path = TRAINING_PAIR_ROOT) -> list[DocumentPairSpec]:
    base = Path(root)
    return [
        DocumentPairSpec(
            pair_id="esg_risk_guidelines",
            topic="ESG risk management guidelines",
            old_doc_path=base / "Consultation papaer on draft Guidelines on ESG risks management.pdf",
            old_doc_id="old_esg_risk_guidelines_consultation",
            new_doc_path=base / "Final Guidelines on the management of ESG risks.pdf",
            new_doc_id="new_esg_risk_guidelines_final",
            old_document_type="consultation_paper",
            new_document_type="guidelines",
        ),
        DocumentPairSpec(
            pair_id="credit_risk_adjustments_rts",
            topic="Credit risk adjustments RTS",
            old_doc_path=base / "EBA-RTS-2013-04-draft_RTS_on_Credit_Risk_Adjustments.pdf",
            old_doc_id="old_credit_risk_adjustments_draft_rts",
            new_doc_path=base / "Final Report RTS amending RTS on CRAs.pdf",
            new_doc_id="new_credit_risk_adjustments_amending_rts",
            old_document_type="draft_rts",
            new_document_type="final_report_rts",
        ),
        DocumentPairSpec(
            pair_id="internal_governance_guidelines",
            topic="Internal governance guidelines",
            old_doc_path=base / "Final report on Guidelines on internal governance under CRD.pdf",
            old_doc_id="old_internal_governance_final_report",
            new_doc_path=base / "Consultation Paper on draft revised Guidelines on internal governance.pdf",
            new_doc_id="new_internal_governance_consultation",
            old_document_type="guidelines_final_report",
            new_document_type="consultation_paper",
            notes="Role assignment follows user-provided old/new split, even though filenames may not be chronological.",
        ),
        DocumentPairSpec(
            pair_id="ecb_supervisory_priorities",
            topic="ECB supervisory priorities",
            old_doc_path=base / "Supervisory priorities 2025-27.pdf",
            old_doc_id="old_ecb_supervisory_priorities_2025_27",
            new_doc_path=base / "ECB_supervisory_priorities_2026-28.pdf",
            new_doc_id="new_ecb_supervisory_priorities_2026_28",
            old_document_type="supervisory_priorities",
            new_document_type="supervisory_priorities",
        ),
        DocumentPairSpec(
            pair_id="ecb_annual_supervisory_activities",
            topic="ECB annual supervisory activities",
            old_doc_path=base / "ECB Annual Report on supervisory activities 2024.pdf",
            old_doc_id="old_ecb_annual_supervisory_activities_2024",
            new_doc_path=base / "ECB_ssm_Annual_Report_on_supervisoy_activities_2025.pdf",
            new_doc_id="new_ecb_annual_supervisory_activities_2025",
            old_document_type="annual_report",
            new_document_type="annual_report",
        ),
        DocumentPairSpec(
            pair_id="ecb_internal_models_guide",
            topic="ECB internal models guide",
            old_doc_path=base / "ssm.supervisory_guides202402_internalmodels.nl.pdf",
            old_doc_id="old_ecb_internal_models_guide_2024",
            new_doc_path=base / "ssm.supervisory_guide202507.en.pdf",
            new_doc_id="new_ecb_internal_models_guide_2025",
            old_document_type="supervisory_guide",
            new_document_type="supervisory_guide",
        ),
    ]


def validate_pair_specs(pairs: Sequence[DocumentPairSpec]) -> dict[str, Any]:
    errors: list[str] = []
    old_ids: set[str] = set()
    new_ids: set[str] = set()
    pair_ids: set[str] = set()
    for pair in pairs:
        if pair.pair_id in pair_ids:
            errors.append(f"duplicate_pair_id:{pair.pair_id}")
        pair_ids.add(pair.pair_id)
        if pair.old_doc_id in old_ids:
            errors.append(f"duplicate_old_doc_id:{pair.old_doc_id}")
        old_ids.add(pair.old_doc_id)
        if pair.new_doc_id in new_ids:
            errors.append(f"duplicate_new_doc_id:{pair.new_doc_id}")
        new_ids.add(pair.new_doc_id)
        if pair.old_role != "old_corpus":
            errors.append(f"invalid_old_role:{pair.pair_id}:{pair.old_role}")
        if pair.new_role != "new_query_source":
            errors.append(f"invalid_new_role:{pair.pair_id}:{pair.new_role}")
        if not Path(pair.old_doc_path).exists():
            errors.append(f"missing_old_doc_path:{pair.old_doc_path}")
        if not Path(pair.new_doc_path).exists():
            errors.append(f"missing_new_doc_path:{pair.new_doc_path}")
    overlap = old_ids.intersection(new_ids)
    if overlap:
        errors.append(f"old_new_doc_id_overlap:{sorted(overlap)}")
    return {"pair_count": len(pairs), "errors": errors}


def write_pair_manifest(pairs: Sequence[DocumentPairSpec], path: str | Path) -> dict[str, Any]:
    manifest = {"pair_count": len(pairs), "pairs": [pair.to_json() for pair in pairs]}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_pair_manifest(path: str | Path) -> list[DocumentPairSpec]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        DocumentPairSpec(
            pair_id=str(row["pair_id"]),
            topic=str(row["topic"]),
            old_doc_path=Path(row["old_doc_path"]),
            old_doc_id=str(row["old_doc_id"]),
            new_doc_path=Path(row["new_doc_path"]),
            new_doc_id=str(row["new_doc_id"]),
            old_role=str(row.get("old_role", "old_corpus")),
            new_role=str(row.get("new_role", "new_query_source")),
            old_document_type=str(row.get("old_document_type", "UNKNOWN")),
            new_document_type=str(row.get("new_document_type", "UNKNOWN")),
            notes=str(row.get("notes", "")),
        )
        for row in payload.get("pairs", [])
    ]


def build_split_corpora(
    pairs: Sequence[DocumentPairSpec],
    output_dir: str | Path,
    *,
    page_loader: Callable[[Path], list[dict[str, Any]]] | None = None,
    max_pages_per_doc: int | None = None,
    expected_pair_count: int | None = None,
) -> dict[str, Any]:
    if expected_pair_count is not None and len(pairs) != expected_pair_count:
        raise ValueError(f"expected_pair_count:{expected_pair_count}:actual:{len(pairs)}")
    load_pages = page_loader or (lambda path: extract_pdf_pages_with_pymupdf(str(path)))
    target = Path(output_dir)
    old_records: list[dict[str, Any]] = []
    new_records: list[dict[str, Any]] = []
    old_documents: list[dict[str, Any]] = []
    new_documents: list[dict[str, Any]] = []

    for pair in pairs:
        old_pages = load_pages(Path(pair.old_doc_path))
        new_pages = load_pages(Path(pair.new_doc_path))
        if max_pages_per_doc is not None:
            old_pages = old_pages[:max_pages_per_doc]
            new_pages = new_pages[:max_pages_per_doc]
        old_chunks = chunk_pages_with_hierarchy(
            old_pages,
            document_id=pair.old_doc_id,
            version_id="old",
            document_type=pair.old_document_type,
        )
        new_chunks = chunk_pages_with_hierarchy(
            new_pages,
            document_id=pair.new_doc_id,
            version_id="new",
            document_type=pair.new_document_type,
        )
        old_records.extend(_query_side_chunk_records(old_chunks, pair=pair, role="old_corpus"))
        new_records.extend(_query_side_chunk_records(new_chunks, pair=pair, role="new_query_source"))
        old_documents.append(_document_manifest_row(pair, role="old_corpus"))
        new_documents.append(_document_manifest_row(pair, role="new_query_source"))

    old_validation = validate_query_side_chunks(old_records, allowed_role="old_corpus")
    new_validation = validate_query_side_chunks(new_records, allowed_role="new_query_source")
    if old_validation["errors"] or new_validation["errors"]:
        raise ValueError(f"Invalid split corpus: old={old_validation['errors']} new={new_validation['errors']}")

    old_dir = target / "old_corpus"
    new_dir = target / "new_query_source"
    _write_jsonl(old_dir / "chunks.jsonl", old_records)
    _write_jsonl(new_dir / "chunks.jsonl", new_records)
    _write_jsonl(old_dir / "documents.jsonl", old_documents)
    _write_jsonl(new_dir / "documents.jsonl", new_documents)
    _write_jsonl(old_dir / "sections.jsonl", _section_rows_from_chunks(old_records))
    _write_jsonl(new_dir / "sections.jsonl", _section_rows_from_chunks(new_records))
    manifest = {
        "pair_count": len(pairs),
        "old_chunk_count": len(old_records),
        "new_chunk_count": len(new_records),
        "old_document_count": len(old_documents),
        "new_document_count": len(new_documents),
    }
    (target / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def validate_query_side_chunks(records: Sequence[dict[str, Any]], *, allowed_role: str) -> dict[str, Any]:
    errors: list[str] = []
    seen: set[str] = set()
    documents: set[str] = set()
    sections: set[str] = set()
    for record in records:
        chunk_id = str(record.get("chunk_id", ""))
        document_id = str(record.get("document_id", ""))
        metadata = record.get("metadata", {}) or {}
        role = str(metadata.get("corpus_role", ""))
        if chunk_id in seen:
            errors.append(f"duplicate_chunk_id:{chunk_id}")
        seen.add(chunk_id)
        if role != allowed_role:
            errors.append(f"invalid_corpus_role:{chunk_id}:{role}")
        if allowed_role == "old_corpus" and document_id.startswith("new_"):
            errors.append(f"new_doc_in_old_corpus:{document_id}")
        if allowed_role == "new_query_source" and document_id.startswith("old_"):
            errors.append(f"old_doc_in_new_query_source:{document_id}")
        if not record.get("text"):
            errors.append(f"empty_text:{chunk_id}")
        if not metadata.get("section_id"):
            errors.append(f"missing_section_id:{chunk_id}")
        documents.add(document_id)
        sections.add(str(metadata.get("section_id", "")))
    return {"errors": errors, "chunk_count": len(records), "document_count": len(documents), "section_count": len(sections)}


def build_normative_queries_from_chunks(
    chunks: Sequence[dict[str, Any]],
    *,
    hyde_mode: str = "deterministic",
    llm_call: Callable[[str], str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    for record in chunks:
        text = str(record.get("text", ""))
        matched = detect_deontic_indicators(text)
        if not matched:
            continue
        base_query_id = make_base_query_id(str(record["chunk_id"]))
        deontic_class = classify_deontic_text(text)
        if deontic_class == "NON_APPLICABLE":
            continue
        candidate = {
            "base_query_id": base_query_id,
            "new_doc_id": str(record.get("document_id", "")),
            "new_chunk_id": str(record.get("chunk_id", "")),
            "new_chunk_text": text,
            "matched_indicators": matched,
            "candidate_reason": "deontic_indicator",
            "deontic_class": deontic_class,
        }
        candidates.append(candidate)
        literal = build_literal_query(text)
        queries.append(
            {
                **candidate,
                "query_id": f"{base_query_id}::Q1_LITERAL",
                "query_variant": "Q1_LITERAL",
                "query_type": "normative_literal",
                "query_text": literal,
            }
        )
        hyde_text = generate_hyde_prior_obligation(text, mode=hyde_mode, llm_call=llm_call)
        queries.append(
            {
                **candidate,
                "query_id": f"{base_query_id}::Q2_HYDE_PRIOR",
                "query_variant": "Q2_HYDE_PRIOR",
                "query_type": "hyde_prior_obligation",
                "query_text": hyde_text,
            }
        )
    return candidates, queries


def build_llm_normative_queries_from_chunks(
    chunks: Sequence[dict[str, Any]],
    *,
    llm_call: Callable[[str], str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build intended-design Q1/Q2 queries with LLM deontic filtering and LLM HyDE.

    This is deliberately separate from ``build_normative_queries_from_chunks`` so
    the production intended pipeline cannot silently fall back to the old
    deterministic HyDE wrapper. Candidate detection remains keyword-based, but
    candidate acceptance, deontic class, literal query wording, and HyDE prior
    obligation text come from the LLM.
    """
    candidates: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    for record in chunks:
        decision = build_llm_normative_query_decision(record, llm_call=llm_call)
        if decision.get("status") != "accepted":
            continue
        candidates.append(dict(decision["candidate"]))
        queries.extend(dict(query) for query in decision["queries"])
    return candidates, queries


def build_llm_normative_query_decision(
    record: dict[str, Any],
    *,
    llm_call: Callable[[str], str],
) -> dict[str, Any]:
    text = str(record.get("text", ""))
    matched = detect_deontic_indicators(text)
    chunk_id = str(record.get("chunk_id", ""))
    base_query_id = make_base_query_id(chunk_id)
    if not matched:
        return {
            "new_chunk_id": chunk_id,
            "base_query_id": base_query_id,
            "status": "skipped_no_deontic_indicator",
            "candidate": None,
            "queries": [],
        }
    prompt = build_llm_normative_query_prompt(record, matched_indicators=matched)
    payload = call_llm_json_object(
        prompt,
        llm_call=llm_call,
        context_id=chunk_id,
        expected_fields=("is_normative", "deontic_class", "literal_query", "hyde_prior_obligation", "rationale"),
    )
    is_normative = bool(payload.get("is_normative"))
    deontic_class = str(payload.get("deontic_class", "")).strip().upper() or "NON_APPLICABLE"
    if not is_normative or deontic_class == "NON_APPLICABLE":
        return {
            "new_chunk_id": chunk_id,
            "base_query_id": base_query_id,
            "status": "rejected_non_normative",
            "matched_indicators": matched,
            "llm_payload": payload,
            "candidate": None,
            "queries": [],
        }
    literal_query = str(payload.get("literal_query", "")).strip()
    hyde_prior = str(payload.get("hyde_prior_obligation", "")).strip()
    if not literal_query:
        raise ValueError(f"LLM query response missing literal_query for {record.get('chunk_id')}")
    if not hyde_prior:
        raise ValueError(f"LLM query response missing hyde_prior_obligation for {record.get('chunk_id')}")
    candidate = {
        "base_query_id": base_query_id,
        "new_doc_id": str(record.get("document_id", "")),
        "new_chunk_id": chunk_id,
        "new_chunk_text": text,
        "matched_indicators": matched,
        "candidate_reason": "deontic_indicator_llm_filtered",
        "deontic_class": deontic_class,
        "llm_rationale": str(payload.get("rationale", "")).strip(),
    }
    queries = [
        {
            **candidate,
            "query_id": f"{base_query_id}::Q1_LITERAL",
            "query_variant": "Q1_LITERAL",
            "query_type": "llm_filtered_normative_literal",
            "query_text": literal_query,
        },
        {
            **candidate,
            "query_id": f"{base_query_id}::Q2_HYDE_PRIOR",
            "query_variant": "Q2_HYDE_PRIOR",
            "query_type": "llm_hyde_prior_obligation",
            "query_text": hyde_prior,
        },
    ]
    return {
        "new_chunk_id": chunk_id,
        "base_query_id": base_query_id,
        "status": "accepted",
        "matched_indicators": matched,
        "llm_payload": payload,
        "candidate": candidate,
        "queries": queries,
    }


def llm_query_decision_fingerprint(record: dict[str, Any], *, model: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"query_side_v4_llm_query_decision_v1")
    hasher.update(str(model).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(record.get("chunk_id", "")).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(record.get("document_id", "")).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(hashlib.sha256(str(record.get("text", "")).encode("utf-8")).hexdigest().encode("ascii"))
    return hasher.hexdigest()


def build_llm_normative_query_prompt(record: dict[str, Any], *, matched_indicators: Sequence[str]) -> str:
    metadata = record.get("metadata", {}) or {}
    return f"""
You are a senior European banking regulatory compliance expert.

Task:
1. Decide whether the chunk contains normative content relevant for regulatory change comparison:
   obligation, prohibition, recommendation, permission, or supervisory expectation.
2. If normative, write Q1 as a concise literal retrieval query preserving the chunk's regulatory wording.
3. If normative, write Q2 as a HyDE-style hypothetical prior comparable obligation-bearing passage
   that could appear in an older ECB/EBA/SSM instrument. It must target old-version comparable evidence:
   prior obligation, scope, condition, exception, legal basis, or supervisory expectation.

Do NOT extract a structured obligation frame. Do NOT invent document names, article numbers, dates,
or legal citations that are not in the chunk. Return only strict JSON with exactly these fields:
is_normative, deontic_class, literal_query, hyde_prior_obligation, rationale.

Allowed deontic_class values:
OBLIGATION, PROHIBITION, RECOMMENDATION, PERMISSION, SUPERVISORY_EXPECTATION, NON_APPLICABLE.

Matched deontic indicators: {json.dumps(list(matched_indicators), ensure_ascii=False)}
Chunk metadata: {json.dumps(metadata, ensure_ascii=False)}
Chunk id: {record.get("chunk_id", "")}

Chunk text:
{record.get("text", "")}
""".strip()


def parse_llm_json_object(text: str) -> dict[str, Any]:
    stripped = str(text).strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(stripped[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("LLM response must be a JSON object")
    return payload


def call_llm_json_object(
    prompt: str,
    *,
    llm_call: Callable[[str], str],
    context_id: str,
    expected_fields: Sequence[str] = (),
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Call an LLM for strict JSON, retrying malformed responses with diagnostics.

    Regulatory retrieval artifacts use LLM outputs as index/query source data. A
    malformed response should not be silently repaired into potentially wrong
    content, but it also should not abort the whole run on the first bad JSON.
    This helper asks the model to re-emit the same payload as valid JSON, with a
    bounded retry count and a context-rich final error.
    """
    current_prompt = prompt
    last_response = ""
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        last_response = str(llm_call(current_prompt))
        try:
            payload = parse_llm_json_object(last_response)
            missing = [field for field in expected_fields if field not in payload]
            if missing:
                raise ValueError(f"missing required JSON fields: {', '.join(missing)}")
            return payload
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            if attempt >= max_attempts:
                break
            current_prompt = build_json_retry_prompt(
                original_prompt=prompt,
                invalid_response=last_response,
                error=exc,
                expected_fields=expected_fields,
            )
    excerpt = _compact_text(last_response, limit=700)
    raise ValueError(
        f"LLM JSON response remained invalid for {context_id} after {max_attempts} attempts: "
        f"{last_error}. Last response excerpt: {excerpt}"
    )


def build_json_retry_prompt(
    *,
    original_prompt: str,
    invalid_response: str,
    error: Exception,
    expected_fields: Sequence[str] = (),
) -> str:
    fields = ", ".join(expected_fields) if expected_fields else "the fields requested in the original task"
    return f"""
Your previous response was invalid JSON and could not be parsed.

JSON parser error:
{type(error).__name__}: {error}

Required JSON object fields:
{fields}

Invalid response to repair:
{_compact_text(invalid_response, limit=4000)}

Return the same answer again as one valid JSON object only.
Rules:
- no markdown fences
- no explanation outside JSON
- double-quote all JSON keys and string values
- escape quotation marks inside string values
- do not omit required fields

Original task:
{original_prompt}
""".strip()


def detect_deontic_indicators(text: str) -> list[str]:
    lower = text.lower()
    return [pattern for pattern in DEONTIC_PATTERNS if re.search(rf"\b{re.escape(pattern)}\b", lower)]


def classify_deontic_text(text: str) -> str:
    lower = text.lower()
    if any(pattern in lower for pattern in ("shall not", "must not", "prohibited", "should not")):
        return "PROHIBITION"
    if any(pattern in lower for pattern in ("may", "permitted")):
        return "PERMISSION"
    if "should" in lower or "expected to" in lower:
        return "RECOMMENDATION"
    if any(pattern in lower for pattern in ("shall", "must", "required to")):
        return "OBLIGATION"
    return "NON_APPLICABLE"


def build_literal_query(text: str) -> str:
    compact = _compact_text(text, limit=700)
    return compact


def generate_hyde_prior_obligation(
    text: str,
    *,
    mode: str = "deterministic",
    llm_call: Callable[[str], str] | None = None,
) -> str:
    if mode == "llm":
        if llm_call is None:
            raise ValueError("llm_call is required when hyde_mode='llm'.")
        prompt = (
            "Given this newly released ECB/EBA normative chunk, write a hypothetical prior obligation-bearing "
            "passage that could appear in an older comparable regulatory or supervisory instrument. Keep it "
            "factual, concise, and focused on comparable obligation, scope, condition, exception, or supervisory "
            "expectation. Do not invent document names or article numbers unless present in the input.\n\n"
            f"New normative chunk:\n{text}"
        )
        response = llm_call(prompt).strip()
        if not response:
            raise ValueError("LLM HyDE response was empty")
        return response
    return f"Hypothetical prior comparable obligation: {_compact_text(text, limit=650)}"


def make_base_query_id(new_chunk_id: str) -> str:
    return f"base::{_slugify(new_chunk_id)}"


def build_q3_fused_rankings(
    q1_rankings: dict[str, list[dict[str, Any]]],
    q2_rankings: dict[str, list[dict[str, Any]]],
    *,
    systems: Sequence[str] = SYSTEMS_A1_A4,
    rrf_k: int = 60,
    top_k: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    fused_by_system: dict[str, list[dict[str, Any]]] = {}
    for system in systems:
        q1_by_base = {_base_query_id_for_ranking(record): record for record in q1_rankings.get(system, [])}
        q2_by_base = {_base_query_id_for_ranking(record): record for record in q2_rankings.get(system, [])}
        records: list[dict[str, Any]] = []
        for base_query_id in sorted(set(q1_by_base).intersection(q2_by_base)):
            q1_record = q1_by_base[base_query_id]
            q2_record = q2_by_base[base_query_id]
            fused_hits = reciprocal_rank_fusion(
                [q1_record.get("hits", []), q2_record.get("hits", [])],
                k=rrf_k,
                limit=top_k,
            )
            ranked_hits = [dict(hit, rank=rank, score=float(hit.get("rrf_score", hit.get("score", 0.0)))) for rank, hit in enumerate(fused_hits, start=1)]
            records.append(
                {
                    "query_id": f"{base_query_id}::Q3_LITERAL_HYDE_FUSED",
                    "base_query_id": base_query_id,
                    "query_variant": "Q3_LITERAL_HYDE_FUSED",
                    "new_doc_id": str(q1_record.get("new_doc_id", q2_record.get("new_doc_id", ""))),
                    "new_chunk_id": str(q1_record.get("new_chunk_id", q2_record.get("new_chunk_id", ""))),
                    "query_text": "RRF fusion of literal normative query and HyDE prior obligation query.",
                    "query_type": "literal_hyde_fused",
                    "system": system,
                    "hits": ranked_hits,
                }
            )
        fused_by_system[system] = records
    return fused_by_system


def build_qrels_pool_rows(
    rankings: Sequence[dict[str, Any]],
    *,
    queries_by_base_id: dict[str, dict[str, Any]],
    old_chunks_by_id: dict[str, dict[str, Any]],
    pool_depth: int | None = None,
) -> list[dict[str, str]]:
    pooled: dict[tuple[str, str], dict[str, Any]] = {}
    for ranking in rankings:
        base_query_id = _base_query_id_for_ranking(ranking)
        query = queries_by_base_id.get(base_query_id, {})
        system = str(ranking.get("system", "UNKNOWN"))
        variant = str(ranking.get("query_variant") or _query_variant_from_id(str(ranking.get("query_id", ""))))
        for rank, hit in enumerate(list(ranking.get("hits", []))[:pool_depth], start=1):
            for old_chunk_id in _candidate_ids_for_hit(hit):
                old_chunk = old_chunks_by_id.get(old_chunk_id)
                if not old_chunk:
                    continue
                key = (base_query_id, old_chunk_id)
                row = pooled.setdefault(
                    key,
                    {
                        "base_query_id": base_query_id,
                "query_id": base_query_id,
                "query_variant": "BASE_NEW_NORMATIVE_CHUNK",
                        "new_doc_id": str(query.get("new_doc_id", "")),
                        "new_chunk_id": str(query.get("new_chunk_id", "")),
                        "new_chunk_text": str(query.get("new_chunk_text", "")),
                "query_text": str(query.get("query_text") or query.get("new_chunk_text") or ranking.get("query_text", "")),
                        "old_doc_id": str(old_chunk.get("document_id", "")),
                        "old_chunk_id": old_chunk_id,
                        "old_chunk_text": str(old_chunk.get("text", "")),
                        "retrieval_sources": set(),
                        "pooled_from_systems": set(),
                        "best_rank": rank,
                    },
                )
                row["retrieval_sources"].add(f"{variant}:{system}")
                row["pooled_from_systems"].add(system)
                row["best_rank"] = min(int(row["best_rank"]), rank)
    rows: list[dict[str, str]] = []
    for row in sorted(pooled.values(), key=lambda item: (item["base_query_id"], int(item["best_rank"]), item["old_chunk_id"])):
        old_text = str(row["old_chunk_text"]).lower()
        evidence_role = "condition" if any(marker in old_text for marker in ("where", "unless", "except", "condition", "threshold", "subject to")) else ""
        rows.append(
            {
                "base_query_id": str(row["base_query_id"]),
                "query_id": str(row["query_id"]),
                "query_variant": str(row["query_variant"]),
                "new_doc_id": str(row["new_doc_id"]),
                "new_chunk_id": str(row["new_chunk_id"]),
                "new_chunk_text": str(row["new_chunk_text"]),
                "query_text": str(row["query_text"]),
                "old_doc_id": str(row["old_doc_id"]),
                "old_chunk_id": str(row["old_chunk_id"]),
                "old_chunk_text": str(row["old_chunk_text"]),
                "retrieval_sources": "|".join(sorted(row["retrieval_sources"])),
                "pooled_from_systems": "|".join(sorted(row["pooled_from_systems"])),
                "grade": "",
                "evidence_role": evidence_role,
                "change_relation": "",
                "annotator": "",
                "notes": "",
            }
        )
    return rows


def query_side_qrels_rows_to_csv(rows: Sequence[dict[str, Any]]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=QRELS_FIELDS)
    writer.writeheader()
    for row in rows:
        writer.writerow({field: str(row.get(field, "")) for field in QRELS_FIELDS})
    return output.getvalue()


def load_query_side_qrels_csv(path: str | Path) -> dict[str, dict[str, int]]:
    ensure_large_csv_field_limit()
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            base_query_id = str(row.get("base_query_id", "")).strip()
            old_chunk_id = str(row.get("old_chunk_id", "")).strip()
            grade_text = str(row.get("grade", "")).strip()
            if not base_query_id or not old_chunk_id or grade_text == "":
                continue
            qrels[base_query_id][old_chunk_id] = int(grade_text)
    return dict(qrels)


def ensure_large_csv_field_limit() -> None:
    global _CSV_FIELD_LIMIT_SET
    if _CSV_FIELD_LIMIT_SET:
        return
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            _CSV_FIELD_LIMIT_SET = True
            return
        except OverflowError:
            limit //= 10


def validate_query_side_qrels_rows(
    rows: Sequence[dict[str, Any]],
    *,
    queries_by_base_id: dict[str, dict[str, Any]] | None = None,
    old_chunks_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    seen_base_to_new_chunk: dict[str, str] = {}
    for index, row in enumerate(rows, start=2):
        grade = str(row.get("grade", "")).strip()
        base_query_id = str(row.get("base_query_id", "")).strip()
        old_chunk_id = str(row.get("old_chunk_id", "")).strip()
        new_chunk_id = str(row.get("new_chunk_id", "")).strip()
        if grade not in {"0", "1", "2", "3"}:
            errors.append(f"row_{index}:invalid_grade:{grade}")
        if not str(row.get("annotator", "")).strip():
            errors.append(f"row_{index}:missing_annotator")
        if grade in {"2", "3"} and not str(row.get("evidence_role", "")).strip():
            errors.append(f"row_{index}:missing_evidence_role")
        if not base_query_id:
            errors.append(f"row_{index}:missing_base_query_id")
        if not old_chunk_id:
            errors.append(f"row_{index}:missing_old_chunk_id")
        if base_query_id and new_chunk_id:
            previous_new_chunk_id = seen_base_to_new_chunk.setdefault(base_query_id, new_chunk_id)
            if previous_new_chunk_id != new_chunk_id:
                errors.append(f"row_{index}:base_query_maps_to_multiple_new_chunks:{base_query_id}")
        if queries_by_base_id is not None and base_query_id:
            query = queries_by_base_id.get(base_query_id)
            if query is None:
                errors.append(f"row_{index}:base_query_not_in_queries:{base_query_id}")
            else:
                if new_chunk_id and str(query.get("new_chunk_id", "")) != new_chunk_id:
                    errors.append(f"row_{index}:new_chunk_mismatch:{base_query_id}")
                new_doc_id = str(row.get("new_doc_id", "")).strip()
                if new_doc_id and str(query.get("new_doc_id", "")) != new_doc_id:
                    errors.append(f"row_{index}:new_doc_mismatch:{base_query_id}")
        if old_chunks_by_id is not None and old_chunk_id:
            old_chunk = old_chunks_by_id.get(old_chunk_id)
            if old_chunk is None:
                errors.append(f"row_{index}:old_chunk_not_in_old_corpus:{old_chunk_id}")
            else:
                role = str((old_chunk.get("metadata", {}) or {}).get("corpus_role", ""))
                if role and role != "old_corpus":
                    errors.append(f"row_{index}:old_chunk_wrong_role:{old_chunk_id}:{role}")
                old_doc_id = str(row.get("old_doc_id", "")).strip()
                if old_doc_id and str(old_chunk.get("document_id", "")) != old_doc_id:
                    errors.append(f"row_{index}:old_doc_mismatch:{old_chunk_id}")
    return {"row_count": len(rows), "errors": errors}


def evaluate_query_side_rankings(
    rankings: Sequence[dict[str, Any]],
    qrels: dict[str, dict[str, int]],
    *,
    ks: Sequence[int],
    relevance_threshold: int = 2,
    include_unjudged: bool = False,
) -> dict[str, Any]:
    unique_ks = sorted({int(k) for k in ks})
    by_k: dict[str, Any] = {}
    for k in unique_ks:
        per_query: list[dict[str, Any]] = []
        for ranking in rankings:
            base_query_id = _base_query_id_for_ranking(ranking)
            if not include_unjudged and base_query_id not in qrels:
                continue
            query_qrels = {
                chunk_id: grade
                for chunk_id, grade in qrels.get(base_query_id, {}).items()
                if int(grade) >= relevance_threshold
            }
            metrics = _ranking_metrics_at_k(ranking.get("hits", []), query_qrels, k=k)
            per_query.append(
                {
                    "base_query_id": base_query_id,
                    "query_id": str(ranking.get("query_id", "")),
                    "query_variant": str(ranking.get("query_variant") or _query_variant_from_id(str(ranking.get("query_id", "")))),
                    "system": str(ranking.get("system", "UNKNOWN")),
                    "k": k,
                    **metrics,
                }
            )
        by_k[str(k)] = {
            "per_query": per_query,
            "macro_by_variant_system": _macro_by_variant_system(per_query, k),
        }
    return {"ks": unique_ks, "relevance_threshold": relevance_threshold, "by_k": by_k}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, records: Sequence[dict[str, Any]]) -> None:
    _write_jsonl(Path(path), records)


def _query_side_chunk_records(chunks: Sequence[Any], *, pair: DocumentPairSpec, role: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for chunk in chunks:
        metadata = dict(chunk.metadata or {})
        original_chunk_id = str(chunk.chunk_id)
        chunk_hash = _short_hash(chunk.text)
        document_id = pair.old_doc_id if role == "old_corpus" else pair.new_doc_id
        role_chunk_id = f"{role}::{document_id}::chunk::{int(metadata.get('chunk_index', len(records) + 1)):06d}::{chunk_hash}"
        section_path = metadata.get("section_path") or ["Document Body"]
        section_slug = "/".join(_slugify(str(part)) for part in section_path if str(part).strip()) or "unsectioned"
        section_id = f"{document_id}::section::{section_slug}"
        metadata.update(
            {
                "corpus_role": role,
                "pair_id": pair.pair_id,
                "topic": pair.topic,
                "original_chunk_id": original_chunk_id,
                "document_id": document_id,
                "section_id": section_id,
                "section_path": section_path,
                "heading_path": section_path,
                "parent_section_id": section_id,
                "page_start": metadata.get("page_start"),
                "page_end": metadata.get("page_end"),
                "token_count": _estimated_tokens(str(chunk.text)),
            }
        )
        records.append(
            {
                "chunk_id": role_chunk_id,
                "document_id": document_id,
                "text": str(chunk.text),
                "metadata": metadata,
            }
        )
    return records


def _document_manifest_row(pair: DocumentPairSpec, *, role: str) -> dict[str, Any]:
    if role == "old_corpus":
        return {
            "document_id": pair.old_doc_id,
            "document_path": str(pair.old_doc_path),
            "document_type": pair.old_document_type,
            "corpus_role": role,
            "pair_id": pair.pair_id,
            "topic": pair.topic,
        }
    return {
        "document_id": pair.new_doc_id,
        "document_path": str(pair.new_doc_path),
        "document_type": pair.new_document_type,
        "corpus_role": role,
        "pair_id": pair.pair_id,
        "topic": pair.topic,
    }


def _section_rows_from_chunks(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    sections: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        metadata = chunk.get("metadata", {}) or {}
        section_id = str(metadata.get("section_id", ""))
        row = sections.setdefault(
            section_id,
            {
                "section_id": section_id,
                "document_id": str(chunk.get("document_id", "")),
                "heading_path": metadata.get("heading_path", metadata.get("section_path", [])),
                "chunk_ids": [],
            },
        )
        row["chunk_ids"].append(str(chunk.get("chunk_id", "")))
    return list(sections.values())


def _base_query_id_for_ranking(ranking: dict[str, Any]) -> str:
    if ranking.get("base_query_id"):
        return str(ranking["base_query_id"])
    query_id = str(ranking.get("query_id", ""))
    return query_id.split("::Q", 1)[0]


def _query_variant_from_id(query_id: str) -> str:
    for variant in QUERY_VARIANTS:
        if query_id.endswith(f"::{variant}"):
            return variant
    return ""


def _candidate_ids_for_hit(hit: dict[str, Any]) -> list[str]:
    bundle_ids = hit.get("bundle_chunk_ids")
    if isinstance(bundle_ids, list) and bundle_ids:
        return [str(item) for item in bundle_ids]
    return [str(hit.get("chunk_id", ""))]


def _ranking_metrics_at_k(hits: Sequence[dict[str, Any]], qrels: dict[str, int], *, k: int) -> dict[str, Any]:
    top_hits = list(hits[:k])
    relevant_ids = set(qrels)
    retrieved_relevant_ids: set[str] = set()
    relevant_hit_count = 0
    first_relevant_rank: int | None = None
    precision_sum = 0.0
    grades: list[int] = []
    seen_candidate_ids: set[str] = set()
    for rank, hit in enumerate(top_hits, start=1):
        candidate_ids = _candidate_ids_for_hit(hit)
        seen_candidate_ids.update(candidate_ids)
        new_relevant = [candidate_id for candidate_id in candidate_ids if candidate_id in relevant_ids and candidate_id not in retrieved_relevant_ids]
        grades.append(max((qrels[candidate_id] for candidate_id in new_relevant), default=0))
        if new_relevant:
            relevant_hit_count += 1
            retrieved_relevant_ids.update(new_relevant)
            if first_relevant_rank is None:
                first_relevant_rank = rank
            precision_sum += len(new_relevant) * (len(retrieved_relevant_ids) / len(seen_candidate_ids))
    ideal_grades = sorted(qrels.values(), reverse=True)[:k]
    retrieved_relevant_count = len(retrieved_relevant_ids)
    token_count = sum(_estimated_tokens(str(hit.get("bundle_text", hit.get("text", "")))) for hit in top_hits)
    return {
        "precision_at_k": relevant_hit_count / k if k else 0.0,
        "recall_at_k": retrieved_relevant_count / len(relevant_ids) if relevant_ids else 0.0,
        "ndcg_at_k": _dcg(grades) / _dcg(ideal_grades) if ideal_grades else 0.0,
        "mrr": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        "map_at_k": precision_sum / len(relevant_ids) if relevant_ids else 0.0,
        "context_precision_at_k": precision_sum / retrieved_relevant_count if retrieved_relevant_count else 0.0,
        "context_recall_at_k": retrieved_relevant_count / len(relevant_ids) if relevant_ids else 0.0,
        "context_token_count_at_k": token_count,
        "token_cost_per_relevant_chunk": token_count / retrieved_relevant_count if retrieved_relevant_count else None,
        "retrieved_relevant_count_at_k": retrieved_relevant_count,
    }


def _macro_by_variant_system(per_query: Sequence[dict[str, Any]], k: int) -> dict[str, dict[str, dict[str, float]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in per_query:
        grouped[str(row["query_variant"])][str(row["system"])].append(row)
    metrics = ["precision_at_k", "recall_at_k", "ndcg_at_k", "mrr", "map_at_k", "context_precision_at_k", "context_recall_at_k"]
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for variant, by_system in grouped.items():
        summary[variant] = {}
        for system, rows in by_system.items():
            renamed = {}
            for metric in metrics:
                target_name = metric.replace("_at_k", f"_at_{k}") if metric.endswith("_at_k") else f"{metric}_at_{k}" if metric == "mrr" else metric
                renamed[target_name] = sum(float(row[metric]) for row in rows) / len(rows) if rows else 0.0
            finite_token_costs = [
                float(row["token_cost_per_relevant_chunk"])
                for row in rows
                if row.get("token_cost_per_relevant_chunk") is not None
                and math.isfinite(float(row["token_cost_per_relevant_chunk"]))
            ]
            renamed["token_cost_per_relevant_chunk"] = sum(finite_token_costs) / len(finite_token_costs) if finite_token_costs else 0.0
            renamed["evaluated_query_count"] = float(len(rows))
            summary[variant][system] = renamed
    return summary


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")


def _compact_text(text: str, *, limit: int) -> str:
    compact = " ".join(str(text).split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") or "item"


def _short_hash(value: str) -> str:
    import hashlib

    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:10]


def _estimated_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(str(text)) // 4)


def _dcg(grades: Sequence[int]) -> float:
    return sum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(grades))
