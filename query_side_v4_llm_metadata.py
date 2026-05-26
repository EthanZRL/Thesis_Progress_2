from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Callable, Sequence

from hierarchical_indexing import HierarchicalIndexes, build_hierarchical_indexes
from query_side_v4 import call_llm_json_object
from rag_retrieval_experiments import ChunkRecord


def build_llm_metadata_summaries(
    chunks: Sequence[ChunkRecord],
    *,
    output_dir: str | Path,
    llm_call: Callable[[str], str],
    model: str,
    force: bool = False,
) -> dict[str, Any]:
    """Build LLM section/document summaries for hierarchical metadata retrieval.

    The intended retrieval design does not prepend long summaries into every
    chunk. It stores summaries as separate document/section metadata indexes.
    Sections are summarized first; document summaries are then generated from
    the section summaries so long regulatory documents are represented more
    evenly than by front-matter-only snippets.
    """
    indexes = build_hierarchical_indexes(chunks)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    section_path = target / "section_summaries.jsonl"
    document_path = target / "document_summaries.jsonl"

    existing_sections = {} if force else _load_by_id(section_path, "section_id")
    existing_documents = {} if force else _load_by_id(document_path, "document_id")

    section_rows: list[dict[str, Any]] = []
    section_by_id = {row["section_id"]: row for row in section_rows}
    for section in indexes.sections:
        fingerprint = _section_fingerprint(section, indexes, model=model)
        existing = existing_sections.get(section.section_id)
        if existing and existing.get("fingerprint") == fingerprint:
            row = dict(existing)
            section_rows.append(row)
            section_by_id[section.section_id] = row
            continue
        prompt = build_section_summary_prompt(section, indexes)
        payload = call_llm_json_object(
            prompt,
            llm_call=llm_call,
            context_id=section.section_id,
            expected_fields=("summary_text",),
        )
        summary_text = _required_summary_text(payload, item_id=section.section_id)
        row = {
            "section_id": section.section_id,
            "document_id": section.document_id,
            "heading_path": section.heading_path,
            "summary_text": summary_text,
            "source": "llm",
            "model": model,
            "fingerprint": fingerprint,
        }
        section_rows.append(row)
        section_by_id[section.section_id] = row
        _write_jsonl(section_path, section_rows)

    document_rows: list[dict[str, Any]] = []
    document_by_id = {row["document_id"]: row for row in document_rows}
    for document in indexes.documents:
        doc_section_rows = [row for row in section_rows if row["document_id"] == document.document_id]
        fingerprint = _document_fingerprint(document, doc_section_rows, model=model)
        existing = existing_documents.get(document.document_id)
        if existing and existing.get("fingerprint") == fingerprint:
            row = dict(existing)
            document_rows.append(row)
            document_by_id[document.document_id] = row
            continue
        prompt = build_document_summary_prompt(document, doc_section_rows)
        payload = call_llm_json_object(
            prompt,
            llm_call=llm_call,
            context_id=document.document_id,
            expected_fields=("summary_text",),
        )
        summary_text = _required_summary_text(payload, item_id=document.document_id)
        row = {
            "document_id": document.document_id,
            "document_type": document.document_type,
            "issuer": document.issuer,
            "publication_date": document.publication_date,
            "title": document.title,
            "summary_text": summary_text,
            "source": "llm",
            "model": model,
            "fingerprint": fingerprint,
        }
        document_rows.append(row)
        document_by_id[document.document_id] = row
        _write_jsonl(document_path, document_rows)

    return {
        "output_dir": str(target),
        "document_summaries": str(document_path),
        "section_summaries": str(section_path),
        "document_summary_count": len(document_rows),
        "section_summary_count": len(section_rows),
    }


def load_llm_summary_overrides(path: str | Path) -> tuple[dict[str, str], dict[str, str]]:
    root = Path(path)
    document_rows = _load_by_id(root / "document_summaries.jsonl", "document_id")
    section_rows = _load_by_id(root / "section_summaries.jsonl", "section_id")
    return (
        {item_id: str(row.get("summary_text", "")) for item_id, row in document_rows.items()},
        {item_id: str(row.get("summary_text", "")) for item_id, row in section_rows.items()},
    )


def build_section_summary_prompt(section, indexes: HierarchicalIndexes) -> str:
    by_id = {chunk.chunk_id: chunk for chunk in indexes.chunks}
    section_chunks = [by_id[chunk_id] for chunk_id in section.chunk_ids if chunk_id in by_id]
    evidence = _representative_chunk_text(section_chunks, max_chars=18000)
    return f"""
You are preparing metadata for regulatory retrieval over ECB/EBA/SSM documents.

Summary target: SECTION
Return only strict JSON with one field: summary_text.

Write a concise retrieval-oriented section summary. Preserve legal/regulatory
terms, obligations, scope, conditions, exceptions, risk domains, and supervisory
expectations. Do not add facts that are not supported by the section text.

Document id: {section.document_id}
Section id: {section.section_id}
Heading path: {" > ".join(section.heading_path)}

Section text sample:
{evidence}
""".strip()


def build_document_summary_prompt(document, section_rows: Sequence[dict[str, Any]]) -> str:
    section_summaries = "\n".join(
        f"- {' > '.join(row.get('heading_path', []))}: {row.get('summary_text', '')}"
        for row in section_rows
    )
    section_summaries = _compact_text(section_summaries, limit=24000)
    return f"""
You are preparing document-level metadata for regulatory retrieval over ECB/EBA/SSM documents.

Summary target: DOCUMENT
Return only strict JSON with one field: summary_text.

Write a concise document summary for retrieving comparable prior regulatory
obligations and supervisory expectations. Preserve instrument type, issuer,
main risk domains, legal/supervisory purpose, obligation families, scope,
conditions, exceptions, and cross-document relevance. Do not add unsupported facts.

Document id: {document.document_id}
Document type: {document.document_type}
Issuer: {document.issuer}
Title: {document.title}

Section summaries:
{section_summaries}
""".strip()


def _representative_chunk_text(chunks: Sequence[Any], *, max_chars: int) -> str:
    if not chunks:
        return ""
    if len(chunks) <= 8:
        selected = list(chunks)
    else:
        selected = [*chunks[:3], *chunks[len(chunks) // 2 : len(chunks) // 2 + 2], *chunks[-3:]]
    text = "\n\n".join(f"[{chunk.chunk_id}]\n{chunk.text}" for chunk in selected)
    return _compact_text(text, limit=max_chars)


def _compact_text(text: str, *, limit: int) -> str:
    compact = " ".join(str(text or "").split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _required_summary_text(payload: dict[str, Any], *, item_id: str) -> str:
    summary = str(payload.get("summary_text", "")).strip()
    if not summary:
        raise ValueError(f"LLM summary response missing summary_text for {item_id}")
    return summary


def _load_by_id(path: Path, id_field: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[str(row[id_field])] = row
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _section_fingerprint(section, indexes: HierarchicalIndexes, *, model: str) -> str:
    by_id = {chunk.chunk_id: chunk for chunk in indexes.chunks}
    hasher = hashlib.sha256()
    hasher.update(b"query_side_v4_section_summary_v1")
    hasher.update(str(model).encode("utf-8"))
    hasher.update(str(section.section_id).encode("utf-8"))
    for chunk_id in section.chunk_ids:
        chunk = by_id.get(chunk_id)
        hasher.update(b"\0")
        hasher.update(str(chunk_id).encode("utf-8"))
        if chunk is not None:
            hasher.update(hashlib.sha256(str(chunk.text).encode("utf-8")).hexdigest().encode("ascii"))
    return hasher.hexdigest()


def _document_fingerprint(document, section_rows: Sequence[dict[str, Any]], *, model: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"query_side_v4_document_summary_v1")
    hasher.update(str(model).encode("utf-8"))
    hasher.update(str(document.document_id).encode("utf-8"))
    hasher.update(str(document.document_type).encode("utf-8"))
    hasher.update(str(document.issuer).encode("utf-8"))
    for row in sorted(section_rows, key=lambda item: str(item.get("section_id", ""))):
        hasher.update(b"\0")
        hasher.update(str(row.get("section_id", "")).encode("utf-8"))
        hasher.update(str(row.get("fingerprint", "")).encode("utf-8"))
        hasher.update(hashlib.sha256(str(row.get("summary_text", "")).encode("utf-8")).hexdigest().encode("ascii"))
    return hasher.hexdigest()
