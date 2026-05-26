import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from rag_retrieval_experiments import ChunkRecord


@dataclass(frozen=True)
class DocumentIndexRecord:
    document_id: str
    document_type: str
    issuer: str
    publication_date: str
    title: str
    summary_text: str


@dataclass(frozen=True)
class SectionIndexRecord:
    section_id: str
    document_id: str
    heading_path: list[str]
    section_title: str
    summary_text: str
    chunk_ids: list[str]


@dataclass(frozen=True)
class ChunkIndexRecord:
    chunk_id: str
    document_id: str
    parent_section_id: str
    text: str
    ordinal: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class HierarchicalIndexes:
    documents: list[DocumentIndexRecord]
    sections: list[SectionIndexRecord]
    chunks: list[ChunkIndexRecord]
    section_membership: dict[str, list[str]]


def build_hierarchical_indexes(
    chunks: Sequence[ChunkRecord],
    *,
    document_summaries: dict[str, str] | None = None,
    section_summaries: dict[str, str] | None = None,
) -> HierarchicalIndexes:
    seen_chunk_ids: set[str] = set()
    document_chunks: dict[str, list[ChunkRecord]] = {}
    section_chunks: dict[str, list[ChunkRecord]] = {}
    chunk_records: list[ChunkIndexRecord] = []
    document_summaries = document_summaries or {}
    section_summaries = section_summaries or {}

    sorted_chunks = sorted(chunks, key=_chunk_sort_key)
    for chunk in sorted_chunks:
        if chunk.chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id {chunk.chunk_id!r}; regenerate chunks before indexing.")
        seen_chunk_ids.add(chunk.chunk_id)
        section_path = _section_path(chunk.metadata)
        section_id = make_section_id(chunk.document_id, section_path)
        metadata = dict(chunk.metadata or {})
        metadata["parent_section_id"] = section_id
        metadata["section_path"] = section_path
        ordinal = _chunk_ordinal(chunk)
        document_chunks.setdefault(chunk.document_id, []).append(chunk)
        section_chunks.setdefault(section_id, []).append(chunk)
        chunk_records.append(
            ChunkIndexRecord(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                parent_section_id=section_id,
                text=chunk.text,
                ordinal=ordinal,
                metadata=metadata,
            )
        )

    documents = [
        _build_document_record(document_id, doc_chunks, summary_override=document_summaries.get(document_id, ""))
        for document_id, doc_chunks in sorted(document_chunks.items())
    ]
    sections = [
        _build_section_record(
            section_id,
            section_chunks[section_id],
            summary_override=section_summaries.get(section_id, ""),
        )
        for section_id in sorted(section_chunks, key=lambda item: (section_chunks[item][0].document_id, item))
    ]
    section_membership = {
        section.section_id: [chunk.chunk_id for chunk in sorted(section_chunks[section.section_id], key=_chunk_sort_key)]
        for section in sections
    }
    return HierarchicalIndexes(
        documents=documents,
        sections=sections,
        chunks=chunk_records,
        section_membership=section_membership,
    )


def make_section_id(document_id: str, heading_path: Sequence[str]) -> str:
    slug = "/".join(_slugify(part) for part in heading_path if str(part).strip())
    return f"{document_id}::section::{slug or 'unsectioned'}"


def write_hierarchical_indexes(indexes: HierarchicalIndexes, output_dir: str | Path) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = {
        "document_index": target / "document_index.jsonl",
        "section_index": target / "section_index.jsonl",
        "chunk_index": target / "chunk_index.jsonl",
        "section_membership": target / "section_membership.json",
    }
    _write_jsonl(paths["document_index"], [asdict(record) for record in indexes.documents])
    _write_jsonl(paths["section_index"], [asdict(record) for record in indexes.sections])
    _write_jsonl(paths["chunk_index"], [asdict(record) for record in indexes.chunks])
    paths["section_membership"].write_text(
        json.dumps(indexes.section_membership, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return paths


def load_chunks_from_artifact_dirs_strict(artifact_dirs: Sequence[str | Path]) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    seen: dict[str, Path] = {}
    for artifact_dir in artifact_dirs:
        path = Path(artifact_dir) / "chunks.jsonl"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                chunk_id = str(record["chunk_id"])
                if chunk_id in seen:
                    raise ValueError(f"Duplicate chunk_id {chunk_id!r} in {path}; already seen in {seen[chunk_id]}")
                seen[chunk_id] = path
                metadata = dict(record.get("metadata", {}) or {})
                metadata.setdefault("document_id", record.get("document_id"))
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        document_id=str(record["document_id"]),
                        text=str(record.get("text", "")),
                        metadata=metadata,
                    )
                )
    return chunks


def _build_document_record(document_id: str, chunks: Sequence[ChunkRecord], *, summary_override: str = "") -> DocumentIndexRecord:
    first_metadata = chunks[0].metadata if chunks else {}
    document_type = str(first_metadata.get("document_type", "UNKNOWN"))
    issuer = str(first_metadata.get("issuer") or first_metadata.get("authority") or _infer_issuer(document_id))
    publication_date = str(first_metadata.get("publication_date") or first_metadata.get("date") or "")
    title = str(first_metadata.get("document_title") or first_metadata.get("title") or document_id.replace("_", " "))
    supplied_summary = str(summary_override or first_metadata.get("document_summary") or "").strip()
    summary_text = supplied_summary or _summary_from_chunks([title, document_type, issuer], chunks, max_chunks=12)
    return DocumentIndexRecord(
        document_id=document_id,
        document_type=document_type,
        issuer=issuer,
        publication_date=publication_date,
        title=title,
        summary_text=summary_text,
    )


def _build_section_record(section_id: str, chunks: Sequence[ChunkRecord], *, summary_override: str = "") -> SectionIndexRecord:
    sorted_chunks = sorted(chunks, key=_chunk_sort_key)
    first = sorted_chunks[0]
    heading_path = _section_path(first.metadata)
    section_title = str(first.metadata.get("section_title") or heading_path[-1])
    supplied_summary = str(summary_override or first.metadata.get("section_summary") or "").strip()
    summary_text = supplied_summary or _summary_from_chunks(heading_path, sorted_chunks, max_chunks=5)
    return SectionIndexRecord(
        section_id=section_id,
        document_id=first.document_id,
        heading_path=heading_path,
        section_title=section_title,
        summary_text=summary_text,
        chunk_ids=[chunk.chunk_id for chunk in sorted_chunks],
    )


def _summary_from_chunks(prefix_parts: Sequence[str], chunks: Sequence[ChunkRecord], *, max_chunks: int) -> str:
    prefix = " | ".join(str(part).strip() for part in prefix_parts if str(part).strip())
    snippets = [_compact_text(chunk.text, limit=220) for chunk in chunks[:max_chunks] if str(chunk.text).strip()]
    return " ".join(part for part in [prefix, *snippets] if part).strip()


def _section_path(metadata: dict[str, Any]) -> list[str]:
    raw = metadata.get("section_path") or metadata.get("heading_path") or []
    if isinstance(raw, str):
        parts = [part.strip() for part in re.split(r"[>|/]", raw) if part.strip()]
    else:
        parts = [str(part).strip() for part in raw if str(part).strip()]
    return parts or ["unsectioned"]


def _chunk_ordinal(chunk: ChunkRecord) -> int:
    for key in ("chunk_index", "text_block_index", "paragraph_index"):
        value = chunk.metadata.get(key)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    match = re.search(r"chunk::(\d+)", chunk.chunk_id)
    return int(match.group(1)) if match else 0


def _chunk_sort_key(chunk: ChunkRecord) -> tuple[str, int, str]:
    return (chunk.document_id, _chunk_ordinal(chunk), chunk.chunk_id)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    return slug or "section"


def _infer_issuer(document_id: str) -> str:
    lower = document_id.lower()
    if lower.startswith("eba") or "_eba" in lower:
        return "EBA"
    if lower.startswith("ecb") or "_ecb" in lower:
        return "ECB"
    return "UNKNOWN"


def _compact_text(text: str, *, limit: int) -> str:
    compact = " ".join(str(text).split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
