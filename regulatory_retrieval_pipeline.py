import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class RegulatoryChunk:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class KGNode:
    node_id: str
    label: str
    properties: dict[str, Any]


@dataclass(frozen=True)
class KGEdge:
    source_id: str
    target_id: str
    edge_type: str
    confidence: float = 1.0
    properties: dict[str, Any] | None = None


@dataclass(frozen=True)
class QueryContext:
    query: str
    anchor_ids: list[str]
    filters: dict[str, Any] | None = None


DEFAULT_EDGE_TYPE_WEIGHTS = {
    "SAME_OBLIGATION_EVIDENCE": 1.00,
    "IMPLEMENTS": 0.95,
    "AMENDS": 0.90,
    "SUPERSEDES": 0.90,
    "CROSSREFERENCES": 0.85,
    "HAS": 0.80,
    "APPLIESTO": 0.65,
    "TARGETS": 0.60,
    "CITES": 0.85,
    "VIOLATES": 0.85,
    "SIGNALS_RISK_FOR": 0.75,
    "SAME_RISK_OR_TOPIC": 0.45,
    "CONTAINS": 0.20,
    "SAME_DOCUMENT_TYPE": 0.10,
}


def extract_pdf_pages_with_pymupdf(pdf_path: str) -> list[dict[str, Any]]:
    """Extract page text with PyMuPDF while keeping the dependency optional for tests."""
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for PDF ingestion. Install package 'pymupdf'.") from exc

    pages: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document, start=1):
            pages.append({"page_number": page_index, "text": page.get_text("text")})
    return pages


def chunk_pages_with_hierarchy(
    pages: Sequence[dict[str, Any]],
    *,
    document_id: str,
    version_id: str,
    document_type: str,
) -> list[RegulatoryChunk]:
    chunks: list[RegulatoryChunk] = []
    current_section = "Document Body"
    current_paragraph: str | None = None
    current_lines: list[str] = []
    current_page_start: int | None = None
    current_page_end: int | None = None
    current_block_lines: list[str] = []
    current_block_page_start: int | None = None
    current_block_page_end: int | None = None
    text_block_index = 0
    chunk_index = 0

    def flush() -> None:
        nonlocal current_paragraph, current_lines, current_page_start, current_page_end, chunk_index
        if current_paragraph is None or not current_lines:
            return
        chunk_index += 1
        section_slug = _slugify(current_section)
        chunk_uid = f"{chunk_index:06d}"
        provision_id = f"{document_id}::{version_id}::provision::{chunk_uid}"
        chunk_id = f"{document_id}::{version_id}::chunk::{chunk_uid}"
        chunks.append(
            RegulatoryChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text="\n".join(current_lines).strip(),
                metadata={
                    "document_id": document_id,
                    "version_id": version_id,
                    "document_type": document_type,
                    "chunk_index": chunk_index,
                    "paragraph": current_paragraph,
                    "paragraph_ref": f"p{current_paragraph}",
                    "section_path": [current_section],
                    "parent_chunk_id": f"{document_id}::{version_id}::section::{section_slug}",
                    "ancestor_path": [
                        f"document:{document_id}",
                        f"version:{version_id}",
                        f"section:{current_section}",
                    ],
                    "page_start": current_page_start,
                    "page_end": current_page_end,
                    "provision_ids": [provision_id],
                    "obligation_ids": [],
                    "entity_ids": [],
                    "threshold_ids": [],
                    "enforcement_ids": [],
                    "risk_types": [],
                    "topic_tags": [],
                },
            )
        )
        current_paragraph = None
        current_lines = []
        current_page_start = None
        current_page_end = None

    def flush_text_block() -> None:
        nonlocal current_block_lines, current_block_page_start, current_block_page_end, text_block_index, chunk_index
        text = "\n".join(current_block_lines).strip()
        current_block_lines = []
        if not text:
            current_block_page_start = None
            current_block_page_end = None
            return
        text_block_index += 1
        chunk_index += 1
        section_slug = _slugify(current_section)
        chunk_id = f"{document_id}::{version_id}::chunk::{chunk_index:06d}"
        chunks.append(
            RegulatoryChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=text,
                metadata={
                    "document_id": document_id,
                    "version_id": version_id,
                    "document_type": document_type,
                    "chunk_index": chunk_index,
                    "chunk_type": "text_block",
                    "text_block_index": text_block_index,
                    "paragraph": None,
                    "section_path": [current_section],
                    "parent_chunk_id": f"{document_id}::{version_id}::section::{section_slug}",
                    "ancestor_path": [
                        f"document:{document_id}",
                        f"version:{version_id}",
                        f"section:{current_section}",
                    ],
                    "page_start": current_block_page_start,
                    "page_end": current_block_page_end,
                    "provision_ids": [],
                    "obligation_ids": [],
                    "entity_ids": [],
                    "threshold_ids": [],
                    "enforcement_ids": [],
                    "risk_types": [],
                    "topic_tags": [],
                },
            )
        )
        current_block_page_start = None
        current_block_page_end = None

    for page in pages:
        page_number = int(page.get("page_number", 0) or 0)
        for raw_line in str(page.get("text", "")).splitlines():
            line = raw_line.strip()
            if not line:
                continue
            paragraph_match = re.match(r"^(\d+[A-Za-z]?)\.\s+(.*)$", line)
            if paragraph_match:
                flush_text_block()
                flush()
                current_paragraph = paragraph_match.group(1)
                current_lines = [line]
                current_page_start = page_number
                current_page_end = page_number
                continue
            if current_paragraph is None and _looks_like_section_heading(line):
                flush_text_block()
                current_section = line
                continue
            if current_paragraph is not None:
                current_lines.append(line)
                current_page_end = page_number
            elif _looks_like_section_heading(line):
                flush_text_block()
                current_section = line
            else:
                if not current_block_lines:
                    current_block_page_start = page_number
                current_block_lines.append(line)
                current_block_page_end = page_number
                if sum(len(block_line) for block_line in current_block_lines) > 1800:
                    flush_text_block()
        if current_paragraph is None:
            flush_text_block()
    flush()
    flush_text_block()
    return chunks


def build_llm_extraction_request(chunk: RegulatoryChunk, *, model: str = "gpt-4o-mini") -> dict[str, Any]:
    system_prompt = (
        "You extract ECB/EBA regulatory NER, citation/reference links, and obligation frames. "
        "Return strict JSON with evidence_span offsets. Do not create KG-ready objects without evidence."
    )
    user_prompt = f"""
Extract using the V2.2 inventory:
- DOCUMENT_TYPE, JURISDICTION_SCOPE, PROVISION_REFERENCE, LEGAL_REFERENCE, GUIDELINE_REFERENCE
- AUTHORITY, SUPERVISED_ENTITY, OTHER_ACTOR, COUNTERPARTY
- MODALITY, OBLIGATION_ACTION, REPORTING_TEMPLATE_OR_PROCESS_FLOW
- THRESHOLD_CONDITION, RISK_TYPE, TOPIC_TAG, SUPERVISORY_SIGNAL

For obligation判定 classify each candidate as OBLIGATION, PROHIBITION, EXPECTATION,
PERMISSION, NEGATIVE_PERMISSION, NON_NORMATIVE, or WEAK_CANDIDATE.
Resolve citation/reference mentions where possible and include resolution_status.
Every entity, citation/reference, and obligation must include evidence_span.

chunk_id: {chunk.chunk_id}
metadata: {chunk.metadata}
text:
{chunk.text}
""".strip()
    return {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "metadata": {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "provision_ids": chunk.metadata.get("provision_ids", []),
        },
    }


def build_offline_extraction_request_artifacts(
    chunks: Sequence[RegulatoryChunk],
    *,
    model: str = "gpt-4o-mini",
) -> list[dict[str, Any]]:
    artifacts = []
    for chunk in chunks:
        artifacts.append(
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "request": build_llm_extraction_request(chunk, model=model),
            }
        )
    return artifacts


def validate_extraction_record(
    record: dict[str, Any],
    chunk: RegulatoryChunk,
    *,
    confidence_threshold: float = 0.7,
) -> dict[str, Any]:
    issues: list[str] = []
    if record.get("chunk_id") != chunk.chunk_id:
        issues.append("chunk_id_mismatch")

    for obligation in record.get("obligations", []):
        if not obligation.get("evidence_span_id"):
            issues.append(f"obligation_missing_evidence:{obligation.get('obligation_id')}")
        if float(obligation.get("confidence", 0.0)) < confidence_threshold:
            issues.append(f"obligation_low_confidence:{obligation.get('obligation_id')}")

    for reference in record.get("references", []):
        if reference.get("resolution_status") != "resolved":
            issues.append(f"reference_unresolved:{reference.get('reference_text')}")
        if not reference.get("target_provision_id"):
            issues.append(f"reference_missing_target:{reference.get('reference_text')}")
        if float(reference.get("confidence", 0.0)) < confidence_threshold:
            issues.append(f"reference_low_confidence:{reference.get('reference_text')}")

    return {"kg_writeback_allowed": not issues, "issues": issues}


def path_score(
    path_node_ids: Sequence[str],
    path_edges: Sequence[KGEdge],
    *,
    degree_by_node: dict[str, int] | None = None,
    edge_type_weights: dict[str, float] | None = None,
    decay_lambda: float = 0.25,
    temporal_validity: float = 1.0,
) -> float:
    if not path_edges:
        return 1.0
    weights = edge_type_weights or DEFAULT_EDGE_TYPE_WEIGHTS
    score = math.exp(-decay_lambda * len(path_edges)) * temporal_validity
    for edge in path_edges:
        score *= weights.get(edge.edge_type, 0.35)
        score *= max(0.0, min(1.0, edge.confidence))

    degrees = degree_by_node or {}
    for node_id in path_node_ids[1:-1]:
        degree = max(1, degrees.get(node_id, 1))
        score *= 1.0 / math.sqrt(degree)
    return score


def expand_candidates_with_kg(
    seed_hits: Sequence[dict[str, Any]],
    nodes: dict[str, KGNode],
    edges: Sequence[KGEdge],
    *,
    max_hops: int = 2,
    min_edge_confidence: float = 0.7,
    min_node_confidence: float = 0.7,
    max_expanded_chunks_per_seed: int = 10,
) -> list[dict[str, Any]]:
    adjacency = _build_undirected_adjacency(edges, min_edge_confidence=min_edge_confidence)
    degree_by_node = {node_id: len(neighbors) for node_id, neighbors in adjacency.items()}
    best_by_chunk: dict[str, dict[str, Any]] = {}

    for seed in seed_hits:
        seed_chunk_id = seed["chunk_id"]
        seed_base = float(seed.get("base_score", seed.get("rrf_score", 0.0)))
        seed_anchors = _hit_anchor_ids(seed)
        added_for_seed = 0
        for anchor_id in seed_anchors:
            if anchor_id not in nodes:
                continue
            queue = deque([(anchor_id, [anchor_id], [])])
            visited = {anchor_id}
            while queue and added_for_seed < max_expanded_chunks_per_seed:
                current_id, path_nodes, path_edges = queue.popleft()
                if path_edges:
                    node = nodes[current_id]
                    if float(node.properties.get("confidence", 1.0)) >= min_node_confidence:
                        score = path_score(path_nodes, path_edges, degree_by_node=degree_by_node)
                        for evidence_chunk_id in node.properties.get("evidence_chunk_ids", []):
                            if evidence_chunk_id == seed_chunk_id:
                                continue
                            inherited_base = seed_base * score
                            existing = best_by_chunk.get(evidence_chunk_id)
                            if existing is None or inherited_base > existing["inherited_base_score"]:
                                best_by_chunk[evidence_chunk_id] = {
                                    "chunk_id": evidence_chunk_id,
                                    "text": "",
                                    "metadata": {
                                        f"{node.label.lower()}_ids": [current_id],
                                        "kg_source_seed_chunk_id": seed_chunk_id,
                                    },
                                    "retriever": "kg_expansion",
                                    "inherited_base_score": inherited_base,
                                    "kg_path_score": score,
                                    "kg_path": path_nodes,
                                }
                                added_for_seed += 1
                if len(path_edges) >= max_hops:
                    continue
                for neighbor_id, edge in adjacency.get(current_id, []):
                    if neighbor_id in visited:
                        continue
                    visited.add(neighbor_id)
                    queue.append((neighbor_id, path_nodes + [neighbor_id], path_edges + [edge]))

    return sorted(best_by_chunk.values(), key=lambda hit: hit["inherited_base_score"], reverse=True)


def normalize_rrf_base_scores(hits: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not hits:
        return []
    max_score = max(float(hit.get("rrf_score", hit.get("base_score", 0.0))) for hit in hits)
    if max_score <= 0:
        max_score = 1.0
    normalized = []
    for hit in hits:
        item = dict(hit)
        item["base_score"] = float(item.get("rrf_score", item.get("base_score", 0.0))) / max_score
        normalized.append(item)
    return normalized


def coverage_aware_rerank(hits: Sequence[dict[str, Any]], *, beta: float = 0.3) -> list[dict[str, Any]]:
    ranked = []
    for hit in hits:
        item = dict(hit)
        base = float(item.get("base_score", item.get("inherited_base_score", 0.0)))
        kg_avail = max(0.0, min(1.0, float(item.get("kg_avail", _infer_kg_avail(item)))))
        kg_prox = max(0.0, min(1.0, float(item.get("kg_prox", item.get("kg_path_score", 0.0)))))
        beta_d = beta * kg_avail
        item["kg_avail"] = kg_avail
        item["kg_prox"] = kg_prox
        item["final_score"] = (1.0 - beta_d) * base + beta_d * kg_prox
        ranked.append(item)
    return sorted(ranked, key=lambda item: item["final_score"], reverse=True)


def build_candidate_graph_smoothing_scores(
    base_scores: dict[str, float],
    graph_edges: dict[tuple[str, str], float],
    *,
    alpha: float = 0.7,
    iterations: int = 5,
) -> dict[str, float]:
    if not base_scores:
        return {}
    adjacency: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (left, right), weight in graph_edges.items():
        if left not in base_scores or right not in base_scores:
            continue
        adjacency[left].append((right, weight))
        adjacency[right].append((left, weight))

    scores = dict(base_scores)
    for _ in range(iterations):
        next_scores = {}
        for chunk_id, base in base_scores.items():
            neighbors = adjacency.get(chunk_id, [])
            if neighbors:
                total_weight = sum(weight for _, weight in neighbors) or 1.0
                neighbor_signal = sum(weight * scores[neighbor] for neighbor, weight in neighbors) / total_weight
            else:
                neighbor_signal = scores[chunk_id]
            next_scores[chunk_id] = alpha * base + (1.0 - alpha) * neighbor_signal
        scores = next_scores
    return {chunk_id: max(scores[chunk_id], base) for chunk_id, base in base_scores.items()}


def prepare_ablation_rankings(
    seed_hits: Sequence[dict[str, Any]],
    expanded_hits: Sequence[dict[str, Any]],
    query: QueryContext,
    *,
    beta: float = 0.3,
) -> dict[str, list[dict[str, Any]]]:
    a1 = normalize_rrf_base_scores(seed_hits)
    a2 = _merge_seed_and_expanded(a1, expanded_hits)

    a3_input = []
    query_anchor_set = set(query.anchor_ids)
    for hit in a2:
        item = dict(hit)
        item.setdefault("base_score", float(item.get("inherited_base_score", 0.0)))
        item["kg_avail"] = _infer_kg_avail(item)
        anchors = set(_hit_anchor_ids(item))
        item["kg_prox"] = 1.0 if anchors & query_anchor_set else float(item.get("kg_path_score", 0.0))
        a3_input.append(item)
    a3 = coverage_aware_rerank(a3_input, beta=beta)

    base_scores = {hit["chunk_id"]: float(hit["final_score"]) for hit in a3}
    graph_edges = _candidate_graph_edges_from_hits(a3)
    smooth_scores = build_candidate_graph_smoothing_scores(base_scores, graph_edges)
    a4 = []
    for hit in a3:
        item = dict(hit)
        item["smooth_score"] = smooth_scores.get(item["chunk_id"], item["final_score"])
        item["final_score"] = max(item["final_score"], item["smooth_score"])
        a4.append(item)
    a4.sort(key=lambda hit: hit["final_score"], reverse=True)

    return {"A1": a1, "A2": a2, "A3": a3, "A4": a4}


def qrels_metrics_at_k(ranking: Sequence[str], qrels: dict[str, int], *, k: int = 20) -> dict[str, float]:
    top = list(ranking[:k])
    relevant_ids = {chunk_id for chunk_id, grade in qrels.items() if grade > 0}
    retrieved_relevant = [chunk_id for chunk_id in top if qrels.get(chunk_id, 0) > 0]
    precision = len(retrieved_relevant) / k if k else 0.0
    recall = len(retrieved_relevant) / len(relevant_ids) if relevant_ids else 0.0
    dcg = _dcg([qrels.get(chunk_id, 0) for chunk_id in top])
    ideal_grades = sorted((grade for grade in qrels.values() if grade > 0), reverse=True)[:k]
    idcg = _dcg(ideal_grades)
    first_rank = next((idx + 1 for idx, chunk_id in enumerate(top) if qrels.get(chunk_id, 0) > 0), None)
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "ndcg_at_k": dcg / idcg if idcg else 0.0,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
    }


def _dcg(grades: Sequence[int]) -> float:
    return sum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(grades))


def _looks_like_section_heading(line: str) -> bool:
    if re.match(r"^[-*•]", line):
        return False
    if re.match(r"^\d+[A-Za-z]?\.\s+", line):
        return False
    if line.endswith((".", ";", ",")):
        return False
    if len(line) > 120:
        return False
    if re.match(r"^\d+(?:\.\d+)*\s+\S+", line):
        return True
    if (
        re.match(r"^(title|chapter|section|part)\s+[ivxlcdm0-9]+$", line, flags=re.IGNORECASE)
        or re.match(r"^(title|chapter|section|part)\s+[ivxlcdm0-9]+\s+[-:]\s+\S+", line, flags=re.IGNORECASE)
    ):
        return True
    # Conservative fallback for PDF-extracted headings without numbering.
    return bool(re.search(r"[A-Za-z]", line) and len(line.split()) <= 8 and line[:1].isupper())


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def _build_undirected_adjacency(
    edges: Sequence[KGEdge],
    *,
    min_edge_confidence: float,
) -> dict[str, list[tuple[str, KGEdge]]]:
    adjacency: dict[str, list[tuple[str, KGEdge]]] = defaultdict(list)
    for edge in edges:
        if edge.confidence < min_edge_confidence:
            continue
        adjacency[edge.source_id].append((edge.target_id, edge))
        adjacency[edge.target_id].append((edge.source_id, edge))
    return adjacency


def _hit_anchor_ids(hit: dict[str, Any]) -> list[str]:
    metadata = hit.get("metadata", {}) or {}
    anchor_ids: list[str] = []
    for key in (
        "provision_ids",
        "obligation_ids",
        "entity_ids",
        "threshold_ids",
        "enforcement_ids",
        "document_ids",
    ):
        values = metadata.get(key, [])
        if isinstance(values, str):
            values = [values]
        anchor_ids.extend(str(value) for value in values)
    return anchor_ids


def _infer_kg_avail(hit: dict[str, Any]) -> float:
    metadata = hit.get("metadata", {}) or {}
    if metadata.get("obligation_ids") or metadata.get("threshold_ids") or metadata.get("enforcement_ids"):
        return 1.0
    if metadata.get("entity_ids") or metadata.get("risk_types") or metadata.get("topic_tags"):
        return 0.6
    if metadata.get("provision_ids") or metadata.get("document_ids") or metadata.get("document_id"):
        return 0.3
    if hit.get("kg_path_score", 0.0):
        return 0.6
    return 0.0


def _merge_seed_and_expanded(
    seed_hits: Sequence[dict[str, Any]],
    expanded_hits: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for hit in seed_hits:
        merged[hit["chunk_id"]] = dict(hit)
    for hit in expanded_hits:
        item = dict(hit)
        item["base_score"] = float(item.get("inherited_base_score", item.get("base_score", 0.0)))
        existing = merged.get(item["chunk_id"])
        if existing is None or item["base_score"] > existing.get("base_score", 0.0):
            merged[item["chunk_id"]] = item
    return sorted(merged.values(), key=lambda hit: hit.get("base_score", 0.0), reverse=True)


def _candidate_graph_edges_from_hits(hits: Sequence[dict[str, Any]]) -> dict[tuple[str, str], float]:
    edges: dict[tuple[str, str], float] = {}
    for left_index, left in enumerate(hits):
        left_anchors = set(_hit_anchor_ids(left))
        for right in hits[left_index + 1 :]:
            right_anchors = set(_hit_anchor_ids(right))
            if not left_anchors or not right_anchors:
                continue
            overlap = left_anchors & right_anchors
            if overlap:
                edges[(left["chunk_id"], right["chunk_id"])] = min(1.0, 0.4 + 0.2 * len(overlap))
    return edges
