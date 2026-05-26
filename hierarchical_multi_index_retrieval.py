import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from chunk_bundling import BundlingConfig, build_conservative_bundles
from hierarchical_indexing import HierarchicalIndexes, ChunkIndexRecord
from rag_retrieval_experiments import BM25Retriever, ChunkRecord, cosine_similarity, reciprocal_rank_fusion, tag_retriever_hits


EmbeddingMap = dict[str, list[float]]


@dataclass(frozen=True)
class HierarchicalRetrievalConfig:
    top_k: int = 200
    bm25_pool_k: int = 500
    chunk_dense_pool_k: int = 500
    document_pool_k: int = 50
    section_pool_k: int = 100
    chunks_per_document_hit: int = 40
    chunks_per_section_hit: int = 30
    rrf_k: int = 60
    bundle_similarity_threshold: float = 0.78
    max_chunks_per_bundle: int = 4


def build_a1_a4_hierarchical_rankings(
    *,
    indexes: HierarchicalIndexes,
    queries: Sequence[dict[str, Any]],
    embeddings: dict[str, EmbeddingMap],
    config: HierarchicalRetrievalConfig = HierarchicalRetrievalConfig(),
) -> dict[str, list[dict[str, Any]]]:
    chunk_records = [
        ChunkRecord(chunk.chunk_id, chunk.document_id, chunk.text, {**chunk.metadata, "parent_section_id": chunk.parent_section_id})
        for chunk in indexes.chunks
    ]
    bm25 = BM25Retriever(chunk_records)
    rankings: dict[str, list[dict[str, Any]]] = {"A1": [], "A2": [], "A3": [], "A4": []}

    for query in queries:
        query_id = str(query["query_id"])
        query_text = str(query["query_text"])
        query_embedding = embeddings["queries"][query_id]
        bm25_hits = tag_retriever_hits(bm25.retrieve(query_text, k=config.bm25_pool_k), "bm25")
        dense_hits = _chunk_dense_hits(indexes.chunks, embeddings["chunks"], query_embedding, config.chunk_dense_pool_k)
        a1_hits = _rank_fused([bm25_hits, dense_hits], limit=config.top_k, rrf_k=config.rrf_k)

        document_hits = _document_metadata_hits(indexes, embeddings["documents"], query_embedding, config.document_pool_k)
        document_chunk_hits = _expand_document_hits(
            document_hits,
            indexes,
            config.chunks_per_document_hit,
            query_embedding=query_embedding,
            chunk_embeddings=embeddings["chunks"],
        )
        a2_hits = _rank_fused([a1_hits, document_chunk_hits], limit=config.top_k, rrf_k=config.rrf_k)

        section_hits = _section_metadata_hits(indexes, embeddings["sections"], query_embedding, config.section_pool_k)
        section_chunk_hits = _expand_section_hits(
            section_hits,
            indexes,
            config.chunks_per_section_hit,
            query_embedding=query_embedding,
            chunk_embeddings=embeddings["chunks"],
        )
        a3_hits = _rank_fused([a2_hits, section_chunk_hits], limit=config.top_k, rrf_k=config.rrf_k)

        bundles = build_conservative_bundles(
            [_with_query_id(hit, query_id) for hit in a3_hits],
            indexes.chunks,
            embeddings["chunks"],
            BundlingConfig(
                similarity_threshold=config.bundle_similarity_threshold,
                max_chunks_per_bundle=config.max_chunks_per_bundle,
            ),
        )
        a4_hits = _rank_bundle_hits(bundles, limit=config.top_k)

        rankings["A1"].append(_ranking_record(query, "A1", a1_hits))
        rankings["A2"].append(_ranking_record(query, "A2", a2_hits))
        rankings["A3"].append(_ranking_record(query, "A3", a3_hits))
        rankings["A4"].append(_ranking_record(query, "A4", a4_hits))
    return rankings


def write_rankings_by_system(rankings: dict[str, list[dict[str, Any]]], output_dir: str | Path) -> dict[str, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for system, records in rankings.items():
        path = target / f"{system}.jsonl"
        path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")
        paths[system] = path
    return paths


def write_retrieval_config(path: str | Path, config: HierarchicalRetrievalConfig, *, artifact_dirs: Sequence[str | Path]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "pipeline": "hierarchical_multi_index_v4",
                "artifact_dirs": [str(item) for item in artifact_dirs],
                "config": asdict(config),
                "systems": {
                    "A1": "BM25 + BGE-M3 chunk retrieval",
                    "A2": "A1 + document metadata path",
                    "A3": "A2 + section metadata path",
                    "A4": "A3 + conservative FinSage-style chunk bundling",
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _chunk_dense_hits(chunks: Sequence[ChunkIndexRecord], embeddings: EmbeddingMap, query_embedding: Sequence[float], k: int) -> list[dict[str, Any]]:
    hits = []
    for chunk in chunks:
        vector = embeddings.get(chunk.chunk_id)
        if vector is None:
            continue
        hits.append(_hit_from_chunk(chunk, cosine_similarity(query_embedding, vector), "bge_m3_chunk_dense"))
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:k]


def _document_metadata_hits(indexes: HierarchicalIndexes, embeddings: EmbeddingMap, query_embedding: Sequence[float], k: int) -> list[dict[str, Any]]:
    hits = []
    for document in indexes.documents:
        vector = embeddings.get(document.document_id)
        if vector is None:
            continue
        hits.append({"document_id": document.document_id, "score": cosine_similarity(query_embedding, vector), "retriever": "document_metadata"})
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:k]


def _section_metadata_hits(indexes: HierarchicalIndexes, embeddings: EmbeddingMap, query_embedding: Sequence[float], k: int) -> list[dict[str, Any]]:
    hits = []
    for section in indexes.sections:
        vector = embeddings.get(section.section_id)
        if vector is None:
            continue
        hits.append({"section_id": section.section_id, "score": cosine_similarity(query_embedding, vector), "retriever": "section_metadata"})
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:k]


def _expand_document_hits(
    document_hits: Sequence[dict[str, Any]],
    indexes: HierarchicalIndexes,
    chunks_per_document_hit: int,
    *,
    query_embedding: Sequence[float],
    chunk_embeddings: EmbeddingMap,
) -> list[dict[str, Any]]:
    by_document: dict[str, list[ChunkIndexRecord]] = {}
    for chunk in indexes.chunks:
        by_document.setdefault(chunk.document_id, []).append(chunk)
    hits = []
    for document_hit in document_hits:
        document_id = str(document_hit["document_id"])
        scored_chunks = _score_container_chunks(
            by_document.get(document_id, []),
            query_embedding=query_embedding,
            chunk_embeddings=chunk_embeddings,
        )
        for chunk, chunk_score in scored_chunks[:chunks_per_document_hit]:
            metadata_score = float(document_hit["score"])
            hit = _hit_from_chunk(chunk, (metadata_score + chunk_score) / 2.0, "document_metadata")
            hit["document_metadata_score"] = metadata_score
            hit["container_chunk_similarity"] = float(chunk_score)
            hits.append(hit)
    return hits


def _expand_section_hits(
    section_hits: Sequence[dict[str, Any]],
    indexes: HierarchicalIndexes,
    chunks_per_section_hit: int,
    *,
    query_embedding: Sequence[float],
    chunk_embeddings: EmbeddingMap,
) -> list[dict[str, Any]]:
    by_id = {chunk.chunk_id: chunk for chunk in indexes.chunks}
    hits = []
    for section_hit in section_hits:
        chunks = [by_id[chunk_id] for chunk_id in indexes.section_membership.get(str(section_hit["section_id"]), [])]
        scored_chunks = _score_container_chunks(
            chunks,
            query_embedding=query_embedding,
            chunk_embeddings=chunk_embeddings,
        )
        for chunk, chunk_score in scored_chunks[:chunks_per_section_hit]:
            metadata_score = float(section_hit["score"])
            hit = _hit_from_chunk(chunk, (metadata_score + chunk_score) / 2.0, "section_metadata")
            hit["section_metadata_score"] = metadata_score
            hit["container_chunk_similarity"] = float(chunk_score)
            hits.append(hit)
    return hits


def _score_container_chunks(
    chunks: Sequence[ChunkIndexRecord],
    *,
    query_embedding: Sequence[float],
    chunk_embeddings: EmbeddingMap,
) -> list[tuple[ChunkIndexRecord, float]]:
    scored: list[tuple[ChunkIndexRecord, float]] = []
    for chunk in chunks:
        vector = chunk_embeddings.get(chunk.chunk_id)
        score = cosine_similarity(query_embedding, vector) if vector is not None else 0.0
        scored.append((chunk, float(score)))
    return sorted(scored, key=lambda item: (item[1], -item[0].ordinal, item[0].chunk_id), reverse=True)


def _rank_fused(paths: Sequence[Sequence[dict[str, Any]]], *, limit: int, rrf_k: int) -> list[dict[str, Any]]:
    fused = reciprocal_rank_fusion(paths, k=rrf_k, limit=limit)
    ranked = []
    for rank, hit in enumerate(fused, start=1):
        item = dict(hit)
        item["rank"] = rank
        item["score"] = float(item.get("rrf_score", item.get("score", 0.0)))
        ranked.append(item)
    return ranked


def _rank_bundle_hits(hits: Sequence[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    ranked = []
    for rank, hit in enumerate(sorted(hits, key=lambda item: float(item.get("score", 0.0)), reverse=True)[:limit], start=1):
        item = dict(hit)
        item["rank"] = rank
        ranked.append(item)
    return ranked


def _ranking_record(query: dict[str, Any], system: str, hits: Sequence[dict[str, Any]]) -> dict[str, Any]:
    record = {
        "query_id": str(query["query_id"]),
        "query_text": str(query.get("query_text", "")),
        "query_type": str(query.get("query_type", "")),
        "system": system,
        "hits": [dict(hit, rank=rank) for rank, hit in enumerate(hits, start=1)],
    }
    for key in ("base_query_id", "query_variant", "new_doc_id", "new_chunk_id"):
        if key in query:
            record[key] = str(query[key])
    return record


def _hit_from_chunk(chunk: ChunkIndexRecord, score: float, retriever: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "text": chunk.text,
        "metadata": {**chunk.metadata, "parent_section_id": chunk.parent_section_id},
        "score": float(score),
        "retriever": retriever,
    }


def _with_query_id(hit: dict[str, Any], query_id: str) -> dict[str, Any]:
    item = dict(hit)
    item["query_id"] = query_id
    return item
