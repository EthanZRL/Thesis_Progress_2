#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from candidate_pooling import load_queries_jsonl  # noqa: E402
from hierarchical_indexing import (  # noqa: E402
    build_hierarchical_indexes,
    load_chunks_from_artifact_dirs_strict,
    write_hierarchical_indexes,
)
from hierarchical_multi_index_retrieval import (  # noqa: E402
    HierarchicalRetrievalConfig,
    build_a1_a4_hierarchical_rankings,
    write_rankings_by_system,
    write_retrieval_config,
)
from hybrid_a1_a4_runner import build_bge_embeddings, fake_text_embedding  # noqa: E402
from qrels_evaluation import evaluate_rankings_at_ks, load_graded_qrels_csv, write_evaluation_json  # noqa: E402


EmbeddingMap = dict[str, list[float]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run v4 hierarchical multi-index retrieval A1-A4 without voyage-context-3."
    )
    parser.add_argument("--queries-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--embedding-cache-dir", required=True)
    parser.add_argument("--artifact-dir", action="append", required=True)
    parser.add_argument("--embedding-mode", choices=["fake", "bge"], default="bge")
    parser.add_argument("--bge-model-name", default="BAAI/bge-m3")
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--bm25-pool-k", type=int, default=500)
    parser.add_argument("--chunk-dense-pool-k", type=int, default=500)
    parser.add_argument("--document-pool-k", type=int, default=50)
    parser.add_argument("--section-pool-k", type=int, default=100)
    parser.add_argument("--chunks-per-document-hit", type=int, default=40)
    parser.add_argument("--chunks-per-section-hit", type=int, default=30)
    parser.add_argument("--bundle-similarity-threshold", type=float, default=0.78)
    parser.add_argument("--max-chunks-per-bundle", type=int, default=4)
    parser.add_argument("--qrels-csv")
    parser.add_argument("--ks", default="10,12,15,20,50,100,200")
    parser.add_argument("--allow-any-output-dir", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.embedding_cache_dir)
    index_dir = output_dir / "indexes"
    rankings_dir = output_dir / "rankings"
    _validate_output_dir(output_dir, allow_any=args.allow_any_output_dir)
    _ensure_safe_to_write(output_dir, overwrite=args.overwrite)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rankings_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks_from_artifact_dirs_strict(args.artifact_dir)
    queries = load_queries_jsonl(args.queries_jsonl)
    indexes = build_hierarchical_indexes(chunks)
    index_paths = write_hierarchical_indexes(indexes, index_dir)
    embeddings = _build_embedding_maps(
        indexes=indexes,
        queries=queries,
        cache_dir=cache_dir,
        mode=args.embedding_mode,
        bge_model_name=args.bge_model_name,
    )
    config = HierarchicalRetrievalConfig(
        top_k=args.top_k,
        bm25_pool_k=args.bm25_pool_k,
        chunk_dense_pool_k=args.chunk_dense_pool_k,
        document_pool_k=args.document_pool_k,
        section_pool_k=args.section_pool_k,
        chunks_per_document_hit=args.chunks_per_document_hit,
        chunks_per_section_hit=args.chunks_per_section_hit,
        bundle_similarity_threshold=args.bundle_similarity_threshold,
        max_chunks_per_bundle=args.max_chunks_per_bundle,
    )
    rankings = build_a1_a4_hierarchical_rankings(
        indexes=indexes,
        queries=queries,
        embeddings=embeddings,
        config=config,
    )
    ranking_paths = write_rankings_by_system(rankings, rankings_dir)
    write_retrieval_config(output_dir / "retrieval_config.json", config, artifact_dirs=args.artifact_dir)

    evaluation_path = None
    if args.qrels_csv:
        qrels = load_graded_qrels_csv(args.qrels_csv)
        flattened_rankings = [record for records in rankings.values() for record in records]
        ks = [int(item.strip()) for item in str(args.ks).split(",") if item.strip()]
        evaluation = evaluate_rankings_at_ks(flattened_rankings, qrels, ks=ks)
        evaluation_path = output_dir / "evaluation_results.json"
        write_evaluation_json(evaluation, evaluation_path)

    manifest = {
        "pipeline": "hierarchical_multi_index_v4",
        "embedding_mode": args.embedding_mode,
        "bge_model_name": args.bge_model_name if args.embedding_mode == "bge" else None,
        "chunk_count": len(indexes.chunks),
        "document_count": len(indexes.documents),
        "section_count": len(indexes.sections),
        "indexes": {key: str(path) for key, path in index_paths.items()},
        "rankings": {key: str(path) for key, path in ranking_paths.items()},
        "evaluation_output": str(evaluation_path) if evaluation_path else None,
    }
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _build_embedding_maps(
    *,
    indexes,
    queries: Sequence[dict],
    cache_dir: Path,
    mode: str,
    bge_model_name: str,
) -> dict[str, EmbeddingMap]:
    query_ids = [str(query["query_id"]) for query in queries]
    query_texts = [str(query["query_text"]) for query in queries]
    chunk_ids = [chunk.chunk_id for chunk in indexes.chunks]
    chunk_texts = [chunk.text for chunk in indexes.chunks]
    document_ids = [document.document_id for document in indexes.documents]
    document_texts = [document.summary_text for document in indexes.documents]
    section_ids = [section.section_id for section in indexes.sections]
    section_texts = [section.summary_text for section in indexes.sections]

    embedder = _fake_embeddings if mode == "fake" else lambda texts, ids: build_bge_embeddings(texts, ids, bge_model_name)
    return {
        "queries": _load_or_build_embeddings(
            cache_dir / f"{mode}_queries.json",
            lambda: embedder(query_texts, query_ids),
            expected_ids=query_ids,
            fingerprint=_embedding_fingerprint(mode, bge_model_name, query_ids, query_texts),
        ),
        "chunks": _load_or_build_embeddings(
            cache_dir / f"{mode}_chunks.json",
            lambda: embedder(chunk_texts, chunk_ids),
            expected_ids=chunk_ids,
            fingerprint=_embedding_fingerprint(mode, bge_model_name, chunk_ids, chunk_texts),
        ),
        "documents": _load_or_build_embeddings(
            cache_dir / f"{mode}_documents.json",
            lambda: embedder(document_texts, document_ids),
            expected_ids=document_ids,
            fingerprint=_embedding_fingerprint(mode, bge_model_name, document_ids, document_texts),
        ),
        "sections": _load_or_build_embeddings(
            cache_dir / f"{mode}_sections.json",
            lambda: embedder(section_texts, section_ids),
            expected_ids=section_ids,
            fingerprint=_embedding_fingerprint(mode, bge_model_name, section_ids, section_texts),
        ),
    }


def _fake_embeddings(texts: Sequence[str], ids: Sequence[str]) -> EmbeddingMap:
    return {item_id: fake_text_embedding(text) for item_id, text in zip(ids, texts)}


def _load_or_build_embeddings(
    path: Path,
    builder: Callable[[], EmbeddingMap],
    *,
    expected_ids: Sequence[str],
    fingerprint: str,
) -> EmbeddingMap:
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        metadata = payload.get("metadata") if isinstance(payload, dict) else None
        embeddings_payload = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(metadata, dict) or not isinstance(embeddings_payload, dict):
            raise RuntimeError(f"Embedding cache mismatch for {path}: old cache format has no metadata.")
        if metadata.get("fingerprint") != fingerprint or list(metadata.get("ids", [])) != list(expected_ids):
            raise RuntimeError(f"Embedding cache mismatch for {path}: corpus/query/model fingerprint changed.")
        return _validate_embedding_map(embeddings_payload, expected_ids=expected_ids, source=path)
    embeddings = builder()
    embeddings = _validate_embedding_map(embeddings, expected_ids=expected_ids, source=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metadata": {"fingerprint": fingerprint, "ids": list(expected_ids)},
                "embeddings": embeddings,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return embeddings


def _validate_embedding_map(payload: dict[str, Sequence[float]], *, expected_ids: Sequence[str], source: Path) -> EmbeddingMap:
    if set(payload) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(payload))
        extra = sorted(set(payload) - set(expected_ids))
        raise RuntimeError(f"Embedding cache mismatch for {source}: missing={missing[:5]} extra={extra[:5]}")
    normalized: EmbeddingMap = {}
    expected_dim: int | None = None
    for item_id in expected_ids:
        vector = payload[str(item_id)]
        if not isinstance(vector, list) or not vector:
            raise RuntimeError(f"Embedding cache mismatch for {source}: invalid vector for {item_id}.")
        normalized_vector = [float(value) for value in vector]
        if expected_dim is None:
            expected_dim = len(normalized_vector)
        elif len(normalized_vector) != expected_dim:
            raise RuntimeError(f"Embedding cache mismatch for {source}: inconsistent vector dimensions.")
        normalized[str(item_id)] = normalized_vector
    return normalized


def _embedding_fingerprint(mode: str, model_name: str, ids: Sequence[str], texts: Sequence[str]) -> str:
    hasher = hashlib.sha256()
    hasher.update(mode.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(model_name.encode("utf-8"))
    for item_id, text in zip(ids, texts):
        hasher.update(b"\0")
        hasher.update(str(item_id).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(hashlib.sha256(str(text).encode("utf-8")).hexdigest().encode("ascii"))
    return hasher.hexdigest()


def _validate_output_dir(output_dir: Path, *, allow_any: bool) -> None:
    if allow_any:
        return
    parts = output_dir.resolve().parts
    for index in range(len(parts) - 1):
        if parts[index] == "artifacts" and parts[index + 1] == "retrieval_v4":
            return
    raise SystemExit("--output-dir must be under artifacts/retrieval_v4 unless --allow-any-output-dir is set.")


def _ensure_safe_to_write(output_dir: Path, *, overwrite: bool) -> None:
    if overwrite:
        return
    protected_paths = [
        output_dir / "retrieval_config.json",
        output_dir / "evaluation_results.json",
        output_dir / "rankings" / "A1.jsonl",
        output_dir / "rankings" / "A2.jsonl",
        output_dir / "rankings" / "A3.jsonl",
        output_dir / "rankings" / "A4.jsonl",
        output_dir / "indexes" / "document_index.jsonl",
        output_dir / "indexes" / "section_index.jsonl",
        output_dir / "indexes" / "chunk_index.jsonl",
        output_dir / "indexes" / "section_membership.json",
    ]
    existing = [path for path in protected_paths if path.exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite existing retrieval artifacts. Use --overwrite or a new --output-dir: {existing[0]}")


if __name__ == "__main__":
    raise SystemExit(main())
