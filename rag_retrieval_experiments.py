import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any]


def chunk_records_from_notebook_chunks(chunks: Iterable[Any]) -> list[ChunkRecord]:
    records = []
    for chunk in chunks:
        metadata = dict(getattr(chunk, "metadata", {}) or {})
        metadata.setdefault("document_id", getattr(chunk, "document_id"))
        metadata.setdefault("paragraph_ids", ",".join(getattr(chunk, "paragraph_ids", [])))
        metadata.setdefault("pages", ",".join(map(str, getattr(chunk, "pages", []))))
        records.append(
            ChunkRecord(
                chunk_id=getattr(chunk, "chunk_id"),
                document_id=getattr(chunk, "document_id"),
                text=getattr(chunk, "text"),
                metadata=metadata,
            )
        )
    return records


def tokenize_regulatory_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", text.lower())


class BM25Retriever:
    def __init__(
        self,
        chunks: Sequence[ChunkRecord],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize_regulatory_text,
    ):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer
        self.doc_tokens = [self.tokenizer(chunk.text) for chunk in self.chunks]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        self.idf = self._build_idf()

    def _build_idf(self) -> dict[str, float]:
        doc_count = len(self.doc_tokens)
        document_frequency = Counter()
        for tokens in self.doc_tokens:
            document_frequency.update(set(tokens))
        return {
            term: math.log(1 + (doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }

    def score(self, query: str, chunk_index: int) -> float:
        query_terms = self.tokenizer(query)
        frequencies = self.term_frequencies[chunk_index]
        doc_length = self.doc_lengths[chunk_index]
        if not query_terms or not self.avgdl:
            return 0.0

        score = 0.0
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue
            denominator = term_frequency + self.k1 * (1 - self.b + self.b * doc_length / self.avgdl)
            score += self.idf.get(term, 0.0) * (term_frequency * (self.k1 + 1)) / denominator
        return score

    def retrieve(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        hits = []
        for idx, chunk in enumerate(self.chunks):
            score = self.score(query, idx)
            hits.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "score": score,
                    "retriever": "bm25",
                }
            )
        return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:k]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[dict[str, Any]]],
    *,
    k: int = 60,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    fused_scores: dict[str, float] = defaultdict(float)
    payloads: dict[str, dict[str, Any]] = {}
    sources: dict[str, set[str]] = defaultdict(set)

    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit["chunk_id"]
            fused_scores[chunk_id] += 1.0 / (k + rank)
            payloads.setdefault(chunk_id, dict(hit))
            sources[chunk_id].add(hit.get("retriever", "unknown"))

    fused = []
    for chunk_id, score in fused_scores.items():
        hit = dict(payloads[chunk_id])
        hit["rrf_score"] = score
        hit["retriever_sources"] = sorted(sources[chunk_id])
        fused.append(hit)

    fused.sort(key=lambda hit: hit["rrf_score"], reverse=True)
    return fused[:limit] if limit is not None else fused


def tag_retriever_hits(hits: Sequence[dict[str, Any]], retriever_name: str) -> list[dict[str, Any]]:
    tagged = []
    for hit in hits:
        item = dict(hit)
        item["retriever"] = retriever_name
        tagged.append(item)
    return tagged


def group_chunks_for_contextual_embedding(
    chunks: Sequence[ChunkRecord],
    *,
    max_group_tokens: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> tuple[list[list[str]], list[list[str]]]:
    grouped_texts: list[list[str]] = []
    grouped_ids: list[list[str]] = []
    grouped_token_counts: list[int] = []
    document_positions: dict[str, list[int]] = {}
    count_tokens = token_counter or (
        lambda text: max(1, len(text) // 4, len(tokenize_regulatory_text(text)))
    )

    for chunk in chunks:
        if chunk.document_id not in document_positions:
            document_positions[chunk.document_id] = [len(grouped_texts)]
            grouped_texts.append([])
            grouped_ids.append([])
            grouped_token_counts.append(0)
        position = document_positions[chunk.document_id][-1]
        chunk_tokens = count_tokens(chunk.text)
        if (
            max_group_tokens is not None
            and grouped_texts[position]
            and grouped_token_counts[position] + chunk_tokens > max_group_tokens
        ):
            position = len(grouped_texts)
            document_positions[chunk.document_id].append(position)
            grouped_texts.append([])
            grouped_ids.append([])
            grouped_token_counts.append(0)
        grouped_texts[position].append(chunk.text)
        grouped_ids[position].append(chunk.chunk_id)
        grouped_token_counts[position] += chunk_tokens

    return grouped_texts, grouped_ids


def build_voyage_contextual_embedding_map(
    client: Any,
    chunks: Sequence[ChunkRecord],
    *,
    model: str = "voyage-context-3",
    output_dimension: int | None = None,
    output_dtype: str = "float",
    max_group_tokens: int | None = 24000,
    max_batch_tokens: int | None = 60000,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, list[float]]:
    count_tokens = token_counter or (
        lambda text: max(1, len(text) // 4, len(tokenize_regulatory_text(text)))
    )
    grouped_texts, grouped_ids = group_chunks_for_contextual_embedding(
        chunks,
        max_group_tokens=max_group_tokens,
        token_counter=count_tokens,
    )

    embedding_map: dict[str, list[float]] = {}
    batch_texts: list[list[str]] = []
    batch_ids: list[list[str]] = []
    batch_tokens = 0

    def flush_batch() -> None:
        nonlocal batch_texts, batch_ids, batch_tokens
        if not batch_texts:
            return
        kwargs: dict[str, Any] = {
            "inputs": batch_texts,
            "model": model,
            "input_type": "document",
            "output_dtype": output_dtype,
        }
        if output_dimension is not None:
            kwargs["output_dimension"] = output_dimension
        response = client.contextualized_embed(**kwargs)
        for result, chunk_ids in zip(response.results, batch_ids):
            for chunk_id, embedding in zip(chunk_ids, result.embeddings):
                embedding_map[chunk_id] = embedding
        batch_texts = []
        batch_ids = []
        batch_tokens = 0

    for texts, ids in zip(grouped_texts, grouped_ids):
        group_tokens = sum(count_tokens(text) for text in texts)
        if (
            max_batch_tokens is not None
            and batch_texts
            and batch_tokens + group_tokens > max_batch_tokens
        ):
            flush_batch()
        batch_texts.append(texts)
        batch_ids.append(ids)
        batch_tokens += group_tokens
    flush_batch()
    return embedding_map


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def retrieve_from_embedding_map(
    query: str,
    *,
    chunks: Sequence[ChunkRecord],
    embedding_map: dict[str, Sequence[float]],
    query_embedder: Callable[[str], Sequence[float]],
    k: int = 20,
    retriever_name: str = "contextual",
) -> list[dict[str, Any]]:
    query_embedding = query_embedder(query)
    hits = []
    for chunk in chunks:
        chunk_embedding = embedding_map.get(chunk.chunk_id)
        if chunk_embedding is None:
            continue
        hits.append(
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
                "score": cosine_similarity(query_embedding, chunk_embedding),
                "retriever": retriever_name,
            }
        )
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:k]


def make_voyage_contextual_query_embedder(
    client: Any,
    *,
    model: str = "voyage-context-3",
    output_dimension: int | None = None,
    output_dtype: str = "float",
) -> Callable[[str], Sequence[float]]:
    def embed_query(query: str) -> Sequence[float]:
        kwargs: dict[str, Any] = {
            "inputs": [[query]],
            "model": model,
            "input_type": "query",
            "output_dtype": output_dtype,
        }
        if output_dimension is not None:
            kwargs["output_dimension"] = output_dimension
        return client.contextualized_embed(**kwargs).results[0].embeddings[0]

    return embed_query


def ragas_scores_to_dict(scores: Any) -> dict[str, float]:
    if isinstance(scores, dict):
        return {key: _mean_score(value) for key, value in scores.items()}

    if hasattr(scores, "_scores_dict"):
        return {key: _mean_score(value) for key, value in scores._scores_dict.items()}

    if hasattr(scores, "to_pandas"):
        frame = scores.to_pandas()
        return {
            column: float(frame[column].mean())
            for column in frame.columns
            if _is_numeric_series(frame[column])
        }

    raise TypeError(f"Unsupported RAGAS scores object: {type(scores)!r}")


def _mean_score(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        numeric = [float(item) for item in value if isinstance(item, (int, float))]
        if numeric:
            return sum(numeric) / len(numeric)
    return float(value)


def _is_numeric_series(series: Any) -> bool:
    try:
        return bool(getattr(series, "dtype", None).kind in "biufc")
    except Exception:
        return False
