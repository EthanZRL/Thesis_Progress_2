# Thesis_Progress_2

Public inspection package for the current thesis progress report and the query-side v4 retrieval experiment.

## Thesis focus

This thesis focuses on RAG-based retrieval for obligation-level regulatory change analysis in ECB/SSM and EBA documents. It evaluates whether obligation-derived queries, context-aware chunk representations, multi-path retrieval, and later reranking can retrieve comparable prior regulatory obligations with very high recall while controlling irrelevant evidence and token burden.

The thesis does **not** claim to automate final legal change assessment. It evaluates whether retrieval can provide a downstream compliance-analysis agent with sufficiently complete and precise evidence from prior ECB/EBA instruments.

## What is included

- `reports/thesis_progress_report_supervisor.docx`  
  Supervisor-facing progress report with methodology, pipeline visualization, A1-A5/Q1-Q3 design, metric explanations, current results, limitations, and next steps.

- `reports/thesis_progress_report_pipeline.png`  
  Pipeline visualization embedded in the report.

- Core experiment code:
  - `query_side_v4.py`
  - `query_side_v4_llm_metadata.py`
  - `hierarchical_indexing.py`
  - `hierarchical_multi_index_retrieval.py`
  - `rag_retrieval_experiments.py`
  - `regulatory_retrieval_pipeline.py`
  - `qrels_llm_professional_annotation.py`
  - `uva_llm_proxy.py`
  - selected scripts in `scripts/`

- Compact artifacts from the current run:
  - `artifacts/query_side_v4_intended/full_run_2026_05_25/pair_manifest.json`
  - `artifacts/query_side_v4_intended/full_run_2026_05_25/corpus_manifest.json`
  - `artifacts/query_side_v4_intended/full_run_2026_05_25/intended_pipeline_manifest.json`
  - `artifacts/query_side_v4_intended/full_run_2026_05_25/evaluation/evaluation_results.llm_professional_draft.grade2.macro_summary.csv`
  - qrels summary JSON files
  - compact query summary CSV without raw chunk text
  - LLM document and section summary JSONL files

## What is intentionally excluded

Large raw qrels/pool/evaluation files are not included because several exceed normal GitHub file-size limits or would make the public repo unnecessarily heavy. In particular, files such as the full `qrels_annotated.llm_professional_draft.csv`, `pooled_candidates.csv`, `pooled_candidates.jsonl`, raw chunk-bearing query JSONL files, and the full 55MB per-query evaluation JSON are excluded. The compact macro summary CSV, compact query summary CSV, and qrels summary JSON are included instead.

No API keys or `.env.local` files are included.

## Current experiment summary

- Old corpus: six old-version ECB/EBA documents, 1,449 chunks.
- New query source: six new-version ECB/EBA documents, 1,476 chunks.
- Normative filtering: two-stage deontic indicator detection plus LLM deontic classification.
- Accepted new normative chunks: 882.
- Query records: 1,764 (`Q1_LITERAL` and `Q2_HYDE_PRIOR`); `Q3_LITERAL_HYDE_FUSED` is derived by ranking-level RRF fusion.
- Retrieval systems evaluated: A1-A4.
- A5 reranking is planned but not included in the current full A1-A4 evaluation.
- Qrels annotation: LLM professional draft using `gpt-5.1`; not final human-reviewed legal qrels.

## Current headline result

The strongest balanced current setting is `Q3_LITERAL_HYDE_FUSED + A1`. A4 bundling gives the highest broad recall at very large K, but with lower precision and higher token cost, so it should be treated as a candidate-expansion stage that needs an A5 reranker before final use.

## Reproducibility notes

The scripts expect local PDF/chunk artifacts and API keys to be configured outside the repository. Use `.env.local` locally for secrets and do not commit it.

Relevant commands are documented in the report and scripts. The included macro summary CSV is the compact result artifact used in the supervisor report.
