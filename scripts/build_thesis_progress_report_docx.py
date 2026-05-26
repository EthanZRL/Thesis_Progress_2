#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import OrderedDict
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "artifacts/query_side_v4_intended/full_run_2026_05_25"
EVAL_JSON = ARTIFACT_ROOT / "evaluation/evaluation_results.llm_professional_draft.grade2.json"
QRELS_SUMMARY_JSON = ARTIFACT_ROOT / "qrels_pool_depth10/qrels_annotated.llm_professional_draft.summary.json"
OUT_DIR = ROOT / "exports"
OUT_DOCX = OUT_DIR / "thesis_progress_report_supervisor.docx"
OUT_PIPELINE_PNG = OUT_DIR / "thesis_progress_report_pipeline.png"


METRIC_LABELS = OrderedDict(
    [
        ("precision", "Precision@K"),
        ("recall", "Recall@K"),
        ("ndcg", "nDCG@K"),
        ("map", "MAP@K"),
        ("mrr", "MRR@K"),
        ("tok_rel", "Token cost / relevant chunk"),
    ]
)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    qrels = json.loads(QRELS_SUMMARY_JSON.read_text(encoding="utf-8"))
    macro_rows = extract_macro_rows(data)
    build_pipeline_diagram(OUT_PIPELINE_PNG)

    doc = Document()
    configure_document(doc)
    add_title_page(doc)
    add_executive_summary(doc, qrels)
    add_pipeline_visualization(doc)
    add_scope_and_questions(doc)
    add_data_setup(doc, qrels)
    add_methodology(doc)
    add_evaluation_design(doc, qrels)
    add_results_interpretation(doc, macro_rows)
    add_limitations_and_next_steps(doc)
    add_appendix_full_results(doc, macro_rows)
    add_appendix_artifacts(doc)

    doc.save(OUT_DOCX)
    print(OUT_DOCX)
    return 0


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    section.header_distance = Inches(0.45)
    section.footer_distance = Inches(0.45)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Arial"
    set_style_font_name(normal, "Arial")
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(34, 34, 34)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in [
        ("Title", 22, "0B2545", 0, 10),
        ("Subtitle", 12, "4B5563", 0, 10),
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Arial"
        set_style_font_name(style, "Arial")
        style.font.size = Pt(size)
        style.font.color.rgb = rgb(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.text = "Thesis Progress Report | RAG Retrieval for Regulatory Change Analysis"
    header.style = styles["Normal"]
    header.runs[0].font.size = Pt(8)
    header.runs[0].font.color.rgb = RGBColor(100, 116, 139)
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    footer = section.footer.paragraphs[0]
    footer.text = "Draft for supervisor discussion. LLM professional qrels are not final human-reviewed legal judgments."
    footer.runs[0].font.size = Pt(8)
    footer.runs[0].font.color.rgb = RGBColor(100, 116, 139)


def add_title_page(doc: Document) -> None:
    p = doc.add_paragraph()
    p.style = "Title"
    p.add_run("Thesis Progress Report").bold = True

    p = doc.add_paragraph()
    p.style = "Subtitle"
    p.add_run(
        "RAG retrieval for obligation-level regulatory change analysis in ECB/SSM and EBA documents"
    )

    add_key_value_table(
        doc,
        [
            ("Prepared for", "Thesis supervisor review"),
            ("Prepared on", date.today().isoformat()),
            ("Current experiment", "Query-side v4 intended pipeline, full run 2026-05-25"),
            ("Evaluation qrels", "LLM professional draft using gpt-5.1; not final human-reviewed qrels"),
            ("Central objective", "Extremely high recall for comparable prior obligations while controlling irrelevant evidence and token burden."),
        ],
        widths=[1.8, 4.6],
    )

    add_callout(
        doc,
        "Scope boundary",
        "This thesis does not claim to automate final legal change assessment. It evaluates whether retrieval can supply a downstream compliance-analysis agent with sufficiently complete and precise obligation-level evidence from prior ECB and EBA instruments.",
    )
    # Keep the opening section continuous. Some macOS preview engines render
    # explicit page-break controls as a visible square in thumbnails.


def add_executive_summary(doc: Document, qrels: dict) -> None:
    h1(doc, "Executive Summary")
    add_bullets(
        doc,
        [
            "The thesis focuses on the retrieval layer for obligation-level regulatory change analysis. The practical scenario is: a new ECB/EBA document arrives, normative chunks are detected, queries are generated from those chunks, and the system retrieves comparable prior obligations from older instruments.",
            "The current full experiment uses six old-version documents as the searchable prior corpus and six corresponding new-version documents as query sources. The old corpus contains 1,449 chunks; the new query source contains 1,476 chunks.",
            "The experiment produced 882 accepted normative base queries and 1,764 query records because each base query has a literal version and a HyDE prior-obligation version.",
            f"The current qrels pool contains {qrels['row_count']:,} candidate judgments. All rows were annotated as an LLM professional draft, but these labels are still not final human-reviewed legal qrels.",
            "The strongest current setting is Q3_LITERAL_HYDE_FUSED + A1. Q3 improves over literal-only and HyDE-only querying, while A1 remains the strongest ranking baseline under the present implementation.",
            "A4 bundling reaches the highest broad-recall setting at very large K, but it reduces precision, nDCG, MAP, and token efficiency. This supports keeping A4 as a candidate-expansion step that needs an A5 reranker before use as final context.",
        ],
    )


def add_pipeline_visualization(doc: Document) -> None:
    h1(doc, "Pipeline Visualization")
    doc.add_paragraph(
        "The figure below shows the artifact-level pipeline used in the current query-side v4 intended experiment. It separates the new-document query side, the old-corpus retrieval/index side, and the qrels/evaluation side."
    )
    doc.add_picture(str(OUT_PIPELINE_PNG), width=Inches(6.5))
    caption = doc.add_paragraph(
        "Figure 1. Query-side v4 intended pipeline. Current full-run artifact root: artifacts/query_side_v4_intended/full_run_2026_05_25."
    )
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in caption.runs:
        run.font.size = Pt(8.5)
        run.font.italic = True
        run.font.color.rgb = RGBColor(75, 85, 99)


def add_scope_and_questions(doc: Document) -> None:
    h1(doc, "Research Topic, Goal, and Scope")
    doc.add_paragraph(
        "This thesis studies retrieval-augmented generation methods for obligation-level regulatory change analysis across ECB/SSM and EBA documents. The aim is not to decide legal change automatically. The aim is to retrieve the prior obligation-bearing evidence that a downstream compliance-analysis agent or human reviewer needs in order to compare a new obligation against earlier regulatory instruments."
    )
    doc.add_paragraph(
        "The research problem is compliance-risk driven: missing a relevant prior obligation is more dangerous than retrieving a small amount of additional context, but excessive irrelevant context can overload or mislead a downstream LLM. The retrieval design therefore optimises for very high recall while keeping precision, ranking quality, and token burden under control."
    )
    h2(doc, "Working Research Questions")
    add_numbered(
        doc,
        [
            "Can obligation-derived queries from newly released ECB/EBA documents retrieve comparable prior obligation-bearing chunks from older instruments?",
            "Does a HyDE-style hypothetical prior-obligation query improve retrieval over a literal normative chunk query?",
            "Do document-level and section-level metadata paths reduce document-level mismatch and obligation fragmentation, or do they introduce harmful noise?",
            "Can conservative FinSage-style chunk bundling increase recall for obligations whose scope, conditions, exceptions, or supervisory context are split across adjacent chunks?",
            "Can a later reranker preserve the recall gains from multi-path retrieval and bundling while improving precision and token efficiency?",
        ],
    )


def add_data_setup(doc: Document, qrels: dict) -> None:
    h1(doc, "Data and Deployment Simulation")
    doc.add_paragraph(
        "The experiment is intentionally designed around the deployment scenario, not around ad hoc user questions. The new-version documents play the role of newly detected regulatory publications. Their normative chunks trigger query generation. Retrieval is performed only over the old-version corpus, so the system is evaluated on whether it can retrieve comparable prior obligations."
    )
    add_key_value_table(
        doc,
        [
            ("Old corpus", "Six old-version ECB/EBA documents; 1,449 parsed chunks."),
            ("New query source", "Six new-version ECB/EBA documents; 1,476 parsed chunks."),
            ("Normative base queries", "882 accepted new-version normative chunks."),
            ("Query records", "1,764 query records: 882 Q1 literal + 882 Q2 HyDE prior-obligation queries. Q3 is derived by fusing Q1 and Q2 rankings."),
            ("Document summaries", "Six LLM-generated document metadata summaries."),
            ("Section summaries", "306 LLM-generated section metadata summaries."),
            ("Qrels pool", f"{qrels['row_count']:,} pooled old-chunk candidates at pool depth 10."),
            ("Relevance threshold", "grade >= 2 is treated as relevant for retrieval metrics."),
        ],
        widths=[1.9, 4.5],
    )
    h2(doc, "Qrels Unit")
    doc.add_paragraph(
        "Each qrels row judges a candidate old-version chunk against the new normative chunk that generated the query. The label answers: is this old chunk useful evidence for comparing the prior obligation, condition, exception, scope, legal basis, or supervisory context?"
    )


def add_methodology(doc: Document) -> None:
    h1(doc, "Methodology Design")
    h2(doc, "Query Variants: Q1-Q3")
    add_table(
        doc,
        ["Variant", "Query construction", "Purpose", "What it tests"],
        [
            [
                "Q1_LITERAL",
                "Uses the new-version normative chunk itself as the retrieval query.",
                "Keeps the query faithful to the actual source text.",
                "Whether literal normative language is enough to retrieve comparable old obligations.",
            ],
            [
                "Q2_HYDE_PRIOR",
                "Uses an LLM-generated hypothetical prior comparable obligation, generated from the new normative chunk.",
                "Bridges wording differences between new and old instruments.",
                "Whether HyDE helps when the old obligation is expressed differently from the new one.",
            ],
            [
                "Q3_LITERAL_HYDE_FUSED",
                "Currently performs ranking-level Reciprocal Rank Fusion over Q1 and Q2 results.",
                "Combines literal precision with HyDE recall.",
                "Whether literal and hypothetical-prior queries are complementary.",
            ],
        ],
        widths=[1.35, 2.15, 2.0, 2.0],
    )
    add_callout(
        doc,
        "Current Q3 implementation",
        "Q3 is not yet implemented as a FinSage-style path-level union before bundling. It currently fuses completed Q1 and Q2 rankings with RRF. The planned refinement is to run BM25(Q1), dense(Q1), metadata(Q1), dense(Q2), and optionally BM25(Q2), then union/de-duplicate by old_chunk_id before bundling and reranking.",
    )

    h2(doc, "Retrieval Variants: A1-A5")
    add_table(
        doc,
        ["Variant", "Implemented behavior", "Research purpose", "Status"],
        [
            [
                "A1",
                "BM25 + BGE-M3 chunk retrieval fused by Reciprocal Rank Fusion.",
                "Core lexical + semantic baseline over paragraph/list/table chunks.",
                "Implemented and evaluated.",
            ],
            [
                "A2",
                "A1 plus document metadata/document-summary path.",
                "Tests whether document-level metadata reduces document-level retrieval mismatch.",
                "Implemented and evaluated.",
            ],
            [
                "A3",
                "A2 plus section metadata/section-summary path.",
                "Tests whether section-level metadata helps recover obligations split across section context.",
                "Implemented and evaluated.",
            ],
            [
                "A4",
                "A3 plus conservative same-section adjacent chunk bundling.",
                "Tests whether FinSage-style bundling recovers condition, scope, exception, or context chunks adjacent to a retrieved seed.",
                "Implemented and evaluated.",
            ],
            [
                "A5",
                "A4 plus neural or domain reranker, ideally bundle-aware.",
                "Controls precision and token burden after high-recall candidate expansion.",
                "Planned; not included in the current full results.",
            ],
        ],
        widths=[0.65, 2.7, 2.7, 1.25],
    )

    h2(doc, "Current A4 Bundling Mechanism")
    doc.add_paragraph(
        "A4 starts from the A3 ranking. For each selected seed chunk, it considers adjacent chunks in the same document and same parent section. A neighboring chunk may be added if it is adjacent and either semantically similar to the seed chunk or contains condition/exception/scope markers. The intent is conservative recovery of obligation context, not broad uncontrolled expansion."
    )
    add_bullets(
        doc,
        [
            "Current similarity condition: cosine similarity between seed and neighbor embeddings >= 0.78.",
            "Current neighborhood: adjacent chunks in the same section, mainly preceding/following chunks.",
            "Current limitation: because no neural reranker is applied after bundling, A4 often increases recall but hurts precision, ranking quality, and token efficiency.",
        ],
    )


def add_evaluation_design(doc: Document, qrels: dict) -> None:
    h1(doc, "Evaluation Design")
    h2(doc, "Grading Rubric")
    add_table(
        doc,
        ["Grade", "Meaning", "Use in metrics"],
        [
            ["3", "Direct comparable old obligation: same or successor obligation, strong basis for change comparison.", "Relevant"],
            ["2", "Same obligation family or important condition, scope, exception, legal basis, or detail.", "Relevant"],
            ["1", "Useful background or supervisory context, but not enough for direct obligation comparison.", "Not relevant at threshold 2"],
            ["0", "Not useful for comparing the new normative chunk.", "Not relevant"],
        ],
        widths=[0.7, 4.7, 1.6],
    )
    h2(doc, "Qrels Annotation Status")
    add_key_value_table(
        doc,
        [
            ("Annotation method", qrels["method"]),
            ("Annotator label", qrels["annotator"]),
            ("Status", qrels["status"]),
            ("Rows annotated", f"{qrels['annotated_row_count']:,} / {qrels['row_count']:,}"),
            ("Grade distribution", format_counts(qrels["grade_counts"])),
            ("Relevant rows at grade >= 2", f"{int(qrels['grade_counts']['2']) + int(qrels['grade_counts']['3']):,}"),
        ],
        widths=[2.0, 4.4],
    )
    add_callout(
        doc,
        "Interpretation caution",
        "The auxiliary evidence_role and change_relation labels are useful diagnostics, but they should not be treated as final legal change classification. Final legal assessment still requires a downstream comparison agent and/or human legal review.",
    )

    h2(doc, "Metrics")
    add_table(
        doc,
        ["Metric", "Meaning", "Why it matters for this thesis"],
        [
            ["Precision@K", "Share of top-K retrieved chunks judged relevant.", "Controls irrelevant evidence and downstream LLM overload."],
            ["Recall@K", "Share of all judged relevant chunks recovered in top K.", "Primary safety metric: missed regulatory evidence is the main risk."],
            ["nDCG@K", "Ranking quality with higher weight on relevant chunks appearing earlier.", "Tests whether the best evidence appears early enough for generation."],
            ["MAP@K", "Average precision across relevant hits up to K.", "Measures both retrieval coverage and ranking order."],
            ["MRR@K", "Reciprocal rank of the first relevant result.", "Measures whether at least one useful evidence chunk is found immediately."],
            ["Context precision/recall", "Context-level relevance measures over retrieved chunks.", "Evaluates evidence quality as context for downstream analysis."],
            ["Token cost / relevant chunk", "Estimated context tokens consumed per relevant retrieved chunk.", "Measures evidence efficiency and LLM cost burden."],
        ],
        widths=[1.35, 2.55, 3.0],
    )


def add_results_interpretation(doc: Document, rows: list[dict]) -> None:
    h1(doc, "Current Results and Interpretation")
    add_callout(
        doc,
        "Headline finding",
        "Q3_LITERAL_HYDE_FUSED + A1 is the strongest current balanced setting. It provides the best precision, nDCG, MAP, and MRR at most K values, while maintaining strong recall. A4 gives the highest very-large-K recall but currently pays for it with lower precision and much higher token burden.",
    )

    h2(doc, "Best Setting by Metric and K")
    best_rows = build_best_by_k(rows)
    add_table(
        doc,
        ["K", "Best precision", "Best recall", "Best nDCG", "Best MAP", "Best MRR", "Lowest token/relevant"],
        best_rows,
        widths=[0.45, 1.35, 1.35, 1.35, 1.35, 1.35, 1.55],
        font_size=8.5,
    )

    h2(doc, "Main Comparison: Q3 Across A1-A4")
    q3_core = [r for r in rows if r["query_variant"] == "Q3_LITERAL_HYDE_FUSED" and r["k"] in {10, 20, 50, 100, 200}]
    add_table(
        doc,
        ["K", "System", "P@K", "R@K", "nDCG", "MAP", "MRR", "Tok/rel"],
        [result_row(r) for r in q3_core],
        widths=[0.45, 0.8, 0.75, 0.75, 0.75, 0.75, 0.75, 0.95],
        font_size=8.5,
    )

    h2(doc, "Interpretation")
    add_bullets(
        doc,
        [
            "Query-side design matters: Q3 consistently improves over Q1 and Q2 in the strongest A1 setting. This means literal new-obligation wording and HyDE-style hypothetical prior-obligation wording are complementary.",
            "A1 is currently the strongest final ranking baseline. It combines exact regulatory terminology from BM25 with BGE-M3 semantic matching and avoids the extra noise introduced by metadata paths.",
            "A2 and A3 currently underperform A1. This does not prove that metadata retrieval is useless; it shows that the current equal-weight fusion of document and section metadata is too noisy for final ranking.",
            "A4 increases broad recall, especially at high K, but degrades precision, nDCG, MAP, MRR, and token efficiency. This means bundling should be treated as candidate expansion that needs a reranker before final generation.",
            "The current evidence-role distribution shows that many retrieved chunks are background, supervisory context, scope, or condition evidence rather than direct old obligations. This is important because regulatory change analysis often requires supporting evidence, but it also increases the need for careful reranking and context budgeting.",
        ],
    )


def add_limitations_and_next_steps(doc: Document) -> None:
    h1(doc, "Limitations and Next Steps")
    h2(doc, "Current Limitations")
    add_bullets(
        doc,
        [
            "The qrels are an LLM professional draft. They are suitable for rapid experimental iteration, but final thesis claims require human spot-checking and ideally a frozen human-reviewed qrels subset.",
            "The qrels pool depth is 10, so judgments are strongest for comparing the currently pooled candidates. Larger candidate spaces may reveal additional relevant chunks.",
            "A1-A4 currently do not use a neural cross-encoder reranker. Reciprocal Rank Fusion and bundling are retrieval-side mechanisms, not relevance re-ranking models.",
            "Q3 currently fuses completed Q1 and Q2 rankings. It does not yet implement a FinSage-style path-level union and de-duplication before bundling.",
            "The current metadata paths appear too noisy as ranking signals. They may be better used as candidate recall/provenance paths feeding a later reranker.",
        ],
    )
    h2(doc, "Recommended Refinement Plan")
    add_numbered(
        doc,
        [
            "Create a low-cost 25-query evaluation subset from new-version normative chunks, with qrels over old-version chunks, to allow faster iteration and human review.",
            "Refactor Q3 into path-level candidate generation: BM25(Q1), dense(Q1), document metadata(Q1), section metadata(Q1), dense(Q2), and optionally BM25(Q2).",
            "Union and de-duplicate all retrieval-path outputs by old_chunk_id before bundling, while preserving provenance such as found_by, path ranks, and path scores.",
            "Apply conservative same-section bundling after de-duplication, then evaluate A4 as candidate expansion rather than final ranking.",
            "Add A5 with a cross-encoder or BGE reranker, preferably bundle-aware, and compare A1-A4 with and without reranking.",
            "Human-review a stratified qrels sample, especially grade 1/2 borderline rows and high-impact change_relation categories such as expanded, narrowed, replaced, and reinterpreted.",
        ],
    )


def add_appendix_full_results(doc: Document, rows: list[dict]) -> None:
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)

    h1(doc, "Appendix A: Complete Macro Results")
    doc.add_paragraph(
        "All metrics below use relevance threshold grade >= 2. A crown marks the best value within each K across all query variants and systems. For token cost per relevant chunk, lower is better."
    )
    for k in sorted({r["k"] for r in rows}):
        h2(doc, f"K = {k}")
        sub = [r for r in rows if r["k"] == k]
        best = best_values_for_k(sub)
        table_rows = []
        for r in sub:
            table_rows.append(
                [
                    r["query_variant"].replace("_", " "),
                    r["system"],
                    crown(fmt3(r["precision"]), r["precision"], best["precision"]),
                    crown(fmt3(r["recall"]), r["recall"], best["recall"]),
                    crown(fmt3(r["ndcg"]), r["ndcg"], best["ndcg"]),
                    crown(fmt3(r["map"]), r["map"], best["map"]),
                    crown(fmt3(r["mrr"]), r["mrr"], best["mrr"]),
                    crown(fmt0(r["tok_rel"]), r["tok_rel"], best["tok_rel"], lower=True),
                ]
            )
        add_table(
            doc,
            ["Query", "System", "P@K", "R@K", "nDCG", "MAP", "MRR", "Tok/rel"],
            table_rows,
            widths=[1.6, 0.7, 0.72, 0.72, 0.72, 0.72, 0.72, 0.85],
            font_size=7.5,
        )


def add_appendix_artifacts(doc: Document) -> None:
    h1(doc, "Appendix B: Reproducibility Artifacts")
    add_key_value_table(
        doc,
        [
            ("Artifact root", str(ARTIFACT_ROOT.relative_to(ROOT))),
            ("Evaluation JSON", str(EVAL_JSON.relative_to(ROOT))),
            ("Qrels CSV", "artifacts/query_side_v4_intended/full_run_2026_05_25/qrels_pool_depth10/qrels_annotated.llm_professional_draft.csv"),
            ("Qrels summary", str(QRELS_SUMMARY_JSON.relative_to(ROOT))),
            ("Old chunks", "artifacts/query_side_v4_intended/full_run_2026_05_25/old_corpus/chunks.jsonl"),
            ("New chunks", "artifacts/query_side_v4_intended/full_run_2026_05_25/new_query_source/chunks.jsonl"),
            ("Queries", "artifacts/query_side_v4_intended/full_run_2026_05_25/queries/new_normative_queries.jsonl"),
            ("Retrieval matrix", "artifacts/query_side_v4_intended/full_run_2026_05_25/retrieval_matrix/"),
        ],
        widths=[1.8, 7.5],
        font_size=8,
    )


def build_pipeline_diagram(path: Path) -> None:
    width, height = 2600, 1600
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_title = load_font(58, bold=True)
    font_lane = load_font(34, bold=True)
    font_box = load_font(30, bold=True)
    font_small = load_font(24)

    colors = {
        "title": "#0B2545",
        "blue": "#DCEBFA",
        "blue_border": "#2E74B5",
        "green": "#E2F4EA",
        "green_border": "#2E7D50",
        "gold": "#FFF3CD",
        "gold_border": "#B7791F",
        "gray": "#F3F4F6",
        "gray_border": "#64748B",
        "ink": "#111827",
        "muted": "#4B5563",
    }

    draw.text((80, 55), "Artifact-Level Pipeline: Query-Side v4 Intended Experiment", fill=colors["title"], font=font_title)
    draw.text((82, 130), "Goal: retrieve comparable prior ECB/EBA obligation evidence from old-version chunks when new-version normative chunks arrive.", fill=colors["muted"], font=font_small)

    lane_specs = [
        (70, 195, 2530, 580, "1. New-document query side", "#EFF6FF"),
        (70, 620, 2530, 1010, "2. Old-corpus retrieval and indexing side", "#F0FDF4"),
        (70, 1050, 2530, 1500, "3. Qrels and evaluation side", "#FFFBEB"),
    ]
    for x1, y1, x2, y2, label, fill in lane_specs:
        draw.rounded_rectangle((x1, y1, x2, y2), radius=28, fill=fill, outline="#CBD5E1", width=3)
        draw.text((x1 + 28, y1 + 18), label, fill=colors["title"], font=font_lane)

    # New query side
    box(draw, (120, 300, 490, 500), "New-version docs", "6 newly released versions\n1,476 chunks", colors["blue"], colors["blue_border"], font_box, font_small)
    box(draw, (590, 300, 980, 500), "Preprocess", "Canonical chunk IDs\nNo duplicate chunk_id", colors["blue"], colors["blue_border"], font_box, font_small)
    box(draw, (1080, 300, 1540, 500), "Normative filtering", "Deontic relevance\n882 base queries", colors["blue"], colors["blue_border"], font_box, font_small)
    box(draw, (1660, 260, 2030, 420), "Q1 literal", "New normative chunk\nas query", colors["blue"], colors["blue_border"], font_box, font_small)
    box(draw, (1660, 440, 2030, 560), "Q2 HyDE", "Hypothetical prior\ncomparable obligation", colors["blue"], colors["blue_border"], font_box, font_small)
    box(draw, (2140, 330, 2480, 500), "Q3 fusion", "RRF(Q1 ranking,\nQ2 ranking)", colors["blue"], colors["blue_border"], font_box, font_small)
    arrow(draw, (490, 400), (590, 400), colors["blue_border"])
    arrow(draw, (980, 400), (1080, 400), colors["blue_border"])
    arrow(draw, (1540, 400), (1660, 340), colors["blue_border"])
    arrow(draw, (1540, 400), (1660, 500), colors["blue_border"])
    arrow(draw, (2030, 340), (2140, 395), colors["blue_border"])
    arrow(draw, (2030, 500), (2140, 425), colors["blue_border"])

    # Old corpus side
    box(draw, (120, 720, 500, 900), "Old-version corpus", "6 prior versions\n1,449 chunks", colors["green"], colors["green_border"], font_box, font_small)
    box(draw, (610, 700, 1010, 920), "Chunk index", "BM25 lexical path\nBGE-M3 dense path", colors["green"], colors["green_border"], font_box, font_small)
    box(draw, (1080, 700, 1480, 920), "Document index", "Document type, issuer,\ndate, LLM summary", colors["green"], colors["green_border"], font_box, font_small)
    box(draw, (1550, 700, 1950, 920), "Section index", "Heading path +\nsection summary", colors["green"], colors["green_border"], font_box, font_small)
    box(draw, (2050, 680, 2480, 950), "A1-A4 retrieval matrix", "A1: chunk BM25 + BGE-M3\nA2: + document metadata\nA3: + section metadata\nA4: + conservative bundling", colors["green"], colors["green_border"], font_box, font_small)
    arrow(draw, (500, 810), (610, 810), colors["green_border"])
    arrow(draw, (1010, 810), (2050, 755), colors["green_border"])
    arrow(draw, (1480, 810), (2050, 820), colors["green_border"])
    arrow(draw, (1950, 810), (2050, 885), colors["green_border"])
    arrow(draw, (2310, 500), (2310, 680), colors["gray_border"])

    # Evaluation side
    box(draw, (120, 1160, 540, 1360), "Pooled candidates", "Pool depth 10\n31,351 candidate rows", colors["gold"], colors["gold_border"], font_box, font_small)
    box(draw, (650, 1160, 1100, 1360), "Professional draft qrels", "gpt-5.1 annotation\ngrade 0/1/2/3", colors["gold"], colors["gold_border"], font_box, font_small)
    box(draw, (1210, 1160, 1700, 1360), "Evaluation", "P@K, R@K, nDCG,\nMAP, MRR, token burden", colors["gold"], colors["gold_border"], font_box, font_small)
    box(draw, (1810, 1120, 2480, 1400), "Current headline", "Best balanced setting:\nQ3_LITERAL_HYDE_FUSED + A1\nA4 highest very-large-K recall,\nbut needs A5 reranker", colors["gray"], colors["gray_border"], font_box, font_small)
    arrow(draw, (2265, 950), (330, 1160), colors["gold_border"])
    arrow(draw, (540, 1260), (650, 1260), colors["gold_border"])
    arrow(draw, (1100, 1260), (1210, 1260), colors["gold_border"])
    arrow(draw, (1700, 1260), (1810, 1260), colors["gold_border"])

    draw.text((82, 1530), "Note: A5 reranking is planned, not included in the current full A1-A4 evaluation.", fill=colors["muted"], font=font_small)
    img.save(path)


def box(draw, xy, title, body, fill, outline, font_title, font_body) -> None:
    draw.rounded_rectangle(xy, radius=20, fill=fill, outline=outline, width=4)
    x1, y1, x2, _ = xy
    draw.text((x1 + 28, y1 + 22), title, fill="#111827", font=font_title)
    lines = body.split("\n")
    y = y1 + 78
    for line in lines:
        draw.text((x1 + 28, y), line, fill="#374151", font=font_body)
        y += 34


def arrow(draw, start, end, color) -> None:
    draw.line((start, end), fill=color, width=6)
    sx, sy = start
    ex, ey = end
    # Simple directional arrowhead.
    import math

    angle = math.atan2(ey - sy, ex - sx)
    size = 18
    points = [
        (ex, ey),
        (ex - size * math.cos(angle - 0.45), ey - size * math.sin(angle - 0.45)),
        (ex - size * math.cos(angle + 0.45), ey - size * math.sin(angle + 0.45)),
    ]
    draw.polygon(points, fill=color)


def load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def extract_macro_rows(data: dict) -> list[dict]:
    rows: list[dict] = []
    for k_str, payload in data["by_k"].items():
        k = int(k_str)
        for query_variant, systems in payload["macro_by_variant_system"].items():
            for system, metrics in systems.items():
                rows.append(
                    {
                        "k": k,
                        "query_variant": query_variant,
                        "system": system,
                        "precision": metrics[f"precision_at_{k}"],
                        "recall": metrics[f"recall_at_{k}"],
                        "ndcg": metrics[f"ndcg_at_{k}"],
                        "mrr": metrics[f"mrr_at_{k}"],
                        "map": metrics[f"map_at_{k}"],
                        "context_precision": metrics[f"context_precision_at_{k}"],
                        "context_recall": metrics[f"context_recall_at_{k}"],
                        "tok_rel": metrics["token_cost_per_relevant_chunk"],
                        "evaluated_query_count": metrics["evaluated_query_count"],
                    }
                )
    return rows


def build_best_by_k(rows: list[dict]) -> list[list[str]]:
    table_rows = []
    for k in sorted({r["k"] for r in rows}):
        sub = [r for r in rows if r["k"] == k]
        best = {}
        for metric in ["precision", "recall", "ndcg", "map", "mrr"]:
            winner = max(sub, key=lambda r: r[metric])
            best[metric] = f"{fmt3(winner[metric])} 👑 ({winner['query_variant'].replace('_', ' ')}/{winner['system']})"
        token_winner = min(sub, key=lambda r: r["tok_rel"])
        best["tok_rel"] = f"{fmt0(token_winner['tok_rel'])} 👑 ({token_winner['query_variant'].replace('_', ' ')}/{token_winner['system']})"
        table_rows.append([str(k), best["precision"], best["recall"], best["ndcg"], best["map"], best["mrr"], best["tok_rel"]])
    return table_rows


def best_values_for_k(rows: list[dict]) -> dict[str, float]:
    return {
        "precision": max(r["precision"] for r in rows),
        "recall": max(r["recall"] for r in rows),
        "ndcg": max(r["ndcg"] for r in rows),
        "map": max(r["map"] for r in rows),
        "mrr": max(r["mrr"] for r in rows),
        "tok_rel": min(r["tok_rel"] for r in rows),
    }


def result_row(r: dict) -> list[str]:
    return [
        str(r["k"]),
        r["system"],
        fmt3(r["precision"]),
        fmt3(r["recall"]),
        fmt3(r["ndcg"]),
        fmt3(r["map"]),
        fmt3(r["mrr"]),
        fmt0(r["tok_rel"]),
    ]


def h1(doc: Document, text: str) -> None:
    doc.add_heading(text, level=1)


def h2(doc: Document, text: str) -> None:
    doc.add_heading(text, level=2)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)
        set_paragraph_spacing(p, after=5)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)
        set_paragraph_spacing(p, after=5)


def add_callout(doc: Document, title: str, body: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_width(table, Inches(6.5))
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F4F6F9")
    set_cell_margins(cell, top=120, bottom=120, start=160, end=160)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(title)
    run.font.name = "Arial"
    run.bold = True
    run.font.color.rgb = RGBColor(31, 77, 120)
    p2 = cell.add_paragraph(body)
    p2.paragraph_format.space_after = Pt(0)
    for para in cell.paragraphs:
        for run in para.runs:
            run.font.size = Pt(10)
    doc.add_paragraph()


def add_key_value_table(doc: Document, pairs: list[tuple[str, str]], widths: list[float], font_size: float = 9.5) -> None:
    add_table(doc, ["Field", "Value"], [[a, b] for a, b in pairs], widths=widths, font_size=font_size)


def add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    font_size: float = 9.0,
) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    total_width = sum(widths)
    set_table_width(table, Inches(total_width))
    for idx, width in enumerate(widths):
        set_column_width(table, idx, Inches(width))

    header_cells = table.rows[0].cells
    for i, label in enumerate(headers):
        cell = header_cells[i]
        set_cell_shading(cell, "F2F4F7")
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(label)
        run.font.name = "Arial"
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(17, 24, 39)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    repeat_table_header(table.rows[0])

    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cell = cells[i]
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 and len(value) < 28 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(value))
            run.font.name = "Arial"
            run.font.size = Pt(font_size)
            run.font.color.rgb = RGBColor(34, 34, 34)
    doc.add_paragraph()


def set_paragraph_spacing(p, after: float = 6) -> None:
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.10


def set_table_width(table, width) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(int(width.inches * 1440)))


def set_column_width(table, col_idx: int, width) -> None:
    for row in table.rows:
        cell = row.cells[col_idx]
        cell.width = width
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_w = tc_pr.find(qn("w:tcW"))
        if tc_w is None:
            tc_w = OxmlElement("w:tcW")
            tc_pr.append(tc_w)
        tc_w.set(qn("w:type"), "dxa")
        tc_w.set(qn("w:w"), str(int(width.inches * 1440)))


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def rgb(hex_value: str) -> RGBColor:
    hex_value = hex_value.strip("#")
    return RGBColor(int(hex_value[0:2], 16), int(hex_value[2:4], 16), int(hex_value[4:6], 16))


def set_style_font_name(style, font_name: str) -> None:
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for key in ("ascii", "hAnsi", "cs", "eastAsia"):
        r_fonts.set(qn(f"w:{key}"), font_name)


def format_counts(counts: dict) -> str:
    return ", ".join(f"{key}: {int(value):,}" for key, value in sorted(counts.items(), key=lambda item: str(item[0])))


def fmt3(value: float) -> str:
    return f"{value:.3f}"


def fmt0(value: float) -> str:
    return f"{value:.0f}"


def crown(text: str, value: float, best: float, lower: bool = False) -> str:
    if abs(value - best) < 1e-12:
        return f"{text} 👑"
    return text


if __name__ == "__main__":
    raise SystemExit(main())
