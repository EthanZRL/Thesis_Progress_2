#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


DOCX_PATH = Path("exports/thesis_progress_report_supervisor.docx")
CAPTION_PREFIX = "Figure 1. Query-side v4 intended pipeline."
SECTION_TITLE = "Two-Stage Normative Filtering and LLM Deontic Classification"


def main() -> int:
    doc = Document(DOCX_PATH)
    if any(p.text.strip() == SECTION_TITLE for p in doc.paragraphs):
        print("section already present")
        return 0

    caption = _find_caption(doc)
    cursor = caption

    cursor = insert_paragraph_after(cursor, "")
    cursor = insert_paragraph_after(cursor, SECTION_TITLE, style="Heading 2")
    cursor = insert_paragraph_after(
        cursor,
        "Normative query generation in the current experiment is deliberately lighter than full structured obligation extraction. "
        "It identifies new-version chunks that are likely to contain normative regulatory content, classifies their deontic role, "
        "and produces retrieval queries for comparable prior evidence. It does not extract a full actor + modality + action + object + condition + deadline obligation frame.",
    )

    rows = [
        [
            "Input",
            "New-version chunks only",
            "The classifier scans the 1,476 chunks produced from the six new-version documents. The old-version corpus is not filtered here; it remains the retrieval target.",
        ],
        [
            "Stage 1",
            "Deontic indicator candidate detection",
            "Regex word-boundary matching checks for indicators such as shall, should, must, is/are required to, is/are expected to, prohibited, may, and permitted. Chunks without indicators are skipped before any LLM call.",
        ],
        [
            "Stage 2",
            "LLM deontic classification",
            "Candidate chunks are sent to the UvA LLM proxy using gpt-4.1-nano. The LLM returns strict JSON: is_normative, deontic_class, literal_query, hyde_prior_obligation, and rationale.",
        ],
        [
            "Acceptance rule",
            "Normative yes + valid class + non-empty queries",
            "A chunk is accepted only when is_normative is true, the class is not NON_APPLICABLE, and both Q1 literal and Q2 HyDE prior-obligation query texts are present.",
        ],
        [
            "Output",
            "One base query becomes Q1 and Q2",
            "882 accepted normative chunks produce 1,764 query records: 882 Q1_LITERAL records and 882 Q2_HYDE_PRIOR records. Q3 is later derived by fusing Q1 and Q2 rankings.",
        ],
    ]
    table = insert_table_after(cursor, ["Step", "Mechanism", "Current implementation"], rows, widths=[1.05, 2.05, 3.4])
    cursor = table

    cursor = insert_paragraph_after(cursor, "Current run counts:", style=None)
    cursor.runs[0].bold = True
    for item in [
        "1,476 new-version chunks were evaluated.",
        "553 chunks were skipped because no deontic indicator was detected.",
        "41 indicator-matched chunks were rejected by the LLM as non-normative.",
        "882 chunks were accepted as normative query sources.",
        "Accepted deontic classes were mostly RECOMMENDATION, followed by OBLIGATION, PROHIBITION, SUPERVISORY_EXPECTATION, and PERMISSION.",
    ]:
        cursor = insert_paragraph_after(cursor, item, style="List Bullet")

    cursor = insert_paragraph_after(
        cursor,
        "Limitation: this design can miss normative chunks that do not contain one of the current deontic indicators, and it currently depends on LLM JSON normalization. One observed typo, SUPERISORY_EXPECTATION, should be fixed later with stricter schema validation.",
    )

    doc.save(DOCX_PATH)
    print(DOCX_PATH)
    return 0


def _find_caption(doc: Document):
    for p in doc.paragraphs:
        if p.text.strip().startswith(CAPTION_PREFIX):
            return p
    raise RuntimeError("Could not find pipeline figure caption insertion point.")


def insert_paragraph_after(anchor, text: str, style: str | None = None):
    new_p = OxmlElement("w:p")
    if hasattr(anchor, "_p"):
        anchor._p.addnext(new_p)
    elif hasattr(anchor, "_tbl"):
        anchor._tbl.addnext(new_p)
    else:
        raise TypeError(f"Unsupported anchor type for paragraph insertion: {type(anchor)!r}")
    paragraph = anchor._parent.add_paragraph()
    paragraph._p = new_p
    paragraph._element = new_p
    if style:
        paragraph.style = style
    if text:
        run = paragraph.add_run(text)
        run.font.name = "Arial"
        run.font.size = Pt(10.5)
        run.font.color.rgb = RGBColor(34, 34, 34)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.10
    return paragraph


def insert_table_after(anchor, headers: list[str], rows: list[list[str]], widths: list[float]):
    doc = anchor._parent
    table = doc.add_table(rows=1, cols=len(headers), width=Inches(sum(widths)))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    set_table_width(table, Inches(sum(widths)))
    for idx, width in enumerate(widths):
        set_column_width(table, idx, Inches(width))

    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        set_cell_shading(cell, "F2F4F7")
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(header)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(17, 24, 39)

    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cell = cells[idx]
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(value)
            run.font.name = "Arial"
            run.font.size = Pt(8.2)
            run.font.color.rgb = RGBColor(34, 34, 34)

    anchor._p.addnext(table._tbl)
    return table


def set_table_width(table, width) -> None:
    tbl_pr = table._tbl.tblPr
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
    tc_pr = cell._tc.get_or_add_tcPr()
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


if __name__ == "__main__":
    raise SystemExit(main())
