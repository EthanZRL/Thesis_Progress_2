#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from query_side_v4 import ensure_large_csv_field_limit  # noqa: E402


ANNOTATOR = "AI-assisted draft (Codex); not final human-reviewed qrels"

STOPWORDS = {
    "a",
    "about",
    "above",
    "across",
    "after",
    "all",
    "also",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "between",
    "by",
    "can",
    "could",
    "due",
    "each",
    "for",
    "from",
    "has",
    "have",
    "having",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "may",
    "more",
    "not",
    "of",
    "on",
    "or",
    "other",
    "over",
    "such",
    "that",
    "the",
    "their",
    "these",
    "this",
    "those",
    "to",
    "under",
    "was",
    "were",
    "when",
    "where",
    "which",
    "while",
    "with",
    "within",
    "would",
}

NORMATIVE_PATTERNS = (
    r"\bshall\b",
    r"\bshould\b",
    r"\bmust\b",
    r"\brequired\b",
    r"\brequirements?\b",
    r"\bexpected\b",
    r"\bobligation\b",
    r"\bprohibit(?:ed|ion)?\b",
    r"\bpermission\b",
    r"\bapproval\b",
    r"\bnotify\b",
    r"\bsubmit\b",
    r"\bensure\b",
    r"\bapply\b",
    r"\bcomply\b",
)

CONDITION_PATTERNS = (
    r"\bwhere\b",
    r"\bwhen\b",
    r"\bif\b",
    r"\bunless\b",
    r"\bexcept\b",
    r"\bsubject to\b",
    r"\bprovided that\b",
    r"\bthreshold\b",
    r"\bcriteria\b",
    r"\bcondition\b",
    r"\bpercentage\b",
    r"\bminimum\b",
    r"\bmaximum\b",
    r"\b\d+(?:\.\d+)?\s?%",
)

LEGAL_PATTERNS = (
    r"\barticle\s+\d+",
    r"\bregulation\s+\(eu\)",
    r"\bdirective\s+\d{4}/\d+",
    r"\bcrr\b",
    r"\bcrd\b",
    r"\brts\b",
    r"\bits\b",
    r"\bdelegated regulation\b",
    r"\bimplementing regulation\b",
)

SCOPE_PATTERNS = (
    r"\bscope\b",
    r"\bapply to\b",
    r"\bapplies to\b",
    r"\bapplicable\b",
    r"\binstitutions?\b",
    r"\bcompetent authorit(?:y|ies)\b",
    r"\bsignificant institutions?\b",
    r"\bsupervised entit(?:y|ies)\b",
    r"\bparent undertaking\b",
    r"\bsubsidiar",
)

DEFINITION_PATTERNS = (
    r"\bmeans\b",
    r"\bdefined as\b",
    r"\bdefinition\b",
    r"\brefers to\b",
    r"\bfor the purposes of\b",
)

SUPERVISORY_PATTERNS = (
    r"\bsupervisory priorit",
    r"\bsrep\b",
    r"\bjst\b",
    r"\bon-site inspection",
    r"\bsupervisory activities\b",
    r"\bsupervisory measures\b",
    r"\bremediation\b",
    r"\bsupervisory expectation",
)

FAMILY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "credit_risk_adjustments": (
        "credit risk adjustment",
        "credit risk adjustments",
        "specific credit risk adjustment",
        "specific credit risk adjustments",
        "general credit risk adjustment",
        "general credit risk adjustments",
        "defaulted exposure",
        "exposures in default",
        "non-performing loan",
        "non-performing exposure",
        "npl",
        "asset quality",
        "provisioning",
        "write-off",
        "standardised approach",
        "irb approach",
        "own funds",
        "expected loss",
        "credit risk",
        "cra",
    ),
    "esg_risk_guidelines": (
        "esg",
        "environmental",
        "social and governance",
        "climate",
        "transition risk",
        "physical risk",
        "environmental risk",
        "scenario analysis",
        "materiality assessment",
        "transition plan",
        "greenwashing",
    ),
    "internal_governance": (
        "internal governance",
        "management body",
        "risk culture",
        "internal control",
        "internal audit",
        "compliance function",
        "risk management function",
        "conflicts of interest",
        "three lines",
        "remuneration",
        "diversity",
    ),
    "supervisory_priorities": (
        "supervisory priorities",
        "priority",
        "priorities",
        "supervisory focus",
        "risk assessment",
        "vulnerabilities",
        "resilience",
        "banks' ability",
        "supervised banks",
    ),
    "annual_supervisory_activities": (
        "annual report",
        "supervisory activities",
        "supervisory measures",
        "supervisory findings",
        "srep",
        "on-site inspections",
        "remediation",
        "joint supervisory teams",
    ),
    "internal_models": (
        "internal model",
        "internal models",
        "model change",
        "model changes",
        "irb",
        "rating system",
        "roll-out",
        "permanent partial use",
        "model risk",
        "validation",
        "default definition",
        "machine learning",
        "counterparty credit risk",
    ),
    "ict_operational_resilience": (
        "ict",
        "cyber",
        "cybersecurity",
        "operational resilience",
        "outsourcing",
        "third-party",
        "dora",
        "data quality",
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create a conservative AI-assisted draft annotation for query-side v4 qrels."
    )
    parser.add_argument(
        "--input-csv",
        default="artifacts/query_side_v4/qrels_pool_depth10/annotation_template.csv",
    )
    parser.add_argument(
        "--output-csv",
        default="artifacts/query_side_v4/qrels_pool_depth10/qrels_annotated.ai_draft.csv",
    )
    parser.add_argument(
        "--summary-json",
        default="artifacts/query_side_v4/qrels_pool_depth10/qrels_annotated.ai_draft.summary.json",
    )
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args(argv)

    ensure_large_csv_field_limit()
    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    summary_json = Path(args.summary_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    grade_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    row_count = 0

    with input_csv.open(encoding="utf-8", newline="") as input_handle:
        reader = csv.DictReader(input_handle)
        if not reader.fieldnames:
            raise ValueError(f"{input_csv} has no CSV header")
        fieldnames = list(reader.fieldnames)
        with output_csv.open("w", encoding="utf-8", newline="") as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                row_count += 1
                if args.max_rows is not None and row_count > args.max_rows:
                    break
                decision = annotate_row(row)
                row["grade"] = str(decision["grade"])
                row["evidence_role"] = decision["evidence_role"]
                row["change_relation"] = decision["change_relation"]
                row["annotator"] = ANNOTATOR
                row["notes"] = decision["notes"]
                writer.writerow(row)
                grade_counts[row["grade"]] += 1
                role_counts[row["evidence_role"]] += 1
                relation_counts[row["change_relation"]] += 1

    summary = {
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "row_count": row_count if args.max_rows is None else min(row_count - 1, args.max_rows),
        "annotator": ANNOTATOR,
        "status": "AI-assisted draft only; not final human-reviewed qrels.",
        "method": "Conservative rule-based draft using document-family, topic, lexical, normative, legal, scope, condition, and supervisory-context signals.",
        "grade_counts": dict(sorted(grade_counts.items())),
        "evidence_role_counts": dict(sorted(role_counts.items())),
        "change_relation_counts": dict(sorted(relation_counts.items())),
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def annotate_row(row: dict[str, Any]) -> dict[str, Any]:
    new_text = normalize_space(str(row.get("new_chunk_text", "")))
    old_text = normalize_space(str(row.get("old_chunk_text", "")))
    new_doc_id = str(row.get("new_doc_id", ""))
    old_doc_id = str(row.get("old_doc_id", ""))

    new_lower = new_text.lower()
    old_lower = old_text.lower()
    combined_new = f"{new_doc_id} {new_lower}"
    combined_old = f"{old_doc_id} {old_lower}"

    new_tokens = content_tokens(new_lower)
    old_tokens = content_tokens(old_lower)
    overlap_terms = sorted(new_tokens & old_tokens)
    containment = len(overlap_terms) / max(1, min(len(new_tokens), len(old_tokens)))
    jaccard = len(overlap_terms) / max(1, len(new_tokens | old_tokens))

    new_families = detect_families(combined_new)
    old_families = detect_families(combined_old)
    shared_families = sorted(new_families & old_families)
    direct_family = infer_doc_family(new_doc_id) == infer_doc_family(old_doc_id)
    normative_old = count_patterns(old_lower, NORMATIVE_PATTERNS)
    normative_new = count_patterns(new_lower, NORMATIVE_PATTERNS)
    legal_old = count_patterns(old_lower, LEGAL_PATTERNS)
    condition_old = count_patterns(old_lower, CONDITION_PATTERNS)
    scope_old = count_patterns(old_lower, SCOPE_PATTERNS)
    definition_old = count_patterns(old_lower, DEFINITION_PATTERNS)
    supervisory_old = count_patterns(old_lower, SUPERVISORY_PATTERNS)
    source_count = count_sources(str(row.get("pooled_from_systems", "")))

    grade = decide_grade(
        direct_family=direct_family,
        shared_family_count=len(shared_families),
        containment=containment,
        jaccard=jaccard,
        normative_old=normative_old,
        normative_new=normative_new,
        legal_old=legal_old,
        supervisory_old=supervisory_old,
        source_count=source_count,
    )
    role = decide_role(
        grade=grade,
        old_doc_family=infer_doc_family(old_doc_id),
        normative_old=normative_old,
        legal_old=legal_old,
        condition_old=condition_old,
        scope_old=scope_old,
        definition_old=definition_old,
        supervisory_old=supervisory_old,
    )
    relation = decide_relation(
        grade=grade,
        role=role,
        direct_family=direct_family,
        shared_family_count=len(shared_families),
        normative_old=normative_old,
    )

    top_terms = ", ".join(overlap_terms[:8]) if overlap_terms else "none"
    family_note = ",".join(shared_families) if shared_families else "none"
    notes = (
        "AI-assisted draft only; not final human-reviewed qrels. "
        f"grade={grade}; family_direct={direct_family}; shared_families={family_note}; "
        f"token_containment={containment:.3f}; token_jaccard={jaccard:.3f}; "
        f"old_normative_hits={normative_old}; old_legal_hits={legal_old}; "
        f"pooled_systems={source_count}; overlap_terms={top_terms}. "
        "Requires compliance/legal human review before use as final qrels."
    )
    return {"grade": grade, "evidence_role": role, "change_relation": relation, "notes": notes}


def decide_grade(
    *,
    direct_family: bool,
    shared_family_count: int,
    containment: float,
    jaccard: float,
    normative_old: int,
    normative_new: int,
    legal_old: int,
    supervisory_old: int,
    source_count: int,
) -> int:
    strong_text_match = containment >= 0.22 or jaccard >= 0.08
    medium_text_match = containment >= 0.13 or jaccard >= 0.045
    weak_text_match = containment >= 0.075 or jaccard >= 0.025
    strong_retrieval_consensus = source_count >= 3

    if direct_family and normative_old >= 2 and (strong_text_match or shared_family_count >= 2):
        return 3
    if direct_family and (normative_old >= 1 or legal_old >= 1) and (medium_text_match or shared_family_count >= 1):
        return 2
    if shared_family_count >= 2 and (normative_old >= 1 or legal_old >= 1) and medium_text_match:
        return 2
    if shared_family_count >= 1 and normative_old >= 2 and strong_retrieval_consensus and weak_text_match:
        return 2
    if direct_family and (weak_text_match or shared_family_count >= 1):
        return 1
    if shared_family_count >= 1 and (weak_text_match or strong_retrieval_consensus):
        return 1
    if supervisory_old and shared_family_count >= 1 and (normative_new or weak_text_match):
        return 1
    return 0


def decide_role(
    *,
    grade: int,
    old_doc_family: str,
    normative_old: int,
    legal_old: int,
    condition_old: int,
    scope_old: int,
    definition_old: int,
    supervisory_old: int,
) -> str:
    if grade == 0:
        return "not_relevant"
    if old_doc_family in {"annual_supervisory_activities", "supervisory_priorities"} and grade <= 2:
        return "supervisory_context"
    if legal_old >= 2 and grade >= 2:
        return "legal_basis"
    if condition_old >= 2 and grade >= 2:
        return "condition"
    if scope_old >= 2 and grade >= 2:
        return "scope"
    if definition_old >= 1 and grade >= 2:
        return "definition"
    if supervisory_old >= 1 and normative_old == 0:
        return "supervisory_context"
    if normative_old >= 1 and grade >= 2:
        return "comparable_obligation"
    if supervisory_old >= 1:
        return "supervisory_context"
    return "background"


def decide_relation(
    *,
    grade: int,
    role: str,
    direct_family: bool,
    shared_family_count: int,
    normative_old: int,
) -> str:
    if grade == 0:
        return "not_relevant"
    if grade == 1:
        return "unclear"
    if role == "supervisory_context":
        return "reinterpreted"
    if direct_family and normative_old >= 1:
        return "same"
    if shared_family_count >= 2 and normative_old >= 1:
        return "same"
    return "unclear"


def infer_doc_family(document_id: str) -> str:
    text = document_id.lower()
    if "credit_risk_adjustments" in text:
        return "credit_risk_adjustments"
    if "esg" in text:
        return "esg_risk_guidelines"
    if "internal_governance" in text:
        return "internal_governance"
    if "supervisory_priorities" in text:
        return "supervisory_priorities"
    if "annual_supervisory_activities" in text:
        return "annual_supervisory_activities"
    if "internal_models" in text:
        return "internal_models"
    return text


def detect_families(text: str) -> set[str]:
    families: set[str] = set()
    for family, keywords in FAMILY_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            families.add(family)
    return families


def content_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z][a-z0-9-]{2,}", text.lower()))
    tokens = {token for token in tokens if token not in STOPWORDS}
    collapsed = set(tokens)
    # Add high-signal multi-word concepts as single tokens so important legal/regulatory
    # overlaps are not diluted by long chunks.
    for family, keywords in FAMILY_KEYWORDS.items():
        for keyword in keywords:
            if " " in keyword and keyword in text:
                collapsed.add(keyword.replace(" ", "_"))
    return collapsed


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def count_patterns(text: str, patterns: tuple[str, ...]) -> int:
    return sum(1 for pattern in patterns if re.search(pattern, text, flags=re.IGNORECASE))


def count_sources(value: str) -> int:
    if not value:
        return 0
    return len({part.strip() for part in re.split(r"[|,;]", value) if part.strip()})


if __name__ == "__main__":
    raise SystemExit(main())
