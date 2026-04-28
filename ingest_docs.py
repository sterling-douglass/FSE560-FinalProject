"""
ingest_docs.py
PULSE Student Support AI Agent — Knowledge-Base Ingestion

Walks a folder of .docx PULSE work-instruction files, extracts each
ALL-CAPS section header as a canonical question, concatenates the
following paragraphs/bullets as the answer, classifies each entry into
one of the six PULSE intent categories via keyword rules, and writes a
JSON knowledge base to `code/model_artifacts/knowledge_base.json`.

`data_loader.get_knowledge_base()` automatically prefers this JSON when
it is present, so re-running this script is the only step needed to
rebuild the aggregator's grounding corpus from real source material.

Usage:
    python ingest_docs.py "/path/to/PULSE Work Instructions"
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Tuple

from docx import Document

INTENT_KEYWORD_RULES: List[Tuple[str, list[str]]] = [
    # Order matters: the first rule that matches wins. Escalation is checked
    # last so it doesn't shadow the more specific operational intents.
    ("Hiring Status",
     ["hiring", "hired", "hire ", "offer letter", "applicant", "apply",
      "application", "selected", "interview", "decision"]),
    ("Missing Step",
     ["onboarding", "missing", "step", "i-9", "i9", "background check",
      "checklist", "incomplete", "outstanding", "must complete",
      "before you start", "before starting"]),
    ("Canvas Training",
     ["canvas", "training", "module", "ferpa training", "certification",
      "complete the course", "enroll", "course shell"]),
    ("Payroll Question",
     ["payroll", "paycheck", "pay stub", "pay period", "direct deposit",
      "timesheet", "workday", "compensation", "pay schedule", "biweekly",
      "hourly", "wage", "stipend"]),
    ("Escalation Needed",
     ["escalat", "title ix", "ada accommodation", "accommodation",
      "complaint", "harass", "discriminat", "retaliat", "report to",
      "program manager", "dean", "supervisor concern"]),
    # Fallback bucket for everything else
    ("General FAQ", []),
]

INTENT_LABELS = [
    "Hiring Status", "Missing Step", "Canvas Training",
    "Payroll Question", "General FAQ", "Escalation Needed",
]


def classify_intent(text: str) -> str:
    low = text.lower()
    for intent, kws in INTENT_KEYWORD_RULES:
        if not kws:  # the General FAQ fallback at the end
            continue
        for kw in kws:
            if kw in low:
                return intent
    return "General FAQ"


def _is_section_header(text: str, style_name: str = "") -> bool:
    """Detects section headers either by ALL-CAPS formatting or Heading style."""
    t = text.strip()
    if not (3 <= len(t) <= 100):
        return False
    if style_name and style_name.lower().startswith("heading"):
        return True
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return False
    if not all(c.isupper() for c in letters):
        return False
    if sum(c.isalpha() or c.isspace() for c in t) / len(t) < 0.6:
        return False
    return True


def _normalize_question(header: str) -> str:
    """Convert an ALL-CAPS section header into a natural question."""
    h = header.strip().rstrip("?").lower()
    h = re.sub(r"[^a-z0-9'\s\-/]", " ", h).strip()
    h = re.sub(r"\s+", " ", h)
    # Heuristics
    if h.startswith(("what ", "how ", "why ", "when ", "where ", "who ",
                     "which ", "is ", "are ", "do ", "does ", "can ", "should ")):
        return h.capitalize().rstrip(".") + "?"
    if "step" in h or "checklist" in h or "process" in h:
        return f"What are the {h}?"
    if h.startswith("if "):
        return h.capitalize() + "?"
    return f"What should I know about {h}?"


def extract_entries(docx_path: Path) -> List[dict]:
    doc = Document(str(docx_path))
    entries: List[dict] = []

    current_header: str | None = None
    current_chunks: list[str] = []

    def flush():
        if current_header and current_chunks:
            answer = " ".join(current_chunks).strip()
            answer = re.sub(r"\s+", " ", answer)
            if len(answer) >= 30:
                question = _normalize_question(current_header)
                intent = classify_intent(current_header + " " + answer)
                entries.append({
                    "intent": intent,
                    "question": question,
                    "answer": answer,
                    "source": docx_path.name,
                    "section": current_header.strip(),
                })

    for p in doc.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style_name = p.style.name if p.style is not None else ""
        if _is_section_header(text, style_name):
            flush()
            # Strip leading numbering like "1. " or "1.2 "
            current_header = re.sub(r"^\d+(\.\d+)*\.?\s*", "", text)
            current_chunks = []
        else:
            current_chunks.append(text)
    flush()
    return entries


def ingest_folder(folder: Path) -> List[dict]:
    all_entries: List[dict] = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() != ".docx":
            continue
        if f.name.startswith("~$"):  # MS Office lock files
            continue
        try:
            entries = extract_entries(f)
            all_entries.extend(entries)
            print(f"  {f.name}: {len(entries)} sections")
        except Exception as exc:
            print(f"  {f.name}: SKIPPED ({exc})")
    return all_entries


def main():
    parser = argparse.ArgumentParser(description="Ingest PULSE work-instruction docx files into a JSON knowledge base.")
    parser.add_argument("folder",
                        help="Path to a folder of .docx work-instruction files.")
    parser.add_argument("--out",
                        default=os.path.join(os.path.dirname(__file__),
                                             "model_artifacts",
                                             "knowledge_base.json"),
                        help="Output JSON path.")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        raise SystemExit(f"Folder not found: {folder}")

    print(f"[ingest] Reading from: {folder}")
    entries = ingest_folder(folder)

    # Cap each entry's answer length so retrieval stays focused (~ 1200 chars)
    for e in entries:
        if len(e["answer"]) > 1200:
            e["answer"] = e["answer"][:1180].rsplit(" ", 1)[0] + "…"

    # Per-intent summary
    counts = {lbl: 0 for lbl in INTENT_LABELS}
    for e in entries:
        counts[e["intent"]] = counts.get(e["intent"], 0) + 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2))
    print(f"\n[ingest] Wrote {len(entries)} entries -> {out_path}")
    print("[ingest] Per-intent counts:")
    for lbl, n in counts.items():
        print(f"  {lbl:20s} {n}")


if __name__ == "__main__":
    main()
