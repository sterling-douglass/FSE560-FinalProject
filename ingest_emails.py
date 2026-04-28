"""
ingest_emails.py
PULSE Student Support AI Agent — Email-thread ingestion

Walks a folder of plain-text email-thread exports (one .txt file per
thread), extracts the *originating student query* from each thread,
auto-labels it with one of the six PULSE intent categories using a
keyword-based classifier over Subject + body, scrubs PII, and writes a
labeled CSV that `model.py --csv ...` can consume directly.

Format expected (from the existing Gmail export script):

    Thread ID: <hex>
    Subject: <subject line>
    Date: <date> | Dates: <range>
    Forwarded by: <user>
    =====================================================

    ________________________________
    From: <name> <email>
    Sent: <timestamp>
    To: <recipients>
    Subject: <subject>

    <message body>
    ________________________________
    From: ...
    ...

The thread is parsed into a list of messages (oldest last in the file
because emails forward in reverse chronological order). The originating
student query is the OLDEST message whose From line does *not* match a
PULSE-staff allow-list, with a fallback to the oldest message overall.

Usage:
    python ingest_emails.py "/path/to/Gmail" --out emails_labeled.csv

Then train on it:
    python model.py --csv emails_labeled.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Configuration: who is "staff" (their messages are not the student query)
# ---------------------------------------------------------------------------
STAFF_DOMAINS = ("@asu.edu",)
STAFF_NAME_FRAGMENTS = (
    "wong", "dickerson", "benning", "witzke", "douglass",
    "fsepulse", "pulse team", "pulse@",
)

# Keep aligned with data_loader.INTENT_LABELS
INTENT_LABELS = [
    "Hiring Status", "Missing Step", "Canvas Training",
    "Payroll Question", "General FAQ", "Escalation Needed",
]

# Heuristic intent rules — order matters; first match wins.
INTENT_RULES: List[Tuple[str, list[str]]] = [
    ("Escalation Needed",
     ["title ix", "harass", "discriminat", "retaliat", "complaint",
      "lawyer", "lawsuit", "ada accommodation", "urgent", "emergency",
      "termination", "rescind", "appeal", "report him", "report her"]),
    ("Payroll Question",
     ["paycheck", "pay stub", "stipend", "getting paid", "not paid",
      "payroll", "direct deposit", "timesheet", "hours entered",
      "pay period", "pay schedule", "wages", "compensation",
      "final payment", "pay rate", "ugla pay", "ugta pay"]),
    ("Canvas Training",
     ["canvas", "training module", "ferpa training", "course shell",
      "training course", "complete the training", "training assignment"]),
    ("Missing Step",
     ["onboarding", "i-9", "i9 ", " i9 ", "background check", "missing step",
      "missing requirement", "outstanding step", "incomplete onboarding",
      "haven't completed", "before i can start", "still need to",
      "what step", "form i need"]),
    ("Hiring Status",
     ["hiring", "hired", "applying", "applicant", "applied",
      "application", "offer", "interview", "selected", "decision",
      "portal opens", "portal access", "summer pulse hiring",
      "fall hiring", "fall 2026", "summer 2026", "request approved",
      "section leader position", "ugla request", "ugta request",
      "request number", "ta sl la request"]),
]


# ---------------------------------------------------------------------------
# PII scrub (light)
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
_ID_RE = re.compile(r"\b\d{10}\b")


def scrub(text: str) -> str:
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    text = _ID_RE.sub("[STUDENT_ID]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Thread parsing
# ---------------------------------------------------------------------------
HEADER_BLOCK_END = re.compile(r"^=+\s*$", re.MULTILINE)
SEPARATOR = re.compile(r"^_{5,}\s*$", re.MULTILINE)


def parse_thread(raw: str) -> Tuple[dict, List[dict]]:
    """Return (top_meta, list_of_messages).

    top_meta has: subject, date, forwarded_by
    each message has: from_line, body, is_staff
    """
    # --- top metadata block (everything before the first '====')
    m = HEADER_BLOCK_END.search(raw)
    if m:
        top, body = raw[:m.start()], raw[m.end():]
    else:
        top, body = "", raw
    meta = {}
    for line in top.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip().lower()] = v.strip()

    # --- messages (separated by underscores)
    chunks = SEPARATOR.split(body)
    chunks = [c.strip() for c in chunks if c.strip()]

    messages = []
    for ch in chunks:
        from_line = ""
        for line in ch.splitlines()[:6]:
            if line.lower().startswith("from:"):
                from_line = line.partition(":")[2].strip()
                break
        # body = everything after the first blank line within the chunk
        parts = ch.split("\n\n", 1)
        msg_body = parts[1] if len(parts) > 1 else ch
        # Drop quoted reply blocks ("On <date> ... wrote:" + chevrons)
        msg_body = re.sub(r"On\s.+wrote:[\s\S]*$", "", msg_body)
        msg_body = re.sub(r"^\s*>.*$", "", msg_body, flags=re.MULTILINE)
        # Drop signature trailers
        msg_body = re.split(r"\n--\s*\n", msg_body)[0]
        msg_body = msg_body.strip()
        is_staff = _is_staff(from_line)
        messages.append({
            "from_line": from_line,
            "body": msg_body,
            "is_staff": is_staff,
        })
    return meta, messages


def _is_staff(from_line: str) -> bool:
    low = from_line.lower()
    if any(d in low for d in STAFF_DOMAINS):
        # Staff mailbox typically has a known name fragment
        if any(frag in low for frag in STAFF_NAME_FRAGMENTS):
            return True
    return False


# ---------------------------------------------------------------------------
# Originating-query selection
# ---------------------------------------------------------------------------
def pick_origin_message(messages: List[dict]) -> Optional[dict]:
    """
    Threads are typically forwarded with the most-recent message at the
    TOP of the file. We want the original student question, which is the
    OLDEST non-staff message (i.e. the last one in the file's order)
    that has a non-trivial body.
    """
    # Try in reverse order: oldest first
    for m in reversed(messages):
        if not m["body"]:
            continue
        if len(m["body"]) < 25:
            continue
        if not m["is_staff"]:
            return m
    # Fallback: last message regardless of staff/non-staff
    for m in reversed(messages):
        if m["body"] and len(m["body"]) >= 25:
            return m
    return None


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------
def classify(subject: str, body: str) -> Tuple[str, float]:
    text = f"{subject} \n {body}".lower()
    matches = []
    for intent, kws in INTENT_RULES:
        for kw in kws:
            if kw in text:
                matches.append(intent)
                break
    if not matches:
        return "General FAQ", 0.30
    # Confidence = 1.0 if exactly one rule fires, 0.65 if multiple fire
    # (we still take the FIRST match per the order above).
    return matches[0], (1.0 if len(matches) == 1 else 0.7)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Convert a folder of email threads into a labeled CSV "
                    "consumable by model.py.")
    parser.add_argument("folder",
                        help="Path to a folder of .txt email-thread files.")
    parser.add_argument("--out",
                        default=os.path.join(os.path.dirname(__file__),
                                             "emails_labeled.csv"),
                        help="Output CSV path.")
    parser.add_argument("--review",
                        default=os.path.join(os.path.dirname(__file__),
                                             "emails_for_review.csv"),
                        help="Where to write low-confidence rows for "
                             "manual relabeling.")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        raise SystemExit(f"Folder not found: {folder}")

    rows = []
    review = []
    counts = {lbl: 0 for lbl in INTENT_LABELS}

    for f in sorted(folder.iterdir()):
        if f.suffix.lower() != ".txt":
            continue
        raw = f.read_text(errors="replace")
        meta, messages = parse_thread(raw)
        subject = meta.get("subject", "")
        # Subject often starts with FW:/Re: — strip
        subject_clean = re.sub(r"^(FW|RE|FWD|Re|Fwd):\s*", "",
                               subject, flags=re.IGNORECASE).strip()

        origin = pick_origin_message(messages)
        if origin is None:
            print(f"  SKIP  {f.name}: no usable message body")
            continue

        body = origin["body"]
        intent, conf = classify(subject_clean, body)
        # Combine subject + body so the classifier picks up subject signal too
        combined = f"{subject_clean}. {body}"
        combined = scrub(combined)

        row = {
            "text": combined,
            "intent": intent,
            "confidence": f"{conf:.2f}",
            "source_file": f.name,
            "subject": subject_clean,
        }
        if conf >= 0.65:
            rows.append(row)
            counts[intent] = counts.get(intent, 0) + 1
        else:
            review.append(row)

    # Write the labeled CSV (model.py-compatible columns)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "intent", "confidence", "source_file", "subject"])
        for r in rows:
            w.writerow([r["text"], r["intent"], r["confidence"],
                        r["source_file"], r["subject"]])

    # Write the review queue
    with open(args.review, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "intent (suggested)", "confidence",
                    "source_file", "subject"])
        for r in review:
            w.writerow([r["text"], r["intent"], r["confidence"],
                        r["source_file"], r["subject"]])

    print(f"\n[ingest_emails] Labeled rows  -> {args.out} ({len(rows)})")
    print(f"[ingest_emails] Needs review  -> {args.review} ({len(review)})")
    print("[ingest_emails] Per-intent counts (auto-labeled, high-confidence):")
    for lbl, n in counts.items():
        print(f"  {lbl:20s} {n}")


if __name__ == "__main__":
    main()
