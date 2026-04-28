"""
data_loader.py
PULSE Student Support AI Agent — Data Loading and Preparation

Loads a labeled support-ticket dataset from CSV. If no CSV is provided (or the
provided file is missing), falls back to a synthetic dataset that mimics the
structure of real ASU PULSE support emails so that the rest of the pipeline
(MLP classifier + AI aggregator) is fully runnable end-to-end.

Expected real-data CSV schema (any of these column names will be auto-detected):
    text  | message | body | question | content   -> raw query text
    intent | label  | category                    -> one of the 6 intent classes

Author: Sterling Douglass — FSE 560, ASU (Spring 2026)
"""

from __future__ import annotations

import os
import re
import random
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Canonical intent taxonomy (matches the project proposal)
# ---------------------------------------------------------------------------
INTENT_LABELS: List[str] = [
    "Hiring Status",
    "Missing Step",
    "Canvas Training",
    "Payroll Question",
    "General FAQ",
    "Escalation Needed",
]
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(INTENT_LABELS)}
ID_TO_LABEL = {i: lbl for lbl, i in LABEL_TO_ID.items()}

# ---------------------------------------------------------------------------
# Column auto-detection
# ---------------------------------------------------------------------------
TEXT_COLS = ("text", "message", "body", "question", "content", "email_body", "subject_body")
LABEL_COLS = ("intent", "label", "category", "class", "intent_label")


def _pick_first(cols: Iterable[str], df: pd.DataFrame) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for c in cols:
        if c in lower:
            return lower[c]
    return None


# ---------------------------------------------------------------------------
# PII scrubbing — light-weight, regex-based. Not a substitute for a full DLP
# pipeline, but sufficient for FERPA-aware coursework and demonstrating the
# data-cleaning step from the project plan.
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
_ASURITE_RE = re.compile(r"\basurite[:\s]*[a-z0-9]+\b", re.IGNORECASE)
_ID_RE = re.compile(r"\b\d{10}\b")  # ASU 10-digit IDs


def scrub_pii(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    text = _ASURITE_RE.sub("[ASURITE]", text)
    text = _ID_RE.sub("[STUDENT_ID]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Synthetic fallback dataset
# ---------------------------------------------------------------------------
_SYNTHETIC_TEMPLATES = {
    "Hiring Status": [
        "Hi, I applied to be a UGTA last week and haven't heard back. Can you tell me my hiring status?",
        "I had my interview for the section leader role on Tuesday. Has a decision been made yet?",
        "I'm wondering whether I was selected for the UGLA position I applied to.",
        "Is my offer letter still pending? I submitted everything on the portal.",
        "Could you check whether my hire request has been approved by the department?",
        "I accepted the position last Friday — when does my employment officially start?",
        "Just following up on my application status for the calculus UGTA opening.",
        "I haven't received an update on whether I'm hired or rejected for the PULSE role.",
        "Has the hiring committee finalized decisions for spring section leaders yet?",
        "Hi, just checking in on the status of my hiring paperwork.",
    ],
    "Missing Step": [
        "I was told I'm missing an onboarding step but I don't know which one.",
        "What do I still need to do before I can start working?",
        "My dashboard says my onboarding is incomplete — what step am I missing?",
        "I think I missed the I-9 step. How do I complete it?",
        "PULSE staff said I have an outstanding requirement. Can you tell me what it is?",
        "Am I cleared to start working, or is there a step I haven't finished?",
        "My supervisor said I haven't completed something. Where do I look?",
        "I keep getting reminders about a missing onboarding item — which one is it?",
        "Can you confirm I've finished all hiring steps and I'm good to go?",
        "I think there is a form I need to sign but I'm not sure where to find it.",
    ],
    "Canvas Training": [
        "I can't access the Canvas training module that I'm supposed to complete.",
        "When is the deadline for the FERPA training in Canvas?",
        "I finished the PULSE training but it still shows incomplete in Canvas.",
        "Where do I enroll in the required Canvas training course?",
        "Canvas is telling me I am not enrolled in the UGTA training. Is that right?",
        "Has my Canvas training certification been recorded by PULSE?",
        "How long does the onboarding training in Canvas take to complete?",
        "I completed all Canvas modules but my status hasn't updated.",
        "Do I need to retake Canvas training every semester?",
        "My Canvas training quiz says failed — can I retake it?",
    ],
    "Payroll Question": [
        "When will I receive my first paycheck?",
        "Why does my pay stub show fewer hours than I worked?",
        "I haven't been paid yet for last pay period — what should I do?",
        "How do I update my direct deposit information for payroll?",
        "Can you explain the pay schedule for UGTAs this semester?",
        "I think there is an error on my paycheck. Who do I contact?",
        "When is the next pay date for biweekly student employees?",
        "Does Workday show my hours correctly? They look low.",
        "Is the payroll office aware that my timesheet wasn't approved?",
        "My direct deposit failed. How can I get this fixed?",
    ],
    "General FAQ": [
        "How many hours per week can a UGTA work?",
        "What is the difference between a UGTA and a UGLA?",
        "Do PULSE student employees get holiday pay?",
        "Can international students work as section leaders?",
        "What is the dress code for in-person PULSE roles?",
        "Where are the PULSE offices located on campus?",
        "What semester does the UGTA program start each year?",
        "Do I have to be a Fulton student to apply to PULSE?",
        "How do I refer a friend to apply for a PULSE position?",
        "What courses are PULSE UGTAs typically assigned to?",
    ],
    "Escalation Needed": [
        "I have been told three different things by three different staff members and I'm frustrated.",
        "This issue has been open for two weeks with no resolution. I need to speak to a manager.",
        "I want to file a formal complaint about how my hiring was handled.",
        "My supervisor is retaliating against me and I need to escalate this immediately.",
        "I am threatening legal action if this payroll issue is not resolved today.",
        "Please connect me with the program director — this is urgent and unresolved.",
        "There is a Title IX issue I need to report related to my section leader role.",
        "My accommodations are not being honored and HR involvement is needed.",
        "I need this escalated to the dean's office — staff have not helped me.",
        "Confidential issue. Please route this to the PULSE program manager directly.",
    ],
}


def _synthesize(samples_per_class: int = 60, seed: int = 42) -> pd.DataFrame:
    """
    Build a synthetic but realistic PULSE-style support dataset by sampling and
    lightly perturbing intent-specific templates. Output schema: text, intent.
    """
    rng = random.Random(seed)
    rows = []
    for intent, templates in _SYNTHETIC_TEMPLATES.items():
        for _ in range(samples_per_class):
            base = rng.choice(templates)
            # Light perturbation so the model has to actually generalize
            perturbed = base
            if rng.random() < 0.3:
                perturbed = perturbed.lower()
            if rng.random() < 0.25:
                perturbed = "Hello, " + perturbed
            if rng.random() < 0.2:
                perturbed = perturbed + " Thanks!"
            if rng.random() < 0.15:
                perturbed = perturbed.replace("PULSE", "the PULSE program")
            rows.append({"text": perturbed, "intent": intent})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@dataclass
class LoadedDataset:
    df: pd.DataFrame      # columns: text, intent, label_id
    source: str           # "csv" or "synthetic"
    n_samples: int
    n_classes: int


def load_dataset(csv_path: str | None = None, samples_per_class: int = 60,
                 blend_threshold: int = 100) -> LoadedDataset:
    """
    Load a labeled intent dataset.

    Behavior:
      * No CSV provided  -> synthetic only.
      * CSV provided AND has >= blend_threshold rows -> CSV only.
      * CSV provided AND has fewer rows -> blend the CSV with synthetic
        so every class still has coverage. This is the realistic case for
        small real-world email exports (e.g. the 17-row PULSE Gmail set).

    Always returns a DataFrame with columns: text, intent, label_id.
    """
    real_df = None
    source = "synthetic"

    if csv_path and os.path.exists(csv_path):
        try:
            raw = pd.read_csv(csv_path)
            tcol = _pick_first(TEXT_COLS, raw)
            lcol = _pick_first(LABEL_COLS, raw)
            if tcol is None or lcol is None:
                print(f"[data_loader] CSV at {csv_path} missing recognized text/label columns "
                      f"(have: {list(raw.columns)}). Falling back to synthetic.")
            else:
                real_df = pd.DataFrame({
                    "text": raw[tcol].astype(str).map(scrub_pii),
                    "intent": raw[lcol].astype(str).str.strip(),
                })
                real_df = real_df[real_df["intent"].isin(INTENT_LABELS)].reset_index(drop=True)
                if len(real_df) < 12:
                    print(f"[data_loader] Only {len(real_df)} usable rows after filtering — "
                          f"falling back to synthetic.")
                    real_df = None
        except Exception as exc:
            print(f"[data_loader] Failed to read {csv_path}: {exc}. Falling back to synthetic.")

    if real_df is None:
        df = _synthesize(samples_per_class=samples_per_class)
    else:
        # Always check coverage. If any of the six classes has zero real
        # rows, blend with synthetic so the classifier has examples for
        # every label. Otherwise prefer real-only when the corpus is
        # large enough; blend on smaller corpora to stabilize variance.
        present = set(real_df["intent"].unique())
        missing = [lbl for lbl in INTENT_LABELS if lbl not in present]
        if missing or len(real_df) < blend_threshold:
            synth = _synthesize(samples_per_class=samples_per_class)
            df = pd.concat([real_df, synth], ignore_index=True)
            df = df.sample(frac=1, random_state=42).reset_index(drop=True)
            reason = (f"{len(missing)} class(es) missing from real data: "
                      f"{missing}" if missing else "real corpus below blend "
                      f"threshold ({len(real_df)} < {blend_threshold})")
            source = f"blend (real={len(real_df)} + synthetic={len(synth)})"
            print(f"[data_loader] Blending — {reason}. "
                  f"Total = {len(df)} rows.")
        else:
            df = real_df
            source = "csv"
            print(f"[data_loader] Using real-only corpus "
                  f"({len(df)} rows, all 6 classes present).")

    df["label_id"] = df["intent"].map(LABEL_TO_ID).astype(int)
    return LoadedDataset(df=df, source=source, n_samples=len(df), n_classes=len(INTENT_LABELS))


# ---------------------------------------------------------------------------
# Curated FAQ knowledge base (used by the AI aggregator)
# ---------------------------------------------------------------------------
FAQ_KNOWLEDGE_BASE: List[Tuple[str, str, str]] = [
    # (intent, question, answer)
    ("Hiring Status",
     "How do I check the status of my PULSE application?",
     "Hiring decisions are tracked in Salesforce and Workday. Most applicants hear back within 7–10 business days after their interview. If it has been longer, your hiring manager or PULSE coordinator can confirm whether your offer is pending approval, has been extended, or was not selected this cycle."),
    ("Hiring Status",
     "When does my employment officially start after I accept an offer?",
     "Employment begins on the official start date listed on your Workday offer letter, which is set after your I-9 verification, background check (if applicable), and onboarding tasks are complete. You may not begin paid work before that date."),
    ("Missing Step",
     "What onboarding steps do PULSE student employees need to complete?",
     "Standard onboarding includes: (1) accepting the offer in Workday, (2) completing the I-9 in person at HR, (3) finishing the Canvas onboarding module, (4) completing FERPA training, and (5) confirming direct deposit. Your dashboard will show which steps are still incomplete."),
    ("Missing Step",
     "How do I find out which onboarding step I'm missing?",
     "Log in to the PULSE student portal and check the Onboarding Checklist tile. Outstanding items are highlighted in red. If your portal shows no outstanding items but staff say something is missing, it is most often the in-person I-9 verification."),
    ("Canvas Training",
     "How do I access the required Canvas training course?",
     "After your hire is approved, you are auto-enrolled in the PULSE training course in Canvas within 24 hours. If you do not see the course, log in to Canvas, check the Courses list, and contact PULSE support if it does not appear after 48 hours."),
    ("Canvas Training",
     "Why does my Canvas training still show incomplete after I finished it?",
     "Canvas completion syncs to PULSE records nightly. If your status has not updated 48 hours after finishing the modules, send a screenshot of your completion page to PULSE support so it can be manually reconciled."),
    ("Payroll Question",
     "When are PULSE student employees paid?",
     "PULSE student employees are paid biweekly through ASU's standard payroll cycle. Pay dates and the timesheet submission deadline are listed on the ASU HR payroll calendar. Late or unapproved timesheets delay payment to the next cycle."),
    ("Payroll Question",
     "What do I do if my paycheck looks wrong?",
     "First, verify the hours on your Workday timesheet for that pay period. If the hours are correct but the pay is wrong, contact your PULSE supervisor to confirm timesheet approval, then submit a payroll inquiry to the ASU HR payroll office. Most discrepancies are resolved within one pay cycle."),
    ("General FAQ",
     "How many hours per week can a PULSE student employee work?",
     "Undergraduate student employees may work up to 25 hours per week across all ASU jobs combined during the academic year, and up to 40 hours per week during official breaks. International students on F-1 visas are capped at 20 hours per week during the semester."),
    ("General FAQ",
     "What is the difference between a UGTA, a UGLA, and a section leader?",
     "UGTAs (Undergraduate Teaching Assistants) support faculty in lecture courses. UGLAs (Undergraduate Learning Assistants) support recitations and labs. Section Leaders coordinate UGTA/UGLA teams within a course or program. All three are paid PULSE roles with similar onboarding."),
    ("Escalation Needed",
     "How do I escalate an unresolved PULSE issue?",
     "Issues that have been open for more than 10 business days, involve a complaint about staff conduct, raise a Title IX or accommodations concern, or threaten legal action are routed to the PULSE program manager. Submit an escalation request through the PULSE support form or email the program manager directly."),
    ("Escalation Needed",
     "When is a human staff member required instead of the AI agent?",
     "Any inquiry involving disciplinary action, accommodations under the ADA, Title IX, FERPA disputes, financial appeals, or active complaints is automatically routed to a PULSE staff member. The AI agent will acknowledge the request and create a tracked escalation case."),
]


_JSON_KB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "model_artifacts",
    "knowledge_base.json",
)


def get_knowledge_base() -> List[Tuple[str, str, str]]:
    """
    Returns list of (intent, question, answer) triples used by the
    aggregator's retriever.

    Prefers the JSON knowledge base produced by `ingest_docs.py` if
    present (real PULSE work-instruction content). Falls back to the
    hand-written FAQ_KNOWLEDGE_BASE constant when no JSON has been
    ingested yet.
    """
    import json as _json
    if os.path.exists(_JSON_KB_PATH):
        try:
            with open(_JSON_KB_PATH) as f:
                entries = _json.load(f)
            triples = [(e["intent"], e["question"], e["answer"])
                       for e in entries if e.get("answer")]
            if triples:
                return triples
        except Exception as exc:
            print(f"[data_loader] knowledge_base.json unreadable ({exc}); "
                  "using built-in FAQ.")
    return list(FAQ_KNOWLEDGE_BASE)


# ---------------------------------------------------------------------------
# CLI sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Load PULSE intent dataset.")
    parser.add_argument("--csv", default=None, help="Optional path to labeled CSV.")
    args = parser.parse_args()

    ds = load_dataset(args.csv)
    print(f"Source: {ds.source}")
    print(f"Samples: {ds.n_samples}")
    print(f"Classes: {ds.n_classes}")
    print(ds.df.groupby("intent").size())
    print("\nExamples:")
    print(ds.df.sample(min(5, len(ds.df)), random_state=1).to_string(index=False))
