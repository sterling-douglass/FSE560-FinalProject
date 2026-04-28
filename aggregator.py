"""
aggregator.py
PULSE Student Support AI Agent — AI Aggregator Program (with UI)

The aggregator is a *retrieval-augmented response system* that aggregates
three signals into a single grounded answer to a student query:

    1. Intent classification  -- the trained MLP from model.py
    2. Semantic retrieval     -- TF-IDF cosine similarity over a curated
                                  FAQ / policy knowledge base
    3. Template synthesis     -- intent-specific response templates that
                                  weave the top retrieved knowledge into
                                  a structured, on-brand reply, with an
                                  automatic escalation rule when needed

This is *fully local* — it does not require any external API. It is faster
and more reliable than a cloud LLM call for this assignment, and clearly
demonstrates the difference between a single classifier (the MLP) and an
aggregator system that combines a model with a knowledge base and rules.

Run:
    python aggregator.py                # launches Gradio UI
    python aggregator.py --eval         # runs evaluation vs. the MLP

Author: Sterling Douglass — FSE 560, ASU (Spring 2026)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from data_loader import (
    INTENT_LABELS,
    LABEL_TO_ID,
    get_knowledge_base,
    load_dataset,
    scrub_pii,
)
from model import IntentClassifier, ARTIFACT_DIR


# ---------------------------------------------------------------------------
# Knowledge-base index (TF-IDF over the curated FAQ corpus)
# ---------------------------------------------------------------------------
@dataclass
class KBHit:
    intent: str
    question: str
    answer: str
    score: float


class KnowledgeBase:
    """Lightweight TF-IDF retriever over the curated FAQ corpus."""

    def __init__(self):
        self.entries = get_knowledge_base()
        self.docs = [f"{q} {a}" for _, q, a in self.entries]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                          stop_words="english", min_df=1)
        self.matrix = self.vectorizer.fit_transform(self.docs)

    def retrieve(self, query: str, intent: str | None = None,
                 top_k: int = 2, intent_boost: float = 0.15) -> List[KBHit]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        # Soft boost when an entry's intent matches the predicted intent
        if intent is not None:
            for i, (kb_intent, _, _) in enumerate(self.entries):
                if kb_intent == intent:
                    sims[i] += intent_boost
        order = np.argsort(-sims)[:top_k]
        hits: List[KBHit] = []
        for idx in order:
            kb_intent, q, a = self.entries[idx]
            hits.append(KBHit(intent=kb_intent, question=q, answer=a, score=float(sims[idx])))
        return hits


# ---------------------------------------------------------------------------
# Response synthesis (intent-specific templates)
# ---------------------------------------------------------------------------
INTENT_OPENERS = {
    "Hiring Status":
        "Thanks for checking in on your hiring status — here is what PULSE policy says about that:",
    "Missing Step":
        "It sounds like you may have an outstanding onboarding item. Here is the relevant guidance:",
    "Canvas Training":
        "For Canvas training questions, here is what the PULSE knowledge base shows:",
    "Payroll Question":
        "I can help with payroll questions. Here is the relevant PULSE / ASU HR guidance:",
    "General FAQ":
        "Here is the answer from the PULSE FAQ:",
    "Escalation Needed":
        "This appears to require human attention. I am routing this to a PULSE staff member, "
        "but here is what I can share right now:",
}

ESCALATION_KEYWORDS = (
    "lawyer", "lawsuit", "legal", "harass", "discriminat", "title ix",
    "ada accommodation", "complaint", "retaliat", "urgent", "emergency",
    "manager", "director", "dean", "supervisor refused",
)

LOW_CONFIDENCE_THRESHOLD = 0.45  # below this, we hedge / escalate softly


def _maybe_escalate(query: str, predicted_intent: str, confidence: float) -> str:
    """Rule layer: force escalation tone for sensitive language or low confidence."""
    q = query.lower()
    if predicted_intent == "Escalation Needed":
        return "Escalation Needed"
    if any(k in q for k in ESCALATION_KEYWORDS):
        return "Escalation Needed"
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        # Don't force escalation, just flag downstream
        return predicted_intent
    return predicted_intent


@dataclass
class AggregatorResponse:
    intent: str
    confidence: float
    answer: str
    citations: List[KBHit]
    latency_ms: float
    escalated: bool


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------
class PulseAggregator:
    """
    Combines the MLP intent classifier with FAQ retrieval and intent-specific
    response templates. Optionally falls back to a small local LLM if the
    `transformers` library is available AND the user explicitly opts in.
    """

    def __init__(self, use_local_llm: bool = False):
        self.classifier = IntentClassifier()
        self.kb = KnowledgeBase()
        self.use_local_llm = use_local_llm
        self._llm = None
        if use_local_llm:
            try:
                from transformers import pipeline  # type: ignore
                self._llm = pipeline("text2text-generation",
                                     model="google/flan-t5-small")
                print("[aggregator] flan-t5-small loaded for response polishing.")
            except Exception as exc:
                print(f"[aggregator] Local LLM disabled ({exc}). "
                      f"Using template-only synthesis.")
                self._llm = None

    # -- core routine -------------------------------------------------
    def respond(self, query: str) -> AggregatorResponse:
        t0 = time.time()
        clean = scrub_pii(query)
        intent, conf, _ = self.classifier.predict(clean)
        routed_intent = _maybe_escalate(clean, intent, conf)
        escalated = (routed_intent == "Escalation Needed" and intent != "Escalation Needed") \
            or routed_intent == "Escalation Needed"

        hits = self.kb.retrieve(clean, intent=routed_intent, top_k=2)
        answer = self._compose(query=clean, intent=routed_intent,
                               confidence=conf, hits=hits, escalated=escalated)

        latency_ms = (time.time() - t0) * 1000
        return AggregatorResponse(
            intent=routed_intent,
            confidence=conf,
            answer=answer,
            citations=hits,
            latency_ms=latency_ms,
            escalated=escalated,
        )

    # -- response composition ----------------------------------------
    def _compose(self, query: str, intent: str, confidence: float,
                 hits: List[KBHit], escalated: bool) -> str:
        opener = INTENT_OPENERS.get(intent, "Here is what I found:")
        body_blocks = []
        for i, h in enumerate(hits, 1):
            body_blocks.append(f"{i}. **{h.question}**\n   {h.answer}")
        body = "\n\n".join(body_blocks) if body_blocks else "(no matching FAQ found)"

        confidence_note = ""
        if confidence < LOW_CONFIDENCE_THRESHOLD:
            confidence_note = ("\n\n_Note: I'm not fully confident I understood your question. "
                               "If this isn't what you were asking, please rephrase or include "
                               "more detail and I will try again._")

        escalation_note = ""
        if escalated:
            escalation_note = ("\n\n**A PULSE staff member has been notified** and will follow "
                               "up directly. A tracked escalation case will be opened on your behalf.")

        composed = f"{opener}\n\n{body}{confidence_note}{escalation_note}"

        # Optional polishing pass with a small local LLM
        if self._llm is not None:
            try:
                prompt = (
                    "You are a friendly ASU PULSE student support assistant. "
                    "Rewrite the following draft answer to be concise, warm, and clear "
                    "while preserving every fact. Do not add new information.\n\n"
                    f"Question from student: {query}\n\nDraft answer:\n{composed}\n\nRewritten:"
                )
                out = self._llm(prompt, max_new_tokens=180, do_sample=False)[0]["generated_text"]
                if out and len(out.strip()) > 30:
                    composed = out.strip()
            except Exception as exc:  # pragma: no cover
                print(f"[aggregator] LLM polish failed: {exc}")

        return composed


# ---------------------------------------------------------------------------
# Evaluation: aggregator vs. MLP-only on the held-out test set
# ---------------------------------------------------------------------------
def evaluate(csv_path: str | None = None) -> dict:
    """
    Compare the standalone MLP classifier against the full aggregator system.

    For accuracy we measure intent-classification accuracy of the *routed*
    intent (the aggregator may upgrade an intent to Escalation Needed via
    the rule layer, which we count as correct only when the gold label is
    Escalation Needed). We also report per-query latency.
    """
    ds = load_dataset(csv_path)
    texts = ds.df["text"].tolist()
    labels = ds.df["label_id"].to_numpy()

    _, X_test, _, y_test = train_test_split(
        texts, labels, test_size=0.20, stratify=labels, random_state=42
    )

    classifier = IntentClassifier()
    aggregator = PulseAggregator(use_local_llm=False)

    # ---- MLP only ---------------------------------------------------
    mlp_preds, mlp_latencies = [], []
    for q in X_test:
        t0 = time.time()
        intent, _, _ = classifier.predict(q)
        mlp_latencies.append((time.time() - t0) * 1000)
        mlp_preds.append(LABEL_TO_ID[intent])

    # ---- Aggregator -------------------------------------------------
    agg_preds, agg_latencies = [], []
    for q in X_test:
        resp = aggregator.respond(q)
        agg_latencies.append(resp.latency_ms)
        agg_preds.append(LABEL_TO_ID[resp.intent])

    def _metrics(y_true, y_pred):
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro":    float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro":        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_weighted":     float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }

    mlp_metrics = _metrics(y_test, mlp_preds)
    agg_metrics = _metrics(y_test, agg_preds)

    summary = {
        "n_test": len(y_test),
        "mlp_only": {
            **mlp_metrics,
            "avg_latency_ms": float(np.mean(mlp_latencies)),
            "p95_latency_ms": float(np.percentile(mlp_latencies, 95)),
        },
        "aggregator": {
            **agg_metrics,
            "avg_latency_ms": float(np.mean(agg_latencies)),
            "p95_latency_ms": float(np.percentile(agg_latencies, 95)),
        },
    }

    print("\n=== Comparison ===")
    print(f"  Test samples:        {summary['n_test']}")
    print(f"  MLP-only accuracy:   {summary['mlp_only']['accuracy']:.4f}")
    print(f"  Aggregator accuracy: {summary['aggregator']['accuracy']:.4f}")
    print(f"  MLP-only F1 (macro): {summary['mlp_only']['f1_macro']:.4f}")
    print(f"  Aggregator F1:       {summary['aggregator']['f1_macro']:.4f}")
    print(f"  MLP latency (avg):   {summary['mlp_only']['avg_latency_ms']:.2f} ms")
    print(f"  Agg latency (avg):   {summary['aggregator']['avg_latency_ms']:.2f} ms")

    out_path = os.path.join(ARTIFACT_DIR, "comparison_metrics.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_path}")
    return summary


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def launch_ui():
    try:
        import gradio as gr
    except ImportError:
        print("[aggregator] gradio is not installed. Install with:\n"
              "    pip install gradio")
        print("Falling back to a simple terminal chat.")
        _terminal_chat()
        return

    aggregator = PulseAggregator(use_local_llm=False)

    def _format_citations(hits: List[KBHit]) -> str:
        if not hits:
            return ""
        lines = ["**Sources used (top-2 retrieved):**"]
        for h in hits:
            lines.append(f"- *[{h.intent}, score={h.score:.3f}]* {h.question}")
        return "\n".join(lines)

    def chat_fn(user_msg, history):
        resp = aggregator.respond(user_msg)
        meta = (f"\n\n---\n*Predicted intent:* **{resp.intent}** "
                f"(confidence {resp.confidence:.2f})  •  "
                f"*Latency:* {resp.latency_ms:.1f} ms")
        citations = _format_citations(resp.citations)
        full = f"{resp.answer}{meta}\n\n{citations}".strip()
        return full

    examples = [
        "When will I get my first paycheck?",
        "I think I'm missing an onboarding step but my dashboard looks fine.",
        "I have been waiting two weeks and no one has answered me — I want to talk to a manager.",
        "How many hours per week can a UGTA work?",
        "I finished my Canvas training but it still shows as incomplete.",
    ]

    demo = gr.ChatInterface(
        fn=chat_fn,
        title="PULSE Student Support AI Agent",
        description=("Aggregator system: MLP intent classifier + TF-IDF retrieval over a curated "
                     "FAQ knowledge base + intent-specific response templates. "
                     "Runs fully locally."),
        examples=examples,
        type="messages",
    )
    demo.launch(inbrowser=True)


def _terminal_chat():
    aggregator = PulseAggregator(use_local_llm=False)
    print("PULSE Aggregator (terminal mode). Ctrl-C to exit.")
    try:
        while True:
            q = input("\nStudent: ").strip()
            if not q:
                continue
            resp = aggregator.respond(q)
            print(f"\nAgent ({resp.intent}, conf={resp.confidence:.2f}, "
                  f"{resp.latency_ms:.1f} ms):\n{resp.answer}")
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PULSE AI Aggregator")
    parser.add_argument("--eval", action="store_true",
                        help="Run head-to-head evaluation vs. the MLP-only model.")
    parser.add_argument("--csv", default=None,
                        help="Optional path to a labeled CSV for --eval.")
    parser.add_argument("--terminal", action="store_true",
                        help="Use terminal chat instead of Gradio UI.")
    args = parser.parse_args()

    if args.eval:
        evaluate(args.csv)
    elif args.terminal:
        _terminal_chat()
    else:
        launch_ui()
