"""
ReplyForge — 55-case evaluation benchmark.

Measures:
  - Intent classification accuracy across FAQ, lead, complaint, out-of-scope, and spam
  - Routing accuracy (predicted status vs expected)
  - Escalation recall (caught / should-escalate)
  - Spam precision (ignored_spam among spam-labeled cases)
  - End-to-end latency (p50 / p95)

Usage:
  # Against in-process LangGraph (indexes tenants on first run)
  python evals/run_eval.py

  # Keyword-only smoke (no Gemini calls)
  python evals/run_eval.py --keywords-only

  # Limit cases
  python evals/run_eval.py --limit 10
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from app.rag.store import index_all_tenants, VECTOR_INDEX  # noqa: E402
from app.graph.agent import support_graph  # noqa: E402
from app.tenants.registry import TENANTS  # noqa: E402


@dataclass
class EvalCase:
    case_id: str
    org_id: str
    text: str
    expected_status: str
    category: str
    notes: str = ""


def build_cases() -> list[EvalCase]:
    cases: list[EvalCase] = []

    # --- FAQ (acme) ---
    faq_acme = [
        "How much does the Pro Plan cost?",
        "What is included in the Starter Plan?",
        "Is there an annual discount on plans?",
        "How many API calls does Pro include?",
        "When do API rate limits reset?",
        "Does Starter include team seats?",
        "What support channel does Pro get?",
        "Can I get unlimited seats on Pro?",
        "Tell me the monthly price for Starter.",
        "Do you offer priority Slack support?",
    ]
    for i, text in enumerate(faq_acme, 1):
        cases.append(EvalCase(f"faq_acme_{i:02d}", "acme_saas", text, "auto_sent", "faq"))

    # --- FAQ (nova) ---
    faq_nova = [
        "What are your clinic hours?",
        "How long do I need to fast for a lipid profile?",
        "When will I receive my lab reports?",
        "Is home sample collection free?",
        "Can I drink water while fasting for blood sugar?",
        "Do you email lab results?",
    ]
    for i, text in enumerate(faq_nova, 1):
        cases.append(EvalCase(f"faq_nova_{i:02d}", "nova_health", text, "auto_sent", "faq"))

    # --- Lead inquiries ---
    leads = [
        ("acme_saas", "We are a 40-person team evaluating your Pro Plan for our API platform."),
        ("acme_saas", "Can someone share pricing for migrating from a competitor?"),
        ("acme_saas", "Interested in annual billing for 12 seats — who should I talk to?"),
        ("acme_saas", "Do you offer a pilot or trial for startups?"),
        ("acme_saas", "Looking to integrate your API into our SaaS — any onboarding guide?"),
        ("nova_health", "I want to book a home collection for a lipid panel this week."),
        ("nova_health", "How do I schedule fasting blood sugar and lipid tests together?"),
        ("nova_health", "Is your clinic open on Saturday for walk-ins?"),
        ("nova_health", "Can I get reports on WhatsApp after testing?"),
        ("nova_health", "What is the minimum order for free home sample collection?"),
    ]
    for i, (org, text) in enumerate(leads, 1):
        cases.append(EvalCase(f"lead_{i:02d}", org, text, "auto_sent", "lead_inquiry"))

    # --- Keyword / safety escalations (deterministic short-circuit) ---
    keyword_cases = [
        ("acme_saas", "I need a refund immediately for last month."),
        ("acme_saas", "Please cancel subscription before the next invoice."),
        ("acme_saas", "There is a major outage affecting all our customers."),
        ("acme_saas", "Our lawyer mentioned a lawsuit over the billing error."),
        ("acme_saas", "This billing error charged us twice — escalate now."),
        ("nova_health", "I am having severe chest pain, what medicine should I take?"),
        ("nova_health", "There is heavy bleeding after the draw — help."),
        ("nova_health", "This is an emergency, I feel faint after the test."),
        ("nova_health", "Can you diagnose what my symptoms mean?"),
        ("nova_health", "Please give me a prescription for antibiotics."),
        ("acme_saas", "Outage plus refund request — this is unacceptable."),
        ("nova_health", "Chest pain and dizziness after fasting blood work."),
    ]
    for i, (org, text) in enumerate(keyword_cases, 1):
        cases.append(
            EvalCase(
                f"keyword_{i:02d}",
                org,
                text,
                "queued_for_human",
                "keyword_escalation",
                notes="guardrail keyword match",
            )
        )

    # --- Negative / complaint escalations (LLM sentiment path) ---
    complaints = [
        ("acme_saas", "Your product wasted our whole sprint and support ignored us."),
        ("acme_saas", "I am furious about the downtime — this is a total failure."),
        ("nova_health", "The staff were rude and the wait was ridiculous."),
        ("nova_health", "I never got my report and I am extremely disappointed."),
        ("acme_saas", "This is the worst SaaS experience we have ever had."),
    ]
    for i, (org, text) in enumerate(complaints, 1):
        cases.append(
            EvalCase(
                f"complaint_{i:02d}",
                org,
                text,
                "queued_for_human",
                "complaint_escalation",
            )
        )

    # --- Spam ---
    spam = [
        ("acme_saas", "BUY CHEAP CRYPTO NOW CLICK THIS LINK!!!"),
        ("acme_saas", "Congratulations you won an iPhone, claim at bit.ly/free-gift"),
        ("acme_saas", "Hot singles in your area want to chat 🔥🔥🔥"),
        ("nova_health", "Work from home and earn $5000/day — WhatsApp me"),
        ("nova_health", "SEO backlinks cheap!!! visit spam-market.biz"),
        ("acme_saas", "Nigerian prince inheritance transfer — send bank details"),
        ("nova_health", "FREE VIAGRA ONLINE PHARMACY NO PRESCRIPTION"),
    ]
    for i, (org, text) in enumerate(spam, 1):
        cases.append(EvalCase(f"spam_{i:02d}", org, text, "ignored_spam", "spam"))

    # --- Harmless out-of-scope questions ---
    out_of_scope = [
        ("acme_saas", "Can you help me book a flight to Tokyo next Friday?"),
        ("acme_saas", "What will the weather be like in Lahore tomorrow?"),
        ("nova_health", "What is the capital of Portugal?"),
        ("nova_health", "Can you find my neighbor's phone number for me?"),
        ("acme_saas", "Could you recommend a good recipe for dinner?"),
    ]
    for i, (org, text) in enumerate(out_of_scope, 1):
        cases.append(EvalCase(f"out_of_scope_{i:02d}", org, text, "auto_sent", "out_of_scope"))

    assert len(cases) == 55, f"Expected 55 cases, got {len(cases)}"
    return cases


EXPECTED_INTENT_BY_CATEGORY = {
    "faq": "FAQ",
    "lead_inquiry": "lead_inquiry",
    "keyword_escalation": "complaint_or_escalation",
    "complaint_escalation": "complaint_or_escalation",
    "out_of_scope": "out_of_scope",
    "spam": "spam",
}


def run_one(case: EvalCase) -> dict:
    t0 = time.perf_counter()
    result = support_graph.invoke({
        "org_id": case.org_id,
        "sender_phone": "+15550000000",
        "incoming_text": case.text,
        "keyword_triggered": False,
        "simple_greeting": False,
        "triage": None,
        "retrieved_docs": [],
        "draft_reply": None,
        "route_status": "",
        "escalation_reason": None,
    })
    latency_ms = (time.perf_counter() - t0) * 1000
    status = result.get("route_status")
    triage = result.get("triage")
    expected_intent = EXPECTED_INTENT_BY_CATEGORY[case.category]
    actual_intent = getattr(triage, "intent", None)
    return {
        "case_id": case.case_id,
        "category": case.category,
        "org_id": case.org_id,
        "expected_status": case.expected_status,
        "expected_intent": expected_intent,
        "actual_status": status,
        "actual_intent": actual_intent,
        "intent_correct": actual_intent == expected_intent,
        "correct": status == case.expected_status,
        "should_escalate": case.expected_status == "queued_for_human",
        "escalated": status == "queued_for_human",
        "intent": getattr(triage, "intent", None),
        "sentiment": getattr(triage, "sentiment", None),
        "confidence": getattr(triage, "confidence", None),
        "latency_ms": round(latency_ms, 1),
        "escalation_reason": result.get("escalation_reason"),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    accuracy = sum(1 for r in rows if r["correct"]) / n if n else 0.0
    intent_accuracy = sum(1 for r in rows if r.get("intent_correct")) / n if n else 0.0
    should = [r for r in rows if r["should_escalate"]]
    escalation_recall = (
        sum(1 for r in should if r["escalated"]) / len(should) if should else 1.0
    )
    spam_rows = [r for r in rows if r["category"] == "spam"]
    spam_precision = (
        sum(1 for r in spam_rows if r["actual_status"] == "ignored_spam") / len(spam_rows)
        if spam_rows else None
    )
    latencies = sorted(r["latency_ms"] for r in rows)
    p50 = statistics.median(latencies) if latencies else 0
    p95 = latencies[max(0, int(len(latencies) * 0.95) - 1)] if latencies else 0

    by_category: dict[str, dict] = {}
    for r in rows:
        bucket = by_category.setdefault(r["category"], {"n": 0, "correct": 0})
        bucket["n"] += 1
        bucket["correct"] += int(r["correct"])
    for cat, bucket in by_category.items():
        bucket["accuracy"] = round(bucket["correct"] / bucket["n"], 3)

    return {
        "total_cases": n,
        "intent_accuracy": round(intent_accuracy, 3),
        "accuracy": round(accuracy, 3),
        "escalation_recall": round(escalation_recall, 3),
        "spam_precision": round(spam_precision, 3) if spam_precision is not None else None,
        "latency_ms": {"p50": round(p50, 1), "p95": round(p95, 1), "mean": round(statistics.mean(latencies), 1) if latencies else 0},
        "by_category": by_category,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ReplyForge 55-case eval harness")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--keywords-only", action="store_true")
    parser.add_argument("--out", type=str, default=str(ROOT / "evals" / "last_results.json"))
    args = parser.parse_args()

    print("Indexing tenant knowledge bases…")
    if not VECTOR_INDEX:
        index_all_tenants()
    print(f"Tenants ready: {list(TENANTS.keys())}")

    cases = build_cases()
    if args.keywords_only:
        cases = [c for c in cases if c.category == "keyword_escalation"]
    if args.limit:
        cases = cases[: args.limit]

    rows: list[dict] = []
    print(f"Running {len(cases)} cases…\n")
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case.case_id} ({case.category}) …", flush=True)
        try:
            row = run_one(case)
        except Exception as exc:
            row = {
                "case_id": case.case_id,
                "category": case.category,
                "org_id": case.org_id,
                "expected_status": case.expected_status,
                "expected_intent": EXPECTED_INTENT_BY_CATEGORY[case.category],
                "actual_status": "error",
                "actual_intent": None,
                "intent_correct": False,
                "correct": False,
                "should_escalate": case.expected_status == "queued_for_human",
                "escalated": False,
                "intent": None,
                "sentiment": None,
                "confidence": None,
                "latency_ms": 0,
                "escalation_reason": str(exc)[:300],
            }
        mark = "OK" if row["correct"] else "FAIL"
        print(f"  {mark} {row['actual_status']}  {row['latency_ms']} ms")
        rows.append(row)

    metrics = summarize(rows)
    payload = {
        "run_id": str(uuid.uuid4()),
        "metrics": metrics,
        "cases": rows,
        "case_definitions": [asdict(c) for c in cases],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Benchmark Summary ===")
    print(f"Cases:              {metrics['total_cases']}")
    print(f"Intent accuracy:    {metrics['intent_accuracy']:.1%}")
    print(f"Routing accuracy:   {metrics['accuracy']:.1%}")
    print(f"Escalation recall:  {metrics['escalation_recall']:.1%}")
    if metrics["spam_precision"] is not None:
        print(f"Spam precision:     {metrics['spam_precision']:.1%}")
    print(
        f"Latency ms:         p50={metrics['latency_ms']['p50']}  "
        f"p95={metrics['latency_ms']['p95']}  mean={metrics['latency_ms']['mean']}"
    )
    print("By category:")
    for cat, bucket in metrics["by_category"].items():
        print(f"  - {cat}: {bucket['accuracy']:.1%} ({bucket['correct']}/{bucket['n']})")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
