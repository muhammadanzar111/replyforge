import os
import json
import time
import traceback
from pathlib import Path
from threading import Lock
from typing import TypedDict, Optional
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

from app.schemas import TriageDecision
from app.tenants.registry import get_tenant
from app.rag.store import retrieve_org_context

load_dotenv()
_gemini_client: genai.Client | None = None
_gemini_client_lock = Lock()


def _get_gemini_client() -> genai.Client:
    """Defer client construction so missing deployment secrets do not break app import."""
    global _gemini_client
    if _gemini_client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        with _gemini_client_lock:
            if _gemini_client is None:
                _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client

# Prefer configured model, then capacity-friendly lite, then newer flash variants.
GEMINI_MODEL_CANDIDATES = [
    os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]
_model_state_lock = Lock()
_preferred_gemini_model: str | None = None
_gemini_model_retry_after: dict[str, float] = {}

# #region agent log
_DEBUG_LOG_PATH = Path(__file__).resolve().parents[2] / "debug-f6b2c4.log"

def _dbg(hypothesis_id: str, location: str, message: str, data: dict | None = None, run_id: str = "post-fix") -> None:
    try:
        with open(_DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "sessionId": "f6b2c4",
                "runId": run_id,
                "hypothesisId": hypothesis_id,
                "location": location,
                "message": message,
                "data": data or {},
                "timestamp": int(time.time() * 1000),
            }) + "\n")
    except Exception:
        pass
# #endregion


def _generate_content_resilient(*, contents: str, config: types.GenerateContentConfig, max_retries: int = 2):
    """Prefer a recently successful model and cool down models with recent failures."""
    global _preferred_gemini_model

    last_error: Exception | None = None
    seen: set[str] = set()
    configured_models = [m for m in GEMINI_MODEL_CANDIDATES if not (m in seen or seen.add(m))]
    now = time.monotonic()
    with _model_state_lock:
        preferred = _preferred_gemini_model
        ready_models = [
            model for model in configured_models
            if _gemini_model_retry_after.get(model, 0) <= now
        ]
    models = ready_models or configured_models
    if preferred in models:
        models.remove(preferred)
        models.insert(0, preferred)

    for model in models:
        attempts = max_retries if model == (preferred or models[0]) else 1
        for attempt in range(1, attempts + 1):
            try:
                # #region agent log
                _dbg("D", "agent.py:_generate_content_resilient", "attempt", {
                    "model": model, "attempt": attempt,
                })
                # #endregion
                response = _get_gemini_client().models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                with _model_state_lock:
                    _preferred_gemini_model = model
                    _gemini_model_retry_after.pop(model, None)
                return response
            except Exception as e:
                last_error = e
                err = str(e)
                # #region agent log
                _dbg("D", "agent.py:_generate_content_resilient", "attempt_failed", {
                    "model": model,
                    "attempt": attempt,
                    "error_type": type(e).__name__,
                    "error": err[:400],
                })
                # #endregion
                transient = "503" in err or "UNAVAILABLE" in err or "high demand" in err.lower()
                retired = "404" in err or "no longer available" in err.lower() or "NOT_FOUND" in err
                if transient or retired:
                    cooldown = 10.0 if transient else 3600.0
                    with _model_state_lock:
                        _gemini_model_retry_after[model] = time.monotonic() + cooldown
                if retired:
                    break  # try next model immediately
                if transient and attempt < max_retries:
                    time.sleep(0.15 * attempt)
                    continue
                if transient:
                    break  # next model
                raise
    assert last_error is not None
    raise last_error


class SupportAgentState(TypedDict):
    org_id: str
    sender_phone: str
    incoming_text: str
    keyword_triggered: bool
    simple_greeting: bool
    triage: Optional[TriageDecision]
    retrieved_docs: list[str]
    draft_reply: Optional[str]
    route_status: str
    escalation_reason: Optional[str]


def guardrail_node(state: SupportAgentState) -> dict:
    tenant = get_tenant(state["org_id"])
    lower_text = state["incoming_text"].lower()
    triggered = any(kw.lower() in lower_text for kw in tenant.escalation_keywords)
    normalized = lower_text.strip().strip(".!?, ")
    simple_greeting = normalized in {
        "hi", "hello", "hey", "hi there", "hello there",
        "good morning", "good afternoon", "good evening",
    }
    return {"keyword_triggered": triggered, "simple_greeting": simple_greeting}


def quick_greeting_node(state: SupportAgentState) -> dict:
    """Answer standalone greetings locally without calling Gemini or RAG."""
    tenant = get_tenant(state["org_id"])
    return {
        "triage": None,
        "retrieved_docs": [],
        "draft_reply": (
            f"Hi! Welcome to {tenant.org_name}. I can help with "
            f"{tenant.industry} questions. What can I help you with?"
        ),
        "route_status": "auto_sent",
        "escalation_reason": None,
    }


def triage_node(state: SupportAgentState) -> dict:
    tenant = get_tenant(state["org_id"])
    prompt = f"""
    You are an AI support triage classifier for {tenant.org_name} ({tenant.industry}).
    Analyze the incoming WhatsApp message and classify its intent, sentiment, and confidence.

    Intent definitions:
    - FAQ: a question about the organization's products, services, policies, or operations.
    - lead_inquiry: interest in buying, booking, or starting the organization's services.
    - complaint_or_escalation: a complaint, urgent issue, or request needing human attention.
    - spam: ONLY promotional ads, phishing links, or bot gibberish. Do not label harmless
      unrelated questions as spam.
    - out_of_scope: a harmless question unrelated to the organization's domain, such as
      booking flights, asking about weather, or requesting personal information. Use this
      for off-topic messages that are not spam.

    Message: "{state['incoming_text']}"
    """
    try:
        response = _generate_content_resilient(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TriageDecision,
                temperature=0.1,
            ),
        )
        parsed = response.parsed
        if parsed is None and response.text:
            parsed = TriageDecision.model_validate_json(response.text)
        # #region agent log
        _dbg("B", "agent.py:triage_node", "triage_api_ok", {
            "parsed_is_none": parsed is None,
            "parsed_type": type(parsed).__name__,
            "has_text": bool(getattr(response, "text", None)),
        })
        # #endregion
        return {"triage": parsed}
    except Exception as e:
        # #region agent log
        _dbg("D", "agent.py:triage_node", "triage_api_failed", {
            "error_type": type(e).__name__,
            "error": str(e)[:800],
            "traceback": traceback.format_exc()[-1000:],
        })
        # #endregion
        raise


def rag_and_draft_node(state: SupportAgentState) -> dict:
    tenant = get_tenant(state["org_id"])
    triage = state["triage"]

    if triage and triage.intent == "spam":
        return {"retrieved_docs": [], "draft_reply": None}

    if triage and triage.intent == "out_of_scope":
        draft = (
            f"Thanks for reaching out to {tenant.org_name}. We help with "
            f"{tenant.industry} services, so I can’t assist with unrelated requests "
            "or private personal information. I’d be happy to help with questions "
            f"about {tenant.org_name} and our services."
        )
        return {"retrieved_docs": [], "draft_reply": draft}

    try:
        docs = retrieve_org_context(state["org_id"], state["incoming_text"], top_k=2)
        # #region agent log
        _dbg("C", "agent.py:rag_and_draft_node", "retrieve_ok", {
            "doc_count": len(docs),
            "org_id": state["org_id"],
        })
        # #endregion
    except Exception as e:
        # #region agent log
        _dbg("C", "agent.py:rag_and_draft_node", "retrieve_failed", {
            "error_type": type(e).__name__,
            "error": str(e)[:800],
        })
        # #endregion
        raise

    context_block = "\n".join(f"- {d}" for d in docs)

    prompt = f"""
    You are the WhatsApp AI Support Agent for {tenant.org_name}.
    Tone: {tenant.tone}

    STRICT RULES:
    1. Answer ONLY using the verified organization context below.
    2. Keep the reply concise and formatted for WhatsApp (2-4 short sentences max).
    3. If the answer is not in the context, politely state that a human specialist will follow up shortly.

    VERIFIED CONTEXT:
    {context_block}

    CUSTOMER MESSAGE:
    "{state['incoming_text']}"
    """
    try:
        response = _generate_content_resilient(
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        draft = (response.text or "").strip()
        # #region agent log
        _dbg("D", "agent.py:rag_and_draft_node", "draft_api_ok", {"draft_len": len(draft)})
        # #endregion
        return {"retrieved_docs": docs, "draft_reply": draft}
    except Exception as e:
        # #region agent log
        _dbg("D", "agent.py:rag_and_draft_node", "draft_api_failed", {
            "error_type": type(e).__name__,
            "error": str(e)[:800],
        })
        # #endregion
        raise


def keyword_escalate_node(state: SupportAgentState) -> dict:
    """Deterministic safety path — no LLM call when high-risk keywords match."""
    tenant = get_tenant(state["org_id"])
    triage = TriageDecision(
        intent="complaint_or_escalation",
        sentiment="negative",
        confidence=1.0,
        reasoning="Matched organization high-risk escalation keyword",
    )
    draft = (
        f"Thank you for contacting {tenant.org_name}. Your message has been flagged for "
        "immediate human review for safety reasons. A specialist will follow up shortly. "
        "If this is an emergency, please contact local emergency services."
    )
    # #region agent log
    _dbg("B", "agent.py:keyword_escalate_node", "keyword_short_circuit", {
        "org_id": state["org_id"],
    })
    # #endregion
    return {
        "triage": triage,
        "retrieved_docs": [],
        "draft_reply": draft,
        "route_status": "queued_for_human",
        "escalation_reason": "Matched organization high-risk escalation keyword",
    }


def routing_node(state: SupportAgentState) -> dict:
    tenant = get_tenant(state["org_id"])
    triage = state["triage"]

    # #region agent log
    _dbg("B", "agent.py:routing_node", "routing_enter", {
        "triage_is_none": triage is None,
        "keyword_triggered": state.get("keyword_triggered"),
        "intent": getattr(triage, "intent", None) if triage else None,
        "sentiment": getattr(triage, "sentiment", None) if triage else None,
        "confidence": getattr(triage, "confidence", None) if triage else None,
    })
    # #endregion

    if triage is None:
        return {
            "route_status": "queued_for_human",
            "escalation_reason": "Triage unavailable — defaulting to human review",
        }

    if triage.intent == "spam":
        return {"route_status": "ignored_spam", "escalation_reason": "Classified as spam"}

    if state["keyword_triggered"]:
        return {
            "route_status": "queued_for_human",
            "escalation_reason": "Matched organization high-risk escalation keyword"
        }

    if triage.intent == "out_of_scope":
        if triage.confidence < tenant.confidence_threshold:
            return {
                "route_status": "queued_for_human",
                "escalation_reason": (
                    f"Out-of-scope classification confidence {triage.confidence:.2f} "
                    f"below threshold {tenant.confidence_threshold}"
                ),
            }
        return {"route_status": "auto_sent", "escalation_reason": None}

    if triage.sentiment == "negative" or triage.intent == "complaint_or_escalation":
        return {
            "route_status": "queued_for_human",
            "escalation_reason": f"Negative sentiment / complaint ({triage.reasoning})"
        }

    if triage.confidence < tenant.confidence_threshold:
        return {
            "route_status": "queued_for_human",
            "escalation_reason": f"Confidence {triage.confidence:.2f} below threshold {tenant.confidence_threshold}"
        }

    return {"route_status": "auto_sent", "escalation_reason": None}


def _after_guardrail(state: SupportAgentState) -> str:
    if state.get("keyword_triggered"):
        return "keyword_escalate"
    return "quick_greeting" if state.get("simple_greeting") else "triage"


# Assemble and compile the LangGraph StateGraph
builder = StateGraph(SupportAgentState)
builder.add_node("guardrail", guardrail_node)
builder.add_node("keyword_escalate", keyword_escalate_node)
builder.add_node("quick_greeting", quick_greeting_node)
builder.add_node("triage", triage_node)
builder.add_node("rag_and_draft", rag_and_draft_node)
builder.add_node("router", routing_node)

builder.add_edge(START, "guardrail")
builder.add_conditional_edges("guardrail", _after_guardrail, {
    "keyword_escalate": "keyword_escalate",
    "quick_greeting": "quick_greeting",
    "triage": "triage",
})
builder.add_edge("keyword_escalate", END)
builder.add_edge("quick_greeting", END)
builder.add_edge("triage", "rag_and_draft")
builder.add_edge("rag_and_draft", "router")
builder.add_edge("router", END)

support_graph = builder.compile()
