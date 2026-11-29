from contextlib import asynccontextmanager
from pathlib import Path
import json
import time
import traceback
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.schemas import IncomingWebhookMessage, AgentResponsePayload
from app.tenants.registry import TenantConfig, TENANTS
from app.rag.store import index_all_tenants, embed_text, VECTOR_INDEX, delete_org_index
from app.graph.agent import support_graph

PROCESSED_MESSAGE_IDS: set[str] = set()
HUMAN_APPROVAL_QUEUE: list[dict] = []
STATIC_DIR = Path(__file__).parent / "static"

# #region agent log
_DEBUG_LOG_PATH = Path(__file__).resolve().parents[1] / "debug-f6b2c4.log"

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


class HitlEditPayload(BaseModel):
    edited_draft: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # #region agent log
    _dbg("E", "main.py:lifespan", "startup_index_begin", {"tenant_count": len(TENANTS)})
    # #endregion
    try:
        index_all_tenants()
        # #region agent log
        _dbg("E", "main.py:lifespan", "startup_index_ok", {
            "indexed_orgs": list(VECTOR_INDEX.keys()),
            "doc_counts": {k: len(v) for k, v in VECTOR_INDEX.items()},
        })
        # #endregion
    except Exception as e:
        # #region agent log
        _dbg("E", "main.py:lifespan", "startup_index_failed", {
            "error_type": type(e).__name__,
            "error": str(e)[:500],
        })
        # #endregion
        # Keep dashboard and non-AI routes available if Gemini credentials or
        # the embedding provider are temporarily unavailable.
        for org_id in TENANTS:
            VECTOR_INDEX[org_id] = []
    yield


app = FastAPI(
    title="ReplyForge — Multi-Tenant Agentic Customer Support & Triage Engine",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    html_path = STATIC_DIR / "dashboard.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Dashboard template missing")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/tenants")
def get_tenants():
    """Return active tenants as a JSON array for the dashboard selector."""
    return [
        {
            "org_id": t.org_id,
            "org_name": t.org_name,
            "industry": t.industry,
        }
        for t in TENANTS.values()
    ]


@app.get("/api/tenants")
def list_tenants():
    """Retain the original wrapped response for existing API clients."""
    return {
        "tenants": [
            {
                "org_id": t.org_id,
                "org_name": t.org_name,
                "industry": t.industry,
                "confidence_threshold": t.confidence_threshold,
                "docs_indexed": len(VECTOR_INDEX.get(t.org_id, [])),
            }
            for t in TENANTS.values()
        ]
    }


@app.delete("/tenants/{org_id}")
def delete_organization(org_id: str):
    if org_id not in TENANTS:
        raise HTTPException(status_code=404, detail="Organization not registered")

    del TENANTS[org_id]
    delete_org_index(org_id)
    HUMAN_APPROVAL_QUEUE[:] = [
        item for item in HUMAN_APPROVAL_QUEUE if item.get("org_id") != org_id
    ]
    return {"status": "deleted", "org_id": org_id}


@app.post("/tenants/onboard")
def onboard_organization(config: TenantConfig):
    """Allows any new organization to plug in their rules and knowledge docs."""
    TENANTS[config.org_id] = config
    VECTOR_INDEX[config.org_id] = [
        (doc, embed_text(doc)) for doc in config.knowledge_docs
    ]
    return {
        "status": "onboarded",
        "org_id": config.org_id,
        "docs_indexed": len(config.knowledge_docs),
    }


@app.post("/webhook/whatsapp", response_model=AgentResponsePayload)
def handle_whatsapp_webhook(payload: IncomingWebhookMessage):
    # #region agent log
    _dbg("A", "main.py:handle_whatsapp_webhook", "webhook_enter", {
        "message_id": payload.message_id,
        "org_id": payload.org_id,
        "text_len": len(payload.text),
    })
    # #endregion

    if payload.message_id in PROCESSED_MESSAGE_IDS:
        return AgentResponsePayload(
            message_id=payload.message_id,
            org_id=payload.org_id,
            status="duplicate_ignored",
        )
    PROCESSED_MESSAGE_IDS.add(payload.message_id)

    if payload.org_id not in TENANTS:
        raise HTTPException(status_code=404, detail="Organization not registered")

    try:
        result = support_graph.invoke({
            "org_id": payload.org_id,
            "sender_phone": payload.sender_phone,
            "incoming_text": payload.text,
            "keyword_triggered": False,
            "simple_greeting": False,
            "triage": None,
            "retrieved_docs": [],
            "draft_reply": None,
            "route_status": "",
            "escalation_reason": None,
        })
        # #region agent log
        triage_obj = result.get("triage")
        _dbg("B", "main.py:handle_whatsapp_webhook", "graph_invoke_ok", {
            "route_status": result.get("route_status"),
            "has_triage": triage_obj is not None,
            "keyword_triggered": result.get("keyword_triggered"),
        })
        # #endregion
    except Exception as e:
        # #region agent log
        _dbg("B", "main.py:handle_whatsapp_webhook", "graph_invoke_failed", {
            "error_type": type(e).__name__,
            "error": str(e)[:800],
            "traceback": traceback.format_exc()[-1500:],
        })
        # #endregion
        if isinstance(e, RuntimeError) and "GEMINI_API_KEY is not configured" in str(e):
            raise HTTPException(
                status_code=503,
                detail="AI processing is unavailable: GEMINI_API_KEY is not configured on the server.",
            ) from e
        raise HTTPException(status_code=502, detail=f"Agent pipeline failed: {type(e).__name__}") from e

    triage = result["triage"]
    status = result["route_status"]

    if status == "queued_for_human":
        HUMAN_APPROVAL_QUEUE.append({
            "message_id": payload.message_id,
            "org_id": payload.org_id,
            "sender_phone": payload.sender_phone,
            "customer_message": payload.text,
            "suggested_draft": result["draft_reply"],
            "reason": result["escalation_reason"],
            "queue_id": str(uuid.uuid4()),
        })

    return AgentResponsePayload(
        message_id=payload.message_id,
        org_id=payload.org_id,
        status=status,
        intent=triage.intent if triage else None,
        sentiment=triage.sentiment if triage else None,
        confidence=triage.confidence if triage else None,
        reply_text=result["draft_reply"],
        escalation_reason=result["escalation_reason"],
    )


@app.get("/hitl/queue")
def get_human_approval_queue():
    """Displays messages paused for human agent approval."""
    return {"pending_count": len(HUMAN_APPROVAL_QUEUE), "items": HUMAN_APPROVAL_QUEUE}


def _pop_queue_item(message_id: str) -> dict:
    for i, item in enumerate(HUMAN_APPROVAL_QUEUE):
        if item["message_id"] == message_id:
            return HUMAN_APPROVAL_QUEUE.pop(i)
    raise HTTPException(status_code=404, detail="Message not found in HITL queue")


@app.post("/hitl/{message_id}/approve")
def approve_hitl(message_id: str, body: HitlEditPayload | None = None):
    item = _pop_queue_item(message_id)
    final_reply = (body.edited_draft if body else None) or item.get("suggested_draft") or ""
    return {
        "status": "approved",
        "message_id": message_id,
        "org_id": item["org_id"],
        "final_reply": final_reply,
    }


@app.post("/hitl/{message_id}/edit")
def edit_hitl(message_id: str, body: HitlEditPayload):
    for item in HUMAN_APPROVAL_QUEUE:
        if item["message_id"] == message_id:
            item["suggested_draft"] = body.edited_draft
            return {"status": "edited", "message_id": message_id, "suggested_draft": body.edited_draft}
    raise HTTPException(status_code=404, detail="Message not found in HITL queue")


@app.post("/hitl/{message_id}/dismiss")
def dismiss_hitl(message_id: str):
    item = _pop_queue_item(message_id)
    return {"status": "dismissed", "message_id": message_id, "org_id": item["org_id"]}
