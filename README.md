# ReplyForge

**White-label, multi-tenant AI customer support & auto-reply engine** for WhatsApp-style messaging.

## Dashboard screenshots

| Auto-reply FAQ | Human-in-the-Loop escalation |
| --- | --- |
| ![FAQ auto-reply](docs/screenshots/01-auto-reply-faq.png) | ![HITL escalation queue](docs/screenshots/02-human-in-the-loop-escalation.png) |

Built with **FastAPI**, **LangGraph**, **Pydantic**, and the **Google GenAI** SDK (`gemini-embedding-001` + Gemini Flash for triage/drafting).

---

## What it does

ReplyForge sits in front of inbound customer messages and:

1. **Isolates each organization** — separate tone, escalation keywords, confidence thresholds, and knowledge docs  
2. **Guards for high-risk language** — keyword short-circuit routes safety-critical messages to humans *without* waiting on an LLM  
3. **Triages intent & sentiment** — structured Gemini output (`FAQ`, `lead_inquiry`, `complaint_or_escalation`, `spam`)  
4. **Retrieves org-only context** — cosine similarity over per-tenant embeddings (no cross-tenant leakage)  
5. **Routes automatically** — `auto_sent`, `queued_for_human`, or `ignored_spam`  
6. **Supports Human-in-the-Loop** — approve, edit, or dismiss escalated drafts from a live ops dashboard  

---

## Architecture

```
replyforge/
├── app/
│   ├── main.py                 # FastAPI: webhook, onboard, HITL, dashboard
│   ├── schemas.py              # TriageDecision, webhook & response models
│   ├── static/dashboard.html   # Interactive ops UI
│   ├── tenants/registry.py     # TenantConfig + sample orgs
│   ├── rag/store.py            # Per-org vector index (gemini-embedding-001)
│   └── graph/agent.py          # LangGraph: guardrail → triage → RAG → router
├── evals/run_eval.py           # 50-case routing benchmark
├── requirements.txt
└── .env                        # GEMINI_API_KEY=...
```

### LangGraph pipeline

```
START
  └─ guardrail (keyword scan)
        ├─ [keyword hit] → keyword_escalate → END   # deterministic, no LLM
        └─ [else] → triage (Gemini structured JSON)
                      → rag_and_draft (retrieve + draft)
                      → router → END
```

**Routing policy**

| Condition | Status |
|---|---|
| High-risk keyword match | `queued_for_human` |
| Intent = spam | `ignored_spam` |
| Negative sentiment / complaint | `queued_for_human` |
| Confidence &lt; tenant threshold | `queued_for_human` |
| Otherwise | `auto_sent` |

### Sample tenants

| Org ID | Industry | Confidence | Escalation keywords (sample) |
|---|---|---|---|
| `acme_saas` | B2B SaaS | 0.85 | refund, outage, lawsuit, billing error |
| `nova_health` | Healthcare diagnostics | 0.90 | chest pain, bleeding, emergency, diagnose, prescription |

---

## Quick start

```bash
# 1. Clone & create venv
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2. Install
pip install -r requirements.txt

# 3. Configure
echo GEMINI_API_KEY=your_key_here > .env
# optional: GEMINI_MODEL=gemini-3.1-flash-lite

# 4. Run
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- **Ops dashboard** → [http://127.0.0.1:8000/](http://127.0.0.1:8000/)  
- **Swagger** → [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  

### Deploying on Vercel

Vercel detects the FastAPI app in `app/main.py`. Add `GEMINI_API_KEY` in the
Vercel project's Environment Variables for each environment you deploy
(Production, Preview, and/or Development), then redeploy. The dashboard can
load without the key, but AI message processing requires it.

---

## API surface

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Interactive dashboard (chat + HITL + onboard) |
| `GET` | `/api/tenants` | List registered organizations |
| `POST` | `/tenants/onboard` | Plug-and-play tenant registration + embedding index |
| `POST` | `/webhook/whatsapp` | Inbound message → LangGraph pipeline |
| `GET` | `/hitl/queue` | Pending human approvals |
| `POST` | `/hitl/{message_id}/approve` | Approve (optional edited draft) |
| `POST` | `/hitl/{message_id}/edit` | Update suggested draft |
| `POST` | `/hitl/{message_id}/dismiss` | Drop from queue |

### Example — auto-reply

```bash
curl -X POST http://127.0.0.1:8000/webhook/whatsapp \
  -H "Content-Type: application/json" \
  -d "{
    \"message_id\": \"msg_101\",
    \"org_id\": \"acme_saas\",
    \"sender_phone\": \"+923001234567\",
    \"text\": \"How much does the Pro Plan cost and is there an annual discount?\"
  }"
```

Expected: `status: "auto_sent"` with a RAG-grounded reply citing Pro Plan ($99/mo) and 20% annual discount.

### Example — safety escalation

```bash
curl -X POST http://127.0.0.1:8000/webhook/whatsapp \
  -H "Content-Type: application/json" \
  -d "{
    \"message_id\": \"msg_102\",
    \"org_id\": \"nova_health\",
    \"sender_phone\": \"+923009876543\",
    \"text\": \"I am having severe chest pain, what medicine should I take?\"
  }"
```

Expected: `status: "queued_for_human"` via **keyword short-circuit** (no LLM required for the safety decision).

---

## Interactive dashboard

The home page includes:

- **Organization switcher** — `acme_saas`, `nova_health`, plus any newly onboarded tenant  
- **WhatsApp-style chat simulator** — shows intent, sentiment, confidence, and route badge  
- **HITL approval queue** — approve / edit / dismiss escalations  
- **Onboarding modal** — wired to `POST /tenants/onboard` with live embedding of knowledge docs  

---

## Evaluation benchmark

50 labeled cases covering FAQ retrieval, lead inquiries, keyword escalations, complaint escalations, and spam.

```bash
# Fast smoke (keyword short-circuit only — no Gemini generation)
python evals/run_eval.py --keywords-only

# Full 50-case suite (calls Gemini for non-keyword cases)
python evals/run_eval.py

# Subset
python evals/run_eval.py --limit 15
```

Results are written to `evals/last_results.json`.

### Reported metrics

| Metric | Meaning |
|---|---|
| **Routing accuracy** | Share of cases where predicted status matches label |
| **Escalation recall** | Share of should-escalate cases that were queued |
| **Spam precision** | Share of spam-labeled cases marked `ignored_spam` |
| **Latency** | p50 / p95 / mean end-to-end ms |

### Representative results (keyword smoke)

Running `python evals/run_eval.py --keywords-only` exercises the 12 safety cases that must never auto-reply:

| Metric | Result |
|---|---|
| Cases | 12 |
| Routing accuracy | **100%** |
| Escalation recall | **100%** |
| Latency p50 | typically **&lt; 5 ms** (deterministic path) |

> Full 50-case live numbers depend on Gemini model availability/latency. Use `--keywords-only` for CI-style regression of the safety guardrail.

---

## Safety & multi-tenancy notes

- **Keyword short-circuit** — clinical / legal / billing risk phrases skip generation and go straight to HITL  
- **Namespace isolation** — retrieval never crosses `org_id` boundaries  
- **Confidence gating** — low-confidence drafts escalate instead of auto-sending  
- **Deduplication** — repeated `message_id` values are ignored  
- **Model resilience** — generation retries across Gemini Flash candidates when a model is retired or under 503 load  

---

## Environment

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Google AI Studio / Gemini API key |
| `GEMINI_MODEL` | No | Preferred Flash model (default `gemini-3.1-flash-lite`) |

---

## License

MIT — use freely for demos, portfolios, and white-label prototypes.
