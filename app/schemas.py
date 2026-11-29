from pydantic import BaseModel, Field
from typing import Literal, Optional

class TriageDecision(BaseModel):
    intent: Literal["FAQ", "lead_inquiry", "complaint_or_escalation", "out_of_scope", "spam"] = Field(
        description="Primary intent of the customer message."
    )
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Detected emotional tone of the user."
    )
    confidence: float = Field(
        description="Confidence score between 0.0 and 1.0."
    )
    reasoning: str = Field(
        description="Brief one-sentence explanation for the classification."
    )

class IncomingWebhookMessage(BaseModel):
    message_id: str
    org_id: str
    sender_phone: str
    text: str

class AgentResponsePayload(BaseModel):
    message_id: str
    org_id: str
    status: Literal["auto_sent", "queued_for_human", "ignored_spam", "duplicate_ignored"]
    intent: Optional[str] = None
    sentiment: Optional[str] = None
    confidence: Optional[float] = None
    reply_text: Optional[str] = None
    escalation_reason: Optional[str] = None
