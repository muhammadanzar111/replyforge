from pydantic import BaseModel

class TenantConfig(BaseModel):
    org_id: str
    org_name: str
    industry: str
    tone: str
    confidence_threshold: float = 0.85
    escalation_keywords: list[str]
    knowledge_docs: list[str]

# Sample pre-loaded organizations to demonstrate multi-tenancy
TENANTS: dict[str, TenantConfig] = {
    "acme_saas": TenantConfig(
        org_id="acme_saas",
        org_name="Acme Cloud Solutions",
        industry="B2B SaaS",
        tone="Professional, concise, and helpful",
        confidence_threshold=0.85,
        escalation_keywords=["refund", "cancel subscription", "outage", "lawsuit", "billing error"],
        knowledge_docs=[
            "Starter Plan costs $29/month and includes 5 team seats and 10,000 API calls.",
            "Pro Plan costs $99/month and includes unlimited seats, 100,000 API calls, and priority Slack support.",
            "Annual billing gives a 20% discount across all plans.",
            "API rate limits reset every hour on the top of the hour."
        ]
    ),
    "nova_health": TenantConfig(
        org_id="nova_health",
        org_name="Nova Diagnostic Clinic",
        industry="Healthcare Diagnostics",
        tone="Empathetic, clear, and strictly non-diagnostic",
        confidence_threshold=0.90,
        escalation_keywords=["chest pain", "bleeding", "emergency", "diagnose", "prescription"],
        knowledge_docs=[
            "Clinic hours are Monday to Saturday, 8:00 AM to 8:00 PM.",
            "Lipid profile and fasting blood sugar tests require 10 to 12 hours of fasting (water is permitted).",
            "Standard lab reports are delivered via WhatsApp and email within 24 hours.",
            "Home sample collection is free for orders above $50."
        ]
    )
}

def get_tenant(org_id: str) -> TenantConfig:
    if org_id not in TENANTS:
        raise ValueError(f"Unknown organization ID: {org_id}")
    return TENANTS[org_id]