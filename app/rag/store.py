import os
import numpy as np
from google import genai
from dotenv import load_dotenv
from app.tenants.registry import TENANTS

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# In-memory isolated vector store: { org_id: [(doc_text, embedding_vector), ...] }
VECTOR_INDEX: dict[str, list[tuple[str, np.ndarray]]] = {}


def embed_text(text: str) -> np.ndarray:
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return np.array(res.embeddings[0].values, dtype=np.float32)


def index_all_tenants() -> None:
    """Embeds each organization's documents into isolated namespaces."""
    for org_id, config in TENANTS.items():
        VECTOR_INDEX[org_id] = []
        for doc in config.knowledge_docs:
            vec = embed_text(doc)
            VECTOR_INDEX[org_id].append((doc, vec))


def delete_org_index(org_id: str) -> None:
    """Remove one organization's isolated vector namespace, if present."""
    VECTOR_INDEX.pop(org_id, None)


def retrieve_org_context(org_id: str, query: str, top_k: int = 2) -> list[str]:
    """Retrieves top-k relevant documents strictly within the organization's namespace."""
    if org_id not in VECTOR_INDEX or not VECTOR_INDEX[org_id]:
        return []

    query_vec = embed_text(query)
    scored_docs = []
    for doc_text, doc_vec in VECTOR_INDEX[org_id]:
        similarity = float(
            np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
        )
        scored_docs.append((similarity, doc_text))

    scored_docs.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored_docs[:top_k]]
