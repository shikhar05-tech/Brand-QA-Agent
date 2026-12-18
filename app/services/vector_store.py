
from langchain_pinecone import PineconeVectorStore
from app.embeddings import embeddings

from app.config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME
)


def get_vector_store(tenant_id: str):
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id cannot be empty")

    return PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        namespace=tenant_id,
        pinecone_api_key=PINECONE_API_KEY
    )
