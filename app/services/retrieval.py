
from app.services.vector_store import get_vector_store


def retrieve_documents(
    question: str,
    tenant_id: str,
    k: int = 5
):
    # STEP 1: Validate the question
    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    # STEP 2: Get the vector store for the requested tenant
    vector_store = get_vector_store(tenant_id)

    # STEP 3: Search Pinecone for similar documents
    retrieved_documents = vector_store.similarity_search(
        query=question,
        k=k
    )

    # STEP 4: Return the retrieved documents
    return retrieved_documents
