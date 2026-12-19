from unittest.mock import MagicMock

from app.services import vector_store


def test_tenant_isolation(monkeypatch):

    # Store separate mock vector stores for each tenant
    tenant_data = {}

    class FakePineconeVectorStore:

        def __init__(
            self,
            index_name,
            embedding,
            namespace,
            pinecone_api_key
        ):
            self.namespace = namespace
            tenant_data.setdefault(namespace, [])

        def add_documents(self, documents, ids=None):
            tenant_data[self.namespace].extend(documents)

        def similarity_search(self, query, k=5):
            return tenant_data[self.namespace][:k]

    # Replace the real Pinecone vector store with our fake one
    monkeypatch.setattr(
        vector_store,
        "PineconeVectorStore",
        FakePineconeVectorStore
    )

    # Insert a document for tenant acme
    acme_store = vector_store.get_vector_store("acme")

    document = MagicMock()
    document.page_content = "Asana is a project management tool."

    acme_store.add_documents(
        documents=[document],
        ids=["document-1"]
    )

    # Search as acme
    acme_results = vector_store.get_vector_store(
        "acme"
    ).similarity_search("Asana", k=5)

    # Search as globex
    globex_results = vector_store.get_vector_store(
        "globex"
    ).similarity_search("Asana", k=5)

    # Verify tenant isolation
    assert len(acme_results) == 1
    assert len(globex_results) == 0
