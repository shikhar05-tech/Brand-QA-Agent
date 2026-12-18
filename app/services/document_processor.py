import hashlib

from langchain_core.documents import Document

from app.services.text_splitter import split_text


def process_document(
    content: str,
    tenant_id: str,
    source: str,
    brand: str,
    document_identifier: str
):

    # --------------------------------------------------
    # STEP 1: Validate input data
    # --------------------------------------------------

    if not content or not content.strip():
        raise ValueError("Document content cannot be empty")

    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id cannot be empty")

    # --------------------------------------------------
    # STEP 2: Generate a unique and stable document ID
    # --------------------------------------------------

    doc_id = hashlib.sha256(
        document_identifier.encode("utf-8")
    ).hexdigest()

    # --------------------------------------------------
    # STEP 3: Split document content into smaller chunks
    # --------------------------------------------------

    chunks = split_text(content)

    # --------------------------------------------------
    # STEP 4: Initialize lists for documents and IDs
    # --------------------------------------------------

    documents = []
    vector_ids = []

    # --------------------------------------------------
    # STEP 5: Create metadata and Document objects
    # --------------------------------------------------

    for index, chunk in enumerate(chunks):

        metadata = {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "chunk_index": index,
            "source": source,
            "brand": brand
        }

        document = Document(
            page_content=chunk,
            metadata=metadata
        )

        documents.append(document)

        # --------------------------------------------------
        # STEP 6: Generate a unique ID for every chunk
        # --------------------------------------------------

        vector_id = f"{doc_id}-{index}"

        vector_ids.append(vector_id)

    # --------------------------------------------------
    # STEP 7: Return processed documents and their IDs
    # --------------------------------------------------

    return documents, vector_ids
