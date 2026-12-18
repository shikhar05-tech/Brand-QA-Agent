
from fastapi import APIRouter

from app.models.request_models import IngestRequest
from app.services.document_loader import load_document
from app.services.document_processor import process_document
from app.services.vector_store import get_vector_store

router = APIRouter()


@router.post("/tenants/{tenant_id}/ingest")
async def ingest_documents(
    tenant_id: str,
    request: IngestRequest
):

    # --------------------------------------------------
    # STEP 1: Initialize lists to collect processed data
    # --------------------------------------------------

    all_documents = []
    all_vector_ids = []

    # --------------------------------------------------
    # STEP 2: Process each document received in request
    # --------------------------------------------------

    for document in request.documents:

        content = await load_document(
            url=str(document.url) if document.url else None,
            text=document.text
        )

        # --------------------------------------------------
        # STEP 3: Determine the document source
        # --------------------------------------------------

        source = document.source or (
            str(document.url) if document.url else "manual"
        )

        # --------------------------------------------------
        # STEP 4: Split content and attach metadata
        # --------------------------------------------------

        documents, vector_ids = process_document(
            content=content,
            tenant_id=tenant_id,
            source=source,
            brand=document.brand,
            document_identifier=(
                str(document.url) if document.url else document.text
            )
        )

        # --------------------------------------------------
        # STEP 5: Collect all chunks and their IDs
        # --------------------------------------------------

        all_documents.extend(documents)
        all_vector_ids.extend(vector_ids)

    # --------------------------------------------------
    # STEP 6: Store all processed documents in Pinecone
    # --------------------------------------------------

    vector_store = get_vector_store(tenant_id)

    vector_store.add_documents(
        documents=all_documents,
        ids=all_vector_ids
    )

    # --------------------------------------------------
    # STEP 7: Return ingestion information
    # --------------------------------------------------

    return {
        "documents_stored": len(request.documents),
        "chunks_stored": len(all_documents)
    }
