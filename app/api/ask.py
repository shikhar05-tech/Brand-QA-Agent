
import asyncio
import httpx

from fastapi import APIRouter, HTTPException

from app.agent.graph import brand_qa_graph
from app.models.request_models import AskRequest
from app.models.response_models import AskResponse, Citation

router = APIRouter()


@router.post(
    "/tenants/{tenant_id}/ask",
    response_model=AskResponse
)
async def ask_question(
    tenant_id: str,
    request: AskRequest
):
    # STEP 0: Validate tenant ID
    if not tenant_id or not tenant_id.strip():
        raise HTTPException(
            status_code=400,
            detail="tenant_id cannot be empty"
        )

    # STEP 1: Get the user's question
    question = request.question

    # STEP 2: Initialize LangGraph state
    initial_state = {
        "tenant_id": tenant_id,
        "question": question,
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "retry_count": 0,
        "retry_pending": False,
        "answer": "",
        "found_in_corpus": False,
        "trace": []
    }

    # STEP 3: Execute the LangGraph workflow
    try:
        result = await brand_qa_graph.ainvoke(initial_state)

    except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException):
        raise HTTPException(
            status_code=504,
            detail="The AI service timed out. Please try again."
        )

    # STEP 4: Prepare citations
    citations = []

    for document in result["relevant_chunks"]:
        metadata = document.metadata

        citations.append(
            Citation(
                brand=metadata.get("brand", ""),
                source=metadata.get("source", ""),
                chunk_index=metadata.get("chunk_index", 0)
            )
        )

    # STEP 5: Prepare answer
    if result["found_in_corpus"]:
        answer = result["answer"]
    else:
        answer = (
            "I couldn't find relevant information in the "
            "available documents, even after retrying the search."
        )

    # STEP 6: Return response
    return AskResponse(
        answer=answer,
        found_in_corpus=result["found_in_corpus"],
        citations=citations,
        retry_count=result["retry_count"],
        trace=result["trace"]
    )
