from fastapi import APIRouter, HTTPException

from app.config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    LLM_MODEL
)

from pinecone import Pinecone
from langchain_google_genai import ChatGoogleGenerativeAI


router = APIRouter()


@router.get("/health")
async def health_check():

    health_status = {
        "pinecone": "unavailable",
        "llm": "unavailable"
    }

    # STEP 1: Check Pinecone connection
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)

        index = pc.Index(PINECONE_INDEX_NAME)

        index.describe_index_stats()

        health_status["pinecone"] = "healthy"

    except Exception:
        health_status["pinecone"] = "unhealthy"

    # STEP 2: Check Gemini connection
    try:
        llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL
        )

        await llm.ainvoke("Reply with only: OK")

        health_status["llm"] = "healthy"

    except Exception:
        health_status["llm"] = "unhealthy"

    # STEP 3: Return overall health
    overall_healthy = all(
        status == "healthy"
        for status in health_status.values()
    )

    if not overall_healthy:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "services": health_status
            }
        )

    return {
        "status": "healthy",
        "services": health_status
    }