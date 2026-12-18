from fastapi import FastAPI

from app.api.ingest import router as ingest_router
from app.api.ask import router as ask_router
from app.api.health import router as health_router


# Create FastAPI application
app = FastAPI(
    title="Brand Q&A Agent",
    description="Multi-tenant AI-powered Brand Question Answering System",
    version="1.0.0"
)


# Register API routers
app.include_router(ingest_router)
app.include_router(ask_router)
app.include_router(health_router)


@app.get("/")
async def root():
    return {
        "message": "Brand Q&A Agent API is running"
    }