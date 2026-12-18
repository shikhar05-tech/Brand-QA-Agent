from pydantic import BaseModel


class Citation(BaseModel):
    brand: str
    source: str
    chunk_index: int


class AskResponse(BaseModel):
    answer: str
    found_in_corpus: bool
    citations: list[Citation]
    retry_count: int
    trace: list[dict]