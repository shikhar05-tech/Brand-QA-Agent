
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import (
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS
)

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    output_dimensionality=EMBEDDING_DIMENSIONS,
    task_type="RETRIEVAL_DOCUMENT"
)
