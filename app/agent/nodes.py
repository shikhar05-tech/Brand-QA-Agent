from app.agent.state import AgentState
from app.services.retrieval import retrieve_documents
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import LLM_MODEL

llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    temperature=0
)

def retrieve_node(state: AgentState) -> dict:

    # STEP 1: Get tenant ID and current question
    tenant_id = state["tenant_id"]
    question = state["question"]

    # STEP 2: Retrieve the top 5 matching chunks
    retrieved_chunks = retrieve_documents(
        question=question,
        tenant_id=tenant_id,
        k=5
    )

    # STEP 3: Record retrieval in trace
    trace = state["trace"] + [
        {
            "node": "retrieve",
            "detail": f"{len(retrieved_chunks)} chunks retrieved"
        }
    ]

    # STEP 4: Return updated state
    return {
        "retrieved_chunks": retrieved_chunks,
        "relevant_chunks": [],
        "retry_pending": False,
        "trace": trace
    }
def extract_response_text(response) -> str:
    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []

        for item in content:
            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))

        return " ".join(text_parts).strip()

    return ""


async def grade_node(state: AgentState) -> dict:

    # STEP 1: Get the original question
    question = state["question"]

    # STEP 2: Get retrieved document chunks
    retrieved_chunks = state["retrieved_chunks"]

    # STEP 3: Prepare relevant chunks list
    relevant_chunks = []

    # STEP 4: Grade all retrieved chunks in a single Gemini API call
    if retrieved_chunks:

        documents_text = ""

        for i, document in enumerate(retrieved_chunks):
            documents_text += f"""
            Document {i + 1}:
            {document.page_content}
            """

        prompt = f"""
        You are a document relevance grader.

        User question:
        {question}

        Retrieved documents:
        {documents_text}

        Evaluate each document individually.

        Rules:
        1. Reply YES if the document directly answers the question.
        2. Reply YES if it provides related information that helps
           answer at least part of the question.
        3. Reply YES even if the exact numerical answer is missing.
        4. Reply NO only if the document is unrelated to the question.

        Return exactly one YES or NO for each document, in the same order.

        Example:
        YES
        NO
        YES
        NO
        YES

        Do not provide explanations.
        """

        response = await llm.ainvoke(prompt)

        response_text = extract_response_text(response)

        # Extract YES/NO decisions
        results = [
            line.strip().upper()
            for line in response_text.splitlines()
            if line.strip().upper() in ["YES", "NO"]
        ]

        # STEP 5: Keep only relevant documents
        for document, result in zip(retrieved_chunks, results):
            if result == "YES":
                relevant_chunks.append(document)

        # Fail safely if Gemini returns incomplete grading results
        if len(results) != len(retrieved_chunks):
            raise ValueError(
                "Gemini returned an invalid number of grading results"
            )

    # STEP 6: Prepare updated state
    updated_question = question
    retry_count = state["retry_count"]
    retry_pending = False

    # STEP 7: Rewrite question if no relevant chunks exist
    if not relevant_chunks and retry_count == 0:

        updated_question = await rewrite_question(question)

        retry_count += 1
        retry_pending = True

    # STEP 8: Update execution trace
    detail = (
        f"{len(relevant_chunks)} relevant chunks "
        f"out of {len(retrieved_chunks)} retrieved"
    )

    if retry_pending:
        detail += "; question rewritten for one retry"

    trace = state["trace"] + [
        {
            "node": "grade",
            "detail": detail
        }
    ]

    # STEP 9: Return updated state
    return {
        "question": updated_question,
        "relevant_chunks": relevant_chunks,
        "retry_count": retry_count,
        "retry_pending": retry_pending,
        "trace": trace
    }

async def answer_node(state: AgentState) -> dict:

    # STEP 1: Get the original question
    question = state["question"]

    # STEP 2: Get only the relevant chunks
    relevant_chunks = state["relevant_chunks"]

    # STEP 3: Combine the relevant chunk contents
    context = "\n\n".join(
        document.page_content
        for document in relevant_chunks
    )

    # STEP 4: Create the prompt for Gemini
    prompt = f"""
    You are a helpful brand research assistant.

    Answer the user's question using ONLY the information
    provided in the context below.

    If the context does not contain the answer, say that
    the information is not available in the provided documents.

    User question:
    {question}

    Context:
    {context}

    Provide a clear answer in 2-3 sentences.
    """

    # STEP 5: Ask Gemini to generate the answer
    response = await llm.ainvoke(prompt)

    answer = extract_response_text(response)

    # STEP 6: Update the execution trace
    trace = state["trace"] + [
        {
            "node": "answer",
            "detail": (
                f"Answer generated from "
                f"{len(relevant_chunks)} chunks"
            )
        }
    ]

    # STEP 7: Return updated state
    return {
        "answer": answer,
        "found_in_corpus": True,
        "trace": trace
    }


async def rewrite_question(question: str) -> str:
    prompt = f"""
    You are a search query rewriting assistant.

    Rewrite the user's question to make it clearer for
    searching a document knowledge base.

    Instructions:
    - Preserve the original meaning.
    - Keep important brand names and entities.
    - Do not introduce new facts.
    - Return only the rewritten question.

    Original question:
    {question}
    """

    response = await llm.ainvoke(prompt)

    # Handle both string and list responses from Gemini
    rewritten_question = extract_response_text(response)

    if not rewritten_question:
        raise ValueError("Question rewriting returned an empty response")

    return rewritten_question
