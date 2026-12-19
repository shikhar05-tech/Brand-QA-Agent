
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agent.graph import brand_qa_graph
from app.agent import nodes


def create_document(content):
    document = MagicMock()

    document.page_content = content

    document.metadata = {
        "brand": "Asana",
        "source": "manual",
        "chunk_index": 0
    }

    return document


def create_initial_state():
    return {
        "tenant_id": "acme",
        "question": "What is Asana?",
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "retry_count": 0,
        "retry_pending": False,
        "answer": "",
        "found_in_corpus": False,
        "trace": []
    }


@pytest.mark.asyncio
async def test_relevant_chunks_go_to_answer(monkeypatch):

    document = create_document(
        "Asana is a project management platform."
    )

    # Mock document retrieval
    monkeypatch.setattr(
        nodes,
        "retrieve_documents",
        lambda **kwargs: [document]
    )

    # Mock Gemini grading and answer generation
    monkeypatch.setattr(
        nodes,
        "llm",
        MagicMock(
            ainvoke=AsyncMock(
                side_effect=[
                    MagicMock(content="yes"),
                    MagicMock(
                        content="Asana is a project management platform."
                    )
                ]
            )
        )
    )

    result = await brand_qa_graph.ainvoke(
        create_initial_state()
    )

    assert result["found_in_corpus"] is True
    assert result["answer"] != ""
    assert result["retry_count"] == 0

    node_names = [
        item["node"] for item in result["trace"]
    ]

    assert node_names == [
        "retrieve",
        "grade",
        "answer"
    ]


@pytest.mark.asyncio
async def test_no_relevant_chunks_retry(monkeypatch):

    document = create_document("Unrelated content.")

    # Mock document retrieval
    monkeypatch.setattr(
        nodes,
        "retrieve_documents",
        lambda **kwargs: [document]
    )

    # Mock Gemini:
    # 1. First grading = no
    # 2. Rewrite question
    # 3. Second grading = yes
    # 4. Generate answer
    monkeypatch.setattr(
        nodes,
        "llm",
        MagicMock(
            ainvoke=AsyncMock(
                side_effect=[
                    MagicMock(content="no"),
                    MagicMock(
                        content="Explain Asana project management features."
                    ),
                    MagicMock(content="yes"),
                    MagicMock(
                        content="Asana helps teams manage projects."
                    )
                ]
            )
        )
    )

    result = await brand_qa_graph.ainvoke(
        create_initial_state()
    )

    assert result["found_in_corpus"] is True
    assert result["retry_count"] == 1
    assert result["answer"] != ""

    node_names = [
        item["node"] for item in result["trace"]
    ]

    assert node_names == [
        "retrieve",
        "grade",
        "retrieve",
        "grade",
        "answer"
    ]


@pytest.mark.asyncio
async def test_no_relevant_chunks_after_retry(monkeypatch):

    document = create_document("Unrelated content.")

    # Mock document retrieval
    monkeypatch.setattr(
        nodes,
        "retrieve_documents",
        lambda **kwargs: [document]
    )

    # Mock Gemini:
    # 1. First grading = no
    # 2. Rewrite question
    # 3. Second grading = no
    monkeypatch.setattr(
        nodes,
        "llm",
        MagicMock(
            ainvoke=AsyncMock(
                side_effect=[
                    MagicMock(content="no"),
                    MagicMock(
                        content="Search for Asana project management."
                    ),
                    MagicMock(content="no")
                ]
            )
        )
    )

    result = await brand_qa_graph.ainvoke(
        create_initial_state()
    )

    assert result["found_in_corpus"] is False
    assert result["answer"] == ""
    assert result["retry_count"] == 1
    assert result["relevant_chunks"] == []

    node_names = [
        item["node"] for item in result["trace"]
    ]

    assert node_names == [
        "retrieve",
        "grade",
        "retrieve",
        "grade"
    ]
