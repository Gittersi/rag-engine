from unittest.mock import MagicMock, patch
import pytest

from src.generate import (
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    build_messages,
    generate_rag_response,
    stream_rag_response,
)


def test_build_messages_formatting():
    mock_sources = [
        {
            "index": 1,
            "file": "research.pdf",
            "page": 2,
            "score": 0.95,
            "content": "Deep learning models require gradient updates.",
        }
    ]
    query = "How do deep learning models learn?"
    messages = build_messages(query, mock_sources)

    assert len(messages) == 2
    assert messages[0].content == SYSTEM_PROMPT
    assert "<user_question>\nHow do deep learning models learn?\n</user_question>" in messages[1].content
    assert "[1] (File: research.pdf, Page: 2)" in messages[1].content


def test_generate_and_stream_empty_sources_refusal():
    # When sources is empty, should immediately refuse without LLM call
    res = generate_rag_response(query="What is XYZ?", sources=[])
    assert res["answer"] == REFUSAL_MESSAGE
    assert res["sources"] == []

    stream_chunks = list(stream_rag_response(query="What is XYZ?", sources=[]))
    assert len(stream_chunks) == 1
    assert stream_chunks[0] == REFUSAL_MESSAGE


@patch("src.generate.get_chat_model")
def test_generate_rag_response_with_mock_llm(mock_get_llm):
    mock_llm_instance = MagicMock()
    mock_llm_instance.invoke.return_value = MagicMock(
        content="Deep learning models learn via gradient descent [1]."
    )
    mock_get_llm.return_value = mock_llm_instance

    mock_sources = [
        {
            "index": 1,
            "file": "deep_learning.pdf",
            "page": 5,
            "score": 0.92,
            "content": "Optimization is performed via gradient descent.",
        }
    ]

    result = generate_rag_response(
        query="How does learning occur?",
        sources=mock_sources,
        api_key="mock-key",
    )

    assert "gradient descent [1]" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["relevance_scores"] == [0.92]
