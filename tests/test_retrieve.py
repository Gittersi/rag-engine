from unittest.mock import MagicMock
import pytest
from langchain_core.documents import Document

from src.retrieve import format_context_for_prompt, retrieve_relevant_chunks


def test_format_context_for_prompt():
    mock_sources = [
        {
            "index": 1,
            "file": "contract.pdf",
            "page": 4,
            "score": 0.88,
            "content": "Clause 4.1 governs termination of the agreement.",
        },
        {
            "index": 2,
            "file": "manual.pdf",
            "page": 12,
            "score": 0.75,
            "content": "To reboot the server, execute restart command.",
        },
    ]

    formatted = format_context_for_prompt(mock_sources)
    assert "[1] (File: contract.pdf, Page: 4)" in formatted
    assert "Clause 4.1 governs termination" in formatted
    assert "[2] (File: manual.pdf, Page: 12)" in formatted
    assert "To reboot the server" in formatted


def test_retrieve_relevant_chunks_filtering():
    # Setup mock vector store
    mock_store = MagicMock()
    
    doc1 = Document(page_content="High relevance chunk", metadata={"source_file": "doc1.pdf", "page_number": 1})
    doc2 = Document(page_content="Medium relevance chunk", metadata={"source_file": "doc2.pdf", "page_number": 3})
    doc3 = Document(page_content="Low relevance chunk", metadata={"source_file": "doc3.pdf", "page_number": 5})

    # Return documents with scores: 0.85, 0.45, 0.20
    mock_store.similarity_search_with_relevance_scores.return_value = [
        (doc1, 0.85),
        (doc2, 0.45),
        (doc3, 0.20),
    ]

    # Query with min_score = 0.30
    sources, all_scores = retrieve_relevant_chunks(
        query="test query",
        k=5,
        min_score=0.30,
        vector_store=mock_store,
    )

    assert len(all_scores) == 3
    assert len(sources) == 2  # doc3 filtered out because 0.20 < 0.30
    assert sources[0]["file"] == "doc1.pdf"
    assert sources[0]["score"] == 0.85
    assert sources[1]["file"] == "doc2.pdf"
    assert sources[1]["score"] == 0.45


def test_retrieve_empty_query():
    sources, scores = retrieve_relevant_chunks(query="")
    assert sources == []
    assert scores == []
