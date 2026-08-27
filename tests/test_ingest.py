import io
from pathlib import Path
import pytest
import pymupdf

from langchain_core.documents import Document
from src.ingest import (
    chunk_documents,
    extract_text_from_pdf,
    validate_pdf_content,
)


def create_sample_pdf(num_pages: int = 2) -> bytes:
    """Helper to create a simple in-memory PDF using PyMuPDF."""
    doc = pymupdf.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text(
            (50, 72),
            f"Page {i+1} Content: RAG engines combine neural retrieval with generative language models. "
            f"This ensures grounded factual citations and prevents hallucinations across legal and academic texts. " * 3,
        )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_validate_pdf_content():
    valid_bytes = b"%PDF-1.7\nSample content"
    invalid_bytes = b"Hello, this is just plain text!"
    
    assert validate_pdf_content(valid_bytes) is True
    assert validate_pdf_content(invalid_bytes) is False


def test_extract_text_from_pdf():
    pdf_bytes = create_sample_pdf(num_pages=3)
    docs = extract_text_from_pdf(pdf_bytes, filename="sample_paper.pdf")
    
    assert len(docs) == 3
    for idx, doc in enumerate(docs):
        assert doc.metadata["source_file"] == "sample_paper.pdf"
        assert doc.metadata["page_number"] == idx + 1
        assert doc.metadata["total_pages"] == 3
        assert "RAG engines" in doc.page_content


def test_chunk_documents():
    pdf_bytes = create_sample_pdf(num_pages=2)
    raw_docs = extract_text_from_pdf(pdf_bytes, filename="test_doc.pdf")
    
    chunks = chunk_documents(raw_docs, chunk_size=200, chunk_overlap=30)
    
    assert len(chunks) > 0
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["source_file"] == "test_doc.pdf"
        assert "page_number" in chunk.metadata
        assert "chunk_index" in chunk.metadata
        assert "created_at" in chunk.metadata
        assert chunk.metadata["chunk_index"] == idx
