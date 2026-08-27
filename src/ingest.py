import datetime
import os
from pathlib import Path
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

import pymupdf  # PyMuPDF
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    UPLOADS_DIR,
)


def validate_pdf_content(file_bytes: bytes) -> bool:
    """Validate that the file starts with the PDF magic header."""
    return file_bytes.startswith(b"%PDF-")


def get_embedding_function(api_key: Optional[str] = None, model: Optional[str] = None) -> OpenAIEmbeddings:
    """Instantiate the OpenAI embeddings model."""
    key = api_key or OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise ValueError("OPENAI_API_KEY is not set. Please provide a valid API key.")
    return OpenAIEmbeddings(
        model=model or EMBEDDING_MODEL,
        openai_api_key=key,
    )


def get_vector_store(
    persist_directory: Optional[Union[str, Path]] = None,
    embedding_function: Optional[Any] = None,
    api_key: Optional[str] = None,
) -> Chroma:
    """Get or create the Chroma vector store instance."""
    persist_dir = str(persist_directory or CHROMA_PERSIST_DIR)
    if embedding_function is None:
        embedding_function = get_embedding_function(api_key=api_key)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_function,
        persist_directory=persist_dir,
    )


def extract_text_from_pdf(
    file_source: Union[str, Path, bytes],
    filename: str,
) -> List[Document]:
    """
    Extract text page-by-page from a PDF using PyMuPDF.
    Returns a list of LangChain Document objects with page metadata.
    """
    if isinstance(file_source, (str, Path)):
        doc = pymupdf.open(str(file_source))
    else:
        doc = pymupdf.open(stream=file_source, filetype="pdf")

    documents: List[Document] = []
    total_pages = len(doc)

    for page_idx in range(total_pages):
        page = doc.load_page(page_idx)
        text = page.get_text("text").strip()
        if not text:
            continue

        metadata = {
            "source_file": filename,
            "page_number": page_idx + 1,  # 1-indexed
            "total_pages": total_pages,
            "workspace_id": "default",
        }
        documents.append(Document(page_content=text, metadata=metadata))

    doc.close()
    return documents


def chunk_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split documents into overlapping chunks and augment metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    split_docs = splitter.split_documents(documents)
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # Assign sequential chunk index and creation timestamp
    for idx, doc in enumerate(split_docs):
        doc.metadata["chunk_index"] = idx
        doc.metadata["created_at"] = now_iso

    return split_docs


def ingest_pdf(
    file_source: Union[str, Path, bytes],
    filename: str,
    vector_store: Optional[Chroma] = None,
    api_key: Optional[str] = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> Tuple[int, int]:
    """
    Ingests a single PDF: extracts pages, chunks text, and saves vectors to ChromaDB.
    Returns (num_pages_with_text, num_chunks_created).
    """
    # If bytes, validate magic bytes
    if isinstance(file_source, bytes):
        if not validate_pdf_content(file_source):
            raise ValueError(f"File '{filename}' is not a valid PDF document.")
        # Save to uploads dir
        target_path = UPLOADS_DIR / filename
        with open(target_path, "wb") as f:
            f.write(file_source)
        file_source = target_path

    # Extract text
    raw_docs = extract_text_from_pdf(file_source, filename)
    if not raw_docs:
        raise ValueError(f"No extractable text found in '{filename}'. It might be empty or scanned.")

    # Chunk text
    chunks = chunk_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return len(raw_docs), 0

    # Ensure vector store
    if vector_store is None:
        vector_store = get_vector_store(api_key=api_key)

    # First, clean existing chunks for this file if already ingested
    delete_document(filename, vector_store=vector_store, delete_file=False)

    # Generate unique IDs for each chunk
    ids = [f"chunk_{uuid.uuid4()}" for _ in chunks]

    # Add to Chroma
    vector_store.add_documents(documents=chunks, ids=ids)

    return len(raw_docs), len(chunks)


def delete_document(
    filename: str,
    vector_store: Optional[Chroma] = None,
    api_key: Optional[str] = None,
    delete_file: bool = True,
) -> bool:
    """
    Deletes all vector embeddings for a given filename and optionally deletes the physical PDF file.
    """
    try:
        if vector_store is None:
            vector_store = get_vector_store(api_key=api_key)

        # Query and delete by metadata filter
        collection = vector_store._collection
        results = collection.get(where={"source_file": filename})
        if results and results.get("ids"):
            collection.delete(ids=results["ids"])

        # Delete physical file
        if delete_file:
            target_path = UPLOADS_DIR / filename
            if target_path.exists():
                target_path.unlink()

        return True
    except Exception as e:
        print(f"Error deleting document '{filename}': {e}")
        return False


def list_documents(
    vector_store: Optional[Chroma] = None,
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    List all ingested documents along with chunk count and page count.
    """
    try:
        if vector_store is None:
            vector_store = get_vector_store(api_key=api_key)

        collection = vector_store._collection
        data = collection.get(include=["metadatas"])
        
        doc_stats: Dict[str, Dict[str, Any]] = {}
        
        if data and "metadatas" in data and data["metadatas"]:
            for meta in data["metadatas"]:
                src = meta.get("source_file", "unknown")
                page = meta.get("page_number", 1)
                total_pages = meta.get("total_pages", page)

                if src not in doc_stats:
                    doc_stats[src] = {
                        "filename": src,
                        "chunk_count": 0,
                        "pages": set(),
                        "total_pages": total_pages,
                        "created_at": meta.get("created_at", ""),
                    }
                doc_stats[src]["chunk_count"] += 1
                doc_stats[src]["pages"].add(page)
                if total_pages > doc_stats[src]["total_pages"]:
                    doc_stats[src]["total_pages"] = total_pages

        summary: List[Dict[str, Any]] = []
        for src, stat in doc_stats.items():
            summary.append({
                "filename": src,
                "chunk_count": stat["chunk_count"],
                "indexed_pages": len(stat["pages"]),
                "total_pages": stat["total_pages"],
                "created_at": stat["created_at"],
            })

        return sorted(summary, key=lambda x: x["filename"])
    except Exception as e:
        print(f"Error listing documents: {e}")
        return []


def reingest_all(api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Scans the uploads directory and ingests/reingests all PDF files found.
    """
    pdf_files = list(UPLOADS_DIR.glob("*.pdf"))
    if not pdf_files:
        return {"status": "empty", "message": "No PDF files found in uploads directory.", "files": []}

    vector_store = get_vector_store(api_key=api_key)
    results = []

    for pdf_path in pdf_files:
        try:
            pages, chunks = ingest_pdf(
                file_source=pdf_path,
                filename=pdf_path.name,
                vector_store=vector_store,
                api_key=api_key,
            )
            results.append({
                "filename": pdf_path.name,
                "status": "success",
                "pages": pages,
                "chunks": chunks,
            })
        except Exception as e:
            results.append({
                "filename": pdf_path.name,
                "status": "error",
                "error": str(e),
            })

    return {"status": "completed", "files": results}


if __name__ == "__main__":
    print(f"Scanning '{UPLOADS_DIR}' for PDF files...")
    result = reingest_all()
    print(f"Ingestion result: {result}")
