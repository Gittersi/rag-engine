from typing import Any, Dict, List, Optional, Tuple, Union

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import MIN_SCORE, RETRIEVAL_K
from src.ingest import get_vector_store


def retrieve_relevant_chunks(
    query: str,
    k: int = RETRIEVAL_K,
    min_score: float = MIN_SCORE,
    vector_store: Optional[Chroma] = None,
    api_key: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[float]]:
    """
    Retrieve top-k relevant chunks for a user query from ChromaDB,
    filtering out results below the minimum relevance score threshold.

    Returns:
        (sources_list, all_scores_list)
    """
    if not query or not query.strip():
        return [], []

    if vector_store is None:
        vector_store = get_vector_store(api_key=api_key)

    # Perform similarity search with relevance scores
    try:
        results: List[Tuple[Document, float]] = vector_store.similarity_search_with_relevance_scores(
            query=query,
            k=k,
        )
    except Exception as e:
        print(f"Retrieval error: {e}")
        return [], []

    sources: List[Dict[str, Any]] = []
    all_scores: List[float] = []

    for doc, score in results:
        normalized_score = float(score)
        all_scores.append(round(normalized_score, 4))

        # Gating: Drop unrelated chunks below threshold
        if normalized_score < min_score:
            continue

        meta = doc.metadata or {}
        source_idx = len(sources) + 1

        sources.append({
            "index": source_idx,
            "file": meta.get("source_file", "unknown.pdf"),
            "page": meta.get("page_number", 1),
            "score": round(normalized_score, 4),
            "content": doc.page_content,
            "metadata": meta,
        })

    return sources, all_scores


def format_context_for_prompt(sources: List[Dict[str, Any]]) -> str:
    """
    Format retrieved sources into a clean numbered context block for LLM prompting.
    """
    if not sources:
        return ""

    context_blocks = []
    for s in sources:
        idx = s["index"]
        filename = s["file"]
        page = s["page"]
        text = s["content"].strip()
        context_blocks.append(f"[{idx}] (File: {filename}, Page: {page})\n{text}")

    return "\n\n".join(context_blocks)
