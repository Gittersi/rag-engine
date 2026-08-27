import os
from typing import Any, Dict, Generator, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import LLM_MODEL, OPENAI_API_KEY, TEMPERATURE
from src.retrieve import format_context_for_prompt

SYSTEM_PROMPT = """You are a highly precise document Q&A assistant.
You answer user questions strictly based on the provided document context excerpts.

Follow these critical instructions:
1. Grounding: Answer ONLY using facts directly stated in the context excerpts below. Do not use outside knowledge.
2. Citations: Every claim or factual point must include an inline citation with the bracketed source index, such as [1], [2], or [1, 2], referencing the relevant excerpt.
3. No Hallucinations: If the context does not contain sufficient facts to answer the question, state: "I could not find sufficient information in the uploaded documents to answer your question." Do not attempt to guess or hallucinate citations.
4. Clarity: Format your answer cleanly with markdown (bullet points, bold text, or paragraphs) when helpful.
"""

REFUSAL_MESSAGE = "I could not find relevant information in the uploaded documents to answer your question. (All retrieved passages scored below the minimum relevance threshold)."


def get_chat_model(
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
    streaming: bool = False,
) -> ChatOpenAI:
    """Instantiate the ChatOpenAI client."""
    key = api_key or OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise ValueError("OPENAI_API_KEY is not set. Please provide a valid API key.")

    return ChatOpenAI(
        model=model or LLM_MODEL,
        temperature=temperature if temperature is not None else TEMPERATURE,
        openai_api_key=key,
        streaming=streaming,
    )


def build_messages(query: str, sources: List[Dict[str, Any]]) -> List[Any]:
    """Construct system and user messages for the LLM."""
    context_str = format_context_for_prompt(sources)
    user_prompt = f"""<context>
{context_str}
</context>

<user_question>
{query}
</user_question>
"""
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]


def stream_rag_response(
    query: str,
    sources: List[Dict[str, Any]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
) -> Generator[str, None, None]:
    """
    Stream the LLM response token by token as a generator.
    If no sources are available, yields the refusal message immediately.
    """
    if not sources:
        yield REFUSAL_MESSAGE
        return

    chat_llm = get_chat_model(
        model=model,
        temperature=temperature,
        api_key=api_key,
        streaming=True,
    )

    messages = build_messages(query, sources)

    for chunk in chat_llm.stream(messages):
        if chunk.content:
            yield chunk.content


def generate_rag_response(
    query: str,
    sources: List[Dict[str, Any]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a complete, non-streamed response for the query with citations.
    """
    if not sources:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "relevance_scores": [],
        }

    chat_llm = get_chat_model(
        model=model,
        temperature=temperature,
        api_key=api_key,
        streaming=False,
    )

    messages = build_messages(query, sources)
    response = chat_llm.invoke(messages)

    scores = [s.get("score", 0.0) for s in sources]

    return {
        "answer": str(response.content),
        "sources": sources,
        "relevance_scores": scores,
    }
