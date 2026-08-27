import os
import time
from typing import Any, Dict, List

import streamlit as st

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MIN_SCORE,
    OPENAI_API_KEY,
    RETRIEVAL_K,
    TEMPERATURE,
    UPLOADS_DIR,
)
from src.generate import stream_rag_response
from src.ingest import (
    delete_document,
    get_vector_store,
    ingest_pdf,
    list_documents,
    reingest_all,
    validate_pdf_content,
)
from src.retrieve import retrieve_relevant_chunks

# Page configuration
st.set_page_config(
    page_title="AI Document Q&A Engine",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished, modern UI
st.markdown(
    """
    <style>
    /* Global Styling */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        background: linear-gradient(90deg, #4F46E5, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        font-size: 1rem;
        color: #6B7280;
        margin-bottom: 1.5rem;
    }
    .stat-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.35rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        background-color: #F3F4F6;
        color: #374151;
        margin-right: 0.5rem;
    }
    .citation-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 10px 14px;
        margin-top: 8px;
        margin-bottom: 8px;
    }
    .citation-tag {
        background-color: #EEF2FF;
        color: #4338CA;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
        margin-right: 6px;
    }
    .score-badge {
        background-color: #ECFDF5;
        color: #059669;
        padding: 2px 6px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .doc-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 12px;
        border-radius: 6px;
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "api_key" not in st.session_state:
    st.session_state.api_key = OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")

if "doc_count_refresh" not in st.session_state:
    st.session_state.doc_count_refresh = 0


# Sidebar Setup
with st.sidebar:
    st.markdown("## ⚙️ Configuration & Data")

    # API Key management
    with st.expander("🔑 OpenAI API Key", expanded=not bool(st.session_state.api_key)):
        user_key = st.text_input(
            "API Key",
            value=st.session_state.api_key,
            type="password",
            placeholder="sk-...",
            help="Your OpenAI API Key. It stays on the server session and is not stored permanently.",
        )
        if user_key != st.session_state.api_key:
            st.session_state.api_key = user_key
            st.success("API Key updated!")

    active_api_key = st.session_state.api_key

    # File Ingestion section
    st.markdown("### 📤 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Upload research papers, contracts, or manuals",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload up to 50 PDF files. Documents are extracted, chunked, and embedded into ChromaDB.",
    )

    if uploaded_files and st.button("🚀 Ingest Selected PDFs", use_container_width=True, type="primary"):
        if not active_api_key:
            st.error("Please enter a valid OpenAI API Key first.")
        else:
            progress_bar = st.progress(0)
            status_text = st.empty()
            total_files = len(uploaded_files)
            success_count = 0

            try:
                vector_store = get_vector_store(api_key=active_api_key)
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing ({idx+1}/{total_files}): {uploaded_file.name}...")
                    file_bytes = uploaded_file.read()

                    if not validate_pdf_content(file_bytes):
                        st.error(f"'{uploaded_file.name}' is not a valid PDF.")
                        continue

                    pages, chunks = ingest_pdf(
                        file_source=file_bytes,
                        filename=uploaded_file.name,
                        vector_store=vector_store,
                        api_key=active_api_key,
                    )
                    success_count += 1
                    progress_bar.progress((idx + 1) / total_files)

                status_text.empty()
                progress_bar.empty()
                st.success(f"Successfully indexed {success_count} PDF(s) into vector store!")
                st.session_state.doc_count_refresh += 1
                time.sleep(0.5)
                st.rerun()
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    # Documents Library section
    st.markdown("### 📂 Document Library")
    docs_summary = []
    try:
        if active_api_key:
            docs_summary = list_documents(api_key=active_api_key)
    except Exception:
        docs_summary = []

    if docs_summary:
        st.caption(f"{len(docs_summary)} active document(s) in workspace:")
        for doc in docs_summary:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(
                    f"📄 **{doc['filename']}**  \n"
                    f"<small style='color: #6B7280;'>{doc['chunk_count']} chunks | {doc['total_pages']} pages</small>",
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("🗑️", key=f"del_{doc['filename']}", help=f"Delete {doc['filename']}"):
                    delete_document(doc["filename"], api_key=active_api_key, delete_file=True)
                    st.toast(f"Deleted {doc['filename']}")
                    st.session_state.doc_count_refresh += 1
                    st.rerun()
    else:
        st.info("No documents indexed yet. Upload PDFs above to begin.")

    # Retrieval & Model Hyperparameters
    st.markdown("---")
    with st.expander("🛠️ Hyperparameters", expanded=False):
        k_val = st.slider("Top-K Retrieval Chunks", min_value=1, max_value=15, value=RETRIEVAL_K, step=1)
        min_score_val = st.slider("Min Relevance Score Threshold", min_value=0.0, max_value=1.0, value=MIN_SCORE, step=0.05, help="Passages scoring below this threshold are discarded.")
        temp_val = st.slider("LLM Temperature", min_value=0.0, max_value=1.0, value=TEMPERATURE, step=0.05)
        selected_model = st.selectbox("LLM Model", options=["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"], index=0)

    # Actions
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col_b:
        if st.button("🔄 Re-index All", use_container_width=True, help="Re-embed all PDFs in the uploads directory"):
            if active_api_key:
                res = reingest_all(api_key=active_api_key)
                st.toast(f"Re-index completed: {len(res.get('files', []))} files processed")
                st.rerun()
            else:
                st.error("API Key required.")


# Main Application Interface
st.markdown('<div class="main-header">📚 AI Document Q&A Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Ask natural-language questions across your PDF documents with verified, clickable source citations.</div>', unsafe_allow_html=True)

# Metrics Ribbon
total_docs = len(docs_summary)
total_chunks = sum(d.get("chunk_count", 0) for d in docs_summary)

m_col1, m_col2, m_col3, m_col4 = st.columns(4)
with m_col1:
    st.metric("Indexed Documents", f"{total_docs}")
with m_col2:
    st.metric("Vector Chunks", f"{total_chunks}")
with m_col3:
    st.metric("Embedding Model", EMBEDDING_MODEL)
with m_col4:
    st.metric("Generation Model", selected_model)

st.divider()

# Welcome & Quick Prompts if no messages
if not st.session_state.messages:
    if total_docs == 0:
        st.warning("⚠️ **No documents uploaded yet.** Upload PDF documents in the left sidebar to start asking questions.")
    else:
        st.info("💡 **Tip:** Ask specific factual questions, summaries, or cross-document comparisons. The engine will cite exact page numbers.")
        
        # Sample prompt suggestions
        st.markdown("**Sample Questions:**")
        sample_cols = st.columns(3)
        with sample_cols[0]:
            if st.button("📌 Summarize the main topics across documents", use_container_width=True):
                st.session_state.temp_prompt = "Summarize the main topics across all uploaded documents."
        with sample_cols[1]:
            if st.button("🔍 What are the key findings or clauses?", use_container_width=True):
                st.session_state.temp_prompt = "What are the key findings or main clauses discussed in the documents?"
        with sample_cols[2]:
            if st.button("⚖️ Compare differing viewpoints or metrics", use_container_width=True):
                st.session_state.temp_prompt = "Compare any differing viewpoints, metrics, or methods found in the texts."

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Render citations if present
        if msg.get("sources"):
            with st.expander(f"📑 Verified Citations & Sources ({len(msg['sources'])})", expanded=False):
                for s in msg["sources"]:
                    st.markdown(
                        f"<div class='citation-box'>"
                        f"<span class='citation-tag'>[{s['index']}]</span> "
                        f"<strong>{s['file']}</strong> (Page {s['page']}) &nbsp;&nbsp;"
                        f"<span class='score-badge'>Relevance: {int(s['score']*100)}%</span>"
                        f"<p style='margin-top: 6px; font-size: 0.9rem; color: #374151;'>{s['content']}</p>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# Handle Chat Input
prompt_input = st.chat_input("Ask a question about your uploaded documents...")
if "temp_prompt" in st.session_state and st.session_state.temp_prompt:
    prompt_input = st.session_state.pop("temp_prompt")

if prompt_input:
    if not active_api_key:
        st.error("Please enter your OpenAI API Key in the sidebar to ask questions.")
    elif total_docs == 0:
        st.error("Please upload and ingest at least one PDF before asking questions.")
    else:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt_input})
        with st.chat_message("user"):
            st.markdown(prompt_input)

        # Retrieve relevant passages
        with st.spinner("Searching document vectors..."):
            try:
                vector_store = get_vector_store(api_key=active_api_key)
                sources, scores = retrieve_relevant_chunks(
                    query=prompt_input,
                    k=k_val,
                    min_score=min_score_val,
                    vector_store=vector_store,
                    api_key=active_api_key,
                )
            except Exception as e:
                sources, scores = [], []
                st.error(f"Retrieval error: {e}")

        # Stream response
        with st.chat_message("assistant"):
            try:
                response_stream = stream_rag_response(
                    query=prompt_input,
                    sources=sources,
                    model=selected_model,
                    temperature=temp_val,
                    api_key=active_api_key,
                )
                full_response = st.write_stream(response_stream)

                # Show citations dropdown
                if sources:
                    with st.expander(f"📑 Verified Citations & Sources ({len(sources)})", expanded=True):
                        for s in sources:
                            st.markdown(
                                f"<div class='citation-box'>"
                                f"<span class='citation-tag'>[{s['index']}]</span> "
                                f"<strong>{s['file']}</strong> (Page {s['page']}) &nbsp;&nbsp;"
                                f"<span class='score-badge'>Relevance: {int(s['score']*100)}%</span>"
                                f"<p style='margin-top: 6px; font-size: 0.9rem; color: #374151;'>{s['content']}</p>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                })
            except Exception as e:
                st.error(f"Error generating answer: {e}")
