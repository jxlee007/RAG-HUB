# app.py
import os
import uuid
import streamlit as st
from dotenv import load_dotenv
from flashrank import Ranker
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

# V2 core engine
from src.config import initialize_models
from src.ingestion import extract_pdf_with_metadata, split_documents, store_in_astra_db
from src.pipeline import run_rag_pipeline

# Load environment variables
load_dotenv()

_raw_max_pages = int(os.getenv("MAX_FREE_TIER_PAGES", "20"))
MAX_FREE_TIER_PAGES = _raw_max_pages if _raw_max_pages > 0 else None

# Page configuration
st.set_page_config(page_title="V2 - PDF Query Assistant", page_icon="📄", layout="wide")

# ==========================================
# 1. INITIALIZE SESSION STATE & MODELS (Runs once per session)
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "llm" not in st.session_state:
    try:
        st.session_state.llm, st.session_state.embedding = initialize_models()
    except Exception as e:
        st.error(f"Failed to initialize models / Astra DB connection: {e}")
        st.stop()

if "reranker" not in st.session_state:
    st.session_state.reranker = Ranker()

if "langfuse_handler" not in st.session_state:
    st.session_state.langfuse_handler = LangfuseCallbackHandler()

# ==========================================
# 2. SIDEBAR: PDF UPLOAD & INGESTION
# ==========================================
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file and "vector_store" not in st.session_state:
        with st.spinner("Parsing, splitting, and indexing..."):
            session_id = str(uuid.uuid4())
            docs, total_pages = extract_pdf_with_metadata(
                uploaded_file,
                session_id,
                max_pages=MAX_FREE_TIER_PAGES,
                return_total_pages=True,
            )
            chunks = split_documents(docs)
            vector_store = store_in_astra_db(chunks, st.session_state.embedding, session_id)

            st.session_state.vector_store = vector_store
            st.session_state.chunks = chunks
            st.session_state.session_id = session_id

            if MAX_FREE_TIER_PAGES and total_pages > MAX_FREE_TIER_PAGES:
                st.session_state.page_limit_notice = (
                    f"This PDF has **{total_pages} pages**. On the free tier, only the "
                    f"**first {MAX_FREE_TIER_PAGES} pages** are indexed at once."
                )
                st.toast(
                    f"Free tier limit: indexed pages 1–{MAX_FREE_TIER_PAGES} of {total_pages}.",
                    icon="ℹ️",
                )
            else:
                st.session_state.pop("page_limit_notice", None)

        st.success("✅ Document indexed successfully!")

    if "page_limit_notice" in st.session_state:
        st.warning(st.session_state.page_limit_notice, icon="⚠️")

    if st.button("Clear Session"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ==========================================
# 3. MAIN CHAT INTERFACE
# ==========================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your PDF..."):
    if "vector_store" not in st.session_state:
        st.warning("Please upload a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking and retrieving..."):
                response = run_rag_pipeline(
                    query=prompt,
                    chat_history=st.session_state.messages[:-1],
                    vector_store=st.session_state.vector_store,
                    chunks=st.session_state.chunks,
                    session_id=st.session_state.session_id,
                    llm=st.session_state.llm,
                    reranker=st.session_state.reranker,
                    callbacks=[st.session_state.langfuse_handler],
                )

                st.markdown(f"**Answer:** {response.answer}")

                conf_pct = int(response.confidence_score * 100)
                st.progress(response.confidence_score, text=f"Confidence: {conf_pct}%")

                if response.page_citations:
                    unique_pages = sorted(list(set(response.page_citations)))
                    st.caption(f"📄 Sources used: {', '.join([f'Page {p}' for p in unique_pages])}")

                    source_chunks = [
                        chunk
                        for chunk in st.session_state.chunks
                        if chunk.metadata.get("page") in unique_pages
                        and chunk.metadata.get("session_id") == st.session_state.session_id
                    ]

                    chunks_by_page = {}
                    for chunk in source_chunks:
                        page = chunk.metadata.get("page")
                        chunks_by_page.setdefault(page, []).append(chunk.page_content)

                    with st.expander("🔍 View Source Snippets"):
                        for page, texts in sorted(chunks_by_page.items()):
                            st.markdown(f"**📄 Page {page}**")
                            for text in texts:
                                preview = text[:500] + "..." if len(text) > 500 else text
                                st.markdown(f"> {preview}")
                            st.divider()
                else:
                    st.caption("📄 Sources: None (Answer not found in document)")

        st.session_state.messages.append({"role": "assistant", "content": response.answer})
