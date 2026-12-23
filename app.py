# app.py 

# — Brick 1: Setup and PDF Ingestion
import streamlit as st
import os
import uuid
from dotenv import load_dotenv
import cassio

# Import our new V2 core engine
from src.config import initialize_models  # (Assumes this loads env vars, inits CassIO, LLM, and Embeddings)
from src.ingestion import extract_pdf_with_metadata, split_documents, store_in_astra_db

# — Brick 2: The Chat Interface & Structured Display
from src.pipeline import run_rag_pipeline


# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(page_title=" V2 - PDF Query Assistant", page_icon="📄", layout="wide")


# ==========================================
# 1. INITIALIZE MODELS (Runs once per session)
# ==========================================
if "llm" not in st.session_state:
    st.session_state.llm, st.session_state.embedding = initialize_models()

# ==========================================
# 2. SIDEBAR: PDF UPLOAD & INGESTION
# ==========================================
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    
    # Only process if a file is uploaded AND we haven't processed it yet for this session
    if uploaded_file and "vector_store" not in st.session_state:
        with st.spinner("Parsing, splitting, and indexing..."):
            # Generate a unique session ID for this specific PDF upload
            session_id = str(uuid.uuid4())
            
            # Call our V2 ingestion bricks
            docs = extract_pdf_with_metadata(uploaded_file, session_id)
            chunks = split_documents(docs)
            vector_store = store_in_astra_db(chunks, st.session_state.embedding, session_id)
            
            # CRITICAL: Save to session state so the chat loop can access them later!
            st.session_state.vector_store = vector_store
            st.session_state.chunks = chunks
            st.session_state.session_id = session_id
            
        st.success("✅ Document indexed successfully!")
        
    if st.button("Clear Session"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ==========================================
# 3. MAIN CHAT INTERFACE
# ==========================================
# Display existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your PDF..."):
    if "vector_store" not in st.session_state:
        st.warning("Please upload a PDF first.")
    else:
        # 1. Add user message to history and display it immediately
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. Run the V2 Pipeline
        with st.chat_message("assistant"):
            with st.spinner("Thinking and retrieving..."):
                
                # Call our master orchestrator
                response = run_rag_pipeline(
                    query=prompt,
                    # The Fix: Pass st.session_state.messages[:-1] (everything except the just-appended current prompt) as the chat_history. That way, the rewriter only sees the past turns,⁡ and the query argument carries the current question cleanly.‌
                    chat_history=st.session_state.messages[:-1], # <--- LOOK CLOSELY AT THIS
                    vector_store=st.session_state.vector_store,
                    chunks=st.session_state.chunks,
                    session_id=st.session_state.session_id,
                    llm=st.session_state.llm
                )
                
                # 3. Display the Structured Pydantic Output
                st.markdown(f"**Answer:** {response.answer}")
                
                # Visual Confidence Score
                conf_pct = int(response.confidence_score * 100)
                st.progress(response.confidence_score, text=f"Confidence: {conf_pct}%")
                
                # Citations
                # app.py — Brick 3: Expandable Source Snippets
            # (Replace the simple citations block from Brick 2 with this)

            # After displaying the answer and confidence bar...

            # Citations with Expandable Snippets
                if response.page_citations:
                    unique_pages = sorted(list(set(response.page_citations)))
                    st.caption(f"📄 Sources used: {', '.join([f'Page {p}' for p in unique_pages])}")
                    
                    # Find the actual chunks that came from those pages
                    # (We saved these in st.session_state.chunks during ingestion)
                    source_chunks = [
                        chunk for chunk in st.session_state.chunks
                        if chunk.metadata.get("page") in unique_pages
                        and chunk.metadata.get("session_id") == st.session_state.session_id
                    ]
                    
                    # Group chunks by page number for cleaner display
                    chunks_by_page = {}
                    for chunk in source_chunks:
                        page = chunk.metadata.get("page")
                        if page not in chunks_by_page:
                            chunks_by_page[page] = []
                        chunks_by_page[page].append(chunk.page_content)
                    
                    # Render expandable sections per page
                    with st.expander("🔍 View Source Snippets"):
                        for page, texts in chunks_by_page.items():
                            st.markdown(f"**📄 Page {page}**")
                            for i, text in enumerate(texts, 1):
                                # Truncate long chunks for readability
                                preview = text[:500] + "..." if len(text) > 500 else text
                                st.markdown(f"> {preview}")
                            st.divider()
                else:
                    st.caption("📄 Sources: None (Answer not found in document)")

        # 4. Save assistant response to history for the NEXT turn
        st.session_state.messages.append({"role": "assistant", "content": response.answer})

