# src/pipeline.py 
# — The Master Orchestrator
from src.retriever import get_hybrid_retriever, rerank_chunks
from src.chain import rewrite_query, build_generation_chain, RAGResponse

ef run_rag_pipeline(
    query: str, 
    chat_history: list, 
    vector_store, 
    chunks: list, 
    session_id: str, 
    llm
) -> RAGResponse:
    """
    The single entry point for the Streamlit UI. 
    Takes a raw user query and returns a strictly structured RAGResponse.
    """
    
    # ==========================================
    # STEP 1: Conversational Memory (Query Rewriting)
    # ==========================================
    # Turn "What about Q3?" into "What was the Q3 revenue in the uploaded document?"
    standalone_query = rewrite_query(query, chat_history, llm)


    # ==========================================
    # STEP 2: Hybrid Retrieval
    # ==========================================
    # Fetch the top 10 chunks using both Vector (meaning) and BM25 (keywords)
    hybrid_retriever = get_hybrid_retriever(vector_store, chunks, session_id)
    retrieved_docs = hybrid_retriever.invoke(standalone_query)


    # ==========================================
    # STEP 3: Reranking (The Bouncer)
    # ==========================================
    # Narrow the top 10 down to the absolute best 3 chunks
    top_docs = rerank_chunks(standalone_query, retrieved_docs, top_n=3)


    # ==========================================
    # STEP 4: Format Context for the LLM
    # ==========================================
    # We must inject the page numbers directly into the text string.
    # Why? Because the LLM needs to "read" the page numbers to extract them 
    # for the page_citations field in our Pydantic model!
    context_str = ""
    for doc in top_docs:
        page_num = doc.metadata.get("page", "Unknown")
        context_str += f"\n\n--- Source: Page {page_num} ---\n{doc.page_content}"


    # ==========================================
    # STEP 5: Structured Generation
    # ==========================================
    # Build the chain and force the LLM to output the Pydantic RAGResponse
    generation_chain = build_generation_chain(llm)
    
    final_response: RAGResponse = generation_chain.invoke({
        "context": context_str,
        "query": standalone_query
    })

    return final_response