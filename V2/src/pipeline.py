# src/pipeline.py
# — The Master Orchestrator
from langchain_core.exceptions import OutputParserException
from src.retriever import get_hybrid_retriever, rerank_chunks
from src.chain import rewrite_query, build_generation_chain, RAGResponse


def run_rag_pipeline(
    query: str,
    chat_history: list,
    vector_store,
    chunks: list,
    session_id: str,
    llm,
    reranker=None,
    callbacks=None,
    return_docs: bool = False,
):
    """
    The single entry point for the Streamlit UI and eval suite.
    Takes a raw user query and returns a strictly structured RAGResponse
    (or `(RAGResponse, top_docs)` when `return_docs=True`).
    """
    # ==========================================
    # STEP 1: Conversational Memory (Query Rewriting)
    # ==========================================
    standalone_query = rewrite_query(query, chat_history, llm, callbacks=callbacks)

    # ==========================================
    # STEP 2: Hybrid Retrieval
    # ==========================================
    hybrid_retriever = get_hybrid_retriever(vector_store, chunks, session_id)
    retrieved_docs = hybrid_retriever.invoke(standalone_query)

    # ==========================================
    # STEP 3: Reranking (FlashRank)
    # ==========================================
    top_docs = rerank_chunks(standalone_query, retrieved_docs, top_n=3, reranker=reranker)

    # ==========================================
    # STEP 4: Format Context for the LLM
    # ==========================================
    context_str = ""
    for doc in top_docs:
        page_num = doc.metadata.get("page", "Unknown")
        context_str += f"\n\n--- Source: Page {page_num} ---\n{doc.page_content}"

    # ==========================================
    # STEP 5: Structured Generation (with parse retry)
    # ==========================================
    generation_chain = build_generation_chain(llm)
    last_err = None
    for attempt in range(3):
        try:
            final_response: RAGResponse = generation_chain.invoke(
                {"context": context_str, "query": standalone_query},
                config={"callbacks": callbacks},
            )
            break
        except OutputParserException as e:
            last_err = e
            if attempt == 2:
                raise

    if return_docs:
        return final_response, top_docs
    return final_response
