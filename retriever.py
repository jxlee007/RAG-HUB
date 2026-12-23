# src/retriever.py 

# — Brick 1: Hybrid Retrieval (Vector + BM25)
from langchain_community.vectorstores import Cassandra
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# — Brick 2: FlashRank Reranker
from flashrank import Ranker
from langchain_core.documents import Document

# B1
def get_hybrid_retriever(vector_store: Cassandra, chunks: list, session_id: str):
    """
    Combines Astra DB vector search with in-memory BM25 keyword search.
    """
    
    # 1. Dense Vector Retriever (Semantic Search)
    # We apply a strict filter using the session_id we attached during ingestion.
    vector_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 10,  # Fetch top 10 chunks (we will narrow this down later)
            "filter": {"session_id": session_id}
        }
    )

    # 2. Sparse Keyword Retriever (BM25 Exact Match)
    # BM25 is an in-memory algorithm. It needs the raw text chunks to build its index.
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 10  # Also fetch top 10 keyword matches

    # 3. Ensemble (Hybrid) Retriever
    # Combines the results from both retrievers using Reciprocal Rank Fusion (RRF).
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]  # 50% weight to meaning, 50% weight to exact keywords
    )

    return hybrid_retriever

# B2
def initialize_reranker():
    """
    Initialize the FlashRank model. 
    It downloads a tiny (~40MB) model on the first run and runs locally on CPU.
    """
    return Ranker()

def rerank_chunks(query: str, chunks: list[Document], top_n: int = 3) -> list[Document]:
    """
    Takes the top 10 chunks from hybrid search and re-scores them for true relevance.
    Returns only the top 3 chunks to send to the LLM.
    """
    if not chunks:
        return []

    reranker = initialize_reranker()
    
    # FlashRank expects a specific dictionary format
    passages = [
        {
            "id": str(i),
            "text": doc.page_content,
            "meta": doc.metadata  # Keeps our page number and session_id!
        }
        for i, doc in enumerate(chunks)
    ]
    
    # Rerank the passages based on the user's query
    reranked_results = reranker.rerank(query, passages)
    
    # Convert the top N results back into LangChain Document objects
    top_docs = []
    for result in reranked_results[:top_n]:
        # result['meta'] contains our original metadata (page, session_id, source)
        top_docs.append(
            Document(
                page_content=result["text"],
                metadata=result["meta"]
            )
        )
        
    return top_docs