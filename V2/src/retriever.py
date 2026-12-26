# src/retriever.py

# — Brick 1: Hybrid Retrieval (Vector + BM25 via RRF, zero langchain-classic dependency)
from langchain_community.vectorstores import Cassandra
from langchain_community.retrievers import BM25Retriever

# — Brick 2: FlashRank Reranker
from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document


class HybridRetriever:
    """Combines dense vector search and sparse BM25 using Reciprocal Rank Fusion (RRF)."""

    def __init__(self, retrievers: list, weights: list[float] | None = None, c: int = 60):
        self.retrievers = retrievers
        self.weights = weights or [1.0 / len(retrievers)] * len(retrievers)
        self.c = c

    def invoke(self, query: str) -> list[Document]:
        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            for rank, doc in enumerate(docs, start=1):
                # Deduplicate on normalized text only: Astra DB metadata types
                # (e.g. "5.0" str vs 5 int from PyMuPDF) caused identical chunks to appear twice.
                key = doc.page_content.strip()
                if key not in doc_map:
                    doc_map[key] = doc
                rrf_scores[key] = rrf_scores.get(key, 0.0) + weight * (1.0 / (rank + self.c))

        ranked_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
        return [doc_map[k] for k in ranked_keys]


# B1
def get_hybrid_retriever(vector_store: Cassandra, chunks: list, session_id: str) -> HybridRetriever:
    """
    Combines Astra DB vector search with in-memory BM25 keyword search.
    """
    # 1. Dense Vector Retriever (Semantic Search)
    vector_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 10,
            "filter": {"session_id": session_id},
        },
    )

    # 2. Sparse Keyword Retriever (BM25 Exact Match)
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 10

    # 3. Hybrid Retriever using Reciprocal Rank Fusion (RRF)
    return HybridRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )


# B2
def initialize_reranker() -> Ranker:
    """
    Initialize the FlashRank model.
    It downloads a tiny (~40MB) model on the first run and runs locally on CPU.
    """
    return Ranker()


def rerank_chunks(
    query: str,
    chunks: list[Document],
    top_n: int = 3,
    reranker: Ranker | None = None,
) -> list[Document]:
    """
    Takes the top chunks from hybrid search and re-scores them for true relevance.
    Returns only the top_n chunks to send to the LLM.
    """
    if not chunks:
        return []

    if reranker is None:
        reranker = initialize_reranker()

    passages = [
        {
            "id": str(i),
            "text": doc.page_content,
            "meta": doc.metadata,
        }
        for i, doc in enumerate(chunks)
    ]

    reranked_results = reranker.rerank(RerankRequest(query=query, passages=passages))

    top_docs = []
    for result in reranked_results[:top_n]:
        top_docs.append(
            Document(
                page_content=result["text"],
                metadata=result["meta"],
            )
        )

    return top_docs
