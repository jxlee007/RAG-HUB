# tests/test_core.py
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chain import RAGResponse, rewrite_query
from src.ingestion import split_documents
from src.retriever import HybridRetriever


def test_split_documents_preserves_metadata_and_no_cap():
    docs = [
        Document(
            page_content=("This is a sample paragraph with enough words to force chunking. " * 25),
            metadata={"source": "sample.pdf", "page": i, "session_id": "sess-123"},
        )
        for i in range(1, 61)
    ]

    chunks = split_documents(docs)

    assert len(chunks) > 50, "Splitter should not cap output at 50 chunks."
    for chunk in chunks:
        assert chunk.metadata["source"] == "sample.pdf"
        assert chunk.metadata["session_id"] == "sess-123"
        assert isinstance(chunk.metadata["page"], int)


def test_rewrite_query_without_history_returns_original():
    query = "What was the Q3 revenue?"
    assert rewrite_query(query, chat_history=[], llm=None) == query


def test_rag_response_schema():
    resp = RAGResponse(
        answer="Found on page 3.",
        page_citations=[3],
        confidence_score=0.9,
    )
    assert resp.answer == "Found on page 3."
    assert resp.page_citations == [3]
    assert 0.0 <= resp.confidence_score <= 1.0


def test_hybrid_retriever_rrf_combines_results():
    class _DummyRetriever:
        def __init__(self, docs):
            self._docs = docs

        def invoke(self, _query):
            return self._docs

    doc_a = Document(page_content="alpha", metadata={"page": 1})
    doc_b = Document(page_content="beta", metadata={"page": 2})
    doc_c = Document(page_content="gamma", metadata={"page": 3})

    hybrid = HybridRetriever(
        retrievers=[
            _DummyRetriever([doc_a, doc_b]),
            _DummyRetriever([doc_b, doc_c]),
        ],
        weights=[0.5, 0.5],
    )
    results = hybrid.invoke("test")

    # doc_b appears in both retrievers so it should rank first under RRF
    assert results[0].page_content == "beta"
    assert len(results) == 3


def test_hybrid_retriever_deduplicates_across_metadata_types():
    class _DummyRetriever:
        def __init__(self, docs):
            self._docs = docs

        def invoke(self, _query):
            return self._docs

    # Simulate Astra DB returning stringified page metadata vs PyMuPDF returning int
    doc_astra = Document(page_content="same chunk text", metadata={"page": "5"})
    doc_bm25 = Document(page_content="same chunk text", metadata={"page": 5})

    hybrid = HybridRetriever(
        retrievers=[_DummyRetriever([doc_astra]), _DummyRetriever([doc_bm25])],
        weights=[0.5, 0.5],
    )
    results = hybrid.invoke("test")

    assert len(results) == 1


def test_extract_pdf_with_metadata_respects_max_pages():
    import io
    import fitz
    from src.ingestion import extract_pdf_with_metadata

    pdf = fitz.open()
    for p in range(1, 26):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Content on page {p}")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    class _FakeUpload:
        name = "25page.pdf"

        def read(self):
            return pdf_bytes

    docs, total_pages = extract_pdf_with_metadata(
        _FakeUpload(),
        session_id="sess-cap",
        max_pages=20,
        return_total_pages=True,
    )

    assert total_pages == 25
    assert len(docs) == 20
    assert max(d.metadata["page"] for d in docs) == 20
