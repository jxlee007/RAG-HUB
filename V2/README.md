Here is the complete, refactored V2 requirements specification (requirements.txt) along with the exact list of V1-to-V2 refactoring changes to build your production-grade RAG repository.

1. New V2 requirements.txt (100% Free-Tier & Open-Source)

txt
# Core Orchestration & Modern LangChain (Replaces langchain-classic)
langchain>=0.3.0
langchain-core>=0.3.0
langchain-community>=0.3.0
langchain-google-genai>=2.0.0
langchain-text-splitters>=0.3.0
langgraph>=0.2.0

# High-Speed PDF Parsing & Metadata Extraction (Replaces PyPDF2)
pymupdf>=1.24.0

# Hybrid Retrieval & Local CPU Reranking (Zero API Cost)
rank-bm25>=0.2.2
flashrank>=0.2.9

# Vector Database & Structured Outputs
cassio>=0.1.10
pydantic>=2.9.0

# Production Observability & Automated Eval Pipeline
langfuse>=2.50.0
ragas>=0.2.0
datasets>=3.0.0
pytest>=8.3.0

# UI & Environment
streamlit>=1.39.0
python-dotenv>=1.0.1
Use code with caution.

2. List of V1 → V2 Refactoring Changes


A. Document Ingestion & Storage Refactoring

• Replace PyPDF2 with PyMuPDF (fitz): Extract text page-by-page while attaching {"source": filename, "page": page_num} metadata to every single chunk.
• Replace CharacterTextSplitter with RecursiveCharacterTextSplitter: Split along paragraphs and sentences (["\n\n", "\n", ". ", " "]) instead of raw newlines so context isn't sliced mid-sentence.
• Remove the texts[:50] Hardcoded Cap: Batch-insert all chunks (batch_size=50) so multi-page contracts or financial reports are indexed completely without hitting API rate limits.
• Add Multi-Tenant Session Isolation: Tag every vector in Astra DB with a unique session_id or doc_hash metadata filter so different uploaded PDFs never bleed into each other's search results.

B. Retrieval & Generation Architecture Refactoring

• Remove langchain-classic (VectorStoreIndexWrapper): Replace the black-box wrapper with an explicit LangGraph / LCEL pipeline that separates retrieval, reranking, and generation into testable functions.
• Upgrade to Hybrid Search + Reranking: Combine Astra DB dense vector search with in-memory BM25 keyword search (EnsembleRetriever), then pass the top 10 chunks through FlashRank (runs locally on CPU in ~50ms) to pick the top 3 most accurate chunks.
• Enforce Structured Citations & Hallucination Guardrails: Use Pydantic (with_structured_output) to force Gemini (gemini-2.5-flash) to return an answer, exact page_citations, and a confidence_score, strictly instructing it to say "Not found in the provided document" if context is missing.
• Add Conversational Memory: Pass the last 4 turns of st.session_state.messages into a query-rewriting step so follow-up questions like "What about their Q3 revenue?" resolve pronouns properly before searching the database.

C. Production Engineering, Evals & CI/CD (The Jeavio Differentiators)

• Decouple Core Logic from Streamlit: Move all RAG logic out of app.py into a clean src/ package (src/ingestion.py, src/retriever.py, src/chain.py) so it can be imported by unit tests and future FastAPI/MCP endpoints.
• Add Langfuse Observability: Wrap your pipeline with Langfuse's free callback handler to log per-query latency, token usage, retrieved chunks, and errors.
• Build a tests/eval_rag.py Benchmark Suite: Create a 20-question JSON golden dataset and use RAGAS (faithfulness, answer_relevancy, context_precision) to generate a measurable V1 vs. V2 accuracy table.
• Automate via GitHub Actions (.github/workflows/eval.yml): Run pytest and your RAGAS evaluation threshold check automatically on every push to main.

Yes—lock this scope right here. Everything on this list directly addresses real production engineering problems without turning into an endless rewrite.
To keep yourself from getting stuck in "scope creep," treat this as a strict 3-milestone checklist. Do not add extra features (like audio, React frontends, or multi-agent routing) until these three milestones are shipped and live:

Locked V2 Scope & Milestones

• Milestone 1: Core Engine Refactor (src/ package)
	• PyMuPDF + RecursiveCharacterTextSplitter with page metadata.
	• Batch ingestion (no 50-chunk cap) + session_id isolation in Astra DB.
	• Hybrid retrieval (Astra DB vector + BM25) + FlashRank reranking.
	• Structured Pydantic output with page citations and "Not in document" guardrails.
• Milestone 2: Clean Streamlit UI + Observability
	• Connect app.py to your new src/ package with conversational memory (last 4 turns).
	• Display clickable/expandable source page snippets under every answer.
	• Plug in Langfuse free-tier tracing to log latency and token usage.
• Milestone 3: Automated Eval & CI/CD (tests/ + GitHub Actions)
	• Create a 15–20 question golden dataset from a sample PDF (e.g., budget_speech.pdf from your V1 notebook).
	• Run RAGAS + pytest via GitHub Actions and publish the V1 vs. V2 benchmark table in your README.
Once Milestone 3 is green and pushed to GitHub, V2 is officially done and ready to show Jeavio.
Ready to start Milestone 1? Tell me if you want the exact folder tree and code for src/ingestion.py and src/retriever.py next.

## V1 vs V2 Benchmark Results

| Metric | V1 Score | V2 (20p, before dedup) | V2 (20p, after dedup) | V2 (119p, before dedup) | V2 (119p, after dedup) |
|--------|----------|------------------------|-----------------------|-------------------------|------------------------|
| Faithfulness | TBD | 0.7778 | **0.8333** (+5.6%) | 0.8796 | **0.9474** (+6.8%) |
| Answer Relevancy | TBD | 0.5738 | **0.6193** (+4.6%) | N/A *(pre-`strictness=1`)* | **0.7345** |
| Context Precision | TBD | 0.6481 | **0.6481** | 0.6667 | **0.6623** |

_Evaluated against `Cracking the Coding Interview.pdf` using `gemini-3.5-flash-lite` + `gemini-embedding-001` via RAGAS (`AnswerRelevancy(strictness=1)`)._
