# tests/eval_rag_20.py
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from datasets import Dataset
from flashrank import Ranker
from langchain_community.vectorstores import Cassandra
from ragas import RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, context_precision, faithfulness

# Ensure project root is on sys.path when invoked as `python tests/eval_rag.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import initialize_models
from src.ingestion import extract_pdf_with_metadata, split_documents, store_in_astra_db
from src.pipeline import run_rag_pipeline

GOLDEN_DATASET = [
    {
        "question": "Who is the author of Cracking the Coding Interview (6th Edition), and what are two other books she has written?",
        "ground_truth": "Gayle Laakmann McDowell; she also wrote Cracking the PM Interview and Cracking the Tech Career.",
    },
    {
        "question": "How many programming questions and solutions are included in the 6th Edition, and how much more content does it add compared to the 5th Edition?",
        "ground_truth": "It includes 189 programming questions and solutions, with 70% more content than the 5th Edition.",
    },
    {
        "question": "According to the Foreword, what actually determines whether a candidate receives an offer?",
        "ground_truth": "Receiving an offer is not about solving questions flawlessly, but rather about answering questions better than other candidates.",
    },
    {
        "question": "Why does the author say academic books like K&R and CLRS are not enough to pass coding interviews?",
        "ground_truth": "Academic books prepare you for research and general engineering, but interviews require practicing real interview problems, learning their patterns, and developing fresh algorithms on the spot.",
    },
    {
        "question": "What types of questions does Cracking the Coding Interview primarily focus on, and why?",
        "ground_truth": "It focuses on algorithm, coding, and design questions because behavioral answers vary too much by resume and \"trivia\" questions only test very specific bits of knowledge.",
    },
    {
        "question": "How long is a typical technical interview, and how many questions might you get through?",
        "ground_truth": "A typical interview is about 45 minutes, and you might only get through one question.",
    },
    {
        "question": "What are the five main areas interviewers use to assess a candidate's performance?",
        "ground_truth": "Analytical skills, coding skills, technical knowledge/computer science fundamentals, experience, and culture fit/communication skills.",
    },
    {
        "question": "Why are tech companies willing to accept \"false negatives\" in their hiring process?",
        "ground_truth": "They are far more concerned with avoiding \"false positives\" (hiring someone who interviews well but is not actually a strong developer) than missing out on some good candidates.",
    },
    {
        "question": "What are two advantages of whiteboard coding mentioned in the book?",
        "ground_truth": "It lets you focus on the core, \"meaty\" parts of the algorithm without worrying about boilerplate or a compiler, and it encourages candidates to talk out loud and explain their thought process more than coding on a computer does.",
    },
    {
        "question": "How are interview questions typically selected at major tech companies like Google or Facebook?",
        "ground_truth": "There is no official company list of \"recent\" questions; each interviewer selects their own questions.",
    },
    {
        "question": "How does an interviewer evaluate your performance without a strict numeric grading chart?",
        "ground_truth": "They assess you relatively by comparing your performance to all other candidates they have asked that same question to in the past.",
    },
    {
        "question": "If you haven't heard back after an interview, how long should you wait before following up with your recruiter?",
        "ground_truth": "Check in politely after 3 to 5 business days (or after a week if waiting on a final decision).",
    },
    {
        "question": "Can you re-apply to a company after being rejected, and how long do you usually have to wait?",
        "ground_truth": "Almost always, yes—typically after waiting 6 months to 1 year.",
    },
    {
        "question": "How many screening interviews and on-site interviews do candidates typically go through?",
        "ground_truth": "Usually 1 to 2 screening interviews (often over the phone, with a technical bar just as high as in-person), followed by 3 to 6 in-person interviews on-site.",
    },
    {
        "question": "What is typically different about the \"lunch interview\" during an on-site loop?",
        "ground_truth": "It is usually non-technical, the interviewer may not submit feedback, and it is a good opportunity to ask about company culture.",
    },
    {
        "question": "In a Microsoft on-site interview, where do you usually meet your interviewers, and why is this unique?",
        "ground_truth": "You meet them in their own offices rather than in a conference room, which gives you a chance to get a feel for the team culture.",
    },
    {
        "question": "What does it mean if you speak with the \"as app\" (\"as appropriate\") hiring manager at the end of a Microsoft interview?",
        "ground_truth": "It is a great sign that you passed the interviews with that team and the decision is now up to the hiring manager.",
    },
    {
        "question": "What specific question does the book say you should definitely prepare for in a Microsoft interview?",
        "ground_truth": "\"Why do you want to work for Microsoft?\"—to demonstrate your passion for technology.",
    },
]


def _load_pdf_handle(pdf_path: str):
    """Wrap a local PDF file path so it exposes .read() and .name like Streamlit's UploadedFile."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation PDF not found: {pdf_path}")

    class _LocalPDF:
        def __init__(self, p: Path):
            self.name = p.name
            self._data = p.read_bytes()

        def read(self) -> bytes:
            return self._data

    return _LocalPDF(path)


def _doc_session_id(pdf_path: str, max_pages: int | None) -> str:
    """Deterministic session_id so repeat eval runs reuse already-indexed vectors."""
    h = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:16]
    suffix = f"p{max_pages}" if max_pages is not None else "all"
    return f"eval-{h}-{suffix}"


def run_evaluation(
    pdf_path: str,
    max_pages: int | None = 20,
    skip_index: bool = False,
    session_id_override: str | None = None,
):
    llm, embedding = initialize_models()
    reranker = Ranker()
    session_id = session_id_override or _doc_session_id(pdf_path, max_pages)

    pdf_handle = _load_pdf_handle(pdf_path)
    docs, total_pages = extract_pdf_with_metadata(
        pdf_handle,
        session_id,
        max_pages=max_pages,
        return_total_pages=True,
    )
    if max_pages is not None and total_pages > max_pages:
        print(
            f"Free-tier page limit: PDF has {total_pages} pages; indexing first {max_pages} pages only."
        )
    print(f"Loaded {len(docs)} pages from {pdf_handle.name} (session_id={session_id})")
    chunks = split_documents(docs)

    if skip_index:
        print(f"Skipping indexing (--skip-index). Reusing existing Astra DB vectors for {session_id}.")
        vector_store = Cassandra(
            embedding=embedding,
            table_name="rag_hub_vectors",
            session=None,
            keyspace=None,
        )
    else:
        print(f"Split into {len(chunks)} chunks. Indexing into Astra DB...")
        vector_store = store_in_astra_db(chunks, embedding, session_id)

    records = []
    for i, item in enumerate(GOLDEN_DATASET, start=1):
        response, top_docs = run_rag_pipeline(
            query=item["question"],
            chat_history=[],
            vector_store=vector_store,
            chunks=chunks,
            session_id=session_id,
            llm=llm,
            reranker=reranker,
            return_docs=True,
        )
        records.append(
            {
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "answer": response.answer,
                "contexts": [doc.page_content for doc in top_docs],
            }
        )
        print(f"Processed {i}/{len(GOLDEN_DATASET)}")

    cache_path = Path(__file__).resolve().parent / "eval_cache_20.json"
    cache_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} Q&A records to {cache_path}")

    eval_dataset = Dataset.from_list(records)
    # gemini-3.5-flash-lite does not support n>1 candidates; strictness=1 avoids HTTP 400.
    answer_relevancy_metric = AnswerRelevancy(strictness=1)
    results = evaluate(
        eval_dataset,
        metrics=[faithfulness, answer_relevancy_metric, context_precision],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embedding),
        run_config=RunConfig(max_workers=1, max_retries=5, max_wait=60),
    )
    print("\nRAGAS Evaluation Results:")
    print(results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run 20-page RAGAS evaluation against a target PDF.")
    parser.add_argument(
        "--pdf",
        default=os.getenv("EVAL_PDF_PATH"),
        help="Path to the PDF matching GOLDEN_DATASET (or set EVAL_PDF_PATH).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=20,
        help="Limit on number of pages to index (default: 20 for free-tier).",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip embedding/indexing and reuse existing vectors for this PDF's deterministic session_id.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional explicit session_id to reuse existing Astra DB vectors (pair with --skip-index).",
    )
    args = parser.parse_args()

    if not args.pdf:
        raise SystemExit(
            "Provide a PDF path via --pdf <path> or set the EVAL_PDF_PATH environment variable."
        )

    run_evaluation(
        args.pdf,
        max_pages=args.max_pages,
        skip_index=args.skip_index,
        session_id_override=args.session_id,
    )


if __name__ == "__main__":
    main()
