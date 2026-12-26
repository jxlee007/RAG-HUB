# tests/eval_rag.py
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
        "question": "Who is the author of Cracking the Coding Interview (6th Edition), and how many programming questions and solutions does it contain?",
        "ground_truth": "Gayle Laakmann McDowell; it contains 189 programming questions and solutions.",
    },
    {
        "question": "What are the five main areas interviewers use to assess a candidate's performance?",
        "ground_truth": "Analytical skills, coding skills, technical knowledge/computer science fundamentals, experience, and culture fit/communication skills.",
    },
    {
        "question": "Why do tech companies accept \"false negatives\" in their interview process?",
        "ground_truth": "They are far more concerned with avoiding \"false positives\" (hiring people who do well in interviews but are not actually good on the job) than missing out on some good candidates.",
    },
    {
        "question": "How do interviewers evaluate a candidate's performance if there is no strict quantitative grading chart?",
        "ground_truth": "They evaluate candidates relative to all other candidates they have asked that same question to in the past.",
    },
    {
        "question": "What is the role of the \"Bar Raiser\" in an Amazon interview?",
        "ground_truth": "The Bar Raiser is a specially trained interviewer brought in from a different team to keep the hiring bar high and balance out the group; they hold veto power in the hiring decision.",
    },
    {
        "question": "In a Google interview, who makes the final hire/no-hire recommendation, and what do they look for in the feedback?",
        "ground_truth": "A Hiring Committee (HC) of engineers and managers (who usually did not interview the candidate) makes the recommendation, and they look for at least one interviewer to be an \"enthusiastic endorser.\"",
    },
    {
        "question": "What are the three interviewer \"roles\" used during Facebook's on-site interviews?",
        "ground_truth": "Behavioral (\"Jedi\"), Coding and Algorithms (\"Ninja\"), and Design/Architecture (\"Pirate\").",
    },
    {
        "question": "What is the recommended resume length in the US for candidates with less than ten years of experience, and what formula is recommended for writing strong bullet points?",
        "ground_truth": "One page; the recommended formula is \"Accomplished X by implementing Y which led to Z.\"",
    },
    {
        "question": "What does the S.A.R. framework stand for when answering behavioral questions?",
        "ground_truth": "Situation, Action, Result (with \"Action\" being the most important part).",
    },
    {
        "question": "In Big O notation, when do you add runtimes versus multiply them for a multi-part algorithm?",
        "ground_truth": "Add the runtimes (O(A + B)) when the algorithm does one task then another; multiply the runtimes (O(A * B)) when it does one task for each step of another.",
    },
    {
        "question": "What is the amortized time complexity of inserting an element into a dynamically resizing ArrayList?",
        "ground_truth": "O(1), even though doubling the array when it hits capacity takes O(N) time, because resizing happens infrequently enough that the cost is amortized.",
    },
    {
        "question": "What is the typical runtime pattern for a recursive function that makes multiple recursive calls per step?",
        "ground_truth": "O(branches^depth), where branches is the number of times each recursive call branches.",
    },
    {
        "question": "What is the time complexity of checking if a number n is prime by looping from x = 2 while x * x <= n?",
        "ground_truth": "O(sqrt(n)).",
    },
    {
        "question": "What does the \"BUD\" optimization acronym stand for?",
        "ground_truth": "Bottlenecks, Unnecessary work, and Duplicated work.",
    },
    {
        "question": "What is the Best Conceivable Runtime (BCR), and how does it differ from Best Case Runtime?",
        "ground_truth": "BCR is the fastest runtime you could possibly conceive of for a problem based on its inputs and outputs (proving you cannot beat it), whereas Best Case Runtime applies to a specific algorithm on an ideal input.",
    },
    {
        "question": "How does StringBuilder improve the performance of concatenating n strings of length x compared to standard string concatenation?",
        "ground_truth": "Standard concatenation copies characters on every step, taking O(xn^2) time; StringBuilder uses a resizable array of strings and only copies them back into a single string when necessary.",
    },
    {
        "question": "What is the \"Runner\" technique in linked list problems?",
        "ground_truth": "Iterating through a linked list with two pointers simultaneously, where one (\"fast\") pointer is ahead of the other (\"slow\") pointer by a fixed amount or hops multiple nodes per step.",
    },
    {
        "question": "What ordering do stacks and queues use respectively?",
        "ground_truth": "Stacks use LIFO (last-in, first-out) ordering, while queues use FIFO (first-in, first-out) ordering.",
    },
    {
        "question": "What is the key difference between Depth-First Search (DFS) and Breadth-First Search (BFS), and when is BFS generally preferred?",
        "ground_truth": "DFS explores each branch completely before moving to the next (going deep first), whereas BFS explores all neighbors at the current level before going deeper (using a queue). BFS is generally preferred for finding the shortest path between two nodes.",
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
    max_pages: int | None = None,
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

    cache_path = Path(__file__).resolve().parent / "eval_cache_120.json"
    if cache_path.exists():
        print(f"Loaded note: saving fresh records to {cache_path.name}")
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
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation against a target PDF.")
    parser.add_argument(
        "--pdf",
        default=os.getenv("EVAL_PDF_PATH"),
        help="Path to the PDF matching GOLDEN_DATASET (or set EVAL_PDF_PATH).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional limit on number of pages to index (useful for free-tier rate limits).",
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
