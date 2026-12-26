# V1/tests/eval_v1.py
"""Benchmark the original V1 RAG pipeline (PyPDF2 + CharacterTextSplitter + texts[:50] + VectorStoreIndexWrapper)."""
import argparse
import json
import os
import time
from pathlib import Path

import cassio
from datasets import Dataset
from dotenv import load_dotenv
from langchain_classic.indexes.vectorstore import VectorStoreIndexWrapper
from langchain_community.vectorstores import Cassandra
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from PyPDF2 import PdfReader
from ragas import RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, context_precision, faithfulness

# Exact same golden dataset as V2/tests/eval_rag_20.py for an apples-to-apples comparison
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


def _init_v1_models(env_file: str | None = None, init_astra: bool = True):
    env_path = Path(env_file) if env_file else Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(env_path, override=True)

    astra_token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    astra_id = os.getenv("ASTRA_DB_ID")
    google_api_key = os.getenv("GOOGLE_API_KEY")

    if init_astra and not all([astra_token, astra_id, google_api_key]):
        raise ValueError(f"Missing Astra/Google credentials in {env_path}")
    if not google_api_key:
        raise ValueError(f"Missing GOOGLE_API_KEY in {env_path}")

    if init_astra:
        cassio.init(token=astra_token, database_id=astra_id)
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=google_api_key)
    embedding = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", google_api_key=google_api_key
    )
    return llm, embedding


def _build_v1_vector_store(pdf_path: str, embedding, skip_index: bool = False) -> Cassandra:
    vector_store = Cassandra(
        embedding=embedding,
        table_name="pdf_query_demo",
        session=None,
        keyspace=None,
    )

    if skip_index:
        print("Skipping indexing (--skip-index). Reusing existing V1 pdf_query_demo table.")
        return vector_store

    pdf_reader = PdfReader(pdf_path)
    raw_text = ""
    for page in pdf_reader.pages:
        content = page.extract_text()
        if content:
            raw_text += content

    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=800,
        chunk_overlap=200,
        length_function=len,
    )
    texts = text_splitter.split_text(raw_text)
    capped_texts = texts[:50]  # Exact V1 hardcoded cap
    print(f"V1 extracted {len(texts)} total chunks; indexing first {len(capped_texts)} (texts[:50] cap)...")

    vector_store.add_texts(capped_texts)
    print("V1 indexing complete.")
    return vector_store


def run_evaluation(
    pdf_path: str | None,
    skip_index: bool = False,
    env_file: str | None = None,
    score_only: bool = False,
):
    llm, embedding = _init_v1_models(env_file=env_file, init_astra=not score_only)
    cache_path = Path(__file__).resolve().parent / "eval_cache_v1_20.json"

    if score_only:
        records = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Loaded {len(records)} cached V1 Q&A records from {cache_path} (--score-only).")
    else:
        if not pdf_path:
            raise SystemExit("Provide --pdf <path> or use --score-only with an existing cache.")
        vector_store = _build_v1_vector_store(pdf_path, embedding, skip_index=skip_index)
        index = VectorStoreIndexWrapper(vectorstore=vector_store)

        records = []
        for i, item in enumerate(GOLDEN_DATASET, start=1):
            # Retrieve default k=4 contexts that VectorStoreIndexWrapper uses under the hood
            docs = vector_store.similarity_search(item["question"])
            for attempt in range(3):
                try:
                    answer = index.query(item["question"], llm=llm)
                    break
                except Exception as e:
                    if ("429" in str(e) or "503" in str(e)) and attempt < 2:
                        print(f"Transient error on Q{i}, waiting 15s...")
                        time.sleep(15)
                    else:
                        raise

            records.append(
                {
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],
                    "answer": answer,
                    "contexts": [doc.page_content for doc in docs],
                }
            )
            print(f"Processed {i}/{len(GOLDEN_DATASET)}")

        cache_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"Saved {len(records)} V1 Q&A records to {cache_path}")

    eval_dataset = Dataset.from_list(records)
    answer_relevancy_metric = AnswerRelevancy(strictness=1)
    results = evaluate(
        eval_dataset,
        metrics=[faithfulness, answer_relevancy_metric, context_precision],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embedding),
        run_config=RunConfig(max_workers=1, max_retries=5, max_wait=60),
    )
    print("\nV1 RAGAS Evaluation Results:")
    print(results)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation against the V1 pipeline.")
    parser.add_argument(
        "--pdf",
        default=None,
        help="Path to Cracking the Coding Interview.pdf (not needed with --score-only).",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip indexing texts[:50] and reuse existing pdf_query_demo vectors.",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional path to a .env file (e.g., ../V2/.env if V1's Astra DB token is inactive).",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Skip PDF indexing and querying; score the saved eval_cache_v1_20.json directly.",
    )
    args = parser.parse_args()
    run_evaluation(
        args.pdf,
        skip_index=args.skip_index,
        env_file=args.env_file,
        score_only=args.score_only,
    )


if __name__ == "__main__":
    main()
