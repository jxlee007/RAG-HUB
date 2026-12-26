# src/ingestion.py 

# — Brick 1: PDF Extraction with Metadata
import fitz  # PyMuPDF
from langchain_core.documents import Document

# — Brick 2: Recursive Splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# — Brick 3: Batch Insertion into Astra DB
import re
import time
from langchain_community.vectorstores import Cassandra

# B1
def extract_pdf_with_metadata(
    uploaded_file,
    session_id: str,
    max_pages: int | None = None,
    return_total_pages: bool = False,
):
    """
    Read a PDF page-by-page and return a list of LangChain Document objects.
    Each Document carries the page number and session_id in its metadata.
    When `max_pages` is set, parsing stops after that page.
    When `return_total_pages=True`, returns `(documents, total_pages)`.
    """
    documents = []

    # Open PDF from Streamlit's uploaded file bytes
    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    total_pages = len(pdf)

    # Loop through pages (capped at max_pages if provided)
    for page_num, page in enumerate(pdf, start=1):
        if max_pages is not None and page_num > max_pages:
            break
        text = page.get_text("text")
        if text.strip():  # skip blank pages
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": uploaded_file.name,
                        "page": page_num,
                        "session_id": session_id,
                    },
                )
            )

    pdf.close()
    if return_total_pages:
        return documents, total_pages
    return documents

# B2
def split_documents(documents: list) -> list:
    """
    Split LangChain Documents into smaller chunks while preserving metadata.
    Uses recursive splitting to avoid cutting sentences in half.
    """
    # Initialize the splitter with V2 spec parameters
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " "], # The "recursive" magic
        length_function=len,
    )
    
    # Split the documents. This method automatically carries over the 
    # metadata (page, session_id, source) to every new chunk.
    final_chunks = text_splitter.split_documents(documents)
    
    return final_chunks

# B3
def _extract_retry_delay(err_msg: str, default: float = 35.0) -> float:
    match = re.search(r"retry in ([0-9.]+)s", err_msg, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    return default


def store_in_astra_db(chunks: list, embedding, session_id: str, max_retries: int = 5) -> Cassandra:
    """
    Initialize the Astra DB vector store and batch-insert all chunks.
    Fixes V1's 50-chunk cap, prevents cross-PDF bleeding, and retries on 429 rate limits.
    """
    vector_store = Cassandra(
        embedding=embedding,
        table_name="rag_hub_vectors",
        session=None,
        keyspace=None,
    )

    batch_size = 50
    total_chunks = len(chunks)

    for i in range(0, total_chunks, batch_size):
        batch = chunks[i : i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (total_chunks + batch_size - 1) // batch_size

        for attempt in range(1, max_retries + 1):
            try:
                vector_store.add_documents(batch)
                print(f"Indexed batch {batch_num}/{total_batches} ({min(i + batch_size, total_chunks)}/{total_chunks} chunks)")
                break
            except Exception as e:
                err_str = str(e)
                is_daily_limit = "PerDay" in err_str
                is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                if is_rate_limit and not is_daily_limit and attempt < max_retries:
                    wait_s = _extract_retry_delay(err_str)
                    print(f"Rate limit hit on batch {batch_num}/{total_batches} (attempt {attempt}/{max_retries}). Waiting {wait_s:.1f}s...")
                    time.sleep(wait_s)
                else:
                    raise

    return vector_store