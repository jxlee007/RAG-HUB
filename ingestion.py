# src/ingestion.py 

# — Brick 1: PDF Extraction with Metadata
import fitz  # PyMuPDF
from langchain_core.documents import Document

# — Brick 2: Recursive Splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# — Brick 3: Batch Insertion into Astra DB
from langchain_community.vectorstores import Cassandra

# B1
def extract_pdf_with_metadata(uploaded_file, session_id: str) -> list[Document]:
    """
    Read a PDF page-by-page and return a list of LangChain Document objects.
    Each Document carries the page number and session_id in its metadata.
    """
    documents = []
    
    # Open PDF from Streamlit's uploaded file bytes
    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    
    # Loop through every page
    for page_num, page in enumerate(pdf, start=1):
        text = page.get_text("text")
        if text.strip():  # skip blank pages
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": uploaded_file.name,
                        "page": page_num,
                        "session_id": session_id,
                    }
                )
            )
    
    pdf.close()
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
def store_in_astra_db(chunks: list, embedding, session_id: str) -> Cassandra:
    """
    Initialize the Astra DB vector store and batch-insert all chunks.
    Fixes V1's 50-chunk cap and prevents cross-PDF bleeding.
    """
    
    # 1. Initialize the Vector Store
    # We use ONE shared table for all PDFs. Isolation is handled by the 
    # 'session_id' in the metadata (which we attached in Brick 1).
    vector_store = Cassandra(
        embedding=embedding,
        table_name="rag_hub_vectors", 
        session=None,  # Assumes cassio.init() was called globally in config.py
        keyspace=None,
    )

    # 2. Batch Insert to avoid API rate limits
    batch_size = 50
    total_chunks = len(chunks)
    
    for i in range(0, total_chunks, batch_size):
        # Slice the list to get the current batch
        batch = chunks[i : i + batch_size]
        
        # Use add_documents (NOT add_texts) to preserve the metadata!
        vector_store.add_documents(batch)

    return vector_store