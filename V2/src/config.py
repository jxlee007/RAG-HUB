# src/config.py
import os
from dotenv import load_dotenv
import cassio
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings


def initialize_models():
    """Initialize CassIO connection and return Gemini LLM + embedding models."""
    load_dotenv()

    astra_token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    astra_id = os.getenv("ASTRA_DB_ID")
    google_api_key = os.getenv("GOOGLE_API_KEY")

    missing = [
        name
        for name, val in [
            ("ASTRA_DB_APPLICATION_TOKEN", astra_token),
            ("ASTRA_DB_ID", astra_id),
            ("GOOGLE_API_KEY", google_api_key),
        ]
        if not val
    ]
    if missing:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Please configure them in your .env file or Streamlit Secrets."
        )

    cassio.init(token=astra_token, database_id=astra_id)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=google_api_key,
    )
    embedding = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=google_api_key,
    )

    return llm, embedding
