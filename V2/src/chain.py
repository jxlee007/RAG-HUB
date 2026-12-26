# src/chain.py 

# — Brick 1: Query Rewriting for Conversational Memory
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# src/chain.py — Brick 2: Structured Pydantic Output with Guardrails
from pydantic import BaseModel, Field, field_validator
from langchain_core.prompts import ChatPromptTemplate
from typing import List

# B2
# 1. Define the strict output schema (The Contract)
class RAGResponse(BaseModel):
    """
    This forces the LLM to return a JSON object with exactly these three fields.
    No more free-text rambling.
    """
    answer: str = Field(description="The answer based ONLY on the provided context.")
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="A score between 0.0 and 1.0 indicating confidence.",
    )
    page_citations: List[int] = Field(
        default_factory=list,
        description="Unique page numbers (each listed ONCE, never repeated, at most 3) used to generate the answer.",
    )

    @field_validator("page_citations", mode="after")
    @classmethod
    def deduplicate_pages(cls, pages: List[int]) -> List[int]:
        return list(dict.fromkeys(pages))


# B1
def rewrite_query(query: str, chat_history: list, llm, callbacks=None) -> str:
    """
    Rewrites a follow-up question to be standalone, using the last 4 turns of chat history.
    Example: "What about their Q3 revenue?" -> "What was the Q3 revenue in the uploaded document?"
    """

    # If there is no history, the query is already standalone
    if not chat_history:
        return query

    # Keep only the last 4 turns (8 messages: 4 user, 4 assistant) to avoid token bloat
    recent_history = chat_history[-8:]

    # Format history into a string the LLM can understand
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])

    # Prompt designed specifically for query rewriting
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that rewrites follow-up questions to be standalone. "
                   "Given the chat history and the latest user question, rewrite the question to be "
                   "understandable without the chat history. Do NOT answer the question, just rewrite it."),
        ("human", "Chat History:\n{history}\n\nLatest Question: {query}\n\nStandalone Question:")
    ])

    # Create a simple chain: Prompt -> LLM -> String Output
    rewrite_chain = rewrite_prompt | llm | StrOutputParser()

    # Invoke the chain and clean up the result
    standalone_query = rewrite_chain.invoke(
        {"history": history_str, "query": query},
        config={"callbacks": callbacks},
    )

    return standalone_query.strip()


# B2
def build_generation_chain(llm):
    """
    Builds the pipeline that forces the LLM to output structured data.
    """
    
    # 2. The Prompt with Explicit Guardrails
    generation_prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are a strict research assistant. Answer the user's question using ONLY the provided context.\n"
         "CRITICAL RULE: If the answer is not explicitly in the context, you MUST set the 'answer' field to: "
         "'Not found in the provided document', set 'confidence_score' to 0.0, and set 'page_citations' to [].\n"
         "Do not use outside knowledge. Do not hallucinate.\n"
         "Extract page numbers from the context headers. List each unique page number AT MOST ONCE in "
         "'page_citations' (never repeat the same number, maximum 3 entries)."),
        ("human", 
         "Context:\n{context}\n\n"
         "User Question: {query}\n\n"
         "Provide the structured response.")
    ])

    # 3. Bind the Pydantic schema to the LLM
    # This is the magic: it converts our Python class into a JSON schema 
    # that Gemini understands, and parses the JSON response back into a Python object.
    structured_llm = llm.with_structured_output(RAGResponse)

    # 4. Create the chain: Prompt -> Structured LLM
    generation_chain = generation_prompt | structured_llm

    return generation_chain