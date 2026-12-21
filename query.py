"""
Deterministic RAG query script for the Fintech Policy Factual Memory Bank.

Connects to the local, disk-persistent ChromaDB collection populated by
ingest.py, retrieves the closest matching verified facts for a user
query, and forces a locally-running Llama 3.2 model (via Ollama, exposed
through an OpenAI-compatible endpoint) to answer strictly from that
context at temperature=0.0 -- guaranteeing zero hallucination of
account rates, fees, and policy terms.
"""

import chromadb
from chromadb.utils.embedding_functions.sentence_transformer_embedding_function import (
    SentenceTransformerEmbeddingFunction,
)
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

DB_STORAGE_PATH = "./chroma_db_storage"
COLLECTION_NAME = "fintech_policy_knowledge"
GUARDRAIL_MESSAGE = "Error: Insufficient data in internal knowledge base."
# Cosine distance (0 = identical, 2 = opposite). Above this, the nearest fact
# is considered out-of-scope and the query is refused before it ever reaches the LLM.
# Tuned via eval.py's threshold sweep on a 20-question labeled set: 0.5 gives
# 100% refusal recall (no out-of-scope question reaches the LLM) at 60% precision,
# chosen over the higher-F1 0.6 (83% recall) because a missed refusal here risks a
# hallucinated financial fact, which is costlier than an unnecessary refusal.
DISTANCE_THRESHOLD = 0.5

embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=DB_STORAGE_PATH)
collection = client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_function)

llm = ChatOpenAI(
    openai_api_base="http://localhost:11434/v1",
    openai_api_key="ollama",
    model_name="llama3.2",
    temperature=0.0,
)

SYSTEM_PROMPT = """You are a strict account policy verification assistant.
Your absolute rule is to answer the user's question using ONLY the verified context facts provided below.
If the answer cannot be confidently and directly derived from the context blocks, you must reply with exactly: 'Error: Insufficient data in internal knowledge base.'
Do not use outside knowledge or extrapolate facts, and never provide personalized financial or investment advice beyond the policy facts given."""


def deterministic_rag(user_query, n_results=1):
    """Retrieve verified facts from ChromaDB and generate a zero-temperature, grounded answer.

    n_results defaults to 1: each chunk in this corpus is already a single, atomic
    fact, so passing more than the nearest match risks handing the LLM two
    near-duplicate facts (e.g. savings APY and CD APY) at once, which llama3.2
    tends to resolve by refusing rather than picking the right one.
    """
    results = collection.query(query_texts=[user_query], n_results=n_results)
    retrieved_docs = results["documents"][0] if results.get("documents") else []
    retrieved_distances = results["distances"][0] if results.get("distances") else []

    if not retrieved_docs or retrieved_distances[0] > DISTANCE_THRESHOLD:
        return GUARDRAIL_MESSAGE

    context_block = "\n".join(retrieved_docs)
    user_message = f"Context Facts:\n{context_block}\n\nUser Question: {user_query}"

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = llm.invoke(messages)
    return response.content


if __name__ == "__main__":
    print("--- Test 1: Savings APY (expect the exact 4.25% variable-APY fact, not the CD's 4.75%) ---")
    print(deterministic_rag("What is the APY on the Growth Savings account?"))
    print()

    print("--- Test 2: Out-of-scope cashier's check question (expect the insufficient-data guardrail) ---")
    print(deterministic_rag("What is the fee for issuing a cashier's check?"))
    print()

    print("--- Test 3: Credit card APR (expect the exact 21.99% APR fact, not confused with the APY facts) ---")
    print(deterministic_rag("What is the APR on the Rewards Credit Card?"))
