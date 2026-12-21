"""
Ingestion script for the Fintech Policy Factual Memory Bank.

Reads the account policy guide, chunks it into distinct facts,
embeds each chunk locally with a SentenceTransformer model, and persists the
vectors to disk using ChromaDB's PersistentClient so downstream RAG
queries can retrieve verified facts with millisecond latency.
"""

import os

import chromadb
from chromadb.utils.embedding_functions.sentence_transformer_embedding_function import (
    SentenceTransformerEmbeddingFunction,
)

DATA_SOURCE_PATH = os.path.join("data_source", "fintech_policy_guide.txt")
DB_STORAGE_PATH = "./chroma_db_storage"
COLLECTION_NAME = "fintech_policy_knowledge"


def load_and_chunk(file_path):
    """Read the source text file and split it into individual fact chunks."""
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    chunks = [line.strip() for line in raw_text.split("\n") if line.strip()]
    return chunks


def main():
    print(f"Reading source document from '{DATA_SOURCE_PATH}'...")
    chunks = load_and_chunk(DATA_SOURCE_PATH)
    print(f"Split document into {len(chunks)} fact chunk(s).")

    print("Loading local embedding model 'all-MiniLM-L6-v2'...")
    embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    print(f"Connecting to disk-persistent ChromaDB at '{DB_STORAGE_PATH}'...")
    client = chromadb.PersistentClient(path=DB_STORAGE_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [f"id_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, ids=ids)

    print(f"Ingestion complete. Collection '{COLLECTION_NAME}' now contains {collection.count()} document(s).")


if __name__ == "__main__":
    main()
