import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import json

# Load embedding model once at module level (reused across calls)
_embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Create a persistent ChromaDB client
_client = chromadb.PersistentClient(path="./supplysense_db")


def get_or_create_collection(name: str = "supply_analysis"):
    """Gets or creates a ChromaDB collection for storing analysis results."""
    return _client.get_or_create_collection(name=name)


def store_flags(flags: List[Dict], csv_filename: str):
    """
    Stores each flag as a searchable document in ChromaDB.
    Each flag becomes one document with its invoice_id as the ID.
    """
    collection = get_or_create_collection()

    documents = []
    metadatas = []
    ids = []

    for flag in flags:
        # The text that will be embedded for semantic search
        doc_text = f"Invoice {flag['invoice_id']}: {flag['type']} — {flag['detail']}"
        documents.append(doc_text)
        metadatas.append({
            "invoice_id": flag["invoice_id"],
            "type": flag["type"],
            "severity": flag["severity"],
            "source_file": csv_filename
        })
        # Use invoice_id + type as unique ID to avoid duplicates
        ids.append(f"{csv_filename}_{flag['invoice_id']}_{flag['type']}")

    if documents:
        embeddings = _embedder.encode(documents).tolist()
        collection.upsert(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
    return len(documents)


def search_memory(query: str, n_results: int = 3) -> str:
    """
    Searches ChromaDB for the most relevant past flags matching the query.
    Returns a formatted string for the LLM to use.
    """
    collection = get_or_create_collection()

    # Check if collection has any data
    if collection.count() == 0:
        return "No analysis results in memory yet. Please run an analysis first."

    query_embedding = _embedder.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, collection.count())
    )

    if not results["documents"][0]:
        return "No relevant findings found in memory for that query."

    lines = ["Relevant findings from memory:"]
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        lines.append(f"  • {doc} [Severity: {meta['severity']}]")

    return "\n".join(lines)


def clear_memory():
    """Clears all stored analysis data. Used when loading a new CSV."""
    try:
        _client.delete_collection("supply_analysis")
    except Exception:
        pass  # Collection didn't exist, that's fine