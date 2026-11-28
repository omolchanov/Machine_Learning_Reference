"""Minimal recommendations with Chroma: "similar items" from item embeddings."""

from pprint import pprint

import chromadb
import numpy as np

client = chromadb.HttpClient(host="localhost", port=8000)

try:
    client.delete_collection("recs_demo")
except Exception:
    pass  # collection didn't exist yet
collection = client.create_collection(name="recs_demo")

# 1. Catalog: Chroma vectorizes each item's text when you add it
items = {
    "a1": "Getting started with ESP32-CAM for video streaming",
    "a2": "Flashing firmware to ESP32 boards over a serial adapter",
    "a3": "Fixed-wing UAV attitude control: roll, pitch and yaw explained",
    "a4": "PID tuning for drone flight controllers",
    "a5": "Introduction to vector databases and embeddings",
    "a6": "Building a RAG chatbot with an LLM and a vector store",
}
collection.add(ids=list(items), documents=list(items.values()))

# pprint(collection.get())

def title(item_id: str) -> str:
    return items[item_id]


# 2. "Similar items": use the item's own vector as the query
def similar_to(item_id: str, k: int = 2) -> list[str]:
    emb = collection.get(ids=[item_id], include=["embeddings"])["embeddings"][0]
    res = collection.query(query_embeddings=[emb], n_results=k + 1)
    return [i for i in res["ids"][0] if i != item_id][:k]  # drop the item itself


print("Because you read:", title("a3"))
for rid in similar_to("a3"):
    print("   ->", title(rid))

# 3. "For you": average the vectors of what a user read, then find nearest items
def recommend_for_history(read_ids: list[str], k: int = 2) -> list[str]:
    embs = collection.get(ids=read_ids, include=["embeddings"])["embeddings"]
    profile = np.mean(embs, axis=0)  # the user's "taste vector"
    res = collection.query(query_embeddings=[profile], n_results=k + len(read_ids))
    return [i for i in res["ids"][0] if i not in read_ids][:k]


history = ["a3", "a4"]
print("\nBecause you read:", [title(i) for i in history])
for rid in recommend_for_history(history):
    print("   ->", title(rid))
