from pprint import pprint

import chromadb


# Connect to the Chroma server running in Docker (default port 8000)
client = chromadb.HttpClient(host="localhost", port=8000)
# print("Heartbeat:", client.heartbeat())

# Create (or reuse) a collection
collection = client.get_or_create_collection(name="demo")


# Add documents. Chroma embeds them with its default model (all-MiniLM-L6-v2)
collection.add(
    ids=["1", "2", "3"],
    documents=[
        "ESP32-CAM streams video over WiFi.",
        "Vector databases store embeddings for semantic search.",
        "Fixed-wing UAVs need roll, pitch and yaw for attitude control.",
    ],
    metadatas=[{"topic": "hardware"}, {"topic": "databases"}, {"topic": "uav"}],
)

# All records, paginated
pprint(collection.get(limit=10, offset=0))
print("=================")

# Filter by metadata
pprint(collection.get(where={"topic": "uav"}))
print("=================")

# Filter by document text (substring match)
pprint(collection.get(where_document={"$contains": "ESP"}))
print("=================")

# By IDs
pprint(collection.get(ids=["1", "2"]))
print("=================")

q = collection.query(
    query_texts=["attitude control"],
    n_results=1,
    where={"topic": "uav"},
)
pprint(q)

collection.update(
    ids=["1"],
    documents=["ESP32-CAM streams MJPEG video over WiFi."],  # new text (re-embedded automatically)
    metadatas=[{"topic": "hardware", "reviewed": True}],     # replaces this record's metadata
)
pprint(collection.get())
print("=================")

collection.delete(ids=["1"])
pprint(collection.get())
print("=================")

"""
RAG / chat with your docs: retrieve relevant chunks and feed them to an LLM.
Clustering and topic discovery: group large piles of text without labels.
LLM memory: store past conversations or facts so an agent can recall them.
Few-shot example selection: pick the most relevant examples to put in a prompt.
"""
