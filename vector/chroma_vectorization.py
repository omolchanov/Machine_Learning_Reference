# Vectorization with Chroma: add text, let Chroma embed it, read the vectors back.

import chromadb

client = chromadb.HttpClient(host="localhost", port=8000)

# Fresh collection so the example is repeatable
try:
    client.delete_collection("vectorization_demo")
except Exception:
    pass  # collection didn't exist yet
collection = client.create_collection(name="vectorization_demo")

# 1. Vectorize: Chroma embeds each document when you add it
collection.add(
    ids=["a", "b", "c"],
    documents=[
        "The cat sits on the sofa.",
        "A kitten is resting on the couch.",
        "Quarterly revenue grew by 12 percent.",
    ],
)

# 2. Look at the vectors Chroma created
data = collection.get(include=["documents", "embeddings"])
for doc_id, doc, vec in zip(data["ids"], data["documents"], data["embeddings"]):
    print(f"{doc_id}: {doc!r}")
    print(f"   dimensions: {len(vec)}, first 5 values: {vec[:5]}")

# 3. Vectorize a query and find the nearest stored vectors
results = collection.query(query_texts=["pet relaxing on furniture"], n_results=3)

print("\nQuery: 'pet relaxing on furniture'")
for doc, dist in zip(results["documents"][0], results["distances"][0]):
    print(f"   distance {dist:.3f} | {doc}")  # smaller distance = more similar
