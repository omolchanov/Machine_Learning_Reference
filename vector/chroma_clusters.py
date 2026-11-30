import chromadb
import numpy as np
from sklearn.cluster import KMeans

client = chromadb.HttpClient(host="localhost", port=8000)

try:
    client.delete_collection("cluster_demo")
except Exception:
    pass  # collection didn't exist yet
collection = client.create_collection(name="cluster_demo")

# 1. An unlabeled pile of texts
texts = [
    "The ESP32-CAM streams video over WiFi.",
    "Flash the ESP32 firmware through a USB-to-serial adapter.",
    "Weak 5 V power causes brownout resets on the board.",
    "The microcontroller reads the temperature sensor over I2C.",
    "A fixed-wing UAV needs roll, pitch and yaw for attitude control.",
    "PID tuning keeps the drone stable in gusty wind.",
    "The autopilot follows waypoints toward the destination.",
    "Flight controllers fuse gyro and accelerometer data.",
    "Vector databases store embeddings for semantic search.",
    "RAG retrieves relevant chunks and passes them to an LLM.",
    "Cosine similarity measures how close two embeddings are.",
    "Chunking strategy strongly affects retrieval quality.",
]

collection.add(ids=[f"t{i}" for i in range(len(texts))], documents=texts)

# 2. Pull the vectors Chroma created
data = collection.get(include=["documents", "embeddings"])
X = np.array(data["embeddings"])

# 3. Cluster the vectors (k = how many groups to look for)
k = 3
kmeans = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
labels = kmeans.labels_

# 4. Topic discovery: show each cluster, starting with its most "central" text
for cid in range(k):
    members = np.where(labels == cid)[0]
    dist_to_center = np.linalg.norm(X[members] - kmeans.cluster_centers_[cid], axis=1)
    order = members[np.argsort(dist_to_center)]  # closest to the center first

    print(f"\nCluster {cid} ({len(members)} texts) - representative: {data['documents'][order[0]]!r}")
    for i in order:
        print("   -", data["documents"][i])


# 5. Save cluster ids back into Chroma so you can filter by them later
collection.update(
    ids=data["ids"],
    metadatas=[{"cluster": int(c)} for c in labels],
)

# Print the collection: which document is assigned to which cluster
stored = collection.get(include=["documents", "metadatas"])
rows = sorted(
    zip(stored["ids"], stored["metadatas"], stored["documents"]),
    key=lambda r: (r[1]["cluster"], r[0]),
)
print("\nCollection contents (id | cluster | document):")
for doc_id, meta, doc in rows:
    print(f"   {doc_id:<4} | cluster {meta['cluster']} | {doc}")
