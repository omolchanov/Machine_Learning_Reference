"""
Text classification with Chroma vectors (k-nearest-neighbors voting).

Instead of searching, we use labeled examples as a tiny "training set":
a new text gets the label that most of its nearest stored examples have.
No model training needed.
"""

from pprint import pprint
from collections import Counter

import chromadb

client = chromadb.HttpClient(host="localhost", port=8000)

try:
    client.delete_collection("classifier_demo")
except Exception:
    pass  # collection didn't exist yet
collection = client.create_collection(name="classifier_demo")

# 1. Labeled examples (the "training data"). Chroma vectorizes the text.
examples = [
    ("My card was charged twice for one order", "billing"),
    ("I want a refund for my subscription", "billing"),
    ("Why is there an extra fee on my invoice?", "billing"),
    ("The app crashes when I open settings", "bug"),
    ("Login button does nothing after the update", "bug"),
    ("Page shows an error and won't load", "bug"),
    ("Could you add a dark mode option?", "feature_request"),
    ("It would be great to export reports to PDF", "feature_request"),
    ("Please support importing data from CSV", "feature_request"),
]

collection.add(
    ids=[f"ex{i}" for i in range(len(examples))],
    documents=[text for text, _ in examples],
    metadatas=[{"label": label} for _, label in examples],
)

pprint(collection.get())

# 2. Classify new texts: vectorize, find k nearest examples, take a majority vote
def classify(text: str, k: int = 3) -> tuple[str, list[str]]:
    res = collection.query(query_texts=[text], n_results=k)
    labels = [m["label"] for m in res["metadatas"][0]]
    winner = Counter(labels).most_common(1)[0][0]
    return winner, labels


new_texts = [
    "I was billed after I cancelled my plan",
    "The screen freezes when I tap save",
    "Would be nice to have a keyboard shortcut for search",
    "My card is not accepted"
]

for text in new_texts:
    label, votes = classify(text)
    print(f"{text!r}\n   -> {label}   (neighbor labels: {votes})\n")
