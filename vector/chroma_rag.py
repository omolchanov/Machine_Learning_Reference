import chromadb
from openai import OpenAI

GROQ_API_KEY = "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"
GROQ_MODEL = "qwen/qwen3.8-27b"

# STEP 1: Connect to Chroma (Docker) and Groq (the "openai" package is just the client)
chroma = chromadb.HttpClient(host="localhost", port=8000)
llm = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY)

# STEP 2: Create a fresh collection (delete the old one so every run starts clean)
try:
    chroma.delete_collection("rag_minimal")
except Exception:
    pass  # didn't exist yet
collection = chroma.create_collection(name="rag_minimal")

# STEP 3: Index your documents. Each chunk is a short piece of text; Chroma turns it
# into a vector on add(). With real files, split them into ~500-1000 character chunks.
chunks = [
    "The ESP32-CAM has a 2 MP OV2640 camera and a microSD slot.",
    "It has no USB port, so you flash it through an external USB-to-serial adapter.",
    "Hold GPIO0 low while powering on to enter flashing mode.",
    "The board runs at 3.3 V logic, but the module needs a stable 5 V supply.",
    "Weak power is the most common cause of random resets and brownout errors.",
]
collection.add(ids=[f"c{i}" for i in range(len(chunks))], documents=chunks)

def ask(question: str) -> str:
    # STEP 4: Retrieve. Chroma embeds the question and returns the 2 closest chunks.
    hits = collection.query(query_texts=[question], n_results=2)["documents"][0]
    context = "\n".join(f"- {h}" for h in hits)

    # STEP 5: Generate. Put the chunks into the prompt and tell the model to use only them.
    prompt = (
        "Answer using only the context below. "
        "Enrich an answer a bit with your thoughts. "
        "If the answer isn't there, say you don't know.\n\n"
        f"Context: {context}\n\nQuestion: {question} \n\n"
    )
    response = llm.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content



# STEP 6: Ask questions
print(ask("Why does my board keep rebooting randomly?"))
print(ask("How do I put it into flashing mode?"))
print(ask("What is pedestrian ?"))

