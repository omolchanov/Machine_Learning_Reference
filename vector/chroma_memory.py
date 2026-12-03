"""
LLM memory with Chroma + Groq: an agent that recalls past conversations and facts.

The LLM itself forgets everything between calls. Here we give it long-term memory:
store what the user says in Chroma, and before each answer, recall the memories
most relevant to the new message and put them in the prompt.
"""

import chromadb
from openai import OpenAI

import time
import uuid

GROQ_API_KEY = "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"
GROQ_MODEL = "qwen/qwen3.8-27b"
RESET = False  # True = wipe memory at start (clean demo). False = keep memory between runs.

# STEP 1: Connect to Chroma (the memory store) and Groq (the LLM)
chroma = chromadb.HttpClient(host="localhost", port=8000)
llm = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY)

# STEP 2: Open the memory collection. It lives in the Chroma server, so it survives
# restarts of this script. That is what makes it "long-term" memory.
if RESET:
    try:
        chroma.delete_collection("agent_memory")
    except Exception:
        pass  # didn't exist yet
memory = chroma.get_or_create_collection(name="agent_memory")

# STEP 3: Remember. Store a piece of text with a timestamp. Chroma vectorizes it.
def remember(text: str) -> None:
    memory.add(
        ids=[str(uuid.uuid4())],
        documents=[text],
        metadatas=[{"ts": int(time.time())}],
    )

# STEP 4: Recall. Find the k stored memories closest in meaning to the new message.
def recall(query: str, k: int = 3) -> list[str]:
    if memory.count() == 0:
        return []
    res = memory.query(query_texts=[query], n_results=min(k, memory.count()))
    return res["documents"][0]

def chat(user_message: str) -> str:
    memories = recall(user_message)
    memory_text = "\n".join(f"- {m}" for m in memories) or "(none yet)"

    response = llm.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=200,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an assistant with long-term memory. "
                    "Use the memories below when they are relevant; "
                    "don't invent facts that are not in them.\n\n"
                    f"Memories:\n{memory_text}"
                ),
            },
            {"role": "user", "content": user_message},
        ],
    )
    answer = response.choices[0].message.content

    # Store AFTER answering, so the message doesn't recall itself.
    # Questions are skipped: they are not facts worth remembering.
    if not user_message.strip().endswith("?"):
        remember(user_message)
    return answer

# STEP 6: Demo.
print("--- Session 1: the user shares some facts ---")
print(chat("I'm building a UAV project that uses an ESP32-CAM as the front camera."))
print(chat("I prefer short answers with Python examples."))
print(chat("My flight tests happen on Saturdays."))

# Session 2: a brand-new conversation. There is NO chat history here, only the
# memories stored in Chroma, yet the agent can still answer.
print("\n--- Session 2: new conversation, no history, only Chroma memory ---")
print(chat("What project am I working on?"))
print(chat("When do I do my flight tests?"))
