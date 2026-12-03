"""Few-shot example selection with Chroma: put the MOST RELEVANT examples in the prompt.

Idea: a "few-shot" prompt shows the LLM a few input -> output examples so it copies
the format and judgment. Instead of hard-coding the same examples every time, we keep
a big pool of examples in Chroma and, for each new input, fetch only the examples
most similar to it.

"""
import chromadb
from openai import OpenAI

GROQ_API_KEY = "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"
GROQ_MODEL = "qwen/qwen3.8-27b"

def get_grok_models() -> None:
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_API_KEY)

    for model in sorted(client.models.list().data, key=lambda m: m.id):
        print(model.id)

# get_grok_models()

chroma = chromadb.HttpClient(host="localhost", port=8000)
llm = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=GROQ_API_KEY,
)

try:
    chroma.delete_collection("fewshot_demo")
except Exception:
    pass
pool = chroma.create_collection(name="fewshot_demo")

# ---------------------------------------------------------------------------
#   Define the example pool.
#   Each example is (input text, desired output). Here the task is support-ticket
#   triage, and the output format is "<category> | <priority>".
#   In a real project this pool can hold hundreds or thousands of examples.
# ---------------------------------------------------------------------------
examples = [
    ("I was charged twice for my order", "billing | high"),
    ("Please refund my last invoice", "billing | medium"),
    ("What payment methods do you accept?", "billing | low"),
    ("App crashes every time I open settings", "bug | high"),
    ("Button label is misspelled on the profile page", "bug | low"),
    ("Cannot log in after the latest update", "bug | high"),
    ("Please add a dark mode", "feature_request | low"),
    ("Can you support exporting reports to PDF?", "feature_request | medium"),
    ("Is there an API for bulk import?", "feature_request | medium"),
    ("My data disappeared after syncing", "bug | high"),
    ("How do I change my invoice address?", "billing | low"),
    ("Add keyboard shortcuts for faster navigation", "feature_request | low"),
]

#   Store the examples in Chroma (this is where vectorization happens).
#   - documents = the INPUT text. Chroma turns each one into an embedding, and this
#     is the text we will search by (we match new inputs to similar past inputs).
#   - metadatas = the desired OUTPUT. It is stored next to the vector, not embedded.
# ---------------------------------------------------------------------------
pool.add(
    ids=[f"ex{i}" for i in range(len(examples))],
    documents=[inp for inp, _ in examples],
    metadatas=[{"output": out} for _, out in examples],
)

# print(pool.get())

# ---------------------------------------------------------------------------
#   Select the k most relevant examples for a new input.
#   Chroma embeds the new text, finds the k nearest stored inputs, and returns them.
#   We pair each matched input with its stored output from the metadata.
#   k = 3 is a good default: enough to show the pattern, short enough to stay cheap.
# ---------------------------------------------------------------------------
def select_examples(text: str, k: int = 3) -> list[tuple[str, str]]:
    res = pool.query(query_texts=[text], n_results=k)
    return list(zip(res["documents"][0], [m["output"] for m in res["metadatas"][0]]))


# ---------------------------------------------------------------------------
# STEP 5: Select the k most relevant examples for a new input.
#   Chroma embeds the new text, finds the k nearest stored inputs, and returns them.
#   We pair each matched input with its stored output from the metadata.
#   k = 3 is a good default: enough to show the pattern, short enough to stay cheap.
# ---------------------------------------------------------------------------
def select_examples(text: str, k: int = 3) -> list[tuple[str, str]]:
    res = pool.query(query_texts=[text], n_results=k)
    return list(zip(res["documents"][0], [m["output"] for m in res["metadatas"][0]]))

# ---------------------------------------------------------------------------
#   Build the prompt from ONLY the selected examples.
#   Layout: instruction -> selected examples -> the new ticket with an empty
#   "Triage:" line, so the model continues in the same format as the examples.
# ---------------------------------------------------------------------------
def build_prompt(text: str) -> str:
    shots = "\n\n".join(f"Ticket: {inp}\nTriage: {out}" for inp, out in select_examples(text))
    return (
        "Triage the support ticket as '<category> | <priority>'. "
        "Follow the style of the examples.\n\n"
        f"{shots}\n\nTicket: {text}\nTriage:"
    )


# ---------------------------------------------------------------------------
# STEP 7: Send the prompt to the LLM and return its answer.
#   max_tokens is small because the expected answer is only a few words.
# ---------------------------------------------------------------------------
def triage(text: str) -> str:
    response = llm.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=20,
        messages=[{"role": "user", "content": build_prompt(text)}],
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# STEP 8: Try it on a new ticket.
#   We print the full prompt first so you can see exactly which 3 examples Chroma
#   picked (expect the billing ones for this ticket), then print the model's answer.
# ---------------------------------------------------------------------------
new_ticket = "I see that the main button can not be tapped on mobile"

print(build_prompt(new_ticket))
print("\nModel answer:", triage(new_ticket))
