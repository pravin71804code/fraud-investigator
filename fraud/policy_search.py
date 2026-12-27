"""Policy search, the retrieval half of RAG: embed the policies, then find the closest to a topic.

One chunk per policy. Each is under 120 words, and splitting one would separate a limit from its
exceptions. Longer documents would need smaller chunks.

Run:  python -m fraud.policy_search       (measures how often the right policy is found)
"""
import re
from functools import lru_cache

import faiss
import numpy as np
from openai import OpenAI

from fraud.config import EMBED_API_KEY, EMBED_BASE_URL, EMBED_MODEL, POLICIES


def load_policies():
    """Return {policy number: full text}."""
    policies = {}
    for path in sorted(POLICIES.glob("*.md")):
        text = path.read_text().replace("#", "").strip()
        policies[text.split()[0]] = re.sub(r"\s*\n\s*", ". ", text).replace("..", ".")
    return policies


def embed(texts, kind):
    # Embedding models are trained with their own prefixes, and search gets worse without them.
    if "embeddinggemma" in EMBED_MODEL:
        texts = [("task: search result | query: " if kind == "query" else "title: none | text: ") + t for t in texts]
    elif "nomic" in EMBED_MODEL:
        texts = [f"search_{kind}: {t}" for t in texts]
    reply = OpenAI(base_url=EMBED_BASE_URL, api_key=EMBED_API_KEY).embeddings.create(
        model=EMBED_MODEL, input=texts, encoding_format="float")
    vectors = np.array([d.embedding for d in reply.data], dtype=np.float32)
    faiss.normalize_L2(vectors)                 # with unit vectors, inner product = cosine similarity
    return vectors


@lru_cache(maxsize=1)
def index():
    policies = load_policies()
    vectors = embed(list(policies.values()), "document")
    idx = faiss.IndexFlatIP(vectors.shape[1])   # exact search: a dozen vectors need nothing faster
    idx.add(vectors)
    return idx, list(policies)


@lru_cache(maxsize=2048)
def search(topic, k=2):
    """The numbers of the k policies closest to the topic."""
    idx, numbers = index()
    _, found = idx.search(embed([topic], "query"), k)
    return [numbers[i] for i in found[0]]


def search_topics(topics):
    """Policies for several topics, without repeats. POL-01 always comes first, because it says how
    to combine all the other policies, and no topic would reliably find it."""
    numbers = dict.fromkeys(["POL-01"] + [n for topic in topics[:6] for n in search(topic)])
    policies = load_policies()
    return [dict(policy=n, text=policies[n]) for n in numbers]


# Topics the way an agent words them, and the policy each one should find.
CHECK = {
    "device is new for account": "POL-02", "new device": "POL-02", "payment from a new country": "POL-02",
    "amount much higher than typical": "POL-02", "payment amount 12 times typical": "POL-02",
    "several payments in one hour": "POL-03", "high payment velocity": "POL-03",
    "accounts sharing a card": "POL-04", "device shared by several new accounts": "POL-04",
    "new account with a large payment": "POL-05", "account is only 6 days old": "POL-05",
    "instructions in the payment note": "POL-06", "refund to original card": "POL-08",
    "seller payout delay": "POL-10", "customer appeal of a blocked payment": "POL-12",
}

if __name__ == "__main__":
    hits = {topic: want in search(topic) for topic, want in CHECK.items()}
    print(f"Right policy in the top 2 for {sum(hits.values())} of {len(hits)} topics")
    print("Missed:", [t for t, hit in hits.items() if not hit])
