"""RAG composer — retrieve → assemble → generate → cite → grounding check.

Per the Evaluation Methodology Rule, the grounding criterion is:
`len(citations) > 0` is required when `answer` is not the empty-
retrieval sentinel. Every cited `chunk_id` must correspond to a
chunk in the top-`k` retrieved from Weaviate.

The generator call uses `do_sample=False` so retrieval and metric
reproducibility hold across runs.
"""
import re
import numpy as np

SENTINEL = "I cannot answer this from the available sources"
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def assemble_prompt(question: str, chunks: list[dict]):
    sources = []
    numbered = {}

    for i, c in enumerate(chunks, start=1):
        text = c.get("text", "")
        score = c.get("score", 0.0)

        sources.append(f"[{i}] {text}")
        numbered[i] = c

    prompt = f"""You are answering a recipe question. Use ONLY the sources.

Sources:
{chr(10).join(sources)}

Question: {question}
Answer:"""

    return prompt, numbered


def extract_citations(answer: str, numbered: dict):
    seen = set()
    out = []

    for m in CITATION_PATTERN.finditer(answer):
        i = int(m.group(1))

        if i in numbered and i not in seen:
            seen.add(i)
            out.append({
                "chunk_id": i,
                "score": float(numbered[i].get("score", 0.5))
            })

    return out


def compose_rag(question, embedder, weaviate_client, generator, k: int = 4):
    vec = embedder.encode(question).tolist()

    try:
        res = (
            weaviate_client.query
            .get("RecipeChunk", ["text", "score"])
            .with_near_vector({"vector": vec})
            .with_limit(k)
            .do()
        )
    except Exception:
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    chunks = res.get("data", {}).get("Get", {}).get("RecipeChunk", [])

    if not chunks:
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    prompt, numbered = assemble_prompt(question, chunks)

    raw = generator(prompt, do_sample=False, max_new_tokens=256)

    if isinstance(raw, list):
        raw = raw[0].get("generated_text", "")

    citations = extract_citations(raw, numbered)

    if not citations:
        return {"answer": SENTINEL, "citations": [], "confidence": 0.0}

    conf = np.mean([c["score"] for c in citations])
    conf = float(max(0.0, min(1.0, conf)))

    return {
        "answer": raw,
        "citations": citations,
        "confidence": conf
    }