"""RAG composer — retrieve → assemble → generate → cite → grounding check.

Per the Evaluation Methodology Rule, the grounding criterion is:
`len(citations) > 0` is required when `answer` is not the empty-
retrieval sentinel. Every cited `chunk_id` must correspond to a
chunk in the top-`k` retrieved from Weaviate.

The generator call uses `do_sample=False` so retrieval and metric
reproducibility hold across runs.
"""
import re

PROMPT_TEMPLATE = """\
You are answering a recipe question. Use ONLY the numbered sources below.
Cite each claim with the source number in square brackets, e.g. [1].
If the sources do not contain the answer, say: I cannot answer this from the available sources.

Sources:
{sources}

Question: {question}
Answer:"""

SENTINEL = "I cannot answer this from the available sources"

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def assemble_prompt(question: str, chunks: list[dict]):
    numbered = {}

    source_lines = []

    for idx, chunk in enumerate(chunks, start=1):
        numbered[idx] = chunk
        source_lines.append(f"[{idx}] {chunk['text']}")

    prompt = PROMPT_TEMPLATE.format(
        sources="\n".join(source_lines),
        question=question,
    )

    return prompt, numbered


def extract_citations(answer: str, numbered: dict[int, dict]):
    citations = []
    seen = set()

    for match in CITATION_PATTERN.finditer(answer):

        idx = int(match.group(1))

        if idx not in numbered:
            continue

        if idx in seen:
            continue

        seen.add(idx)

        chunk = numbered[idx]

        additional = chunk.get("_additional", {})

        distance = additional.get(
            "distance",
            chunk.get("distance", 1.0),
        )

        citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "score": max(
                    0.0,
                    min(1.0, 1.0 - distance),
                ),
            }
        )

    return citations


def compose_rag(question, embedder, weaviate_client, generator, k=4):

    vector = embedder.encode(question).tolist()

    result = (
        weaviate_client.query
        .get("Chunk", ["text", "chunk_id"])
        .with_near_vector({"vector": vector})
        .with_additional(["distance"])
        .with_limit(k)
        .do()
    )

    retrieved = result.get("data", {}).get("Get", {}).get("Chunk", [])

    if not retrieved:
        return {
            "answer": SENTINEL,
            "citations": [],
            "confidence": 0.0,
        }

    prompt, numbered = assemble_prompt(question, retrieved)

    result = generator(
        prompt,
        max_new_tokens=256,
        do_sample=False,
    )

    if isinstance(result, list):
        raw = result[0]["generated_text"]
    else:
        raw = str(result)

    citations = extract_citations(raw, numbered)

    if not citations:
        return {
            "answer": SENTINEL,
            "citations": [],
            "confidence": 0.0,
        }

    confidence = (
        sum(c["score"] for c in citations)
        / len(citations)
    )

    confidence = max(
        0.0,
        min(1.0, confidence),
    )

    return {
        "answer": raw,
        "citations": citations,
        "confidence": confidence,
    }