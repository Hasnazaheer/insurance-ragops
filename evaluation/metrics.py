"""RAG metrics, following the Ragas definitions.

Two families:
  * evidence_*: deterministic, computed against the verbatim evidence passages in the dataset.
    No LLM needed, so they are cheap and reproducible (used in CI).
  * judge_*: LLM-as-judge metrics (faithfulness, answer relevancy, context precision/recall,
    answer correctness). `judge(system, user) -> dict` is injected.
"""
import json
import math
import re

MATCH_THRESHOLD = 0.7


def _grams(text: str, n: int = 5) -> set:
    flat = re.sub(r"[^a-z0-9]", "", text.lower())  # ignores spacing differences introduced by OCR
    return {flat[i:i + n] for i in range(max(1, len(flat) - n + 1))}


def contains(chunk: str, evidence: str) -> bool:
    wanted = _grams(evidence)
    return len(wanted & _grams(chunk)) / len(wanted) >= MATCH_THRESHOLD


def average_precision(relevant: list[bool]) -> float:
    """Ragas context precision: mean of precision@k taken at each relevant rank."""
    hits, total = 0, 0.0
    for rank, flag in enumerate(relevant, start=1):
        if flag:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def evidence_scores(chunks: list[dict], item: dict) -> dict:
    """Context precision and recall against the dataset's evidence passages."""
    flags = [any(c["doc_id"] == s["doc_id"] and contains(c["text"], e)
                 for s, e in zip(item["sources"], item["evidence"])) for c in chunks]
    found = [any(c["doc_id"] == s["doc_id"] and contains(c["text"], e) for c in chunks)
             for s, e in zip(item["sources"], item["evidence"])]
    return {"context_precision": average_precision(flags), "context_recall": sum(found) / len(found),
            "hit": float(any(flags))}


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {text}" for i, text in enumerate(items, start=1))


def _context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c.get('title', '')} p{c.get('page', '')}\n{c['text']}"
                       for i, c in enumerate(chunks, start=1))


async def judge_faithfulness(judge, question: str, answer: str, chunks: list[dict]) -> float | None:
    result = await judge(
        "Split the answer into atomic factual claims. For each claim decide whether the context supports it. "
        'Reply as JSON: {"claims": [{"claim": str, "supported": 0 or 1}]}',
        f"Question: {question}\n\nAnswer: {answer}\n\nContext:\n{_context(chunks)}")
    claims = result.get("claims", [])
    return sum(bool(c.get("supported")) for c in claims) / len(claims) if claims else None


async def judge_relevancy(judge, embed, question: str, answer: str) -> float:
    """Ragas answer relevancy: similarity between the question and questions reverse-engineered from the answer."""
    result = await judge(
        "Write 3 questions that the given answer would directly answer. Also set noncommittal to 1 if the answer is "
        'evasive or says it does not know. Reply as JSON: {"questions": [str, str, str], "noncommittal": 0 or 1}',
        f"Answer: {answer}")
    questions = [q for q in result.get("questions", []) if isinstance(q, str)]
    if not questions or result.get("noncommittal"):
        return 0.0
    vectors = embed([question, *questions])
    return max(0.0, sum(cosine(vectors[0], v) for v in vectors[1:]) / len(questions))


async def judge_context_precision(judge, question: str, reference: str, chunks: list[dict]) -> float:
    result = await judge(
        "For each numbered context passage decide whether it is useful for arriving at the reference answer. "
        'Reply as JSON: {"verdicts": [0 or 1, ...]} with exactly one verdict per passage, in order.',
        f"Question: {question}\n\nReference answer: {reference}\n\nPassages:\n{_context(chunks)}")
    verdicts = [bool(v) for v in result.get("verdicts", [])][:len(chunks)]
    return average_precision(verdicts)


async def judge_context_recall(judge, reference: str, chunks: list[dict]) -> float | None:
    result = await judge(
        "Split the reference answer into sentences or claims. For each decide whether it can be attributed to the "
        'context. Reply as JSON: {"claims": [{"claim": str, "supported": 0 or 1}]}',
        f"Reference answer: {reference}\n\nContext:\n{_context(chunks)}")
    claims = result.get("claims", [])
    return sum(bool(c.get("supported")) for c in claims) / len(claims) if claims else None


async def judge_correctness(judge, embed, question: str, answer: str, reference: str) -> float:
    """Ragas answer correctness: 0.75 * factual F1 + 0.25 * semantic similarity."""
    result = await judge(
        "Compare the answer with the reference answer. List TP (facts in both), FP (facts in the answer that the "
        "reference does not support) and FN (reference facts missing from the answer). "
        'Reply as JSON: {"TP": [str], "FP": [str], "FN": [str]}',
        f"Question: {question}\n\nAnswer: {answer}\n\nReference answer: {reference}")
    tp, fp, fn = (len(result.get(k, [])) for k in ("TP", "FP", "FN"))
    f1 = tp / (tp + 0.5 * (fp + fn)) if tp + fp + fn else 0.0
    a, b = embed([answer, reference])
    return 0.75 * f1 + 0.25 * max(0.0, cosine(a, b))


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("judge did not return JSON")
    return json.loads(match.group(0))
