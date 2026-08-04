"""
Custom RAG evaluation module.
Implements Faithfulness and Answer Relevance scoring using LLM-as-judge
methodology (the same approach Ragas uses internally), built directly
against Groq/Llama 3 after diagnosing version incompatibilities between
Ragas and non-OpenAI providers.
"""

import json
import os
from dotenv import load_dotenv
from rag.chain import answer_question
from rag.llm import get_llm

load_dotenv()

TEST_QUESTIONS = [
    "What did the Master teach about the Divine Mother?",
    "What is the relationship between a guru and a disciple?",
    "What did the Master say about renunciation?",
    "What is Markata Vairagya or Monkey Renunciation?",
    "What did the Master teach about devotion to God?",
]

FAITHFULNESS_PROMPT = """Given an ANSWER and CONTEXT, extract each distinct
factual claim made in the ANSWER, then judge whether that claim is
supported by the CONTEXT.

Respond ONLY with valid JSON in this exact format:
{{"claims": [{{"claim": "...", "supported": true}}, {{"claim": "...", "supported": false}}]}}

CONTEXT:
{context}

ANSWER:
{answer}

JSON:"""

RELEVANCE_PROMPT = """Rate how directly and completely the ANSWER addresses
the QUESTION, on a scale of 1 to 5:
1 = does not address the question at all
3 = partially addresses it
5 = fully and directly addresses it

Respond ONLY with valid JSON: {{"score": <1-5>, "reason": "..."}}

QUESTION: {question}

ANSWER: {answer}

JSON:"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in: {text[:200]}")
    return json.loads(text[start:end])


def score_faithfulness(answer: str, context_texts: list[str], llm) -> float:
    context = "\n\n---\n\n".join(context_texts)
    prompt = FAITHFULNESS_PROMPT.format(context=context, answer=answer)
    response = llm.invoke(prompt)
    try:
        data = _extract_json(response.content)
        claims = data.get("claims", [])
        if not claims:
            return None
        supported = sum(1 for c in claims if c.get("supported"))
        return supported / len(claims)
    except (ValueError, json.JSONDecodeError):
        return None


def score_relevance(question: str, answer: str, llm) -> float:
    prompt = RELEVANCE_PROMPT.format(question=question, answer=answer)
    response = llm.invoke(prompt)
    try:
        data = _extract_json(response.content)
        return data.get("score", 0) / 5.0
    except (ValueError, json.JSONDecodeError):
        return None


def run_evaluation():
    llm = get_llm()
    results = []

    for q in TEST_QUESTIONS:
        result = answer_question(q, decompose="never")
        faithfulness = score_faithfulness(result["answer"], result["context_texts"], llm)
        relevance = score_relevance(q, result["answer"], llm)
        results.append({
            "question": q,
            "faithfulness": faithfulness,
            "relevance": relevance
        })
        print(f"Q: {q}")
        print(f"  Faithfulness: {faithfulness}")
        print(f"  Relevance: {relevance}")
        print()

    valid_faith = [r["faithfulness"] for r in results if r["faithfulness"] is not None]
    valid_rel = [r["relevance"] for r in results if r["relevance"] is not None]

    avg_faith = sum(valid_faith) / len(valid_faith) if valid_faith else 0
    avg_rel = sum(valid_rel) / len(valid_rel) if valid_rel else 0

    print("===== EVALUATION SUMMARY =====")
    print(f"Average Faithfulness: {avg_faith:.3f}")
    print(f"Average Answer Relevance: {avg_rel:.3f}")

    return results


if __name__ == "__main__":
    run_evaluation()
