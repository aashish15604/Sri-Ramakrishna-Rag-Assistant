"""
RAG chain module with query rewriting, smart decomposition, and guardrails.
"""

import re
from rag.retriever import retrieve_relevant_chunks
from rag.llm import get_llm
from guardrails.input_filter import check_input


def safe_llm_invoke(llm, prompt: str) -> str:
    """Wraps llm.invoke() to catch rate-limit / API errors gracefully."""
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        error_str = str(e)
        error_msg = error_str.lower()
        if "rate" in error_msg or "429" in error_msg or "quota" in error_msg:
            # Groq's error message includes the actual wait time, e.g.
            # "Please try again in 36m33.696s". Extract it so the user
            # knows exactly how long to wait instead of a vague guess.
            match = re.search(r"try again in ([0-9]+m[0-9.]+s|[0-9.]+s)", error_str)
            if match:
                wait_time = match.group(1)
                raise RuntimeError(
                    f"The AI model has hit its usage limit for now. "
                    f"Please try again in {wait_time}."
                )
            raise RuntimeError(
                "The AI model has hit its usage limit for now. "
                "Please try again in a few minutes."
            )
        raise RuntimeError(f"An error occurred while generating a response: {e}")


REWRITE_PROMPT = """Rewrite the following question as a short, direct search
phrase (4-8 words) capturing ONLY its core topic or concept. If the question
uses an ambiguous word like "last" that could mean "final/most recent
chronologically" OR "most recently mentioned", disambiguate toward the more
specific/literal meaning (e.g. "last words" -> "final words before death",
not just "recent words").

Remove "Sri Ramakrishna," "the Master," or "M." ONLY when the question is
about his teachings, philosophy, or general topics discussed throughout the
book (where naming him adds no distinguishing signal).

KEEP the reference to him when the question is about a specific biographical
event in his life (his illness, his passing away, his last days, his
disciples' reactions to his death, etc.) — for these, add "passing away" or
"death of Sri Ramakrishna" explicitly, since that is how the book's own
chapter titles refer to this event.

Keep all other specific concepts and terms. Return ONLY the rewritten phrase.

Question: {question}

Search phrase:"""

DECOMPOSE_PROMPT = """Break the following question into 2-4 simpler, focused
sub-questions that together would help answer it fully. Each sub-question
should target ONE specific concept. Return ONLY the sub-questions, one per
line, with no numbering, no extra text.

Question: {question}

Sub-questions:"""

ANSWER_PROMPT = """You are answering questions using ONLY the context provided below,
which is drawn from multiple source texts: "The Gospel of Sri Ramakrishna"
(translated by Swami Nikhilananda) and the five volumes of "Sri Sri
Ramakrishna Kathamrita." Each context passage below is labeled with the
specific book/volume and page it came from -- use that labeling when citing
or referring to where information comes from, and note if different sources
present the same event or teaching with different wording or detail.

If the answer is not found in the context, say:
"I couldn't find information related to your question in the provided text."

If the context contains related material but not a single, specific answer to
the exact question asked (for example, the question asks for "last words" but
the context only shows conversations and teachings from his final days,
without one moment explicitly framed as his final utterance), say so clearly
before presenting what IS available — do not present partial or indirect
material as if it directly answers the question.

Do not use any outside knowledge. Stay grounded strictly in the context.
Synthesize the different pieces of context into one coherent answer.

Context:
{context}

Question:
{question}

Answer:"""

COMPLEXITY_SIGNALS = [
    " and ", " with ", " while ", " versus ", " vs ",
    "reconcile", "relationship between", "compare", "how does",
    "why does", "both", "as well as"
]


def is_complex_question(question: str) -> bool:
    q_lower = question.lower()
    word_count = len(question.split())
    signal_hits = sum(1 for signal in COMPLEXITY_SIGNALS if signal in q_lower)
    return word_count > 15 and signal_hits >= 2


def rewrite_query(question: str, llm) -> str:
    prompt = REWRITE_PROMPT.format(question=question)
    rewritten = safe_llm_invoke(llm, prompt).strip().strip('"')
    return rewritten if rewritten else question


def decompose_question(question: str, llm) -> list[str]:
    prompt = DECOMPOSE_PROMPT.format(question=question)
    content = safe_llm_invoke(llm, prompt)
    sub_questions = [
        line.strip("- ").strip()
        for line in content.strip().split("\n")
        if line.strip()
    ]
    return sub_questions if sub_questions else [question]


def answer_question(question: str, k: int = 4, decompose: str = "auto"):
    guard_result = check_input(question)
    if not guard_result["allowed"]:
        return {
            "answer": guard_result["reason"],
            "sources": [],
            "sub_questions": [],
            "was_decomposed": False,
            "blocked": True,
            "rewritten_query": None,
            "context_texts": []
        }

    llm = get_llm()

    try:
        if decompose == "always" or (decompose == "auto" and is_complex_question(question)):
            sub_questions = decompose_question(question, llm)
            rewritten_query = None
            # Decomposition already produces multiple targeted sub-questions,
            # so we search each of those directly.
            queries_to_search = sub_questions
        else:
            rewritten_query = rewrite_query(question, llm)
            sub_questions = [rewritten_query]
            # Search both the rewritten query AND the original question.
            # The rewrite step can occasionally drift toward an overly generic
            # phrase (e.g. stripping a named subject when it shouldn't have),
            # so keeping the original question in the retrieval pass acts as a
            # safety net against that drift instead of relying on the rewrite
            # being perfect every time.
            queries_to_search = [rewritten_query, question]

        seen_pages = set()
        all_chunks = []

        for sq in queries_to_search:
            chunks = retrieve_relevant_chunks(sq, k=k)
            for c in chunks:
                page = c.metadata.get("page_number")
                source = c.metadata.get("source", "Unknown source")
                key = (source, page)
                if key not in seen_pages:
                    seen_pages.add(key)
                    all_chunks.append(c)

        context = "\n\n---\n\n".join(
            f"({c.metadata.get('source', 'Unknown source')}, "
            f"Page {c.metadata.get('page_number')}): {c.page_content}"
            for c in all_chunks
        )

        prompt = ANSWER_PROMPT.format(context=context, question=question)
        answer_text = safe_llm_invoke(llm, prompt)

    except RuntimeError as e:
        # Catches rate-limit / API errors raised anywhere above: during
        # rewrite_query, decompose_question, or the final answer call.
        return {
            "answer": str(e),
            "sources": [],
            "sub_questions": [],
            "was_decomposed": False,
            "blocked": False,
            "rewritten_query": None,
            "context_texts": []
        }

    sources = sorted(
        f"{source}, Page {page}" for source, page in seen_pages
    )

    return {
        "answer": answer_text,
        "sources": sources,
        "sub_questions": sub_questions,
        "was_decomposed": len(sub_questions) > 1,
        "blocked": False,
        "rewritten_query": rewritten_query,
        "context_texts": [c.page_content for c in all_chunks]
    }


if __name__ == "__main__":
    question = "What did Sri Ramakrishna teach about the relationship between a guru and a disciple?"
    result = answer_question(question)
    print(f"Question: {question}")
    print(f"Rewritten query: {result['rewritten_query']}")
    print(f"Sources: {result['sources']}")
    print(f"Context texts count: {len(result['context_texts'])}")
    print(f"Answer:\n{result['answer']}")