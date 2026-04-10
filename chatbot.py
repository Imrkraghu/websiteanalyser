from __future__ import annotations

from dataclasses import dataclass
from typing import List

import nltk
from sklearn.feature_extraction.text import TfidfVectorizer

from vector_store import WebsiteVectorStore


def _ensure_nltk() -> None:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)


@dataclass
class AnswerResult:
    answer: str
    used_context: List[str]


def answer_question(question: str, store: WebsiteVectorStore, max_sentences: int = 5) -> AnswerResult:
    """
    Lightweight extractive QA:
    - retrieve top chunks from FAISS
    - split into sentences
    - use TF‑IDF to pick sentences most relevant to the question
    """
    matches = store.query(question, top_k=8)
    if not matches:
        return AnswerResult(
            answer="No relevant content was found on this website for that question.",
            used_context=[],
        )

    _ensure_nltk()

    context_texts = [m["text"] for m in matches]
    full_context = " ".join(context_texts)
    sentences = nltk.sent_tokenize(full_context)

    if not sentences:
        return AnswerResult(
            answer="I could not extract meaningful sentences from the website content.",
            used_context=context_texts,
        )

    # Rank sentences by similarity to the question using TF‑IDF
    docs = [question] + sentences
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(docs)

    import numpy as np

    q_vec = X[0:1]
    s_vecs = X[1:]
    scores = (s_vecs @ q_vec.T).toarray().ravel()

    if scores.size == 0:
        selected = sentences[:max_sentences]
    else:
        ranked_idx = np.argsort(scores)[::-1][:max_sentences]
        ranked_idx = sorted(set(int(i) for i in ranked_idx))
        selected = [sentences[i] for i in ranked_idx]

    answer = " ".join(selected)
    if not answer.strip():
        answer = "I couldn't find a clear answer in the website content, but here is some relevant text: " + " ".join(
            sentences[:max_sentences]
        )

    return AnswerResult(answer=answer, used_context=context_texts)


__all__ = ["AnswerResult", "answer_question"]

