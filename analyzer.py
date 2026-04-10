from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

import nltk
from sklearn.feature_extraction.text import TfidfVectorizer

from scraper import CrawlResult


def _ensure_nltk() -> None:
    """Ensure required NLTK resources are available."""
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


@dataclass
class WebsiteAnalytics:
    root_url: str
    total_pages: int
    total_words: int
    total_images: int
    total_links: int
    top_keywords: List[str]
    summary: str
    topics: List[str]


def _build_tfidf_keywords(texts: List[str], top_k: int = 20) -> List[str]:
    if not texts:
        return []

    vectorizer = TfidfVectorizer(
        max_df=0.9,
        min_df=2,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X = vectorizer.fit_transform(texts)
    scores = X.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()

    ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
    return [term for term, _ in ranked[:top_k]]


def _extract_topics_from_keywords(keywords: List[str], max_topics: int = 10) -> List[str]:
    """
    Very lightweight "topics" extraction by normalising keyword phrases
    and taking the most frequent heads.
    """
    if not keywords:
        return []

    heads: List[str] = []
    for kw in keywords:
        parts = kw.split()
        if not parts:
            continue
        heads.append(parts[-1].lower())

    counts = Counter(heads)
    ranked = [word for word, _ in counts.most_common(max_topics)]
    return ranked


def _summarise_website(texts: List[str], max_sentences: int = 5) -> str:
    if not texts:
        return ""

    _ensure_nltk()
    joined = " ".join(texts)
    sentences = nltk.sent_tokenize(joined)
    if not sentences:
        return joined[:500]

    # Score sentences with TF‑IDF relative to full text.
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(sentences)
    doc_vec = X.mean(axis=0)

    import numpy as np

    scores = (X @ doc_vec.T).A1
    ranked_idx = np.argsort(scores)[::-1][:max_sentences]
    ranked_idx = sorted(set(int(i) for i in ranked_idx))

    selected = [sentences[i] for i in ranked_idx]
    return " ".join(selected)


def analyze_website(crawl_result: CrawlResult) -> WebsiteAnalytics:
    pages = crawl_result.pages
    texts = [p.text_content for p in pages if p.text_content]

    total_words = sum(p.word_count for p in pages)
    total_images = sum(p.num_images for p in pages)
    total_links = sum(p.num_links for p in pages)

    top_keywords = _build_tfidf_keywords(texts, top_k=25)
    topics = _extract_topics_from_keywords(top_keywords, max_topics=10)
    summary = _summarise_website(texts, max_sentences=5)

    return WebsiteAnalytics(
        root_url=crawl_result.root_url,
        total_pages=len(pages),
        total_words=total_words,
        total_images=total_images,
        total_links=total_links,
        top_keywords=top_keywords,
        summary=summary,
        topics=topics,
    )


__all__ = ["WebsiteAnalytics", "analyze_website"]

