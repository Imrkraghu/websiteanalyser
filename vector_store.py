from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from scraper import PageData


def _chunk_text(text: str, max_tokens: int = 180, overlap: int = 40) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + max_tokens])
        if chunk.strip():
            chunks.append(chunk)
        i += max_tokens - overlap
        if max_tokens - overlap <= 0:
            break
    return chunks


@dataclass
class Chunk:
    text: str
    page_url: str
    page_title: str


class WebsiteVectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Chunk] = []

    def _ensure_model(self) -> SentenceTransformer:
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def build_from_pages(self, pages: List[PageData]) -> None:
        self.chunks = []
        for page in pages:
            if not page.text_content:
                continue
            for chunk_text in _chunk_text(page.text_content):
                self.chunks.append(
                    Chunk(
                        text=chunk_text,
                        page_url=page.url,
                        page_title=page.title or page.url,
                    )
                )

        if not self.chunks:
            self.index = None
            return

        model = self._ensure_model()
        texts = [c.text for c in self.chunks]
        embeddings = model.encode(texts, show_progress_bar=False)
        embeddings = np.asarray(embeddings, dtype="float32")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

        self.index = index

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def query(
        self, question: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        if not self.is_ready():
            return []

        model = self._ensure_model()
        q_vec = model.encode([question])
        q_vec = np.asarray(q_vec, dtype="float32")

        assert self.index is not None
        distances, indices = self.index.search(q_vec, top_k)

        results: List[Dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "score": float(dist),
                    "text": chunk.text,
                    "page_url": chunk.page_url,
                    "page_title": chunk.page_title,
                }
            )
        return results


__all__ = ["WebsiteVectorStore"]

