import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

from urllib.parse import urljoin, urldefrag, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


@dataclass
class PageData:
    url: str
    title: str
    meta_description: str
    text_content: str
    word_count: int
    num_images: int
    num_links: int
    internal_links: List[str] = field(default_factory=list)
    external_links: List[str] = field(default_factory=list)


@dataclass
class CrawlResult:
    root_url: str
    pages: List[PageData]


Headers = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    )
}


def normalize_url(base_url: str, link: str) -> Optional[str]:
    if not link:
        return None

    # Remove fragments and resolve relative URLs
    absolute = urljoin(base_url, link)
    absolute, _ = urldefrag(absolute)

    parsed = urlparse(absolute)
    if parsed.scheme not in {"http", "https"}:
        return None

    # Normalize by removing trailing slash
    normalized = parsed._replace(path=re.sub(r"/+$", "", parsed.path)).geturl()
    return normalized


def is_internal(root_netloc: str, url: str) -> bool:
    return urlparse(url).netloc == root_netloc


def extract_page_data(url: str) -> Optional[PageData]:
    try:
        resp = requests.get(url, headers=Headers, timeout=15)
        resp.raise_for_status()
    except Exception:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()

    title = (soup.title.string or "").strip() if soup.title else ""

    meta_desc_tag = soup.find("meta", attrs={"name": "description"})
    meta_description = meta_desc_tag.get("content", "").strip() if meta_desc_tag else ""

    body = soup.body or soup
    text = body.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    word_count = len(text.split())

    images = soup.find_all("img")
    links = soup.find_all("a", href=True)

    internal_links: List[str] = []
    external_links: List[str] = []

    root_netloc = urlparse(url).netloc
    for a in links:
        href = a.get("href")
        normalized = normalize_url(url, href)
        if not normalized:
            continue
        if is_internal(root_netloc, normalized):
            internal_links.append(normalized)
        else:
            external_links.append(normalized)

    return PageData(
        url=url,
        title=title,
        meta_description=meta_description,
        text_content=text,
        word_count=word_count,
        num_images=len(images),
        num_links=len(links),
        internal_links=sorted(set(internal_links)),
        external_links=sorted(set(external_links)),
    )


def crawl_website(
    root_url: str,
    max_pages: int = 20,
    progress_callback: Optional[Callable[[int, str, int], None]] = None,
) -> CrawlResult:
    """
    Breadth-first crawl limited to `max_pages` internal pages.

    progress_callback: optional callable (pages_crawled, current_url, max_pages)
    """
    if not root_url.startswith(("http://", "https://")):
        root_url = "https://" + root_url

    parsed_root = urlparse(root_url)
    root_netloc = parsed_root.netloc
    root_url = normalize_url(root_url, "/") or root_url

    visited: Set[str] = set()
    content_hashes: Set[int] = set()
    pages: List[PageData] = []

    queue: deque[str] = deque([root_url])

    use_tqdm = progress_callback is None
    pbar = tqdm(total=max_pages, desc="Crawling", unit="page") if use_tqdm else None

    try:
        while queue and len(pages) < max_pages:
            current = queue.popleft()
            if current in visited:
                continue

            visited.add(current)
            page_data = extract_page_data(current)
            if not page_data:
                if progress_callback:
                    progress_callback(len(pages), current, max_pages)
                if pbar:
                    pbar.update(1)
                continue

            content_hash = hash(page_data.text_content)
            if content_hash in content_hashes:
                # skip duplicate content pages
                if progress_callback:
                    progress_callback(len(pages), current, max_pages)
                if pbar:
                    pbar.update(1)
                continue

            content_hashes.add(content_hash)
            pages.append(page_data)

            # Enqueue new internal links
            for link in page_data.internal_links:
                if len(pages) + len(queue) >= max_pages:
                    break
                if link not in visited:
                    if is_internal(root_netloc, link):
                        queue.append(link)

            if progress_callback:
                progress_callback(len(pages), current, max_pages)
            if pbar:
                pbar.update(1)
    finally:
        if pbar:
            pbar.close()

    return CrawlResult(root_url=root_url, pages=pages)


__all__ = ["PageData", "CrawlResult", "crawl_website"]

