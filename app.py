from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import streamlit as st

from analyzer import analyze_website
from chatbot import answer_question
from pdf_export import export_chat_to_pdf
from scraper import crawl_website
from vector_store import WebsiteVectorStore


st.set_page_config(page_title="Website AI Analyzer", layout="wide")


def _init_state() -> None:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "analytics" not in st.session_state:
        st.session_state.analytics = None
    if "crawl_result" not in st.session_state:
        st.session_state.crawl_result = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history: List[Dict[str, Any]] = []
    if "website_url" not in st.session_state:
        st.session_state.website_url = ""
    if "analysis_time" not in st.session_state:
        st.session_state.analysis_time: datetime | None = None


_init_state()


st.title("Website AI Analyzer")
st.write(
    "Analyze any website, explore its content statistics, and ask questions based only on what the site actually says."
)


with st.sidebar:
    st.header("Configuration")
    default_url = st.session_state.website_url or "https://example.com"
    website_url = st.text_input("Website URL", value=default_url)
    max_pages = st.slider("Max pages to crawl", min_value=1, max_value=20, value=10)

    analyze_clicked = st.button("Analyze Website", type="primary")


def run_analysis(url: str, max_pages: int) -> None:
    if not url:
        st.error("Please enter a website URL.")
        return

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    progress_bar = st.progress(0.0, text="Starting crawl...")
    status_text = st.empty()

    def progress_callback(done: int, current_url: str, total: int) -> None:
        frac = min(1.0, max(0.0, done / float(total or 1)))
        progress_bar.progress(frac, text=f"Crawled {done}/{total} pages")
        status_text.write(f"Last crawled: {current_url}")

    with st.spinner("Crawling website and building knowledge base..."):
        crawl_result = crawl_website(url, max_pages=max_pages, progress_callback=progress_callback)

    progress_bar.progress(1.0, text="Crawling complete")

    if not crawl_result.pages:
        st.error("No pages were successfully crawled from this website.")
        return

    analytics = analyze_website(crawl_result)

    store = WebsiteVectorStore()
    store.build_from_pages(crawl_result.pages)

    st.session_state.website_url = url
    st.session_state.crawl_result = crawl_result
    st.session_state.analytics = analytics
    st.session_state.vector_store = store
    st.session_state.chat_history = []
    st.session_state.analysis_time = datetime.utcnow()

    st.success("Website analysis complete and knowledge base ready.")


if analyze_clicked:
    run_analysis(website_url, max_pages)


analytics = st.session_state.analytics
crawl_result = st.session_state.crawl_result
vector_store: WebsiteVectorStore | None = st.session_state.vector_store


tab_dashboard, tab_chat, tab_export = st.tabs(
    ["Website Analytics", "Chatbot", "Export Chat to PDF"]
)


with tab_dashboard:
    st.subheader("Website analytics dashboard")
    if analytics is None or crawl_result is None:
        st.info("Analyze a website first to see analytics.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Pages scanned", analytics.total_pages)
        col2.metric("Total words", analytics.total_words)
        col3.metric("Total images", analytics.total_images)
        col4.metric("Total links", analytics.total_links)

        st.markdown("### Website summary")
        st.write(analytics.summary or "No summary available.")

        st.markdown("### Top keywords")
        if analytics.top_keywords:
            st.write(", ".join(analytics.top_keywords))
        else:
            st.write("No keywords identified.")

        st.markdown("### Most common topics")
        if analytics.topics:
            st.write(", ".join(analytics.topics))
        else:
            st.write("No topics identified.")

        st.markdown("### Pages scanned")
        page_rows = []
        for p in crawl_result.pages:
            page_rows.append(
                {
                    "URL": p.url,
                    "Title": p.title,
                    "Words": p.word_count,
                    "Images": p.num_images,
                    "Links": p.num_links,
                }
            )
        st.dataframe(page_rows, use_container_width=True)

        st.markdown("### Internal and external links")
        internal_links = sorted({link for p in crawl_result.pages for link in p.internal_links})
        external_links = sorted({link for p in crawl_result.pages for link in p.external_links})

        col_int, col_ext = st.columns(2)
        with col_int:
            st.markdown("**Internal links**")
            for link in internal_links[:200]:
                st.write(link)
        with col_ext:
            st.markdown("**External links**")
            for link in external_links[:200]:
                st.write(link)


with tab_chat:
    st.subheader("Ask questions about this website")
    if vector_store is None or not vector_store.is_ready():
        st.info("Analyze a website first, then you can chat about its content.")
    else:
        for item in st.session_state.chat_history:
            with st.chat_message("user"):
                st.markdown(item["question"])
            with st.chat_message("assistant"):
                st.markdown(item["answer"])

        user_q = st.chat_input("Ask a question about the website...")
        if user_q:
            with st.chat_message("user"):
                st.markdown(user_q)
            with st.chat_message("assistant"):
                with st.spinner("Thinking based only on website content..."):
                    result = answer_question(user_q, vector_store)
                st.markdown(result.answer)

            st.session_state.chat_history.append(
                {
                    "question": user_q,
                    "answer": result.answer,
                    "timestamp": datetime.utcnow(),
                }
            )


with tab_export:
    st.subheader("Export analysis and chat to PDF")
    if (
        st.session_state.website_url
        and st.session_state.analytics is not None
        and st.session_state.chat_history
    ):
        if st.button("Generate PDF report"):
            analytics = st.session_state.analytics
            data = {
                "total_pages": analytics.total_pages,
                "total_words": analytics.total_words,
                "total_images": analytics.total_images,
                "total_links": analytics.total_links,
                "top_keywords": analytics.top_keywords,
                "topics": analytics.topics,
                "summary": analytics.summary,
            }

            created_at = st.session_state.analysis_time or datetime.utcnow()
            pdf_bytes = export_chat_to_pdf(
                website_url=st.session_state.website_url,
                analytics=data,
                chat_history=st.session_state.chat_history,
                created_at=created_at,
            )
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name="website_ai_analysis.pdf",
                mime="application/pdf",
            )
    else:
        st.info("Analyze a website and ask at least one question before exporting to PDF.")


