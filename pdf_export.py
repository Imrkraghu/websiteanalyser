from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from fpdf import FPDF


def _clean_for_pdf(text: str) -> str:
    replacements = {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "•": "-",
        "…": "...",
        "\u00a0": " ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "ignore").decode("latin-1")


def export_chat_to_pdf(
    website_url: str,
    analytics: Dict[str, Any],
    chat_history: List[Dict[str, Any]],
    created_at: datetime,
) -> bytes:
    """
    Returns PDF document as raw bytes suitable for Streamlit download_button.
    """
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Website AI Analysis Report", ln=True, align="C")

    pdf.ln(6)
    pdf.set_font("Arial", size=11)
    pdf.cell(0, 8, f"Website URL: { _clean_for_pdf(website_url) }", ln=True)
    pdf.cell(0, 8, f"Generated at: {created_at.isoformat(sep=' ', timespec='seconds')}", ln=True)

    pdf.ln(5)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Website Analytics", ln=True)

    pdf.set_font("Arial", size=10)
    pdf.cell(0, 7, f"Total pages scanned: {analytics.get('total_pages', 0)}", ln=True)
    pdf.cell(0, 7, f"Total words: {analytics.get('total_words', 0)}", ln=True)
    pdf.cell(0, 7, f"Total images: {analytics.get('total_images', 0)}", ln=True)
    pdf.cell(0, 7, f"Total links: {analytics.get('total_links', 0)}", ln=True)

    top_keywords = analytics.get("top_keywords") or []
    topics = analytics.get("topics") or []
    summary = analytics.get("summary") or ""

    if top_keywords:
        pdf.ln(4)
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 7, "Top keywords:", ln=True)
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 6, _clean_for_pdf(", ".join(top_keywords)))

    if topics:
        pdf.ln(2)
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 7, "Most common topics:", ln=True)
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 6, _clean_for_pdf(", ".join(topics)))

    if summary:
        pdf.ln(4)
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 7, "Website summary:", ln=True)
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 6, _clean_for_pdf(summary))

    pdf.add_page()
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "Chat Conversation", ln=True)

    pdf.set_font("Arial", size=10)
    for item in chat_history:
        question = _clean_for_pdf(str(item.get("question", "")))
        answer = _clean_for_pdf(str(item.get("answer", "")))
        ts = item.get("timestamp")
        ts_str = ts.isoformat(sep=" ", timespec="seconds") if hasattr(ts, "isoformat") else str(ts)

        pdf.ln(3)
        pdf.set_font("Arial", "B", 10)
        pdf.multi_cell(0, 6, f"[{ts_str}] Q: {question}")
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 6, f"A: {answer}")

    # Return as raw bytes
    raw = pdf.output(dest="S").encode("latin-1")
    return raw


__all__ = ["export_chat_to_pdf"]

