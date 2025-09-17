"""PyMuPDF4LLM-based text extraction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

try:
    import pymupdf4llm as pm
except Exception:  # pragma: no cover
    pm = None


def extract_pm_text_page(pdf_path: Path, page_index: int) -> str:
    """Extract page text using pymupdf4llm if available; fallback to fitz text.

    Returns a unicode string; best-effort if tools are missing.
    """
    # Preferred: use pm.to_markdown with page_chunks and get text
    if pm is not None:
        try:
            chunks = pm.to_markdown(doc=str(pdf_path), page_chunks=True)
            if 0 <= page_index < len(chunks):
                return (chunks[page_index].get("text") or "").strip()
        except Exception:
            pass
    # Fallback: fitz plain text
    try:
        doc = fitz.open(str(pdf_path))
        if 0 <= page_index < len(doc):
            return (doc[page_index].get_text("text") or "").strip()
    except Exception:
        pass
    return ""


