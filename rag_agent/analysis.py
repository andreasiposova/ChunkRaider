from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Dict

import fitz  # PyMuPDF


def detect_numbering_style(pdf_path: Path, max_pages: int = 10) -> Optional[Dict[str, str]]:
    """
    Heuristically detect numbering style from the first pages' text using PyMuPDF.
    Returns a dict like {"type": "zero_padded_4", "regex": "^\\d{4}(?:\\.\\d{2})*"} or None.
    """
    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return None

    pages = min(max_pages, len(doc))
    zero_padded_hits = 0
    classic_hits = 0

    zero_padded_re = re.compile(r"^\s*\d{4}(?:\.\d{2})*\b")
    classic_re = re.compile(r"^\s*\d+(?:\.\d+)*\b")

    for i in range(pages):
        try:
            text = doc[i].get_text("text")
        except Exception:
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if zero_padded_re.match(line):
                zero_padded_hits += 1
            elif classic_re.match(line):
                classic_hits += 1

    if zero_padded_hits > classic_hits and zero_padded_hits >= 3:
        return {"type": "zero_padded_4", "regex": r"^\d{4}(?:\.\d{2})*"}
    if classic_hits >= 3:
        return {"type": "classic", "regex": r"^\d+(?:\.\d+)*"}
    return None


