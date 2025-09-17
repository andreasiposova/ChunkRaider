"""Verification utilities: normalization, similarity, numeric diffs."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Dict, List, Tuple


def normalize_text(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    # remove bidi/invisible markers
    t = re.sub(r"[\u200f\u200e\u202a-\u202e]", "", t)
    # collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_numbers(text: str) -> List[str]:
    if not text:
        return []
    # Extract integers/decimals with optional separators, keep as strings
    nums = re.findall(r"[-+]?\d+[\d,\.]*", text)
    # normalize separators: 1,234.56 -> 1234.56
    cleaned = []
    for n in nums:
        c = n.replace(",", "")
        cleaned.append(c)
    return cleaned


def numbers_diff(ocr_text: str, llm_text: str) -> Tuple[List[str], List[str]]:
    o = set(extract_numbers(ocr_text))
    l = set(extract_numbers(llm_text))
    missing = sorted(list(o - l))  # present in OCR, missing in LLM
    extra = sorted(list(l - o))    # present in LLM, absent in OCR
    return missing, extra


def similarity_score(a: str, b: str) -> float:
    a_n = normalize_text(a)
    b_n = normalize_text(b)
    if not a_n and not b_n:
        return 1.0
    return SequenceMatcher(None, a_n, b_n).ratio()


def choose_span_text(llm_text: str, ocr_text: str, pm_text: str) -> Tuple[str, Dict[str, float]]:
    """Pick best span among LLM/OCR/PM using similarity triangulation.

    Returns (text, metrics) where metrics includes sim_llm_ocr, sim_llm_pm.
    """
    sim_lo = similarity_score(llm_text, ocr_text)
    sim_lp = similarity_score(llm_text, pm_text)
    sim_op = similarity_score(ocr_text, pm_text)
    # Prefer OCR+PM agreement when they are close
    if sim_op >= 0.85:
        return pm_text if len(pm_text) >= len(ocr_text) else ocr_text, {"sim_lo": sim_lo, "sim_lp": sim_lp, "sim_op": sim_op}
    # Else prefer LLM if consistent with either
    if max(sim_lo, sim_lp) >= 0.80:
        return llm_text, {"sim_lo": sim_lo, "sim_lp": sim_lp, "sim_op": sim_op}
    # Else fallback to the more similar of OCR or PM
    if sim_lo >= sim_lp:
        return ocr_text, {"sim_lo": sim_lo, "sim_lp": sim_lp, "sim_op": sim_op}
    return pm_text, {"sim_lo": sim_lo, "sim_lp": sim_lp, "sim_op": sim_op}


