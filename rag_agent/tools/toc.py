"""TOC detection tools.

Provides page-level and document-level TOC extraction using a vision LLM.
"""
import concurrent.futures
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image
from tqdm import tqdm
from ..prompts import TOC_PROMPT
from ..llm import call_openai_json, get_img_uri
from ..config import DEBUG_LOG
from ..pm import extract_pm_text_page


def detect_toc_on_page(img: Image.Image, model: str) -> Optional[List[Dict[str, Any]]]:
    """Detect TOC entries on a single page image.

    Returns a list of {title, number, page} entries if TOC is present; otherwise None.
    """
    uri = get_img_uri(img)
    messages = [
        {"role": "system", "content": TOC_PROMPT},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]},
    ]
    try:
        data = call_openai_json(messages, model=model, max_tokens=700)
    except Exception:
        return None
    if DEBUG_LOG:
        import json as _json
        try:
            print("[DEBUG] TOC page raw data:", _json.dumps(data, ensure_ascii=False)[:1000])
        except Exception:
            pass
    if not isinstance(data, dict) or "toc" not in data:
        return None
    toc = data.get("toc")
    if not toc:
        return None
    norm: List[Dict[str, Any]] = []
    for entry in toc:
        if not isinstance(entry, dict):
            continue
        title = entry.get("title")
        number = entry.get("number")
        page_no = entry.get("page")
        if title and isinstance(title, str):
            norm.append({
                "title": title.strip(),
                "number": str(number).strip() if number not in (None, "") else None,
                "page": int(page_no) if isinstance(page_no, int) else None,
            })
    return norm or None


def _heuristic_toc_candidates(images: List[Image.Image], pdf_path: Optional[str] = None, max_pages: int = 30) -> List[int]:
    # Optional: use PyMuPDF to search text for indicators; fallback: first pages
    try:
        import fitz
        if pdf_path:
            doc = fitz.open(pdf_path)
            indicators = [
                "table of contents", "contents", "index",
                "list of figures", "list of tables", "abbreviations", "glossary",
                "תוכן העניינים", "תוכן עניינים", "עניינים", "תוכן",
                "רשימת איורים", "רשימת טבלאות", "רשימת מקורות", "קיצורים", "רשימת תרשימים",
            ]
            hits: List[int] = []
            for i in range(min(max_pages, len(doc))):
                txt = (doc[i].get_text("text") or "").lower()
                if any(ind in txt for ind in indicators):
                    hits.append(i)
            if hits:
                return hits
    except Exception:
        pass
    return list(range(min(6, len(images))))


TOC_INDICATORS = [
    # English
    "table of contents", "contents", "index", "list of figures", "list of tables", "abbreviations", "glossary",
    # Hebrew
    "תוכן העניינים", "תוכן עניינים", "עניינים", "תוכן", "רשימת איורים", "רשימת טבלאות", "רשימת מקורות", "קיצורים", "רשימת תרשימים",
]


def find_toc_candidates_rule_based(pdf_path: str, page_paths: Optional[List[str]], max_percent: float = 0.3) -> List[int]:
    """Find TOC candidate pages by scanning early pages with PyMuPDF4LLM and OCR as fallback.

    Returns a list of 0-based page indices that likely contain TOC headings.
    """
    import fitz
    doc = fitz.open(pdf_path)
    total = len(doc)
    scan_upto = max(1, int(total * max_percent))
    candidates: List[int] = []
    for i in range(min(scan_upto, total)):
        # First try PyMuPDF4LLM
        txt = (extract_pm_text_page(Path(pdf_path), i) or "").lower()
        hit = any(ind in txt for ind in TOC_INDICATORS)
        if not hit and page_paths:
            # Fallback OCR
            try:
                from PIL import Image as _Image
                from ..ocr import ocr_image
                img = _Image.open(page_paths[i]).convert("RGB")
                ocr = (ocr_image(img) or "").lower()
                hit = any(ind in ocr for ind in TOC_INDICATORS)
            except Exception:
                hit = False
        if hit:
            candidates.append(i)
    return candidates


def detect_document_toc(
    images: Optional[List[Image.Image]] = None,
    model: str = "gpt-4o",
    scan_pages: int = 8,
    max_workers: int = 4,
    pdf_path: Optional[str] = None,
    doc: Optional[Any] = None,
    dpi: int = 200,
    candidate_indices: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Detect TOC by first finding candidate pages heuristically, then calling vision only on candidates.

    If images is None, uses PyMuPDF doc to render candidate pages on the fly at the provided dpi.
    """
    total = len(images) if images is not None else (len(doc) if doc is not None else 0)
    dummy_images = [None] * total if images is None else images
    if candidate_indices is not None and len(candidate_indices) > 0:
        candidates = candidate_indices
    else:
        candidates = _heuristic_toc_candidates(dummy_images, pdf_path=pdf_path, max_pages=scan_pages)
    if not candidates:
        return []

    toc_results: Dict[int, Optional[List[Dict[str, Any]]]] = {i: None for i in candidates}

    with concurrent.futures.ThreadPoolExecutor(min(len(candidates), max_workers)) as pool:
        futures = {}
        for i in candidates:
            if images is not None:
                img = images[i]
            else:
                # render candidate page using fitz
                try:
                    page = doc[i]  # doc is required when images is None
                    pix = page.get_pixmap(dpi=dpi)
                    from PIL import Image as _Image
                    img = _Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                except Exception:
                    continue
            futures[pool.submit(detect_toc_on_page, img, model)] = i
        for f in concurrent.futures.as_completed(futures):
            idx = futures[f]
            try:
                toc_results[idx] = f.result()
            except Exception:
                toc_results[idx] = None

    # Prefer the earliest page with non-empty TOC
    for i in sorted(toc_results.keys()):
        if toc_results[i]:
            return toc_results[i] or []
    return []


