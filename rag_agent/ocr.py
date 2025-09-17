"""OCR helpers using Tesseract.

Provides a simple wrapper to OCR a PIL image with a configurable language.
"""

from __future__ import annotations

from typing import Optional
from PIL import Image
import pytesseract


def ocr_image(img: Image.Image, lang: str = "heb+eng") -> str:
    """Run Tesseract OCR on a PIL image and return extracted text.

    Defaults to Hebrew+English language model. Caller may change via env/config.
    """
    try:
        text = pytesseract.image_to_string(img, lang=lang)
        return text or ""
    except Exception:
        return ""


