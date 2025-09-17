"""PDF ingestion helpers: render pages to images.

Supports lazy page rendering to disk (for memory efficiency) and cleanup.
"""

from pathlib import Path
from typing import List
from pdf2image import convert_from_path
from PIL import Image
import fitz
import os


def pdf_to_images(pdf_path: Path, dpi: int) -> List[Image.Image]:
    """Render all pages to PIL Images at the given DPI."""
    return convert_from_path(str(pdf_path), dpi=dpi)


def render_pages_to_disk(pdf_path: Path, out_pages_dir: Path, dpi: int) -> List[Path]:
    """Render all pages to PNG files on disk and return their paths."""
    out_pages_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    paths: List[Path] = []
    for i in range(len(doc)):
        page = doc[i]
        pix = page.get_pixmap(dpi=dpi)
        p = out_pages_dir / f"p{i+1:04d}.png"
        pix.save(str(p))
        paths.append(p)
    return paths


def cleanup_rendered_pages(out_pages_dir: Path):
    """Delete rendered page PNGs to free disk space."""
    try:
        for p in out_pages_dir.glob("*.png"):
            try:
                os.remove(p)
            except Exception:
                pass
    except Exception:
        pass


