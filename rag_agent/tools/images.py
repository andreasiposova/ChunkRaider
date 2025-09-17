"""Embedded image extraction tool using PyMuPDF.

Saves images to OUT_DIR/images/<doc-stem>/p####_img###.ext and emits a manifest
with dimensions and hashes for later alignment to captions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF


def save_embedded_images(
    pdf_path: Path,
    images_root: Path,
    min_width: int = 1,
    min_height: int = 1,
) -> List[Dict[str, Any]]:
    """Extract and save embedded images from the PDF; return manifest entries."""
    images_root.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    out_dir = images_root / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, Any]] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_images = page.get_images(full=True)
        img_counter = 0
        for img_tuple in page_images:
            xref = img_tuple[0]
            try:
                base_image = doc.extract_image(xref)
            except Exception:
                continue

            image_bytes = base_image.get("image")
            if not image_bytes:
                continue
            ext = base_image.get("ext", "png")
            width = int(base_image.get("width", 0))
            height = int(base_image.get("height", 0))

            if width < min_width or height < min_height:
                continue

            img_counter += 1
            filename = f"p{page_index+1:04d}_img{img_counter:03d}.{ext}"
            out_path = out_dir / filename
            try:
                out_path.write_bytes(image_bytes)
            except Exception:
                continue

            md5_hash = hashlib.md5(image_bytes).hexdigest()
            manifest.append(
                {
                    "document": pdf_path.name,
                    "page_index": page_index,
                    "image_index": img_counter,
                    "filename": filename,
                    "path": str(out_path),
                    "width": width,
                    "height": height,
                    "ext": ext,
                    "md5": md5_hash,
                    "xref": xref,
                    "bbox": vars(page.get_image_bbox(xref)) if hasattr(page, "get_image_bbox") else None,
                }
            )

    # Save manifest next to images for this document
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return manifest


