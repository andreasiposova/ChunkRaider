"""Layout extraction and caption pairing using PyMuPDF.

Extract text blocks and image bounding boxes, infer columns, and pair captions
to nearby images/tables based on proximity and alignment.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF


@dataclass
class BBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def center(self) -> Tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def width(self) -> float:
        return self.x1 - self.x0

    def height(self) -> float:
        return self.y1 - self.y0

    def horizontal_distance_to(self, other: "BBox") -> float:
        # distance between centers along x
        return abs(self.center()[0] - other.center()[0])

    def vertical_distance_to(self, other: "BBox") -> float:
        # distance between centers along y
        return abs(self.center()[1] - other.center()[1])


def page_text_blocks(page) -> List[Dict[str, Any]]:
    blocks = []
    for (x0, y0, x1, y1, text, *_rest) in page.get_text("blocks"):
        text = (text or "").strip()
        if not text:
            continue
        blocks.append({
            "bbox": BBox(x0, y0, x1, y1),
            "text": text,
        })
    return blocks


def page_images(page) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for info in page.get_images(full=True):
        xref = info[0]
        bbox = page.get_image_bbox(xref)
        results.append({
            "xref": xref,
            "bbox": BBox(bbox.x0, bbox.y0, bbox.x1, bbox.y1),
        })
    return results


def detect_columns(blocks: List[Dict[str, Any]], min_gap: float = 40.0) -> List[List[Dict[str, Any]]]:
    """Cluster text blocks into columns based on x centers with a simple gap heuristic."""
    if not blocks:
        return []
    # sort by x center
    blocks_sorted = sorted(blocks, key=lambda b: b["bbox"].center()[0])
    columns: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    prev_x = None
    for b in blocks_sorted:
        x = b["bbox"].center()[0]
        if prev_x is None or abs(x - prev_x) <= min_gap:
            current.append(b)
        else:
            columns.append(sorted(current, key=lambda t: t["bbox"].y0))
            current = [b]
        prev_x = x
    if current:
        columns.append(sorted(current, key=lambda t: t["bbox"].y0))
    return columns


CAPTION_PATTERNS = [
    re.compile(r"^(Figure|Fig\.?|Image)\s+\d+(?:\.\d+)*", re.IGNORECASE),
    re.compile(r"^(Table|Tbl\.?)\s+\d+(?:\.\d+)*", re.IGNORECASE),
    re.compile(r"^(איור)\s+\d+(?:\.\d+)*"),
    re.compile(r"^(טבלה)\s+\d+(?:\.\d+)*"),
]


def find_captions(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    captions = []
    for b in blocks:
        t = b["text"].strip()
        if any(p.match(t) for p in CAPTION_PATTERNS):
            captions.append(b)
    return captions


def pair_captions_with_images(captions: List[Dict[str, Any]], images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for c in captions:
        best = None
        best_dist = 1e9
        for im in images:
            # prefer same column alignment (x distance small), then vertical proximity
            xd = c["bbox"].horizontal_distance_to(im["bbox"])
            yd = c["bbox"].vertical_distance_to(im["bbox"])
            dist = xd * 2 + yd  # weight x alignment higher
            if dist < best_dist:
                best, best_dist = im, dist
        if best is not None:
            pairs.append({
                "caption": c,
                "image": best,
                "score": best_dist,
            })
    return pairs


def extract_layout_for_page(doc, page_index: int) -> Dict[str, Any]:
    page = doc[page_index]
    blocks = page_text_blocks(page)
    images = page_images(page)
    columns = detect_columns(blocks)
    captions = find_captions(blocks)
    pairs = pair_captions_with_images(captions, images)
    return {
        "blocks": [{"bbox": vars(b["bbox"]), "text": b["text"]} for b in blocks],
        "images": [{"xref": im["xref"], "bbox": vars(im["bbox"]) } for im in images],
        "columns": [[{"bbox": vars(b["bbox"]), "text": b["text"]} for b in col] for col in columns],
        "captions": [{"bbox": vars(c["bbox"]), "text": c["text"]} for c in captions],
        "pairs": [
            {
                "caption": {"bbox": vars(p["caption"]["bbox"]), "text": p["caption"]["text"]},
                "image": {"xref": p["image"]["xref"], "bbox": vars(p["image"]["bbox"]) },
                "score": p["score"],
            }
            for p in pairs
        ],
    }


