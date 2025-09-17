import json
from pathlib import Path
from typing import Any, Dict
import xmltodict


def ensure_out_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_all(out_dir: Path, pdf: Path, md: str, jdata: Dict[str, Any]):
    ensure_out_dir(out_dir)
    stem = pdf.stem
    (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(json.dumps(jdata, ensure_ascii=False, indent=2), encoding="utf-8")
    xml_text = xmltodict.unparse({"document": jdata}, pretty=True)
    (out_dir / f"{stem}.xml").write_text(xml_text, encoding="utf-8")


def init_output_files(out_dir: Path, pdf: Path):
    ensure_out_dir(out_dir)
    stem = pdf.stem
    # Always overwrite previous outputs if present
    (out_dir / f"{stem}.md").write_text("", encoding="utf-8")
    # initialize empty JSON + XML
    empty = {
        "document": pdf.name,
        "document_id": None,
        "document_title": stem,
        "toc": [],
        "sections": [],
        "page_labels_pdf": [],
        "page_labels_visual": [],
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(empty, ensure_ascii=False, indent=2), encoding="utf-8")
    xml_text = xmltodict.unparse({"document": empty}, pretty=True)
    (out_dir / f"{stem}.xml").write_text(xml_text, encoding="utf-8")


def append_markdown_page(out_dir: Path, pdf: Path, page_markdown: str, add_separator: bool = True):
    stem = pdf.stem
    md_path = out_dir / f"{stem}.md"
    sep = "\n\n---\n\n" if add_separator else "\n\n"
    with md_path.open("a", encoding="utf-8") as f:
        f.write(page_markdown.strip())
        f.write(sep)


def write_json_snapshot(out_dir: Path, pdf: Path, jdata: Dict[str, Any]):
    stem = pdf.stem
    (out_dir / f"{stem}.json").write_text(json.dumps(jdata, ensure_ascii=False, indent=2), encoding="utf-8")
    xml_text = xmltodict.unparse({"document": jdata}, pretty=True)
    (out_dir / f"{stem}.xml").write_text(xml_text, encoding="utf-8")


