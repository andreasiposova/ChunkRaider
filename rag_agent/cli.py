import sys
import os
import argparse
from pathlib import Path
"""CLI orchestration for the PDF agent.

Coordinates ingestion, numbering style detection, TOC detection,
per-page parsing, and incremental output writes.
"""

from .ingestion import pdf_to_images, render_pages_to_disk, cleanup_rendered_pages
from .context import DocumentState
from .tools.toc import detect_document_toc
from .agent import parse_pages_with_context
from .serialization import save_all, init_output_files, append_markdown_page, write_json_snapshot
from .tools.images import save_embedded_images
from .analysis import detect_numbering_style
from .layout import extract_layout_for_page
from .pm import extract_pm_text_page
from .verify import choose_span_text


def build_arg_parser() -> argparse.ArgumentParser:
    from .config import DEFAULT_DPI, DEFAULT_MODEL, DEFAULT_MAX_WORKERS, DEFAULT_TOC_SCAN_PAGES, DEFAULT_OUT_DIR
    p = argparse.ArgumentParser(description="TOC-aware PDF preprocessing agent (Markdown/JSON/XML)")
    p.add_argument("target", help="PDF file or folder to process")
    p.add_argument("--out-dir", dest="out_dir", default=str(DEFAULT_OUT_DIR), help="Output directory")
    p.add_argument("--dpi", dest="dpi", type=int, default=DEFAULT_DPI, help=f"Render DPI (default: {DEFAULT_DPI})")
    p.add_argument("--model", dest="model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    p.add_argument("--max-workers", dest="max_workers", type=int, default=DEFAULT_MAX_WORKERS, help=f"Max threads (default: {DEFAULT_MAX_WORKERS})")
    p.add_argument("--toc-scan-pages", dest="toc_scan_pages", type=int, default=DEFAULT_TOC_SCAN_PAGES, help=f"Scan first N pages for TOC (default: {DEFAULT_TOC_SCAN_PAGES})")
    return p


def process_pdf(pdf: Path, out_dir: Path, model: str, dpi: int, max_workers: int, toc_scan_pages: int):
    """Run the full pipeline on a single PDF, writing outputs incrementally."""
    print(f"\n📄 Processing {pdf.name}")
    # Efficient rendering: render pages to disk, stream to OCR/LLM, then cleanup
    print(f"🖼️ Rendering pages to disk at DPI={dpi} ...")
    pages_dir = out_dir / "pages" / pdf.stem
    page_paths = render_pages_to_disk(pdf, pages_dir, dpi=dpi)
    total_pages = len(page_paths)
    print(f"✅ Rendered {total_pages} pages → {pages_dir}")
    # Save embedded images upfront for later alignment (captions, numbering)
    images_root = out_dir / "images"
    print("🖼️ Extracting embedded images (manifest) ...")
    save_embedded_images(pdf, images_root)
    print(f"✅ Image manifest (if any): {images_root / pdf.stem / 'manifest.json'}")
    # Load image manifest for linking figures to files
    manifest_path = images_root / pdf.stem / "manifest.json"
    manifest = []
    if manifest_path.exists():
        import json as _json
        try:
            manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = []
    print("🔎 Detecting TOC candidates and extracting TOC via vision (if present) ...")
    import fitz
    shared_doc = fitz.open(str(pdf))
    # Rule-based TOC candidates using PM/OCR on up to X% of pages
    candidate_idxs = []
    try:
        candidate_idxs = __import__("rag_agent.tools.toc", fromlist=["find_toc_candidates_rule_based"]).find_toc_candidates_rule_based(str(pdf), [str(p) for p in page_paths], max_percent=0.35)
        print(f"🔎 Rule-based TOC candidates: {candidate_idxs}")
    except Exception:
        candidate_idxs = []
    toc = detect_document_toc(None, model=model, scan_pages=toc_scan_pages, max_workers=max_workers, pdf_path=str(pdf), doc=shared_doc, candidate_indices=candidate_idxs)
    print(f"✅ TOC entries detected: {len(toc) if toc else 0}")
    print("🔢 Detecting numbering style ...")
    numbering_style = detect_numbering_style(pdf)
    print(f"✅ Numbering style: {numbering_style}")
    # Attempt to infer a document id/title:
    # - doc_id from filename stem if it starts with digits (e.g., 0400, 04, 1995_04)
    # - doc_title from first page later; initialize from filename for now
    stem = pdf.stem
    import re as _re
    m = _re.match(r"^(\d[\d\.]*)", stem)
    doc_id = m.group(1) if m else None
    doc_title_guess = stem
    # Build quick TOC lookup maps for heuristic level hints during parsing
    toc_title_to_level = {}
    toc_num_to_level = {}
    try:
        for entry in toc or []:
            title = (entry.get("title") or "").strip()
            number = (entry.get("number") or "").strip() if entry.get("number") is not None else None
            # Level hint by dot-count in number if present
            if number:
                lvl = number.count(".") + 1
                toc_num_to_level[number] = lvl
            if title:
                # Do not overwrite if already set from a more specific number-based hint
                toc_title_to_level.setdefault(title, 1)
    except Exception:
        pass
    state = DocumentState(
        toc=toc,
        numbering_style=numbering_style,
        document_id=doc_id,
        document_title=doc_title_guess,
        toc_title_to_level=toc_title_to_level,
        toc_num_to_level=toc_num_to_level,
    )
    # initialize outputs
    print("🧹 Initializing output files (overwrite previous run) ...")
    init_output_files(out_dir, pdf)
    # iterative parse with incremental saves
    from .agent import json_dumps
    md_pages = []
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    trace_path = traces_dir / f"{pdf.stem}.jsonl"
    # Overwrite trace file on each run for the same document name
    try:
        if trace_path.exists():
            trace_path.unlink()
        trace_path.touch()
    except Exception:
        pass
    page_pairs = {}
    print(f"Total pages: {total_pages}")
    # Compute human-visible page labels once
    page_labels = []
    try:
        for i in range(total_pages):
            label = shared_doc[i].get_label() if hasattr(shared_doc[i], "get_label") else None
            page_labels.append(label)
    except Exception:
        page_labels = [None] * total_pages

    for page_index, page_path in enumerate(page_paths):
        print(f"\n🧩 Processing page {page_index+1}/{total_pages} ...")
        # Load image lazily from disk
        from PIL import Image as _Image
        img = _Image.open(page_path).convert("RGB")
        # per-page layout (read directly via fitz)
        layout = None
        try:
            import fitz
            doc = fitz.open(str(pdf))
            print("  🧭 Extracting layout (blocks/images/captions/pairs) ...")
            layout = extract_layout_for_page(doc, page_index)
        except Exception:
            layout = None
        # OCR + PM as baselines
        try:
            from .ocr import ocr_image
            print("  🔡 Running OCR (Tesseract) baseline ...")
            ocr_text = ocr_image(img)
            print(f"  ✅ OCR length: {len(ocr_text or '')}")
        except Exception:
            ocr_text = ""
        print("  🔡 Extracting PyMuPDF4LLM (PM) text baseline ...")
        pm_text = extract_pm_text_page(pdf, page_index)
        print(f"  ✅ PM length: {len(pm_text or '')}")
        # Minimal context first: small OCR slice + short previous tail (in state) handled by agent
        # Build minimal layout to avoid large context
        pruned_layout = None
        if isinstance(layout, dict):
            try:
                # counts
                blocks_count = len(layout.get("blocks", []) or [])
                images = [it for it in (layout.get("images", []) or []) if isinstance(it, dict) and isinstance(it.get("bbox"), dict)]
                captions = [it for it in (layout.get("captions", []) or []) if isinstance(it, dict) and isinstance(it.get("bbox"), dict)]
                # keep up to 10 caption texts
                caption_texts = []
                for it in captions:
                    t = (it.get("text") or "").strip()
                    if t:
                        caption_texts.append(t)
                    if len(caption_texts) >= 10:
                        break
                # up to 5 pairs by nearest pairing (already computed); include bbox centers only
                def _center(b):
                    return ((b["bbox"]["x0"] + b["bbox"]["x1"]) / 2.0, (b["bbox"]["y0"] + b["bbox"]["y1"]) / 2.0)
                pairs_src = [p for p in (layout.get("pairs", []) or []) if isinstance(p, dict)]
                pruned_pairs = []
                for p in pairs_src[:5]:
                    cap = p.get("caption") or {}
                    imgp = p.get("image") or {}
                    cb = cap.get("bbox") if isinstance(cap.get("bbox"), dict) else None
                    ib = imgp.get("bbox") if isinstance(imgp.get("bbox"), dict) else None
                    if cb and ib:
                        pruned_pairs.append({
                            "caption_center": _center({"bbox": cb}),
                            "image_center": _center({"bbox": ib}),
                        })
                pruned_layout = {
                    "counts": {"blocks": blocks_count, "images": len(images)},
                    "captions": caption_texts,
                    "pairs_centers": pruned_pairs,
                }
            except Exception:
                pruned_layout = None

        # Pass PM text and pruned layout; token budgeting still applies in agent
        page_contexts = [{
            "ocr_text": (ocr_text or ""),
            "pm_text": (pm_text or ""),
            "layout": pruned_layout,
        }]
        print("  🤖 LLM processing with context (TOC/last_heading/numbering/prev_tail/OCR/layout) ...")
        md, sections_tree, state = parse_pages_with_context([img], model=model, state=state, base_index=page_index, page_contexts=page_contexts)
        print(f"  ✅ LLM returned markdown chars: {len(md)}")
        if md.strip():
            # Optionally arbitrate final content per page (here we keep LLM markdown and use OCR/PM to fix spans later)
            print("  📝 Appending markdown to file ...")
            # Append visual page label (LLM-inferred) as a footer line
            try:
                visual_label = state.inferred_page_labels[page_index] if page_index < len(state.inferred_page_labels) else None
            except Exception:
                visual_label = None
            # Localize label for Hebrew documents/pages
            try:
                import re as _re
                has_hebrew = bool(_re.search(r"[\u0590-\u05FF]", (ocr_text or "") + (state.document_title or "") + md))
            except Exception:
                has_hebrew = False
            label_key = "עמוד" if has_hebrew else "Page"
            footer = f"\n\n- {label_key}: {visual_label}\n" if visual_label else ""
            append_markdown_page(out_dir, pdf, md + footer, add_separator=True)
        # Analyze markdown heading runs for merge hints (same-level headings without content in between)
        def _merge_titles_by_level_from_md(markdown_text: str):
            import re as _re
            lines = (markdown_text or "").splitlines()
            headings = []  # (idx, level, title)
            for idx, line in enumerate(lines):
                m = _re.match(r"^(#+)\s*(.+?)\s*$", line)
                if m:
                    lvl = len(m.group(1))
                    title = m.group(2).strip()
                    headings.append((idx, lvl, title))
            by_level = {}
            for hidx, (idx, lvl, title) in enumerate(headings):
                next_idx = headings[hidx + 1][0] if hidx + 1 < len(headings) else len(lines)
                # content between idx+1..next_idx-1
                has_body = False
                for j in range(idx + 1, next_idx):
                    s = lines[j].strip()
                    # Any non-empty, non-heading line counts as body
                    if s and not s.startswith("#"):
                        has_body = True
                        break
                if not has_body:
                    by_level.setdefault(lvl, set()).add(title)
            # Additionally, collect multi-line heading runs into concatenated titles by level (per page)
            concatenated_by_level = {}
            i = 0
            while i < len(headings):
                idx, lvl, title = headings[i]
                run = [title]
                j = i + 1
                while j < len(headings) and headings[j][1] == lvl:
                    # ensure there is no body between
                    seg_has_body = False
                    for k in range(headings[j-1][0] + 1, headings[j][0]):
                        s = lines[k].strip()
                        if s and not s.startswith('#'):
                            seg_has_body = True
                            break
                    if seg_has_body:
                        break
                    run.append(headings[j][2])
                    j += 1
                if len(run) > 1:
                    concatenated_by_level.setdefault(lvl, []).append(" ".join([t for t in run if t]))
                i = j
            return by_level, concatenated_by_level
            return by_level

        md_merge_titles, md_concat_titles = _merge_titles_by_level_from_md(md)
        # Keep pairs for later figure→image linking
        if isinstance(layout, dict):
            page_pairs[page_index] = layout.get("pairs", [])

        # Enrich sections with path metadata
        def _enrich_paths(nodes, id_path=None, title_path=None):
            id_path = id_path or []
            title_path = title_path or []
            enriched = []
            for n in nodes or []:
                cur_id_path = id_path + ([n.get("id")] if n.get("id") is not None else [])
                cur_title_path = title_path + ([n.get("title")] if n.get("title") else [])
                m = dict(n)
                m["path_ids"] = cur_id_path
                m["path_titles"] = cur_title_path
                m["children"] = _enrich_paths(n.get("children", []), cur_id_path, cur_title_path)
                enriched.append(m)
            return enriched

        def _deepest_path_for_page(nodes, page_idx, last_path=([], [])):
            best = last_path
            for n in nodes or []:
                path = (n.get("path_ids", []), n.get("path_titles", []))
                if page_idx in (n.get("pages") or []):
                    best = path
                child_best = _deepest_path_for_page(n.get("children", []), page_idx, path)
                if child_best[0] or child_best[1]:
                    best = child_best
            return best

        # Also annotate each section node with the LLM-inferred visual page labels
        enriched_sections = _enrich_paths(state.sections)

        # Consolidate adjacent same-level, no-content siblings (e.g., cover/title lines)
        def _merge_empty_siblings(nodes):
            merged = []
            i = 0
            while i < len(nodes or []):
                cur = dict(nodes[i])
                group = [cur]
                j = i + 1
                while j < len(nodes):
                    nxt = nodes[j]
                    same_level = (int(nxt.get("level") or -1) == int(cur.get("level") or -2))
                    emptyish = not (nxt.get("content") or nxt.get("children"))
                    no_id = nxt.get("id") is None
                    # Only merge if markdown hinted same-level empty-heading runs
                    nxt_title = (nxt.get("title") or "").strip()
                    cur_title = (cur.get("title") or "").strip()
                    lvl = int(cur.get("level") or -2)
                    # Merge if current heading is part of a markdown run (no body before the next heading)
                    hinted = cur_title in (md_merge_titles.get(lvl, set()))
                    # Also limit to nodes that include this page in their pages (when available)
                    affects_page = (page_index in (nxt.get("pages") or [])) or (page_index in (cur.get("pages") or []))
                    if same_level and emptyish and no_id and hinted and affects_page:
                        group.append(dict(nxt))
                        j += 1
                    else:
                        break
                if len(group) > 0 and not (cur.get("id")) and not (cur.get("content") or cur.get("children")):
                    # Determine target for merge: prefer the next non-empty same-level sibling, else the first of the group
                    target_idx = None
                    if j < len(nodes):
                        nxt = nodes[j]
                        if int(nxt.get("level") or -1) == int(cur.get("level") or -2):
                            target_idx = j
                    titles = [g.get("title") for g in group if g.get("title")]
                    if target_idx is not None:
                        tgt = dict(nodes[target_idx])
                        # Canonicalize to a single title by concatenation or run detection
                        lvl = int(tgt.get("level") or -1)
                        if lvl in md_concat_titles and md_concat_titles[lvl]:
                            merged_title = md_concat_titles[lvl][0]
                        else:
                            merged_title = " ".join([t for t in ([tgt.get("title")] + titles) if t]).strip()
                        if merged_title:
                            tgt["title"] = merged_title
                        # Drop any auxiliary title fields to avoid redundancy
                        tgt.pop("alt_titles", None)
                        tgt.pop("title_lines", None)
                        tgt.pop("full_title", None)
                        # Recurse into target children later
                        merged.append(tgt)
                        # Skip over group and the original target; the recursive pass will handle target children
                        i = target_idx + 1
                    else:
                        # No non-empty target; merge group into the first node and keep it
                        lvl = int(cur.get("level") or -1)
                        if lvl in md_concat_titles and md_concat_titles[lvl]:
                            cur["title"] = md_concat_titles[lvl][0]
                        else:
                            cur["title"] = " ".join([t for t in ([cur.get("title")] + titles[1:]) if t]).strip()
                        cur.pop("alt_titles", None)
                        cur.pop("title_lines", None)
                        cur.pop("full_title", None)
                        merged.append(cur)
                        i = j
                else:
                    # Recurse into children
                    cur_children = cur.get("children", [])
                    if cur_children:
                        cur["children"] = _merge_empty_siblings(cur_children)
                    merged.append(cur)
                    i += 1
            return merged

        enriched_sections = _merge_empty_siblings(enriched_sections)

        # Canonicalize titles from markdown runs: if a node appears on this page and its level has
        # a concatenated run in md_concat_titles, set its title to that run (single canonical title).
        def _apply_md_run_titles(nodes):
            updated = []
            for n in nodes or []:
                m = dict(n)
                lvl = int(m.get("level") or -1)
                pgs = m.get("pages") or []
                if (page_index in pgs) and (lvl in md_concat_titles) and md_concat_titles[lvl]:
                    run_title = md_concat_titles[lvl][0]
                    if isinstance(run_title, str) and run_title.strip():
                        m["title"] = run_title.strip()
                if m.get("children"):
                    m["children"] = _apply_md_run_titles(m.get("children"))
                updated.append(m)
            return updated

        enriched_sections = _apply_md_run_titles(enriched_sections)

        # Sanitize node content: remove heading lines that duplicate the node's title or alt_titles
        def _strip_heading_lines(nodes):
            import re as _re
            for n in nodes or []:
                content = n.get("content") or ""
                if content:
                    titles = [t for t in ([n.get("title")] + (n.get("alt_titles") or [])) if t]
                    lines = content.splitlines()
                    cleaned = []
                    for ln in lines:
                        is_heading = False
                        m = _re.match(r"^(#+)\s*(.+?)\s*$", ln.strip())
                        if m:
                            t = m.group(2).strip()
                            if t in titles:
                                is_heading = True
                        if not is_heading:
                            cleaned.append(ln)
                    n["content"] = "\n".join(cleaned).strip()
                if n.get("children"):
                    _strip_heading_lines(n.get("children"))
        _strip_heading_lines(enriched_sections)
        # Final cleanup: ensure no alt_titles/title_lines/full_title keys remain; one canonical title only
        def _cleanup_titles(nodes):
            for n in nodes or []:
                n.pop("alt_titles", None)
                n.pop("title_lines", None)
                n.pop("full_title", None)
                if n.get("children"):
                    _cleanup_titles(n.get("children"))
        _cleanup_titles(enriched_sections)
        # Prepend a synthetic root using document id/title so that path_* always include them
        root_id = state.document_id or None
        root_title = state.document_title or pdf.stem
        synthetic_root = {
            "id": root_id,
            "title": root_title,
            "level": 0,
            "content": "",
            "pages": [],
            "children": enriched_sections,
        }
        enriched_sections = [synthetic_root]
        def _annotate_visual_labels(nodes):
            for n in nodes or []:
                pages = n.get("pages") or []
                labels_visual = [state.inferred_page_labels[i] if i < len(state.inferred_page_labels) else None for i in pages]
                labels_pdf = [page_labels[i] if page_labels else None for i in pages]
                n["page_labels_visual"] = labels_visual
                n["page_labels_pdf"] = labels_pdf
                _annotate_visual_labels(n.get("children", []))
        _annotate_visual_labels(enriched_sections)

        # Link figures to images by caption proximity using layout pairs and manifest
        def _center(b):
            return ((b["bbox"]["x0"] + b["bbox"]["x1"]) / 2.0, (b["bbox"]["y0"] + b["bbox"]["y1"]) / 2.0)

        def _dist2(a, b):
            return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

        # Build per-page manifest map
        manifest_by_page = {}
        for item in manifest:
            manifest_by_page.setdefault(item.get("page_index"), []).append(item)

        # Attach section paths and image_file to figures; section paths to tables
        for f in state.figures:
            pidx = f.get("page_index")
            ids_path, titles_path = _deepest_path_for_page(enriched_sections, pidx)
            f["section_path_ids"] = ids_path
            f["section_path_titles"] = titles_path
            f["page_label_pdf"] = page_labels[pidx] if page_labels else None
            f["page_label_visual"] = (state.inferred_page_labels[pidx] if pidx < len(state.inferred_page_labels) else None)
            f.setdefault("image_file", None)
            # Try mapping via layout pairs
            pairs = page_pairs.get(pidx) or []
            caption_txt = (f.get("caption") or "").strip()
            best_item = None
            best_d2 = None
            for pr in pairs:
                cap = pr.get("caption") or {}
                imgp = pr.get("image") or {}
                cap_text = (cap.get("text") or "").strip()
                if not caption_txt or (caption_txt and cap_text and caption_txt[:20] in cap_text):
                    ic = _center(imgp)
                    # choose closest manifest image by bbox center
                    candidates = manifest_by_page.get(pidx) or []
                    for it in candidates:
                        mb = it.get("bbox")
                        if not isinstance(mb, dict):
                            continue
                        mc = ((mb.get("x0", 0) + mb.get("x1", 0)) / 2.0, (mb.get("y0", 0) + mb.get("y1", 0)) / 2.0)
                        d2 = _dist2(ic, mc)
                        if best_d2 is None or d2 < best_d2:
                            best_d2 = d2
                            best_item = it
            if best_item is not None:
                f["image_file"] = best_item.get("path")

        for t in state.tables:
            pidx = t.get("page_index")
            ids_path, titles_path = _deepest_path_for_page(enriched_sections, pidx)
            t["section_path_ids"] = ids_path
            t["section_path_titles"] = titles_path
            t["page_label_pdf"] = page_labels[pidx] if page_labels else None
            t["page_label_visual"] = (state.inferred_page_labels[pidx] if pidx < len(state.inferred_page_labels) else None)

        print("  💾 Writing JSON/XML snapshot with sections/figures/tables ...")
        jdata = {
            "document": pdf.name,
            "document_id": state.document_id,
            "document_title": (state.document_title or pdf.stem),
            "toc": toc,
            "sections": enriched_sections,
            "figures": state.figures,
            "tables": state.tables,
            # Both PDF-internal labels and LLM-inferred visual labels
            "page_labels_pdf": page_labels,
            "page_labels_visual": state.inferred_page_labels,
        }
        write_json_snapshot(out_dir, pdf, jdata)
        # append trace entry
        import json as _json
        trace_entry = {
            "page_index": page_index,
            "page_label_pdf": page_labels[page_index] if page_labels else None,
            "page_label_visual": (state.inferred_page_labels[page_index] if page_index < len(state.inferred_page_labels) else None),
            "numbering_style": state.numbering_style,
            "current_heading": state.current_heading,
            "toc_present": bool(toc),
            "layout": pruned_layout,
            "pm_text_len": len(pm_text or ""),
            "ocr_text_len": len(ocr_text or ""),
        }
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(_json.dumps(trace_entry, ensure_ascii=False) + "\n")
    # Cleanup rendered page PNGs
    print("🧹 Cleaning up rendered page images ...")
    cleanup_rendered_pages(pages_dir)
    print(f"✅ Saved outputs for {pdf.name} → {out_dir}")


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY is not set in the environment.")
        sys.exit(1)

    parser = build_arg_parser()
    args = parser.parse_args()

    target = Path(args.target)
    out_dir = Path(args.out_dir)
    model = args.model
    dpi = int(args.dpi)
    max_workers = int(args.max_workers)
    toc_scan_pages = int(args.toc_scan_pages)

    if target.is_file() and target.suffix.lower() == ".pdf":
        process_pdf(target, out_dir, model, dpi, max_workers, toc_scan_pages)
    elif target.is_dir():
        pdfs = list(target.rglob("*.pdf"))
        if not pdfs:
            print("❌ No PDF files found in the provided folder.")
            sys.exit(1)
        for pdf in pdfs:
            process_pdf(pdf, out_dir, model, dpi, max_workers, toc_scan_pages)
    else:
        print("❌ Not a valid PDF file or folder.")
        sys.exit(1)


if __name__ == "__main__":
    main()


