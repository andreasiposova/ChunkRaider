"""Core agent logic for page parsing and section tree building.

Functions here orchestrate the per-page LLM calls, maintain a hierarchical
sections tree, and annotate nodes with source page indices.
"""

from typing import Any, Dict, List, Optional, Tuple
from PIL import Image
from .context import DocumentState
import re
from .prompts import CONTENT_PROMPT, CONTENT_PROMPT_MINIMAL
from .llm import call_openai_json, get_img_uri, estimate_chat_tokens
from .verify import similarity_score, numbers_diff


def _ensure_node_at_level(root: List[Dict[str, Any]], heading: Dict[str, Any]) -> Dict[str, Any]:
    """Find or create a node in the sections tree for a heading.

    Supports dotted ids (e.g., "4.1.2") and non-dotted titles/levels.
    Returns the node dict from the tree.
    """
    hid = heading.get("id")
    level = int(heading.get("level") or 1)
    title = (heading.get("title") or "").strip()

    if hid and "." in hid:
        parts = hid.split(".")
        current_level_nodes = root
        path_so_far = []
        node = None
        for idx, part in enumerate(parts):
            path_so_far.append(part)
            part_id = ".".join(path_so_far)
            implied_level = idx + 1
            found = None
            for n in current_level_nodes:
                if n.get("id") == part_id:
                    found = n
                    break
            if not found:
                found = {
                    "id": part_id,
                    "title": title if idx == len(parts) - 1 else title or part_id,
                    "level": implied_level,
                    "content": "",
                    "pages": [],
                    "children": [],
                }
                current_level_nodes.append(found)
            node = found
            current_level_nodes = found.setdefault("children", [])
        return node  # type: ignore[return-value]

    def traverse_to_level(lst: List[Dict[str, Any]], lvl: int) -> List[Dict[str, Any]]:
        if lvl == 1:
            return lst
        current = lst
        depth = 1
        parent = None
        while depth < lvl:
            if not current:
                synth = {"id": None, "title": "", "level": depth, "content": "", "pages": [], "children": []}
                if parent is None:
                    lst.append(synth)
                else:
                    parent.setdefault("children", []).append(synth)
                parent = synth
                current = synth.setdefault("children", [])
            else:
                parent = current[-1]
                current = parent.setdefault("children", [])
            depth += 1
        return current

    target_list = traverse_to_level(root, level)

    if hid is not None:
        for n in target_list:
            if n.get("id") == hid:
                return n
    for n in target_list:
        if (n.get("title") or "").strip() == title and int(n.get("level") or 0) == level:
            return n
    node = {"id": hid, "title": title, "level": level, "content": "", "pages": [], "children": []}
    target_list.append(node)
    return node


def _add_content_to_sections_tree(
    sections: List[Dict[str, Any]],
    headings: List[Dict[str, Any]],
    markdown: str,
    page_index: int,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Attach markdown content segments to their corresponding headings.

    Splits the page markdown into (heading, content) segments and assigns each
    segment under the matching heading node (by title/level and/or id).
    Falls back to attaching the whole markdown to the last heading if no splits found.
    Returns updated sections and the last heading encountered.
    """
    # Find markdown heading lines and slice content between them
    pattern = re.compile(r"^(#+)\s*(.+?)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(markdown or ""))
    segments: List[Tuple[int, str, str]] = []  # (level, title, content)
    if matches:
        for i, m in enumerate(matches):
            lvl = len(m.group(1))
            title = (m.group(2) or "").strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
            content = (markdown[start:end] or "").strip()
            segments.append((lvl, title, content))
    last_heading: Optional[Dict[str, Any]] = None

    # Helper to find a heading dict from model headings by title (or id prefix in title)
    def _match_heading(seg_level: int, seg_title: str) -> Dict[str, Any]:
        # exact title + level match
        for h in headings or []:
            if int(h.get("level") or 0) == seg_level and (h.get("title") or "").strip() == seg_title:
                return h
        # id prefix in title (e.g., "040112 ...") + level match
        for h in headings or []:
            hid = (h.get("id") or "").strip()
            if hid and int(h.get("level") or 0) == seg_level and seg_title.startswith(hid):
                return h
        # fallback: build from the seg itself
        return {"id": None, "title": seg_title, "level": seg_level}

    if segments:
        for seg_level, seg_title, seg_body in segments:
            hdict = _match_heading(seg_level, seg_title)
            node = _ensure_node_at_level(sections, hdict)
            node["content"] = (node.get("content") or "") + ("\n\n" if node.get("content") else "") + seg_body
            pages_list = node.setdefault("pages", [])
            if page_index not in pages_list:
                pages_list.append(page_index)
            last_heading = {"id": node.get("id"), "title": node.get("title"), "level": node.get("level")}
        return sections, last_heading

    # No segments detected; revert to previous behavior
    attach_node = None
    for h in headings or []:
        node = _ensure_node_at_level(sections, h)
        attach_node = node
        last_heading = {"id": node.get("id"), "title": node.get("title"), "level": node.get("level")}
    if attach_node is None:
        if sections:
            attach_node = sections[-1]
        else:
            misc = {"id": None, "title": "Document", "level": 1, "content": "", "pages": [], "children": []}
            sections.append(misc)
            attach_node = misc
    attach_node["content"] = (attach_node.get("content") or "") + ("\n\n" if attach_node.get("content") else "") + (markdown or "").strip()
    pages_list = attach_node.setdefault("pages", [])
    if page_index not in pages_list:
        pages_list.append(page_index)
    return sections, last_heading


def parse_pages_with_context(
    images: List[Image.Image],
    model: str,
    state: DocumentState,
    base_index: int = 0,
    page_contexts: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, List[Dict[str, Any]], DocumentState]:
    """Parse one or more page images with context and update state.

    Note: When used by the CLI, this is typically called with a single image
    along with an absolute page index offset handled by the caller.
    """
    md_pages: List[str] = []
    for page_index, img in enumerate(images):
        uri = get_img_uri(img)
        # page_index here is relative to the provided images list (often size 1)
        # The CLI will pass an absolute base index via a wrapper; to avoid confusion,
        # callers should pass a single image at a time with page_base_index set in the wrapper.
        abs_index = base_index + page_index
        ctx = (page_contexts[page_index] if page_contexts and page_index < len(page_contexts) else {}) or {}
        # Keep OCR short to avoid overloading context
        ocr_text = ctx.get("ocr_text") or ""
        if isinstance(ocr_text, str) and len(ocr_text) > 4000:
            ocr_text = ocr_text[:4000]
        # Include PyMuPDF4LLM extracted text (may resemble markdown)
        pm_text = ctx.get("pm_text") or ""
        if isinstance(pm_text, str) and len(pm_text) > 4000:
            pm_text = pm_text[:4000]
        layout = ctx.get("layout") or None
        # Optionally downsample layout to essentials
        if isinstance(layout, dict):
            layout = {
                "blocks": layout.get("blocks", [])[:100],
                "images": layout.get("images", [])[:50],
                "captions": layout.get("captions", [])[:50],
                "pairs": layout.get("pairs", [])[:50],
            }
        # Provide previous page's inferred visual label if known
        known_prev_visual_label = None
        try:
            if abs_index > 0 and abs_index - 1 < len(state.inferred_page_labels):
                known_prev_visual_label = state.inferred_page_labels[abs_index - 1]
        except Exception:
            known_prev_visual_label = None

        user_payload = {
            "toc": state.toc,
            "last_heading": state.current_heading,
            "numbering_style": state.numbering_style,
            "page_index": abs_index,
            "previous_tail": state.previous_tail,
            "ocr_text": ocr_text,
            "pm_text": pm_text,
            "known_prev_visual_label": known_prev_visual_label,
            "layout": layout,
        }
        messages = [
            {"role": "system", "content": CONTENT_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json_dumps(user_payload)},
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            },
        ]
        # Token budgeting: keep prompt under budget and size output accordingly
        prompt_tokens = 0
        try:
            prompt_tokens = estimate_chat_tokens(messages, model)
        except Exception:
            prompt_tokens = 0
        target_budget = 6000
        safety = 500
        remaining = max(256, target_budget - prompt_tokens - safety)
        max_out = min(1500, remaining)
        try:
            data = call_openai_json(messages, model=model, max_tokens=max_out)
        except Exception:
            data = {"headings": [], "markdown": ""}
        # Fallback minimal pass if no markdown came back
        if not (data.get("markdown") or "").strip():
            fallback_messages = [
                {"role": "system", "content": CONTENT_PROMPT_MINIMAL},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                },
            ]
            try:
                data2 = call_openai_json(fallback_messages, model=model, max_tokens=min(1000, max_out))
                if (data2.get("markdown") or "").strip():
                    data = data2
            except Exception:
                pass
        # Debug print
        try:
            from .config import DEBUG_LOG
            if DEBUG_LOG:
                import json as _json
                print("[DEBUG] Page", abs_index, "model JSON:", _json.dumps(data, ensure_ascii=False)[:1200])
        except Exception:
            pass
        headings = data.get("headings") or []
        # Normalize multi-line headings from model: prefer concatenated title if title_lines provided
        try:
            norm_headings = []
            for h in headings:
                if isinstance(h, dict) and h.get("title_lines") and not h.get("title"):
                    h["title"] = " ".join([t for t in h.get("title_lines") if isinstance(t, str)])
                norm_headings.append(h)
            headings = norm_headings
        except Exception:
            pass

        # Merge consecutive same-level headings when markdown shows a heading run with no body between
        try:
            import re as _re
            lines = (data.get("markdown") or "").splitlines()
            md_heads = []  # (idx, level, title)
            for li, line in enumerate(lines):
                m = _re.match(r"^(#+)\s*(.+?)\s*$", line)
                if m:
                    md_heads.append((li, len(m.group(1)), m.group(2).strip()))
            # Detect runs at same level with no non-heading content between
            runs = []  # list of (start_idx_in_md_heads, count, level, titles[])
            k = 0
            while k < len(md_heads):
                i_line, lvl, title = md_heads[k]
                run_titles = [title]
                end = k + 1
                while end < len(md_heads) and md_heads[end][1] == lvl:
                    # Check body between md_heads[end-1] and md_heads[end]
                    prev_line = md_heads[end - 1][0]
                    cur_line = md_heads[end][0]
                    has_body = False
                    for jj in range(prev_line + 1, cur_line):
                        s = lines[jj].strip()
                        if s and not s.startswith('#'):
                            has_body = True
                            break
                    if has_body:
                        break
                    run_titles.append(md_heads[end][2])
                    end += 1
                if len(run_titles) > 1:
                    runs.append((k, end - k, lvl, run_titles))
                k = end
            if runs:
                # Rebuild headings by collapsing runs in order; assume model heading order matches markdown order
                new_heads = []
                h_idx = 0
                r_idx = 0
                while h_idx < len(headings):
                    h = headings[h_idx]
                    if r_idx < len(runs):
                        _, r_count, r_lvl, r_titles = runs[r_idx]
                        # Check if we have at least r_count headings ahead with same level
                        ok = True
                        if h.get('level') != r_lvl:
                            ok = False
                        else:
                            for off in range(1, r_count):
                                if h_idx + off >= len(headings) or headings[h_idx + off].get('level') != r_lvl:
                                    ok = False
                                    break
                        if ok:
                            merged = dict(h)
                            merged['title'] = " ".join([t for t in r_titles if t])
                            new_heads.append(merged)
                            h_idx += r_count
                            r_idx += 1
                            continue
                    new_heads.append(h)
                    h_idx += 1
                headings = new_heads
        except Exception:
            pass
        markdown = (data.get("markdown") or "").strip()
        # Capture/normalize document title/id from earliest page content if available
        try:
            if state.document_title in (None, ""):
                # Heuristic: if a single H1 is present on early pages, treat as document title
                top_h1 = next((h for h in headings if int(h.get("level") or 0) == 1), None)
                if top_h1 and (abs_index == 0 or abs_index == 1):
                    state.document_title = (top_h1.get("title") or state.document_title)
            # Accumulate possible alt document titles from cover/title pages
            if abs_index <= 2:
                cover_titles = [
                    (h.get("title") or "").strip()
                    for h in (headings or [])
                    if int(h.get("level") or 0) == 1 and (h.get("title") or "").strip()
                ]
                for t in cover_titles:
                    if t and t != state.document_title and t not in state.document_alt_titles:
                        state.document_alt_titles.append(t)
            if state.document_id in (None, ""):
                # Prefer a numeric heading id like '04' or '0400' as document id if on first page
                if abs_index == 0:
                    hid = (headings[0].get("id") if headings else None)
                    if isinstance(hid, str) and hid.strip():
                        state.document_id = hid.strip()
        except Exception:
            pass
        # Aggregate figures and tables if provided by the model
        figs = data.get("figures") or []
        tbls = data.get("tables") or []
        if figs:
            state.figures.extend(figs)
        if tbls:
            state.tables.extend(tbls)
        if markdown:
            md_pages.append(markdown)
        # Adaptive level completion using TOC/numbering hints (soft hints only):
        # - If a heading has a dotted numeric id, derive a suggested level from dot count (e.g., 4.1.1 -> 3)
        # - If the heading title/number appears in TOC maps, use that as a suggested level
        # We DO NOT override a valid model-provided level; we only fill when missing/invalid.
        try:
            norm = []
            for h in (headings or []):
                hid = h.get("id")
                ttl = (h.get("title") or "").strip()
                current_lvl = h.get("level")
                suggested = None
                # Number-based hint: dot count
                if isinstance(hid, str) and "." in hid:
                    suggested = hid.count(".") + 1
                # TOC number-based mapping (exact match)
                if suggested is None and isinstance(hid, str) and hid in (state.toc_num_to_level or {}):
                    suggested = state.toc_num_to_level[hid]
                # TOC title-based mapping (fallback)
                if suggested is None and ttl and ttl in (state.toc_title_to_level or {}):
                    suggested = state.toc_title_to_level[ttl]
                # Only apply if model did not provide a usable level
                try:
                    valid_model_lvl = isinstance(current_lvl, int) and current_lvl > 0
                except Exception:
                    valid_model_lvl = False
                if not valid_model_lvl and suggested is not None:
                    try:
                        h["level"] = int(suggested)
                    except Exception:
                        pass
                norm.append(h)
            headings = norm
        except Exception:
            pass
        # If this page contains a pure cover/title set (multiple H1s, body equals titles), treat as a single cover node
        try:
            h1_titles = [ (h.get("title") or "").strip() for h in (headings or []) if int(h.get("level") or 0) == 1 ]
            is_cover_like = (abs_index <= 2) and len(h1_titles) >= 2
            body_no_extra = False
            if is_cover_like:
                stripped_body = re.sub(r"[#\s]+", "", markdown)
                stripped_titles = re.sub(r"\s+", "", "\n".join(h1_titles))
                body_no_extra = len(stripped_body.replace(re.sub(r"[#\s]+", "", "\n".join([f"# {t}" for t in h1_titles])), "")) < 32
            if is_cover_like and body_no_extra:
                # Collapse to one node with first title; stash others as alt_titles
                cover_title = h1_titles[0]
                headings = [{"id": None, "title": cover_title, "level": 1}]
                markdown = "\n".join([f"# {t}" for t in h1_titles if t])
        except Exception:
            pass

        state.sections, state.current_heading = _add_content_to_sections_tree(
            state.sections, headings, markdown, abs_index
        )
        # Capture inferred page label if provided by the model
        inferred_label = data.get("page_label") if isinstance(data, dict) else None
        # Expand list if needed
        while len(state.inferred_page_labels) <= abs_index:
            state.inferred_page_labels.append(None)
        if inferred_label:
            state.inferred_page_labels[abs_index] = inferred_label
        # Simple verification and optional retry with disagreements
        ctx_ocr = (user_payload.get("ocr_text") or "")
        sim = similarity_score(ctx_ocr, markdown)
        miss_nums, extra_nums = numbers_diff(ctx_ocr, markdown)
        try:
            from .config import DEBUG_LOG
            if DEBUG_LOG:
                print(f"[DEBUG] Page {abs_index} sim={sim:.3f} miss_nums={miss_nums[:5]} extra_nums={extra_nums[:5]}")
        except Exception:
            pass
        # Retry only when needed: extremely low similarity or missing headings entirely
        headings_present = bool(headings)
        needs_retry = (sim < 0.3) or (not headings_present)
        if needs_retry:
            retry_payload = {
                "issues": {
                    "similarity": sim,
                    "missing_numbers": miss_nums[:10],
                    "extra_numbers": extra_nums[:10],
                },
                "instruction": "Re-check only the mismatched parts against the image. The image is the source of truth; do not copy OCR mistakes. Return the full corrected JSON again.",
            }
            retry_messages = [
                {"role": "system", "content": CONTENT_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json_dumps({"context": user_payload, "verification": retry_payload})},
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                },
            ]
            try:
                data2 = call_openai_json(retry_messages, model=model, max_tokens=1200)
                headings2 = data2.get("headings") or []
                markdown2 = (data2.get("markdown") or "").strip()
                if similarity_score(ctx_ocr, markdown2) > sim:
                    headings = headings2
                    markdown = markdown2
                    figs2 = data2.get("figures") or []
                    tbls2 = data2.get("tables") or []
                    if figs2:
                        state.figures.extend(figs2)
                    if tbls2:
                        state.tables.extend(tbls2)
                    if markdown2:
                        md_pages[-1] = markdown2
                    state.sections, state.current_heading = _add_content_to_sections_tree(
                        state.sections, headings2, markdown2, abs_index
                    )
            except Exception:
                pass
        # Update previous_tail from the last non-empty line of markdown
        last_non_empty = None
        for line in reversed(markdown.splitlines()):
            if line.strip():
                last_non_empty = line.strip()
                break
        state.previous_tail = last_non_empty
    full_md = "\n\n---\n\n".join(md_pages)
    return full_md, state.sections, state


def json_dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


