"""Post-process JSON sections to align titles and content from markdown.

Usage:
  python -m rag_agent.tools.align_from_markdown --json /outputs/<stem>.json --md /outputs/<stem>.md --write

This script:
  - Parses the markdown into heading segments (level/title → content until next heading)
  - Merges consecutive same-level headings with no body into one canonical title
  - Finds matching section nodes in the JSON (exact title/level or id-prefix)
  - Assigns the segment content to the matched node (replacing previous content)
  - Optionally removes empty duplicate sibling headings within runs
  - Preserves all other metadata (ids, pages, labels, children)
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Dict, List, Tuple, Any


HeadingSeg = Tuple[int, str, str]  # (level, title, body)


def parse_markdown_segments(md: str) -> List[HeadingSeg]:
    pattern = re.compile(r"^(#+)\s*(.+?)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(md or ""))
    segs: List[HeadingSeg] = []
    if not matches:
        return segs
    for i, m in enumerate(matches):
        lvl = len(m.group(1))
        title = (m.group(2) or "").strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        body = (md[start:end] or "").strip()
        segs.append((lvl, title, body))
    return segs


def merge_same_level_runs(segs: List[HeadingSeg]) -> List[HeadingSeg]:
    """Merge consecutive same-level headings where there is no body between them."""
    if not segs:
        return segs
    merged: List[HeadingSeg] = []
    i = 0
    while i < len(segs):
        lvl, title, body = segs[i]
        titles = [title]
        final_body = body
        j = i + 1
        while j < len(segs) and segs[j][0] == lvl and (final_body.strip() == ""):
            # no body between i and j means current body is empty
            titles.append(segs[j][1])
            final_body = segs[j][2]
            j += 1
        merged_title = " ".join([t for t in titles if t]).strip()
        merged.append((lvl, merged_title, final_body))
        i = j
    return merged


def split_markdown_pages(md: str) -> List[str]:
    # Separator inserted by pipeline is "\n\n---\n\n"; be tolerant to variants
    parts = re.split(r"\n-{3,}\n", md or "")
    return [p.strip() for p in parts]


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def index_sections_by_title_and_id(sections: List[Dict[str, Any]]) -> Dict[Tuple[int, str], Dict[str, Any]]:
    idx: Dict[Tuple[int, str], Dict[str, Any]] = {}
    def walk(nodes: List[Dict[str, Any]]):
        for n in nodes or []:
            lvl = int(n.get("level") or 0)
            ttl = normalize(n.get("title") or "")
            if ttl:
                idx[(lvl, ttl)] = n
            if n.get("children"):
                walk(n.get("children"))
    walk(sections)
    return idx


def assign_segments_to_json(sections: List[Dict[str, Any]], segs: List[HeadingSeg]) -> None:
    """Attach each segment body to the best-matching node, updating titles if needed."""
    idx = index_sections_by_title_and_id(sections)

    def find_or_create(parent_stack: List[Dict[str, Any]], lvl: int, title: str) -> Dict[str, Any]:
        key = (lvl, normalize(title))
        if key in idx:
            return idx[key]
        # try id-prefix matching: find node at level with id prefix in title
        def walk(nodes: List[Dict[str, Any]]) -> Dict[str, Any] | None:
            for n in nodes or []:
                if int(n.get("level") or 0) == lvl:
                    hid = (n.get("id") or "").strip()
                    if hid and normalize(title).startswith(hid):
                        return n
                m = walk(n.get("children", [])) if n.get("children") else None
                if m is not None:
                    return m
            return None
        n = walk(sections)
        if n is not None:
            # update title to canonical merged title
            n["title"] = title
            idx[(lvl, normalize(title))] = n
            return n
        # fallback: create under the appropriate parent by level
        # build parent path from parent_stack to desired level
        while parent_stack and int(parent_stack[-1].get("level") or 0) >= lvl:
            parent_stack.pop()
        if not parent_stack:
            # synthetic root if needed
            root = {"id": None, "title": title, "level": lvl, "content": "", "pages": [], "children": []}
            sections.append(root)
            idx[(lvl, normalize(title))] = root
            parent_stack.append(root)
            return root
        parent = parent_stack[-1]
        node = {"id": None, "title": title, "level": lvl, "content": "", "pages": [], "children": []}
        parent.setdefault("children", []).append(node)
        idx[(lvl, normalize(title))] = node
        parent_stack.append(node)
        return node

    parent_stack: List[Dict[str, Any]] = []
    for lvl, title, body in segs:
        node = find_or_create(parent_stack, lvl, title)
        node["title"] = title
        node["content"] = body


def cleanup_empty_duplicates(sections: List[Dict[str, Any]]) -> None:
    def walk(nodes: List[Dict[str, Any]]):
        i = 0
        while i < len(nodes):
            n = nodes[i]
            # remove empty nodes (no content, no children)
            if not (n.get("content") or "").strip() and not (n.get("children") or []):
                nodes.pop(i)
                continue
            if n.get("children"):
                walk(n.get("children"))
            i += 1
    walk(sections)


def assign_pages_and_labels(
    data: Dict[str, Any],
    sections: List[Dict[str, Any]],
    md: str,
) -> None:
    """Populate node pages and page label arrays by parsing markdown per page.

    We split the markdown by the separator (---), then parse segments on each page
    and attach the page index into the matching node, mirroring how the inline pipeline works.
    """
    pages_md = split_markdown_pages(md)
    pdf_labels = data.get("page_labels_pdf") or []
    vis_labels = data.get("page_labels_visual") or []

    idx = index_sections_by_title_and_id(sections)

    def find_node(lvl: int, title: str) -> Dict[str, Any] | None:
        key = (lvl, normalize(title))
        if key in idx:
            return idx[key]
        # id-prefix match
        for (lv, ttl), n in idx.items():
            if lv == lvl:
                hid = (n.get("id") or "").strip()
                if hid and normalize(title).startswith(hid):
                    return n
        return None

    for pidx, page_text in enumerate(pages_md):
        segs = merge_same_level_runs(parse_markdown_segments(page_text))
        for lvl, title, body in segs:
            n = find_node(lvl, title)
            if n is None:
                # fallback: create a node at top-level
                n = {"id": None, "title": title, "level": lvl, "content": "", "pages": [], "children": []}
                sections.append(n)
                idx[(lvl, normalize(title))] = n
            # append content
            if body:
                n["content"] = (n.get("content") or "") + ("\n\n" if n.get("content") else "") + body
            # set pages
            pl = n.setdefault("pages", [])
            if pidx not in pl:
                pl.append(pidx)
            # labels per node will be added after loop

    # attach labels to nodes based on their pages
    def walk(nodes: List[Dict[str, Any]]):
        for n in nodes or []:
            pgs = n.get("pages") or []
            n["page_labels_pdf"] = [pdf_labels[i] if i < len(pdf_labels) else None for i in pgs]
            n["page_labels_visual"] = [vis_labels[i] if i < len(vis_labels) else None for i in pgs]
            if n.get("children"):
                walk(n.get("children"))
    walk(sections)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Path to JSON output file")
    ap.add_argument("--md", required=True, help="Path to Markdown output file")
    ap.add_argument("--write", action="store_true", help="Write changes back to JSON")
    args = ap.parse_args()

    data = json.loads(open(args.json, "r", encoding="utf-8").read())
    md = open(args.md, "r", encoding="utf-8").read()

    sections = data.get("sections") or []
    # 1) Global assignment to ensure all segments are covered
    segs = merge_same_level_runs(parse_markdown_segments(md))
    assign_segments_to_json(sections, segs)
    # 2) Per-page pass to ensure pages and labels are populated, and to append content per page
    assign_pages_and_labels(data, sections, md)
    cleanup_empty_duplicates(sections)
    data["sections"] = sections

    if args.write:
        open(args.json, "w", encoding="utf-8").write(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


