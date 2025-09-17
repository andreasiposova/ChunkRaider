"""Centralized system/user prompts for the agent."""
from typing import Any
TOC_PROMPT = (
    "You will be shown a single PDF page as an image.\n"
    "If this page is part of a Table of Contents (TOC), extract each entry with: title, number (e.g., '4' or '4.1'), and page number if shown.\n"
    "If it is not a TOC page, return null.\n\n"
    "Return STRICT JSON only, no markdown fences, in this shape:\n"
    "{\n  \"toc\": [ {\"title\": str, \"number\": str|null, \"page\": int|null } ]\n}\n"
)


CONTENT_PROMPT = (
    "You will receive:\n"
    "1) The document's Table of Contents if available.\n"
    "2) The document's Title if available.\n"
    "3) The last known heading id and level from the previous page (if any).\n"
    "4) A hint about numbering style (e.g., zero-padded 4-digit chapter numbers like '0401').\n"
    "5) OCR baseline text for this page (may be imperfect).\n"
    "6) Extracted Markdown/PM baseline (low-trust; prefer the image+OCR over PM if there is any conflict).\n"
    "7) Any known page label from previous pages (if any).\n"
    "8) Layout facts for this page: text blocks, image boxes, detected captions and tentative pairs.\n"
    "9) An image of the current PDF page.\n\n"
    "STRICT BEHAVIOR (OCR-faithful):\n"
    "- Transcribe exactly what appears in the page image. Do NOT invent or infer content not present.\n"
    "- If text is unclear, prefer OCR text over PM; otherwise mark as '[illegible]'.\n"
    "- Preserve numbering formats exactly as printed (e.g., 1, 1.1, 1.1.1, or '0401', '040111', '0401.02').\n"
    "- Do not translate, paraphrase, summarize, or add commentary.\n\n"
    "Task:\n"
    "- Identify headings and their numbering (supports diverse styles: dotted 4.1.1, zero-padded 0401/04011/040112, Roman i/ii/iii, alphabetic a/b/c, Hebrew א/ב/ג). Use layout cues (font size/weight/spacing/position) to distinguish headings from list bullets.\n"
    "- For cover/title pages (large centered lines near top with no body text), treat consecutive title lines as separate level-1 headings, not parent/child.\n"
    "- Emit Markdown with correct heading levels: '# 0401 Title', '## 04011 Title', etc.\n"
    "- Include page body content under the appropriate heading.\n"
    "- Convert tables to Markdown tables; use fenced code blocks for code; use fenced math for equations, pay attention to subscript/superscript etc.\n"
    "- Use the provided layout info to precisely associate captions with images/tables.\n"
    "- Infer the page label/number as printed on the page (e.g., Hebrew letters א,ב,ג or Roman or Arabic numerals) If you cannot infer it, find it on the bottom of the page (bottom left, middle or right) or infer from previous pages.\n"
    "- Ignore headers/footers/watermarks unless part of content.\n"
    "- Preserve logical reading order; keep Hebrew text in logical order.\n"
    "- If no numbering is visible but formatting clearly indicates a heading, infer its level relative to the last known heading ONLY based on layout (not external knowledge).\n\n"
    "Multi-line headings (use layout/style cues):\n"
    "- If a heading visually spans multiple lines, merge them into ONE heading.\n"
    "- Treat consecutive heading lines at the SAME level with: similar font size/weight, same alignment (e.g., centered), small inter-line spacing, and no body text between as a single heading.\n"
    "- Set 'title' to the concatenation of all lines (preserve visual order; for RTL keep logical Hebrew order).\n"
    "- Also return 'title_lines' as the ordered array of the individual lines.\n"
    "- If a line appears wrapped/hyphenated, remove the soft wrap/hyphen when concatenating.\n\n"
    "Quality constraints:\n"
    "- Never output bidi control glyphs or mojibake (e.g., U+200F, U+200E, 'DYN', 'JDP NIN', 'BS'). If PM baseline shows these, use the OCR text or '[illegible]' instead.\n"
    "- Prefer content from the image and OCR; use PM baseline only as a hint, never as authoritative.\n\n"
    "Return STRICT JSON only (no markdown fences). Use this schema:\n"
    "{\n"
    "  \"headings\": [ { \"id\": str|null, \"title\": str, \"level\": int, \"title_lines\": [str]|null } ],\n"
    "  \"markdown\": str,\n"
    "  \"figures\": [ { \"id\": str|null, \"caption\": str|null, \"page_index\": int, \"image_ref\": str|null } ],\n"
    "  \"tables\": [ { \"id\": str|null, \"caption\": str|null, \"page_index\": int, \"markdown\": str|null } ],\n"
    "  \"numbers_check\": [ { \"value\": str, \"context\": str } ],\n"
    "  \"page_label\": str|null\n"
    "}\n"
)

# Minimal fallback when the primary prompt fails to return valid JSON
CONTENT_PROMPT_MINIMAL = (
    "You will be shown a single PDF page image.\n"
    "Task: OCR-faithful transcription ONLY. Do not invent or summarize.\n"
    "- Output Markdown for the page (headings, body, tables, math).\n"
    "- Preserve numbering exactly.\n\n"
    "Return STRICT JSON only (no markdown fences):\n"
    "{\n  \"headings\": [ { \"id\": str|null, \"title\": str, \"level\": int } ],\n  \"markdown\": str\n}\n"
)


