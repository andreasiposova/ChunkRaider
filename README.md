## PDF Processing Pipeline (Markdown → JSON → XML)

This project provides a Dockerized Python CLI that preprocesses PDFs for RAG pipelines with an agent that:

- Detects Table of Contents (TOC) from the first pages.
- Detects numbering style (classic 1/1.1 or zero-padded like 0401/0401.02).
- Parses each page with TOC + last heading + numbering-style context.
- Emits Markdown with correct numbered headings (#, ##, ### ...).
- Builds a structured JSON sections tree and an XML version.

### Inputs → Outputs
- Input: a single PDF file or a folder containing PDFs
- Outputs (per PDF) under `outputs/` (or the path you choose):
  - `<name>.md` — Markdown with headings and content
  - `<name>.json` — JSON with full `sections` tree (nodes have id/title/level/content/pages)
  - `<name>.xml` — XML representation of the JSON
  - `images/<doc-stem>/` — extracted embedded images as `p####_img###.ext` with a `manifest.json`
  - `traces/<doc-stem>.jsonl` — per-page trace entries (page_index, numbering_style, current_heading)
  - Figures/Tables: added to JSON with ids, page_index, bboxes, captions, and file refs

### Requirements
- OpenAI API key
- Docker (or Python 3.11 with `poppler-utils` installed)

### Environment setup (.env)
1. Copy the example and add your key:
```bash
cp env.example .env
```
2. Edit `.env` and set `OPENAI_API_KEY`.

### Local Run (Poetry)
```bash
pip install --upgrade pip
pip install poetry
poetry install
# load env vars from .env for this shell
set -a; source .env; set +a

# via script entrypoint
poetry run rag-pdf-preprocessor /path/to/file.pdf
# or process a folder
poetry run rag-pdf-preprocessor /path/to/folder
```

If you prefer plain pip:
```bash
pip install -r <(poetry export -f requirements.txt --without-hashes)
# or: brew install poppler   # macOS poppler dependency
export OPENAI_API_KEY="sk-..."  # or: set -a; source .env; set +a
python rag_pdf_preprocessor.py /path/to/file.pdf
# or process a folder
python rag_pdf_preprocessor.py /path/to/folder
```

Options:
```bash
python rag_pdf_preprocessor.py <target> \
  --out-dir ./rag_outputs \
  --dpi 300 \
  --model gpt-4o \
  --max-workers 4 \
  --toc-scan-pages 8
```

### Build & Run with Docker
```bash
docker build -t rag-pdf-agent .

# process a single file
docker run --rm \
  --env-file .env \
  -v $(pwd)/samples:/inputs \
  -v $(pwd)/outputs:/outputs \
  rag-pdf-agent /inputs/document.pdf --out-dir /outputs

# process an entire folder
docker run --rm \
  --env-file .env \
  -v $(pwd)/samples:/inputs \
  -v $(pwd)/outputs:/outputs \
  rag-pdf-agent /inputs --out-dir /outputs
```

### Extracted images
- On ingestion, embedded images are extracted with PyMuPDF to: `OUT_DIR/images/<doc-stem>/`.
- Filenames follow: `p{page:04d}_img{index:03d}.ext` (e.g., `p0007_img002.png`).
- A `manifest.json` includes for each image: `document`, `page_index`, `image_index`, `filename`, `path`, `width`, `height`, `ext`, `md5`, `xref`.
- This allows later alignment to captions and numbering.

Runtime env vars (optional):
- `RAG_OUT_DIR` — default `/outputs` in container
- `RAG_PDF_DPI` — default `300`
- `RAG_MAX_WORKERS` — threads used for TOC detection
- `RAG_TOC_SCAN_PAGES` — scan first N pages for TOC
- `OPENAI_MODEL` — default `gpt-4o`

### JSON Structure
High-level shape:
```json
{
  "document": "example.pdf",
  "toc": [
    {"title": "Results", "number": "4", "page": 23}
  ],
  "sections": [
    {
      "id": "4",
      "title": "Results",
      "level": 1,
      "content": "...",
      "pages": [10, 11, 12],
      "children": [
        {
          "id": "4.1",
          "title": "Experiments",
          "level": 2,
          "content": "...",
          "pages": [11],
          "children": [
            {"id": "4.1.1", "title": "Setup", "level": 3, "content": "...", "pages": [11], "children": []}
          ]
        }
      ]
    }
  ]
}
```

### Processing sequence (high level)
1. Ingestion: render pages to images (DPI configurable) and extract embedded images to `images/<doc-stem>/` (with manifest).
2. Layout extraction: collect text/image bboxes, infer columns, detect captions and tentative image pairs.
3. Numbering detection: heuristically detect chapter numbering style from early pages (classic vs zero-padded).
4. TOC detection: run vision-based TOC detection on the first N pages and cache.
5. Per-page agent loop:
   - Provide context: TOC, last heading, numbering style, page index.
   - Provide OCR baseline text and layout facts (blocks, images, captions, pairs).
   - LLM returns OCR-faithful Markdown, headings, figures/tables metadata, and a numbers check.
   - Incrementally append Markdown and update structured sections tree (with pages), figures, and tables.
   - Write JSON/XML snapshot and trace entry per page.
6. Final outputs: consolidated `.md`, `.json`, `.xml`, `images/`, and `traces/`.

Notes:
- The model is instructed to be OCR-faithful: no invented text, preserve numbering exactly, mark illegible text.
- The `pages` array on each section node enables chunking by page later and attributing chunks to chapter/section/page.


