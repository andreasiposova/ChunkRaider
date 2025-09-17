import os
from pathlib import Path

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")
DEFAULT_DPI = int(os.environ.get("PDF_PDF_DPI", os.environ.get("RAG_PDF_DPI", "300")))
DEFAULT_MAX_WORKERS = int(os.environ.get("PDF_MAX_WORKERS", os.environ.get("RAG_MAX_WORKERS", "4")))
DEFAULT_OUT_DIR = Path(os.environ.get("OUTPUT_DIR", os.environ.get("PDF_OUT_DIR", os.environ.get("RAG_OUT_DIR", "outputs"))))
DEFAULT_TOC_SCAN_PAGES = int(os.environ.get("PDF_TOC_SCAN_PAGES", os.environ.get("RAG_TOC_SCAN_PAGES", "8")))
DEBUG_LOG = os.environ.get("DEBUG", "0") in ("1", "true", "True")
REASONING_EFFORT = os.environ.get("REASONING_EFFORT")  # e.g., "low", "medium", "high"
TEXT_VERBOSITY = os.environ.get("TEXT_VERBOSITY")      # e.g., "low", "medium", "high"


