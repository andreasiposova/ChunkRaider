# syntax=docker/dockerfile:1

# ---------- Builder: use Poetry to export pinned requirements ----------
FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install --no-cache-dir poetry poetry-plugin-export
COPY pyproject.toml README.md ./
# Export a requirements.txt without hashes to keep final image lean
RUN poetry export -f requirements.txt --output requirements.txt --without-hashes

# ---------- Runtime: minimal deps + app code ----------
FROM python:3.11-slim

# System deps: poppler-utils for pdf2image, tesseract for OCR, fonts for better rendering
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       poppler-utils \
       tesseract-ocr \
       tesseract-ocr-heb \
       fonts-dejavu-core \
       fonts-dejavu-extra \
       curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY rag_agent ./rag_agent
COPY rag_pdf_preprocessor.py ./

# Default output directory can be overridden at runtime
ENV OUTPUT_DIR=/outputs
ENV PYTHONUNBUFFERED=1
RUN mkdir -p ${OUTPUT_DIR}
VOLUME ["/inputs", "/outputs"]

# Example entrypoint: process a single file or entire folder under /inputs
ENTRYPOINT ["python", "rag_pdf_preprocessor.py"]
# Default CMD shows usage unless overridden
CMD ["/inputs"]


