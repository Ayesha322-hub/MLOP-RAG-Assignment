FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken
WORKDIR /app

# Tesseract + Poppler for OCR of the scanned policy PDFs
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng poppler-utils \
 && rm -rf /var/lib/apt/lists/*

COPY services/ingestion/requirements.txt .
RUN pip install -r requirements.txt
COPY libs/ragcommon /tmp/ragcommon
RUN pip install /tmp/ragcommon && rm -rf /tmp/ragcommon

# Bake the tokenizer file into the image (no download at runtime)
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY services/ingestion/ingestion ./ingestion
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown -R app /data /opt/tiktoken
USER app

EXPOSE 8000 9100
# The API and the worker use this image with different commands (see docker-compose.yml)
CMD ["uvicorn", "ingestion.api:app", "--host", "0.0.0.0", "--port", "8000"]
