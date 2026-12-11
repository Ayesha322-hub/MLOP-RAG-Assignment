FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/models RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
WORKDIR /app

COPY services/retrieval/requirements.txt .
RUN pip install -r requirements.txt
COPY libs/ragcommon /tmp/ragcommon
RUN pip install /tmp/ragcommon && rm -rf /tmp/ragcommon

# Reranker model for the optional reranking experiment (downloaded at build time)
RUN python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder(model_name='${RERANK_MODEL}', cache_dir='/models')"

COPY services/retrieval/app.py .
RUN useradd --create-home --uid 10001 app && chown -R app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "10"]
