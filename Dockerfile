FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PORT=7860 \
    PUBLIC_DEMO_MODE=1 \
    ALLOW_PAID_API=1 \
    MODEL_BACKEND=openai \
    SOLVER_BACKEND=highs \
    DEMO_DAILY_LIMIT=30 \
    DEMO_MAX_CONCURRENT=2 \
    EMBED_MODEL=/app/models/bge-small-zh-v1.5

COPY pyproject.toml README.md ./
COPY supply ./supply
COPY web ./web

# Install CPU-only PyTorch, build seeded synthetic DB/dataset, download BGE-small-zh, and pre-build vector cache
RUN mkdir -p /app/data /app/runtime /app/logs \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install --no-cache-dir ".[retrieval]" \
    && python -m supply.deployment_check \
    && python -m supply.dataset \
    && python -c "from huggingface_hub import snapshot_download; \
        snapshot_download('BAAI/bge-small-zh-v1.5', local_dir='/app/models/bge-small-zh-v1.5')" \
    && python -c "from supply.experience import training_index; training_index()" \
    && useradd --uid 1000 --create-home demo \
    && chown -R demo:demo /app/runtime /app/logs /app/data

USER demo
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','7860')+'/health', timeout=4)"

CMD ["sh", "-c", "python -m uvicorn supply.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
