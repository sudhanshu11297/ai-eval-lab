# Backend image (Phase 12). Multi-stage keeps build tools out of the final image.
FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /lab/backend

# Install dependencies first: this layer is cached until requirements.txt changes,
# so code edits rebuild in seconds instead of re-downloading every package.
COPY backend/requirements.txt .
RUN pip install -r requirements.txt

# App code plus the data it needs (datasets, RAG docs, pricing table).
COPY backend/app ./app
COPY datasets /lab/datasets
COPY rag/docs /lab/rag/docs
COPY config /lab/config

# Run as a non-root user: a compromised process can't modify the image.
RUN useradd --create-home --uid 10001 lab && mkdir -p /lab/data && chown -R lab /lab/data
USER lab

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
