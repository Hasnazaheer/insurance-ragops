# Model server. The open-source models are downloaded at build time, so containers start offline.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 MODEL_CACHE=/models
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements/embedding.txt .
RUN pip install -r embedding.txt
COPY rag/__init__.py rag/models.py ./rag/
RUN python -c "from rag.models import Models; Models().rerank('warm', ['up'])"
COPY rag ./rag
RUN useradd --create-home app && chown -R app /models
USER app
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uvicorn", "rag.embedding_service:app", "--host", "0.0.0.0", "--port", "8000"]
