# Offline pipeline: upload API and indexing workers (PDF parsing, OCR, chunking).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 HF_HOME=/app/hf TOKENIZER_FILE=/app/tokenizer.json
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements/ingestion.txt .
RUN pip install -r ingestion.txt
RUN python -c "from tokenizers import Tokenizer; Tokenizer.from_pretrained('bert-base-uncased').save('/app/tokenizer.json')"
COPY rag/__init__.py rag/parsing.py ./rag/
RUN python -c "from rag.parsing import rec_model_path; rec_model_path()"
COPY rag ./rag
COPY data/documents ./data/documents
RUN useradd --create-home app && mkdir /inbox && chown app /inbox && chown -R app /app/hf
USER app
ENV HF_HUB_OFFLINE=1
EXPOSE 8000 9100
CMD ["python", "-m", "rag.ingestion_worker"]
