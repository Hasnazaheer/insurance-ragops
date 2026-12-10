# Evaluation and experiment runner:  docker compose --profile eval run --rm evaluation
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10 HF_HOME=/app/hf
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements/ingestion.txt requirements/embedding.txt ./
RUN pip install -r ingestion.txt -r embedding.txt
COPY rag/__init__.py rag/parsing.py ./rag/
RUN python -c "from rag.parsing import rec_model_path; rec_model_path()"
COPY rag ./rag
COPY evaluation ./evaluation
COPY data/documents ./data/documents
CMD ["python", "-m", "evaluation.run_eval", "--api", "http://lb:80"]
