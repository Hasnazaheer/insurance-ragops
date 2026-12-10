# Lightweight image shared by the stateless services: api, retrieval, generation and mock-llm.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10
WORKDIR /app
COPY requirements/service.txt .
RUN pip install -r service.txt
COPY rag ./rag
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "rag.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
