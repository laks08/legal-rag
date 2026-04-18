FROM python:3.11-slim

# Log output from Python without buffering (better for long agent runs)
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# System deps for Docling / PDF processing (see docling docs for optional extras)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Respects .dockerignore (data/, chroma_db/, models/ are mounted at run time)
COPY . .

# CLI only — no ports. Runtime: OLLAMA_API_KEY; mount data/, models/legal-embedder/, chroma_db/
# (see README "How to run" → Docker)
CMD ["python", "main.py"]
