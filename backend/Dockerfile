# Build from the repository root: docker build -f backend/Dockerfile .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app/backend
COPY backend/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Explicit source copies; corpus, indexes, model artifacts and database are runtime inputs.
COPY backend/*.py ./
COPY backend/schemas/ ./schemas/
COPY backend/routers/ ./routers/
COPY backend/services/ ./services/
COPY backend/models/ ./models/
COPY backend/start.sh ./start.sh
COPY backend/data/pdfs/ ./data/pdfs/
RUN sed -i 's/\r$//' start.sh && mkdir -p data/pdfs .chroma
RUN useradd --create-home appuser && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000
HEALTHCHECK --start-period=180s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/ready')"]
CMD ["sh", "/app/backend/start.sh"]
