FROM python:3.15-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app
# L'API n'a pas besoin des paquets de téléchargement et de lecture des données
COPY requirements.txt .
RUN grep -vE "^(pyarrow|kagglehub)==" requirements.txt > requirements-api.txt \
    && pip install --no-cache-dir -r requirements-api.txt

COPY nids/ nids/
COPY models/ models/
COPY examples/ examples/

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "nids.api:app", "--host", "0.0.0.0", "--port", "8000"]
