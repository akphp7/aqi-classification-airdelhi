# From the repository root:
#   docker build -t delhi-air console && docker run -p 8000:8000 delhi-air
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py virtual_sensing.py ./
COPY data data
COPY models models
COPY web web
# Work out January now, so a small server can start quickly.
RUN python -c "import server; server.load()" && useradd app && chown -R app data
USER app
EXPOSE 8000
HEALTHCHECK --start-period=40s CMD python -c "import os, urllib.request as u; u.urlopen(f\"http://localhost:{os.environ.get('PORT', 8000)}/health\")"
CMD uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}
