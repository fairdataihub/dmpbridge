# The DMP Bridge web API (dmpbridge/api). The AI models are not in this image: the API
# calls an Ollama server, set with DMPBRIDGE_HOST (see docker-compose.yml).

FROM python:3.12-slim

# OPENSSL_armcap=0: on Apple M4 Macs, Docker crashes ("illegal instruction") when the
# cryptography package, which pdfplumber loads, probes the CPU. x86 servers ignore it.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENSSL_armcap=0

WORKDIR /app

# Dependencies first, so a code change doesn't reinstall them.
COPY pyproject.toml README.md ./
RUN mkdir dmpbridge && touch dmpbridge/__init__.py \
    && pip install -e ".[server]" \
    && rm -r dmpbridge

COPY dmpbridge ./dmpbridge

# Run as a normal user. logs/ is where the pipeline writes dmpbridge.log.
RUN useradd --create-home app && mkdir logs && chown app logs
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/up', timeout=8)"

# One process only: jobs are kept in memory, so a second worker would not know them.
CMD ["uvicorn", "dmpbridge.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
