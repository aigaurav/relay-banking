FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false HOME=/home/relay QUEUE_DB=/app/runtime/queue.sqlite
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 relay && mkdir runtime && chown relay runtime
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)" \
    && grep -Ev '^(pyarrow|mlflow-skinny|httpx)==' requirements.txt > runtime.txt \
    && pip install --no-cache-dir -r runtime.txt && pip check
COPY app.py routing.py store.py minilm.py baseline.py dataset.py ./
COPY static/ static/
COPY --chown=relay:relay models/minilm/ models/minilm/
COPY reports/policy.json reports/audit.json reports/comparison.html reports/
USER relay
RUN python -c "from routing import Engine; Engine().route('My card payment was declined')"
EXPOSE 8787
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=4 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=4)"
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8787","--no-proxy-headers"]
