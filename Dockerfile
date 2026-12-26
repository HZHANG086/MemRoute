FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-serve.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-serve.txt \
    && mkdir -p runs && chown 10001:10001 runs
COPY memroute/__init__.py memroute/search.py ./memroute/
COPY v2/__init__.py v2/merchant.py v2/serve.py v2/serve_store.py ./v2/
USER 10001:10001
EXPOSE 8877
HEALTHCHECK --timeout=5s --interval=10s --retries=5 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8877/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "v2.serve:app", "--host", "0.0.0.0", "--port", "8877", "--no-proxy-headers", "--no-access-log"]
