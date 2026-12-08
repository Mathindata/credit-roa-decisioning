# Serving image: FastAPI + the trained model. No training code dependencies.
# Build AFTER training, because the model files in models/ are copied in.
#
#   docker build -t credit-roa .
#   docker run -p 8000:8000 credit-roa
#   open http://localhost:8000/docs

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    MODEL_DIR=/app/models

# non-root user (uid 1000 is also what Hugging Face Spaces expects)
RUN useradd -m -u 1000 app
WORKDIR /app

# 1. dependencies first, so Docker caches this layer between code changes.
#    xgboost-cpu is the same library without the ~200 MB of GPU libraries.
COPY requirements.txt .
RUN sed 's/^xgboost==/xgboost-cpu==/' requirements.txt > req-serve.txt \
 && pip install -r req-serve.txt

# 2. our code and the trained model
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .
COPY models ./models

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "uvicorn creditroa.api:app --host 0.0.0.0 --port ${PORT}"]
