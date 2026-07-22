FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY configs ./configs
COPY data ./data
RUN mkdir -p checkpoints artifacts

EXPOSE 8000

CMD ["uvicorn", "tinygpt.web:app", "--host", "0.0.0.0", "--port", "8000"]
