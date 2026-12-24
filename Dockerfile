FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY models ./models
COPY data ./data
RUN useradd --no-create-home app
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn nbaforecast.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
