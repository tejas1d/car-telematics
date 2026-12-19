# Image for the stream processor (docker compose --profile app up -d).
FROM python:3.12-slim
WORKDIR /app
COPY requirements-stream.txt .
RUN pip install --no-cache-dir -r requirements-stream.txt
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir --no-deps .
CMD ["python", "-m", "telematics.stream.processor"]
