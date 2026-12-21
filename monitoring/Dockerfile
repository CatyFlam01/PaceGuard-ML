FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir prometheus-client==0.26.0
CMD ["python", "-m", "paceguard.exporter", "--host", "0.0.0.0"]
