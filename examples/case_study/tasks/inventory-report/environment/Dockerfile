FROM python:3.12-slim
WORKDIR /app
COPY inventory /app/inventory
COPY data /app/data
COPY docs /app/docs
RUN mkdir -p /app/out && chown -R 1000:1000 /app
