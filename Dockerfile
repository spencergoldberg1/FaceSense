# syntax=docker/dockerfile:1
FROM python:3.12-slim

# PyTorch build to install: .../whl/cpu, or a CUDA one such as .../whl/cu126
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 \
    FACESENSE_HOME=/workspace \
    TORCH_HOME=/workspace/data/cache \
    HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

# PyTorch is by far the largest download, so it gets its own cached layer.
RUN uv pip install --system --no-cache torch torchvision --index-url "$TORCH_INDEX"

WORKDIR /app
COPY pyproject.toml ReadMe.md ./
COPY src ./src
RUN uv pip install --system --no-cache .

RUN mkdir -p /workspace && chmod 777 /workspace
WORKDIR /workspace
USER 1000:1000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/system')"
CMD ["facesense", "serve", "--host", "0.0.0.0"]
