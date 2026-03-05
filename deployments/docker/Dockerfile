# Multi-stage Dockerfile for ML Recommendation System
# Stage 1: Builder
FROM python:3.10-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Create virtual environment and install dependencies
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Stage 2: Production
FROM python:3.10-slim as production

WORKDIR /app

# Labels
LABEL maintainer="ML Team <ml-team@example.com>"
LABEL version="1.0.0"
LABEL description="Production-grade ML Recommendation System"

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash mluser

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY --chown=mluser:mluser src/ ./src/
COPY --chown=mluser:mluser configs/ ./configs/
COPY --chown=mluser:mluser pyproject.toml .

# Create directories for data and models
RUN mkdir -p /app/data/models /app/data/raw /app/data/processed /app/data/reference \
    && mkdir -p /app/logs /app/checkpoints \
    && chown -R mluser:mluser /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    MODEL_PATH=/app/data/models \
    DATA_RAW_PATH=/app/data/raw \
    DATA_PROCESSED_PATH=/app/data/processed

# Switch to non-root user
USER mluser

# Expose ports
EXPOSE 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Stage 3: Development
FROM production as development

USER root

# Install development dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Install dev Python packages
RUN pip install --no-cache-dir \
    pytest \
    pytest-cov \
    pytest-asyncio \
    black \
    isort \
    flake8 \
    mypy \
    ipython

# Copy test files
COPY --chown=mluser:mluser tests/ ./tests/
COPY --chown=mluser:mluser .flake8 .
COPY --chown=mluser:mluser .mypy.ini .

USER mluser

ENV APP_ENV=development \
    DEBUG=true

CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
