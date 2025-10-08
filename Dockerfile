# Multi-stage Docker build for Energy Consumption Clustering Application
# Optimized for production deployment with minimal image size

# Stage 1: Build stage
FROM python:3.11-slim as builder

# Set build arguments
ARG BUILD_DATE
ARG VERSION=1.0.0
ARG VCS_REF

# Add metadata labels
LABEL maintainer="Energy Analytics Team <team@energyanalytics.com>" \
      org.label-schema.build-date=$BUILD_DATE \
      org.label-schema.name="energy-consumption-clustering" \
      org.label-schema.description="Advanced K-means clustering for energy consumption analysis" \
      org.label-schema.url="https://github.com/energy-analytics/energy-consumption-clustering" \
      org.label-schema.vcs-ref=$VCS_REF \
      org.label-schema.vcs-url="https://github.com/energy-analytics/energy-consumption-clustering" \
      org.label-schema.vendor="Energy Analytics Team" \
      org.label-schema.version=$VERSION \
      org.label-schema.schema-version="1.0"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=random \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=100

# Install system dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        gfortran \
        liblapack-dev \
        libblas-dev \
        libhdf5-dev \
        pkg-config \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Create app user
RUN groupadd -r appuser && useradd --no-log-init -r -g appuser appuser

# Set work directory
WORKDIR /app

# Copy requirements first (for better Docker layer caching)
COPY requirements.txt requirements-prod.txt ./

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements-prod.txt \
    && pip install --no-cache-dir gunicorn[gevent]==21.2.0

# Stage 2: Runtime stage
FROM python:3.11-slim as runtime

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    FLASK_ENV=production \
    FLASK_APP=run.py \
    PORT=5000

# Install runtime dependencies only
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        libhdf5-103 \
        liblapack3 \
        libblas3 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get autoremove -y \
    && apt-get clean

# Create app user
RUN groupadd -r appuser && useradd --no-log-init -r -g appuser appuser

# Create directories
RUN mkdir -p /app/data/raw \
    /app/data/processed \
    /app/data/sample \
    /app/models \
    /app/logs \
    /app/reports \
    && chown -R appuser:appuser /app

# Set work directory
WORKDIR /app

# Copy Python packages from builder stage
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY --chown=appuser:appuser . .

# Create sample data and models directory structure
RUN mkdir -p data/{raw,processed,sample} models logs reports static/uploads

# Install the application
RUN pip install --no-deps -e .

# Set proper permissions
RUN chown -R appuser:appuser /app \
    && chmod +x /app/docker-entrypoint.sh

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/health || exit 1

# Expose port
EXPOSE ${PORT}

# Set entrypoint
ENTRYPOINT ["/app/docker-entrypoint.sh"]

# Default command
CMD ["gunicorn", "--config", "gunicorn.conf.py", "run:app"]