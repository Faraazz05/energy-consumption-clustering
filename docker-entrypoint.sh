#!/bin/bash
# Docker entrypoint script for Energy Consumption Clustering Application

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] $1${NC}"
}

warn() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] WARNING: $1${NC}"
}

error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ERROR: $1${NC}"
}

info() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')] INFO: $1${NC}"
}

# Print startup banner
cat << "EOF"
⚡ Energy Consumption Clustering Application ⚡
═══════════════════════════════════════════════════
    Advanced K-means Clustering for Energy Analysis
    Version: 1.0.0
    Environment: Production
═══════════════════════════════════════════════════
EOF

# Set default environment variables
export FLASK_ENV=${FLASK_ENV:-production}
export FLASK_APP=${FLASK_APP:-run.py}
export PORT=${PORT:-5000}
export WORKERS=${WORKERS:-4}
export TIMEOUT=${TIMEOUT:-120}
export MAX_REQUESTS=${MAX_REQUESTS:-1000}
export MAX_REQUESTS_JITTER=${MAX_REQUESTS_JITTER:-100}

log "Starting Energy Consumption Clustering Application..."
info "Environment: $FLASK_ENV"
info "Port: $PORT"
info "Workers: $WORKERS"

# Validate required environment variables
if [ "$FLASK_ENV" = "production" ] && [ -z "$SECRET_KEY" ]; then
    error "SECRET_KEY environment variable is required in production"
    exit 1
fi

# Create necessary directories
log "Creating application directories..."
mkdir -p data/{raw,processed,sample} models logs reports static/uploads

# Set proper permissions
chmod -R 755 data models logs reports static 2>/dev/null || true

# Check if running in development mode
if [ "$FLASK_ENV" = "development" ] || [ "$FLASK_DEBUG" = "true" ]; then
    warn "Running in development mode"
    
    # Generate sample data if none exists
    if [ ! -f "data/sample/sample_energy_data.csv" ]; then
        log "Generating sample data for development..."
        python -c "
from src.data_generator import EnergyDataGenerator
import pandas as pd

generator = EnergyDataGenerator(random_state=42)
df = generator.generate_dataset(n_customers=1000, n_months=12)
df.to_csv('data/sample/sample_energy_data.csv', index=False)
print('Sample data generated successfully')
" || warn "Failed to generate sample data"
    fi
fi

# Database initialization (if using database)
if [ -n "$DATABASE_URL" ]; then
    log "Initializing database..."
    python -c "
try:
    from app import create_app, db
    app = create_app()
    with app.app_context():
        db.create_all()
    print('Database initialized successfully')
except Exception as e:
    print(f'Database initialization skipped: {e}')
"
fi

# Wait for external services (if configured)
if [ -n "$REDIS_URL" ]; then
    log "Waiting for Redis connection..."
    timeout 30 bash -c 'until echo > /dev/tcp/${REDIS_HOST:-localhost}/${REDIS_PORT:-6379}; do sleep 1; done' || warn "Redis not available"
fi

# Run database migrations (if applicable)
if [ -f "migrations/alembic.ini" ]; then
    log "Running database migrations..."
    alembic upgrade head || warn "Database migrations failed"
fi

# Validate application configuration
log "Validating application configuration..."
python -c "
import sys
try:
    from config.production import ProductionConfig
    from app import create_app
    
    app = create_app()
    print('✓ Application configuration is valid')
except Exception as e:
    print(f'✗ Configuration error: {e}')
    sys.exit(1)
"

# Pre-compile templates (if applicable)
if [ "$FLASK_ENV" = "production" ]; then
    log "Pre-compiling templates..."
    python -c "
try:
    from app import create_app
    app = create_app()
    with app.app_context():
        app.jinja_env.compile_templates('compiled_templates', zip=None)
    print('✓ Templates compiled successfully')
except Exception as e:
    print(f'Template compilation skipped: {e}')
" || warn "Template compilation failed"
fi

# Check model files
if [ -d "models" ]; then
    model_count=$(find models -name "*.pkl" | wc -l)
    if [ "$model_count" -gt 0 ]; then
        info "Found $model_count pre-trained model(s)"
    else
        warn "No pre-trained models found"
    fi
fi

# Set up logging
log "Configuring logging..."
if [ "$FLASK_ENV" = "production" ]; then
    # Production logging setup
    export GUNICORN_LOG_LEVEL=${LOG_LEVEL:-info}
    export GUNICORN_ACCESS_LOG=${ACCESS_LOG:-/app/logs/access.log}
    export GUNICORN_ERROR_LOG=${ERROR_LOG:-/app/logs/error.log}
else
    # Development logging setup
    export GUNICORN_LOG_LEVEL=debug
    export GUNICORN_ACCESS_LOG=-
    export GUNICORN_ERROR_LOG=-
fi

# Create log files if they don't exist
touch logs/app.log logs/error.log logs/access.log 2>/dev/null || true

# Memory and resource checks
log "Checking system resources..."
python -c "
import psutil
import sys

memory = psutil.virtual_memory()
disk = psutil.disk_usage('/')

print(f'Available Memory: {memory.available / (1024**3):.1f} GB')
print(f'Available Disk: {disk.free / (1024**3):.1f} GB')

if memory.available < 1024**3:  # Less than 1GB
    print('⚠️  WARNING: Low memory available')
if disk.free < 2 * 1024**3:  # Less than 2GB
    print('⚠️  WARNING: Low disk space available')
"

# Test application startup
log "Testing application startup..."
timeout 30 python -c "
from app import create_app
app = create_app()
print('✓ Application starts successfully')
" || {
    error "Application startup test failed"
    exit 1
}

# Handle different run modes
case "$1" in
    "gunicorn")
        log "Starting Gunicorn WSGI server..."
        exec gunicorn \
            --config gunicorn.conf.py \
            --bind 0.0.0.0:$PORT \
            --workers $WORKERS \
            --timeout $TIMEOUT \
            --max-requests $MAX_REQUESTS \
            --max-requests-jitter $MAX_REQUESTS_JITTER \
            --access-logfile "$GUNICORN_ACCESS_LOG" \
            --error-logfile "$GUNICORN_ERROR_LOG" \
            --log-level "$GUNICORN_LOG_LEVEL" \
            --preload \
            run:app
        ;;
    "flask")
        log "Starting Flask development server..."
        warn "This should only be used for development!"
        exec flask run --host=0.0.0.0 --port=$PORT
        ;;
    "worker")
        log "Starting Celery worker..."
        exec celery -A app.celery worker --loglevel=info
        ;;
    "scheduler")
        log "Starting Celery beat scheduler..."
        exec celery -A app.celery beat --loglevel=info
        ;;
    "shell")
        log "Starting interactive shell..."
        exec flask shell
        ;;
    "test")
        log "Running test suite..."
        exec pytest tests/ -v --tb=short --cov=src --cov=app
        ;;
    "generate-data")
        log "Generating sample data..."
        exec python -m src.scripts.generate_data "$@"
        ;;
    "train-model")
        log "Training clustering model..."
        exec python -m src.scripts.train_model "$@"
        ;;
    "evaluate-model")
        log "Evaluating model performance..."
        exec python -m src.scripts.evaluate_model "$@"
        ;;
    "migrate")
        log "Running database migrations..."
        exec alembic upgrade head
        ;;
    "seed")
        log "Seeding database with sample data..."
        exec python -m src.scripts.seed_database
        ;;
    *)
        if [ $# -eq 0 ]; then
            log "No command specified, starting default Gunicorn server..."
            exec gunicorn --config gunicorn.conf.py run:app
        else
            log "Executing custom command: $*"
            exec "$@"
        fi
        ;;
esac