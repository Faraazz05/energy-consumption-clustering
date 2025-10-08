#!/bin/bash
# Production deployment script for Energy Consumption Clustering Application

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log() { echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] $1${NC}"; }
warn() { echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] WARNING: $1${NC}"; }
error() { echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ERROR: $1${NC}"; }
info() { echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')] INFO: $1${NC}"; }

# Configuration
VERSION=${VERSION:-latest}
ENVIRONMENT=${ENVIRONMENT:-production}
BUILD_DATE=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
VCS_REF=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

# Print banner
cat << "EOF"
🚀 Energy Consumption Clustering - Production Deployment 🚀
═════════════════════════════════════════════════════════════
    Deploying Advanced K-means Clustering Application
    Version: 1.0.0
    Environment: Production
═════════════════════════════════════════════════════════════
EOF

# Check prerequisites
check_prerequisites() {
    log "Checking prerequisites..."
    
    # Check if Docker is installed and running
    if ! command -v docker &> /dev/null; then
        error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! docker info &> /dev/null; then
        error "Docker is not running. Please start Docker service."
        exit 1
    fi
    
    # Check if Docker Compose is installed
    if ! command -v docker-compose &> /dev/null; then
        error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    # Check available disk space (minimum 5GB)
    available_space=$(df . | awk 'NR==2 {print $4}')
    required_space=5242880  # 5GB in KB
    
    if [ "$available_space" -lt "$required_space" ]; then
        warn "Low disk space available. At least 5GB recommended."
    fi
    
    # Check available memory (minimum 2GB)
    available_memory=$(free | awk 'NR==2{printf "%.0f", $7/1024}')
    required_memory=2048  # 2GB in MB
    
    if [ "$available_memory" -lt "$required_memory" ]; then
        warn "Low memory available. At least 2GB recommended."
    fi
    
    info "Prerequisites check completed"
}

# Create environment file
create_env_file() {
    log "Creating environment configuration..."
    
    if [ ! -f ".env" ]; then
        info "Creating .env file from template..."
        cp .env.example .env
        
        # Generate secure secret key
        SECRET_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
        sed -i "s/your-secret-key-change-in-production-please/$SECRET_KEY/" .env
        
        # Generate database password
        DB_PASSWORD=$(python3 -c "import secrets; print(secrets.token_urlsafe(16))")
        sed -i "s/DATABASE_URL=.*/DATABASE_URL=postgresql:\/\/energy_user:$DB_PASSWORD@postgres:5432\/energy_clustering/" .env
        
        # Generate Redis password
        REDIS_PASSWORD=$(python3 -c "import secrets; print(secrets.token_urlsafe(16))")
        echo "REDIS_PASSWORD=$REDIS_PASSWORD" >> .env
        echo "POSTGRES_PASSWORD=$DB_PASSWORD" >> .env
        
        warn "Please review and customize the .env file before proceeding"
        warn "Set your domain name, SSL certificates, and other production settings"
    else
        info "Using existing .env file"
    fi
}

# Create required directories
create_directories() {
    log "Creating required directories..."
    
    mkdir -p data/{raw,processed,sample}
    mkdir -p models
    mkdir -p logs
    mkdir -p reports
    mkdir -p ssl
    mkdir -p backups
    
    # Set proper permissions
    chmod 755 data models logs reports
    chmod 700 ssl
    
    info "Directory structure created"
}

# Build Docker images
build_images() {
    log "Building Docker images..."
    
    export BUILD_DATE
    export VERSION
    export VCS_REF
    
    docker-compose build \
        --build-arg BUILD_DATE="$BUILD_DATE" \
        --build-arg VERSION="$VERSION" \
        --build-arg VCS_REF="$VCS_REF" \
        energy-clustering
    
    info "Docker images built successfully"
}

# Initialize database
init_database() {
    log "Initializing database..."
    
    # Start database services
    docker-compose up -d postgres redis
    
    # Wait for services to be ready
    info "Waiting for database services to be ready..."
    sleep 30
    
    # Run database migrations
    docker-compose run --rm energy-clustering migrate || warn "Database migration failed"
    
    # Seed with sample data (optional)
    if [ "$SEED_DATABASE" == "true" ]; then
        info "Seeding database with sample data..."
        docker-compose run --rm energy-clustering seed || warn "Database seeding failed"
    fi
    
    info "Database initialization completed"
}

# Deploy SSL certificates
deploy_ssl() {
    log "Checking SSL certificates..."
    
    if [ -f "ssl/cert.pem" ] && [ -f "ssl/key.pem" ]; then
        info "SSL certificates found"
    else
        warn "SSL certificates not found"
        info "Generating self-signed certificates for development..."
        
        openssl req -x509 -newkey rsa:4096 -keyout ssl/key.pem -out ssl/cert.pem \
            -days 365 -nodes -subj "/C=US/ST=State/L=City/O=Organization/CN=localhost" \
            2>/dev/null || warn "Failed to generate SSL certificates"
    fi
}

# Start services
start_services() {
    log "Starting application services..."
    
    # Start core services
    docker-compose up -d postgres redis
    
    # Wait for dependencies
    sleep 15
    
    # Start main application
    docker-compose up -d energy-clustering celery-worker celery-beat
    
    # Start reverse proxy
    docker-compose up -d nginx
    
    # Start monitoring (optional)
    if [ "$ENABLE_MONITORING" == "true" ]; then
        info "Starting monitoring services..."
        docker-compose up -d prometheus grafana
    fi
    
    # Start logging stack (optional)
    if [ "$ENABLE_LOGGING" == "true" ]; then
        info "Starting logging services..."
        docker-compose --profile logging up -d elasticsearch kibana
    fi
    
    info "Services started successfully"
}

# Health check
health_check() {
    log "Performing health checks..."
    
    local max_attempts=30
    local attempt=1
    
    while [ $attempt -le $max_attempts ]; do
        if curl -f -s http://localhost:5000/api/health > /dev/null; then
            info "Application is healthy ✓"
            break
        else
            info "Waiting for application to be ready... ($attempt/$max_attempts)"
            sleep 10
            ((attempt++))
        fi
    done
    
    if [ $attempt -gt $max_attempts ]; then
        error "Health check failed after $max_attempts attempts"
        return 1
    fi
    
    # Check other services
    if docker-compose ps | grep -q "Up.*healthy"; then
        info "All services are running and healthy ✓"
    else
        warn "Some services may not be healthy"
        docker-compose ps
    fi
}

# Show status
show_status() {
    log "Deployment Status:"
    echo ""
    
    info "🌐 Application URLs:"
    echo "   Main Application: http://localhost:5000"
    echo "   Dashboard: http://localhost:5000/dashboard"
    echo "   API Documentation: http://localhost:5000/api"
    
    if [ "$ENABLE_MONITORING" == "true" ]; then
        echo "   Prometheus: http://localhost:9090"
        echo "   Grafana: http://localhost:3000 (admin/admin)"
    fi
    
    if [ "$ENABLE_LOGGING" == "true" ]; then
        echo "   Kibana: http://localhost:5601"
    fi
    
    echo ""
    info "📊 Service Status:"
    docker-compose ps
    
    echo ""
    info "📁 Data Directories:"
    echo "   Data: $(pwd)/data"
    echo "   Models: $(pwd)/models"
    echo "   Logs: $(pwd)/logs"
    echo "   Reports: $(pwd)/reports"
    
    echo ""
    info "🔧 Management Commands:"
    echo "   View logs: docker-compose logs -f energy-clustering"
    echo "   Stop services: docker-compose down"
    echo "   Restart: docker-compose restart energy-clustering"
    echo "   Shell access: docker-compose exec energy-clustering bash"
    echo "   Generate data: docker-compose exec energy-clustering generate-data"
    echo "   Train model: docker-compose exec energy-clustering train-model"
}

# Backup function
backup_data() {
    log "Creating backup..."
    
    backup_dir="backups/backup_$(date +'%Y%m%d_%H%M%S')"
    mkdir -p "$backup_dir"
    
    # Backup database
    docker-compose exec -T postgres pg_dump -U energy_user energy_clustering > "$backup_dir/database.sql"
    
    # Backup data directories
    tar -czf "$backup_dir/data.tar.gz" data/
    tar -czf "$backup_dir/models.tar.gz" models/
    
    # Backup configuration
    cp .env "$backup_dir/"
    cp docker-compose.yml "$backup_dir/"
    
    info "Backup created in $backup_dir"
}

# Main deployment function
main() {
    case "${1:-deploy}" in
        "deploy")
            log "Starting full deployment..."
            check_prerequisites
            create_env_file
            create_directories
            deploy_ssl
            build_images
            init_database
            start_services
            health_check
            show_status
            log "🎉 Deployment completed successfully!"
            ;;
        "start")
            log "Starting services..."
            start_services
            health_check
            show_status
            ;;
        "stop")
            log "Stopping services..."
            docker-compose down
            info "Services stopped"
            ;;
        "restart")
            log "Restarting services..."
            docker-compose restart
            health_check
            info "Services restarted"
            ;;
        "status")
            show_status
            ;;
        "logs")
            docker-compose logs -f "${2:-energy-clustering}"
            ;;
        "backup")
            backup_data
            ;;
        "update")
            log "Updating application..."
            docker-compose pull
            build_images
            docker-compose up -d --force-recreate energy-clustering
            health_check
            info "Update completed"
            ;;
        "shell")
            docker-compose exec energy-clustering bash
            ;;
        "clean")
            log "Cleaning up..."
            docker-compose down -v --remove-orphans
            docker system prune -f
            info "Cleanup completed"
            ;;
        *)
            echo "Usage: $0 {deploy|start|stop|restart|status|logs|backup|update|shell|clean}"
            echo ""
            echo "Commands:"
            echo "  deploy  - Full deployment with prerequisites check"
            echo "  start   - Start all services"
            echo "  stop    - Stop all services"
            echo "  restart - Restart services"
            echo "  status  - Show deployment status"
            echo "  logs    - Show application logs"
            echo "  backup  - Create backup of data and database"
            echo "  update  - Update application to latest version"
            echo "  shell   - Access application shell"
            echo "  clean   - Clean up containers and volumes"
            exit 1
            ;;
    esac
}

# Run main function
main "$@"