"""
Production Configuration
Environment settings for production deployment with security and performance optimizations.
"""

import os
from pathlib import Path

class ProductionConfig:
    # Environment
    DEBUG = False
    TESTING = False
    ENV = 'production'
    
    # Application settings
    SECRET_KEY = os.environ.get('SECRET_KEY')
    if not SECRET_KEY:
        raise ValueError("SECRET_KEY environment variable must be set in production")
    
    HOST = os.environ.get('FLASK_HOST', '0.0.0.0')
    PORT = int(os.environ.get('FLASK_PORT', 5000))
    
    # Directories
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / 'data'
    MODEL_DIR = BASE_DIR / 'models'
    LOG_DIR = BASE_DIR / 'logs'
    REPORT_DIR = BASE_DIR / 'reports'
    STATIC_DIR = BASE_DIR / 'static'
    TEMPLATE_DIR = BASE_DIR / 'app' / 'templates'
    
    # Create directories if they don't exist
    for directory in [DATA_DIR, MODEL_DIR, LOG_DIR, REPORT_DIR]:
        directory.mkdir(exist_ok=True)
    
    # Data paths
    RAW_DATA_PATH = DATA_DIR / 'raw'
    PROCESSED_DATA_PATH = DATA_DIR / 'processed'
    SAMPLE_DATA_PATH = DATA_DIR / 'sample'
    
    # Model paths
    KMEANS_MODEL_PATH = MODEL_DIR / 'kmeans_model.pkl'
    SCALER_PATH = MODEL_DIR / 'scaler.pkl'
    PCA_PATH = MODEL_DIR / 'pca.pkl'
    PREPROCESSOR_PATH = MODEL_DIR / 'preprocessor.pkl'
    
    # Clustering parameters
    RANDOM_STATE = 42
    MAX_CLUSTERS = 15  # Reduced for production
    MIN_CLUSTERS = 2
    
    # Data generation settings (production limits)
    DEFAULT_CUSTOMERS = 50000
    MIN_CUSTOMERS = 1000
    MAX_CUSTOMERS = 1000000  # Increased for production
    DEFAULT_MONTHS = 12
    MIN_MONTHS = 1
    MAX_MONTHS = 24  # Reduced for performance
    ANOMALY_RATE = 0.03  # Lower for production
    
    # Logging
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    
    # Performance settings
    CACHE_TTL = 3600  # 1 hour
    MAX_WORKERS = int(os.environ.get('MAX_WORKERS', 8))
    TIMEOUT = 300  # 5 minutes
    
    # API settings
    API_PREFIX = '/api'
    API_VERSION = 'v1'
    API_RATE_LIMIT = '100/hour'  # Rate limiting
    
    # Feature engineering
    MAX_FEATURES = 50  # Reduced for production
    FEATURE_SELECTION_METHODS = [
        'variance_threshold',
        'correlation',
        'random_forest'  # Faster methods only
    ]
    
    # Visualization
    PLOTLY_THEME = 'plotly_dark'
    DEFAULT_COLORS = [
        '#64ffda', '#4ecdc4', '#45b7d1', '#f9ca24', 
        '#f0932b', '#eb4d4b', '#6c5ce7', '#a29bfe'
    ]
    
    # Production-specific settings
    FLASK_DEBUG = False
    RELOAD_TEMPLATES = False
    EXPLAIN_TEMPLATE_LOADING = False
    
    # Asset optimization
    SCSS_COMPILE = False  # Pre-compiled in production
    JS_MINIFY = True
    CSS_MINIFY = True
    SEND_FILE_MAX_AGE_DEFAULT = 31536000  # 1 year cache
    
    # Security settings
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour
    
    # CORS settings
    CORS_ORIGINS = os.environ.get('CORS_ORIGINS', '').split(',')
    CORS_ALLOW_HEADERS = ['Content-Type', 'Authorization']
    CORS_METHODS = ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS']
    
    # Database (if needed for future extensions)
    DATABASE_URL = os.environ.get('DATABASE_URL', 'postgresql://localhost/energy_clustering_prod')
    DATABASE_POOL_SIZE = int(os.environ.get('DATABASE_POOL_SIZE', 10))
    DATABASE_POOL_TIMEOUT = int(os.environ.get('DATABASE_POOL_TIMEOUT', 30))
    
    # External services
    EXTERNAL_API_BASE_URL = os.environ.get('EXTERNAL_API_BASE_URL', 'https://api.energy-service.com/v1')
    EXTERNAL_API_TIMEOUT = int(os.environ.get('EXTERNAL_API_TIMEOUT', 10))
    EXTERNAL_API_KEY = os.environ.get('EXTERNAL_API_KEY')
    
    # Monitoring and observability
    SENTRY_DSN = os.environ.get('SENTRY_DSN')
    DATADOG_API_KEY = os.environ.get('DATADOG_API_KEY')
    PROMETHEUS_METRICS = True
    
    # File upload limits
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB
    UPLOAD_EXTENSIONS = ['.csv', '.xlsx', '.json']
    
    # Model serving
    MODEL_CACHE_SIZE = int(os.environ.get('MODEL_CACHE_SIZE', 3))
    MODEL_PREDICTION_BATCH_SIZE = int(os.environ.get('MODEL_PREDICTION_BATCH_SIZE', 1000))
    
    # Health check
    HEALTH_CHECK_TIMEOUT = 5
    HEALTH_CHECK_INTERVAL = 30
    
    # Resource limits
    MEMORY_LIMIT_MB = int(os.environ.get('MEMORY_LIMIT_MB', 2048))
    CPU_LIMIT_CORES = float(os.environ.get('CPU_LIMIT_CORES', 2.0))
    
    @classmethod
    def init_app(cls, app):
        """Initialize application with production settings"""
        import logging
        from logging.handlers import RotatingFileHandler
        
        # Production logging setup
        if not app.debug:
            # File handler with rotation
            log_file = cls.LOG_DIR / 'app.log'
            file_handler = RotatingFileHandler(
                log_file, 
                maxBytes=10240000,  # 10MB
                backupCount=10
            )
            file_handler.setFormatter(logging.Formatter(
                cls.LOG_FORMAT,
                datefmt=cls.LOG_DATE_FORMAT
            ))
            file_handler.setLevel(getattr(logging, cls.LOG_LEVEL))
            app.logger.addHandler(file_handler)
            
            # Error file handler
            error_file = cls.LOG_DIR / 'error.log'
            error_handler = RotatingFileHandler(
                error_file,
                maxBytes=10240000,
                backupCount=5
            )
            error_handler.setFormatter(logging.Formatter(
                '%(asctime)s %(levelname)s: %(message)s '
                '[in %(pathname)s:%(lineno)d]'
            ))
            error_handler.setLevel(logging.ERROR)
            app.logger.addHandler(error_handler)
            
            app.logger.setLevel(getattr(logging, cls.LOG_LEVEL))
            app.logger.info('Energy Clustering application startup (Production)')
        
        # Initialize monitoring
        if cls.SENTRY_DSN:
            try:
                import sentry_sdk
                from sentry_sdk.integrations.flask import FlaskIntegration
                
                sentry_sdk.init(
                    dsn=cls.SENTRY_DSN,
                    integrations=[FlaskIntegration()],
                    traces_sample_rate=0.1,
                    environment='production'
                )
                app.logger.info('Sentry monitoring initialized')
            except ImportError:
                app.logger.warning('Sentry SDK not available')
        
        # Validate required environment variables
        required_vars = ['SECRET_KEY']
        missing_vars = [var for var in required_vars if not os.environ.get(var)]
        if missing_vars:
            raise ValueError(f"Missing required environment variables: {missing_vars}")
        
        print(f"🚀 Production server starting on {cls.HOST}:{cls.PORT}")
        print(f"📊 Max workers: {cls.MAX_WORKERS}")
        print(f"🔒 Security features enabled")
        print(f"📈 Monitoring configured")
        
        return app

# Backwards compatibility
Config = ProductionConfig