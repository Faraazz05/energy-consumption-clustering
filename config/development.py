"""
Development Configuration
Environment settings for local development and testing.
"""

import os
from pathlib import Path

class DevelopmentConfig:
    # Environment
    DEBUG = True
    TESTING = False
    ENV = 'development'
    
    # Application settings
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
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
    MAX_CLUSTERS = 20
    MIN_CLUSTERS = 2
    
    # Data generation settings
    DEFAULT_CUSTOMERS = 10000
    MIN_CUSTOMERS = 100
    MAX_CUSTOMERS = 100000
    DEFAULT_MONTHS = 12
    MIN_MONTHS = 1
    MAX_MONTHS = 36
    ANOMALY_RATE = 0.05
    
    # Logging
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'DEBUG')
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    
    # Performance settings
    CACHE_TTL = 300  # 5 minutes
    MAX_WORKERS = 4
    TIMEOUT = 120
    
    # API settings
    API_PREFIX = '/api'
    API_VERSION = 'v1'
    
    # Feature engineering
    MAX_FEATURES = 100
    FEATURE_SELECTION_METHODS = [
        'variance_threshold',
        'correlation',
        'mutual_info',
        'random_forest',
        'lasso'
    ]
    
    # Visualization
    PLOTLY_THEME = 'plotly_dark'
    DEFAULT_COLORS = [
        '#64ffda', '#4ecdc4', '#45b7d1', '#f9ca24', 
        '#f0932b', '#eb4d4b', '#6c5ce7', '#a29bfe'
    ]
    
    # Development-specific settings
    FLASK_DEBUG = True
    RELOAD_TEMPLATES = True
    EXPLAIN_TEMPLATE_LOADING = False
    
    # Asset compilation (for development)
    SCSS_COMPILE = True
    JS_MINIFY = False
    CSS_MINIFY = False
    
    # Database (if needed for future extensions)
    DATABASE_URL = os.environ.get('DATABASE_URL', 'sqlite:///dev_energy_clustering.db')
    
    # External services (development endpoints)
    EXTERNAL_API_BASE_URL = 'http://localhost:8080/api'
    EXTERNAL_API_TIMEOUT = 30
    
    @classmethod
    def init_app(cls, app):
        """Initialize application with development settings"""
        # Set up logging
        import logging
        logging.basicConfig(
            level=getattr(logging, cls.LOG_LEVEL),
            format=cls.LOG_FORMAT,
            datefmt=cls.LOG_DATE_FORMAT
        )
        
        # Create log file handler
        if not (cls.LOG_DIR / 'app.log').exists():
            (cls.LOG_DIR / 'app.log').touch()
            
        # Development-specific initializations
        print(f"🚀 Development server starting on {cls.HOST}:{cls.PORT}")
        print(f"📁 Base directory: {cls.BASE_DIR}")
        print(f"📊 Data directory: {cls.DATA_DIR}")
        print(f"🤖 Model directory: {cls.MODEL_DIR}")
        print(f"📝 Log level: {cls.LOG_LEVEL}")
        
        return app

# Backwards compatibility
Config = DevelopmentConfig