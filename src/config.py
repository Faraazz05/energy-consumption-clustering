"""
Configuration Management for Energy Consumption Clustering
Handles different environment configurations
"""

import os
from pathlib import Path

class Config:
    """Base configuration class"""

    # Basic Flask config
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'

    # Application paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / 'data'
    MODEL_DIR = BASE_DIR / 'models'
    LOG_DIR = BASE_DIR / 'logs'
    REPORT_DIR = BASE_DIR / 'reports'

    # Ensure directories exist
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    # Data file paths
    RAW_DATA_PATH = DATA_DIR / 'raw'
    PROCESSED_DATA_PATH = DATA_DIR / 'processed'
    SAMPLE_DATA_PATH = DATA_DIR / 'sample'

    # Model file paths
    KMEANS_MODEL_PATH = MODEL_DIR / 'kmeans_model.pkl'
    SCALER_PATH = MODEL_DIR / 'scaler.pkl'
    PCA_PATH = MODEL_DIR / 'pca.pkl'

    # Clustering parameters
    RANDOM_STATE = 42
    MAX_CLUSTERS = 20
    MIN_CLUSTERS = 2

    # Data generation parameters
    DEFAULT_SAMPLES = 10000
    MIN_SAMPLES = 1000
    MAX_SAMPLES = 100000

    # Application settings
    HOST = '0.0.0.0'
    PORT = 5000
    THREADS_PER_PAGE = 2

    # Logging configuration
    LOG_LEVEL = os.environ.get('LOG_LEVEL', 'INFO')

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False
    LOG_LEVEL = 'DEBUG'

class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    TESTING = False
    SECRET_KEY = os.environ.get('SECRET_KEY')
    if not SECRET_KEY:
        raise ValueError("No SECRET_KEY set for production environment")

class TestingConfig(Config):
    """Testing configuration"""
    DEBUG = True
    TESTING = True
    WTF_CSRF_ENABLED = False
    LOG_LEVEL = 'DEBUG'

# Configuration dictionary
config_by_name = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}
