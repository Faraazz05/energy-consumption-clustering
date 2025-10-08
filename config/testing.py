"""
Testing Configuration
Environment settings for running tests with isolated, reproducible conditions.
"""

import os
import tempfile
from pathlib import Path

class TestingConfig:
    # Environment
    DEBUG = True
    TESTING = True
    ENV = 'testing'
    
    # Application settings
    SECRET_KEY = 'test-secret-key-not-for-production'
    HOST = '127.0.0.1'
    PORT = 5001  # Different port for testing
    
    # Use temporary directories for testing
    BASE_DIR = Path(tempfile.mkdtemp(prefix='energy_clustering_test_'))
    DATA_DIR = BASE_DIR / 'data'
    MODEL_DIR = BASE_DIR / 'models'
    LOG_DIR = BASE_DIR / 'logs'
    REPORT_DIR = BASE_DIR / 'reports'
    STATIC_DIR = BASE_DIR / 'static'
    TEMPLATE_DIR = Path(__file__).parent.parent / 'app' / 'templates'
    
    # Create test directories
    for directory in [DATA_DIR, MODEL_DIR, LOG_DIR, REPORT_DIR, STATIC_DIR]:
        directory.mkdir(exist_ok=True, parents=True)
    
    # Data paths
    RAW_DATA_PATH = DATA_DIR / 'raw'
    PROCESSED_DATA_PATH = DATA_DIR / 'processed'
    SAMPLE_DATA_PATH = DATA_DIR / 'sample'
    
    # Create data subdirectories
    for data_path in [RAW_DATA_PATH, PROCESSED_DATA_PATH, SAMPLE_DATA_PATH]:
        data_path.mkdir(exist_ok=True, parents=True)
    
    # Model paths
    KMEANS_MODEL_PATH = MODEL_DIR / 'test_kmeans_model.pkl'
    SCALER_PATH = MODEL_DIR / 'test_scaler.pkl'
    PCA_PATH = MODEL_DIR / 'test_pca.pkl'
    PREPROCESSOR_PATH = MODEL_DIR / 'test_preprocessor.pkl'
    
    # Clustering parameters (smaller for faster tests)
    RANDOM_STATE = 42
    MAX_CLUSTERS = 8  # Reduced for testing
    MIN_CLUSTERS = 2
    
    # Data generation settings (smaller datasets for testing)
    DEFAULT_CUSTOMERS = 1000
    MIN_CUSTOMERS = 50
    MAX_CUSTOMERS = 5000
    DEFAULT_MONTHS = 6
    MIN_MONTHS = 1
    MAX_MONTHS = 12
    ANOMALY_RATE = 0.1  # Higher for testing edge cases
    
    # Logging
    LOG_LEVEL = 'DEBUG'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    
    # Performance settings (optimized for speed)
    CACHE_TTL = 0  # No caching in tests
    MAX_WORKERS = 1  # Single threaded for predictable tests
    TIMEOUT = 30  # Shorter timeout for tests
    
    # API settings
    API_PREFIX = '/api'
    API_VERSION = 'v1'
    
    # Feature engineering (simplified for tests)
    MAX_FEATURES = 20
    FEATURE_SELECTION_METHODS = [
        'variance_threshold',
        'correlation'  # Only fast methods for testing
    ]
    
    # Visualization
    PLOTLY_THEME = 'plotly_white'  # Simpler theme for testing
    DEFAULT_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    # Testing-specific settings
    FLASK_DEBUG = True
    RELOAD_TEMPLATES = False  # Don't reload in tests
    EXPLAIN_TEMPLATE_LOADING = False
    
    # Asset compilation (disabled for tests)
    SCSS_COMPILE = False
    JS_MINIFY = False
    CSS_MINIFY = False
    
    # Database (in-memory for tests)
    DATABASE_URL = 'sqlite:///:memory:'
    
    # External services (mock endpoints)
    EXTERNAL_API_BASE_URL = 'http://mock-api.test/api'
    EXTERNAL_API_TIMEOUT = 5
    
    # File upload limits (smaller for tests)
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024  # 1MB
    UPLOAD_EXTENSIONS = ['.csv']
    
    # Model serving (minimal for tests)
    MODEL_CACHE_SIZE = 1
    MODEL_PREDICTION_BATCH_SIZE = 100
    
    # Health check
    HEALTH_CHECK_TIMEOUT = 1
    HEALTH_CHECK_INTERVAL = 5
    
    # Resource limits (minimal for tests)
    MEMORY_LIMIT_MB = 512
    CPU_LIMIT_CORES = 1.0
    
    # Test-specific configurations
    WTF_CSRF_ENABLED = False  # Disable CSRF for testing
    PRESERVE_CONTEXT_ON_EXCEPTION = False
    
    # Test database settings
    SQLALCHEMY_DATABASE_URI = 'sqlite:///:memory:'
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Prevent network calls in tests
    TESTING_MODE = True
    MOCK_EXTERNAL_SERVICES = True
    
    @classmethod
    def init_app(cls, app):
        """Initialize application with testing settings"""
        import logging
        
        # Set up minimal logging for tests
        logging.basicConfig(
            level=logging.DEBUG,
            format=cls.LOG_FORMAT,
            datefmt=cls.LOG_DATE_FORMAT
        )
        
        # Suppress verbose logs from libraries
        logging.getLogger('werkzeug').setLevel(logging.WARNING)
        logging.getLogger('urllib3').setLevel(logging.WARNING)
        
        app.logger.info('Energy Clustering application startup (Testing)')
        
        # Create sample test data
        cls._create_test_data()
        
        return app
    
    @classmethod
    def _create_test_data(cls):
        """Create minimal test data files"""
        import pandas as pd
        import numpy as np
        
        # Create sample CSV for testing
        np.random.seed(42)
        test_data = pd.DataFrame({
            'customer_id': range(1, 101),
            'monthly_consumption_kwh': np.random.normal(300, 100, 100),
            'annual_income': np.random.normal(60000, 20000, 100),
            'household_size': np.random.randint(1, 6, 100),
            'customer_age': np.random.randint(25, 70, 100),
            'has_solar_panels': np.random.choice([True, False], 100),
            'has_electric_vehicle': np.random.choice([True, False], 100),
            'segment': np.random.choice(['eco_conscious', 'average_family', 'high_consumer'], 100)
        })
        
        # Save test data
        sample_file = cls.SAMPLE_DATA_PATH / 'test_energy_data.csv'
        test_data.to_csv(sample_file, index=False)
        
        # Create processed test data
        processed_file = cls.PROCESSED_DATA_PATH / 'test_processed_data.csv'
        test_data.to_csv(processed_file, index=False)
    
    @classmethod
    def cleanup(cls):
        """Clean up test directories and files"""
        import shutil
        
        try:
            if cls.BASE_DIR.exists():
                shutil.rmtree(cls.BASE_DIR)
        except (OSError, PermissionError):
            pass  # Ignore cleanup errors

# Test utilities
class TestDataGenerator:
    """Utility class for generating test data in tests"""
    
    @staticmethod
    def generate_test_customers(n_customers=100):
        """Generate test customer data"""
        import numpy as np
        import pandas as pd
        
        np.random.seed(42)
        return pd.DataFrame({
            'customer_id': range(1, n_customers + 1),
            'monthly_consumption_kwh': np.random.normal(300, 100, n_customers),
            'annual_income': np.random.normal(60000, 20000, n_customers),
            'household_size': np.random.randint(1, 6, n_customers),
            'customer_age': np.random.randint(25, 70, n_customers),
            'has_solar_panels': np.random.choice([True, False], n_customers),
            'has_electric_vehicle': np.random.choice([True, False], n_customers),
            'segment': np.random.choice(['eco_conscious', 'average_family', 'high_consumer'], n_customers)
        })
    
    @staticmethod
    def generate_test_features(n_samples=100, n_features=10):
        """Generate test feature matrix"""
        import numpy as np
        
        np.random.seed(42)
        return np.random.randn(n_samples, n_features)
    
    @staticmethod
    def generate_test_labels(n_samples=100, n_clusters=3):
        """Generate test cluster labels"""
        import numpy as np
        
        np.random.seed(42)
        return np.random.randint(0, n_clusters, n_samples)

# Backwards compatibility
Config = TestingConfig