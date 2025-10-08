"""
Pytest configuration and shared fixtures for energy clustering tests.
Provides reusable test data, mock objects, and testing utilities.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch
import os
import sys

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.data_generator import EnergyDataGenerator
from src.data_preprocessing import DataPreprocessor
from src.clustering import KMeansClusterer
from src.evaluation import ClusteringEvaluator


# ============================================================================
# Session-scoped fixtures (expensive, created once per test session)
# ============================================================================

@pytest.fixture(scope="session")
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = Path(tempfile.mkdtemp(prefix="energy_test_"))
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture(scope="session") 
def test_data_dir(temp_dir):
    """Create test data directory structure."""
    data_dir = temp_dir / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    sample_dir = data_dir / "sample"
    
    for directory in [raw_dir, processed_dir, sample_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    
    return data_dir


@pytest.fixture(scope="session")
def sample_energy_data():
    """Generate consistent sample energy consumption data for testing."""
    np.random.seed(42)
    
    n_samples = 1000
    data = {
        'customer_id': range(1, n_samples + 1),
        'monthly_consumption_kwh': np.random.normal(300, 100, n_samples),
        'annual_income': np.random.normal(60000, 20000, n_samples),
        'household_size': np.random.randint(1, 6, n_samples),
        'customer_age': np.random.randint(25, 70, n_samples),
        'has_solar_panels': np.random.choice([True, False], n_samples),
        'has_electric_vehicle': np.random.choice([True, False], n_samples),
        'property_type': np.random.choice(['apartment', 'house', 'condo'], n_samples),
        'segment': np.random.choice(['eco_conscious', 'average_family', 'high_consumer'], n_samples),
        'date': pd.date_range('2023-01-01', periods=n_samples, freq='D')[:n_samples]
    }
    
    # Ensure positive consumption values
    data['monthly_consumption_kwh'] = np.abs(data['monthly_consumption_kwh'])
    
    # Ensure positive income values
    data['annual_income'] = np.abs(data['annual_income'])
    
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def small_energy_data():
    """Generate small dataset for quick tests."""
    np.random.seed(42)
    
    n_samples = 100
    data = {
        'customer_id': range(1, n_samples + 1),
        'monthly_consumption_kwh': np.random.normal(300, 50, n_samples),
        'annual_income': np.random.normal(60000, 15000, n_samples),
        'household_size': np.random.randint(1, 5, n_samples),
        'customer_age': np.random.randint(25, 65, n_samples),
        'has_solar_panels': np.random.choice([True, False], n_samples),
        'has_electric_vehicle': np.random.choice([True, False], n_samples),
        'segment': np.random.choice(['eco_conscious', 'average_family', 'high_consumer'], n_samples)
    }
    
    # Ensure positive values
    data['monthly_consumption_kwh'] = np.abs(data['monthly_consumption_kwh'])
    data['annual_income'] = np.abs(data['annual_income'])
    
    return pd.DataFrame(data)


# ============================================================================
# Function-scoped fixtures (created for each test function)
# ============================================================================

@pytest.fixture
def data_generator():
    """Provide EnergyDataGenerator instance."""
    return EnergyDataGenerator(random_state=42)


@pytest.fixture
def data_preprocessor():
    """Provide DataPreprocessor instance."""
    return DataPreprocessor()


@pytest.fixture
def kmeans_clusterer():
    """Provide KMeansClusterer instance."""
    return KMeansClusterer(n_clusters=3, random_state=42)


@pytest.fixture
def clustering_evaluator():
    """Provide ClusteringEvaluator instance."""
    return ClusteringEvaluator()


@pytest.fixture
def sample_features_matrix():
    """Generate sample feature matrix for clustering tests."""
    np.random.seed(42)
    return np.random.randn(200, 8)  # 200 samples, 8 features


@pytest.fixture
def sample_cluster_labels():
    """Generate sample cluster labels."""
    np.random.seed(42)
    return np.random.randint(0, 3, 200)


@pytest.fixture
def sample_csv_file(tmp_path, small_energy_data):
    """Create a temporary CSV file with sample data."""
    csv_file = tmp_path / "sample_data.csv"
    small_energy_data.to_csv(csv_file, index=False)
    return csv_file


@pytest.fixture
def mock_trained_model():
    """Mock trained clustering model."""
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 2, 0, 1, 2] * 10)
    model.labels_ = np.array([0, 1, 2, 0, 1, 2] * 10)
    model.cluster_centers_ = np.random.randn(3, 5)
    model.n_clusters = 3
    model.inertia_ = 100.5
    return model


@pytest.fixture
def mock_flask_app():
    """Mock Flask application for testing."""
    from unittest.mock import MagicMock
    
    app = MagicMock()
    app.config = {
        'TESTING': True,
        'DEBUG': True,
        'SECRET_KEY': 'test-secret-key'
    }
    
    return app


# ============================================================================
# Test utilities and helper functions
# ============================================================================

@pytest.fixture
def assert_dataframe_equal():
    """Utility function for comparing DataFrames in tests."""
    def _assert_equal(df1, df2, check_dtype=True, check_index=True):
        """Assert that two DataFrames are equal."""
        pd.testing.assert_frame_equal(
            df1, df2, 
            check_dtype=check_dtype, 
            check_index=check_index,
            check_categorical=False
        )
    return _assert_equal


@pytest.fixture
def assert_array_equal():
    """Utility function for comparing NumPy arrays in tests."""
    def _assert_equal(arr1, arr2, decimal=6):
        """Assert that two arrays are equal."""
        np.testing.assert_array_almost_equal(arr1, arr2, decimal=decimal)
    return _assert_equal


@pytest.fixture
def create_test_model_file(tmp_path):
    """Create a temporary model file for testing."""
    def _create_file(model_data=None):
        import joblib
        
        model_file = tmp_path / "test_model.pkl"
        
        if model_data is None:
            # Create dummy model data
            model_data = {
                'model': MagicMock(),
                'scaler': MagicMock(),
                'feature_names': ['feature_1', 'feature_2', 'feature_3'],
                'metadata': {'version': '1.0.0', 'created_at': '2023-01-01'}
            }
        
        joblib.dump(model_data, model_file)
        return model_file
    
    return _create_file


# ============================================================================
# Parameterized fixtures for testing different scenarios
# ============================================================================

@pytest.fixture(params=[2, 3, 5, 8])
def n_clusters_param(request):
    """Parametrized fixture for different cluster counts."""
    return request.param


@pytest.fixture(params=['kmeans', 'mini_batch_kmeans'])
def clustering_algorithm(request):
    """Parametrized fixture for different clustering algorithms."""
    return request.param


@pytest.fixture(params=[100, 500, 1000])
def dataset_size(request):
    """Parametrized fixture for different dataset sizes."""
    return request.param


@pytest.fixture(params=[42, 123, 999])
def random_state(request):
    """Parametrized fixture for different random states."""
    return request.param


# ============================================================================
# Mock fixtures for external dependencies
# ============================================================================

@pytest.fixture
def mock_external_api():
    """Mock external API calls."""
    with patch('requests.get') as mock_get, \
         patch('requests.post') as mock_post:
        
        # Configure mock responses
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {'status': 'success'}
        
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {'status': 'success'}
        
        yield {'get': mock_get, 'post': mock_post}


@pytest.fixture
def mock_file_operations():
    """Mock file I/O operations."""
    with patch('pandas.read_csv') as mock_read_csv, \
         patch('pandas.DataFrame.to_csv') as mock_to_csv, \
         patch('joblib.load') as mock_joblib_load, \
         patch('joblib.dump') as mock_joblib_dump:
        
        yield {
            'read_csv': mock_read_csv,
            'to_csv': mock_to_csv,
            'joblib_load': mock_joblib_load,
            'joblib_dump': mock_joblib_dump
        }


# ============================================================================
# Performance and benchmark fixtures
# ============================================================================

@pytest.fixture
def benchmark_data():
    """Generate larger dataset for performance benchmarking."""
    np.random.seed(42)
    
    n_samples = 10000
    data = pd.DataFrame({
        'feature_' + str(i): np.random.randn(n_samples) 
        for i in range(20)
    })
    
    return data


@pytest.fixture
def performance_threshold():
    """Define performance thresholds for benchmarking."""
    return {
        'clustering_time': 10.0,  # seconds
        'preprocessing_time': 5.0,  # seconds
        'evaluation_time': 2.0,  # seconds
        'memory_usage': 500  # MB
    }


# ============================================================================
# Flask application fixtures
# ============================================================================

@pytest.fixture
def client():
    """Create Flask test client."""
    os.environ['FLASK_ENV'] = 'testing'
    
    # Import here to avoid circular imports
    try:
        from app import create_app
        app = create_app(config_name='testing')
        
        with app.test_client() as client:
            with app.app_context():
                yield client
    except ImportError:
        # Fallback if app module not available
        pytest.skip("Flask app not available for testing")


@pytest.fixture
def app_context():
    """Provide Flask application context."""
    os.environ['FLASK_ENV'] = 'testing'
    
    try:
        from app import create_app
        app = create_app(config_name='testing')
        
        with app.app_context():
            yield app
    except ImportError:
        pytest.skip("Flask app not available for testing")


# ============================================================================
# Configuration and environment fixtures
# ============================================================================

@pytest.fixture
def test_config():
    """Provide test configuration dictionary."""
    return {
        'TESTING': True,
        'DEBUG': True,
        'SECRET_KEY': 'test-secret-key',
        'DATA_DIR': '/tmp/test_data',
        'MODEL_DIR': '/tmp/test_models',
        'RANDOM_STATE': 42,
        'DEFAULT_CLUSTERS': 5,
        'TIMEOUT': 30
    }


@pytest.fixture
def clean_environment():
    """Ensure clean environment variables for testing."""
    # Store original environment
    original_env = dict(os.environ)
    
    # Set test environment
    os.environ.update({
        'FLASK_ENV': 'testing',
        'TESTING': 'true',
        'DEBUG': 'true'
    })
    
    yield
    
    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


# ============================================================================
# Cleanup fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def cleanup_test_files():
    """Automatically cleanup test files after each test."""
    yield
    
    # Cleanup any test files that might have been created
    test_patterns = [
        '/tmp/test_*.csv',
        '/tmp/test_*.pkl',
        '/tmp/energy_test_*'
    ]
    
    import glob
    for pattern in test_patterns:
        for file_path in glob.glob(pattern):
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path, ignore_errors=True)
            except (OSError, PermissionError):
                pass  # Ignore cleanup errors


# ============================================================================
# Custom markers for test categorization
# ============================================================================

def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "api: mark test as API test"
    )
    config.addinivalue_line(
        "markers", "clustering: mark test as clustering-related"
    )
    config.addinivalue_line(
        "markers", "preprocessing: mark test as preprocessing-related"
    )
    config.addinivalue_line(
        "markers", "evaluation: mark test as evaluation-related"
    )
    config.addinivalue_line(
        "markers", "data: mark test as data-related"
    )


# ============================================================================
# Test collection hooks
# ============================================================================

def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers automatically."""
    for item in items:
        # Add markers based on file names
        if "test_data_generator" in item.nodeid:
            item.add_marker(pytest.mark.data)
        elif "test_preprocessing" in item.nodeid:
            item.add_marker(pytest.mark.preprocessing)
        elif "test_clustering" in item.nodeid:
            item.add_marker(pytest.mark.clustering)
        elif "test_evaluation" in item.nodeid:
            item.add_marker(pytest.mark.evaluation)
        elif "test_routes" in item.nodeid:
            item.add_marker(pytest.mark.api)
        elif "test_integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)
        
        # Add unit marker to most tests by default
        if not any(marker.name in ['integration', 'api'] for marker in item.iter_markers()):
            item.add_marker(pytest.mark.unit)