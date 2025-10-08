"""
Test package initialization.
This file makes the tests directory a Python package.
"""

__version__ = "1.0.0"
__author__ = "Energy Analytics Team"

# Test configuration
TEST_DATA_SIZE = 1000
TEST_CLUSTERS = 5
TEST_RANDOM_STATE = 42

# Test data paths (relative to test directory)
TEST_DATA_DIR = "fixtures"
SAMPLE_CSV = "sample_energy_data.csv"
SAMPLE_PROCESSED = "processed_energy_data.csv"

# Test thresholds
MIN_SILHOUETTE_SCORE = 0.3
MAX_DAVIES_BOULDIN_SCORE = 2.0
MIN_CALINSKI_HARABASZ_SCORE = 100

# Test timeouts (seconds)
API_TIMEOUT = 30
MODEL_TRAINING_TIMEOUT = 120
DATA_GENERATION_TIMEOUT = 60

print("Energy Clustering Test Suite v1.0.0 - Initialized")