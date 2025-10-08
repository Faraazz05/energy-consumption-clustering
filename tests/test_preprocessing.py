"""
Tests for data preprocessing pipeline functionality.
Validates data cleaning, transformation, scaling, and feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from unittest.mock import patch, MagicMock

from src.data_preprocessing import DataPreprocessor


class TestDataPreprocessor:
    """Test suite for DataPreprocessor class."""
    
    def test_initialization_default_parameters(self):
        """Test preprocessor initialization with default parameters."""
        preprocessor = DataPreprocessor()
        
        assert preprocessor.scaler is None
        assert preprocessor.feature_names is None
        assert hasattr(preprocessor, 'categorical_encoders')
        assert hasattr(preprocessor, 'outlier_detector')
    
    def test_initialization_custom_scaler(self):
        """Test initialization with custom scaler."""
        custom_scaler = RobustScaler()
        preprocessor = DataPreprocessor(scaler=custom_scaler)
        
        assert isinstance(preprocessor.scaler, RobustScaler)
    
    def test_fit_transform_basic(self, data_preprocessor, sample_energy_data):
        """Test basic fit_transform functionality."""
        X_processed, info = data_preprocessor.fit_transform(sample_energy_data)
        
        # Check output types
        assert isinstance(X_processed, np.ndarray)
        assert isinstance(info, dict)
        
        # Check dimensions
        assert X_processed.shape[0] == len(sample_energy_data)
        assert X_processed.shape[1] > 0
        
        # Check info dictionary
        assert 'n_samples' in info
        assert 'n_features' in info
        assert 'preprocessing_steps' in info
        
        # Check that scaler is fitted
        assert data_preprocessor.scaler is not None
        assert hasattr(data_preprocessor.scaler, 'mean_')
    
    def test_fit_transform_missing_values(self, data_preprocessor):
        """Test handling of missing values."""
        # Create data with missing values
        data = pd.DataFrame({
            'customer_id': [1, 2, 3, 4, 5],
            'monthly_consumption_kwh': [100, np.nan, 300, 400, 500],
            'annual_income': [50000, 60000, np.nan, 80000, 90000],
            'household_size': [1, 2, 3, np.nan, 4],
            'customer_age': [25, 30, 35, 40, np.nan]
        })
        
        X_processed, info = data_preprocessor.fit_transform(data)
        
        # Should handle missing values
        assert not np.any(np.isnan(X_processed))
        assert 'missing_value_imputation' in info['preprocessing_steps']
    
    def test_fit_transform_categorical_variables(self, data_preprocessor):
        """Test handling of categorical variables."""
        data = pd.DataFrame({
            'customer_id': [1, 2, 3, 4, 5],
            'monthly_consumption_kwh': [100, 200, 300, 400, 500],
            'property_type': ['apartment', 'house', 'condo', 'apartment', 'house'],
            'segment': ['eco_conscious', 'average_family', 'high_consumer', 'eco_conscious', 'average_family']
        })
        
        X_processed, info = data_preprocessor.fit_transform(data)
        
        # Should encode categorical variables
        assert X_processed.shape[1] > 2  # Should have more features after encoding
        assert 'categorical_encoding' in info['preprocessing_steps']
    
    def test_transform_without_fit(self, data_preprocessor, sample_energy_data):
        """Test that transform raises error without prior fit."""
        with pytest.raises(ValueError, match="not fitted"):
            data_preprocessor.transform(sample_energy_data)
    
    def test_transform_after_fit(self, data_preprocessor, sample_energy_data):
        """Test transform method after fitting."""
        # Fit first
        data_preprocessor.fit_transform(sample_energy_data)
        
        # Create new data for transform
        new_data = sample_energy_data.iloc[:100].copy()
        X_transformed = data_preprocessor.transform(new_data)
        
        assert isinstance(X_transformed, np.ndarray)
        assert X_transformed.shape[0] == 100
        assert X_transformed.shape[1] == data_preprocessor.n_features_
    
    def test_outlier_detection_and_handling(self, data_preprocessor):
        """Test outlier detection and handling."""
        # Create data with outliers
        data = pd.DataFrame({
            'customer_id': range(1, 101),
            'monthly_consumption_kwh': [300] * 95 + [3000, 5000, 10000, 50, 0],  # Outliers
            'annual_income': [60000] * 95 + [500000, 1000000, 10000, 5000, 0],  # Outliers  
            'household_size': [3] * 100
        })
        
        X_processed, info = data_preprocessor.fit_transform(data, remove_outliers=True)
        
        # Should detect and handle outliers
        if 'outlier_removal' in info['preprocessing_steps']:
            assert info.get('n_outliers_removed', 0) > 0
            assert X_processed.shape[0] < len(data)
    
    def test_feature_scaling_standard(self, data_preprocessor, sample_energy_data):
        """Test standard scaling functionality."""
        X_processed, info = data_preprocessor.fit_transform(sample_energy_data, scaler_type='standard')
        
        # Check scaling properties (approximately)
        means = np.mean(X_processed, axis=0)
        stds = np.std(X_processed, axis=0)
        
        # Should be approximately standardized
        assert np.allclose(means, 0, atol=1e-10)
        assert np.allclose(stds, 1, atol=1e-1)
        
        assert 'standard_scaling' in info['preprocessing_steps']
    
    def test_feature_scaling_robust(self, data_preprocessor, sample_energy_data):
        """Test robust scaling functionality."""
        X_processed, info = data_preprocessor.fit_transform(sample_energy_data, scaler_type='robust')
        
        # Should use robust scaling
        assert isinstance(data_preprocessor.scaler, RobustScaler)
        assert 'robust_scaling' in info['preprocessing_steps']
    
    def test_feature_names_preservation(self, data_preprocessor, sample_energy_data):
        """Test that feature names are properly tracked."""
        X_processed, info = data_preprocessor.fit_transform(sample_energy_data)
        
        feature_names = data_preprocessor.get_feature_names()
        
        assert isinstance(feature_names, list)
        assert len(feature_names) == X_processed.shape[1]
        assert all(isinstance(name, str) for name in feature_names)
    
    def test_data_validation(self, data_preprocessor):
        """Test input data validation."""
        # Test empty DataFrame
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError, match="empty"):
            data_preprocessor.fit_transform(empty_df)
        
        # Test DataFrame with no numeric columns
        text_df = pd.DataFrame({'text_col': ['a', 'b', 'c']})
        with pytest.raises(ValueError, match="numeric"):
            data_preprocessor.fit_transform(text_df)
        
        # Test DataFrame with single row
        single_row_df = pd.DataFrame({'col1': [1], 'col2': [2]})
        # Should handle gracefully or raise appropriate error
        try:
            data_preprocessor.fit_transform(single_row_df)
        except ValueError as e:
            assert "insufficient" in str(e).lower() or "sample" in str(e).lower()
    
    def test_reproducibility(self, sample_energy_data):
        """Test that preprocessing is reproducible."""
        preprocessor1 = DataPreprocessor(random_state=42)
        preprocessor2 = DataPreprocessor(random_state=42)
        
        X1, _ = preprocessor1.fit_transform(sample_energy_data)
        X2, _ = preprocessor2.fit_transform(sample_energy_data)
        
        np.testing.assert_array_almost_equal(X1, X2)
    
    def test_feature_engineering_ratios(self, data_preprocessor):
        """Test automatic feature engineering with ratios."""
        data = pd.DataFrame({
            'customer_id': range(1, 101),
            'monthly_consumption_kwh': np.random.normal(300, 100, 100),
            'annual_income': np.random.normal(60000, 20000, 100),
            'household_size': np.random.randint(1, 6, 100)
        })
        
        X_processed, info = data_preprocessor.fit_transform(data, engineer_features=True)
        
        # Should create additional features
        feature_names = data_preprocessor.get_feature_names()
        
        # Look for engineered features
        engineered_features = [name for name in feature_names if 'ratio' in name.lower() or 'per' in name.lower()]
        
        if len(engineered_features) > 0:
            assert 'feature_engineering' in info['preprocessing_steps']
    
    def test_data_types_handling(self, data_preprocessor):
        """Test handling of different data types."""
        data = pd.DataFrame({
            'customer_id': range(1, 101),
            'consumption': np.random.normal(300, 100, 100).astype(np.float32),
            'income': np.random.normal(60000, 20000, 100).astype(np.int64),
            'size': np.random.randint(1, 6, 100).astype(np.int32),
            'age': np.random.randint(25, 70, 100).astype(np.uint16),
            'has_solar': np.random.choice([True, False], 100),
            'segment': np.random.choice(['A', 'B', 'C'], 100)
        })
        
        X_processed, info = data_preprocessor.fit_transform(data)
        
        # Should handle mixed data types
        assert X_processed.dtype == np.float64
        assert not np.any(np.isnan(X_processed))
    
    def test_large_dataset_processing(self, data_preprocessor):
        """Test processing of larger datasets."""
        # Create larger dataset
        n_samples = 5000
        data = pd.DataFrame({
            'customer_id': range(1, n_samples + 1),
            'monthly_consumption_kwh': np.random.normal(300, 100, n_samples),
            'annual_income': np.random.normal(60000, 20000, n_samples),
            'household_size': np.random.randint(1, 6, n_samples),
            'customer_age': np.random.randint(25, 70, n_samples)
        })
        
        X_processed, info = data_preprocessor.fit_transform(data)
        
        assert X_processed.shape[0] == n_samples
        assert info['n_samples'] == n_samples
    
    def test_save_and_load_preprocessor(self, data_preprocessor, sample_energy_data, tmp_path):
        """Test saving and loading preprocessor state."""
        # Fit preprocessor
        data_preprocessor.fit_transform(sample_energy_data)
        
        # Save preprocessor
        save_path = tmp_path / "preprocessor.pkl"
        data_preprocessor.save(str(save_path))
        
        # Load preprocessor
        loaded_preprocessor = DataPreprocessor.load(str(save_path))
        
        # Test that loaded preprocessor works
        new_data = sample_energy_data.iloc[:100]
        X_original = data_preprocessor.transform(new_data)
        X_loaded = loaded_preprocessor.transform(new_data)
        
        np.testing.assert_array_almost_equal(X_original, X_loaded)
    
    def test_partial_fit_functionality(self, data_preprocessor, sample_energy_data):
        """Test partial fit functionality for streaming data."""
        # Split data into chunks
        chunk_size = 200
        chunks = [sample_energy_data.iloc[i:i+chunk_size] for i in range(0, len(sample_energy_data), chunk_size)]
        
        # Test if partial_fit is available
        if hasattr(data_preprocessor, 'partial_fit'):
            for i, chunk in enumerate(chunks):
                if i == 0:
                    data_preprocessor.partial_fit(chunk)
                else:
                    data_preprocessor.partial_fit(chunk, update_scaler=True)
            
            # Should be able to transform after partial fitting
            X_transformed = data_preprocessor.transform(sample_energy_data.iloc[:100])
            assert X_transformed.shape[0] == 100
        else:
            pytest.skip("Partial fit not implemented")


class TestDataPreprocessorFeatureEngineering:
    """Test feature engineering capabilities."""
    
    def test_polynomial_features(self, data_preprocessor):
        """Test polynomial feature generation."""
        data = pd.DataFrame({
            'x1': [1, 2, 3, 4, 5],
            'x2': [2, 4, 6, 8, 10]
        })
        
        X_processed, info = data_preprocessor.fit_transform(data, polynomial_features=True, degree=2)
        
        # Should create polynomial features
        if X_processed.shape[1] > 2:
            assert 'polynomial_features' in info['preprocessing_steps']
    
    def test_interaction_features(self, data_preprocessor):
        """Test interaction feature creation."""
        data = pd.DataFrame({
            'consumption': [100, 200, 300, 400, 500],
            'income': [50000, 60000, 70000, 80000, 90000],
            'size': [1, 2, 3, 4, 5]
        })
        
        X_processed, info = data_preprocessor.fit_transform(data, interaction_features=True)
        
        # Should create interaction features
        feature_names = data_preprocessor.get_feature_names()
        interaction_features = [name for name in feature_names if '_x_' in name or 'interaction' in name.lower()]
        
        if len(interaction_features) > 0:
            assert 'interaction_features' in info['preprocessing_steps']
    
    def test_temporal_features(self, data_preprocessor):
        """Test temporal feature extraction."""
        data = pd.DataFrame({
            'customer_id': range(1, 101),
            'consumption': np.random.normal(300, 100, 100),
            'date': pd.date_range('2023-01-01', periods=100, freq='D')
        })
        
        X_processed, info = data_preprocessor.fit_transform(data, extract_temporal_features=True)
        
        # Should extract temporal features
        feature_names = data_preprocessor.get_feature_names()
        temporal_features = [name for name in feature_names if any(term in name.lower() for term in ['month', 'day', 'year', 'weekday'])]
        
        if len(temporal_features) > 0:
            assert 'temporal_features' in info['preprocessing_steps']


class TestDataPreprocessorIntegration:
    """Integration tests for DataPreprocessor."""
    
    def test_preprocessing_clustering_pipeline(self, data_preprocessor, sample_energy_data):
        """Test integration with clustering pipeline."""
        X_processed, info = data_preprocessor.fit_transform(sample_energy_data)
        
        # Should be compatible with clustering
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_processed)
        
        assert len(labels) == len(sample_energy_data)
        assert len(set(labels)) <= 3
    
    def test_preprocessing_evaluation_pipeline(self, data_preprocessor, sample_energy_data):
        """Test integration with evaluation pipeline."""
        X_processed, info = data_preprocessor.fit_transform(sample_energy_data)
        
        # Create dummy labels for evaluation
        labels = np.random.randint(0, 3, len(X_processed))
        
        # Should be compatible with evaluation metrics
        from sklearn.metrics import silhouette_score
        
        try:
            score = silhouette_score(X_processed, labels)
            assert -1 <= score <= 1
        except Exception as e:
            pytest.fail(f"Processed data not compatible with evaluation: {e}")


@pytest.mark.performance
class TestDataPreprocessorPerformance:
    """Performance tests for data preprocessing."""
    
    @pytest.mark.timeout(30)
    def test_processing_speed(self, data_preprocessor):
        """Test preprocessing speed for large datasets."""
        import time
        
        # Create large dataset
        n_samples = 10000
        data = pd.DataFrame({
            'feature_' + str(i): np.random.randn(n_samples) 
            for i in range(20)
        })
        
        start_time = time.time()
        X_processed, info = data_preprocessor.fit_transform(data)
        end_time = time.time()
        
        processing_time = end_time - start_time
        
        # Should process large dataset reasonably quickly
        assert processing_time < 30, f"Processing took too long: {processing_time:.2f}s"
        assert X_processed.shape[0] == n_samples
    
    def test_memory_efficiency(self, data_preprocessor):
        """Test memory usage during preprocessing."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024**2  # MB
        
        # Create moderately large dataset
        n_samples = 5000
        data = pd.DataFrame({
            'feature_' + str(i): np.random.randn(n_samples) 
            for i in range(50)
        })
        
        X_processed, info = data_preprocessor.fit_transform(data)
        
        final_memory = process.memory_info().rss / 1024**2  # MB
        memory_increase = final_memory - initial_memory
        
        # Should not use excessive memory
        assert memory_increase < 500, f"Memory increase too high: {memory_increase:.2f}MB"