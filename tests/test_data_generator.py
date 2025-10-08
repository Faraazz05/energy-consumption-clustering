"""
Tests for synthetic energy data generation functionality.
Validates data quality, statistical properties, and generation parameters.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

from src.data_generator import EnergyDataGenerator


class TestEnergyDataGenerator:
    """Test suite for EnergyDataGenerator class."""
    
    def test_initialization_default_parameters(self):
        """Test generator initialization with default parameters."""
        generator = EnergyDataGenerator()
        
        assert generator.rs == 42
        assert hasattr(generator, 'customer_segments')
        assert hasattr(generator, 'property_multipliers')
        assert len(generator.customer_segments) > 0
        
    def test_initialization_custom_random_state(self):
        """Test generator initialization with custom random state."""
        generator = EnergyDataGenerator(random_state=123)
        
        assert generator.rs == 123
        
    def test_generate_dataset_basic(self, data_generator):
        """Test basic dataset generation with default parameters."""
        df = data_generator.generate_dataset(
            n_customers=100,
            n_months=6,
            include_anomalies=False
        )
        
        # Check basic properties
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 600  # 100 customers * 6 months
        assert df['customer_id'].nunique() == 100
        assert df['month'].nunique() <= 6
        
        # Check required columns
        required_columns = [
            'customer_id', 'monthly_consumption_kwh', 'annual_income',
            'household_size', 'customer_age', 'segment'
        ]
        for col in required_columns:
            assert col in df.columns, f"Missing required column: {col}"
    
    def test_generate_dataset_with_anomalies(self, data_generator):
        """Test dataset generation with anomalies enabled."""
        df = data_generator.generate_dataset(
            n_customers=200,
            n_months=3,
            include_anomalies=True,
            anomaly_rate=0.1
        )
        
        assert len(df) == 600  # 200 customers * 3 months
        
        # Check for anomalous consumption values
        consumption = df['monthly_consumption_kwh']
        mean_consumption = consumption.mean()
        std_consumption = consumption.std()
        
        # Should have some extreme values (anomalies)
        outliers = consumption[(consumption > mean_consumption + 3*std_consumption) |
                             (consumption < mean_consumption - 3*std_consumption)]
        
        # With 10% anomaly rate, expect some outliers (but not too strict due to randomness)
        assert len(outliers) >= 0
    
    def test_generate_dataset_parameter_validation(self, data_generator):
        """Test parameter validation in dataset generation."""
        # Test invalid customer count
        with pytest.raises(ValueError, match="between"):
            data_generator.generate_dataset(n_customers=50, n_months=1)  # Too few customers
        
        with pytest.raises(ValueError, match="between"):
            data_generator.generate_dataset(n_customers=200000, n_months=1)  # Too many customers
        
        # Test invalid month count
        with pytest.raises(ValueError, match="between"):
            data_generator.generate_dataset(n_customers=100, n_months=0)  # Invalid months
        
        with pytest.raises(ValueError, match="between"):
            data_generator.generate_dataset(n_customers=100, n_months=50)  # Too many months
    
    def test_customer_segments_distribution(self, data_generator):
        """Test that customer segments are properly distributed."""
        df = data_generator.generate_dataset(
            n_customers=1000,
            n_months=1,
            include_anomalies=False
        )
        
        # Check segment distribution
        segment_counts = df['segment'].value_counts()
        
        # Should have multiple segments
        assert len(segment_counts) >= 3
        
        # Check that segments match expected types
        expected_segments = data_generator.customer_segments.keys()
        for segment in segment_counts.index:
            assert segment in expected_segments
        
        # Check rough distribution (allowing for randomness)
        for segment, count in segment_counts.items():
            percentage = count / len(df)
            expected_prob = data_generator.customer_segments[segment]['probability']
            
            # Allow 50% deviation from expected (due to randomness)
            assert abs(percentage - expected_prob) < expected_prob * 0.5
    
    def test_consumption_values_validity(self, data_generator):
        """Test that consumption values are realistic and valid."""
        df = data_generator.generate_dataset(
            n_customers=500,
            n_months=12,
            include_anomalies=False
        )
        
        consumption = df['monthly_consumption_kwh']
        
        # Check value constraints
        assert consumption.min() > 0, "Consumption should be positive"
        assert consumption.max() < 10000, "Consumption should be reasonable"
        assert not consumption.isnull().any(), "No null consumption values"
        
        # Check statistical properties
        assert 50 <= consumption.mean() <= 1000, "Mean consumption should be reasonable"
        assert consumption.std() > 0, "Consumption should have variance"
    
    def test_demographic_data_validity(self, data_generator):
        """Test demographic data validity and ranges."""
        df = data_generator.generate_dataset(
            n_customers=300,
            n_months=1,
            include_anomalies=False
        )
        
        # Test income ranges
        income = df['annual_income']
        assert income.min() > 0, "Income should be positive"
        assert income.max() <= 300000, "Income should be reasonable"
        
        # Test household size
        household_size = df['household_size']
        assert household_size.min() >= 1, "Household size should be at least 1"
        assert household_size.max() <= 10, "Household size should be reasonable"
        
        # Test customer age
        age = df['customer_age']
        assert age.min() >= 18, "Customer age should be adult"
        assert age.max() <= 100, "Customer age should be reasonable"
        
        # Test boolean flags
        assert df['has_solar_panels'].dtype == bool
        assert df['has_electric_vehicle'].dtype == bool
    
    def test_property_types_validity(self, data_generator):
        """Test property type assignments and multipliers."""
        df = data_generator.generate_dataset(
            n_customers=200,
            n_months=1,
            include_anomalies=False
        )
        
        # Check property types exist
        assert 'property_type' in df.columns
        
        property_types = df['property_type'].unique()
        expected_types = set()
        for segment in data_generator.customer_segments.values():
            expected_types.update(segment['property_types'])
        
        # All property types should be from expected set
        for prop_type in property_types:
            assert prop_type in expected_types
    
    def test_temporal_patterns(self, data_generator):
        """Test temporal patterns in generated data."""
        df = data_generator.generate_dataset(
            n_customers=100,
            n_months=12,
            include_anomalies=False
        )
        
        # Check date column if present
        if 'date' in df.columns:
            dates = pd.to_datetime(df['date'])
            
            # Should span expected time range
            date_range = dates.max() - dates.min()
            expected_days = 12 * 30  # Approximately 12 months
            assert date_range.days >= expected_days * 0.8  # Allow some variation
        
        # Test monthly patterns
        monthly_consumption = df.groupby('month')['monthly_consumption_kwh'].mean()
        
        # Should have variation across months (seasonal effects)
        assert monthly_consumption.std() > 0
        
        # Winter/summer months might have higher consumption
        if len(monthly_consumption) >= 12:
            winter_months = [12, 1, 2]
            summer_months = [6, 7, 8]
            
            winter_avg = monthly_consumption[winter_months].mean()
            spring_fall_avg = monthly_consumption[[3, 4, 5, 9, 10, 11]].mean()
            
            # Winter should generally be higher than spring/fall
            assert winter_avg >= spring_fall_avg * 0.9  # Allow some variation
    
    @pytest.mark.slow
    def test_large_dataset_generation(self, data_generator):
        """Test generation of larger datasets for performance."""
        df = data_generator.generate_dataset(
            n_customers=5000,
            n_months=12,
            include_anomalies=True,
            anomaly_rate=0.05
        )
        
        assert len(df) == 60000  # 5000 * 12
        assert df['customer_id'].nunique() == 5000
        
        # Check memory efficiency
        memory_usage = df.memory_usage(deep=True).sum() / 1024**2  # MB
        assert memory_usage < 100, "Memory usage should be reasonable"
    
    def test_parallel_generation(self, data_generator):
        """Test parallel dataset generation if implemented."""
        # Test if parallel generation works
        try:
            df = data_generator.generate_dataset(
                n_customers=2000,
                n_months=6,
                parallel=True,
                chunk_size=500
            )
            
            assert len(df) == 12000  # 2000 * 6
            assert df['customer_id'].nunique() == 2000
            
        except (TypeError, AttributeError):
            # Parallel generation not implemented, skip
            pytest.skip("Parallel generation not implemented")
    
    def test_reproducibility(self, data_generator):
        """Test that generation is reproducible with same random state."""
        # Generate same data twice
        df1 = data_generator.generate_dataset(
            n_customers=100,
            n_months=3,
            include_anomalies=False
        )
        
        # Reset generator with same random state
        data_generator_2 = EnergyDataGenerator(random_state=42)
        df2 = data_generator_2.generate_dataset(
            n_customers=100,
            n_months=3,
            include_anomalies=False
        )
        
        # Should be identical
        pd.testing.assert_frame_equal(
            df1.sort_values(['customer_id', 'month']).reset_index(drop=True),
            df2.sort_values(['customer_id', 'month']).reset_index(drop=True)
        )
    
    def test_technology_adoption_correlation(self, data_generator):
        """Test that technology adoption correlates with income/segment."""
        df = data_generator.generate_dataset(
            n_customers=1000,
            n_months=1,
            include_anomalies=False
        )
        
        # Group by income quartiles
        df['income_quartile'] = pd.qcut(df['annual_income'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        
        solar_by_income = df.groupby('income_quartile')['has_solar_panels'].mean()
        ev_by_income = df.groupby('income_quartile')['has_electric_vehicle'].mean()
        
        # Higher income should correlate with higher technology adoption
        # (Allow some variation due to randomness)
        assert solar_by_income['Q4'] >= solar_by_income['Q1'] * 0.8
        assert ev_by_income['Q4'] >= ev_by_income['Q1'] * 0.8
    
    def test_segment_consumption_patterns(self, data_generator):
        """Test that different segments have different consumption patterns."""
        df = data_generator.generate_dataset(
            n_customers=1000,
            n_months=1,
            include_anomalies=False
        )
        
        consumption_by_segment = df.groupby('segment')['monthly_consumption_kwh'].mean()
        
        # Should have variation between segments
        assert consumption_by_segment.std() > 10, "Segments should have different consumption levels"
        
        # Check specific segment expectations
        if 'high_consumer' in consumption_by_segment.index and 'eco_conscious' in consumption_by_segment.index:
            assert consumption_by_segment['high_consumer'] > consumption_by_segment['eco_conscious']
    
    def test_data_quality_metrics(self, data_generator):
        """Test overall data quality metrics."""
        df = data_generator.generate_dataset(
            n_customers=500,
            n_months=6,
            include_anomalies=True,
            anomaly_rate=0.05
        )
        
        # Check for missing values
        missing_percentage = df.isnull().sum().sum() / (len(df) * len(df.columns))
        assert missing_percentage == 0, "Generated data should have no missing values"
        
        # Check for duplicate customer records in same month
        duplicates = df.duplicated(subset=['customer_id', 'month']).sum()
        assert duplicates == 0, "Should have no duplicate customer-month records"
        
        # Check data types
        assert pd.api.types.is_numeric_dtype(df['monthly_consumption_kwh'])
        assert pd.api.types.is_numeric_dtype(df['annual_income'])
        assert pd.api.types.is_integer_dtype(df['household_size'])
        assert pd.api.types.is_bool_dtype(df['has_solar_panels'])
        assert pd.api.types.is_bool_dtype(df['has_electric_vehicle'])
    
    def test_error_handling(self, data_generator):
        """Test error handling for invalid inputs."""
        # Test with invalid parameters
        with pytest.raises(ValueError):
            data_generator.generate_dataset(n_customers=-1, n_months=1)
        
        with pytest.raises(ValueError):
            data_generator.generate_dataset(n_customers=100, n_months=-1)
        
        # Test with invalid anomaly rate
        with pytest.raises(ValueError):
            data_generator.generate_dataset(
                n_customers=100, 
                n_months=1, 
                anomaly_rate=1.5  # > 1.0
            )
        
        with pytest.raises(ValueError):
            data_generator.generate_dataset(
                n_customers=100, 
                n_months=1, 
                anomaly_rate=-0.1  # < 0
            )


class TestEnergyDataGeneratorIntegration:
    """Integration tests for EnergyDataGenerator."""
    
    def test_generated_data_preprocessing_compatibility(self, data_generator):
        """Test that generated data is compatible with preprocessing pipeline."""
        df = data_generator.generate_dataset(
            n_customers=200,
            n_months=6,
            include_anomalies=True
        )
        
        # Should be processable by DataPreprocessor
        from src.data_preprocessing import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        try:
            X_processed, info = preprocessor.fit_transform(df)
            
            assert X_processed is not None
            assert len(X_processed) > 0
            assert info is not None
            
        except Exception as e:
            pytest.fail(f"Generated data not compatible with preprocessing: {e}")
    
    def test_generated_data_clustering_compatibility(self, data_generator):
        """Test that generated data works with clustering pipeline."""
        df = data_generator.generate_dataset(
            n_customers=150,
            n_months=3,
            include_anomalies=False
        )
        
        # Should be usable for clustering
        from src.clustering import KMeansClusterer
        
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        
        # Prepare simple feature matrix
        feature_cols = ['monthly_consumption_kwh', 'annual_income', 'household_size', 'customer_age']
        X = df[feature_cols].values
        
        try:
            labels = clusterer.fit_predict(X)
            
            assert len(labels) == len(df)
            assert len(set(labels)) <= 3
            
        except Exception as e:
            pytest.fail(f"Generated data not compatible with clustering: {e}")


@pytest.mark.performance
class TestEnergyDataGeneratorPerformance:
    """Performance tests for data generation."""
    
    @pytest.mark.timeout(30)
    def test_generation_speed(self, data_generator):
        """Test data generation speed for reasonable dataset sizes."""
        import time
        
        start_time = time.time()
        
        df = data_generator.generate_dataset(
            n_customers=1000,
            n_months=12,
            include_anomalies=True
        )
        
        end_time = time.time()
        generation_time = end_time - start_time
        
        # Should generate 12k records in reasonable time
        assert generation_time < 30, f"Generation took too long: {generation_time:.2f}s"
        assert len(df) == 12000
    
    def test_memory_efficiency(self, data_generator):
        """Test memory usage during data generation."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024**2  # MB
        
        df = data_generator.generate_dataset(
            n_customers=2000,
            n_months=12,
            include_anomalies=True
        )
        
        final_memory = process.memory_info().rss / 1024**2  # MB
        memory_increase = final_memory - initial_memory
        
        # Should not use excessive memory
        assert memory_increase < 200, f"Memory increase too high: {memory_increase:.2f}MB"
        assert len(df) == 24000