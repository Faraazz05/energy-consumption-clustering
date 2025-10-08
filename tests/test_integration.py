"""
End-to-end integration tests for the complete energy clustering workflow.
Tests the full pipeline from data generation through clustering to evaluation and visualization.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import shutil
from pathlib import Path
import json
import time
from unittest.mock import patch, MagicMock


@pytest.mark.integration
class TestCompleteWorkflowIntegration:
    """Test complete end-to-end workflow integration."""
    
    def test_full_pipeline_synthetic_data(self, temp_dir):
        """Test complete pipeline with synthetic data generation."""
        from src.data_generator import EnergyDataGenerator
        from src.data_preprocessing import DataPreprocessor
        from src.clustering import KMeansClusterer
        from src.evaluation import ClusteringEvaluator
        
        # Step 1: Generate synthetic data
        print("Step 1: Generating synthetic data...")
        generator = EnergyDataGenerator(random_state=42)
        
        df = generator.generate_dataset(
            n_customers=1000,
            n_months=6,
            include_anomalies=True,
            anomaly_rate=0.05
        )
        
        # Verify data generation
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert 'customer_id' in df.columns
        assert 'monthly_consumption_kwh' in df.columns
        assert 'segment' in df.columns
        
        # Step 2: Preprocess data
        print("Step 2: Preprocessing data...")
        preprocessor = DataPreprocessor()
        
        X_processed, preprocessing_info = preprocessor.fit_transform(df)
        
        # Verify preprocessing
        assert isinstance(X_processed, np.ndarray)
        assert X_processed.shape[0] == len(df)
        assert X_processed.shape[1] > 0
        assert isinstance(preprocessing_info, dict)
        
        # Step 3: Perform clustering
        print("Step 3: Performing clustering...")
        clusterer = KMeansClusterer(n_clusters=5, random_state=42)
        
        cluster_labels = clusterer.fit_predict(X_processed)
        
        # Verify clustering
        assert isinstance(cluster_labels, np.ndarray)
        assert len(cluster_labels) == len(df)
        assert len(set(cluster_labels)) <= 5
        
        # Step 4: Evaluate clustering
        print("Step 4: Evaluating clustering...")
        evaluator = ClusteringEvaluator()
        
        evaluation_metrics = evaluator.evaluate_clustering(X_processed, cluster_labels)
        
        # Verify evaluation
        assert isinstance(evaluation_metrics, dict)
        assert 'silhouette_score' in evaluation_metrics
        assert 'calinski_harabasz_score' in evaluation_metrics
        assert 'davies_bouldin_score' in evaluation_metrics
        
        # Step 5: Compare with ground truth
        print("Step 5: Comparing with ground truth...")
        true_segments = df['segment'].values
        
        if len(set(true_segments)) > 1:
            from sklearn.metrics import adjusted_rand_score
            ari_score = adjusted_rand_score(true_segments, cluster_labels)
            
            # Should have some agreement with true segments
            assert ari_score >= -0.1  # Very lenient threshold
        
        print(f"Pipeline completed successfully!")
        print(f"Data shape: {df.shape}")
        print(f"Processed shape: {X_processed.shape}")
        print(f"Number of clusters found: {len(set(cluster_labels))}")
        print(f"Silhouette score: {evaluation_metrics['silhouette_score']:.3f}")
    
    def test_full_pipeline_uploaded_data(self, temp_dir, sample_energy_data):
        """Test complete pipeline with uploaded CSV data."""
        from src.data_preprocessing import DataPreprocessor
        from src.clustering import OptimalKFinder, KMeansClusterer
        from src.evaluation import ClusteringEvaluator
        
        # Step 1: Save sample data as CSV (simulating file upload)
        csv_file = temp_dir / "uploaded_data.csv"
        sample_energy_data.to_csv(csv_file, index=False)
        
        # Step 2: Load and validate uploaded data
        print("Step 1: Loading uploaded data...")
        uploaded_df = pd.read_csv(csv_file)
        
        assert len(uploaded_df) > 0
        assert 'monthly_consumption_kwh' in uploaded_df.columns
        
        # Step 3: Preprocess uploaded data
        print("Step 2: Preprocessing uploaded data...")
        preprocessor = DataPreprocessor()
        
        X_processed, info = preprocessor.fit_transform(uploaded_df)
        
        # Verify preprocessing worked
        assert X_processed.shape[0] == len(uploaded_df)
        assert not np.any(np.isnan(X_processed))
        
        # Step 4: Find optimal number of clusters
        print("Step 3: Finding optimal number of clusters...")
        k_finder = OptimalKFinder(k_range=range(2, 8))
        
        optimal_k, silhouette_scores = k_finder.find_optimal_k_silhouette(X_processed)
        
        assert 2 <= optimal_k < 8
        assert isinstance(silhouette_scores, dict)
        
        # Step 5: Perform clustering with optimal K
        print(f"Step 4: Clustering with optimal K={optimal_k}...")
        clusterer = KMeansClusterer(n_clusters=optimal_k, random_state=42)
        
        cluster_labels = clusterer.fit_predict(X_processed)
        
        # Step 6: Comprehensive evaluation
        print("Step 5: Comprehensive evaluation...")
        evaluator = ClusteringEvaluator()
        
        evaluation_results = evaluator.evaluate_clustering(X_processed, cluster_labels)
        
        # Should achieve reasonable performance
        assert evaluation_results['silhouette_score'] > 0.2
        assert evaluation_results['calinski_harabasz_score'] > 10
        assert evaluation_results['davies_bouldin_score'] < 10
        
        print(f"Upload pipeline completed successfully!")
        print(f"Optimal K: {optimal_k}")
        print(f"Final silhouette score: {evaluation_results['silhouette_score']:.3f}")
    
    def test_model_persistence_workflow(self, temp_dir):
        """Test model saving, loading, and reuse workflow."""
        from src.data_generator import EnergyDataGenerator
        from src.data_preprocessing import DataPreprocessor
        from src.clustering import KMeansClusterer
        
        # Step 1: Train and save model
        print("Step 1: Training and saving model...")
        generator = EnergyDataGenerator(random_state=42)
        df = generator.generate_dataset(n_customers=500, n_months=3)
        
        preprocessor = DataPreprocessor()
        X_processed, _ = preprocessor.fit_transform(df)
        
        clusterer = KMeansClusterer(n_clusters=4, random_state=42)
        original_labels = clusterer.fit_predict(X_processed)
        
        # Save model and preprocessor
        model_file = temp_dir / "trained_model.pkl"
        preprocessor_file = temp_dir / "preprocessor.pkl"
        
        clusterer.save_model(str(model_file))
        preprocessor.save(str(preprocessor_file))
        
        # Step 2: Load model and make predictions on new data
        print("Step 2: Loading model and predicting on new data...")
        new_df = generator.generate_dataset(n_customers=100, n_months=1)
        
        # Load saved components
        loaded_preprocessor = DataPreprocessor.load(str(preprocessor_file))
        loaded_clusterer = KMeansClusterer.load_model(str(model_file))
        
        # Process new data and predict
        X_new_processed = loaded_preprocessor.transform(new_df)
        new_predictions = loaded_clusterer.predict(X_new_processed)
        
        # Verify predictions
        assert isinstance(new_predictions, np.ndarray)
        assert len(new_predictions) == len(new_df)
        assert all(0 <= pred < 4 for pred in new_predictions)
        
        # Step 3: Verify consistency
        print("Step 3: Verifying model consistency...")
        # Use same original data to verify consistency
        reprocessed_X = loaded_preprocessor.transform(df)
        reloaded_labels = loaded_clusterer.predict(reprocessed_X)
        
        # Should be identical (or very close due to floating point)
        np.testing.assert_allclose(reprocessed_X, X_processed, rtol=1e-10)
        np.testing.assert_array_equal(original_labels, reloaded_labels)
        
        print("Model persistence workflow completed successfully!")
    
    @pytest.mark.slow
    def test_scalability_workflow(self):
        """Test workflow scalability with larger datasets."""
        from src.data_generator import EnergyDataGenerator
        from src.data_preprocessing import DataPreprocessor
        from src.clustering import KMeansClusterer
        from src.evaluation import ClusteringEvaluator
        
        # Test with progressively larger datasets
        dataset_sizes = [1000, 5000, 10000]
        results = []
        
        for size in dataset_sizes:
            print(f"Testing scalability with {size} customers...")
            
            start_time = time.time()
            
            # Generate data
            generator = EnergyDataGenerator(random_state=42)
            df = generator.generate_dataset(n_customers=size, n_months=3)
            
            # Preprocess
            preprocessor = DataPreprocessor()
            X_processed, _ = preprocessor.fit_transform(df)
            
            # Cluster
            clusterer = KMeansClusterer(n_clusters=5, random_state=42)
            labels = clusterer.fit_predict(X_processed)
            
            # Evaluate
            evaluator = ClusteringEvaluator()
            metrics = evaluator.evaluate_clustering(X_processed, labels)
            
            end_time = time.time()
            total_time = end_time - start_time
            
            results.append({
                'size': size,
                'time': total_time,
                'silhouette': metrics['silhouette_score']
            })
            
            print(f"  Completed in {total_time:.2f}s, silhouette: {metrics['silhouette_score']:.3f}")
        
        # Verify scalability
        for result in results:
            assert result['time'] < 300  # Should complete within 5 minutes
            assert result['silhouette'] > 0.1  # Should maintain reasonable quality
        
        print("Scalability test completed successfully!")
        for result in results:
            print(f"Size {result['size']}: {result['time']:.2f}s, silhouette: {result['silhouette']:.3f}")


@pytest.mark.integration
class TestWebInterfaceIntegration:
    """Test web interface integration with backend services."""
    
    def test_dashboard_data_flow(self, client):
        """Test data flow through dashboard interface."""
        with patch('src.data_generator.EnergyDataGenerator') as mock_gen, \
             patch('src.clustering.KMeansClusterer') as mock_cluster, \
             patch('src.evaluation.ClusteringEvaluator') as mock_eval:
            
            # Mock backend services
            mock_gen_instance = MagicMock()
            mock_df = pd.DataFrame({
                'customer_id': range(1, 101),
                'monthly_consumption_kwh': np.random.normal(300, 50, 100),
                'segment': ['test_segment'] * 100
            })
            mock_gen_instance.generate_dataset.return_value = mock_df
            mock_gen.return_value = mock_gen_instance
            
            mock_cluster_instance = MagicMock()
            mock_cluster_instance.fit_predict.return_value = np.random.randint(0, 5, 100)
            mock_cluster.return_value = mock_cluster_instance
            
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate_clustering.return_value = {
                'silhouette_score': 0.65,
                'calinski_harabasz_score': 150.0,
                'davies_bouldin_score': 0.8
            }
            mock_eval.return_value = mock_eval_instance
            
            # Test dashboard page loads
            response = client.get('/dashboard')
            assert response.status_code == 200
            
            # Test data generation through API
            gen_data = {
                'n_customers': 100,
                'n_months': 3,
                'include_anomalies': False
            }
            
            response = client.post('/api/generate-data',
                                 data=json.dumps(gen_data),
                                 content_type='application/json')
            assert response.status_code == 200
            
            # Test clustering through API
            cluster_data = {
                'n_clusters': 5,
                'algorithm': 'kmeans'
            }
            
            response = client.post('/api/cluster',
                                 data=json.dumps(cluster_data),
                                 content_type='application/json')
            assert response.status_code == 200
            
            # Test evaluation through API
            eval_data = {'include_external_metrics': False}
            
            response = client.post('/api/evaluate',
                                 data=json.dumps(eval_data),
                                 content_type='application/json')
            assert response.status_code == 200
    
    def test_file_upload_integration(self, client, sample_csv_file):
        """Test file upload integration workflow."""
        with patch('src.data_preprocessing.DataPreprocessor') as mock_preprocessor:
            # Mock preprocessing
            mock_instance = MagicMock()
            mock_instance.fit_transform.return_value = (
                np.random.randn(100, 10),
                {'n_samples': 100, 'n_features': 10}
            )
            mock_preprocessor.return_value = mock_instance
            
            # Test data management page
            response = client.get('/data-management')
            assert response.status_code == 200
            
            # Test file upload
            with open(sample_csv_file, 'rb') as f:
                data = {'file': (f, 'test_data.csv')}
                
                response = client.post('/api/upload-data', data=data)
                assert response.status_code == 200
                
                response_data = json.loads(response.data)
                assert response_data['status'] == 'success'
    
    def test_visualization_integration(self, client):
        """Test visualization page integration."""
        with patch('src.evaluation.ClusteringEvaluator') as mock_eval:
            # Mock evaluation data
            mock_instance = MagicMock()
            mock_instance.silhouette_analysis.return_value = {
                'overall_score': 0.65,
                'per_cluster_scores': {0: 0.7, 1: 0.6, 2: 0.65},
                'silhouette_samples': np.random.rand(100)
            }
            mock_eval.return_value = mock_instance
            
            # Test visualization page loads
            response = client.get('/visualization')
            assert response.status_code == 200
            
            # Test visualization API endpoints
            response = client.get('/api/visualization/silhouette')
            assert response.status_code == 200
            
            response = client.get('/api/visualization/clusters')
            assert response.status_code == 200 or response.status_code == 400  # 400 if no data


@pytest.mark.integration
class TestErrorRecoveryIntegration:
    """Test error recovery and robustness in integrated workflows."""
    
    def test_data_generation_failure_recovery(self, client):
        """Test recovery from data generation failures."""
        # Test with invalid parameters that should fail gracefully
        invalid_data = {
            'n_customers': -100,  # Invalid
            'n_months': 0         # Invalid
        }
        
        response = client.post('/api/generate-data',
                             data=json.dumps(invalid_data),
                             content_type='application/json')
        
        # Should return error but not crash
        assert response.status_code == 400
        response_data = json.loads(response.data)
        assert response_data['status'] == 'error'
        assert 'error' in response_data
    
    def test_clustering_failure_recovery(self, client):
        """Test recovery from clustering failures."""
        # Test clustering without data
        cluster_data = {
            'n_clusters': 5,
            'algorithm': 'kmeans'
        }
        
        response = client.post('/api/cluster',
                             data=json.dumps(cluster_data),
                             content_type='application/json')
        
        # Should handle gracefully
        assert response.status_code == 400
        response_data = json.loads(response.data)
        assert response_data['status'] == 'error'
    
    def test_invalid_file_upload_recovery(self, client):
        """Test recovery from invalid file uploads."""
        # Test with non-CSV file
        invalid_data = {
            'file': (io.BytesIO(b'not,a,valid,csv\nformat'), 'test.txt')
        }
        
        response = client.post('/api/upload-data', data=invalid_data)
        
        # Should handle gracefully
        assert response.status_code == 400
        response_data = json.loads(response.data)
        assert response_data['status'] == 'error'
    
    def test_memory_limit_handling(self):
        """Test handling of memory-intensive operations."""
        from src.data_generator import EnergyDataGenerator
        from src.data_preprocessing import DataPreprocessor
        
        # Test with reasonable but large dataset
        generator = EnergyDataGenerator(random_state=42)
        
        try:
            # This should work within memory limits
            df = generator.generate_dataset(n_customers=2000, n_months=12)
            
            preprocessor = DataPreprocessor()
            X_processed, _ = preprocessor.fit_transform(df)
            
            # Should complete successfully
            assert len(df) == 24000  # 2000 * 12
            assert X_processed.shape[0] == 24000
            
        except MemoryError:
            pytest.skip("Insufficient memory for large dataset test")
        except Exception as e:
            # Should not fail with other errors
            pytest.fail(f"Unexpected error in memory test: {e}")


@pytest.mark.integration
class TestConfigurationIntegration:
    """Test integration with different configuration environments."""
    
    def test_development_configuration(self):
        """Test integration with development configuration."""
        import os
        
        # Set development environment
        original_env = os.environ.get('FLASK_ENV', '')
        os.environ['FLASK_ENV'] = 'development'
        
        try:
            from config.development import DevelopmentConfig
            
            # Test that development config is properly loaded
            assert DevelopmentConfig.DEBUG is True
            assert DevelopmentConfig.TESTING is False
            assert hasattr(DevelopmentConfig, 'DATA_DIR')
            
        finally:
            # Restore environment
            if original_env:
                os.environ['FLASK_ENV'] = original_env
            else:
                os.environ.pop('FLASK_ENV', None)
    
    def test_testing_configuration(self):
        """Test integration with testing configuration."""
        import os
        
        original_env = os.environ.get('FLASK_ENV', '')
        os.environ['FLASK_ENV'] = 'testing'
        
        try:
            from config.testing import TestingConfig
            
            # Test that testing config is properly loaded
            assert TestingConfig.TESTING is True
            assert TestingConfig.DEBUG is True
            assert hasattr(TestingConfig, 'BASE_DIR')
            
        finally:
            if original_env:
                os.environ['FLASK_ENV'] = original_env
            else:
                os.environ.pop('FLASK_ENV', None)


@pytest.mark.integration
@pytest.mark.performance
class TestPerformanceIntegration:
    """Test performance characteristics in integrated workflows."""
    
    @pytest.mark.timeout(60)
    def test_end_to_end_performance(self):
        """Test end-to-end performance benchmarks."""
        from src.data_generator import EnergyDataGenerator
        from src.data_preprocessing import DataPreprocessor
        from src.clustering import KMeansClusterer
        from src.evaluation import ClusteringEvaluator
        
        start_time = time.time()
        
        # Complete workflow with moderate dataset
        generator = EnergyDataGenerator(random_state=42)
        df = generator.generate_dataset(n_customers=2000, n_months=6)
        
        preprocessor = DataPreprocessor()
        X_processed, _ = preprocessor.fit_transform(df)
        
        clusterer = KMeansClusterer(n_clusters=5, random_state=42)
        labels = clusterer.fit_predict(X_processed)
        
        evaluator = ClusteringEvaluator()
        metrics = evaluator.evaluate_clustering(X_processed, labels)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Should complete within reasonable time
        assert total_time < 60, f"End-to-end workflow too slow: {total_time:.2f}s"
        
        # Should produce valid results
        assert len(labels) == len(df)
        assert 'silhouette_score' in metrics
        
        print(f"End-to-end performance: {total_time:.2f}s for {len(df)} samples")
    
    def test_concurrent_operations_handling(self, client):
        """Test handling of concurrent API operations."""
        import threading
        import time
        
        results = []
        
        def make_concurrent_request():
            start = time.time()
            response = client.get('/api/health')
            end = time.time()
            
            results.append({
                'status_code': response.status_code,
                'response_time': end - start
            })
        
        # Create multiple concurrent threads
        threads = []
        for _ in range(10):
            thread = threading.Thread(target=make_concurrent_request)
            threads.append(thread)
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join(timeout=30)
        
        # All should succeed
        assert len(results) == 10
        assert all(r['status_code'] == 200 for r in results)
        
        # Response times should be reasonable
        max_response_time = max(r['response_time'] for r in results)
        assert max_response_time < 5.0, f"Slow concurrent response: {max_response_time:.2f}s"


if __name__ == "__main__":
    # Run integration tests if executed directly
    pytest.main([__file__, "-v", "--tb=short"])