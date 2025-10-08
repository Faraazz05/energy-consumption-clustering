"""
Tests for K-means clustering functionality and optimal K selection.
Validates clustering algorithms, parameter tuning, and model performance.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, silhouette_score
from unittest.mock import patch, MagicMock

from src.clustering import KMeansClusterer, OptimalKFinder


class TestKMeansClusterer:
    """Test suite for KMeansClusterer class."""
    
    def test_initialization_default_parameters(self):
        """Test clusterer initialization with default parameters."""
        clusterer = KMeansClusterer()
        
        assert clusterer.n_clusters == 5
        assert clusterer.random_state == 42
        assert clusterer.n_init == 10
        assert clusterer.max_iter == 300
        assert clusterer.model is None
    
    def test_initialization_custom_parameters(self):
        """Test clusterer initialization with custom parameters."""
        clusterer = KMeansClusterer(
            n_clusters=8,
            random_state=123,
            n_init=20,
            max_iter=500
        )
        
        assert clusterer.n_clusters == 8
        assert clusterer.random_state == 123
        assert clusterer.n_init == 20
        assert clusterer.max_iter == 500
    
    def test_fit_predict_basic(self, kmeans_clusterer, sample_features_matrix):
        """Test basic fit_predict functionality."""
        labels = kmeans_clusterer.fit_predict(sample_features_matrix)
        
        # Check output properties
        assert isinstance(labels, np.ndarray)
        assert len(labels) == len(sample_features_matrix)
        assert labels.dtype in [np.int32, np.int64]
        
        # Check cluster assignments
        unique_labels = set(labels)
        assert len(unique_labels) <= kmeans_clusterer.n_clusters
        assert all(label >= 0 for label in unique_labels)
        assert all(label < kmeans_clusterer.n_clusters for label in unique_labels)
        
        # Check that model is fitted
        assert kmeans_clusterer.model is not None
        assert hasattr(kmeans_clusterer.model, 'cluster_centers_')
    
    def test_fit_predict_with_known_clusters(self):
        """Test clustering with known ground truth clusters."""
        # Generate data with known clusters
        X, y_true = make_blobs(
            n_samples=300, 
            centers=4, 
            cluster_std=1.0,
            random_state=42
        )
        
        clusterer = KMeansClusterer(n_clusters=4, random_state=42)
        y_pred = clusterer.fit_predict(X)
        
        # Should achieve reasonable clustering performance
        ari_score = adjusted_rand_score(y_true, y_pred)
        sil_score = silhouette_score(X, y_pred)
        
        assert ari_score > 0.7, f"ARI score too low: {ari_score:.3f}"
        assert sil_score > 0.4, f"Silhouette score too low: {sil_score:.3f}"
    
    def test_predict_without_fit(self, kmeans_clusterer, sample_features_matrix):
        """Test that predict raises error without prior fit."""
        with pytest.raises(ValueError, match="not fitted"):
            kmeans_clusterer.predict(sample_features_matrix)
    
    def test_predict_after_fit(self, kmeans_clusterer, sample_features_matrix):
        """Test predict method after fitting."""
        # Fit first
        kmeans_clusterer.fit_predict(sample_features_matrix)
        
        # Create new data for prediction
        new_data = sample_features_matrix[:50]
        predictions = kmeans_clusterer.predict(new_data)
        
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == 50
        assert all(0 <= pred < kmeans_clusterer.n_clusters for pred in predictions)
    
    def test_cluster_centers_after_fit(self, kmeans_clusterer, sample_features_matrix):
        """Test that cluster centers are available after fitting."""
        kmeans_clusterer.fit_predict(sample_features_matrix)
        
        centers = kmeans_clusterer.get_cluster_centers()
        
        assert isinstance(centers, np.ndarray)
        assert centers.shape[0] == kmeans_clusterer.n_clusters
        assert centers.shape[1] == sample_features_matrix.shape[1]
    
    def test_inertia_calculation(self, kmeans_clusterer, sample_features_matrix):
        """Test inertia calculation and access."""
        kmeans_clusterer.fit_predict(sample_features_matrix)
        
        inertia = kmeans_clusterer.get_inertia()
        
        assert isinstance(inertia, (int, float))
        assert inertia >= 0
    
    def test_reproducibility(self, sample_features_matrix):
        """Test that clustering is reproducible with same random state."""
        clusterer1 = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer2 = KMeansClusterer(n_clusters=3, random_state=42)
        
        labels1 = clusterer1.fit_predict(sample_features_matrix)
        labels2 = clusterer2.fit_predict(sample_features_matrix)
        
        # Results should be identical
        np.testing.assert_array_equal(labels1, labels2)
    
    def test_different_cluster_counts(self, sample_features_matrix, n_clusters_param):
        """Test clustering with different numbers of clusters."""
        clusterer = KMeansClusterer(n_clusters=n_clusters_param, random_state=42)
        labels = clusterer.fit_predict(sample_features_matrix)
        
        unique_labels = set(labels)
        assert len(unique_labels) <= n_clusters_param
        
        # Should have reasonable silhouette score
        sil_score = silhouette_score(sample_features_matrix, labels)
        assert sil_score > -0.5  # Very lenient threshold
    
    def test_input_validation(self, kmeans_clusterer):
        """Test input validation for various data types and shapes."""
        # Test empty array
        with pytest.raises(ValueError):
            kmeans_clusterer.fit_predict(np.array([]))
        
        # Test 1D array
        with pytest.raises(ValueError):
            kmeans_clusterer.fit_predict(np.array([1, 2, 3, 4, 5]))
        
        # Test array with NaN values
        data_with_nan = np.array([[1, 2], [3, np.nan], [5, 6]])
        with pytest.raises(ValueError):
            kmeans_clusterer.fit_predict(data_with_nan)
        
        # Test array with infinite values
        data_with_inf = np.array([[1, 2], [3, np.inf], [5, 6]])
        with pytest.raises(ValueError):
            kmeans_clusterer.fit_predict(data_with_inf)
    
    def test_save_and_load_model(self, kmeans_clusterer, sample_features_matrix, tmp_path):
        """Test saving and loading trained model."""
        # Fit model
        kmeans_clusterer.fit_predict(sample_features_matrix)
        
        # Save model
        model_path = tmp_path / "kmeans_model.pkl"
        kmeans_clusterer.save_model(str(model_path))
        
        # Load model
        loaded_clusterer = KMeansClusterer.load_model(str(model_path))
        
        # Test that loaded model works
        new_data = sample_features_matrix[:50]
        original_predictions = kmeans_clusterer.predict(new_data)
        loaded_predictions = loaded_clusterer.predict(new_data)
        
        np.testing.assert_array_equal(original_predictions, loaded_predictions)
    
    def test_fit_with_sample_weights(self, kmeans_clusterer, sample_features_matrix):
        """Test fitting with sample weights if supported."""
        sample_weights = np.random.rand(len(sample_features_matrix))
        
        try:
            labels = kmeans_clusterer.fit_predict(sample_features_matrix, sample_weight=sample_weights)
            assert len(labels) == len(sample_features_matrix)
        except TypeError:
            # Sample weights not supported in this implementation
            pytest.skip("Sample weights not supported")
    
    def test_convergence_checking(self, sample_features_matrix):
        """Test convergence with different max_iter values."""
        # Test with very few iterations
        clusterer_few_iter = KMeansClusterer(n_clusters=3, max_iter=1, random_state=42)
        labels_few = clusterer_few_iter.fit_predict(sample_features_matrix)
        
        # Test with many iterations
        clusterer_many_iter = KMeansClusterer(n_clusters=3, max_iter=1000, random_state=42)
        labels_many = clusterer_many_iter.fit_predict(sample_features_matrix)
        
        # Both should produce valid results
        assert len(set(labels_few)) <= 3
        assert len(set(labels_many)) <= 3
    
    def test_mini_batch_kmeans(self, sample_features_matrix):
        """Test Mini-Batch K-Means if implemented."""
        try:
            from src.clustering import MiniBatchKMeansClusterer
            
            clusterer = MiniBatchKMeansClusterer(n_clusters=3, random_state=42, batch_size=100)
            labels = clusterer.fit_predict(sample_features_matrix)
            
            assert len(labels) == len(sample_features_matrix)
            assert len(set(labels)) <= 3
            
        except ImportError:
            pytest.skip("Mini-Batch K-Means not implemented")


class TestOptimalKFinder:
    """Test suite for OptimalKFinder class."""
    
    def test_initialization_default_parameters(self):
        """Test OptimalKFinder initialization."""
        finder = OptimalKFinder()
        
        assert finder.k_range == range(2, 11)
        assert finder.random_state == 42
        assert finder.n_init == 10
    
    def test_initialization_custom_parameters(self):
        """Test initialization with custom parameters."""
        finder = OptimalKFinder(
            k_range=range(3, 8),
            random_state=123,
            n_init=20
        )
        
        assert finder.k_range == range(3, 8)
        assert finder.random_state == 123
        assert finder.n_init == 20
    
    def test_elbow_method(self, sample_features_matrix):
        """Test elbow method for optimal K selection."""
        finder = OptimalKFinder(k_range=range(2, 8))
        
        optimal_k, scores = finder.find_optimal_k_elbow(sample_features_matrix)
        
        # Check results
        assert isinstance(optimal_k, int)
        assert 2 <= optimal_k < 8
        assert isinstance(scores, dict)
        assert len(scores) == 6  # range(2, 8) has 6 values
        
        # Check that all scores are non-negative (inertia values)
        assert all(score >= 0 for score in scores.values())
    
    def test_silhouette_method(self, sample_features_matrix):
        """Test silhouette method for optimal K selection."""
        finder = OptimalKFinder(k_range=range(2, 6))
        
        optimal_k, scores = finder.find_optimal_k_silhouette(sample_features_matrix)
        
        # Check results
        assert isinstance(optimal_k, int)
        assert 2 <= optimal_k < 6
        assert isinstance(scores, dict)
        assert len(scores) == 4  # range(2, 6) has 4 values
        
        # Check that all scores are in valid silhouette range
        assert all(-1 <= score <= 1 for score in scores.values())
    
    def test_gap_statistic_method(self, sample_features_matrix):
        """Test gap statistic method if implemented."""
        finder = OptimalKFinder(k_range=range(2, 6))
        
        try:
            optimal_k, gap_stats = finder.find_optimal_k_gap_statistic(sample_features_matrix)
            
            assert isinstance(optimal_k, int)
            assert 2 <= optimal_k < 6
            assert isinstance(gap_stats, dict)
            
        except (AttributeError, NotImplementedError):
            pytest.skip("Gap statistic method not implemented")
    
    def test_combined_method(self, sample_features_matrix):
        """Test combined method using multiple criteria."""
        finder = OptimalKFinder(k_range=range(2, 7))
        
        results = finder.find_optimal_k_combined(sample_features_matrix)
        
        assert isinstance(results, dict)
        assert 'elbow_k' in results
        assert 'silhouette_k' in results
        assert 'recommended_k' in results
        
        # All K values should be in valid range
        for k in results.values():
            if isinstance(k, int):
                assert 2 <= k < 7
    
    def test_evaluation_with_known_clusters(self):
        """Test optimal K finding with known ground truth."""
        # Generate data with known number of clusters
        X, _ = make_blobs(n_samples=300, centers=4, cluster_std=1.5, random_state=42)
        
        finder = OptimalKFinder(k_range=range(2, 8))
        
        # Elbow method
        elbow_k, _ = finder.find_optimal_k_elbow(X)
        
        # Silhouette method
        silhouette_k, _ = finder.find_optimal_k_silhouette(X)
        
        # At least one method should find the correct number of clusters (4)
        # or be close to it (allowing for method limitations)
        assert (abs(elbow_k - 4) <= 1) or (abs(silhouette_k - 4) <= 1)
    
    def test_plotting_capabilities(self, sample_features_matrix):
        """Test plotting functionality if available."""
        finder = OptimalKFinder(k_range=range(2, 6))
        
        try:
            # Test elbow plot
            finder.plot_elbow_curve(sample_features_matrix, save_path=None)
            
            # Test silhouette plot
            finder.plot_silhouette_analysis(sample_features_matrix, save_path=None)
            
        except (AttributeError, ImportError):
            pytest.skip("Plotting functionality not available")
    
    def test_performance_with_large_k_range(self, sample_features_matrix):
        """Test performance with larger K range."""
        finder = OptimalKFinder(k_range=range(2, 15))
        
        import time
        start_time = time.time()
        
        optimal_k, scores = finder.find_optimal_k_silhouette(sample_features_matrix)
        
        end_time = time.time()
        computation_time = end_time - start_time
        
        # Should complete in reasonable time
        assert computation_time < 60, f"Computation took too long: {computation_time:.2f}s"
        assert 2 <= optimal_k < 15
    
    def test_edge_cases(self, sample_features_matrix):
        """Test edge cases for optimal K finding."""
        # Test with k_range containing only one value
        finder_single = OptimalKFinder(k_range=range(3, 4))  # Only k=3
        
        optimal_k, scores = finder_single.find_optimal_k_silhouette(sample_features_matrix)
        assert optimal_k == 3
        assert len(scores) == 1
        
        # Test with very small dataset
        small_data = sample_features_matrix[:10]  # Only 10 samples
        
        finder_small = OptimalKFinder(k_range=range(2, 5))
        
        try:
            optimal_k, scores = finder_small.find_optimal_k_silhouette(small_data)
            # Should handle small dataset gracefully
            assert 2 <= optimal_k < 5
        except ValueError:
            # It's acceptable to raise error for too small dataset
            pass


class TestClusteringIntegration:
    """Integration tests for clustering components."""
    
    def test_preprocessing_clustering_pipeline(self, sample_energy_data):
        """Test integration between preprocessing and clustering."""
        from src.data_preprocessing import DataPreprocessor
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        X_processed, _ = preprocessor.fit_transform(sample_energy_data)
        
        # Cluster processed data
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        labels = clusterer.fit_predict(X_processed)
        
        assert len(labels) == len(sample_energy_data)
        assert len(set(labels)) <= 3
    
    def test_clustering_evaluation_pipeline(self, sample_features_matrix):
        """Test integration between clustering and evaluation."""
        from src.evaluation import ClusteringEvaluator
        
        # Perform clustering
        clusterer = KMeansClusterer(n_clusters=4, random_state=42)
        labels = clusterer.fit_predict(sample_features_matrix)
        
        # Evaluate clustering
        evaluator = ClusteringEvaluator()
        metrics = evaluator.evaluate_clustering(sample_features_matrix, labels)
        
        assert isinstance(metrics, dict)
        assert 'silhouette_score' in metrics
        assert 'calinski_harabasz_score' in metrics
        assert 'davies_bouldin_score' in metrics
    
    def test_optimal_k_clustering_pipeline(self, sample_features_matrix):
        """Test pipeline from optimal K finding to clustering."""
        # Find optimal K
        finder = OptimalKFinder(k_range=range(2, 6))
        optimal_k, _ = finder.find_optimal_k_silhouette(sample_features_matrix)
        
        # Use optimal K for clustering
        clusterer = KMeansClusterer(n_clusters=optimal_k, random_state=42)
        labels = clusterer.fit_predict(sample_features_matrix)
        
        # Verify results
        assert len(set(labels)) <= optimal_k
        
        # Should achieve reasonable silhouette score
        sil_score = silhouette_score(sample_features_matrix, labels)
        assert sil_score > 0  # Should be positive for good clustering


@pytest.mark.performance
class TestClusteringPerformance:
    """Performance tests for clustering algorithms."""
    
    @pytest.mark.timeout(60)
    def test_clustering_speed_large_dataset(self):
        """Test clustering speed with large dataset."""
        import time
        
        # Generate large dataset
        n_samples = 10000
        n_features = 20
        X_large = np.random.randn(n_samples, n_features)
        
        clusterer = KMeansClusterer(n_clusters=5, random_state=42)
        
        start_time = time.time()
        labels = clusterer.fit_predict(X_large)
        end_time = time.time()
        
        clustering_time = end_time - start_time
        
        # Should cluster large dataset reasonably quickly
        assert clustering_time < 60, f"Clustering took too long: {clustering_time:.2f}s"
        assert len(labels) == n_samples
    
    def test_memory_efficiency_clustering(self):
        """Test memory usage during clustering."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024**2  # MB
        
        # Create moderately large dataset
        n_samples = 5000
        n_features = 50
        X = np.random.randn(n_samples, n_features)
        
        clusterer = KMeansClusterer(n_clusters=8, random_state=42)
        labels = clusterer.fit_predict(X)
        
        final_memory = process.memory_info().rss / 1024**2  # MB
        memory_increase = final_memory - initial_memory
        
        # Should not use excessive memory
        assert memory_increase < 1000, f"Memory increase too high: {memory_increase:.2f}MB"
        assert len(labels) == n_samples
    
    def test_scalability_with_features(self):
        """Test scalability with increasing number of features."""
        n_samples = 1000
        feature_counts = [5, 10, 20, 50, 100]
        
        times = []
        for n_features in feature_counts:
            X = np.random.randn(n_samples, n_features)
            clusterer = KMeansClusterer(n_clusters=3, random_state=42)
            
            import time
            start_time = time.time()
            clusterer.fit_predict(X)
            end_time = time.time()
            
            times.append(end_time - start_time)
        
        # Time should not increase dramatically with features
        # (This is a rough check - actual scaling depends on implementation)
        assert max(times) < 30, "Clustering time increases too much with features"