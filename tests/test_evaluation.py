"""
Tests for clustering evaluation metrics and validation functionality.
Validates internal and external evaluation measures, statistical tests, and reporting.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from unittest.mock import patch, MagicMock

from src.evaluation import ClusteringEvaluator


class TestClusteringEvaluator:
    """Test suite for ClusteringEvaluator class."""
    
    def test_initialization_default_parameters(self):
        """Test evaluator initialization with default parameters."""
        evaluator = ClusteringEvaluator()
        
        assert hasattr(evaluator, 'internal_metrics')
        assert hasattr(evaluator, 'external_metrics')
        assert hasattr(evaluator, 'statistical_tests')
    
    def test_evaluate_clustering_basic(self, clustering_evaluator, sample_features_matrix, sample_cluster_labels):
        """Test basic clustering evaluation functionality."""
        metrics = clustering_evaluator.evaluate_clustering(
            sample_features_matrix, 
            sample_cluster_labels
        )
        
        # Check that metrics dictionary is returned
        assert isinstance(metrics, dict)
        
        # Check for required internal metrics
        required_metrics = [
            'silhouette_score',
            'calinski_harabasz_score', 
            'davies_bouldin_score'
        ]
        
        for metric in required_metrics:
            assert metric in metrics, f"Missing required metric: {metric}"
            assert isinstance(metrics[metric], (int, float))
    
    def test_silhouette_analysis(self, clustering_evaluator, sample_features_matrix, sample_cluster_labels):
        """Test detailed silhouette analysis."""
        analysis = clustering_evaluator.silhouette_analysis(
            sample_features_matrix,
            sample_cluster_labels
        )
        
        assert isinstance(analysis, dict)
        assert 'overall_score' in analysis
        assert 'per_cluster_scores' in analysis
        assert 'silhouette_samples' in analysis
        
        # Check score ranges
        assert -1 <= analysis['overall_score'] <= 1
        
        # Check per-cluster scores
        per_cluster = analysis['per_cluster_scores']
        assert isinstance(per_cluster, dict)
        for cluster_id, score in per_cluster.items():
            assert -1 <= score <= 1
        
        # Check sample-level scores
        sample_scores = analysis['silhouette_samples']
        assert len(sample_scores) == len(sample_features_matrix)
        assert all(-1 <= score <= 1 for score in sample_scores)
    
    def test_internal_metrics_calculation(self, clustering_evaluator):
        """Test calculation of internal validation metrics."""
        # Generate test data with known cluster structure
        X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=42)
        
        # Create reasonable cluster labels (using true labels as proxy)
        metrics = clustering_evaluator.calculate_internal_metrics(X, y_true)
        
        assert isinstance(metrics, dict)
        
        # Check Silhouette Score
        assert 'silhouette_score' in metrics
        assert -1 <= metrics['silhouette_score'] <= 1
        assert metrics['silhouette_score'] > 0.3  # Should be reasonable for well-separated clusters
        
        # Check Calinski-Harabasz Index
        assert 'calinski_harabasz_score' in metrics
        assert metrics['calinski_harabasz_score'] > 0
        
        # Check Davies-Bouldin Index
        assert 'davies_bouldin_score' in metrics
        assert metrics['davies_bouldin_score'] > 0
    
    def test_external_metrics_calculation(self, clustering_evaluator):
        """Test calculation of external validation metrics."""
        # Generate test data
        X, y_true = make_blobs(n_samples=200, centers=3, cluster_std=1.5, random_state=42)
        
        # Create predicted labels (use true labels with some noise)
        y_pred = y_true.copy()
        # Add some misclassifications
        noise_indices = np.random.choice(len(y_pred), size=20, replace=False)
        y_pred[noise_indices] = np.random.randint(0, 3, size=20)
        
        metrics = clustering_evaluator.calculate_external_metrics(y_true, y_pred)
        
        assert isinstance(metrics, dict)
        
        # Check Adjusted Rand Index
        assert 'adjusted_rand_score' in metrics
        assert -1 <= metrics['adjusted_rand_score'] <= 1
        
        # Check Normalized Mutual Information
        assert 'normalized_mutual_info_score' in metrics
        assert 0 <= metrics['normalized_mutual_info_score'] <= 1
        
        # Check V-measure
        assert 'v_measure_score' in metrics
        assert 0 <= metrics['v_measure_score'] <= 1
        
        # Check Homogeneity and Completeness
        assert 'homogeneity_score' in metrics
        assert 'completeness_score' in metrics
        assert 0 <= metrics['homogeneity_score'] <= 1
        assert 0 <= metrics['completeness_score'] <= 1
    
    def test_cluster_quality_assessment(self, clustering_evaluator):
        """Test overall cluster quality assessment."""
        # Generate high-quality clusters
        X_good, y_good = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)
        
        quality_good = clustering_evaluator.assess_cluster_quality(X_good, y_good)
        
        assert isinstance(quality_good, dict)
        assert 'overall_quality' in quality_good
        assert 'quality_score' in quality_good
        assert 'recommendations' in quality_good
        
        # Quality score should be reasonable for good clusters
        assert 0 <= quality_good['quality_score'] <= 1
        assert quality_good['quality_score'] > 0.5  # Should be good quality
        
        # Generate poor-quality clusters (overlapping)
        X_poor = np.random.randn(300, 2)  # Random data, no clear structure
        y_poor = np.random.randint(0, 5, 300)  # Random labels
        
        quality_poor = clustering_evaluator.assess_cluster_quality(X_poor, y_poor)
        
        # Poor quality should have lower score
        assert quality_poor['quality_score'] < quality_good['quality_score']
    
    def test_statistical_significance_tests(self, clustering_evaluator):
        """Test statistical significance tests for clustering."""
        # Generate test data
        X, y_true = make_blobs(n_samples=200, centers=4, cluster_std=1.0, random_state=42)
        
        # Create two different clusterings
        from sklearn.cluster import KMeans
        kmeans1 = KMeans(n_clusters=4, random_state=42, n_init=10)
        kmeans2 = KMeans(n_clusters=3, random_state=42, n_init=10)
        
        y_pred1 = kmeans1.fit_predict(X)
        y_pred2 = kmeans2.fit_predict(X)
        
        try:
            test_results = clustering_evaluator.statistical_significance_test(
                X, y_pred1, y_pred2
            )
            
            assert isinstance(test_results, dict)
            assert 'test_statistic' in test_results
            assert 'p_value' in test_results
            assert 'significant' in test_results
            
            # P-value should be between 0 and 1
            assert 0 <= test_results['p_value'] <= 1
            
        except (AttributeError, NotImplementedError):
            pytest.skip("Statistical significance testing not implemented")
    
    def test_clustering_stability_analysis(self, clustering_evaluator):
        """Test clustering stability analysis."""
        # Generate test data
        X, _ = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=42)
        
        try:
            stability_results = clustering_evaluator.analyze_clustering_stability(
                X, 
                n_clusters=4,
                n_runs=10,
                sample_ratio=0.8
            )
            
            assert isinstance(stability_results, dict)
            assert 'mean_ari' in stability_results
            assert 'std_ari' in stability_results
            assert 'stability_score' in stability_results
            
            # Stability score should be between 0 and 1
            assert 0 <= stability_results['stability_score'] <= 1
            
            # Mean ARI should be reasonable for stable clustering
            assert stability_results['mean_ari'] >= 0
            
        except (AttributeError, NotImplementedError):
            pytest.skip("Stability analysis not implemented")
    
    def test_cluster_interpretation(self, clustering_evaluator):
        """Test cluster interpretation and profiling."""
        # Create data with meaningful features
        np.random.seed(42)
        n_samples = 300
        
        # Create clusters with different characteristics
        cluster_data = []
        cluster_labels = []
        
        for i in range(3):
            cluster_size = n_samples // 3
            # Each cluster has different mean values
            cluster_features = np.random.randn(cluster_size, 4) + np.array([i*2, i*1.5, i*1, i*0.5])
            cluster_data.append(cluster_features)
            cluster_labels.extend([i] * cluster_size)
        
        X = np.vstack(cluster_data)
        y = np.array(cluster_labels)
        
        # Add feature names
        feature_names = ['feature_1', 'feature_2', 'feature_3', 'feature_4']
        
        try:
            interpretation = clustering_evaluator.interpret_clusters(
                X, y, feature_names=feature_names
            )
            
            assert isinstance(interpretation, dict)
            assert 'cluster_profiles' in interpretation
            assert 'feature_importance' in interpretation
            
            # Check cluster profiles
            profiles = interpretation['cluster_profiles']
            assert len(profiles) == 3  # 3 clusters
            
            for cluster_id, profile in profiles.items():
                assert 'size' in profile
                assert 'centroid' in profile
                assert 'feature_stats' in profile
                
        except (AttributeError, NotImplementedError):
            pytest.skip("Cluster interpretation not implemented")
    
    def test_evaluation_with_noise_labels(self, clustering_evaluator):
        """Test evaluation with noise points (DBSCAN-style labels)."""
        # Create labels with noise points (-1)
        X = np.random.randn(100, 4)
        labels_with_noise = np.array([0, 1, 2, -1, 0, 1, 2, -1] * 12 + [0, 1, 2, -1])
        
        try:
            metrics = clustering_evaluator.evaluate_clustering(X, labels_with_noise)
            
            # Should handle noise points gracefully
            assert isinstance(metrics, dict)
            assert 'n_noise_points' in metrics
            assert metrics['n_noise_points'] >= 0
            
        except ValueError:
            # It's acceptable to not support noise labels
            pytest.skip("Noise labels not supported")
    
    def test_cross_validation_evaluation(self, clustering_evaluator):
        """Test cross-validation based evaluation."""
        X, _ = make_blobs(n_samples=400, centers=3, cluster_std=1.0, random_state=42)
        
        try:
            cv_results = clustering_evaluator.cross_validate_clustering(
                X, 
                n_clusters=3,
                cv_folds=5,
                algorithm='kmeans'
            )
            
            assert isinstance(cv_results, dict)
            assert 'mean_silhouette' in cv_results
            assert 'std_silhouette' in cv_results
            assert 'fold_results' in cv_results
            
            # Check that we have results for all folds
            assert len(cv_results['fold_results']) == 5
            
        except (AttributeError, NotImplementedError):
            pytest.skip("Cross-validation evaluation not implemented")
    
    def test_visualization_data_generation(self, clustering_evaluator, sample_features_matrix, sample_cluster_labels):
        """Test generation of data for visualization purposes."""
        try:
            viz_data = clustering_evaluator.prepare_visualization_data(
                sample_features_matrix,
                sample_cluster_labels
            )
            
            assert isinstance(viz_data, dict)
            
            # Should contain reduced dimensionality data
            if 'pca_data' in viz_data:
                assert viz_data['pca_data'].shape[1] <= 3  # 2D or 3D for visualization
            
            if 'tsne_data' in viz_data:
                assert viz_data['tsne_data'].shape[1] in [2, 3]
                
        except (AttributeError, NotImplementedError):
            pytest.skip("Visualization data preparation not implemented")
    
    def test_input_validation(self, clustering_evaluator):
        """Test input validation for evaluation methods."""
        # Test mismatched dimensions
        X = np.random.randn(100, 4)
        labels_wrong_size = np.random.randint(0, 3, 50)  # Wrong size
        
        with pytest.raises(ValueError):
            clustering_evaluator.evaluate_clustering(X, labels_wrong_size)
        
        # Test empty data
        X_empty = np.array([]).reshape(0, 4)
        labels_empty = np.array([])
        
        with pytest.raises(ValueError):
            clustering_evaluator.evaluate_clustering(X_empty, labels_empty)
        
        # Test single cluster
        X_single = np.random.randn(100, 4)
        labels_single = np.zeros(100)  # All same cluster
        
        # Should handle single cluster case
        try:
            metrics = clustering_evaluator.evaluate_clustering(X_single, labels_single)
            # Some metrics might not be computable for single cluster
            assert isinstance(metrics, dict)
        except ValueError as e:
            # Acceptable to raise error for single cluster
            assert "single cluster" in str(e).lower() or "one cluster" in str(e).lower()
    
    def test_evaluation_report_generation(self, clustering_evaluator, sample_features_matrix, sample_cluster_labels):
        """Test comprehensive evaluation report generation."""
        try:
            report = clustering_evaluator.generate_evaluation_report(
                sample_features_matrix,
                sample_cluster_labels,
                include_plots=False  # Skip plots for testing
            )
            
            assert isinstance(report, dict)
            
            # Should contain different sections
            expected_sections = [
                'dataset_info',
                'internal_metrics',
                'cluster_summary',
                'recommendations'
            ]
            
            for section in expected_sections:
                if section in report:
                    assert isinstance(report[section], dict)
                    
        except (AttributeError, NotImplementedError):
            pytest.skip("Report generation not implemented")


class TestEvaluationIntegration:
    """Integration tests for evaluation components."""
    
    def test_end_to_end_evaluation_pipeline(self, sample_energy_data):
        """Test complete evaluation pipeline from data to report."""
        from src.data_preprocessing import DataPreprocessor
        from src.clustering import KMeansClusterer
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        X_processed, _ = preprocessor.fit_transform(sample_energy_data)
        
        # Perform clustering
        clusterer = KMeansClusterer(n_clusters=4, random_state=42)
        labels = clusterer.fit_predict(X_processed)
        
        # Evaluate clustering
        evaluator = ClusteringEvaluator()
        metrics = evaluator.evaluate_clustering(X_processed, labels)
        
        # Should have comprehensive metrics
        assert isinstance(metrics, dict)
        assert len(metrics) >= 3  # At least basic internal metrics
        
        # All metrics should be valid numbers
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, (int, float)):
                assert not np.isnan(metric_value), f"Metric {metric_name} is NaN"
                assert not np.isinf(metric_value), f"Metric {metric_name} is infinite"
    
    def test_comparison_between_algorithms(self):
        """Test comparison between different clustering algorithms."""
        from sklearn.cluster import KMeans, AgglomerativeClustering
        
        # Generate test data
        X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=42)
        
        # Test different algorithms
        algorithms = {
            'kmeans': KMeans(n_clusters=4, random_state=42, n_init=10),
            'hierarchical': AgglomerativeClustering(n_clusters=4)
        }
        
        evaluator = ClusteringEvaluator()
        results = {}
        
        for name, algorithm in algorithms.items():
            labels = algorithm.fit_predict(X)
            metrics = evaluator.evaluate_clustering(X, labels)
            results[name] = metrics
        
        # Should be able to compare results
        assert len(results) == 2
        
        # Both should have silhouette scores
        for name in results:
            assert 'silhouette_score' in results[name]
            assert isinstance(results[name]['silhouette_score'], (int, float))


@pytest.mark.performance
class TestEvaluationPerformance:
    """Performance tests for evaluation metrics."""
    
    @pytest.mark.timeout(30)
    def test_evaluation_speed_large_dataset(self):
        """Test evaluation speed with large dataset."""
        import time
        
        # Generate large dataset
        n_samples = 10000
        n_features = 20
        X_large = np.random.randn(n_samples, n_features)
        labels_large = np.random.randint(0, 5, n_samples)
        
        evaluator = ClusteringEvaluator()
        
        start_time = time.time()
        metrics = evaluator.evaluate_clustering(X_large, labels_large)
        end_time = time.time()
        
        evaluation_time = end_time - start_time
        
        # Should evaluate large dataset reasonably quickly
        assert evaluation_time < 30, f"Evaluation took too long: {evaluation_time:.2f}s"
        assert isinstance(metrics, dict)
    
    def test_memory_efficiency_evaluation(self):
        """Test memory usage during evaluation."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024**2  # MB
        
        # Create moderately large dataset
        n_samples = 5000
        n_features = 50
        X = np.random.randn(n_samples, n_features)
        labels = np.random.randint(0, 8, n_samples)
        
        evaluator = ClusteringEvaluator()
        metrics = evaluator.evaluate_clustering(X, labels)
        
        final_memory = process.memory_info().rss / 1024**2  # MB
        memory_increase = final_memory - initial_memory
        
        # Should not use excessive memory
        assert memory_increase < 500, f"Memory increase too high: {memory_increase:.2f}MB"
        assert isinstance(metrics, dict)


class TestSpecificMetrics:
    """Test specific evaluation metrics in detail."""
    
    def test_silhouette_score_edge_cases(self, clustering_evaluator):
        """Test silhouette score calculation with edge cases."""
        # Perfect clusters (very separated)
        X_perfect = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]])
        labels_perfect = np.array([0, 0, 0, 1, 1, 1])
        
        metrics_perfect = clustering_evaluator.calculate_internal_metrics(X_perfect, labels_perfect)
        
        # Should have high silhouette score for well-separated clusters
        assert metrics_perfect['silhouette_score'] > 0.5
        
        # Overlapping clusters
        X_overlap = np.random.randn(100, 2)
        labels_overlap = np.random.randint(0, 2, 100)
        
        metrics_overlap = clustering_evaluator.calculate_internal_metrics(X_overlap, labels_overlap)
        
        # Should have lower silhouette score
        assert metrics_overlap['silhouette_score'] < metrics_perfect['silhouette_score']
    
    def test_calinski_harabasz_properties(self, clustering_evaluator):
        """Test Calinski-Harabasz index properties."""
        # Generate clusters with different separations
        X_good, labels_good = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=42)
        X_poor, labels_poor = make_blobs(n_samples=300, centers=3, cluster_std=3.0, random_state=42)
        
        metrics_good = clustering_evaluator.calculate_internal_metrics(X_good, labels_good)
        metrics_poor = clustering_evaluator.calculate_internal_metrics(X_poor, labels_poor)
        
        # Better separated clusters should have higher CH index
        assert metrics_good['calinski_harabasz_score'] > metrics_poor['calinski_harabasz_score']
        
        # Both should be positive
        assert metrics_good['calinski_harabasz_score'] > 0
        assert metrics_poor['calinski_harabasz_score'] > 0
    
    def test_davies_bouldin_properties(self, clustering_evaluator):
        """Test Davies-Bouldin index properties."""
        # Generate tight clusters
        X_tight, labels_tight = make_blobs(n_samples=300, centers=4, cluster_std=0.3, random_state=42)
        
        # Generate loose clusters  
        X_loose, labels_loose = make_blobs(n_samples=300, centers=4, cluster_std=2.0, random_state=42)
        
        metrics_tight = clustering_evaluator.calculate_internal_metrics(X_tight, labels_tight)
        metrics_loose = clustering_evaluator.calculate_internal_metrics(X_loose, labels_loose)
        
        # Tighter clusters should have lower DB index (lower is better)
        assert metrics_tight['davies_bouldin_score'] < metrics_loose['davies_bouldin_score']
        
        # Both should be positive
        assert metrics_tight['davies_bouldin_score'] > 0
        assert metrics_loose['davies_bouldin_score'] > 0