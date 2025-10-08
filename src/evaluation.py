"""
Clustering Evaluation Metrics and Analysis
Comprehensive evaluation of clustering performance
"""

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA
from typing import Dict, List, Tuple, Optional, Any
import logging
from src.utils import Logger, timer, error_handler

class ClusterEvaluator:
    """
    Comprehensive clustering evaluation toolkit
    Provides multiple metrics and visualization-ready analysis
    """

    def __init__(self, random_state: int = 42):
        """Initialize evaluator"""
        self.random_state = random_state
        self.logger = Logger.setup_logger(__name__)

        # Evaluation results storage
        self.evaluation_results = {}
        self.silhouette_analysis = {}
        self.stability_analysis = {}

    @timer
    @error_handler
    def comprehensive_evaluation(self, 
                               X: np.ndarray, 
                               labels: np.ndarray,
                               true_labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Perform comprehensive clustering evaluation

        Args:
            X: Feature matrix
            labels: Predicted cluster labels
            true_labels: Ground truth labels (if available)

        Returns:
            Dictionary containing all evaluation metrics
        """
        self.logger.info("Starting comprehensive clustering evaluation")

        results = {
            'basic_info': self._get_basic_info(X, labels),
            'internal_metrics': self._calculate_internal_metrics(X, labels),
            'silhouette_analysis': self._detailed_silhouette_analysis(X, labels),
            'cluster_separation': self._analyze_cluster_separation(X, labels),
            'cluster_compactness': self._analyze_cluster_compactness(X, labels)
        }

        # External metrics (if ground truth is available)
        if true_labels is not None:
            results['external_metrics'] = self._calculate_external_metrics(labels, true_labels)

        # Store results
        self.evaluation_results = results

        self.logger.info("Clustering evaluation completed")
        return results

    def _get_basic_info(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Get basic information about the clustering"""
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)

        # Cluster sizes
        cluster_sizes = {}
        for label in unique_labels:
            count = np.sum(labels == label)
            cluster_sizes[f'cluster_{label}'] = {
                'count': int(count),
                'percentage': float(count / len(labels) * 100)
            }

        # Check for noise points (label = -1 in DBSCAN)
        n_noise = np.sum(labels == -1) if -1 in labels else 0

        return {
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'cluster_sizes': cluster_sizes,
            'min_cluster_size': min([info['count'] for info in cluster_sizes.values()]),
            'max_cluster_size': max([info['count'] for info in cluster_sizes.values()]),
            'avg_cluster_size': np.mean([info['count'] for info in cluster_sizes.values()])
        }

    def _calculate_internal_metrics(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Calculate internal clustering validation metrics"""
        # Remove noise points for metric calculations
        valid_mask = labels != -1
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]

        if len(np.unique(labels_valid)) < 2:
            return {'error': 'Need at least 2 clusters for internal metrics'}

        metrics = {}

        try:
            # Silhouette Score
            metrics['silhouette_score'] = float(silhouette_score(X_valid, labels_valid))
        except Exception as e:
            self.logger.warning(f"Could not calculate silhouette score: {e}")
            metrics['silhouette_score'] = None

        try:
            # Calinski-Harabasz Index (Variance Ratio Criterion)
            metrics['calinski_harabasz_score'] = float(calinski_harabasz_score(X_valid, labels_valid))
        except Exception as e:
            self.logger.warning(f"Could not calculate Calinski-Harabasz score: {e}")
            metrics['calinski_harabasz_score'] = None

        try:
            # Davies-Bouldin Index
            metrics['davies_bouldin_score'] = float(davies_bouldin_score(X_valid, labels_valid))
        except Exception as e:
            self.logger.warning(f"Could not calculate Davies-Bouldin score: {e}")
            metrics['davies_bouldin_score'] = None

        # Within-cluster sum of squares (WCSS)
        wcss = self._calculate_wcss(X_valid, labels_valid)
        metrics['wcss'] = float(wcss)

        # Between-cluster sum of squares (BCSS)
        bcss = self._calculate_bcss(X_valid, labels_valid)
        metrics['bcss'] = float(bcss)

        # Total sum of squares
        tss = wcss + bcss
        metrics['tss'] = float(tss)

        # Variance explained ratio
        metrics['variance_explained_ratio'] = float(bcss / tss) if tss > 0 else 0.0

        return metrics

    def _calculate_wcss(self, X: np.ndarray, labels: np.ndarray) -> float:
        """Calculate Within-Cluster Sum of Squares"""
        wcss = 0
        for label in np.unique(labels):
            cluster_points = X[labels == label]
            if len(cluster_points) > 0:
                centroid = np.mean(cluster_points, axis=0)
                wcss += np.sum((cluster_points - centroid) ** 2)
        return wcss

    def _calculate_bcss(self, X: np.ndarray, labels: np.ndarray) -> float:
        """Calculate Between-Cluster Sum of Squares"""
        overall_centroid = np.mean(X, axis=0)
        bcss = 0

        for label in np.unique(labels):
            cluster_points = X[labels == label]
            if len(cluster_points) > 0:
                cluster_centroid = np.mean(cluster_points, axis=0)
                bcss += len(cluster_points) * np.sum((cluster_centroid - overall_centroid) ** 2)

        return bcss

    def _detailed_silhouette_analysis(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Perform detailed silhouette analysis"""
        valid_mask = labels != -1
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]

        if len(np.unique(labels_valid)) < 2:
            return {'error': 'Need at least 2 clusters for silhouette analysis'}

        # Calculate silhouette scores for each sample
        sample_silhouette_values = silhouette_samples(X_valid, labels_valid)

        # Average silhouette score
        avg_silhouette_score = np.mean(sample_silhouette_values)

        # Silhouette analysis per cluster
        cluster_silhouettes = {}
        for label in np.unique(labels_valid):
            cluster_mask = labels_valid == label
            cluster_silhouettes[f'cluster_{label}'] = {
                'mean_silhouette': float(np.mean(sample_silhouette_values[cluster_mask])),
                'median_silhouette': float(np.median(sample_silhouette_values[cluster_mask])),
                'std_silhouette': float(np.std(sample_silhouette_values[cluster_mask])),
                'min_silhouette': float(np.min(sample_silhouette_values[cluster_mask])),
                'max_silhouette': float(np.max(sample_silhouette_values[cluster_mask])),
                'size': int(np.sum(cluster_mask))
            }

        return {
            'avg_silhouette_score': float(avg_silhouette_score),
            'sample_silhouette_values': sample_silhouette_values.tolist(),
            'cluster_silhouettes': cluster_silhouettes,
            'silhouette_interpretation': self._interpret_silhouette_score(avg_silhouette_score)
        }

    def _interpret_silhouette_score(self, score: float) -> str:
        """Interpret silhouette score"""
        if score >= 0.7:
            return "Strong structure - clusters are well separated"
        elif score >= 0.5:
            return "Reasonable structure - clusters are moderately separated"
        elif score >= 0.25:
            return "Weak structure - clusters may overlap"
        else:
            return "Poor structure - clusters are likely overlapping or arbitrary"

    def _analyze_cluster_separation(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Analyze separation between clusters"""
        valid_mask = labels != -1
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]

        unique_labels = np.unique(labels_valid)
        n_clusters = len(unique_labels)

        # Calculate cluster centroids
        centroids = {}
        for label in unique_labels:
            centroids[label] = np.mean(X_valid[labels_valid == label], axis=0)

        # Calculate inter-cluster distances
        inter_cluster_distances = {}
        for i, label1 in enumerate(unique_labels):
            for j, label2 in enumerate(unique_labels):
                if i < j:  # Avoid duplicates
                    distance = np.linalg.norm(centroids[label1] - centroids[label2])
                    inter_cluster_distances[f'cluster_{label1}_vs_{label2}'] = float(distance)

        # Overall separation metrics
        distances = list(inter_cluster_distances.values())

        return {
            'inter_cluster_distances': inter_cluster_distances,
            'min_separation': float(min(distances)) if distances else 0.0,
            'max_separation': float(max(distances)) if distances else 0.0,
            'avg_separation': float(np.mean(distances)) if distances else 0.0,
            'std_separation': float(np.std(distances)) if distances else 0.0,
            'centroids': {f'cluster_{k}': v.tolist() for k, v in centroids.items()}
        }

    def _analyze_cluster_compactness(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Analyze compactness within clusters"""
        valid_mask = labels != -1
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]

        compactness_metrics = {}

        for label in np.unique(labels_valid):
            cluster_points = X_valid[labels_valid == label]
            if len(cluster_points) > 1:
                # Calculate centroid
                centroid = np.mean(cluster_points, axis=0)

                # Calculate distances from centroid
                distances = [np.linalg.norm(point - centroid) for point in cluster_points]

                compactness_metrics[f'cluster_{label}'] = {
                    'mean_distance_to_centroid': float(np.mean(distances)),
                    'max_distance_to_centroid': float(np.max(distances)),
                    'std_distance_to_centroid': float(np.std(distances)),
                    'diameter': float(np.max(distances)) * 2,  # Approximation
                    'cluster_size': len(cluster_points)
                }
            else:
                compactness_metrics[f'cluster_{label}'] = {
                    'mean_distance_to_centroid': 0.0,
                    'max_distance_to_centroid': 0.0,
                    'std_distance_to_centroid': 0.0,
                    'diameter': 0.0,
                    'cluster_size': len(cluster_points)
                }

        # Overall compactness
        all_mean_distances = [metrics['mean_distance_to_centroid'] 
                             for metrics in compactness_metrics.values()]

        return {
            'cluster_compactness': compactness_metrics,
            'avg_compactness': float(np.mean(all_mean_distances)) if all_mean_distances else 0.0,
            'compactness_variation': float(np.std(all_mean_distances)) if all_mean_distances else 0.0
        }

    def _calculate_external_metrics(self, pred_labels: np.ndarray, true_labels: np.ndarray) -> Dict[str, float]:
        """Calculate external validation metrics (when ground truth is available)"""
        metrics = {}

        try:
            # Adjusted Rand Index
            metrics['adjusted_rand_score'] = float(adjusted_rand_score(true_labels, pred_labels))
        except Exception as e:
            self.logger.warning(f"Could not calculate Adjusted Rand Score: {e}")
            metrics['adjusted_rand_score'] = None

        try:
            # Normalized Mutual Information
            metrics['normalized_mutual_info'] = float(normalized_mutual_info_score(true_labels, pred_labels))
        except Exception as e:
            self.logger.warning(f"Could not calculate Normalized Mutual Information: {e}")
            metrics['normalized_mutual_info'] = None

        return metrics

    @timer
    def stability_analysis(self, X: np.ndarray, clustering_func, n_runs: int = 10) -> Dict[str, Any]:
        """
        Analyze clustering stability across multiple runs

        Args:
            X: Feature matrix
            clustering_func: Function that returns cluster labels
            n_runs: Number of runs for stability analysis

        Returns:
            Stability analysis results
        """
        self.logger.info(f"Performing stability analysis with {n_runs} runs")

        all_labels = []
        all_metrics = []

        for run in range(n_runs):
            # Get clustering results
            labels = clustering_func(X)
            all_labels.append(labels)

            # Calculate metrics for this run
            if len(np.unique(labels)) > 1:
                silhouette = silhouette_score(X, labels)
                all_metrics.append(silhouette)

        # Calculate stability metrics
        stability_results = {
            'n_runs': n_runs,
            'silhouette_scores': all_metrics,
            'mean_silhouette': float(np.mean(all_metrics)) if all_metrics else 0.0,
            'std_silhouette': float(np.std(all_metrics)) if all_metrics else 0.0,
            'stability_score': self._calculate_stability_score(all_labels)
        }

        self.stability_analysis = stability_results
        return stability_results

    def _calculate_stability_score(self, all_labels: List[np.ndarray]) -> float:
        """Calculate stability score based on label consistency"""
        if len(all_labels) < 2:
            return 1.0

        # Calculate pairwise ARI between all runs
        ari_scores = []
        n_runs = len(all_labels)

        for i in range(n_runs):
            for j in range(i + 1, n_runs):
                ari = adjusted_rand_score(all_labels[i], all_labels[j])
                ari_scores.append(ari)

        return float(np.mean(ari_scores)) if ari_scores else 0.0

    def generate_evaluation_report(self) -> Dict[str, Any]:
        """Generate comprehensive evaluation report"""
        if not self.evaluation_results:
            return {'error': 'No evaluation results available. Run comprehensive_evaluation first.'}

        report = {
            'summary': self._generate_summary(),
            'detailed_results': self.evaluation_results,
            'recommendations': self._generate_recommendations(),
            'stability_results': self.stability_analysis if self.stability_analysis else None
        }

        return report

    def _generate_summary(self) -> Dict[str, Any]:
        """Generate summary of evaluation results"""
        if not self.evaluation_results:
            return {}

        basic_info = self.evaluation_results.get('basic_info', {})
        internal_metrics = self.evaluation_results.get('internal_metrics', {})
        silhouette_analysis = self.evaluation_results.get('silhouette_analysis', {})

        return {
            'clustering_quality': self._assess_clustering_quality(internal_metrics),
            'n_clusters': basic_info.get('n_clusters', 0),
            'n_samples': basic_info.get('n_samples', 0),
            'silhouette_score': internal_metrics.get('silhouette_score'),
            'variance_explained': internal_metrics.get('variance_explained_ratio'),
            'cluster_balance': self._assess_cluster_balance(basic_info)
        }

    def _assess_clustering_quality(self, metrics: Dict[str, Any]) -> str:
        """Assess overall clustering quality"""
        silhouette = metrics.get('silhouette_score', 0)

        if silhouette is None:
            return "Unable to assess"
        elif silhouette >= 0.7:
            return "Excellent"
        elif silhouette >= 0.5:
            return "Good"
        elif silhouette >= 0.25:
            return "Fair"
        else:
            return "Poor"

    def _assess_cluster_balance(self, basic_info: Dict[str, Any]) -> str:
        """Assess cluster size balance"""
        cluster_sizes = basic_info.get('cluster_sizes', {})
        if not cluster_sizes:
            return "Unknown"

        sizes = [info['count'] for info in cluster_sizes.values()]
        max_size = max(sizes)
        min_size = min(sizes)

        if max_size / min_size <= 3:
            return "Well balanced"
        elif max_size / min_size <= 10:
            return "Moderately balanced"
        else:
            return "Imbalanced"

    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on evaluation results"""
        recommendations = []

        if not self.evaluation_results:
            return ["Run evaluation first to get recommendations"]

        internal_metrics = self.evaluation_results.get('internal_metrics', {})
        basic_info = self.evaluation_results.get('basic_info', {})

        # Silhouette score recommendations
        silhouette = internal_metrics.get('silhouette_score', 0)
        if silhouette is not None:
            if silhouette < 0.25:
                recommendations.append("Consider trying different number of clusters or different clustering algorithm")
            elif silhouette < 0.5:
                recommendations.append("Clustering shows weak structure. Consider feature engineering or preprocessing")

        # Cluster balance recommendations
        cluster_balance = self._assess_cluster_balance(basic_info)
        if cluster_balance == "Imbalanced":
            recommendations.append("Clusters are imbalanced. Consider adjusting clustering parameters or using different algorithm")

        # Variance explained recommendations
        variance_explained = internal_metrics.get('variance_explained_ratio', 0)
        if variance_explained < 0.5:
            recommendations.append("Low variance explained. Consider increasing number of clusters or improving features")

        return recommendations if recommendations else ["Clustering appears to be of good quality"]

# Example usage
if __name__ == "__main__":
    # This would typically be run with actual clustering results
    pass
