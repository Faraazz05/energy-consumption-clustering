"""
K-means Clustering Engine for Energy Consumption Analysis
Advanced clustering implementation with optimal K determination
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from typing import Tuple, Dict, List, Optional, Any
import logging
from src.utils import Logger, FileManager, timer, error_handler

class EnergyClusteringEngine:
    """
    Advanced K-means clustering engine with automatic optimization
    Includes elbow method, silhouette analysis, and cluster profiling
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize clustering engine

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.logger = Logger.setup_logger(__name__)

        # Clustering components
        self.kmeans_model = None
        self.optimal_k = None
        self.cluster_labels = None
        self.cluster_centers = None

        # Analysis results
        self.elbow_analysis = {}
        self.silhouette_analysis = {}
        self.cluster_profiles = {}

        # Configuration
        self.k_range = range(2, 21)  # Test K from 2 to 20
        self.max_iter = 300
        self.n_init = 10
        self.tol = 1e-4

    @timer
    @error_handler
    def find_optimal_k(self, X: np.ndarray, method: str = 'combined') -> int:
        """
        Find optimal number of clusters using multiple methods

        Args:
            X: Feature matrix
            method: 'elbow', 'silhouette', or 'combined'

        Returns:
            Optimal number of clusters
        """
        self.logger.info(f"Finding optimal K using {method} method")

        # Initialize analysis storage
        inertias = []
        silhouette_scores = []
        calinski_harabasz_scores = []
        davies_bouldin_scores = []

        # Test different values of K
        for k in self.k_range:
            self.logger.debug(f"Testing K={k}")

            # Fit K-means
            kmeans = KMeans(
                n_clusters=k,
                random_state=self.random_state,
                max_iter=self.max_iter,
                n_init=self.n_init,
                tol=self.tol
            )
            cluster_labels = kmeans.fit_predict(X)

            # Calculate metrics
            inertias.append(kmeans.inertia_)

            # Silhouette score (requires at least 2 clusters)
            if k > 1:
                sil_score = silhouette_score(X, cluster_labels)
                silhouette_scores.append(sil_score)

                # Additional metrics
                ch_score = calinski_harabasz_score(X, cluster_labels)
                db_score = davies_bouldin_score(X, cluster_labels)

                calinski_harabasz_scores.append(ch_score)
                davies_bouldin_scores.append(db_score)
            else:
                silhouette_scores.append(0)
                calinski_harabasz_scores.append(0)
                davies_bouldin_scores.append(float('inf'))

        # Store analysis results
        self.elbow_analysis = {
            'k_values': list(self.k_range),
            'inertias': inertias,
            'elbow_k': self._find_elbow_point(list(self.k_range), inertias)
        }

        self.silhouette_analysis = {
            'k_values': list(self.k_range),
            'silhouette_scores': silhouette_scores,
            'best_silhouette_k': list(self.k_range)[np.argmax(silhouette_scores)],
            'calinski_harabasz_scores': calinski_harabasz_scores,
            'davies_bouldin_scores': davies_bouldin_scores
        }

        # Determine optimal K based on method
        if method == 'elbow':
            optimal_k = self.elbow_analysis['elbow_k']
        elif method == 'silhouette':
            optimal_k = self.silhouette_analysis['best_silhouette_k']
        else:  # combined
            optimal_k = self._combined_optimal_k()

        self.optimal_k = optimal_k
        self.logger.info(f"Optimal K determined: {optimal_k}")

        return optimal_k

    def _find_elbow_point(self, k_values: List[int], inertias: List[float]) -> int:
        """Find elbow point using the rate of change method"""
        # Calculate first and second derivatives
        first_diff = np.diff(inertias)
        second_diff = np.diff(first_diff)

        # Find the point where the second derivative is maximum (most curved)
        elbow_idx = np.argmax(second_diff) + 2  # +2 because of double diff

        # Ensure the index is within bounds
        elbow_idx = min(elbow_idx, len(k_values) - 1)

        return k_values[elbow_idx]

    def _combined_optimal_k(self) -> int:
        """Combine multiple methods to find optimal K"""
        elbow_k = self.elbow_analysis['elbow_k']
        silhouette_k = self.silhouette_analysis['best_silhouette_k']

        # Weight factors
        elbow_weight = 0.4
        silhouette_weight = 0.6

        # If both methods agree or are close, use that value
        if abs(elbow_k - silhouette_k) <= 1:
            return silhouette_k

        # Otherwise, prioritize silhouette score but consider elbow
        k_candidates = [elbow_k, silhouette_k]
        k_scores = []

        for k in k_candidates:
            if k in self.silhouette_analysis['k_values']:
                k_idx = self.silhouette_analysis['k_values'].index(k)
                sil_score = self.silhouette_analysis['silhouette_scores'][k_idx]

                # Normalize elbow contribution (inverse of inertia change)
                if k in self.elbow_analysis['k_values']:
                    k_elbow_idx = self.elbow_analysis['k_values'].index(k)
                    inertia_score = 1 / (self.elbow_analysis['inertias'][k_elbow_idx] + 1)
                else:
                    inertia_score = 0

                combined_score = (silhouette_weight * sil_score + 
                                elbow_weight * inertia_score)
                k_scores.append(combined_score)
            else:
                k_scores.append(0)

        # Return K with highest combined score
        best_idx = np.argmax(k_scores)
        return k_candidates[best_idx]

    @timer
    @error_handler
    def fit_predict(self, X: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        """
        Fit K-means model and predict cluster labels

        Args:
            X: Feature matrix
            k: Number of clusters (if None, use optimal K)

        Returns:
            Cluster labels
        """
        if k is None:
            if self.optimal_k is None:
                k = self.find_optimal_k(X)
            else:
                k = self.optimal_k

        self.logger.info(f"Fitting K-means with K={k}")

        # Fit K-means model
        self.kmeans_model = KMeans(
            n_clusters=k,
            random_state=self.random_state,
            max_iter=self.max_iter,
            n_init=self.n_init,
            tol=self.tol
        )

        self.cluster_labels = self.kmeans_model.fit_predict(X)
        self.cluster_centers = self.kmeans_model.cluster_centers_

        # Calculate final metrics
        self._calculate_final_metrics(X)

        self.logger.info(f"Clustering completed. {k} clusters identified.")
        return self.cluster_labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels for new data"""
        if self.kmeans_model is None:
            raise ValueError("Model not fitted. Call fit_predict first.")

        return self.kmeans_model.predict(X)

    def _calculate_final_metrics(self, X: np.ndarray) -> None:
        """Calculate final clustering metrics"""
        if self.cluster_labels is None:
            return

        n_clusters = len(np.unique(self.cluster_labels))

        # Silhouette metrics
        silhouette_avg = silhouette_score(X, self.cluster_labels)

        # Other metrics
        calinski_harabasz = calinski_harabasz_score(X, self.cluster_labels)
        davies_bouldin = davies_bouldin_score(X, self.cluster_labels)

        # Inertia (WCSS)
        inertia = self.kmeans_model.inertia_

        # Store metrics
        self.final_metrics = {
            'n_clusters': n_clusters,
            'silhouette_score': silhouette_avg,
            'calinski_harabasz_score': calinski_harabasz,
            'davies_bouldin_score': davies_bouldin,
            'inertia': inertia,
            'n_samples': X.shape[0],
            'n_features': X.shape[1]
        }

    @timer
    def generate_cluster_profiles(self, 
                                X: np.ndarray, 
                                feature_names: List[str],
                                original_data: Optional[pd.DataFrame] = None) -> Dict[int, Dict]:
        """
        Generate detailed profiles for each cluster

        Args:
            X: Scaled feature matrix
            feature_names: Names of features
            original_data: Original unscaled data for interpretation

        Returns:
            Dictionary of cluster profiles
        """
        if self.cluster_labels is None:
            raise ValueError("Model not fitted. Call fit_predict first.")

        self.logger.info("Generating cluster profiles")

        profiles = {}
        unique_clusters = np.unique(self.cluster_labels)

        for cluster_id in unique_clusters:
            cluster_mask = self.cluster_labels == cluster_id
            cluster_data = X[cluster_mask]

            # Basic statistics on scaled data
            profile = {
                'cluster_id': int(cluster_id),
                'size': int(np.sum(cluster_mask)),
                'percentage': float(np.sum(cluster_mask) / len(self.cluster_labels) * 100),
                'center': self.cluster_centers[cluster_id].tolist(),
                'feature_stats': {}
            }

            # Feature statistics
            for i, feature_name in enumerate(feature_names):
                feature_data = cluster_data[:, i]

                profile['feature_stats'][feature_name] = {
                    'mean': float(np.mean(feature_data)),
                    'std': float(np.std(feature_data)),
                    'min': float(np.min(feature_data)),
                    'max': float(np.max(feature_data)),
                    'median': float(np.median(feature_data))
                }

            # Original data statistics (if provided)
            if original_data is not None:
                cluster_original = original_data.iloc[cluster_mask]
                profile['original_stats'] = self._calculate_original_stats(cluster_original)

            # Cluster interpretation
            profile['interpretation'] = self._interpret_cluster(profile, feature_names)

            profiles[cluster_id] = profile

        self.cluster_profiles = profiles
        return profiles

    def _calculate_original_stats(self, cluster_data: pd.DataFrame) -> Dict:
        """Calculate statistics on original (unscaled) data"""
        stats = {}

        # Key consumption metrics
        consumption_cols = [
            'monthly_consumption_kwh', 'peak_hour_consumption',
            'weekend_consumption', 'average_daily_consumption'
        ]

        for col in consumption_cols:
            if col in cluster_data.columns:
                stats[col] = {
                    'mean': float(cluster_data[col].mean()),
                    'median': float(cluster_data[col].median()),
                    'std': float(cluster_data[col].std())
                }

        # Demographic stats
        if 'household_size' in cluster_data.columns:
            stats['avg_household_size'] = float(cluster_data['household_size'].mean())

        if 'annual_income' in cluster_data.columns:
            stats['avg_income'] = float(cluster_data['annual_income'].mean())

        if 'customer_age' in cluster_data.columns:
            stats['avg_age'] = float(cluster_data['customer_age'].mean())

        # Property type distribution
        if 'property_type' in cluster_data.columns:
            property_dist = cluster_data['property_type'].value_counts(normalize=True)
            stats['property_distribution'] = property_dist.to_dict()

        return stats

    def _interpret_cluster(self, profile: Dict, feature_names: List[str]) -> str:
        """Generate human-readable cluster interpretation"""
        size = profile['size']
        percentage = profile['percentage']

        # Base description
        interpretation = f"Cluster {profile['cluster_id']} contains {size} customers ({percentage:.1f}% of total). "

        # Analyze key features
        if 'original_stats' in profile:
            orig_stats = profile['original_stats']

            # Consumption level
            if 'monthly_consumption_kwh' in orig_stats:
                avg_consumption = orig_stats['monthly_consumption_kwh']['mean']
                if avg_consumption < 200:
                    consumption_level = "low"
                elif avg_consumption < 350:
                    consumption_level = "moderate"
                elif avg_consumption < 500:
                    consumption_level = "high"
                else:
                    consumption_level = "very high"

                interpretation += f"This group shows {consumption_level} energy consumption "
                interpretation += f"(avg: {avg_consumption:.0f} kWh/month). "

            # Demographics
            if 'avg_household_size' in orig_stats:
                household_size = orig_stats['avg_household_size']
                if household_size < 2:
                    household_desc = "small households (single/couple)"
                elif household_size < 4:
                    household_desc = "medium-sized families"
                else:
                    household_desc = "large families"

                interpretation += f"Typical profile: {household_desc}. "

            # Income level
            if 'avg_income' in orig_stats:
                income = orig_stats['avg_income']
                if income < 50000:
                    income_level = "lower income"
                elif income < 100000:
                    income_level = "middle income"
                else:
                    income_level = "higher income"

                interpretation += f"Generally {income_level} bracket. "

        return interpretation

    def get_cluster_summary(self) -> Dict[str, Any]:
        """Get comprehensive clustering summary"""
        if self.cluster_labels is None:
            return {"error": "Model not fitted"}

        summary = {
            'optimal_k': self.optimal_k,
            'n_samples': len(self.cluster_labels),
            'cluster_sizes': {},
            'metrics': getattr(self, 'final_metrics', {}),
            'elbow_analysis': self.elbow_analysis,
            'silhouette_analysis': self.silhouette_analysis
        }

        # Cluster size distribution
        unique, counts = np.unique(self.cluster_labels, return_counts=True)
        for cluster_id, count in zip(unique, counts):
            summary['cluster_sizes'][f'cluster_{cluster_id}'] = {
                'count': int(count),
                'percentage': float(count / len(self.cluster_labels) * 100)
            }

        return summary

    def save_model(self, filepath: str) -> bool:
        """Save trained clustering model"""
        model_data = {
            'kmeans_model': self.kmeans_model,
            'optimal_k': self.optimal_k,
            'cluster_labels': self.cluster_labels,
            'cluster_centers': self.cluster_centers,
            'elbow_analysis': self.elbow_analysis,
            'silhouette_analysis': self.silhouette_analysis,
            'cluster_profiles': self.cluster_profiles,
            'final_metrics': getattr(self, 'final_metrics', {}),
            'random_state': self.random_state
        }
        return FileManager.save_pickle(model_data, filepath)

    def load_model(self, filepath: str) -> bool:
        """Load previously trained model"""
        model_data = FileManager.load_pickle(filepath)
        if model_data:
            self.kmeans_model = model_data['kmeans_model']
            self.optimal_k = model_data['optimal_k']
            self.cluster_labels = model_data['cluster_labels']
            self.cluster_centers = model_data['cluster_centers']
            self.elbow_analysis = model_data.get('elbow_analysis', {})
            self.silhouette_analysis = model_data.get('silhouette_analysis', {})
            self.cluster_profiles = model_data.get('cluster_profiles', {})
            self.final_metrics = model_data.get('final_metrics', {})
            self.random_state = model_data.get('random_state', 42)
            return True
        return False

# Example usage
if __name__ == "__main__":
    # This would typically be run with actual data
    pass
