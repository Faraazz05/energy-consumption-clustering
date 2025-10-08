"""
Visualization Utilities for Energy Consumption Clustering
Advanced plotting functions using Plotly, Matplotlib, and Seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from typing import Dict, List, Tuple, Optional, Any
import logging
from src.utils import Logger

# Set plotting style
plt.style.use('dark_background')
sns.set_palette("husl")

class ClusterVisualizer:
    """
    Advanced visualization toolkit for clustering analysis
    Supports both interactive (Plotly) and static (Matplotlib/Seaborn) plots
    """

    def __init__(self, dark_theme: bool = True):
        """
        Initialize visualizer

        Args:
            dark_theme: Use dark theme for plots
        """
        self.dark_theme = dark_theme
        self.logger = Logger.setup_logger(__name__)

        # Color palettes
        self.color_palette = [
            '#64ffda', '#ff6b6b', '#4ecdc4', '#45b7d1', 
            '#f9ca24', '#f0932b', '#eb4d4b', '#6c5ce7',
            '#a29bfe', '#fd79a8', '#00b894', '#00cec9'
        ]

        # Dark theme settings for Plotly
        self.plotly_theme = 'plotly_dark' if dark_theme else 'plotly_white'

        # Configure matplotlib for dark theme
        if dark_theme:
            plt.style.use('dark_background')
            self.bg_color = '#0a192f'
            self.text_color = '#ffffff'
        else:
            plt.style.use('default')
            self.bg_color = '#ffffff'
            self.text_color = '#000000'

    def create_cluster_scatter_3d(self, 
                                X: np.ndarray, 
                                labels: np.ndarray,
                                feature_names: List[str] = None,
                                title: str = "3D Cluster Visualization") -> go.Figure:
        """
        Create 3D scatter plot of clusters using PCA

        Args:
            X: Feature matrix
            labels: Cluster labels
            feature_names: Names of features
            title: Plot title

        Returns:
            Plotly figure object
        """
        self.logger.info("Creating 3D cluster scatter plot")

        # Apply PCA for 3D visualization
        pca = PCA(n_components=3, random_state=42)
        X_pca = pca.fit_transform(X)

        # Create DataFrame for easier handling
        df_viz = pd.DataFrame({
            'PC1': X_pca[:, 0],
            'PC2': X_pca[:, 1],
            'PC3': X_pca[:, 2],
            'Cluster': labels
        })

        # Create 3D scatter plot
        fig = px.scatter_3d(
            df_viz, 
            x='PC1', 
            y='PC2', 
            z='PC3',
            color='Cluster',
            color_discrete_sequence=self.color_palette,
            title=title,
            template=self.plotly_theme,
            hover_data={'Cluster': True}
        )

        # Update layout
        fig.update_layout(
            scene=dict(
                xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
                yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)',
                zaxis_title=f'PC3 ({pca.explained_variance_ratio_[2]:.1%} variance)',
                bgcolor='rgba(0,0,0,0)' if self.dark_theme else 'rgba(255,255,255,0)'
            ),
            font=dict(size=12),
            margin=dict(l=0, r=0, b=0, t=40)
        )

        return fig

    def create_cluster_scatter_2d(self, 
                                X: np.ndarray, 
                                labels: np.ndarray,
                                method: str = 'pca',
                                title: str = "2D Cluster Visualization") -> go.Figure:
        """
        Create 2D scatter plot of clusters

        Args:
            X: Feature matrix
            labels: Cluster labels
            method: Dimensionality reduction method ('pca' or 'tsne')
            title: Plot title

        Returns:
            Plotly figure object
        """
        self.logger.info(f"Creating 2D cluster scatter plot using {method}")

        # Apply dimensionality reduction
        if method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X)-1))
            X_reduced = reducer.fit_transform(X)
            x_label, y_label = 't-SNE 1', 't-SNE 2'
        else:  # PCA
            reducer = PCA(n_components=2, random_state=42)
            X_reduced = reducer.fit_transform(X)
            x_label = f'PC1 ({reducer.explained_variance_ratio_[0]:.1%})'
            y_label = f'PC2 ({reducer.explained_variance_ratio_[1]:.1%})'

        # Create DataFrame
        df_viz = pd.DataFrame({
            'x': X_reduced[:, 0],
            'y': X_reduced[:, 1],
            'Cluster': labels
        })

        # Create scatter plot
        fig = px.scatter(
            df_viz,
            x='x',
            y='y',
            color='Cluster',
            color_discrete_sequence=self.color_palette,
            title=title,
            template=self.plotly_theme,
            labels={'x': x_label, 'y': y_label}
        )

        # Update layout
        fig.update_layout(
            xaxis_title=x_label,
            yaxis_title=y_label,
            font=dict(size=12),
            showlegend=True
        )

        return fig

    def create_elbow_plot(self, 
                         k_values: List[int], 
                         inertias: List[float],
                         optimal_k: Optional[int] = None,
                         title: str = "Elbow Method for Optimal K") -> go.Figure:
        """
        Create elbow plot for K selection

        Args:
            k_values: List of K values tested
            inertias: Corresponding inertia values
            optimal_k: Optimal K value to highlight
            title: Plot title

        Returns:
            Plotly figure object
        """
        fig = go.Figure()

        # Add elbow curve
        fig.add_trace(go.Scatter(
            x=k_values,
            y=inertias,
            mode='lines+markers',
            name='WCSS',
            line=dict(color='#64ffda', width=3),
            marker=dict(size=8, color='#64ffda')
        ))

        # Highlight optimal K if provided
        if optimal_k and optimal_k in k_values:
            optimal_idx = k_values.index(optimal_k)
            fig.add_trace(go.Scatter(
                x=[optimal_k],
                y=[inertias[optimal_idx]],
                mode='markers',
                name=f'Optimal K = {optimal_k}',
                marker=dict(size=15, color='#ff6b6b', symbol='star')
            ))

        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title='Number of Clusters (K)',
            yaxis_title='Within-Cluster Sum of Squares (WCSS)',
            template=self.plotly_theme,
            font=dict(size=12),
            showlegend=True
        )

        return fig

    def create_silhouette_plot(self, 
                             k_values: List[int], 
                             silhouette_scores: List[float],
                             optimal_k: Optional[int] = None,
                             title: str = "Silhouette Analysis") -> go.Figure:
        """
        Create silhouette analysis plot

        Args:
            k_values: List of K values tested
            silhouette_scores: Corresponding silhouette scores
            optimal_k: Optimal K value to highlight
            title: Plot title

        Returns:
            Plotly figure object
        """
        fig = go.Figure()

        # Add silhouette scores
        fig.add_trace(go.Scatter(
            x=k_values,
            y=silhouette_scores,
            mode='lines+markers',
            name='Silhouette Score',
            line=dict(color='#4ecdc4', width=3),
            marker=dict(size=8, color='#4ecdc4')
        ))

        # Highlight optimal K if provided
        if optimal_k and optimal_k in k_values:
            optimal_idx = k_values.index(optimal_k)
            fig.add_trace(go.Scatter(
                x=[optimal_k],
                y=[silhouette_scores[optimal_idx]],
                mode='markers',
                name=f'Optimal K = {optimal_k}',
                marker=dict(size=15, color='#ff6b6b', symbol='star')
            ))

        # Add quality reference lines
        fig.add_hline(y=0.5, line_dash="dash", line_color="yellow", 
                     annotation_text="Good threshold (0.5)")
        fig.add_hline(y=0.7, line_dash="dash", line_color="green", 
                     annotation_text="Excellent threshold (0.7)")

        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title='Number of Clusters (K)',
            yaxis_title='Average Silhouette Score',
            template=self.plotly_theme,
            font=dict(size=12),
            showlegend=True,
            yaxis=dict(range=[0, 1])
        )

        return fig

    def create_cluster_profiles_radar(self, 
                                    cluster_profiles: Dict[int, Dict],
                                    feature_names: List[str],
                                    max_clusters_per_plot: int = 6) -> List[go.Figure]:
        """
        Create radar charts for cluster profiles

        Args:
            cluster_profiles: Dictionary of cluster profiles
            feature_names: Names of features to display
            max_clusters_per_plot: Maximum clusters per radar chart

        Returns:
            List of Plotly figure objects
        """
        self.logger.info("Creating cluster profile radar charts")

        figures = []
        cluster_ids = list(cluster_profiles.keys())

        # Create multiple plots if too many clusters
        for i in range(0, len(cluster_ids), max_clusters_per_plot):
            batch_clusters = cluster_ids[i:i + max_clusters_per_plot]

            fig = go.Figure()

            for j, cluster_id in enumerate(batch_clusters):
                profile = cluster_profiles[cluster_id]

                # Extract feature values (normalized)
                feature_values = []
                for feature in feature_names:
                    if feature in profile.get('feature_stats', {}):
                        # Normalize to 0-1 scale for radar chart
                        value = profile['feature_stats'][feature]['mean']
                        feature_values.append(value)
                    else:
                        feature_values.append(0)

                # Add radar trace
                fig.add_trace(go.Scatterpolar(
                    r=feature_values,
                    theta=feature_names,
                    fill='toself',
                    name=f'Cluster {cluster_id} ({profile.get("size", 0)} customers)',
                    line_color=self.color_palette[j % len(self.color_palette)]
                ))

            # Update layout
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[min(0, min([min(profile['feature_stats'][f]['mean'] 
                                              for f in feature_names 
                                              if f in profile.get('feature_stats', {})) 
                                          for profile in cluster_profiles.values()])),
                               max([max(profile['feature_stats'][f]['mean'] 
                                       for f in feature_names 
                                       if f in profile.get('feature_stats', {})) 
                                   for profile in cluster_profiles.values()])]
                    )
                ),
                showlegend=True,
                title=f"Cluster Profiles - Batch {i//max_clusters_per_plot + 1}",
                template=self.plotly_theme,
                font=dict(size=10)
            )

            figures.append(fig)

        return figures

    def create_consumption_heatmap(self, 
                                 df: pd.DataFrame,
                                 cluster_col: str = 'cluster',
                                 consumption_col: str = 'monthly_consumption_kwh',
                                 time_col: str = 'month',
                                 title: str = "Consumption Patterns Heatmap") -> go.Figure:
        """
        Create heatmap of consumption patterns

        Args:
            df: DataFrame with consumption data
            cluster_col: Column name for cluster labels
            consumption_col: Column name for consumption values
            time_col: Column name for time dimension
            title: Plot title

        Returns:
            Plotly figure object
        """
        # Create pivot table
        pivot_data = df.pivot_table(
            values=consumption_col,
            index=cluster_col,
            columns=time_col,
            aggfunc='mean'
        )

        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns,
            y=[f'Cluster {i}' for i in pivot_data.index],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Avg Consumption (kWh)")
        ))

        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title='Month',
            yaxis_title='Cluster',
            template=self.plotly_theme,
            font=dict(size=12)
        )

        return fig

    def create_cluster_size_distribution(self, 
                                       cluster_labels: np.ndarray,
                                       title: str = "Cluster Size Distribution") -> go.Figure:
        """
        Create pie chart of cluster size distribution

        Args:
            cluster_labels: Array of cluster labels
            title: Plot title

        Returns:
            Plotly figure object
        """
        # Count cluster sizes
        unique_labels, counts = np.unique(cluster_labels, return_counts=True)

        # Create pie chart
        fig = go.Figure(data=[go.Pie(
            labels=[f'Cluster {label}' for label in unique_labels],
            values=counts,
            hole=0.3,
            marker_colors=self.color_palette[:len(unique_labels)]
        )])

        # Update layout
        fig.update_layout(
            title=title,
            annotations=[dict(text='Clusters', x=0.5, y=0.5, font_size=20, showarrow=False)],
            template=self.plotly_theme,
            font=dict(size=12)
        )

        return fig

    def create_feature_importance_plot(self, 
                                     feature_names: List[str],
                                     importance_scores: List[float],
                                     title: str = "Feature Importance for Clustering") -> go.Figure:
        """
        Create horizontal bar chart of feature importance

        Args:
            feature_names: Names of features
            importance_scores: Importance scores
            title: Plot title

        Returns:
            Plotly figure object
        """
        # Sort by importance
        sorted_indices = np.argsort(importance_scores)
        sorted_features = [feature_names[i] for i in sorted_indices]
        sorted_scores = [importance_scores[i] for i in sorted_indices]

        fig = go.Figure(go.Bar(
            x=sorted_scores,
            y=sorted_features,
            orientation='h',
            marker_color='#64ffda'
        ))

        fig.update_layout(
            title=title,
            xaxis_title='Importance Score',
            yaxis_title='Features',
            template=self.plotly_theme,
            font=dict(size=12),
            margin=dict(l=150)  # More space for feature names
        )

        return fig

    def create_metrics_dashboard(self, 
                               metrics: Dict[str, float],
                               title: str = "Clustering Metrics Dashboard") -> go.Figure:
        """
        Create dashboard of clustering metrics

        Args:
            metrics: Dictionary of metric names and values
            title: Dashboard title

        Returns:
            Plotly figure object with subplots
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=list(metrics.keys())[:4],
            specs=[[{"type": "indicator"}, {"type": "indicator"}],
                   [{"type": "indicator"}, {"type": "indicator"}]]
        )

        metric_items = list(metrics.items())[:4]  # Take first 4 metrics
        positions = [(1, 1), (1, 2), (2, 1), (2, 2)]

        for i, ((metric_name, value), (row, col)) in enumerate(zip(metric_items, positions)):
            # Determine gauge color based on metric type
            if 'silhouette' in metric_name.lower():
                color = "green" if value > 0.5 else "orange" if value > 0.25 else "red"
                range_max = 1.0
            elif 'davies_bouldin' in metric_name.lower():
                color = "green" if value < 1.0 else "orange" if value < 2.0 else "red"
                range_max = 3.0
            else:
                color = "blue"
                range_max = max(value * 1.5, 1)

            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=value,
                    title={'text': metric_name},
                    gauge=dict(
                        axis=dict(range=[None, range_max]),
                        bar=dict(color=color),
                        steps=[
                            dict(range=[0, range_max/3], color="lightgray"),
                            dict(range=[range_max/3, 2*range_max/3], color="gray")
                        ],
                        threshold=dict(line=dict(color="red", width=4), thickness=0.75, value=range_max*0.9)
                    )
                ),
                row=row, col=col
            )

        fig.update_layout(
            title=title,
            template=self.plotly_theme,
            font=dict(size=10),
            height=600
        )

        return fig

    def save_figure(self, fig: go.Figure, filename: str, format: str = 'html') -> bool:
        """
        Save Plotly figure to file

        Args:
            fig: Plotly figure object
            filename: Output filename
            format: Output format ('html', 'png', 'svg', 'pdf')

        Returns:
            Success status
        """
        try:
            if format.lower() == 'html':
                fig.write_html(filename)
            elif format.lower() == 'png':
                fig.write_image(filename, format='png')
            elif format.lower() == 'svg':
                fig.write_image(filename, format='svg')
            elif format.lower() == 'pdf':
                fig.write_image(filename, format='pdf')
            else:
                self.logger.warning(f"Unsupported format: {format}")
                return False

            self.logger.info(f"Figure saved as {filename}")
            return True
        except Exception as e:
            self.logger.error(f"Error saving figure: {e}")
            return False

# Example usage
if __name__ == "__main__":
    # This would typically be run with actual data
    pass
