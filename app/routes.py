"""
Flask Routes and API Endpoints
Handles all web routes and RESTful API endpoints
"""

from flask import Blueprint, render_template, request, jsonify, send_file, current_app
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
import io
import zipfile
from typing import Dict, Any, Optional

# Import our modules
from src.data_generator import EnergyDataGenerator
from src.data_preprocessing import DataPreprocessor
from src.clustering import EnergyClusteringEngine
from src.evaluation import ClusterEvaluator
from src.visualization import ClusterVisualizer
from src.report_generator import ReportGenerator
from src.utils import Logger, FileManager, DateTimeHelper
from src.config import Config

# Create Blueprint
main_bp = Blueprint('main', __name__)

# Initialize global objects
logger = Logger.setup_logger(__name__)
data_generator = EnergyDataGenerator()
preprocessor = DataPreprocessor()
clustering_engine = EnergyClusteringEngine()
evaluator = ClusterEvaluator()
visualizer = ClusterVisualizer(dark_theme=True)
report_generator = ReportGenerator()

# Global variables to store current analysis state
current_data = None
current_features = None
current_labels = None
current_analysis_results = {}

@main_bp.route('/')
def index():
    """Landing page"""
    return render_template('index.html')

@main_bp.route('/dashboard')
def dashboard():
    """Main dashboard page"""
    return render_template('dashboard.html')

@main_bp.route('/visualizations')
def visualizations():
    """Dedicated visualizations page"""
    return render_template('visualization.html')

@main_bp.route('/analysis')
def analysis():
    """Analysis and reports page"""
    return render_template('analysis.html')

@main_bp.route('/data-management')
def data_management():
    """Data management page"""
    return render_template('data_management.html')

# API Routes
@main_bp.route('/api/generate-data', methods=['POST'])
def generate_data():
    """Generate synthetic energy consumption data"""
    global current_data, current_analysis_results

    try:
        # Get parameters from request
        data = request.get_json()
        n_customers = data.get('n_customers', 10000)
        n_months = data.get('n_months', 12)
        include_anomalies = data.get('include_anomalies', True)
        anomaly_rate = data.get('anomaly_rate', 0.05)

        logger.info(f"Generating data for {n_customers} customers")

        # Validate parameters
        if n_customers < 100 or n_customers > 100000:
            return jsonify({'error': 'Number of customers must be between 100 and 100,000'}), 400

        # Generate data
        current_data = data_generator.generate_dataset(
            n_customers=n_customers,
            n_months=n_months,
            include_anomalies=include_anomalies,
            anomaly_rate=anomaly_rate
        )

        # Save to file
        timestamp = DateTimeHelper.get_timestamp()
        data_path = Config.RAW_DATA_PATH / f'energy_data_{timestamp}.csv'
        FileManager.save_csv(current_data, data_path)

        # Basic statistics
        stats = {
            'total_records': len(current_data),
            'unique_customers': current_data['customer_id'].nunique(),
            'date_range': {
                'start': current_data['date'].min().strftime('%Y-%m-%d'),
                'end': current_data['date'].max().strftime('%Y-%m-%d')
            },
            'avg_consumption': float(current_data['monthly_consumption_kwh'].mean()),
            'consumption_range': {
                'min': float(current_data['monthly_consumption_kwh'].min()),
                'max': float(current_data['monthly_consumption_kwh'].max())
            },
            'segments_distribution': current_data['segment'].value_counts().to_dict()
        }

        # Reset analysis results
        current_analysis_results = {}

        logger.info(f"Data generation completed: {len(current_data)} records")

        return jsonify({
            'status': 'success',
            'message': 'Data generated successfully',
            'data_path': str(data_path),
            'statistics': stats
        })

    except Exception as e:
        logger.error(f"Error generating data: {e}")
        return jsonify({'error': f'Data generation failed: {str(e)}'}), 500

@main_bp.route('/api/upload-data', methods=['POST'])
def upload_data():
    """Upload CSV data file"""
    global current_data

    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are supported'}), 400

        # Read CSV file
        current_data = pd.read_csv(file)

        # Basic validation
        required_columns = ['customer_id', 'monthly_consumption_kwh']
        missing_columns = [col for col in required_columns if col not in current_data.columns]

        if missing_columns:
            return jsonify({
                'error': f'Missing required columns: {missing_columns}'
            }), 400

        # Save uploaded file
        timestamp = DateTimeHelper.get_timestamp()
        data_path = Config.RAW_DATA_PATH / f'uploaded_data_{timestamp}.csv'
        FileManager.save_csv(current_data, data_path)

        # Basic statistics
        stats = {
            'total_records': len(current_data),
            'columns': list(current_data.columns),
            'data_types': current_data.dtypes.to_dict(),
            'missing_values': current_data.isnull().sum().to_dict()
        }

        logger.info(f"Data uploaded successfully: {len(current_data)} records")

        return jsonify({
            'status': 'success',
            'message': 'Data uploaded successfully',
            'statistics': stats
        })

    except Exception as e:
        logger.error(f"Error uploading data: {e}")
        return jsonify({'error': f'Data upload failed: {str(e)}'}), 500

@main_bp.route('/api/preprocess-data', methods=['POST'])
def preprocess_data():
    """Preprocess data for clustering"""
    global current_data, current_features, current_analysis_results

    try:
        if current_data is None:
            return jsonify({'error': 'No data available. Generate or upload data first.'}), 400

        # Get preprocessing parameters
        data = request.get_json() or {}
        scaling_method = data.get('scaling_method', 'standard')

        logger.info("Starting data preprocessing")

        # Initialize preprocessor
        preprocessor_instance = DataPreprocessor(scaling_method=scaling_method)

        # Fit and transform data
        current_features, preprocessing_info = preprocessor_instance.fit_transform(current_data)

        # Save preprocessor
        preprocessor_path = Config.MODEL_DIR / 'preprocessor.pkl'
        preprocessor_instance.save_preprocessor(preprocessor_path)

        # Store preprocessing info
        current_analysis_results['preprocessing_info'] = preprocessing_info

        logger.info(f"Preprocessing completed. Shape: {current_features.shape}")

        return jsonify({
            'status': 'success',
            'message': 'Data preprocessing completed',
            'preprocessing_info': preprocessing_info
        })

    except Exception as e:
        logger.error(f"Error preprocessing data: {e}")
        return jsonify({'error': f'Data preprocessing failed: {str(e)}'}), 500

@main_bp.route('/api/train-model', methods=['POST'])
def train_model():
    """Train K-means clustering model"""
    global current_features, current_labels, current_analysis_results

    try:
        if current_features is None:
            return jsonify({'error': 'No preprocessed data available. Preprocess data first.'}), 400

        # Get training parameters
        data = request.get_json() or {}
        method = data.get('method', 'combined')  # elbow, silhouette, or combined
        manual_k = data.get('k')  # Manual K selection

        logger.info("Starting model training")

        # Find optimal K or use manual K
        if manual_k:
            optimal_k = int(manual_k)
            logger.info(f"Using manual K = {optimal_k}")
        else:
            optimal_k = clustering_engine.find_optimal_k(current_features, method=method)

        # Train model
        current_labels = clustering_engine.fit_predict(current_features, k=optimal_k)

        # Save model
        model_path = Config.KMEANS_MODEL_PATH
        clustering_engine.save_model(model_path)

        # Get clustering summary
        clustering_summary = clustering_engine.get_cluster_summary()
        current_analysis_results['clustering_summary'] = clustering_summary

        # Store elbow and silhouette analysis
        current_analysis_results['elbow_analysis'] = clustering_engine.elbow_analysis
        current_analysis_results['silhouette_analysis'] = clustering_engine.silhouette_analysis

        logger.info(f"Model training completed. Optimal K: {optimal_k}")

        return jsonify({
            'status': 'success',
            'message': 'Model training completed',
            'optimal_k': optimal_k,
            'clustering_summary': clustering_summary
        })

    except Exception as e:
        logger.error(f"Error training model: {e}")
        return jsonify({'error': f'Model training failed: {str(e)}'}), 500

@main_bp.route('/api/evaluate-model', methods=['POST'])
def evaluate_model():
    """Evaluate clustering model performance"""
    global current_features, current_labels, current_analysis_results

    try:
        if current_features is None or current_labels is None:
            return jsonify({'error': 'No trained model available. Train model first.'}), 400

        logger.info("Starting model evaluation")

        # Comprehensive evaluation
        evaluation_results = evaluator.comprehensive_evaluation(current_features, current_labels)
        current_analysis_results['evaluation_results'] = evaluation_results

        # Generate cluster profiles
        feature_names = preprocessor.get_feature_names()
        cluster_profiles = clustering_engine.generate_cluster_profiles(
            current_features, feature_names, current_data
        )
        current_analysis_results['cluster_profiles'] = cluster_profiles

        logger.info("Model evaluation completed")

        return jsonify({
            'status': 'success',
            'message': 'Model evaluation completed',
            'evaluation_results': evaluation_results,
            'cluster_profiles': cluster_profiles
        })

    except Exception as e:
        logger.error(f"Error evaluating model: {e}")
        return jsonify({'error': f'Model evaluation failed: {str(e)}'}), 500

@main_bp.route('/api/get-visualizations', methods=['GET'])
def get_visualizations():
    """Get visualization data and configurations"""
    global current_features, current_labels, current_analysis_results

    try:
        if current_features is None or current_labels is None:
            return jsonify({'error': 'No clustering results available'}), 400

        visualizations = {}

        # 3D Cluster Scatter Plot
        fig_3d = visualizer.create_cluster_scatter_3d(current_features, current_labels)
        visualizations['cluster_3d'] = fig_3d.to_json()

        # 2D Cluster Scatter Plot
        fig_2d = visualizer.create_cluster_scatter_2d(current_features, current_labels)
        visualizations['cluster_2d'] = fig_2d.to_json()

        # Elbow Plot
        if 'elbow_analysis' in current_analysis_results:
            elbow_data = current_analysis_results['elbow_analysis']
            fig_elbow = visualizer.create_elbow_plot(
                elbow_data['k_values'],
                elbow_data['inertias'],
                elbow_data['elbow_k']
            )
            visualizations['elbow_plot'] = fig_elbow.to_json()

        # Silhouette Plot
        if 'silhouette_analysis' in current_analysis_results:
            sil_data = current_analysis_results['silhouette_analysis']
            fig_sil = visualizer.create_silhouette_plot(
                sil_data['k_values'],
                sil_data['silhouette_scores'],
                sil_data['best_silhouette_k']
            )
            visualizations['silhouette_plot'] = fig_sil.to_json()

        # Cluster Size Distribution
        fig_size = visualizer.create_cluster_size_distribution(current_labels)
        visualizations['cluster_sizes'] = fig_size.to_json()

        # Metrics Dashboard
        if 'evaluation_results' in current_analysis_results:
            metrics = current_analysis_results['evaluation_results']['internal_metrics']
            fig_metrics = visualizer.create_metrics_dashboard(metrics)
            visualizations['metrics_dashboard'] = fig_metrics.to_json()

        return jsonify({
            'status': 'success',
            'visualizations': visualizations
        })

    except Exception as e:
        logger.error(f"Error generating visualizations: {e}")
        return jsonify({'error': f'Visualization generation failed: {str(e)}'}), 500

@main_bp.route('/api/get-analysis-summary', methods=['GET'])
def get_analysis_summary():
    """Get complete analysis summary"""
    global current_analysis_results

    try:
        if not current_analysis_results:
            return jsonify({'error': 'No analysis results available'}), 400

        return jsonify({
            'status': 'success',
            'analysis_results': current_analysis_results
        })

    except Exception as e:
        logger.error(f"Error getting analysis summary: {e}")
        return jsonify({'error': f'Failed to get analysis summary: {str(e)}'}), 500

@main_bp.route('/api/export-report', methods=['POST'])
def export_report():
    """Export analysis report in various formats"""
    global current_analysis_results

    try:
        if not current_analysis_results:
            return jsonify({'error': 'No analysis results available for export'}), 400

        # Get export parameters
        data = request.get_json() or {}
        report_format = data.get('format', 'pdf').lower()
        include_charts = data.get('include_charts', True)

        timestamp = DateTimeHelper.get_timestamp()

        if report_format == 'pdf':
            # Generate PDF report
            filename = f'clustering_report_{timestamp}.pdf'
            output_path = Config.REPORT_DIR / filename

            success = report_generator.generate_pdf_report(
                current_analysis_results, output_path, include_charts
            )

            if success:
                return send_file(output_path, as_attachment=True, download_name=filename)
            else:
                return jsonify({'error': 'PDF report generation failed'}), 500

        elif report_format == 'excel':
            # Generate Excel report
            filename = f'clustering_report_{timestamp}.xlsx'
            output_path = Config.REPORT_DIR / filename

            success = report_generator.generate_excel_report(
                current_analysis_results, output_path
            )

            if success:
                return send_file(output_path, as_attachment=True, download_name=filename)
            else:
                return jsonify({'error': 'Excel report generation failed'}), 500

        elif report_format == 'json':
            # Export as JSON
            filename = f'clustering_results_{timestamp}.json'
            output_path = Config.REPORT_DIR / filename

            success = FileManager.save_json(current_analysis_results, output_path)

            if success:
                return send_file(output_path, as_attachment=True, download_name=filename)
            else:
                return jsonify({'error': 'JSON export failed'}), 500

        else:
            return jsonify({'error': f'Unsupported format: {report_format}'}), 400

    except Exception as e:
        logger.error(f"Error exporting report: {e}")
        return jsonify({'error': f'Report export failed: {str(e)}'}), 500

@main_bp.route('/api/download-data', methods=['GET'])
def download_data():
    """Download processed data"""
    global current_data

    try:
        if current_data is None:
            return jsonify({'error': 'No data available for download'}), 400

        # Create CSV file in memory
        output = io.StringIO()
        current_data.to_csv(output, index=False)
        output.seek(0)

        # Create file-like object
        mem_file = io.BytesIO()
        mem_file.write(output.getvalue().encode('utf-8'))
        mem_file.seek(0)

        timestamp = DateTimeHelper.get_timestamp()
        filename = f'energy_consumption_data_{timestamp}.csv'

        return send_file(
            mem_file,
            mimetype='text/csv',
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        logger.error(f"Error downloading data: {e}")
        return jsonify({'error': f'Data download failed: {str(e)}'}), 500

@main_bp.route('/api/health', methods=['GET'])
def health_check():
    """API health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0',
        'data_loaded': current_data is not None,
        'model_trained': current_labels is not None
    })

# Error handler for blueprint
@main_bp.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@main_bp.errorhandler(500)
def internal_error(error):
    logger.error(f'Internal error: {error}')
    return jsonify({'error': 'Internal server error'}), 500
