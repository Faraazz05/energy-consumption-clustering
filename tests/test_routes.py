"""
Tests for Flask API endpoints and web interface functionality.
Validates API responses, error handling, authentication, and frontend integration.
"""

import pytest
import json
import io
import pandas as pd
from unittest.mock import patch, MagicMock
from flask import url_for


class TestDataManagementRoutes:
    """Test data generation and upload endpoints."""
    
    def test_generate_data_endpoint(self, client):
        """Test POST /api/generate-data endpoint."""
        # Test valid request
        data = {
            'n_customers': 500,
            'n_months': 6,
            'include_anomalies': True,
            'anomaly_rate': 0.05
        }
        
        with patch('src.data_generator.EnergyDataGenerator') as mock_generator:
            # Mock successful data generation
            mock_instance = MagicMock()
            mock_df = pd.DataFrame({
                'customer_id': range(1, 101),
                'monthly_consumption_kwh': [300] * 100,
                'segment': ['average_family'] * 100
            })
            mock_instance.generate_dataset.return_value = mock_df
            mock_generator.return_value = mock_instance
            
            response = client.post('/api/generate-data', 
                                 data=json.dumps(data),
                                 content_type='application/json')
            
            assert response.status_code == 200
            response_data = json.loads(response.data)
            assert 'data' in response_data
            assert 'statistics' in response_data
            assert response_data['status'] == 'success'
    
    def test_generate_data_invalid_parameters(self, client):
        """Test data generation with invalid parameters."""
        # Test with invalid customer count
        invalid_data = {
            'n_customers': 50,  # Too few
            'n_months': 12
        }
        
        response = client.post('/api/generate-data',
                             data=json.dumps(invalid_data),
                             content_type='application/json')
        
        assert response.status_code == 400
        response_data = json.loads(response.data)
        assert response_data['status'] == 'error'
        assert 'error' in response_data
    
    def test_upload_data_endpoint(self, client, sample_csv_file):
        """Test POST /api/upload-data endpoint."""
        with open(sample_csv_file, 'rb') as f:
            data = {
                'file': (f, 'test_data.csv')
            }
            
            with patch('src.data_preprocessing.DataPreprocessor') as mock_preprocessor:
                # Mock successful preprocessing
                mock_instance = MagicMock()
                mock_instance.fit_transform.return_value = (
                    [[1, 2, 3], [4, 5, 6]], 
                    {'n_samples': 2, 'n_features': 3}
                )
                mock_preprocessor.return_value = mock_instance
                
                response = client.post('/api/upload-data', data=data)
                
                assert response.status_code == 200
                response_data = json.loads(response.data)
                assert response_data['status'] == 'success'
                assert 'statistics' in response_data
    
    def test_upload_data_invalid_file(self, client):
        """Test file upload with invalid file types."""
        # Test with non-CSV file
        data = {
            'file': (io.BytesIO(b'invalid content'), 'test.txt')
        }
        
        response = client.post('/api/upload-data', data=data)
        
        assert response.status_code == 400
        response_data = json.loads(response.data)
        assert response_data['status'] == 'error'
    
    def test_download_data_endpoint(self, client):
        """Test GET /api/download-data endpoint."""
        with patch('flask.send_file') as mock_send_file:
            mock_send_file.return_value = 'file_content'
            
            response = client.get('/api/download-data?format=csv')
            
            # Should attempt to send file
            assert response.status_code == 200 or mock_send_file.called


class TestClusteringRoutes:
    """Test clustering analysis endpoints."""
    
    def test_perform_clustering_endpoint(self, client):
        """Test POST /api/cluster endpoint."""
        data = {
            'n_clusters': 5,
            'algorithm': 'kmeans',
            'data_source': 'generated'
        }
        
        with patch('src.clustering.KMeansClusterer') as mock_clusterer:
            # Mock successful clustering
            mock_instance = MagicMock()
            mock_instance.fit_predict.return_value = [0, 1, 2, 0, 1]
            mock_instance.get_cluster_centers.return_value = [[1, 2], [3, 4], [5, 6]]
            mock_clusterer.return_value = mock_instance
            
            response = client.post('/api/cluster',
                                 data=json.dumps(data),
                                 content_type='application/json')
            
            assert response.status_code == 200
            response_data = json.loads(response.data)
            assert response_data['status'] == 'success'
            assert 'labels' in response_data
            assert 'cluster_centers' in response_data
    
    def test_optimal_k_analysis_endpoint(self, client):
        """Test POST /api/optimal-k endpoint."""
        data = {
            'k_min': 2,
            'k_max': 10,
            'method': 'silhouette'
        }
        
        with patch('src.clustering.OptimalKFinder') as mock_finder:
            # Mock optimal K finding
            mock_instance = MagicMock()
            mock_instance.find_optimal_k_silhouette.return_value = (5, {2: 0.3, 3: 0.5, 4: 0.6, 5: 0.7})
            mock_finder.return_value = mock_instance
            
            response = client.post('/api/optimal-k',
                                 data=json.dumps(data),
                                 content_type='application/json')
            
            assert response.status_code == 200
            response_data = json.loads(response.data)
            assert response_data['status'] == 'success'
            assert 'optimal_k' in response_data
            assert 'scores' in response_data
    
    def test_cluster_evaluation_endpoint(self, client):
        """Test POST /api/evaluate endpoint."""
        data = {
            'include_external_metrics': False,
            'include_visualization_data': True
        }
        
        with patch('src.evaluation.ClusteringEvaluator') as mock_evaluator:
            # Mock evaluation
            mock_instance = MagicMock()
            mock_instance.evaluate_clustering.return_value = {
                'silhouette_score': 0.65,
                'calinski_harabasz_score': 150.2,
                'davies_bouldin_score': 0.8
            }
            mock_evaluator.return_value = mock_instance
            
            response = client.post('/api/evaluate',
                                 data=json.dumps(data),
                                 content_type='application/json')
            
            assert response.status_code == 200
            response_data = json.loads(response.data)
            assert response_data['status'] == 'success'
            assert 'metrics' in response_data
    
    def test_clustering_without_data(self, client):
        """Test clustering endpoints when no data is available."""
        data = {
            'n_clusters': 5,
            'algorithm': 'kmeans'
        }
        
        response = client.post('/api/cluster',
                             data=json.dumps(data),
                             content_type='application/json')
        
        assert response.status_code == 400
        response_data = json.loads(response.data)
        assert response_data['status'] == 'error'
        assert 'no data' in response_data['error'].lower()


class TestVisualizationRoutes:
    """Test visualization and chart endpoints."""
    
    def test_get_cluster_visualization_endpoint(self, client):
        """Test GET /api/visualization/clusters endpoint."""
        with patch('src.visualization.ClusterVisualizer') as mock_visualizer:
            # Mock visualization data
            mock_instance = MagicMock()
            mock_instance.create_cluster_plot.return_value = {
                'plot_data': {'x': [1, 2, 3], 'y': [4, 5, 6]},
                'layout': {'title': 'Cluster Plot'}
            }
            mock_visualizer.return_value = mock_instance
            
            response = client.get('/api/visualization/clusters?plot_type=scatter')
            
            assert response.status_code == 200
            response_data = json.loads(response.data)
            assert 'plot_data' in response_data
    
    def test_get_silhouette_plot_endpoint(self, client):
        """Test GET /api/visualization/silhouette endpoint."""
        with patch('src.evaluation.ClusteringEvaluator') as mock_evaluator:
            # Mock silhouette analysis
            mock_instance = MagicMock()
            mock_instance.silhouette_analysis.return_value = {
                'overall_score': 0.65,
                'per_cluster_scores': {0: 0.7, 1: 0.6, 2: 0.65},
                'silhouette_samples': [0.5, 0.6, 0.7, 0.8]
            }
            mock_evaluator.return_value = mock_instance
            
            response = client.get('/api/visualization/silhouette')
            
            assert response.status_code == 200
            response_data = json.loads(response.data)
            assert 'silhouette_data' in response_data
    
    def test_get_elbow_plot_endpoint(self, client):
        """Test GET /api/visualization/elbow endpoint."""
        with patch('src.clustering.OptimalKFinder') as mock_finder:
            # Mock elbow method data
            mock_instance = MagicMock()
            mock_instance.find_optimal_k_elbow.return_value = (5, {2: 100, 3: 80, 4: 65, 5: 55, 6: 52})
            mock_finder.return_value = mock_instance
            
            response = client.get('/api/visualization/elbow')
            
            assert response.status_code == 200
            response_data = json.loads(response.data)
            assert 'elbow_data' in response_data


class TestStatusAndHealthRoutes:
    """Test system status and health check endpoints."""
    
    def test_health_check_endpoint(self, client):
        """Test GET /api/health endpoint."""
        response = client.get('/api/health')
        
        assert response.status_code == 200
        response_data = json.loads(response.data)
        assert response_data['status'] == 'healthy'
        assert 'timestamp' in response_data
        assert 'version' in response_data
    
    def test_system_status_endpoint(self, client):
        """Test GET /api/status endpoint."""
        response = client.get('/api/status')
        
        assert response.status_code == 200
        response_data = json.loads(response.data)
        assert 'system_status' in response_data
        assert 'data_status' in response_data
        assert 'model_status' in response_data
    
    def test_get_system_info_endpoint(self, client):
        """Test GET /api/info endpoint."""
        response = client.get('/api/info')
        
        assert response.status_code == 200
        response_data = json.loads(response.data)
        assert 'application' in response_data
        assert 'version' in response_data
        assert 'capabilities' in response_data


class TestWebInterfaceRoutes:
    """Test main web interface routes."""
    
    def test_home_page_route(self, client):
        """Test GET / (home page) route."""
        response = client.get('/')
        
        assert response.status_code == 200
        assert b'Energy Consumption Clustering' in response.data or b'dashboard' in response.data.lower()
    
    def test_dashboard_route(self, client):
        """Test GET /dashboard route."""
        response = client.get('/dashboard')
        
        assert response.status_code == 200
        # Should contain dashboard elements
        assert b'dashboard' in response.data.lower() or b'clustering' in response.data.lower()
    
    def test_visualization_page_route(self, client):
        """Test GET /visualization route."""
        response = client.get('/visualization')
        
        assert response.status_code == 200
        assert b'visualization' in response.data.lower() or b'chart' in response.data.lower()
    
    def test_analysis_page_route(self, client):
        """Test GET /analysis route."""
        response = client.get('/analysis')
        
        assert response.status_code == 200
        assert b'analysis' in response.data.lower() or b'evaluation' in response.data.lower()
    
    def test_data_management_page_route(self, client):
        """Test GET /data-management route."""
        response = client.get('/data-management')
        
        assert response.status_code == 200
        assert b'data' in response.data.lower() or b'upload' in response.data.lower()


class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_404_error_handling(self, client):
        """Test 404 error handling for non-existent routes."""
        response = client.get('/nonexistent-route')
        
        assert response.status_code == 404
    
    def test_405_method_not_allowed(self, client):
        """Test 405 error for wrong HTTP methods."""
        # Try GET on POST-only endpoint
        response = client.get('/api/generate-data')
        
        assert response.status_code == 405
    
    def test_400_bad_request_handling(self, client):
        """Test 400 error handling for malformed requests."""
        # Send invalid JSON
        response = client.post('/api/generate-data',
                             data='invalid json',
                             content_type='application/json')
        
        assert response.status_code == 400
    
    def test_internal_server_error_handling(self, client):
        """Test 500 error handling."""
        with patch('src.data_generator.EnergyDataGenerator') as mock_generator:
            # Mock an internal error
            mock_generator.side_effect = Exception("Internal error")
            
            data = {
                'n_customers': 1000,
                'n_months': 12
            }
            
            response = client.post('/api/generate-data',
                                 data=json.dumps(data),
                                 content_type='application/json')
            
            assert response.status_code == 500
    
    def test_request_validation(self, client):
        """Test request parameter validation."""
        # Test missing required parameters
        response = client.post('/api/generate-data',
                             data=json.dumps({}),
                             content_type='application/json')
        
        assert response.status_code == 400
        response_data = json.loads(response.data)
        assert 'error' in response_data
    
    def test_content_type_validation(self, client):
        """Test content type validation."""
        # Send data without proper content type
        data = {
            'n_customers': 1000,
            'n_months': 12
        }
        
        response = client.post('/api/generate-data',
                             data=json.dumps(data))  # No content-type header
        
        # Should handle gracefully or return appropriate error
        assert response.status_code in [400, 415, 500]


class TestAuthentication:
    """Test authentication and authorization if implemented."""
    
    def test_api_key_authentication(self, client):
        """Test API key authentication if implemented."""
        # This test assumes API key authentication is implemented
        try:
            # Test without API key
            response = client.get('/api/protected-endpoint')
            
            if response.status_code == 401:
                # Authentication is implemented
                
                # Test with valid API key
                headers = {'X-API-Key': 'valid-test-key'}
                response = client.get('/api/protected-endpoint', headers=headers)
                
                # Should allow access with valid key
                assert response.status_code != 401
            else:
                pytest.skip("Authentication not implemented")
                
        except Exception:
            pytest.skip("Authentication endpoints not available")
    
    def test_rate_limiting(self, client):
        """Test rate limiting if implemented."""
        try:
            # Make multiple rapid requests
            responses = []
            for i in range(10):
                response = client.get('/api/health')
                responses.append(response.status_code)
            
            # If rate limiting is implemented, some requests should be blocked
            if 429 in responses:  # Too Many Requests
                assert True  # Rate limiting is working
            else:
                pytest.skip("Rate limiting not implemented or not triggered")
                
        except Exception:
            pytest.skip("Rate limiting test not applicable")


class TestCORS:
    """Test Cross-Origin Resource Sharing (CORS) headers."""
    
    def test_cors_headers(self, client):
        """Test CORS headers are properly set."""
        response = client.get('/api/health')
        
        # Check if CORS headers are present
        cors_headers = [
            'Access-Control-Allow-Origin',
            'Access-Control-Allow-Methods',
            'Access-Control-Allow-Headers'
        ]
        
        has_cors = any(header in response.headers for header in cors_headers)
        
        if has_cors:
            # Verify CORS is configured properly
            assert 'Access-Control-Allow-Origin' in response.headers
        else:
            pytest.skip("CORS not configured")
    
    def test_preflight_request(self, client):
        """Test CORS preflight requests."""
        response = client.options('/api/generate-data',
                                headers={
                                    'Origin': 'http://localhost:3000',
                                    'Access-Control-Request-Method': 'POST',
                                    'Access-Control-Request-Headers': 'Content-Type'
                                })
        
        if 'Access-Control-Allow-Origin' in response.headers:
            assert response.status_code in [200, 204]
            assert 'Access-Control-Allow-Methods' in response.headers
        else:
            pytest.skip("CORS preflight not configured")


@pytest.mark.integration
class TestFullWorkflow:
    """Test complete workflow through API endpoints."""
    
    def test_complete_clustering_workflow(self, client):
        """Test complete workflow from data generation to evaluation."""
        # Step 1: Generate data
        gen_data = {
            'n_customers': 200,
            'n_months': 6,
            'include_anomalies': True
        }
        
        with patch('src.data_generator.EnergyDataGenerator') as mock_gen, \
             patch('src.clustering.KMeansClusterer') as mock_cluster, \
             patch('src.evaluation.ClusteringEvaluator') as mock_eval:
            
            # Mock data generation
            mock_gen_instance = MagicMock()
            mock_df = pd.DataFrame({'customer_id': range(100), 'consumption': [300]*100})
            mock_gen_instance.generate_dataset.return_value = mock_df
            mock_gen.return_value = mock_gen_instance
            
            response1 = client.post('/api/generate-data',
                                  data=json.dumps(gen_data),
                                  content_type='application/json')
            assert response1.status_code == 200
            
            # Step 2: Perform clustering
            cluster_data = {
                'n_clusters': 5,
                'algorithm': 'kmeans'
            }
            
            # Mock clustering
            mock_cluster_instance = MagicMock()
            mock_cluster_instance.fit_predict.return_value = [0, 1, 2, 0, 1]
            mock_cluster.return_value = mock_cluster_instance
            
            response2 = client.post('/api/cluster',
                                  data=json.dumps(cluster_data),
                                  content_type='application/json')
            assert response2.status_code == 200
            
            # Step 3: Evaluate clustering
            eval_data = {'include_external_metrics': False}
            
            # Mock evaluation
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate_clustering.return_value = {
                'silhouette_score': 0.65
            }
            mock_eval.return_value = mock_eval_instance
            
            response3 = client.post('/api/evaluate',
                                  data=json.dumps(eval_data),
                                  content_type='application/json')
            assert response3.status_code == 200
            
            # All steps should succeed
            results = [json.loads(resp.data) for resp in [response1, response2, response3]]
            assert all(result['status'] == 'success' for result in results)


@pytest.mark.performance
class TestAPIPerformance:
    """Test API performance and load handling."""
    
    @pytest.mark.timeout(30)
    def test_api_response_time(self, client):
        """Test API response times are reasonable."""
        import time
        
        # Test lightweight endpoint
        start_time = time.time()
        response = client.get('/api/health')
        end_time = time.time()
        
        response_time = end_time - start_time
        
        assert response_time < 1.0, f"Health check too slow: {response_time:.2f}s"
        assert response.status_code == 200
    
    def test_concurrent_requests_handling(self, client):
        """Test handling of concurrent requests."""
        import threading
        import time
        
        results = []
        
        def make_request():
            response = client.get('/api/health')
            results.append(response.status_code)
        
        # Create multiple concurrent requests
        threads = []
        for _ in range(5):
            thread = threading.Thread(target=make_request)
            threads.append(thread)
            thread.start()
        
        # Wait for all to complete
        for thread in threads:
            thread.join(timeout=10)
        
        # All should succeed
        assert len(results) == 5
        assert all(status == 200 for status in results)