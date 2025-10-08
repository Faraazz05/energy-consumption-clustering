/**
 * Dashboard-specific JavaScript functionality
 */

// Dashboard state management
class DashboardState {
    constructor() {
        this.data = null;
        this.model = null;
        this.visualizations = null;
        this.analysisResults = null;
    }

    updateData(data) {
        this.data = data;
        this.notifyChange('data');
    }

    updateModel(model) {
        this.model = model;
        this.notifyChange('model');
    }

    updateVisualizations(viz) {
        this.visualizations = viz;
        this.notifyChange('visualizations');
    }

    updateAnalysis(analysis) {
        this.analysisResults = analysis;
        this.notifyChange('analysis');
    }

    notifyChange(type) {
        const event = new CustomEvent('dashboardStateChange', {
            detail: { type, state: this }
        });
        document.dispatchEvent(event);
    }
}

// Global dashboard state
const dashboardState = new DashboardState();

// Dashboard functions
async function generateData() {
    const customersCount = parseInt(document.getElementById('customersRange').value);
    const includeAnomalies = document.getElementById('includeAnomalies').checked;

    try {
        LoadingManager.show('Generating synthetic data...');
        updateDataStatus('loading', 'Generating...');

        const response = await API.post('/generate-data', {
            n_customers: customersCount,
            n_months: 12,
            include_anomalies: includeAnomalies,
            anomaly_rate: 0.05
        });

        dashboardState.updateData(response);
        updateDataStatus('success', 'Data Generated');
        updateMetrics(response.statistics);

        // Enable train button
        document.getElementById('trainBtn').disabled = false;

        ToastManager.success(`Generated data for ${Utils.formatNumber(customersCount)} customers`);

    } catch (error) {
        updateDataStatus('error', 'Generation Failed');
        ToastManager.error(`Data generation failed: ${error.message}`);
    } finally {
        LoadingManager.hide();
    }
}

async function trainModel() {
    const method = document.getElementById('methodSelect').value;

    try {
        LoadingManager.show('Training clustering model...');
        updateModelStatus('loading', 'Training...');

        // First preprocess the data
        await API.post('/preprocess-data', {
            scaling_method: 'standard'
        });

        // Then train the model
        const response = await API.post('/train-model', {
            method: method
        });

        dashboardState.updateModel(response);

        // Evaluate the model
        const evaluation = await API.post('/evaluate-model');
        dashboardState.updateAnalysis(evaluation);

        // Get visualizations
        const visualizations = await API.get('/get-visualizations');
        dashboardState.updateVisualizations(visualizations);

        updateModelStatus('success', 'Model Trained');
        updateModelMetrics(evaluation);
        loadVisualizations(visualizations.visualizations);
        loadClusterProfiles(evaluation.cluster_profiles);

        // Enable export buttons
        document.getElementById('exportPdfBtn').disabled = false;
        document.getElementById('exportExcelBtn').disabled = false;

        ToastManager.success(`Model trained with ${response.optimal_k} clusters`);

    } catch (error) {
        updateModelStatus('error', 'Training Failed');
        ToastManager.error(`Model training failed: ${error.message}`);
    } finally {
        LoadingManager.hide();
    }
}

async function exportReport(format) {
    try {
        LoadingManager.show(`Generating ${format.toUpperCase()} report...`);

        const response = await fetch('/api/export-report', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                format: format,
                include_charts: true
            })
        });

        if (!response.ok) {
            throw new Error('Report generation failed');
        }

        const blob = await response.blob();
        const filename = `clustering_report_${new Date().toISOString().split('T')[0]}.${format === 'excel' ? 'xlsx' : format}`;

        Utils.downloadFile(blob, filename);
        ToastManager.success(`${format.toUpperCase()} report downloaded successfully`);

    } catch (error) {
        ToastManager.error(`Report export failed: ${error.message}`);
    } finally {
        LoadingManager.hide();
    }
}

function switchView(viewType) {
    currentView = viewType;

    // Update button states
    document.querySelectorAll('.btn-group .btn').forEach(btn => {
        btn.classList.remove('active');
    });
    event.target.classList.add('active');

    // Reload visualization with new view
    if (dashboardState.visualizations) {
        loadMainVisualization(viewType);
    }
}

function loadMainVisualization(viewType = '3d') {
    if (!dashboardState.visualizations) return;

    const vizData = dashboardState.visualizations;
    const containerId = 'mainVisualization';

    let plotData;
    if (viewType === '3d' && vizData.cluster_3d) {
        plotData = JSON.parse(vizData.cluster_3d);
    } else if (viewType === '2d' && vizData.cluster_2d) {
        plotData = JSON.parse(viz.cluster_2d);
    } else {
        ChartUtils.createEmptyChart(containerId, 'Visualization not available');
        return;
    }

    // Update layout for dark theme
    plotData.layout = { ...plotData.layout, ...ChartUtils.getDefaultLayout() };

    Plotly.newPlot(containerId, plotData.data, plotData.layout, ChartUtils.getDefaultConfig());
}

function loadVisualizations(visualizations) {
    // Load main visualization
    loadMainVisualization(currentView);

    // Load elbow chart
    if (visualizations.elbow_plot) {
        const elbowData = JSON.parse(visualizations.elbow_plot);
        elbowData.layout = { ...elbowData.layout, ...ChartUtils.getDefaultLayout() };
        Plotly.newPlot('elbowChart', elbowData.data, elbowData.layout, ChartUtils.getDefaultConfig());
    }

    // Load silhouette chart
    if (visualizations.silhouette_plot) {
        const silData = JSON.parse(visualizations.silhouette_plot);
        silData.layout = { ...silData.layout, ...ChartUtils.getDefaultLayout() };
        Plotly.newPlot('silhouetteChart', silData.data, silData.layout, ChartUtils.getDefaultConfig());
    }
}

function loadClusterProfiles(profiles) {
    const container = document.getElementById('clusterProfiles');
    if (!profiles || Object.keys(profiles).length === 0) {
        container.innerHTML = `
            <div class="col-12 text-center text-secondary py-5">
                <i class="fas fa-users fa-3x mb-3"></i>
                <p>No cluster profiles available</p>
            </div>
        `;
        return;
    }

    const colors = CONFIG.CHART_COLORS;
    let html = '';

    Object.keys(profiles).forEach((clusterId, index) => {
        const profile = profiles[clusterId];
        const color = colors[index % colors.length];

        html += `
            <div class="col-lg-6 col-xl-4 mb-3">
                <div class="cluster-profile-card">
                    <div class="cluster-header">
                        <div class="cluster-badge" style="background-color: ${color};">
                            ${clusterId}
                        </div>
                        <div>
                            <h6 class="text-light mb-0">Cluster ${clusterId}</h6>
                            <small class="text-secondary-custom">${profile.size} customers (${profile.percentage.toFixed(1)}%)</small>
                        </div>
                    </div>

                    <div class="mb-3">
                        <div class="progress-custom">
                            <div class="progress-bar-custom" style="width: ${profile.percentage}%"></div>
                        </div>
                    </div>

                    <p class="text-secondary-custom small mb-2">
                        ${profile.interpretation || 'No interpretation available'}
                    </p>

                    ${profile.original_stats ? generateStatsHTML(profile.original_stats) : ''}
                </div>
            </div>
        `;
    });

    container.innerHTML = html;
}

function generateStatsHTML(stats) {
    let html = '<div class="small">';

    if (stats.monthly_consumption_kwh) {
        html += `<div class="d-flex justify-content-between mb-1">
            <span class="text-secondary-custom">Avg Consumption:</span>
            <span class="text-accent">${Math.round(stats.monthly_consumption_kwh.mean)} kWh</span>
        </div>`;
    }

    if (stats.avg_household_size) {
        html += `<div class="d-flex justify-content-between mb-1">
            <span class="text-secondary-custom">Household Size:</span>
            <span class="text-accent">${stats.avg_household_size.toFixed(1)} people</span>
        </div>`;
    }

    if (stats.avg_income) {
        html += `<div class="d-flex justify-content-between mb-1">
            <span class="text-secondary-custom">Avg Income:</span>
            <span class="text-accent">$${Math.round(stats.avg_income).toLocaleString()}</span>
        </div>`;
    }

    html += '</div>';
    return html;
}

function updateMetrics(statistics) {
    if (!statistics) return;

    // Update total customers
    const totalCustomers = document.getElementById('totalCustomers');
    if (totalCustomers && statistics.unique_customers) {
        AnimationUtils.countUp(totalCustomers, statistics.unique_customers);
    }
}

function updateModelMetrics(evaluation) {
    if (!evaluation || !evaluation.evaluation_results) return;

    const metrics = evaluation.evaluation_results.internal_metrics;
    const basicInfo = evaluation.evaluation_results.basic_info;

    // Update optimal K
    if (basicInfo.n_clusters) {
        const optimalK = document.getElementById('optimalK');
        AnimationUtils.countUp(optimalK, basicInfo.n_clusters);
        document.getElementById('kChange').textContent = 'Optimized';
    }

    // Update silhouette score
    if (metrics.silhouette_score !== null) {
        const silhouetteEl = document.getElementById('silhouetteScore');
        silhouetteEl.textContent = metrics.silhouette_score.toFixed(3);

        const changeEl = document.getElementById('silhouetteChange');
        if (metrics.silhouette_score > 0.7) {
            changeEl.textContent = 'Excellent';
            changeEl.className = 'metric-change positive mt-2';
        } else if (metrics.silhouette_score > 0.5) {
            changeEl.textContent = 'Good';
            changeEl.className = 'metric-change positive mt-2';
        } else {
            changeEl.textContent = 'Fair';
            changeEl.className = 'metric-change negative mt-2';
        }
    }

    // Update variance explained
    if (metrics.variance_explained_ratio !== null) {
        const varianceEl = document.getElementById('varianceExplained');
        varianceEl.textContent = Utils.formatPercentage(metrics.variance_explained_ratio);
        document.getElementById('varianceChange').textContent = 'Calculated';
    }
}

function updateDataStatus(type, text) {
    const badge = document.getElementById('dataStatus');
    const classes = {
        success: 'bg-success',
        loading: 'bg-warning',
        error: 'bg-danger',
        default: 'bg-secondary'
    };
    badge.className = `badge ${classes[type] || classes.default} me-2`;
    badge.textContent = text;
}

function updateModelStatus(type, text) {
    const badge = document.getElementById('modelStatus');
    const classes = {
        success: 'bg-success',
        loading: 'bg-warning',
        error: 'bg-danger',
        default: 'bg-secondary'
    };
    badge.className = `badge ${classes[type] || classes.default} me-2`;
    badge.textContent = text;
}

function updateStatus() {
    // This function can be called to refresh the current status
    // Implementation depends on your specific needs
}

async function refreshDashboard() {
    try {
        LoadingManager.show('Refreshing dashboard...');

        // Check current state and reload appropriate data
        const health = await API.get('/health');

        if (health.data_loaded && health.model_trained) {
            // Reload full dashboard
            const analysis = await API.get('/get-analysis-summary');
            if (analysis.analysis_results) {
                dashboardState.updateAnalysis(analysis.analysis_results);
                updateModelMetrics(analysis.analysis_results);

                const visualizations = await API.get('/get-visualizations');
                dashboardState.updateVisualizations(visualizations);
                loadVisualizations(visualizations.visualizations);

                if (analysis.analysis_results.cluster_profiles) {
                    loadClusterProfiles(analysis.analysis_results.cluster_profiles);
                }
            }
        }

        ToastManager.success('Dashboard refreshed successfully');

    } catch (error) {
        ToastManager.error(`Refresh failed: ${error.message}`);
    } finally {
        LoadingManager.hide();
    }
}

async function loadDashboardData() {
    try {
        const analysis = await API.get('/get-analysis-summary');
        if (analysis.analysis_results) {
            dashboardState.updateAnalysis(analysis.analysis_results);
            updateModelMetrics(analysis.analysis_results);

            const visualizations = await API.get('/get-visualizations');
            dashboardState.updateVisualizations(visualizations);
            loadVisualizations(visualizations.visualizations);

            if (analysis.analysis_results.cluster_profiles) {
                loadClusterProfiles(analysis.analysis_results.cluster_profiles);
            }
        }
    } catch (error) {
        console.error('Failed to load dashboard data:', error);
    }
}

// Event listeners
document.addEventListener('DOMContentLoaded', function() {
    // Initialize range slider
    const range = document.getElementById('customersRange');
    const value = document.getElementById('customersValue');

    if (range && value) {
        range.addEventListener('input', function() {
            value.textContent = parseInt(this.value).toLocaleString();
        });
    }
});

// Listen for dashboard state changes
document.addEventListener('dashboardStateChange', function(event) {
    const { type, state } = event.detail;
    console.log(`Dashboard state changed: ${type}`, state);
});

// Export functions to global scope
window.generateData = generateData;
window.trainModel = trainModel;
window.exportReport = exportReport;
window.switchView = switchView;
window.refreshDashboard = refreshDashboard;
window.updateStatus = updateStatus;
window.loadDashboardData = loadDashboardData;
