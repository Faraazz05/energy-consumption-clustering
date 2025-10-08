/**
 * Chart.js and Plotly Configuration Utilities
 */

// Chart.js default configuration
const CHARTJS_CONFIG = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: {
      display: true,
      position: 'top',
      labels: {
        color: '#e6f1ff',
        font: {
          family: 'Inter, sans-serif',
          size: 12
        },
        padding: 20,
        usePointStyle: true
      }
    },
    tooltip: {
      backgroundColor: 'rgba(17, 34, 64, 0.9)',
      titleColor: '#64ffda',
      bodyColor: '#e6f1ff',
      borderColor: '#64ffda',
      borderWidth: 1,
      cornerRadius: 8,
      displayColors: true,
      titleFont: {
        family: 'Inter, sans-serif',
        size: 13,
        weight: 'bold'
      },
      bodyFont: {
        family: 'Inter, sans-serif',
        size: 12
      }
    }
  },
  scales: {
    x: {
      grid: {
        color: 'rgba(100, 255, 218, 0.1)',
        borderColor: 'rgba(100, 255, 218, 0.2)'
      },
      ticks: {
        color: '#8892b0',
        font: {
          family: 'Inter, sans-serif',
          size: 11
        }
      }
    },
    y: {
      grid: {
        color: 'rgba(100, 255, 218, 0.1)',
        borderColor: 'rgba(100, 255, 218, 0.2)'
      },
      ticks: {
        color: '#8892b0',
        font: {
          family: 'Inter, sans-serif',
          size: 11
        }
      }
    }
  }
};

// Plotly default configuration
const PLOTLY_CONFIG = {
  displayModeBar: true,
  modeBarButtonsToRemove: [
    'pan2d', 'lasso2d', 'select2d', 'resetScale2d',
    'zoomIn2d', 'zoomOut2d', 'autoScale2d'
  ],
  displaylogo: false,
  responsive: true,
  toImageButtonOptions: {
    format: 'png',
    filename: 'energy_cluster_chart',
    height: 800,
    width: 1200,
    scale: 2
  }
};

// Plotly default layout
const PLOTLY_LAYOUT = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,0,0,0)',
  font: {
    family: 'Inter, sans-serif',
    size: 12,
    color: '#8892b0'
  },
  title: {
    font: {
      family: 'Space Grotesk, sans-serif',
      size: 16,
      color: '#e6f1ff'
    },
    x: 0.05,
    xanchor: 'left'
  },
  xaxis: {
    gridcolor: 'rgba(100, 255, 218, 0.1)',
    linecolor: 'rgba(100, 255, 218, 0.2)',
    tickcolor: 'rgba(100, 255, 218, 0.2)',
    color: '#8892b0',
    zerolinecolor: 'rgba(100, 255, 218, 0.2)'
  },
  yaxis: {
    gridcolor: 'rgba(100, 255, 218, 0.1)',
    linecolor: 'rgba(100, 255, 218, 0.2)',
    tickcolor: 'rgba(100, 255, 218, 0.2)',
    color: '#8892b0',
    zerolinecolor: 'rgba(100, 255, 218, 0.2)'
  },
  legend: {
    font: {
      color: '#e6f1ff'
    },
    bgcolor: 'rgba(0,0,0,0)',
    bordercolor: 'rgba(100, 255, 218, 0.2)',
    borderwidth: 1
  },
  hoverlabel: {
    bgcolor: 'rgba(17, 34, 64, 0.9)',
    bordercolor: '#64ffda',
    font: {
      color: '#e6f1ff',
      family: 'Inter, sans-serif'
    }
  }
};

// Color palettes for charts
const CHART_COLORS = {
  primary: ['#64ffda', '#4ecdc4', '#45b7d1', '#f9ca24', '#f0932b', '#eb4d4b', '#6c5ce7', '#a29bfe'],
  gradient: [
    'rgba(100, 255, 218, 0.8)',
    'rgba(78, 205, 196, 0.8)',
    'rgba(69, 183, 209, 0.8)',
    'rgba(249, 202, 36, 0.8)',
    'rgba(240, 147, 43, 0.8)',
    'rgba(235, 77, 75, 0.8)',
    'rgba(108, 92, 231, 0.8)',
    'rgba(162, 155, 254, 0.8)'
  ],
  categorical: [
    '#64ffda', '#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24',
    '#f0932b', '#eb4d4b', '#6c5ce7', '#a29bfe', '#fd79a8',
    '#00b894', '#00cec9', '#e17055', '#fdcb6e', '#e84393'
  ]
};

class ChartManager {
  constructor() {
    this.charts = new Map();
    this.defaultColors = CHART_COLORS.primary;
  }

  // Create Plotly scatter plot
  createScatterPlot(containerId, data, options = {}) {
    const defaultOptions = {
      title: 'Scatter Plot',
      xTitle: 'X Axis',
      yTitle: 'Y Axis',
      colors: this.defaultColors
    };
    
    const config = { ...defaultOptions, ...options };
    
    const traces = data.map((series, index) => ({
      x: series.x,
      y: series.y,
      mode: 'markers',
      type: 'scatter',
      name: series.name || `Series ${index + 1}`,
      marker: {
        color: config.colors[index % config.colors.length],
        size: 8,
        opacity: 0.8
      }
    }));

    const layout = {
      ...PLOTLY_LAYOUT,
      title: { ...PLOTLY_LAYOUT.title, text: config.title },
      xaxis: { ...PLOTLY_LAYOUT.xaxis, title: config.xTitle },
      yaxis: { ...PLOTLY_LAYOUT.yaxis, title: config.yTitle }
    };

    Plotly.newPlot(containerId, traces, layout, PLOTLY_CONFIG);
    this.charts.set(containerId, { type: 'scatter', data: traces, layout });
    
    return { traces, layout };
  }

  // Create Plotly 3D scatter plot
  create3DScatterPlot(containerId, data, options = {}) {
    const defaultOptions = {
      title: '3D Scatter Plot',
      xTitle: 'X Axis',
      yTitle: 'Y Axis',
      zTitle: 'Z Axis',
      colors: this.defaultColors
    };
    
    const config = { ...defaultOptions, ...options };
    
    const traces = data.map((series, index) => ({
      x: series.x,
      y: series.y,
      z: series.z,
      mode: 'markers',
      type: 'scatter3d',
      name: series.name || `Series ${index + 1}`,
      marker: {
        color: config.colors[index % config.colors.length],
        size: 6,
        opacity: 0.8
      }
    }));

    const layout = {
      ...PLOTLY_LAYOUT,
      title: { ...PLOTLY_LAYOUT.title, text: config.title },
      scene: {
        xaxis: { title: config.xTitle, color: '#8892b0' },
        yaxis: { title: config.yTitle, color: '#8892b0' },
        zaxis: { title: config.zTitle, color: '#8892b0' },
        bgcolor: 'rgba(0,0,0,0)'
      }
    };

    Plotly.newPlot(containerId, traces, layout, PLOTLY_CONFIG);
    this.charts.set(containerId, { type: 'scatter3d', data: traces, layout });
    
    return { traces, layout };
  }

  // Create line chart
  createLineChart(containerId, data, options = {}) {
    const defaultOptions = {
      title: 'Line Chart',
      xTitle: 'X Axis',
      yTitle: 'Y Axis',
      colors: this.defaultColors
    };
    
    const config = { ...defaultOptions, ...options };
    
    const traces = data.map((series, index) => ({
      x: series.x,
      y: series.y,
      type: 'scatter',
      mode: 'lines',
      name: series.name || `Series ${index + 1}`,
      line: {
        color: config.colors[index % config.colors.length],
        width: 3
      }
    }));

    const layout = {
      ...PLOTLY_LAYOUT,
      title: { ...PLOTLY_LAYOUT.title, text: config.title },
      xaxis: { ...PLOTLY_LAYOUT.xaxis, title: config.xTitle },
      yaxis: { ...PLOTLY_LAYOUT.yaxis, title: config.yTitle }
    };

    Plotly.newPlot(containerId, traces, layout, PLOTLY_CONFIG);
    this.charts.set(containerId, { type: 'line', data: traces, layout });
    
    return { traces, layout };
  }

  // Create bar chart
  createBarChart(containerId, data, options = {}) {
    const defaultOptions = {
      title: 'Bar Chart',
      xTitle: 'Categories',
      yTitle: 'Values',
      colors: this.defaultColors
    };
    
    const config = { ...defaultOptions, ...options };
    
    const traces = data.map((series, index) => ({
      x: series.x,
      y: series.y,
      type: 'bar',
      name: series.name || `Series ${index + 1}`,
      marker: {
        color: config.colors[index % config.colors.length],
        opacity: 0.8
      }
    }));

    const layout = {
      ...PLOTLY_LAYOUT,
      title: { ...PLOTLY_LAYOUT.title, text: config.title },
      xaxis: { ...PLOTLY_LAYOUT.xaxis, title: config.xTitle },
      yaxis: { ...PLOTLY_LAYOUT.yaxis, title: config.yTitle }
    };

    Plotly.newPlot(containerId, traces, layout, PLOTLY_CONFIG);
    this.charts.set(containerId, { type: 'bar', data: traces, layout });
    
    return { traces, layout };
  }

  // Create pie chart
  createPieChart(containerId, data, options = {}) {
    const defaultOptions = {
      title: 'Pie Chart',
      colors: this.defaultColors
    };
    
    const config = { ...defaultOptions, ...options };
    
    const trace = {
      values: data.values,
      labels: data.labels,
      type: 'pie',
      hole: 0.3,
      marker: {
        colors: config.colors
      },
      textinfo: 'label+percent',
      textposition: 'outside',
      textfont: {
        color: '#e6f1ff'
      }
    };

    const layout = {
      ...PLOTLY_LAYOUT,
      title: { ...PLOTLY_LAYOUT.title, text: config.title },
      annotations: [{
        font: { size: 16, color: '#64ffda' },
        showarrow: false,
        text: options.centerText || '',
        x: 0.5,
        y: 0.5
      }]
    };

    Plotly.newPlot(containerId, [trace], layout, PLOTLY_CONFIG);
    this.charts.set(containerId, { type: 'pie', data: [trace], layout });
    
    return { data: [trace], layout };
  }

  // Create heatmap
  createHeatmap(containerId, data, options = {}) {
    const defaultOptions = {
      title: 'Heatmap',
      xTitle: 'X Axis',
      yTitle: 'Y Axis',
      colorscale: 'Viridis'
    };
    
    const config = { ...defaultOptions, ...options };
    
    const trace = {
      z: data.z,
      x: data.x,
      y: data.y,
      type: 'heatmap',
      colorscale: config.colorscale,
      showscale: true,
      colorbar: {
        title: options.colorbarTitle || 'Values',
        titlefont: { color: '#e6f1ff' },
        tickfont: { color: '#8892b0' }
      }
    };

    const layout = {
      ...PLOTLY_LAYOUT,
      title: { ...PLOTLY_LAYOUT.title, text: config.title },
      xaxis: { ...PLOTLY_LAYOUT.xaxis, title: config.xTitle },
      yaxis: { ...PLOTLY_LAYOUT.yaxis, title: config.yTitle }
    };

    Plotly.newPlot(containerId, [trace], layout, PLOTLY_CONFIG);
    this.charts.set(containerId, { type: 'heatmap', data: [trace], layout });
    
    return { data: [trace], layout };
  }

  // Update chart data
  updateChart(containerId, newData) {
    if (this.charts.has(containerId)) {
      const chart = this.charts.get(containerId);
      Plotly.react(containerId, newData, chart.layout, PLOTLY_CONFIG);
      chart.data = newData;
    }
  }

  // Resize chart
  resizeChart(containerId) {
    if (this.charts.has(containerId)) {
      Plotly.Plots.resize(containerId);
    }
  }

  // Export chart as image
  exportChart(containerId, filename, format = 'png') {
    if (this.charts.has(containerId)) {
      const options = {
        format: format,
        filename: filename,
        height: 800,
        width: 1200,
        scale: 2
      };
      
      Plotly.downloadImage(containerId, options);
    }
  }

  // Destroy chart
  destroyChart(containerId) {
    if (this.charts.has(containerId)) {
      Plotly.purge(containerId);
      this.charts.delete(containerId);
    }
  }

  // Get chart instance
  getChart(containerId) {
    return this.charts.get(containerId);
  }

  // Apply dark theme to existing chart
  applyDarkTheme(containerId) {
    if (this.charts.has(containerId)) {
      const chart = this.charts.get(containerId);
      const updatedLayout = { ...chart.layout, ...PLOTLY_LAYOUT };
      Plotly.relayout(containerId, updatedLayout);
      chart.layout = updatedLayout;
    }
  }
}

// Chart utility functions
const ChartUtils = {
  // Generate gradient colors
  generateGradientColors(count, startColor = '#64ffda', endColor = '#4ecdc4') {
    const colors = [];
    for (let i = 0; i < count; i++) {
      const ratio = i / (count - 1);
      const color = this.interpolateColor(startColor, endColor, ratio);
      colors.push(color);
    }
    return colors;
  },

  // Interpolate between two colors
  interpolateColor(color1, color2, ratio) {
    const hex = (color) => color.replace('#', '');
    const r1 = parseInt(hex(color1).substr(0, 2), 16);
    const g1 = parseInt(hex(color1).substr(2, 2), 16);
    const b1 = parseInt(hex(color1).substr(4, 2), 16);
    const r2 = parseInt(hex(color2).substr(0, 2), 16);
    const g2 = parseInt(hex(color2).substr(2, 2), 16);
    const b2 = parseInt(hex(color2).substr(4, 2), 16);
    
    const r = Math.round(r1 + (r2 - r1) * ratio);
    const g = Math.round(g1 + (g2 - g1) * ratio);
    const b = Math.round(b1 + (b2 - b1) * ratio);
    
    return `#${r.toString(16).padStart(2, '0')}${g.toString(16).padStart(2, '0')}${b.toString(16).padStart(2, '0')}`;
  },

  // Format numbers for display
  formatNumber(num, decimals = 0) {
    if (num === null || num === undefined) return '-';
    return Number(num).toLocaleString(undefined, {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
  },

  // Format percentage
  formatPercentage(num, decimals = 1) {
    if (num === null || num === undefined) return '-';
    return `${(num * 100).toFixed(decimals)}%`;
  }
};

// Global chart manager instance
const chartManager = new ChartManager();

// Export to global scope
window.ChartManager = ChartManager;
window.chartManager = chartManager;
window.ChartUtils = ChartUtils;
window.CHART_COLORS = CHART_COLORS;
window.PLOTLY_CONFIG = PLOTLY_CONFIG;
window.PLOTLY_LAYOUT = PLOTLY_LAYOUT;