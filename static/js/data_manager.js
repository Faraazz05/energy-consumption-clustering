/**
 * Data Management JavaScript
 * Handles data generation, upload, and preprocessing
 */

class DataManager {
  constructor() {
    this.currentData = null;
    this.uploadedFiles = new Map();
    this.processingStatus = 'idle'; // idle, generating, uploading, processing
    this.eventListeners = new Map();
  }

  // Event system
  on(event, callback) {
    if (!this.eventListeners.has(event)) {
      this.eventListeners.set(event, []);
    }
    this.eventListeners.get(event).push(callback);
  }

  emit(event, data) {
    if (this.eventListeners.has(event)) {
      this.eventListeners.get(event).forEach(callback => callback(data));
    }
  }

  // Generate synthetic data
  async generateData(options = {}) {
    const defaultOptions = {
      n_customers: 10000,
      n_months: 12,
      include_anomalies: true,
      anomaly_rate: 0.05,
      include_seasonality: true
    };

    const config = { ...defaultOptions, ...options };
    
    try {
      this.processingStatus = 'generating';
      this.emit('statusChange', { status: 'generating', message: 'Generating synthetic data...' });

      // Validate parameters
      if (config.n_customers < 100 || config.n_customers > 100000) {
        throw new Error('Number of customers must be between 100 and 100,000');
      }

      if (config.n_months < 1 || config.n_months > 36) {
        throw new Error('Number of months must be between 1 and 36');
      }

      // Make API request
      const response = await fetch('/api/generate-data', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(config)
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.error || 'Data generation failed');
      }

      const result = await response.json();
      this.currentData = result;
      this.processingStatus = 'idle';

      this.emit('dataGenerated', result);
      this.emit('statusChange', { 
        status: 'success', 
        message: `Generated data for ${result.statistics.unique_customers.toLocaleString()} customers` 
      });

      return result;

    } catch (error) {
      this.processingStatus = 'idle';
      this.emit('error', { message: error.message, type: 'generation' });
      this.emit('statusChange', { status: 'error', message: error.message });
      throw error;
    }
  }

  // Upload CSV file
  async uploadFile(file, options = {}) {
    if (!file) {
      throw new Error('No file provided');
    }

    if (!file.name.toLowerCase().endsWith('.csv')) {
      throw new Error('Only CSV files are supported');
    }

    if (file.size > 50 * 1024 * 1024) { // 50MB limit
      throw new Error('File size must be less than 50MB');
    }

    try {
      this.processingStatus = 'uploading';
      this.emit('statusChange', { status: 'uploading', message: 'Uploading file...' });

      const formData = new FormData();
      formData.append('file', file);

      // Add upload options
      if (options.delimiter) {
        formData.append('delimiter', options.delimiter);
      }
      if (options.encoding) {
        formData.append('encoding', options.encoding);
      }

      const response = await fetch('/api/upload-data', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.error || 'File upload failed');
      }

      const result = await response.json();
      this.currentData = result;
      this.uploadedFiles.set(file.name, {
        file: file,
        uploadTime: new Date(),
        result: result
      });
      this.processingStatus = 'idle';

      this.emit('fileUploaded', { file: file, result: result });
      this.emit('statusChange', { 
        status: 'success', 
        message: `File "${file.name}" uploaded successfully` 
      });

      return result;

    } catch (error) {
      this.processingStatus = 'idle';
      this.emit('error', { message: error.message, type: 'upload' });
      this.emit('statusChange', { status: 'error', message: error.message });
      throw error;
    }
  }

  // Validate CSV file before upload
  async validateFile(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      
      reader.onload = (e) => {
        try {
          const csv = e.target.result;
          const lines = csv.split('\n');
          
          if (lines.length < 2) {
            reject(new Error('File must contain at least a header row and one data row'));
            return;
          }

          const headers = lines[0].split(',').map(h => h.trim().replace(/"/g, ''));
          const requiredColumns = ['customer_id', 'monthly_consumption_kwh'];
          const missingColumns = requiredColumns.filter(col => 
            !headers.some(h => h.toLowerCase().includes(col.toLowerCase()))
          );

          if (missingColumns.length > 0) {
            reject(new Error(`Missing required columns: ${missingColumns.join(', ')}`));
            return;
          }

          // Sample first few data rows
          const sampleRows = lines.slice(1, 6).filter(line => line.trim());
          const sampleData = sampleRows.map(line => {
            const values = line.split(',');
            return headers.reduce((obj, header, index) => {
              obj[header] = values[index]?.replace(/"/g, '').trim();
              return obj;
            }, {});
          });

          resolve({
            isValid: true,
            headers: headers,
            sampleData: sampleData,
            totalRows: lines.length - 1,
            fileSize: file.size
          });

        } catch (error) {
          reject(new Error('Invalid CSV format: ' + error.message));
        }
      };

      reader.onerror = () => {
        reject(new Error('Failed to read file'));
      };

      // Read only first 1KB for validation
      const blob = file.slice(0, 1024);
      reader.readAsText(blob);
    });
  }

  // Download current data
  downloadData(format = 'csv', filename = null) {
    if (!this.currentData) {
      throw new Error('No data available for download');
    }

    const timestamp = new Date().toISOString().split('T')[0];
    const defaultFilename = `energy_consumption_data_${timestamp}.${format}`;
    const finalFilename = filename || defaultFilename;

    // Trigger download via API
    const link = document.createElement('a');
    link.href = '/api/download-data';
    link.download = finalFilename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    this.emit('dataDownloaded', { filename: finalFilename, format: format });
  }

  // Get data statistics
  getDataStatistics() {
    if (!this.currentData || !this.currentData.statistics) {
      return null;
    }

    const stats = this.currentData.statistics;
    return {
      totalRecords: stats.total_records || 0,
      uniqueCustomers: stats.unique_customers || 0,
      dateRange: stats.date_range || null,
      avgConsumption: stats.avg_consumption || 0,
      segmentDistribution: stats.segments_distribution || {},
      dataQuality: this.assessDataQuality(stats)
    };
  }

  // Assess data quality
  assessDataQuality(stats) {
    const quality = {
      score: 0,
      issues: [],
      recommendations: []
    };

    // Check record count
    if (stats.total_records < 1000) {
      quality.issues.push('Low record count may affect clustering quality');
      quality.recommendations.push('Consider generating more data for better results');
    } else {
      quality.score += 25;
    }

    // Check customer diversity
    if (stats.unique_customers < 100) {
      quality.issues.push('Low customer diversity');
      quality.recommendations.push('Increase number of unique customers');
    } else {
      quality.score += 25;
    }

    // Check consumption variance
    if (stats.consumption_range && stats.consumption_range.max / stats.consumption_range.min < 2) {
      quality.issues.push('Low consumption variance may result in poor clustering');
      quality.recommendations.push('Include more diverse consumption patterns');
    } else {
      quality.score += 25;
    }

    // Check segment distribution
    if (stats.segments_distribution) {
      const segments = Object.keys(stats.segments_distribution);
      if (segments.length < 3) {
        quality.issues.push('Limited segment diversity');
        quality.recommendations.push('Enable more customer segments in generation');
      } else {
        quality.score += 25;
      }
    }

    // Determine quality level
    if (quality.score >= 75) {
      quality.level = 'excellent';
    } else if (quality.score >= 50) {
      quality.level = 'good';
    } else if (quality.score >= 25) {
      quality.level = 'fair';
    } else {
      quality.level = 'poor';
    }

    return quality;
  }

  // Clear current data
  clearData() {
    this.currentData = null;
    this.emit('dataCleared');
    this.emit('statusChange', { status: 'idle', message: 'Data cleared' });
  }

  // Get processing status
  getStatus() {
    return {
      status: this.processingStatus,
      hasData: this.currentData !== null,
      uploadedFiles: Array.from(this.uploadedFiles.keys())
    };
  }

  // Get uploaded file info
  getUploadedFileInfo(filename) {
    return this.uploadedFiles.get(filename);
  }

  // Remove uploaded file
  removeUploadedFile(filename) {
    this.uploadedFiles.delete(filename);
    this.emit('fileRemoved', { filename });
  }

  // Batch operations
  async generateMultipleDatasets(configs) {
    const results = [];
    
    for (let i = 0; i < configs.length; i++) {
      const config = configs[i];
      this.emit('batchProgress', { 
        current: i + 1, 
        total: configs.length, 
        config: config 
      });
      
      try {
        const result = await this.generateData(config);
        results.push({ success: true, result, config });
      } catch (error) {
        results.push({ success: false, error: error.message, config });
      }
    }

    this.emit('batchComplete', { results });
    return results;
  }
}

// Data validation utilities
const DataValidation = {
  // Validate customer ID format
  validateCustomerId(id) {
    return /^\d+$/.test(id) && parseInt(id) > 0;
  },

  // Validate consumption values
  validateConsumption(value) {
    const num = parseFloat(value);
    return !isNaN(num) && num >= 0 && num <= 10000; // Reasonable range
  },

  // Validate date format
  validateDate(dateString) {
    const date = new Date(dateString);
    return !isNaN(date.getTime()) && date.getFullYear() >= 2020;
  },

  // Validate entire row
  validateRow(row, rowIndex) {
    const errors = [];

    if (!this.validateCustomerId(row.customer_id)) {
      errors.push(`Row ${rowIndex}: Invalid customer_id`);
    }

    if (!this.validateConsumption(row.monthly_consumption_kwh)) {
      errors.push(`Row ${rowIndex}: Invalid consumption value`);
    }

    if (row.date && !this.validateDate(row.date)) {
      errors.push(`Row ${rowIndex}: Invalid date format`);
    }

    return errors;
  }
};

// File processing utilities
const FileUtils = {
  // Format file size
  formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  },

  // Get file extension
  getFileExtension(filename) {
    return filename.split('.').pop().toLowerCase();
  },

  // Generate unique filename
  generateUniqueFilename(baseName, extension) {
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    return `${baseName}_${timestamp}.${extension}`;
  }
};

// Export to global scope
window.DataManager = DataManager;
window.DataValidation = DataValidation;
window.FileUtils = FileUtils;

// Create global instance
window.dataManager = new DataManager();