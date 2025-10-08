/**
 * Main JavaScript utilities for Energy Clustering Dashboard
 */

// Global configuration
const CONFIG = {
    API_BASE: '/api',
    TOAST_DURATION: 5000,
    CHART_COLORS: ['#64ffda', '#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24', '#f0932b', '#eb4d4b', '#6c5ce7'],
    THEME: {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#8892b0' },
        gridcolor: 'rgba(100, 255, 218, 0.2)'
    }
};

// API utility functions
class API {
    static async request(endpoint, options = {}) {
        const url = `${CONFIG.API_BASE}${endpoint}`;
        const defaultOptions = {
            headers: {
                'Content-Type': 'application/json',
            }
        };

        try {
            const response = await fetch(url, { ...defaultOptions, ...options });
            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Request failed');
            }

            return data;
        } catch (error) {
            console.error('API request failed:', error);
            throw error;
        }
    }

    static async get(endpoint) {
        return this.request(endpoint);
    }

    static async post(endpoint, data) {
        return this.request(endpoint, {
            method: 'POST',
            body: JSON.stringify(data)
        });
    }
}

// Toast notification system
class ToastManager {
    static show(message, type = 'info', duration = CONFIG.TOAST_DURATION) {
        const toast = document.createElement('div');
        toast.className = `toast align-items-center text-white bg-${type} border-0`;
        toast.setAttribute('role', 'alert');
        toast.innerHTML = `
            <div class="d-flex">
                <div class="toast-body">
                    <i class="fas fa-${this.getIcon(type)} me-2"></i>
                    ${message}
                </div>
                <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
            </div>
        `;

        // Get or create toast container
        let container = document.querySelector('.toast-container');
        if (!container) {
            container = document.createElement('div');
            container.className = 'toast-container position-fixed top-0 end-0 p-3';
            container.style.zIndex = '9999';
            document.body.appendChild(container);
        }

        container.appendChild(toast);

        const bsToast = new bootstrap.Toast(toast, { delay: duration });
        bsToast.show();

        // Auto remove after hide
        toast.addEventListener('hidden.bs.toast', () => {
            toast.remove();
        });
    }

    static getIcon(type) {
        const icons = {
            success: 'check-circle',
            error: 'exclamation-triangle',
            warning: 'exclamation-circle',
            info: 'info-circle'
        };
        return icons[type] || 'info-circle';
    }

    static success(message) {
        this.show(message, 'success');
    }

    static error(message) {
        this.show(message, 'danger');
    }

    static warning(message) {
        this.show(message, 'warning');
    }

    static info(message) {
        this.show(message, 'info');
    }
}

// Loading state management
class LoadingManager {
    static show(message = 'Processing...') {
        const overlay = document.getElementById('loadingOverlay');
        const spinner = document.getElementById('loadingSpinner');

        if (overlay) overlay.style.display = 'block';
        if (spinner) {
            spinner.style.display = 'block';
            const text = spinner.querySelector('.loading-text');
            if (text) text.textContent = message;
        }
    }

    static hide() {
        const overlay = document.getElementById('loadingOverlay');
        const spinner = document.getElementById('loadingSpinner');

        if (overlay) overlay.style.display = 'none';
        if (spinner) spinner.style.display = 'none';
    }
}

// Chart utilities
class ChartUtils {
    static getDefaultLayout(title = '') {
        return {
            title: {
                text: title,
                font: { color: '#e6f1ff', size: 16 }
            },
            paper_bgcolor: CONFIG.THEME.paper_bgcolor,
            plot_bgcolor: CONFIG.THEME.plot_bgcolor,
            font: CONFIG.THEME.font,
            xaxis: { 
                color: CONFIG.THEME.font.color,
                gridcolor: CONFIG.THEME.gridcolor
            },
            yaxis: { 
                color: CONFIG.THEME.font.color,
                gridcolor: CONFIG.THEME.gridcolor
            },
            margin: { t: 50, r: 30, b: 50, l: 60 },
            showlegend: true,
            legend: {
                font: { color: '#e6f1ff' },
                bgcolor: 'rgba(0,0,0,0)'
            }
        };
    }

    static getDefaultConfig() {
        return {
            displayModeBar: true,
            modeBarButtonsToRemove: ['pan2d', 'lasso2d'],
            displaylogo: false,
            responsive: true
        };
    }

    static createEmptyChart(containerId, message = 'No data available') {
        const container = document.getElementById(containerId);
        if (container) {
            container.innerHTML = `
                <div class="d-flex align-items-center justify-content-center h-100 text-secondary">
                    <div class="text-center">
                        <i class="fas fa-chart-line fa-3x mb-3"></i>
                        <p>${message}</p>
                    </div>
                </div>
            `;
        }
    }
}

// Form utilities
class FormUtils {
    static getFormData(formId) {
        const form = document.getElementById(formId);
        if (!form) return {};

        const formData = new FormData(form);
        const data = {};

        for (let [key, value] of formData.entries()) {
            data[key] = value;
        }

        return data;
    }

    static validateRequired(formId, requiredFields) {
        const data = this.getFormData(formId);
        const missing = [];

        requiredFields.forEach(field => {
            if (!data[field] || data[field].toString().trim() === '') {
                missing.push(field);
            }
        });

        return {
            valid: missing.length === 0,
            missing: missing
        };
    }
}

// Utility functions
class Utils {
    static formatNumber(num, decimals = 0) {
        if (num === null || num === undefined) return '-';
        return Number(num).toLocaleString(undefined, {
            minimumFractionDigits: decimals,
            maximumFractionDigits: decimals
        });
    }

    static formatPercentage(num, decimals = 1) {
        if (num === null || num === undefined) return '-';
        return `${(num * 100).toFixed(decimals)}%`;
    }

    static formatBytes(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    static debounce(func, wait) {
        let timeout;
        return function executedFunction(...args) {
            const later = () => {
                clearTimeout(timeout);
                func(...args);
            };
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
        };
    }

    static throttle(func, limit) {
        let inThrottle;
        return function() {
            const args = arguments;
            const context = this;
            if (!inThrottle) {
                func.apply(context, args);
                inThrottle = true;
                setTimeout(() => inThrottle = false, limit);
            }
        };
    }

    static downloadFile(blob, filename) {
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.style.display = 'none';
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);
    }
}

// Animation utilities
class AnimationUtils {
    static countUp(element, target, duration = 2000) {
        const start = 0;
        const increment = target / (duration / 16);
        let current = start;

        const timer = setInterval(() => {
            current += increment;
            if (current >= target) {
                current = target;
                clearInterval(timer);
            }
            element.textContent = Math.floor(current).toLocaleString();
        }, 16);
    }

    static fadeIn(element, duration = 300) {
        element.style.opacity = 0;
        element.style.display = 'block';

        const start = performance.now();

        function animate(currentTime) {
            const elapsed = currentTime - start;
            const progress = elapsed / duration;

            if (progress < 1) {
                element.style.opacity = progress;
                requestAnimationFrame(animate);
            } else {
                element.style.opacity = 1;
            }
        }

        requestAnimationFrame(animate);
    }

    static slideDown(element, duration = 300) {
        element.style.height = '0';
        element.style.overflow = 'hidden';
        element.style.display = 'block';

        const targetHeight = element.scrollHeight + 'px';

        const start = performance.now();

        function animate(currentTime) {
            const elapsed = currentTime - start;
            const progress = elapsed / duration;

            if (progress < 1) {
                element.style.height = (progress * element.scrollHeight) + 'px';
                requestAnimationFrame(animate);
            } else {
                element.style.height = targetHeight;
                element.style.overflow = '';
            }
        }

        requestAnimationFrame(animate);
    }
}

// Export to global scope
window.API = API;
window.ToastManager = ToastManager;
window.LoadingManager = LoadingManager;
window.ChartUtils = ChartUtils;
window.FormUtils = FormUtils;
window.Utils = Utils;
window.AnimationUtils = AnimationUtils;
window.CONFIG = CONFIG;
