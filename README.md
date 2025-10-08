# Energy Consumption Clustering Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready K-means clustering application for analyzing energy consumption patterns and customer segmentation. Built with Flask, Docker, and advanced ML techniques.

## 🚀 Features

- **Advanced K-means Clustering** with optimal K determination
- **Interactive Dark-themed Dashboard** with real-time visualizations
- **Synthetic Data Generation** with realistic energy consumption patterns
- **Comprehensive Evaluation** using multiple clustering metrics
- **Professional Reporting** in PDF and Excel formats
- **RESTful API** for integration with other systems
- **Docker Deployment** for easy containerization
- **Production-ready** with proper logging, error handling, and testing

## 🏗️ Project Structure

```
energy-consumption-clustering/
├── app/                     # Flask application
│   ├── templates/          # HTML templates
│   └── routes.py           # API endpoints
├── src/                    # Core modules
│   ├── data_generator.py   # Synthetic data generation
│   ├── clustering.py       # K-means engine
│   ├── evaluation.py       # Model evaluation
│   └── visualization.py    # Interactive charts
├── static/                 # CSS, JS, assets
├── tests/                  # Test suite
├── data/                   # Data storage
├── models/                 # Saved models
└── docker-compose.yml      # Container orchestration
```

## 🛠️ Installation & Setup

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone <repository-url>
cd energy-consumption-clustering

# Build and run with Docker Compose
docker-compose up --build

# Access the application
open http://localhost:5000
```

### Option 2: Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the application
python run.py
```

## 📊 Usage

### 1. Generate Data

- Navigate to the Data Management page
- Click "Generate New Dataset"
- Specify number of customers (1K-100K)
- Choose seasonal variations and anomaly rate

### 2. Train Model

- Go to the Dashboard
- Click "Train Model"
- The system automatically finds optimal K using elbow method and silhouette analysis
- View clustering results in real-time

### 3. Analyze Results

- Explore interactive 3D cluster visualizations
- Review cluster profiles and characteristics
- Examine performance metrics and evaluation scores
- Generate and download comprehensive reports

### 4. Export Reports

- Visit the Analysis page
- Select report format (PDF, Excel, JSON)
- Include/exclude visualizations
- Download professional analysis reports

## 🔧 API Endpoints

### Data Operations

- `POST /api/generate-data` - Generate synthetic dataset
- `POST /api/upload-data` - Upload CSV data file
- `POST /api/preprocess-data` - Clean and prepare data

### Machine Learning

- `POST /api/train-model` - Train K-means clustering model
- `POST /api/evaluate-model` - Evaluate clustering performance
- `GET /api/get-visualizations` - Get interactive charts

### Reporting

- `POST /api/export-report` - Export analysis reports
- `GET /api/download-data` - Download processed data
- `GET /api/health` - API health check

## 📈 Key Metrics

The application provides comprehensive clustering evaluation:

- **Silhouette Score**: Measures cluster separation quality
- **Elbow Method**: Determines optimal number of clusters
- **Calinski-Harabasz Index**: Evaluates cluster density
- **Davies-Bouldin Index**: Assesses cluster compactness
- **Variance Explained Ratio**: Shows clustering effectiveness

## 🎨 Visualization Features

- **3D Interactive Scatter Plots** with PCA projection
- **Elbow Curves** for optimal K selection
- **Silhouette Analysis** with quality thresholds
- **Cluster Profile Radar Charts** showing characteristics
- **Consumption Heatmaps** for temporal patterns
- **Metrics Dashboards** with real-time indicators

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov=app --cov-report=html

# Run specific test categories
pytest -m unit          # Unit tests only
pytest -m integration   # Integration tests only
```

## 📝 Configuration

### Environment Variables

Create a `.env` file based on `.env.example`:

```bash
FLASK_ENV=development
SECRET_KEY=your-secret-key
LOG_LEVEL=INFO
```

### Clustering Parameters

Modify `src/config.py` to adjust:

- K-means parameters (max_iter, n_init, tol)
- K range for optimal selection (2-20)
- Data generation parameters
- File paths and directories

## 🐳 Docker Deployment

### Development

```bash
docker-compose -f docker-compose.yml up
```

### Production

```bash
# Set production environment
export FLASK_ENV=production
export SECRET_KEY=your-production-secret

# Deploy with optimizations
docker-compose -f docker-compose.prod.yml up -d
```

## 📚 Customer Segments Identified

The system identifies 6 distinct energy consumption patterns:

1. **Eco-Conscious** (15%) - Low consumption, high efficiency
2. **Average Family** (35%) - Moderate consumption, typical patterns
3. **High Consumer** (20%) - Above-average usage, large households
4. **Night Shift** (10%) - Irregular patterns, off-peak usage
5. **Elderly Retiree** (12%) - Consistent moderate consumption
6. **Business Owner** (8%) - Variable patterns, work-from-home

## 🔍 Technical Details

### Machine Learning Pipeline

1. **Data Generation**: Synthetic realistic consumption data
2. **Preprocessing**: Scaling, outlier detection, feature engineering
3. **Clustering**: K-means with optimal K determination
4. **Evaluation**: Multiple validation metrics
5. **Visualization**: Interactive PCA-based plotting

### Technology Stack

- **Backend**: Python, Flask, scikit-learn
- **Frontend**: HTML5, CSS3, JavaScript, Plotly.js
- **Database**: File-based storage (CSV, Pickle)
- **Deployment**: Docker, Docker Compose
- **Testing**: Pytest with coverage reporting

## 📊 Performance Benchmarks

- **Data Generation**: 10K customers in ~2 seconds
- **Clustering**: 50K samples in ~10 seconds
- **Visualization**: Real-time interactive charts
- **Memory Usage**: <500MB for 100K customers
- **Docker Image**: ~800MB optimized size

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the `LICENSE` file for details.

## 👥 Team

- **Energy Analytics Team** - Initial development
- **Smart Grid Solutions** - Project sponsor

## 📞 Support

For issues and questions:

- Create an issue on GitHub
- Email: <sp_mohdfaraz@outlook.com>
- Documentation: [Project Wiki](wiki-url)

## 🚀 Future Enhancements

- [ ] Real-time streaming data integration
- [ ] Advanced anomaly detection with Isolation Forest
- [ ] Time series forecasting with LSTM networks
- [ ] Multi-algorithm clustering comparison
- [ ] Cloud deployment on AWS/Azure
- [ ] Mobile-responsive dashboard
- [ ] API authentication and rate limiting
- [ ] Advanced customer profiling with external data

---

**Built with ❤️ for sustainable energy management**
