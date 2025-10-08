# Contributing to Energy Consumption Clustering

Thank you for your interest in contributing to the Energy Consumption Clustering project! This document provides guidelines and information for contributors.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Contribution Workflow](#contribution-workflow)
- [Coding Standards](#coding-standards)
- [Testing Guidelines](#testing-guidelines)
- [Documentation](#documentation)
- [Pull Request Process](#pull-request-process)
- [Issue Reporting](#issue-reporting)
- [Community](#community)

## Code of Conduct

This project adheres to a code of conduct that we expect all contributors to follow. Please be respectful, inclusive, and constructive in all interactions.

### Our Standards

- **Be Respectful**: Treat all community members with respect and kindness
- **Be Inclusive**: Welcome contributions from people of all backgrounds and experience levels
- **Be Constructive**: Focus on what is best for the community and project
- **Be Patient**: Remember that everyone is learning and growing
- **Be Professional**: Maintain professionalism in all communications

## Getting Started

### Prerequisites

- Python 3.9+ 
- Git
- Virtual environment tool (venv, conda, or similar)
- Basic knowledge of Flask, scikit-learn, and data analysis

### Fork and Clone

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/your-username/energy-consumption-clustering.git
   cd energy-consumption-clustering
   ```

3. Add the original repository as upstream:
   ```bash
   git remote add upstream https://github.com/energy-analytics/energy-consumption-clustering.git
   ```

## Development Setup

### Environment Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install development dependencies:
   ```bash
   pip install -r requirements-dev.txt
   pip install -e .
   ```

3. Set up pre-commit hooks:
   ```bash
   pre-commit install
   ```

4. Copy and configure environment variables:
   ```bash
   cp .env.example .env
   # Edit .env with your local settings
   ```

### Verify Installation

Run the test suite to ensure everything is working:
```bash
pytest
```

Start the development server:
```bash
python run.py
```

Visit `http://localhost:5000` to verify the application is running.

## Contribution Workflow

### 1. Create a Branch

Create a feature branch for your work:
```bash
git checkout -b feature/your-feature-name
```

Branch naming conventions:
- `feature/description` - New features
- `bugfix/description` - Bug fixes
- `docs/description` - Documentation updates
- `refactor/description` - Code refactoring
- `test/description` - Test improvements

### 2. Make Changes

- Write clean, readable code following our coding standards
- Add tests for new functionality
- Update documentation as needed
- Follow the existing code structure and patterns

### 3. Commit Changes

Write clear, descriptive commit messages:
```bash
git add .
git commit -m "feat: add advanced feature engineering pipeline

- Implement ratio and interaction feature generation
- Add feature selection using multiple methods
- Include clustering-based importance scoring
- Add comprehensive evaluation metrics

Closes #123"
```

Commit message format:
- `feat:` - New features
- `fix:` - Bug fixes
- `docs:` - Documentation changes
- `style:` - Code style changes
- `refactor:` - Code refactoring
- `test:` - Test additions/modifications
- `chore:` - Maintenance tasks

### 4. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Create a pull request on GitHub with:
- Clear title and description
- Reference to related issues
- Screenshots for UI changes
- Testing instructions

## Coding Standards

### Python Style Guide

We follow PEP 8 with some modifications:

- **Line Length**: 100 characters (not 79)
- **Imports**: Use absolute imports, group by standard library, third-party, local
- **Docstrings**: Use Google-style docstrings for all public functions/classes
- **Type Hints**: Use type hints for function signatures
- **Naming**: 
  - Functions and variables: `snake_case`
  - Classes: `PascalCase`
  - Constants: `UPPER_SNAKE_CASE`

### Code Quality Tools

We use several tools to maintain code quality:

```bash
# Format code
black .
isort .

# Check style
flake8

# Type checking
mypy src/

# Security checks
bandit -r src/
```

### Example Code Structure

```python
"""
Module docstring explaining the purpose and usage.
"""

from typing import Dict, List, Optional, Union
import logging

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


class EnergyClusterer:
    """
    Energy consumption clustering class.
    
    Args:
        n_clusters: Number of clusters to create
        random_state: Random state for reproducibility
        
    Example:
        >>> clusterer = EnergyClusterer(n_clusters=5)
        >>> labels = clusterer.fit_predict(data)
    """
    
    def __init__(self, n_clusters: int = 5, random_state: int = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self._model: Optional[KMeans] = None
    
    def fit_predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit the model and predict cluster labels.
        
        Args:
            X: Feature matrix with shape (n_samples, n_features)
            
        Returns:
            Cluster labels with shape (n_samples,)
            
        Raises:
            ValueError: If input data is invalid
        """
        if X.empty:
            raise ValueError("Input data cannot be empty")
        
        logger.info(f"Fitting clustering model with {self.n_clusters} clusters")
        
        self._model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )
        
        return self._model.fit_predict(X)
```

## Testing Guidelines

### Test Structure

We use pytest for testing with the following structure:

```
tests/
├── conftest.py              # Shared fixtures
├── unit/                    # Unit tests
│   ├── test_data_generator.py
│   ├── test_clustering.py
│   └── test_preprocessing.py
├── integration/             # Integration tests
│   ├── test_api_endpoints.py
│   └── test_full_pipeline.py
└── fixtures/                # Test data files
    └── sample_data.csv
```

### Writing Tests

```python
import pytest
import pandas as pd
from src.clustering import EnergyClusterer


class TestEnergyClusterer:
    """Test cases for EnergyClusterer class."""
    
    def test_init_default_parameters(self):
        """Test initialization with default parameters."""
        clusterer = EnergyClusterer()
        assert clusterer.n_clusters == 5
        assert clusterer.random_state == 42
    
    def test_fit_predict_valid_data(self, sample_energy_data):
        """Test fit_predict with valid data."""
        clusterer = EnergyClusterer(n_clusters=3)
        labels = clusterer.fit_predict(sample_energy_data)
        
        assert len(labels) == len(sample_energy_data)
        assert len(set(labels)) <= 3
        assert all(isinstance(label, (int, np.integer)) for label in labels)
    
    def test_fit_predict_empty_data(self):
        """Test fit_predict with empty data raises ValueError."""
        clusterer = EnergyClusterer()
        empty_df = pd.DataFrame()
        
        with pytest.raises(ValueError, match="Input data cannot be empty"):
            clusterer.fit_predict(empty_df)
    
    @pytest.mark.parametrize("n_clusters", [2, 5, 10])
    def test_different_cluster_counts(self, sample_energy_data, n_clusters):
        """Test clustering with different cluster counts."""
        clusterer = EnergyClusterer(n_clusters=n_clusters)
        labels = clusterer.fit_predict(sample_energy_data)
        
        unique_labels = len(set(labels))
        assert unique_labels <= n_clusters
```

### Test Fixtures

Define reusable test data in `conftest.py`:

```python
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_energy_data():
    """Generate sample energy consumption data for testing."""
    np.random.seed(42)
    
    data = pd.DataFrame({
        'monthly_consumption_kwh': np.random.normal(300, 100, 1000),
        'annual_income': np.random.normal(60000, 20000, 1000),
        'household_size': np.random.randint(1, 6, 1000),
        'customer_age': np.random.randint(25, 70, 1000),
        'has_solar_panels': np.random.choice([True, False], 1000),
        'has_electric_vehicle': np.random.choice([True, False], 1000),
    })
    
    return data


@pytest.fixture
def mock_trained_model():
    """Mock trained clustering model."""
    from unittest.mock import MagicMock
    
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 2, 0, 1])
    model.n_clusters = 3
    
    return model
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test categories
pytest -m "unit"
pytest -m "integration"
pytest -m "not slow"

# Run tests in parallel
pytest -n auto

# Run tests with detailed output
pytest -v --tb=long
```

### Test Markers

Use markers to categorize tests:

```python
@pytest.mark.unit
def test_data_validation():
    """Unit test for data validation."""
    pass

@pytest.mark.integration
def test_full_clustering_pipeline():
    """Integration test for complete pipeline."""
    pass

@pytest.mark.slow
def test_large_dataset_clustering():
    """Slow test with large dataset."""
    pass

@pytest.mark.api
def test_clustering_endpoint():
    """API endpoint test."""
    pass
```

## Documentation

### Docstring Format

Use Google-style docstrings:

```python
def calculate_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calculate the silhouette score for clustering results.
    
    The silhouette score measures how similar an object is to its own cluster 
    compared to other clusters. Values range from -1 to 1, where higher 
    values indicate better clustering.
    
    Args:
        X: Feature matrix with shape (n_samples, n_features)
        labels: Cluster labels with shape (n_samples,)
        
    Returns:
        Silhouette score between -1 and 1
        
    Raises:
        ValueError: If X and labels have different lengths
        
    Example:
        >>> X = np.random.rand(100, 4)
        >>> labels = np.random.randint(0, 3, 100)
        >>> score = calculate_silhouette_score(X, labels)
        >>> print(f"Silhouette score: {score:.3f}")
    """
```

### README Updates

When adding new features, update the README.md:
- Add to feature list
- Update installation instructions if needed
- Add usage examples
- Update API documentation

### Code Comments

```python
# Good: Explain why, not what
# Use robust scaling to handle outliers in income data
scaler = RobustScaler()

# Bad: Explains what the code does (obvious)
# Create a RobustScaler object
scaler = RobustScaler()
```

## Pull Request Process

### Before Submitting

1. **Test your changes**: Ensure all tests pass
   ```bash
   pytest
   ```

2. **Check code quality**: Run linting and formatting
   ```bash
   black .
   isort .
   flake8
   ```

3. **Update documentation**: Add docstrings, update README if needed

4. **Create/update tests**: Ensure your changes are tested

5. **Update CHANGELOG**: Add your changes to CHANGELOG.md

### Pull Request Template

Use this template for your PR description:

```markdown
## Description
Brief description of changes made.

## Type of Change
- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)  
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update

## Testing
Describe the tests you ran to verify your changes:
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] Manual testing performed

## Screenshots (if applicable)
Add screenshots to help explain your changes.

## Checklist
- [ ] My code follows the style guidelines of this project
- [ ] I have performed a self-review of my own code
- [ ] I have commented my code, particularly in hard-to-understand areas
- [ ] I have made corresponding changes to the documentation
- [ ] My changes generate no new warnings
- [ ] I have added tests that prove my fix is effective or that my feature works
- [ ] New and existing unit tests pass locally with my changes
```

### Review Process

1. **Automated Checks**: CI/CD pipeline runs automatically
2. **Code Review**: Maintainers review code for quality and standards
3. **Testing**: Reviewers may test functionality manually
4. **Approval**: At least one maintainer approval required
5. **Merge**: Squash and merge after approval

## Issue Reporting

### Bug Reports

Use the bug report template:

```markdown
**Describe the bug**
A clear and concise description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Go to '...'
2. Click on '....'
3. Scroll down to '....'
4. See error

**Expected behavior**
A clear and concise description of what you expected to happen.

**Screenshots**
If applicable, add screenshots to help explain your problem.

**Environment:**
 - OS: [e.g. Windows, macOS, Linux]
 - Python version: [e.g. 3.9.0]
 - Package version: [e.g. 1.0.0]
 - Browser [if applicable]: [e.g. chrome, safari]

**Additional context**
Add any other context about the problem here.
```

### Feature Requests

Use the feature request template:

```markdown
**Is your feature request related to a problem? Please describe.**
A clear and concise description of what the problem is.

**Describe the solution you'd like**
A clear and concise description of what you want to happen.

**Describe alternatives you've considered**
A clear and concise description of any alternative solutions or features you've considered.

**Additional context**
Add any other context or screenshots about the feature request here.
```

### Security Issues

For security vulnerabilities, please email security@energyanalytics.com instead of creating a public issue.

## Community

### Communication Channels

- **GitHub Issues**: Bug reports and feature requests
- **GitHub Discussions**: General questions and discussions
- **Email**: security@energyanalytics.com for security issues

### Getting Help

1. **Check Documentation**: README, docstrings, and examples
2. **Search Issues**: Look for existing solutions
3. **Ask Questions**: Create a discussion or issue
4. **Join Community**: Participate in discussions

### Recognition

Contributors will be recognized in:
- CONTRIBUTORS.md file
- Release notes
- Annual contributor highlights

Thank you for contributing to Energy Consumption Clustering! 🚀

---

**Questions?** Feel free to reach out through GitHub issues or discussions.