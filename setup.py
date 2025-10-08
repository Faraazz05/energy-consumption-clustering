#!/usr/bin/env python3
"""
Energy Consumption Clustering Package Setup
Production-ready package configuration with comprehensive metadata and dependencies.
"""

from setuptools import setup, find_packages
from pathlib import Path
import os

# Read version from file
version_file = Path(__file__).parent / "src" / "__init__.py"
version = "1.0.0"
if version_file.exists():
    with open(version_file, "r") as f:
        for line in f:
            if line.startswith("__version__"):
                version = line.split("=")[1].strip().strip('"').strip("'")
                break

# Read README for long description
readme_file = Path(__file__).parent / "README.md"
long_description = "Advanced K-means clustering application for energy consumption analysis"
if readme_file.exists():
    with open(readme_file, "r", encoding="utf-8") as f:
        long_description = f.read()

# Read requirements
def read_requirements(filename):
    """Read requirements from file"""
    req_file = Path(__file__).parent / filename
    if req_file.exists():
        with open(req_file, "r") as f:
            return [
                line.strip() 
                for line in f 
                if line.strip() and not line.startswith("#")
            ]
    return []

# Core requirements
install_requires = read_requirements("requirements.txt")

# Development requirements
dev_requires = read_requirements("requirements-dev.txt")

# Optional dependencies
extras_require = {
    "dev": dev_requires,
    "test": [
        "pytest>=7.4.0",
        "pytest-flask>=1.3.0",
        "pytest-cov>=4.1.0",
        "pytest-mock>=3.11.1",
        "pytest-xdist>=3.3.1",
        "pytest-timeout>=2.1.0",
        "coverage>=7.3.0",
        "factory-boy>=3.3.0",
        "faker>=19.0.0"
    ],
    "docs": [
        "sphinx>=7.1.0",
        "sphinx-rtd-theme>=1.3.0",
        "sphinx-autodoc-typehints>=1.24.0",
        "myst-parser>=2.0.0",
        "nbsphinx>=0.9.0"
    ],
    "visualization": [
        "plotly>=5.17.0",
        "dash>=2.14.0",
        "dash-bootstrap-components>=1.5.0",
        "kaleido>=0.2.1"
    ],
    "ml-extra": [
        "xgboost>=1.7.0",
        "lightgbm>=4.0.0",
        "optuna>=3.3.0",
        "shap>=0.42.0",
        "lime>=0.2.0"
    ],
    "deployment": [
        "gunicorn>=21.2.0",
        "docker>=6.1.0",
        "kubernetes>=27.0.0",
        "redis>=4.6.0",
        "celery>=5.3.0"
    ]
}

# All extras combined
extras_require["all"] = list(set().union(*extras_require.values()))

setup(
    name="energy-consumption-clustering",
    version=version,
    author="Energy Analytics Team",
    author_email="team@energyanalytics.com",
    description="Advanced K-means clustering for energy consumption analysis with Flask dashboard",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/energy-analytics/energy-consumption-clustering",
    project_urls={
        "Bug Tracker": "https://github.com/energy-analytics/energy-consumption-clustering/issues",
        "Documentation": "https://energy-consumption-clustering.readthedocs.io/",
        "Source Code": "https://github.com/energy-analytics/energy-consumption-clustering",
        "Changelog": "https://github.com/energy-analytics/energy-consumption-clustering/blob/main/CHANGELOG.md"
    },
    
    # Package discovery
    packages=find_packages(exclude=["tests*", "notebooks*", "docs*"]),
    package_dir={"": "."},
    
    # Include package data
    include_package_data=True,
    package_data={
        "app": [
            "templates/**/*.html",
            "static/**/*"
        ],
        "data": [
            "sample/*.csv"
        ],
        "config": [
            "*.py"
        ]
    },
    
    # Requirements
    python_requires=">=3.9",
    install_requires=install_requires,
    extras_require=extras_require,
    
    # Entry points
    entry_points={
        "console_scripts": [
            "energy-clustering=run:main",
            "energy-cluster-train=src.scripts.train_model:main",
            "energy-cluster-evaluate=src.scripts.evaluate_model:main",
            "energy-cluster-generate=src.scripts.generate_data:main"
        ],
        "flask.commands": [
            "generate-data=src.cli:generate_data_command",
            "train-model=src.cli:train_model_command",
            "evaluate-model=src.cli:evaluate_model_command"
        ]
    },
    
    # Classification
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
        "Environment :: Web Environment",
        "Framework :: Flask",
        "Natural Language :: English"
    ],
    
    # Keywords
    keywords=[
        "energy", "clustering", "machine-learning", "k-means", 
        "data-analysis", "flask", "dashboard", "visualization",
        "customer-segmentation", "energy-efficiency", "analytics"
    ],
    
    # Metadata
    license="MIT",
    platforms=["any"],
    zip_safe=False,
    
    # Testing
    test_suite="tests",
    tests_require=extras_require["test"],
    
    # Options
    options={
        "build_scripts": {
            "executable": "/usr/bin/python3"
        },
        "bdist_wheel": {
            "universal": False
        }
    }
)

# Post-install message
def print_post_install_message():
    """Print post-installation message"""
    print("""
    ⚡ Energy Consumption Clustering installed successfully! ⚡
    
    Quick Start:
    1. Copy .env.example to .env and configure
    2. Run: python run.py
    3. Open: http://localhost:5000
    
    CLI Commands:
    - energy-clustering                 # Start web application
    - energy-cluster-generate          # Generate sample data
    - energy-cluster-train             # Train clustering model
    - energy-cluster-evaluate          # Evaluate model performance
    
    Documentation: https://energy-consumption-clustering.readthedocs.io/
    Issues: https://github.com/energy-analytics/energy-consumption-clustering/issues
    """)

if __name__ == "__main__":
    setup()
    print_post_install_message()