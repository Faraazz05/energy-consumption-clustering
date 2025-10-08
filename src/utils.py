"""
Utility functions for Energy Consumption Clustering
Common helper functions used across the application
"""

import os
import logging
import pickle
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union
import pandas as pd
import numpy as np

class Logger:
    """Centralized logging utility"""

    @staticmethod
    def setup_logger(name: str, log_file: Optional[str] = None, level: str = 'INFO') -> logging.Logger:
        """Setup logger with file and console handlers"""
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper()))

        # Avoid duplicate handlers
        if logger.handlers:
            return logger

        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        return logger

class FileManager:
    """File I/O operations manager"""

    @staticmethod
    def save_pickle(obj: Any, filepath: Union[str, Path]) -> bool:
        """Save object as pickle file"""
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(obj, f)
            return True
        except Exception as e:
            logging.error(f"Error saving pickle file {filepath}: {e}")
            return False

    @staticmethod
    def load_pickle(filepath: Union[str, Path]) -> Optional[Any]:
        """Load object from pickle file"""
        try:
            with open(filepath, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            logging.error(f"Error loading pickle file {filepath}: {e}")
            return None

    @staticmethod
    def save_json(data: Dict, filepath: Union[str, Path]) -> bool:
        """Save dictionary as JSON file"""
        try:
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=4, default=str)
            return True
        except Exception as e:
            logging.error(f"Error saving JSON file {filepath}: {e}")
            return False

    @staticmethod
    def load_json(filepath: Union[str, Path]) -> Optional[Dict]:
        """Load dictionary from JSON file"""
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Error loading JSON file {filepath}: {e}")
            return None

    @staticmethod
    def save_csv(df: pd.DataFrame, filepath: Union[str, Path]) -> bool:
        """Save DataFrame as CSV file"""
        try:
            df.to_csv(filepath, index=False)
            return True
        except Exception as e:
            logging.error(f"Error saving CSV file {filepath}: {e}")
            return False

    @staticmethod
    def load_csv(filepath: Union[str, Path]) -> Optional[pd.DataFrame]:
        """Load DataFrame from CSV file"""
        try:
            return pd.read_csv(filepath)
        except Exception as e:
            logging.error(f"Error loading CSV file {filepath}: {e}")
            return None

class DataValidator:
    """Data validation utilities"""

    @staticmethod
    def validate_dataframe(df: pd.DataFrame, required_columns: list) -> Dict[str, Any]:
        """Validate DataFrame structure and content"""
        validation_report = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }

        # Check required columns
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            validation_report['is_valid'] = False
            validation_report['errors'].append(f"Missing columns: {missing_cols}")

        # Check for empty DataFrame
        if df.empty:
            validation_report['is_valid'] = False
            validation_report['errors'].append("DataFrame is empty")
            return validation_report

        # Check for duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            validation_report['warnings'].append(f"Found {duplicates} duplicate rows")

        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.any():
            validation_report['warnings'].append(f"Missing values found: {missing_values.to_dict()}")

        # Basic statistics
        validation_report['stats'] = {
            'shape': df.shape,
            'memory_usage': df.memory_usage(deep=True).sum(),
            'dtypes': df.dtypes.to_dict(),
            'duplicates': duplicates,
            'missing_values': missing_values.to_dict()
        }

        return validation_report

    @staticmethod
    def validate_numeric_columns(df: pd.DataFrame, numeric_columns: list) -> Dict[str, Any]:
        """Validate numeric columns for outliers and anomalies"""
        validation_report = {
            'outliers': {},
            'statistics': {},
            'anomalies': []
        }

        for col in numeric_columns:
            if col not in df.columns:
                continue

            col_data = df[col].dropna()
            if col_data.empty:
                continue

            # Calculate IQR for outlier detection
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]

            validation_report['outliers'][col] = {
                'count': len(outliers),
                'percentage': len(outliers) / len(col_data) * 100,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }

            validation_report['statistics'][col] = {
                'mean': col_data.mean(),
                'median': col_data.median(),
                'std': col_data.std(),
                'min': col_data.min(),
                'max': col_data.max(),
                'skewness': col_data.skew(),
                'kurtosis': col_data.kurtosis()
            }

        return validation_report

class DateTimeHelper:
    """DateTime utility functions"""

    @staticmethod
    def get_timestamp() -> str:
        """Get current timestamp as string"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    @staticmethod
    def format_datetime(dt: datetime, format_string: str = "%Y-%m-%d %H:%M:%S") -> str:
        """Format datetime object to string"""
        return dt.strftime(format_string)

    @staticmethod
    def parse_datetime(dt_string: str, format_string: str = "%Y-%m-%d %H:%M:%S") -> datetime:
        """Parse string to datetime object"""
        return datetime.strptime(dt_string, format_string)

def error_handler(func):
    """Decorator for error handling"""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logging.error(f"Error in {func.__name__}: {e}")
            raise
    return wrapper

def timer(func):
    """Decorator to measure execution time"""
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        result = func(*args, **kwargs)
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        logging.info(f"{func.__name__} executed in {execution_time:.2f} seconds")
        return result
    return wrapper
