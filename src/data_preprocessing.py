"""
Data Preprocessing Pipeline for Energy Consumption Clustering
Handles data cleaning, feature engineering, and transformation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer, KNNImputer
from typing import Tuple, List, Dict, Optional, Any
import logging
from src.utils import Logger, FileManager, DataValidator, timer, error_handler

class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline
    Handles missing values, outliers, feature engineering, and scaling
    """

    def __init__(self, scaling_method: str = 'standard', random_state: int = 42):
        """
        Initialize preprocessor

        Args:
            scaling_method: 'standard', 'robust', or 'minmax'
            random_state: Random state for reproducibility
        """
        self.scaling_method = scaling_method
        self.random_state = random_state
        self.logger = Logger.setup_logger(__name__)

        # Initialize scalers
        self.scaler_mapping = {
            'standard': StandardScaler(),
            'robust': RobustScaler(),
            'minmax': MinMaxScaler()
        }
        self.scaler = self.scaler_mapping.get(scaling_method, StandardScaler())

        # Initialize other transformers
        self.pca = None
        self.imputer = None

        # Feature lists
        self.numeric_features = []
        self.categorical_features = []
        self.feature_columns = []

        # Preprocessing parameters
        self.outlier_threshold = 1.5  # IQR multiplier
        self.missing_threshold = 0.5  # Drop columns with >50% missing

    @timer
    @error_handler
    def fit_transform(self, 
                     df: pd.DataFrame, 
                     target_features: Optional[List[str]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Fit preprocessing pipeline and transform data

        Args:
            df: Input DataFrame
            target_features: Specific features to use for clustering

        Returns:
            Tuple of (transformed_features, preprocessing_info)
        """
        self.logger.info(f"Starting preprocessing for DataFrame with shape {df.shape}")

        # Validate input data
        preprocessing_info = {
            'original_shape': df.shape,
            'steps_applied': [],
            'feature_info': {},
            'outliers_removed': 0,
            'missing_values_handled': {},
            'feature_engineering': {}
        }

        # Step 1: Initial data validation
        validation_report = DataValidator.validate_dataframe(
            df, ['customer_id', 'monthly_consumption_kwh']
        )
        if not validation_report['is_valid']:
            raise ValueError(f"Data validation failed: {validation_report['errors']}")

        # Step 2: Feature selection and engineering
        df_processed = self._feature_engineering(df.copy())
        preprocessing_info['steps_applied'].append('feature_engineering')

        # Step 3: Handle missing values
        df_processed, missing_info = self._handle_missing_values(df_processed)
        preprocessing_info['missing_values_handled'] = missing_info
        preprocessing_info['steps_applied'].append('missing_value_imputation')

        # Step 4: Outlier detection and handling
        df_processed, outlier_count = self._handle_outliers(df_processed)
        preprocessing_info['outliers_removed'] = outlier_count
        preprocessing_info['steps_applied'].append('outlier_handling')

        # Step 5: Feature selection for clustering
        if target_features:
            feature_columns = [col for col in target_features if col in df_processed.columns]
        else:
            feature_columns = self._select_clustering_features(df_processed)

        self.feature_columns = feature_columns
        preprocessing_info['feature_info']['selected_features'] = feature_columns
        preprocessing_info['feature_info']['n_features'] = len(feature_columns)

        # Step 6: Extract features for clustering
        X = df_processed[feature_columns].copy()

        # Step 7: Scale features
        X_scaled = self.scaler.fit_transform(X)
        preprocessing_info['steps_applied'].append(f'{self.scaling_method}_scaling')

        # Step 8: Dimensionality analysis (optional PCA)
        pca_info = self._analyze_dimensionality(X_scaled)
        preprocessing_info['feature_info']['pca_analysis'] = pca_info

        preprocessing_info['final_shape'] = X_scaled.shape
        self.logger.info(f"Preprocessing completed. Final shape: {X_scaled.shape}")

        return X_scaled, preprocessing_info

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted preprocessor"""
        if not self.feature_columns:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")

        # Apply same preprocessing steps
        df_processed = self._feature_engineering(df.copy())
        df_processed = self._handle_missing_values(df_processed, fit=False)[0]

        # Select features
        X = df_processed[self.feature_columns].copy()

        # Scale features
        X_scaled = self.scaler.transform(X)

        return X_scaled

    def _feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new features for better clustering"""
        self.logger.info("Applying feature engineering")

        # Consumption-based features
        if 'monthly_consumption_kwh' in df.columns:
            # Log transformation for skewed consumption data
            df['log_consumption'] = np.log1p(df['monthly_consumption_kwh'])

            # Consumption categories
            df['consumption_category'] = pd.cut(
                df['monthly_consumption_kwh'],
                bins=[0, 150, 300, 500, float('inf')],
                labels=['Low', 'Medium', 'High', 'Very High']
            )

        # Ratio-based features (if columns exist)
        ratio_features = {
            'peak_to_avg_ratio': ('peak_hour_consumption', 'average_daily_consumption'),
            'weekend_to_weekday_ratio': ('weekend_consumption', 'weekday_consumption'),
            'max_to_min_ratio': ('max_daily_consumption', 'min_daily_consumption')
        }

        for ratio_name, (num_col, den_col) in ratio_features.items():
            if num_col in df.columns and den_col in df.columns:
                df[f'{ratio_name}_engineered'] = df[num_col] / (df[den_col] + 1e-8)

        # Temporal features
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df['quarter'] = df['date'].dt.quarter
            df['is_holiday_season'] = ((df['date'].dt.month == 12) | 
                                     (df['date'].dt.month == 1)).astype(int)

        # Customer demographic features
        if 'annual_income' in df.columns and 'household_size' in df.columns:
            df['income_per_person'] = df['annual_income'] / df['household_size']

        # Efficiency metrics
        if all(col in df.columns for col in ['monthly_consumption_kwh', 'annual_income', 'household_size']):
            df['consumption_per_income'] = df['monthly_consumption_kwh'] / (df['annual_income'] / 12)
            df['consumption_per_person'] = df['monthly_consumption_kwh'] / df['household_size']

        # Property-based features
        if 'property_type' in df.columns:
            # One-hot encoding for property types
            property_dummies = pd.get_dummies(df['property_type'], prefix='property')
            df = pd.concat([df, property_dummies], axis=1)

        # Age-based features
        if 'customer_age' in df.columns:
            df['age_group'] = pd.cut(
                df['customer_age'],
                bins=[0, 30, 45, 60, 100],
                labels=['Young', 'Middle', 'Senior', 'Elderly']
            )
            age_dummies = pd.get_dummies(df['age_group'], prefix='age')
            df = pd.concat([df, age_dummies], axis=1)

        self.logger.info(f"Feature engineering completed. New shape: {df.shape}")
        return df

    def _handle_missing_values(self, df: pd.DataFrame, fit: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """Handle missing values using various strategies"""
        self.logger.info("Handling missing values")

        missing_info = {}
        df_processed = df.copy()

        # Identify columns with missing values
        missing_counts = df_processed.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0].index.tolist()

        if not missing_cols:
            return df_processed, {'strategy': 'no_missing_values'}

        # Drop columns with too many missing values
        high_missing_cols = missing_counts[missing_counts > len(df) * self.missing_threshold].index.tolist()
        if high_missing_cols:
            df_processed = df_processed.drop(columns=high_missing_cols)
            missing_info['dropped_columns'] = high_missing_cols

        # Separate numeric and categorical columns
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns.tolist()

        # Handle numeric missing values
        numeric_missing = [col for col in numeric_cols if df_processed[col].isnull().any()]
        if numeric_missing:
            if fit:
                self.numeric_imputer = KNNImputer(n_neighbors=5)
                df_processed[numeric_missing] = self.numeric_imputer.fit_transform(df_processed[numeric_missing])
            else:
                if hasattr(self, 'numeric_imputer'):
                    df_processed[numeric_missing] = self.numeric_imputer.transform(df_processed[numeric_missing])
            missing_info['numeric_strategy'] = 'KNN_imputation'

        # Handle categorical missing values
        categorical_missing = [col for col in categorical_cols if df_processed[col].isnull().any()]
        if categorical_missing:
            for col in categorical_missing:
                mode_value = df_processed[col].mode().iloc[0] if not df_processed[col].mode().empty else 'Unknown'
                df_processed[col].fillna(mode_value, inplace=True)
            missing_info['categorical_strategy'] = 'mode_imputation'

        return df_processed, missing_info

    def _handle_outliers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """Detect and handle outliers using IQR method"""
        self.logger.info("Handling outliers")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        outlier_indices = set()

        for col in numeric_cols:
            if col in ['customer_id', 'year', 'month']:  # Skip ID and time columns
                continue

            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - self.outlier_threshold * IQR
            upper_bound = Q3 + self.outlier_threshold * IQR

            col_outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index
            outlier_indices.update(col_outliers)

        # Remove outliers
        initial_count = len(df)
        df_cleaned = df.drop(index=outlier_indices)
        outliers_removed = initial_count - len(df_cleaned)

        self.logger.info(f"Removed {outliers_removed} outlier records")
        return df_cleaned, outliers_removed

    def _select_clustering_features(self, df: pd.DataFrame) -> List[str]:
        """Select relevant features for clustering"""
        # Priority features for energy consumption clustering
        priority_features = [
            'monthly_consumption_kwh', 'log_consumption',
            'peak_hour_consumption', 'off_peak_consumption',
            'weekend_consumption', 'weekday_consumption',
            'average_daily_consumption', 'max_daily_consumption',
            'peak_to_avg_ratio', 'weekend_to_weekday_ratio',
            'consumption_per_person', 'consumption_per_income',
            'household_size', 'annual_income', 'customer_age'
        ]

        # Add property type dummies if they exist
        property_cols = [col for col in df.columns if col.startswith('property_')]
        priority_features.extend(property_cols)

        # Add age group dummies if they exist
        age_cols = [col for col in df.columns if col.startswith('age_')]
        priority_features.extend(age_cols)

        # Binary features
        binary_features = ['has_solar_numeric', 'has_ev_numeric', 'is_summer', 'is_winter']
        priority_features.extend(binary_features)

        # Filter features that actually exist in the DataFrame
        available_features = [feat for feat in priority_features if feat in df.columns]

        # Remove features with low variance
        numeric_features = df[available_features].select_dtypes(include=[np.number]).columns.tolist()
        low_variance_features = []

        for feature in numeric_features:
            if df[feature].var() < 1e-6:  # Very low variance
                low_variance_features.append(feature)

        final_features = [feat for feat in available_features if feat not in low_variance_features]

        self.logger.info(f"Selected {len(final_features)} features for clustering")
        return final_features

    def _analyze_dimensionality(self, X: np.ndarray) -> Dict[str, Any]:
        """Analyze dimensionality and determine if PCA is beneficial"""
        n_components = min(X.shape[1], 10)  # Analyze up to 10 components

        pca_temp = PCA(n_components=n_components, random_state=self.random_state)
        pca_temp.fit(X)

        cumulative_variance = np.cumsum(pca_temp.explained_variance_ratio_)

        # Find number of components for 90% and 95% variance
        n_90 = np.argmax(cumulative_variance >= 0.90) + 1
        n_95 = np.argmax(cumulative_variance >= 0.95) + 1

        return {
            'original_dimensions': X.shape[1],
            'explained_variance_ratio': pca_temp.explained_variance_ratio_.tolist(),
            'cumulative_variance': cumulative_variance.tolist(),
            'n_components_90_variance': n_90,
            'n_components_95_variance': n_95,
            'recommended_pca': n_95 < X.shape[1] * 0.7  # Recommend if significant reduction
        }

    def apply_pca(self, X: np.ndarray, n_components: Optional[int] = None, 
                  variance_threshold: float = 0.95) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply PCA transformation"""
        if n_components is None:
            # Determine components based on variance threshold
            pca_temp = PCA(random_state=self.random_state)
            pca_temp.fit(X)
            cumulative_variance = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components = np.argmax(cumulative_variance >= variance_threshold) + 1

        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        X_pca = self.pca.fit_transform(X)

        pca_info = {
            'n_components': n_components,
            'explained_variance_ratio': self.pca.explained_variance_ratio_.tolist(),
            'total_variance_explained': sum(self.pca.explained_variance_ratio_),
            'original_dimensions': X.shape[1],
            'reduced_dimensions': X_pca.shape[1]
        }

        return X_pca, pca_info

    def get_feature_names(self) -> List[str]:
        """Get names of features used for clustering"""
        return self.feature_columns

    def save_preprocessor(self, filepath: str) -> bool:
        """Save fitted preprocessor"""
        preprocessor_data = {
            'scaler': self.scaler,
            'pca': self.pca,
            'feature_columns': self.feature_columns,
            'scaling_method': self.scaling_method,
            'numeric_imputer': getattr(self, 'numeric_imputer', None)
        }
        return FileManager.save_pickle(preprocessor_data, filepath)

    def load_preprocessor(self, filepath: str) -> bool:
        """Load previously fitted preprocessor"""
        preprocessor_data = FileManager.load_pickle(filepath)
        if preprocessor_data:
            self.scaler = preprocessor_data['scaler']
            self.pca = preprocessor_data.get('pca')
            self.feature_columns = preprocessor_data['feature_columns']
            self.scaling_method = preprocessor_data['scaling_method']
            if preprocessor_data.get('numeric_imputer'):
                self.numeric_imputer = preprocessor_data['numeric_imputer']
            return True
        return False

# Example usage
if __name__ == "__main__":
    # This would typically be run with actual data
    pass
