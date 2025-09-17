"""
Data Preprocessing Module for Energy Forecasting

This module handles data cleaning, feature engineering, and preparation
for machine learning models.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging
from pathlib import Path
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnergyDataPreprocessor:
    """Preprocesses energy consumption and weather data for ML models."""
    
    def __init__(self, data_dir: str = "./data"):
        """Initialize the preprocessor.
        
        Args:
            data_dir: Directory containing the data files
        """
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self, filename: str = "energy_weather_combined.csv") -> pd.DataFrame:
        """Load the combined energy and weather dataset.
        
        Args:
            filename: Name of the data file
            
        Returns:
            DataFrame with the loaded data
        """
        file_path = self.processed_dir / filename
        logger.info(f"Loading data from {file_path}")
        
        df = pd.read_csv(file_path)
        df['datetime'] = pd.to_datetime(df['datetime'])
        
        logger.info(f"Loaded data shape: {df.shape}")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean the data by handling missing values and outliers.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning data...")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.info(f"Found missing values:\n{missing_counts[missing_counts > 0]}")
            
            # Impute missing values
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            if len(numeric_columns) > 0:
                imputer = SimpleImputer(strategy='median')
                df[numeric_columns] = imputer.fit_transform(df[numeric_columns])
        
        # Remove outliers using IQR method
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col != 'datetime' and col != 'is_holiday':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers_before = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
                df[col] = np.clip(df[col], lower_bound, upper_bound)
                
                if outliers_before > 0:
                    logger.info(f"Clipped {outliers_before} outliers in {col}")
        
        logger.info(f"Data after cleaning: {df.shape}")
        return df
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features from datetime column.
        
        Args:
            df: Input DataFrame with datetime column
            
        Returns:
            DataFrame with additional time features
        """
        logger.info("Creating time features...")
        
        # Extract time components
        df['year'] = df['datetime'].dt.year
        df['month'] = df['datetime'].dt.month
        df['day'] = df['datetime'].dt.day
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['day_of_year'] = df['datetime'].dt.dayofyear
        df['week_of_year'] = df['datetime'].dt.isocalendar().week
        df['quarter'] = df['datetime'].dt.quarter
        
        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
        
        # Binary features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_business_hour'] = ((df['hour'] >= 9) & (df['hour'] <= 17) & (df['day_of_week'] < 5)).astype(int)
        df['is_peak_hour'] = ((df['hour'] >= 17) & (df['hour'] <= 21)).astype(int)
        df['is_summer'] = ((df['month'] >= 6) & (df['month'] <= 8)).astype(int)
        df['is_winter'] = ((df['month'] == 12) | (df['month'] <= 2)).astype(int)
        
        logger.info(f"Created time features. New shape: {df.shape}")
        return df
    
    def create_lag_features(self, df: pd.DataFrame, 
                           target_col: str = 'energy_consumption_mwh',
                           lags: List[int] = [1, 2, 3, 6, 12, 24, 48, 168]) -> pd.DataFrame:
        """Create lag features for time series modeling.
        
        Args:
            df: Input DataFrame
            target_col: Target column to create lags for
            lags: List of lag periods (in hours)
            
        Returns:
            DataFrame with lag features
        """
        logger.info("Creating lag features...")
        
        # Sort by datetime to ensure proper ordering
        df = df.sort_values('datetime').reset_index(drop=True)
        
        # Create lag features
        for lag in lags:
            df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
        # Create rolling statistics
        windows = [6, 12, 24, 48, 168]  # 6h, 12h, 1d, 2d, 1w
        for window in windows:
            df[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
            df[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(window=window).std()
            df[f'{target_col}_rolling_min_{window}'] = df[target_col].rolling(window=window).min()
            df[f'{target_col}_rolling_max_{window}'] = df[target_col].rolling(window=window).max()
        
        # Create difference features
        df[f'{target_col}_diff_1'] = df[target_col].diff(1)
        df[f'{target_col}_diff_24'] = df[target_col].diff(24)
        df[f'{target_col}_diff_168'] = df[target_col].diff(168)
        
        logger.info(f"Created lag features. New shape: {df.shape}")
        return df
    
    def create_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create additional weather-based features.
        
        Args:
            df: Input DataFrame with weather data
            
        Returns:
            DataFrame with additional weather features
        """
        logger.info("Creating weather features...")
        
        # Temperature-based features
        if 'temperature' in df.columns:
            df['temperature_squared'] = df['temperature'] ** 2
            df['temperature_cooling_degree'] = np.maximum(0, df['temperature'] - 18)
            df['temperature_heating_degree'] = np.maximum(0, 18 - df['temperature'])
        
        # Humidity-based features
        if 'humidity' in df.columns:
            df['humidity_comfort_index'] = np.where(
                (df['humidity'] >= 30) & (df['humidity'] <= 60), 1, 0
            )
        
        # Wind chill effect (simplified)
        if 'temperature' in df.columns and 'wind_speed' in df.columns:
            df['wind_chill'] = 13.12 + 0.6215 * df['temperature'] - 11.37 * (df['wind_speed'] ** 0.16) + 0.3965 * df['temperature'] * (df['wind_speed'] ** 0.16)
        
        # Interaction features
        if 'temperature' in df.columns and 'humidity' in df.columns:
            df['temp_humidity_interaction'] = df['temperature'] * df['humidity']
        
        logger.info(f"Created weather features. New shape: {df.shape}")
        return df
    
    def prepare_features_target(self, df: pd.DataFrame, 
                              target_col: str = 'energy_consumption_mwh') -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for modeling.
        
        Args:
            df: Input DataFrame
            target_col: Target column name
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        logger.info("Preparing features and target...")
        
        # Define feature columns (exclude target and datetime)
        exclude_cols = [target_col, 'datetime']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Prepare features and target
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Remove rows with NaN values (from lag features)
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[mask]
        y = y[mask]
        
        logger.info(f"Final feature matrix shape: {X.shape}")
        logger.info(f"Final target shape: {y.shape}")
        logger.info(f"Features: {list(X.columns)}")
        
        return X, y
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Scale features using StandardScaler.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            Tuple of scaled (X_train, X_test)
        """
        logger.info("Scaling features...")
        
        # Fit scaler on training data and transform both sets
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        logger.info("Feature scaling completed")
        return X_train_scaled, X_test_scaled

def main():
    """Main preprocessing pipeline."""
    logger.info("Starting data preprocessing pipeline...")
    
    # Initialize preprocessor
    preprocessor = EnergyDataPreprocessor()
    
    # Load data
    df = preprocessor.load_data()
    
    # Clean data
    df = preprocessor.clean_data(df)
    
    # Create features
    df = preprocessor.create_time_features(df)
    df = preprocessor.create_weather_features(df)
    df = preprocessor.create_lag_features(df)
    
    # Save preprocessed data
    output_path = preprocessor.processed_dir / "energy_data_preprocessed.csv"
    df.to_csv(output_path, index=False)
    
    logger.info(f"Preprocessing completed. Saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*50)
    print("PREPROCESSING SUMMARY")
    print("="*50)
    print(f"Final dataset shape: {df.shape}")
    print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"Features created: {df.shape[1] - 2}")  # Exclude datetime and target
    print("\nFeature categories:")
    
    time_features = [col for col in df.columns if any(x in col for x in ['hour', 'day', 'month', 'year', 'week', 'quarter', 'sin', 'cos', 'is_'])]
    lag_features = [col for col in df.columns if 'lag' in col or 'rolling' in col or 'diff' in col]
    weather_features = [col for col in df.columns if any(x in col for x in ['temperature', 'humidity', 'wind', 'pressure', 'precipitation', 'cloud'])]
    
    print(f"  - Time features: {len(time_features)}")
    print(f"  - Lag features: {len(lag_features)}")
    print(f"  - Weather features: {len(weather_features)}")

if __name__ == "__main__":
    main()