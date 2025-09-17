"""
Utility functions for data manipulation and helper operations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

def create_train_test_split(df: pd.DataFrame, 
                           test_size: float = 0.2,
                           time_column: str = 'datetime') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create time-based train/test split.
    
    Args:
        df: Input DataFrame
        test_size: Proportion of data for testing
        time_column: Name of the time column
        
    Returns:
        Tuple of (train_df, test_df)
    """
    # Sort by time
    df_sorted = df.sort_values(time_column)
    
    # Calculate split point
    split_idx = int(len(df_sorted) * (1 - test_size))
    
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    
    logger.info(f"Train set: {train_df.shape}, Test set: {test_df.shape}")
    logger.info(f"Train period: {train_df[time_column].min()} to {train_df[time_column].max()}")
    logger.info(f"Test period: {test_df[time_column].min()} to {test_df[time_column].max()}")
    
    return train_df, test_df

def analyze_seasonality(df: pd.DataFrame, 
                       value_column: str = 'energy_consumption_mwh',
                       time_column: str = 'datetime') -> Dict:
    """Analyze seasonal patterns in the data.
    
    Args:
        df: Input DataFrame
        value_column: Column to analyze
        time_column: Time column
        
    Returns:
        Dictionary with seasonality statistics
    """
    # Create time features
    df_temp = df.copy()
    df_temp['hour'] = df_temp[time_column].dt.hour
    df_temp['day_of_week'] = df_temp[time_column].dt.dayofweek
    df_temp['month'] = df_temp[time_column].dt.month
    
    seasonality_stats = {
        'hourly_pattern': df_temp.groupby('hour')[value_column].mean().to_dict(),
        'daily_pattern': df_temp.groupby('day_of_week')[value_column].mean().to_dict(),
        'monthly_pattern': df_temp.groupby('month')[value_column].mean().to_dict(),
        'hourly_std': df_temp.groupby('hour')[value_column].std().to_dict(),
        'daily_std': df_temp.groupby('day_of_week')[value_column].std().to_dict(),
        'monthly_std': df_temp.groupby('month')[value_column].std().to_dict()
    }
    
    return seasonality_stats

def detect_anomalies(df: pd.DataFrame, 
                    value_column: str = 'energy_consumption_mwh',
                    method: str = 'iqr',
                    threshold: float = 1.5) -> pd.DataFrame:
    """Detect anomalies in energy consumption data.
    
    Args:
        df: Input DataFrame
        value_column: Column to analyze for anomalies
        method: Anomaly detection method ('iqr', 'zscore')
        threshold: Threshold for anomaly detection
        
    Returns:
        DataFrame with anomaly indicators
    """
    df_result = df.copy()
    
    if method == 'iqr':
        Q1 = df[value_column].quantile(0.25)
        Q3 = df[value_column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        df_result['is_anomaly'] = ((df[value_column] < lower_bound) | 
                                  (df[value_column] > upper_bound))
    
    elif method == 'zscore':
        z_scores = np.abs((df[value_column] - df[value_column].mean()) / df[value_column].std())
        df_result['is_anomaly'] = z_scores > threshold
    
    anomaly_count = df_result['is_anomaly'].sum()
    anomaly_percentage = (anomaly_count / len(df_result)) * 100
    
    logger.info(f"Detected {anomaly_count} anomalies ({anomaly_percentage:.2f}% of data)")
    
    return df_result

def calculate_energy_statistics(df: pd.DataFrame, 
                               value_column: str = 'energy_consumption_mwh') -> Dict:
    """Calculate comprehensive energy consumption statistics.
    
    Args:
        df: Input DataFrame
        value_column: Energy consumption column
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        'mean': df[value_column].mean(),
        'median': df[value_column].median(),
        'std': df[value_column].std(),
        'min': df[value_column].min(),
        'max': df[value_column].max(),
        'q25': df[value_column].quantile(0.25),
        'q75': df[value_column].quantile(0.75),
        'total_consumption': df[value_column].sum(),
        'peak_demand': df[value_column].max(),
        'average_daily_consumption': df.groupby(df['datetime'].dt.date)[value_column].sum().mean(),
        'peak_to_average_ratio': df[value_column].max() / df[value_column].mean()
    }
    
    return stats