"""
Data Collection Module for Energy Forecasting Project

This module handles downloading and initial processing of energy consumption
and weather data from various sources.
"""

import pandas as pd
import requests
import os
from datetime import datetime, timedelta
import logging
from pathlib import Path
import numpy as np
from typing import Optional, Dict, List
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnergyDataCollector:
    """Collects energy consumption data from various sources."""
    
    def __init__(self, data_dir: str = "./data"):
        """Initialize the data collector.
        
        Args:
            data_dir: Directory to save collected data
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def download_uci_energy_data(self) -> pd.DataFrame:
        """Download UCI Energy Efficiency Dataset.
        
        Returns:
            DataFrame with energy efficiency data
        """
        logger.info("Downloading UCI Energy Efficiency Dataset...")
        
        # UCI ML Repository Energy Efficiency Dataset URL
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
        
        try:
            # Download the file
            response = requests.get(url)
            response.raise_for_status()
            
            # Save to raw data directory
            file_path = self.raw_dir / "uci_energy_efficiency.xlsx"
            with open(file_path, 'wb') as f:
                f.write(response.content)
            
            # Read the Excel file
            df = pd.read_excel(file_path)
            
            # Column names for the UCI dataset
            columns = [
                'X1_Relative_Compactness', 'X2_Surface_Area', 'X3_Wall_Area',
                'X4_Roof_Area', 'X5_Overall_Height', 'X6_Orientation',
                'X7_Glazing_Area', 'X8_Glazing_Area_Distribution',
                'Y1_Heating_Load', 'Y2_Cooling_Load'
            ]
            df.columns = columns
            
            logger.info(f"Successfully downloaded UCI data: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error downloading UCI data: {e}")
            return pd.DataFrame()
    
    def generate_synthetic_consumption_data(self, 
                                          start_date: str = "2020-01-01",
                                          end_date: str = "2023-12-31") -> pd.DataFrame:
        """Generate synthetic energy consumption time series data.
        
        Args:
            start_date: Start date for the time series
            end_date: End date for the time series
            
        Returns:
            DataFrame with synthetic energy consumption data
        """
        logger.info("Generating synthetic energy consumption data...")
        
        # Create date range
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        
        # Generate base consumption pattern
        np.random.seed(42)
        n_hours = len(date_range)
        
        # Seasonal patterns
        day_of_year = date_range.dayofyear
        seasonal_pattern = 100 + 50 * np.sin(2 * np.pi * day_of_year / 365.25)
        
        # Daily patterns
        hour_of_day = date_range.hour
        daily_pattern = 20 * np.sin(2 * np.pi * (hour_of_day - 6) / 24) + 30
        
        # Weekly patterns
        day_of_week = date_range.dayofweek
        weekly_pattern = np.where(day_of_week < 5, 1.2, 0.8)  # Higher on weekdays
        
        # Base consumption
        base_consumption = seasonal_pattern + daily_pattern
        base_consumption *= weekly_pattern
        
        # Add noise and special events
        noise = np.random.normal(0, 5, n_hours)
        
        # Random spikes for special events
        spike_indices = np.random.choice(n_hours, size=int(n_hours * 0.01), replace=False)
        spikes = np.zeros(n_hours)
        spikes[spike_indices] = np.random.normal(50, 15, len(spike_indices))
        
        # Final consumption
        consumption = base_consumption + noise + spikes
        consumption = np.maximum(consumption, 10)  # Minimum consumption
        
        # Create DataFrame
        df = pd.DataFrame({
            'datetime': date_range,
            'energy_consumption_mwh': consumption,
            'temperature': 15 + 10 * np.sin(2 * np.pi * day_of_year / 365.25) + np.random.normal(0, 3, n_hours),
            'humidity': 50 + 20 * np.sin(2 * np.pi * day_of_year / 365.25 + np.pi/4) + np.random.normal(0, 5, n_hours),
            'wind_speed': np.maximum(0, 5 + np.random.normal(0, 3, n_hours)),
            'is_holiday': np.random.binomial(1, 0.02, n_hours),  # 2% chance of holiday
            'industrial_output': 80 + 20 * np.sin(2 * np.pi * day_of_year / 365.25) + np.random.normal(0, 10, n_hours)
        })
        
        # Ensure realistic ranges
        df['humidity'] = np.clip(df['humidity'], 0, 100)
        df['industrial_output'] = np.maximum(df['industrial_output'], 0)
        
        logger.info(f"Generated synthetic data: {df.shape}")
        return df

class WeatherDataCollector:
    """Collects weather data from various APIs."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize weather data collector.
        
        Args:
            api_key: OpenWeatherMap API key
        """
        self.api_key = api_key or os.getenv('OPENWEATHER_API_KEY')
        
    def get_historical_weather(self, 
                             lat: float = 51.5074, 
                             lon: float = -0.1278,
                             start_date: str = "2023-01-01",
                             end_date: str = "2023-12-31") -> pd.DataFrame:
        """Get historical weather data.
        
        Args:
            lat: Latitude
            lon: Longitude  
            start_date: Start date
            end_date: End date
            
        Returns:
            DataFrame with weather data
        """
        logger.info("Collecting historical weather data...")
        
        # For demo purposes, generate synthetic weather data
        # In production, you would use actual API calls
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        
        np.random.seed(42)
        n_hours = len(date_range)
        day_of_year = date_range.dayofyear
        
        weather_df = pd.DataFrame({
            'datetime': date_range,
            'temperature': 15 + 10 * np.sin(2 * np.pi * day_of_year / 365.25) + np.random.normal(0, 3, n_hours),
            'humidity': 50 + 20 * np.sin(2 * np.pi * day_of_year / 365.25 + np.pi/4) + np.random.normal(0, 5, n_hours),
            'pressure': 1013 + np.random.normal(0, 10, n_hours),
            'wind_speed': np.maximum(0, 5 + np.random.normal(0, 3, n_hours)),
            'wind_direction': np.random.uniform(0, 360, n_hours),
            'precipitation': np.maximum(0, np.random.exponential(0.5, n_hours) * np.random.binomial(1, 0.1, n_hours)),
            'cloud_cover': np.random.uniform(0, 100, n_hours)
        })
        
        # Ensure realistic ranges
        weather_df['humidity'] = np.clip(weather_df['humidity'], 0, 100)
        weather_df['pressure'] = np.clip(weather_df['pressure'], 950, 1050)
        
        logger.info(f"Collected weather data: {weather_df.shape}")
        return weather_df

def main():
    """Main function to collect all data."""
    logger.info("Starting data collection process...")
    
    # Initialize collectors
    energy_collector = EnergyDataCollector()
    weather_collector = WeatherDataCollector()
    
    # Collect UCI energy efficiency data
    uci_data = energy_collector.download_uci_energy_data()
    if not uci_data.empty:
        uci_data.to_csv(energy_collector.processed_dir / "uci_energy_efficiency.csv", index=False)
    
    # Generate synthetic consumption data
    consumption_data = energy_collector.generate_synthetic_consumption_data()
    consumption_data.to_csv(energy_collector.processed_dir / "energy_consumption_hourly.csv", index=False)
    
    # Collect weather data
    weather_data = weather_collector.get_historical_weather()
    weather_data.to_csv(energy_collector.processed_dir / "weather_data_hourly.csv", index=False)
    
    # Merge consumption and weather data
    merged_data = pd.merge(consumption_data, weather_data, on='datetime', how='inner', suffixes=('_energy', '_weather'))
    
    # Use energy data weather features, drop duplicated weather columns
    weather_cols_to_drop = [col for col in merged_data.columns if col.endswith('_weather')]
    merged_data = merged_data.drop(columns=weather_cols_to_drop)
    
    merged_data.to_csv(energy_collector.processed_dir / "energy_weather_combined.csv", index=False)
    
    logger.info("Data collection completed successfully!")
    logger.info(f"Files saved in: {energy_collector.processed_dir}")
    
    # Print summary statistics
    print("\n" + "="*50)
    print("DATA COLLECTION SUMMARY")
    print("="*50)
    print(f"Energy consumption data: {consumption_data.shape}")
    print(f"Weather data: {weather_data.shape}")
    print(f"Combined dataset: {merged_data.shape}")
    print(f"\nDate range: {merged_data['datetime'].min()} to {merged_data['datetime'].max()}")
    print(f"Total hours of data: {len(merged_data):,}")
    print("\nFeatures in combined dataset:")
    for col in merged_data.columns:
        print(f"  - {col}")

if __name__ == "__main__":
    main()