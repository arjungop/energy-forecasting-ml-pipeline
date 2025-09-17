"""
Time Series Models for Energy Forecasting

This module implements advanced time series models including LSTM, GRU,
and other sequential models for energy consumption prediction.
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TimeSeriesModels:
    """Implements advanced time series models for energy forecasting."""
    
    def __init__(self, models_dir: str = "./models/saved_models"):
        """Initialize the time series models.
        
        Args:
            models_dir: Directory to save trained models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.models = {}
        self.scalers = {}
        self.results = {}
        
        # Set random seeds for reproducibility
        np.random.seed(42)
        tf.random.set_seed(42)
        
    def create_sequences(self, data: np.ndarray, sequence_length: int, 
                        target_col_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time series modeling.
        
        Args:
            data: Input data array
            sequence_length: Length of input sequences
            target_col_idx: Index of target column in data
            
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(data)):
            X_sequences.append(data[i-sequence_length:i])
            y_sequences.append(data[i, target_col_idx])
        
        return np.array(X_sequences), np.array(y_sequences)
    
    def prepare_time_series_data(self, df: pd.DataFrame, 
                               target_col: str = 'energy_consumption_mwh',
                               sequence_length: int = 24,
                               test_size: float = 0.2) -> Dict[str, Any]:
        """Prepare data for time series modeling.
        
        Args:
            df: Input DataFrame
            target_col: Target column name
            sequence_length: Length of input sequences
            test_size: Proportion for test set
            
        Returns:
            Dictionary with prepared data
        """
        # Sort by datetime
        df_sorted = df.sort_values('datetime').reset_index(drop=True)
        
        # Select features
        feature_cols = [col for col in df_sorted.columns 
                       if col not in ['datetime', target_col]]
        
        # Combine target and features
        all_cols = [target_col] + feature_cols
        data = df_sorted[all_cols].values
        
        # Scale data
        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(data)
        self.scalers['data_scaler'] = scaler
        
        # Create sequences
        X, y = self.create_sequences(data_scaled, sequence_length, target_col_idx=0)
        
        # Train/test split
        split_idx = int(len(X) * (1 - test_size))
        
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'scaler': scaler,
            'feature_names': all_cols
        }
    
    def build_lstm_model(self, input_shape: Tuple[int, int], 
                        lstm_units: List[int] = [50, 50],
                        dropout_rate: float = 0.2,
                        learning_rate: float = 0.001) -> tf.keras.Model:
        """Build LSTM model architecture.
        
        Args:
            input_shape: Shape of input data (sequence_length, n_features)
            lstm_units: List of LSTM units for each layer
            dropout_rate: Dropout rate
            learning_rate: Learning rate for optimizer
            
        Returns:
            Compiled LSTM model
        """
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(lstm_units[0], return_sequences=len(lstm_units) > 1, 
                      input_shape=input_shape))
        model.add(Dropout(dropout_rate))
        model.add(BatchNormalization())
        
        # Additional LSTM layers
        for i, units in enumerate(lstm_units[1:], 1):
            return_sequences = i < len(lstm_units) - 1
            model.add(LSTM(units, return_sequences=return_sequences))
            model.add(Dropout(dropout_rate))
            model.add(BatchNormalization())
        
        # Dense layers
        model.add(Dense(25, activation='relu'))
        model.add(Dropout(dropout_rate))
        model.add(Dense(1))
        
        # Compile model
        optimizer = Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def build_gru_model(self, input_shape: Tuple[int, int],
                       gru_units: List[int] = [50, 50],
                       dropout_rate: float = 0.2,
                       learning_rate: float = 0.001) -> tf.keras.Model:
        """Build GRU model architecture.
        
        Args:
            input_shape: Shape of input data (sequence_length, n_features)
            gru_units: List of GRU units for each layer
            dropout_rate: Dropout rate
            learning_rate: Learning rate for optimizer
            
        Returns:
            Compiled GRU model
        """
        model = Sequential()
        
        # First GRU layer
        model.add(GRU(gru_units[0], return_sequences=len(gru_units) > 1,
                     input_shape=input_shape))
        model.add(Dropout(dropout_rate))
        model.add(BatchNormalization())
        
        # Additional GRU layers
        for i, units in enumerate(gru_units[1:], 1):
            return_sequences = i < len(gru_units) - 1
            model.add(GRU(units, return_sequences=return_sequences))
            model.add(Dropout(dropout_rate))
            model.add(BatchNormalization())
        
        # Dense layers
        model.add(Dense(25, activation='relu'))
        model.add(Dropout(dropout_rate))
        model.add(Dense(1))
        
        # Compile model
        optimizer = Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def train_model(self, model: tf.keras.Model, X_train: np.ndarray, y_train: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray,
                   epochs: int = 100, batch_size: int = 32,
                   patience: int = 10) -> Dict[str, Any]:
        """Train a time series model.
        
        Args:
            model: Keras model to train
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            epochs: Maximum number of epochs
            batch_size: Batch size
            patience: Early stopping patience
            
        Returns:
            Dictionary with training results
        """
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss', patience=patience, restore_best_weights=True
        )
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_train_pred.flatten())
        test_metrics = self.calculate_metrics(y_test, y_test_pred.flatten())
        
        return {
            'model': model,
            'history': history,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_predictions': y_train_pred.flatten(),
            'test_predictions': y_test_pred.flatten()
        }
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100,
            'r2': r2_score(y_true, y_pred)
        }
        return metrics
    
    def train_lstm(self, data: Dict[str, Any], 
                  lstm_units: List[int] = [50, 50],
                  epochs: int = 100) -> Dict[str, Any]:
        """Train LSTM model.
        
        Args:
            data: Prepared time series data
            lstm_units: LSTM units configuration
            epochs: Number of training epochs
            
        Returns:
            Training results
        """
        logger.info("Training LSTM model...")
        
        # Build model
        input_shape = (data['X_train'].shape[1], data['X_train'].shape[2])
        model = self.build_lstm_model(input_shape, lstm_units)
        
        # Train model
        results = self.train_model(
            model, data['X_train'], data['y_train'],
            data['X_test'], data['y_test'], epochs=epochs
        )
        
        # Store results
        self.models['lstm'] = results['model']
        self.results['lstm'] = results
        
        logger.info(f"LSTM - Test RMSE: {results['test_metrics']['rmse']:.4f}, "
                   f"Test R²: {results['test_metrics']['r2']:.4f}")
        
        return results
    
    def train_gru(self, data: Dict[str, Any],
                 gru_units: List[int] = [50, 50],
                 epochs: int = 100) -> Dict[str, Any]:
        """Train GRU model.
        
        Args:
            data: Prepared time series data
            gru_units: GRU units configuration
            epochs: Number of training epochs
            
        Returns:
            Training results
        """
        logger.info("Training GRU model...")
        
        # Build model
        input_shape = (data['X_train'].shape[1], data['X_train'].shape[2])
        model = self.build_gru_model(input_shape, gru_units)
        
        # Train model
        results = self.train_model(
            model, data['X_train'], data['y_train'],
            data['X_test'], data['y_test'], epochs=epochs
        )
        
        # Store results
        self.models['gru'] = results['model']
        self.results['gru'] = results
        
        logger.info(f"GRU - Test RMSE: {results['test_metrics']['rmse']:.4f}, "
                   f"Test R²: {results['test_metrics']['r2']:.4f}")
        
        return results
    
    def train_all_models(self, data: Dict[str, Any], epochs: int = 100) -> Dict[str, Any]:
        """Train all time series models.
        
        Args:
            data: Prepared time series data
            epochs: Number of training epochs
            
        Returns:
            All training results
        """
        logger.info("Training all time series models...")
        
        # Train LSTM variants
        self.train_lstm(data, lstm_units=[50], epochs=epochs)  # Simple LSTM
        self.train_lstm(data, lstm_units=[50, 50], epochs=epochs)  # Deep LSTM
        
        # Train GRU variants
        self.train_gru(data, gru_units=[50], epochs=epochs)  # Simple GRU
        self.train_gru(data, gru_units=[50, 50], epochs=epochs)  # Deep GRU
        
        return self.results
    
    def compare_models(self) -> pd.DataFrame:
        """Compare all trained models.
        
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_name, results in self.results.items():
            train_metrics = results['train_metrics']
            test_metrics = results['test_metrics']
            
            comparison_data.append({
                'Model': model_name,
                'Train_RMSE': train_metrics['rmse'],
                'Test_RMSE': test_metrics['rmse'],
                'Train_MAE': train_metrics['mae'],
                'Test_MAE': test_metrics['mae'],
                'Train_MAPE': train_metrics['mape'],
                'Test_MAPE': test_metrics['mape'],
                'Train_R2': train_metrics['r2'],
                'Test_R2': test_metrics['r2']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Test_RMSE')
        
        return comparison_df
    
    def save_models(self) -> None:
        """Save all trained models."""
        logger.info("Saving trained models...")
        
        for model_name, model in self.models.items():
            if hasattr(model, 'save'):  # Keras model
                model_path = self.models_dir / f"{model_name}.h5"
                model.save(model_path)
            else:  # Other models
                model_path = self.models_dir / f"{model_name}.joblib"
                joblib.dump(model, model_path)
            
            logger.info(f"Saved {model_name} to {model_path}")
        
        # Save scalers
        for scaler_name, scaler in self.scalers.items():
            scaler_path = self.models_dir / f"{scaler_name}.joblib"
            joblib.dump(scaler, scaler_path)
            logger.info(f"Saved {scaler_name} to {scaler_path}")
    
    def predict_future(self, model_name: str, last_sequence: np.ndarray,
                      n_steps: int = 24) -> np.ndarray:
        """Predict future values using a trained model.
        
        Args:
            model_name: Name of the model to use
            last_sequence: Last sequence of data
            n_steps: Number of future steps to predict
            
        Returns:
            Future predictions
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(n_steps):
            # Predict next value
            pred = model.predict(current_sequence.reshape(1, *current_sequence.shape))
            predictions.append(pred[0, 0])
            
            # Update sequence for next prediction
            # Shift sequence and add prediction
            current_sequence = np.roll(current_sequence, -1, axis=0)
            current_sequence[-1, 0] = pred[0, 0]  # Update target column
        
        return np.array(predictions)

def main():
    """Main function to train time series models."""
    import sys
    sys.path.append('../src')
    from data.preprocess_data import EnergyDataPreprocessor
    
    logger.info("Starting time series model training...")
    
    # Load preprocessed data
    preprocessed_file = "../data/processed/energy_data_preprocessed.csv"
    if not Path(preprocessed_file).exists():
        logger.error("Preprocessed data not found. Please run data preprocessing first.")
        return
    
    df = pd.read_csv(preprocessed_file)
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # Initialize time series models
    ts_models = TimeSeriesModels(models_dir="../models/saved_models")
    
    # Prepare time series data
    data = ts_models.prepare_time_series_data(df, sequence_length=24)
    
    logger.info(f"Training data shape: {data['X_train'].shape}")
    logger.info(f"Test data shape: {data['X_test'].shape}")
    
    # Train all models
    results = ts_models.train_all_models(data, epochs=50)
    
    # Compare models
    comparison = ts_models.compare_models()
    
    # Save results
    comparison.to_csv("../models/timeseries_model_comparison.csv", index=False)
    ts_models.save_models()
    
    # Print results
    print("\n" + "="*60)
    print("TIME SERIES MODEL COMPARISON")
    print("="*60)
    print(comparison.round(4))
    
    print(f"\nBest model: {comparison.iloc[0]['Model']}")
    print(f"Best Test RMSE: {comparison.iloc[0]['Test_RMSE']:.4f}")
    print(f"Best Test R²: {comparison.iloc[0]['Test_R2']:.4f}")
    
    logger.info("Time series model training completed!")

if __name__ == "__main__":
    main()