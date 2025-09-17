"""
Baseline Machine Learning Models for Energy Forecasting

This module implements traditional ML models including Linear Regression,
Random Forest, and XGBoost for energy consumption prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaselineModels:
    """Implements baseline machine learning models for energy forecasting."""
    
    def __init__(self, models_dir: str = "./models/saved_models"):
        """Initialize the baseline models.
        
        Args:
            models_dir: Directory to save trained models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.models = {}
        self.scalers = {}
        self.results = {}
        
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
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
            'r2': r2_score(y_true, y_pred)
        }
        return metrics
    
    def train_linear_regression(self, X_train: pd.DataFrame, y_train: pd.Series,
                               X_test: pd.DataFrame, y_test: pd.Series,
                               regularization: str = 'none') -> Dict[str, Any]:
        """Train linear regression models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            regularization: Type of regularization ('none', 'ridge', 'lasso')
            
        Returns:
            Dictionary with model and results
        """
        logger.info(f"Training Linear Regression with {regularization} regularization...")
        
        # Select model type
        if regularization == 'ridge':
            model = Ridge(alpha=1.0, random_state=42)
            model_name = 'linear_regression_ridge'
        elif regularization == 'lasso':
            model = Lasso(alpha=1.0, random_state=42)
            model_name = 'linear_regression_lasso'
        else:
            model = LinearRegression()
            model_name = 'linear_regression'
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_train_pred)
        test_metrics = self.calculate_metrics(y_test, y_test_pred)
        
        # Store results
        results = {
            'model': model,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_predictions': y_train_pred,
            'test_predictions': y_test_pred
        }
        
        self.models[model_name] = model
        self.results[model_name] = results
        
        logger.info(f"{model_name} - Test RMSE: {test_metrics['rmse']:.4f}, Test R²: {test_metrics['r2']:.4f}")
        
        return results
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_test: pd.DataFrame, y_test: pd.Series,
                           tune_hyperparams: bool = True) -> Dict[str, Any]:
        """Train Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            tune_hyperparams: Whether to tune hyperparameters
            
        Returns:
            Dictionary with model and results
        """
        logger.info("Training Random Forest model...")
        
        if tune_hyperparams:
            # Hyperparameter tuning
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf = RandomForestRegressor(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                rf, param_grid, cv=3, scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
        else:
            # Default parameters
            model = RandomForestRegressor(
                n_estimators=200, max_depth=20, min_samples_split=5,
                min_samples_leaf=2, random_state=42, n_jobs=-1
            )
            model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_train_pred)
        test_metrics = self.calculate_metrics(y_test, y_test_pred)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Store results
        results = {
            'model': model,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_predictions': y_train_pred,
            'test_predictions': y_test_pred,
            'feature_importance': feature_importance
        }
        
        self.models['random_forest'] = model
        self.results['random_forest'] = results
        
        logger.info(f"Random Forest - Test RMSE: {test_metrics['rmse']:.4f}, Test R²: {test_metrics['r2']:.4f}")
        
        return results
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                     X_test: pd.DataFrame, y_test: pd.Series,
                     tune_hyperparams: bool = True) -> Dict[str, Any]:
        """Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            tune_hyperparams: Whether to tune hyperparameters
            
        Returns:
            Dictionary with model and results
        """
        logger.info("Training XGBoost model...")
        
        if tune_hyperparams:
            # Hyperparameter tuning
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0]
            }
            
            xgb_model = xgb.XGBRegressor(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                xgb_model, param_grid, cv=3, scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
        else:
            # Default parameters
            model = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1
            )
            model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_train_pred)
        test_metrics = self.calculate_metrics(y_test, y_test_pred)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Store results
        results = {
            'model': model,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_predictions': y_train_pred,
            'test_predictions': y_test_pred,
            'feature_importance': feature_importance
        }
        
        self.models['xgboost'] = model
        self.results['xgboost'] = results
        
        logger.info(f"XGBoost - Test RMSE: {test_metrics['rmse']:.4f}, Test R²: {test_metrics['r2']:.4f}")
        
        return results
    
    def train_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                      X_test: pd.DataFrame, y_test: pd.Series,
                      tune_hyperparams: bool = True) -> Dict[str, Any]:
        """Train LightGBM model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            tune_hyperparams: Whether to tune hyperparameters
            
        Returns:
            Dictionary with model and results
        """
        logger.info("Training LightGBM model...")
        
        if tune_hyperparams:
            # Hyperparameter tuning
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'num_leaves': [31, 50, 100],
                'feature_fraction': [0.8, 0.9, 1.0]
            }
            
            lgb_model = lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
            grid_search = GridSearchCV(
                lgb_model, param_grid, cv=3, scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
        else:
            # Default parameters
            model = lgb.LGBMRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                num_leaves=50, feature_fraction=0.9, random_state=42,
                n_jobs=-1, verbose=-1
            )
            model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = self.calculate_metrics(y_train, y_train_pred)
        test_metrics = self.calculate_metrics(y_test, y_test_pred)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Store results
        results = {
            'model': model,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_predictions': y_train_pred,
            'test_predictions': y_test_pred,
            'feature_importance': feature_importance
        }
        
        self.models['lightgbm'] = model
        self.results['lightgbm'] = results
        
        logger.info(f"LightGBM - Test RMSE: {test_metrics['rmse']:.4f}, Test R²: {test_metrics['r2']:.4f}")
        
        return results
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_test: pd.DataFrame, y_test: pd.Series,
                        tune_hyperparams: bool = False) -> Dict[str, Any]:
        """Train all baseline models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            tune_hyperparams: Whether to tune hyperparameters
            
        Returns:
            Dictionary with all results
        """
        logger.info("Training all baseline models...")
        
        # Train Linear Regression variants
        self.train_linear_regression(X_train, y_train, X_test, y_test, 'none')
        self.train_linear_regression(X_train, y_train, X_test, y_test, 'ridge')
        self.train_linear_regression(X_train, y_train, X_test, y_test, 'lasso')
        
        # Train tree-based models
        self.train_random_forest(X_train, y_train, X_test, y_test, tune_hyperparams)
        self.train_xgboost(X_train, y_train, X_test, y_test, tune_hyperparams)
        self.train_lightgbm(X_train, y_train, X_test, y_test, tune_hyperparams)
        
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
            model_path = self.models_dir / f"{model_name}.joblib"
            joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} to {model_path}")
    
    def load_models(self) -> None:
        """Load saved models."""
        logger.info("Loading saved models...")
        
        for model_file in self.models_dir.glob("*.joblib"):
            model_name = model_file.stem
            model = joblib.load(model_file)
            self.models[model_name] = model
            logger.info(f"Loaded {model_name} from {model_file}")
    
    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using a specific model.
        
        Args:
            model_name: Name of the model to use
            X: Features for prediction
            
        Returns:
            Predictions array
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
        
        return self.models[model_name].predict(X)

def main():
    """Main function to train baseline models."""
    import sys
    sys.path.append('../src')
    from data.preprocess_data import EnergyDataPreprocessor
    from data.utils import create_train_test_split
    
    logger.info("Starting baseline model training...")
    
    # Load and preprocess data
    preprocessor = EnergyDataPreprocessor(data_dir="../data")
    
    # Check if preprocessed data exists
    preprocessed_file = "../data/processed/energy_data_preprocessed.csv"
    if not Path(preprocessed_file).exists():
        logger.info("Preprocessed data not found. Running preprocessing...")
        # Run preprocessing
        from data.collect_data import main as collect_main
        from data.preprocess_data import main as preprocess_main
        collect_main()
        preprocess_main()
    
    # Load preprocessed data
    df = pd.read_csv(preprocessed_file)
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # Prepare features and target
    X, y = preprocessor.prepare_features_target(df)
    
    # Create train/test split
    train_df, test_df = create_train_test_split(df, test_size=0.2)
    
    # Get train/test indices
    train_idx = train_df.index
    test_idx = test_df.index
    
    # Split features and target
    X_train = X.loc[train_idx]
    X_test = X.loc[test_idx]
    y_train = y.loc[train_idx]
    y_test = y.loc[test_idx]
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # Initialize baseline models
    baseline_models = BaselineModels(models_dir="../models/saved_models")
    
    # Train all models
    results = baseline_models.train_all_models(
        X_train_scaled, y_train, X_test_scaled, y_test, tune_hyperparams=False
    )
    
    # Compare models
    comparison = baseline_models.compare_models()
    
    # Save results
    comparison.to_csv("../models/baseline_model_comparison.csv", index=False)
    baseline_models.save_models()
    
    # Print results
    print("\n" + "="*60)
    print("BASELINE MODEL COMPARISON")
    print("="*60)
    print(comparison.round(4))
    
    print(f"\nBest model: {comparison.iloc[0]['Model']}")
    print(f"Best Test RMSE: {comparison.iloc[0]['Test_RMSE']:.4f}")
    print(f"Best Test R²: {comparison.iloc[0]['Test_R2']:.4f}")
    
    logger.info("Baseline model training completed!")

if __name__ == "__main__":
    main()