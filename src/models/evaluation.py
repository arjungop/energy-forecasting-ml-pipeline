"""
Model Evaluation and Comparison Module

This module provides comprehensive evaluation and comparison capabilities
for different machine learning models used in energy forecasting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation and comparison."""
    
    def __init__(self, results_dir: str = "./models"):
        """Initialize the model evaluator.
        
        Args:
            results_dir: Directory containing model results
        """
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        # Basic metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics
        n = len(y_true)
        p = 1  # Number of predictors (simplified)
        adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        
        # Residual analysis
        residuals = y_true - y_pred
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        
        # Percentage error statistics
        percentage_errors = ((y_true - y_pred) / (y_true + 1e-8)) * 100
        mean_percentage_error = np.mean(percentage_errors)
        
        # Direction accuracy (for time series)
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            direction_accuracy = np.mean(true_direction == pred_direction) * 100
        else:
            direction_accuracy = 0
        
        return {
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'r2': r2,
            'adjusted_r2': adjusted_r2,
            'mean_residual': mean_residual,
            'std_residual': std_residual,
            'mean_percentage_error': mean_percentage_error,
            'direction_accuracy': direction_accuracy
        }
    
    def plot_predictions_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray,
                                  model_name: str, save_path: Optional[str] = None) -> None:
        """Plot predictions vs actual values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{model_name} - Model Evaluation', fontsize=16, fontweight='bold')
        
        # 1. Scatter plot: Predicted vs Actual
        axes[0, 0].scatter(y_true, y_pred, alpha=0.5)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        axes[0, 0].set_xlabel('Actual Values')
        axes[0, 0].set_ylabel('Predicted Values')
        axes[0, 0].set_title('Predicted vs Actual')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add R² annotation
        r2 = r2_score(y_true, y_pred)
        axes[0, 0].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[0, 0].transAxes,
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 2. Residuals plot
        residuals = y_true - y_pred
        axes[0, 1].scatter(y_pred, residuals, alpha=0.5)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Predicted Values')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals vs Predicted')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Time series plot (if enough data points)
        if len(y_true) > 100:
            sample_indices = np.linspace(0, len(y_true)-1, 100, dtype=int)
            axes[1, 0].plot(sample_indices, y_true[sample_indices], label='Actual', linewidth=2)
            axes[1, 0].plot(sample_indices, y_pred[sample_indices], label='Predicted', linewidth=2)
        else:
            axes[1, 0].plot(y_true, label='Actual', linewidth=2)
            axes[1, 0].plot(y_pred, label='Predicted', linewidth=2)
        
        axes[1, 0].set_xlabel('Time Index')
        axes[1, 0].set_ylabel('Energy Consumption')
        axes[1, 0].set_title('Time Series Comparison')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Residuals histogram
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, density=True)
        axes[1, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Residuals Distribution')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add normal distribution overlay
        mu, sigma = stats.norm.fit(residuals)
        x = np.linspace(residuals.min(), residuals.max(), 100)
        axes[1, 1].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='Normal Fit')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_interactive_comparison(self, results_dict: Dict[str, Dict],
                                    save_path: Optional[str] = None) -> None:
        """Create interactive comparison plots using Plotly.
        
        Args:
            results_dict: Dictionary of model results
            save_path: Path to save the HTML plot
        """
        # Extract data for plotting
        models = list(results_dict.keys())
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Model Comparison - RMSE', 'Model Comparison - R²',
                          'Prediction vs Actual (Best Model)', 'Feature Importance'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )
        
        # Extract metrics
        rmse_scores = []
        r2_scores = []
        for model in models:
            rmse_scores.append(results_dict[model]['test_metrics']['rmse'])
            r2_scores.append(results_dict[model]['test_metrics']['r2'])
        
        # RMSE comparison
        fig.add_trace(
            go.Bar(x=models, y=rmse_scores, name='RMSE', marker_color='lightblue'),
            row=1, col=1
        )
        
        # R² comparison
        fig.add_trace(
            go.Bar(x=models, y=r2_scores, name='R²', marker_color='lightgreen'),
            row=1, col=2
        )
        
        # Best model predictions vs actual
        best_model = min(models, key=lambda x: results_dict[x]['test_metrics']['rmse'])
        if 'test_predictions' in results_dict[best_model]:
            y_true = results_dict[best_model].get('y_test', [])
            y_pred = results_dict[best_model]['test_predictions']
            
            if len(y_true) > 0:
                fig.add_trace(
                    go.Scatter(x=y_true, y=y_pred, mode='markers', 
                             name=f'{best_model} Predictions', marker_color='red'),
                    row=2, col=1
                )
                
                # Add perfect prediction line
                min_val = min(min(y_true), min(y_pred))
                max_val = max(max(y_true), max(y_pred))
                fig.add_trace(
                    go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                             mode='lines', name='Perfect Prediction',
                             line=dict(dash='dash', color='blue')),
                    row=2, col=1
                )
        
        # Feature importance (if available)
        if 'feature_importance' in results_dict[best_model]:
            importance_df = results_dict[best_model]['feature_importance']
            top_features = importance_df.head(10)
            
            fig.add_trace(
                go.Bar(x=top_features['importance'], y=top_features['feature'],
                      orientation='h', name='Importance', marker_color='orange'),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Model Performance Comparison Dashboard",
            showlegend=True,
            height=800
        )
        
        fig.update_xaxes(title_text="Models", row=1, col=1)
        fig.update_xaxes(title_text="Models", row=1, col=2)
        fig.update_xaxes(title_text="Actual Values", row=2, col=1)
        fig.update_xaxes(title_text="Importance Score", row=2, col=2)
        
        fig.update_yaxes(title_text="RMSE", row=1, col=1)
        fig.update_yaxes(title_text="R² Score", row=1, col=2)
        fig.update_yaxes(title_text="Predicted Values", row=2, col=1)
        fig.update_yaxes(title_text="Features", row=2, col=2)
        
        if save_path:
            fig.write_html(save_path)
        
        fig.show()
    
    def statistical_significance_test(self, results1: Dict, results2: Dict,
                                    model1_name: str, model2_name: str) -> Dict[str, Any]:
        """Perform statistical significance test between two models.
        
        Args:
            results1: Results from first model
            results2: Results from second model
            model1_name: Name of first model
            model2_name: Name of second model
            
        Returns:
            Dictionary with test results
        """
        # Get predictions
        pred1 = results1.get('test_predictions', [])
        pred2 = results2.get('test_predictions', [])
        y_true = results1.get('y_test', results2.get('y_test', []))
        
        if len(pred1) == 0 or len(pred2) == 0 or len(y_true) == 0:
            return {'error': 'Insufficient data for statistical test'}
        
        # Calculate squared errors
        se1 = (y_true - pred1) ** 2
        se2 = (y_true - pred2) ** 2
        
        # Paired t-test on squared errors
        t_stat, p_value = stats.ttest_rel(se1, se2)
        
        # Effect size (Cohen's d)
        diff = se1 - se2
        pooled_std = np.sqrt((np.var(se1) + np.var(se2)) / 2)
        cohens_d = np.mean(diff) / pooled_std if pooled_std > 0 else 0
        
        return {
            'model1': model1_name,
            'model2': model2_name,
            'model1_rmse': np.sqrt(np.mean(se1)),
            'model2_rmse': np.sqrt(np.mean(se2)),
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant': p_value < 0.05,
            'interpretation': 'Model 1 significantly better' if (p_value < 0.05 and t_stat > 0) 
                           else 'Model 2 significantly better' if (p_value < 0.05 and t_stat < 0)
                           else 'No significant difference'
        }
    
    def create_comprehensive_report(self, results_dict: Dict[str, Dict],
                                  report_path: Optional[str] = None) -> str:
        """Create a comprehensive evaluation report.
        
        Args:
            results_dict: Dictionary of model results
            report_path: Path to save the report
            
        Returns:
            Report content as string
        """
        report = []
        report.append("="*80)
        report.append("ENERGY CONSUMPTION FORECASTING - MODEL EVALUATION REPORT")
        report.append("="*80)
        report.append("")
        
        # Summary table
        report.append("MODEL PERFORMANCE SUMMARY")
        report.append("-" * 40)
        
        summary_data = []
        for model_name, results in results_dict.items():
            if 'test_metrics' in results:
                metrics = results['test_metrics']
                summary_data.append({
                    'Model': model_name,
                    'RMSE': f"{metrics['rmse']:.4f}",
                    'MAE': f"{metrics['mae']:.4f}",
                    'MAPE': f"{metrics['mape']:.2f}%",
                    'R²': f"{metrics['r2']:.4f}"
                })
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            report.append(summary_df.to_string(index=False))
        
        report.append("")
        report.append("DETAILED ANALYSIS")
        report.append("-" * 20)
        
        # Best model analysis
        if summary_data:
            best_model_data = min(summary_data, key=lambda x: float(x['RMSE']))
            report.append(f"Best Performing Model: {best_model_data['Model']}")
            report.append(f"  - RMSE: {best_model_data['RMSE']}")
            report.append(f"  - R²: {best_model_data['R²']}")
            report.append(f"  - MAPE: {best_model_data['MAPE']}")
        
        report.append("")
        
        # Model-specific insights
        for model_name, results in results_dict.items():
            if 'test_metrics' not in results:
                continue
                
            report.append(f"{model_name.upper()} ANALYSIS:")
            report.append(f"  Performance Metrics:")
            
            metrics = results['test_metrics']
            for metric, value in metrics.items():
                if metric in ['rmse', 'mae', 'r2', 'mape']:
                    formatted_value = f"{value:.4f}" if metric != 'mape' else f"{value:.2f}%"
                    report.append(f"    - {metric.upper()}: {formatted_value}")
            
            # Feature importance if available
            if 'feature_importance' in results:
                report.append(f"  Top 5 Important Features:")
                top_features = results['feature_importance'].head(5)
                for _, row in top_features.iterrows():
                    report.append(f"    - {row['feature']}: {row['importance']:.4f}")
            
            report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 15)
        
        if summary_data:
            # Performance tier classification
            rmse_values = [float(x['RMSE']) for x in summary_data]
            r2_values = [float(x['R²']) for x in summary_data]
            
            best_rmse = min(rmse_values)
            best_r2 = max(r2_values)
            
            for model_data in summary_data:
                model_rmse = float(model_data['RMSE'])
                model_r2 = float(model_data['R²'])
                
                if model_rmse <= best_rmse * 1.05 and model_r2 >= best_r2 * 0.95:
                    tier = "Excellent"
                elif model_rmse <= best_rmse * 1.1 and model_r2 >= best_r2 * 0.9:
                    tier = "Good"
                elif model_rmse <= best_rmse * 1.2 and model_r2 >= best_r2 * 0.8:
                    tier = "Fair"
                else:
                    tier = "Poor"
                
                report.append(f"  - {model_data['Model']}: {tier} performance")
        
        report.append("")
        report.append("NEXT STEPS:")
        report.append("  1. Consider ensemble methods combining top performers")
        report.append("  2. Implement hyperparameter tuning for best models")
        report.append("  3. Add more advanced feature engineering")
        report.append("  4. Consider time series specific models (ARIMA, Prophet)")
        report.append("  5. Implement real-time model monitoring")
        
        report_content = "\n".join(report)
        
        if report_path:
            with open(report_path, 'w') as f:
                f.write(report_content)
        
        return report_content

def main():
    """Main function for model evaluation."""
    logger.info("Starting model evaluation...")
    
    # This would typically load results from saved model outputs
    # For demonstration, we'll create a sample evaluation
    
    evaluator = ModelEvaluator()
    
    # Sample results structure (would be loaded from actual model runs)
    sample_results = {
        'linear_regression': {
            'test_metrics': {'rmse': 15.2, 'mae': 12.1, 'mape': 8.5, 'r2': 0.85}
        },
        'random_forest': {
            'test_metrics': {'rmse': 12.8, 'mae': 9.7, 'mape': 7.2, 'r2': 0.89}
        },
        'xgboost': {
            'test_metrics': {'rmse': 11.5, 'mae': 8.9, 'mape': 6.8, 'r2': 0.91}
        }
    }
    
    # Create comprehensive report
    report = evaluator.create_comprehensive_report(sample_results)
    print(report)
    
    logger.info("Model evaluation completed!")

if __name__ == "__main__":
    main()