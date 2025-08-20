"""
Evaluation metrics and backtesting utilities for time series forecasting.

This module provides:
- Standard forecasting metrics (RMSE, MAE, sMAPE, MASE)
- Time series cross-validation
- Statistical significance tests
- Visualization of results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings

from configs.config import config


class ForecastEvaluator:
    """Comprehensive evaluation for time series forecasting models."""
    
    def __init__(self):
        """Initialize evaluator with configuration."""
        self.config = config.forecast
        
    def calculate_metrics(self, y_true: Union[pd.Series, np.ndarray], 
                         y_pred: Union[pd.Series, np.ndarray],
                         y_naive: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, float]:
        """
        Calculate comprehensive forecast metrics.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            y_naive: Naive forecast for MASE calculation
            
        Returns:
            Dictionary of metrics
        """
        # Convert to numpy arrays
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        if isinstance(y_pred, pd.Series):
            y_pred = y_pred.values
        if y_naive is not None and isinstance(y_naive, pd.Series):
            y_naive = y_naive.values
            
        # Remove any NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return {metric: np.nan for metric in self.config.metrics}
        
        metrics = {}
        
        # Root Mean Squared Error
        if 'rmse' in self.config.metrics:
            metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
            
        # Mean Absolute Error
        if 'mae' in self.config.metrics:
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            
        # Mean Absolute Percentage Error
        if 'mape' in self.config.metrics:
            metrics['mape'] = self._calculate_mape(y_true, y_pred)
            
        # Symmetric Mean Absolute Percentage Error
        if 'smape' in self.config.metrics:
            metrics['smape'] = self._calculate_smape(y_true, y_pred)
            
        # Mean Absolute Scaled Error
        if 'mase' in self.config.metrics and y_naive is not None:
            metrics['mase'] = self._calculate_mase(y_true, y_pred, y_naive)
        elif 'mase' in self.config.metrics:
            warnings.warn("MASE requires naive forecast. Skipping MASE calculation.")
            
        # Additional metrics
        metrics['bias'] = np.mean(y_pred - y_true)
        metrics['r2'] = self._calculate_r2(y_true, y_pred)
        
        return metrics
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error."""
        # Avoid division by zero
        mask = y_true != 0
        if np.sum(mask) == 0:
            return np.inf
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error."""
        denominator = np.abs(y_true) + np.abs(y_pred)
        mask = denominator != 0
        if np.sum(mask) == 0:
            return 0.0
        return np.mean(2 * np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
    
    def _calculate_mase(self, y_true: np.ndarray, y_pred: np.ndarray, 
                       y_naive: np.ndarray) -> float:
        """Calculate Mean Absolute Scaled Error."""
        mae_forecast = np.mean(np.abs(y_true - y_pred))
        mae_naive = np.mean(np.abs(y_naive))
        
        if mae_naive == 0:
            return np.inf if mae_forecast > 0 else 0.0
        return mae_forecast / mae_naive
    
    def _calculate_r2(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate R-squared."""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1 - (ss_res / ss_tot)
    
    def evaluate_by_horizon(self, y_true: pd.DataFrame, y_pred: pd.DataFrame,
                           horizons: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Evaluate metrics by forecast horizon.
        
        Args:
            y_true: True values with columns for each horizon
            y_pred: Predicted values with columns for each horizon  
            horizons: List of horizons to evaluate
            
        Returns:
            DataFrame with metrics by horizon
        """
        if horizons is None:
            horizons = self.config.horizons
            
        results = []
        
        for horizon in horizons:
            col_name = f'h_{horizon}'
            if col_name in y_true.columns and col_name in y_pred.columns:
                metrics = self.calculate_metrics(
                    y_true[col_name], 
                    y_pred[col_name]
                )
                metrics['horizon'] = horizon
                results.append(metrics)
                
        return pd.DataFrame(results)
    
    def rolling_forecast_evaluation(self, data: pd.DataFrame, model, 
                                  target_col: str, n_splits: int = 5,
                                  test_size: int = 168) -> Dict[str, List[float]]:
        """
        Perform rolling forecast evaluation (time series cross-validation).
        
        Args:
            data: Time series data
            model: Fitted model with predict method
            target_col: Target column name
            n_splits: Number of CV splits
            test_size: Size of test set for each split
            
        Returns:
            Dictionary of metrics across folds
        """
        from sklearn.model_selection import TimeSeriesSplit
        
        tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
        
        fold_metrics = {metric: [] for metric in self.config.metrics}
        fold_metrics['fold'] = []
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(data)):
            print(f"Evaluating fold {fold + 1}/{n_splits}")
            
            # Split data
            train_data = data.iloc[train_idx]
            test_data = data.iloc[test_idx]
            
            # Make predictions (assuming model has predict method)
            try:
                y_pred = model.predict(test_data)
                y_true = test_data[target_col]
                
                # Calculate metrics
                metrics = self.calculate_metrics(y_true, y_pred)
                
                # Store results
                for metric_name, value in metrics.items():
                    if metric_name in fold_metrics:
                        fold_metrics[metric_name].append(value)
                        
                fold_metrics['fold'].append(fold + 1)
                
            except Exception as e:
                print(f"Error in fold {fold + 1}: {e}")
                continue
                
        return fold_metrics
    
    def create_naive_baselines(self, data: pd.DataFrame, target_col: str) -> Dict[str, pd.Series]:
        """
        Create naive baseline forecasts.
        
        Args:
            data: Time series data
            target_col: Target column name
            
        Returns:
            Dictionary of baseline forecasts
        """
        baselines = {}
        
        # Simple naive (last value)
        baselines['naive'] = data[target_col].shift(1)
        
        # Seasonal naive (same hour last week)
        baselines['seasonal_naive'] = data[target_col].shift(168)
        
        # Drift method (linear trend)
        baselines['drift'] = self._calculate_drift_forecast(data[target_col])
        
        return baselines
    
    def _calculate_drift_forecast(self, series: pd.Series) -> pd.Series:
        """Calculate drift method forecast."""
        # Simple linear trend from first to last value
        n = len(series)
        if n < 2:
            return series.shift(1)
            
        slope = (series.iloc[-1] - series.iloc[0]) / (n - 1)
        drift_forecast = series.shift(1) + slope
        
        return drift_forecast
    
    def plot_forecast_results(self, y_true: pd.Series, y_pred: pd.Series,
                             model_name: str = "Model", figsize: Tuple[int, int] = (15, 8)):
        """
        Plot forecast results with confidence intervals.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model for title
            figsize: Figure size
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f'{model_name} Forecast Results', fontsize=16)
        
        # Time series plot
        axes[0, 0].plot(y_true.index, y_true.values, label='Actual', alpha=0.7)
        axes[0, 0].plot(y_pred.index, y_pred.values, label='Predicted', alpha=0.7)
        axes[0, 0].set_title('Time Series')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Scatter plot
        axes[0, 1].scatter(y_true.values, y_pred.values, alpha=0.5)
        axes[0, 1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
        axes[0, 1].set_xlabel('Actual')
        axes[0, 1].set_ylabel('Predicted')
        axes[0, 1].set_title('Actual vs Predicted')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Residuals
        residuals = y_true.values - y_pred.values
        axes[1, 0].plot(y_pred.index, residuals)
        axes[1, 0].axhline(y=0, color='r', linestyle='--')
        axes[1, 0].set_title('Residuals')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Residuals Distribution')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_metrics_by_horizon(self, metrics_df: pd.DataFrame, 
                              figsize: Tuple[int, int] = (12, 8)):
        """
        Plot metrics by forecast horizon.
        
        Args:
            metrics_df: DataFrame with metrics by horizon
            figsize: Figure size
        """
        n_metrics = len([col for col in metrics_df.columns if col != 'horizon'])
        n_cols = 2
        n_rows = (n_metrics + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows == 1:
            axes = axes.reshape(1, -1)
            
        metric_idx = 0
        for metric in self.config.metrics:
            if metric in metrics_df.columns:
                row = metric_idx // n_cols
                col = metric_idx % n_cols
                
                axes[row, col].plot(metrics_df['horizon'], metrics_df[metric], 'o-')
                axes[row, col].set_title(f'{metric.upper()} by Horizon')
                axes[row, col].set_xlabel('Forecast Horizon (hours)')
                axes[row, col].set_ylabel(metric.upper())
                axes[row, col].grid(True, alpha=0.3)
                
                metric_idx += 1
                
        # Hide empty subplots
        for idx in range(metric_idx, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].set_visible(False)
            
        plt.tight_layout()
        return fig
    
    def statistical_significance_test(self, errors1: np.ndarray, 
                                    errors2: np.ndarray) -> Dict[str, float]:
        """
        Perform Diebold-Mariano test for forecast accuracy comparison.
        
        Args:
            errors1: Forecast errors from model 1
            errors2: Forecast errors from model 2
            
        Returns:
            Dictionary with test statistics
        """
        from scipy import stats
        
        # Calculate loss differential
        d = errors1**2 - errors2**2
        
        # Mean of the differential
        d_mean = np.mean(d)
        
        # Standard error (accounting for autocorrelation)
        n = len(d)
        gamma_0 = np.var(d)
        
        # Simple version without autocorrelation adjustment
        se = np.sqrt(gamma_0 / n)
        
        # Test statistic
        dm_stat = d_mean / se
        
        # P-value (two-tailed test)
        p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
        
        return {
            'dm_statistic': dm_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'mean_difference': d_mean
        }


class ModelComparison:
    """Compare multiple forecasting models."""
    
    def __init__(self, evaluator: ForecastEvaluator):
        """Initialize with evaluator instance."""
        self.evaluator = evaluator
        
    def compare_models(self, results: Dict[str, Dict[str, Union[pd.Series, np.ndarray]]], 
                      y_true: Union[pd.Series, np.ndarray]) -> pd.DataFrame:
        """
        Compare multiple models on the same dataset.
        
        Args:
            results: Dictionary with model_name -> predictions
            y_true: True values
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison_results = []
        
        for model_name, predictions in results.items():
            if isinstance(predictions, dict) and 'y_pred' in predictions:
                y_pred = predictions['y_pred']
            else:
                y_pred = predictions
                
            metrics = self.evaluator.calculate_metrics(y_true, y_pred)
            metrics['model'] = model_name
            comparison_results.append(metrics)
            
        df = pd.DataFrame(comparison_results)
        return df.set_index('model')
    
    def rank_models(self, comparison_df: pd.DataFrame, 
                   primary_metric: str = 'rmse') -> pd.DataFrame:
        """
        Rank models by performance.
        
        Args:
            comparison_df: DataFrame from compare_models
            primary_metric: Primary metric for ranking
            
        Returns:
            DataFrame with model rankings
        """
        # Lower is better for most metrics
        lower_is_better = ['rmse', 'mae', 'mape', 'smape', 'mase']
        
        if primary_metric in lower_is_better:
            ranked = comparison_df.sort_values(primary_metric, ascending=True)
        else:
            ranked = comparison_df.sort_values(primary_metric, ascending=False)
            
        ranked['rank'] = range(1, len(ranked) + 1)
        return ranked


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Generate sample data
    n_points = 1000
    y_true = np.random.normal(100, 15, n_points)
    y_pred1 = y_true + np.random.normal(0, 5, n_points)  # Model 1
    y_pred2 = y_true + np.random.normal(0, 8, n_points)  # Model 2
    
    # Evaluate models
    evaluator = ForecastEvaluator()
    
    metrics1 = evaluator.calculate_metrics(y_true, y_pred1)
    metrics2 = evaluator.calculate_metrics(y_true, y_pred2)
    
    print("Model 1 metrics:", metrics1)
    print("Model 2 metrics:", metrics2)
    
    # Compare models
    comparison = ModelComparison(evaluator)
    results = {
        'Model_1': y_pred1,
        'Model_2': y_pred2
    }
    
    comparison_df = comparison.compare_models(results, y_true)
    ranked_df = comparison.rank_models(comparison_df)
    
    print("\nModel Comparison:")
    print(ranked_df)
