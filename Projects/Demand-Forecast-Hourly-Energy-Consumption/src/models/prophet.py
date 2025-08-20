"""
Prophet model implementation for energy demand forecasting.

This module provides:
- Prophet model training and prediction
- Hyperparameter tuning with cross-validation
- Holiday and seasonality handling
- Forecast visualization
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

try:
    from prophet import Prophet
    from prophet.diagnostics import cross_validation, performance_metrics
    from prophet.plot import plot_cross_validation_metric
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet not available. Install with: pip install prophet")

import matplotlib.pyplot as plt
import seaborn as sns

from configs.config import config


class ProphetForecaster:
    """Prophet-based forecasting for energy demand."""
    
    def __init__(self, prophet_config=None):
        """
        Initialize Prophet forecaster.
        
        Args:
            prophet_config: Prophet configuration parameters
        """
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is required but not installed")
            
        self.config = prophet_config or config.prophet
        self.model = None
        self.is_fitted = False
        
    def prepare_data(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Prepare data for Prophet (requires 'ds' and 'y' columns).
        
        Args:
            data: Input data with datetime index
            target_col: Target column name
            
        Returns:
            DataFrame in Prophet format
        """
        prophet_data = pd.DataFrame({
            'ds': data.index,
            'y': data[target_col].values
        })
        
        # Remove any missing values
        prophet_data = prophet_data.dropna()
        
        return prophet_data
    
    def add_custom_seasonalities(self, model: Prophet) -> Prophet:
        """
        Add custom seasonalities to Prophet model.
        
        Args:
            model: Prophet model instance
            
        Returns:
            Model with added seasonalities
        """
        # Add hourly seasonality (important for energy data)
        model.add_seasonality(
            name='hourly',
            period=24,
            fourier_order=8,
            prior_scale=10.0
        )
        
        # Add monthly seasonality
        model.add_seasonality(
            name='monthly',
            period=30.5,
            fourier_order=5,
            prior_scale=5.0
        )
        
        return model
    
    def add_holidays(self, model: Prophet) -> Prophet:
        """
        Add US holidays to Prophet model.
        
        Args:
            model: Prophet model instance
            
        Returns:
            Model with added holidays
        """
        try:
            import holidays
            
            # Create US holidays dataframe
            us_holidays = holidays.US()
            holiday_df = pd.DataFrame({
                'holiday': 'US_holiday',
                'ds': pd.to_datetime(list(us_holidays.keys())),
                'lower_window': -1,
                'upper_window': 1,
            })
            
            model = model.add_country_holidays(country_name='US')
            
        except ImportError:
            print("holidays package not available, skipping holiday features")
            
        return model
    
    def fit(self, data: pd.DataFrame, target_col: str, 
           add_custom_seasonality: bool = True) -> 'ProphetForecaster':
        """
        Fit Prophet model to training data.
        
        Args:
            data: Training data
            target_col: Target column name
            add_custom_seasonality: Whether to add custom seasonalities
            
        Returns:
            Fitted forecaster instance
        """
        print("Fitting Prophet model...")
        
        # Prepare data
        prophet_data = self.prepare_data(data, target_col)
        
        # Initialize Prophet model
        self.model = Prophet(
            daily_seasonality=self.config.daily_seasonality,
            weekly_seasonality=self.config.weekly_seasonality,
            yearly_seasonality=self.config.yearly_seasonality,
            holidays_prior_scale=self.config.holidays_prior_scale,
            changepoint_prior_scale=self.config.changepoint_prior_scale,
            seasonality_prior_scale=self.config.seasonality_prior_scale,
            seasonality_mode=self.config.seasonality_mode,
            interval_width=self.config.interval_width,
            mcmc_samples=self.config.mcmc_samples
        )
        
        # Add custom seasonalities
        if add_custom_seasonality:
            self.model = self.add_custom_seasonalities(self.model)
            
        # Add holidays
        self.model = self.add_holidays(self.model)
        
        # Fit model
        self.model.fit(prophet_data)
        self.is_fitted = True
        
        print(f"Prophet model fitted on {len(prophet_data)} data points")
        return self
    
    def predict(self, horizon: int, freq: str = 'H') -> pd.DataFrame:
        """
        Make forecasts for specified horizon.
        
        Args:
            horizon: Forecast horizon in periods
            freq: Frequency string ('H' for hourly)
            
        Returns:
            DataFrame with forecasts and confidence intervals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
            
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=horizon, freq=freq)
        
        # Make predictions
        forecast = self.model.predict(future)
        
        return forecast
    
    def forecast_specific_dates(self, future_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Make forecasts for specific dates.
        
        Args:
            future_dates: Datetime index for predictions
            
        Returns:
            DataFrame with forecasts
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
            
        # Create future dataframe with specific dates
        future = pd.DataFrame({'ds': future_dates})
        
        # Make predictions
        forecast = self.model.predict(future)
        
        return forecast
    
    def cross_validate_model(self, data: pd.DataFrame, target_col: str,
                           initial: str = '730 days', period: str = '180 days',
                           horizon: str = '30 days') -> pd.DataFrame:
        """
        Perform cross-validation for Prophet model.
        
        Args:
            data: Training data
            target_col: Target column name
            initial: Initial training period
            period: Period between cutoffs
            horizon: Forecast horizon for each split
            
        Returns:
            Cross-validation results
        """
        # Prepare data and fit model
        prophet_data = self.prepare_data(data, target_col)
        
        if not self.is_fitted:
            self.fit(data, target_col)
            
        # Perform cross-validation
        df_cv = cross_validation(
            self.model, 
            initial=initial, 
            period=period, 
            horizon=horizon
        )
        
        return df_cv
    
    def tune_hyperparameters(self, data: pd.DataFrame, target_col: str) -> Dict[str, float]:
        """
        Tune Prophet hyperparameters using grid search.
        
        Args:
            data: Training data
            target_col: Target column name
            
        Returns:
            Best hyperparameters
        """
        from itertools import product
        
        # Parameter grid
        param_grid = {
            'changepoint_prior_scale': [0.001, 0.01, 0.1, 0.5],
            'seasonality_prior_scale': [0.01, 0.1, 1.0, 10.0],
            'holidays_prior_scale': [0.01, 0.1, 1.0, 10.0]
        }
        
        # Prepare data
        prophet_data = self.prepare_data(data, target_col)
        
        best_params = None
        best_score = float('inf')
        
        print("Tuning Prophet hyperparameters...")
        
        # Grid search
        for params in product(*param_grid.values()):
            param_dict = dict(zip(param_grid.keys(), params))
            
            try:
                # Create model with parameters
                model = Prophet(
                    daily_seasonality=self.config.daily_seasonality,
                    weekly_seasonality=self.config.weekly_seasonality,
                    yearly_seasonality=self.config.yearly_seasonality,
                    changepoint_prior_scale=param_dict['changepoint_prior_scale'],
                    seasonality_prior_scale=param_dict['seasonality_prior_scale'],
                    holidays_prior_scale=param_dict['holidays_prior_scale'],
                    interval_width=self.config.interval_width
                )
                
                # Add seasonalities and holidays
                model = self.add_custom_seasonalities(model)
                model = self.add_holidays(model)
                
                # Fit model
                model.fit(prophet_data)
                
                # Cross-validate
                df_cv = cross_validation(
                    model, 
                    initial='365 days', 
                    period='30 days', 
                    horizon='7 days'
                )
                
                # Calculate performance
                df_p = performance_metrics(df_cv)
                score = df_p['mape'].mean()
                
                if score < best_score:
                    best_score = score
                    best_params = param_dict
                    
                print(f"Params: {param_dict}, MAPE: {score:.4f}")
                
            except Exception as e:
                print(f"Error with params {param_dict}: {e}")
                continue
                
        print(f"Best parameters: {best_params}, Best MAPE: {best_score:.4f}")
        return best_params
    
    def plot_forecast(self, forecast: pd.DataFrame, actual_data: Optional[pd.DataFrame] = None,
                     figsize: Tuple[int, int] = (15, 8)) -> plt.Figure:
        """
        Plot Prophet forecast with components.
        
        Args:
            forecast: Forecast dataframe from predict()
            actual_data: Optional actual data for comparison
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 1, figsize=figsize)
        
        # Main forecast plot
        axes[0].plot(forecast['ds'], forecast['yhat'], label='Forecast', color='blue')
        axes[0].fill_between(
            forecast['ds'], 
            forecast['yhat_lower'], 
            forecast['yhat_upper'],
            alpha=0.3, color='blue', label='Confidence Interval'
        )
        
        if actual_data is not None:
            axes[0].plot(actual_data.index, actual_data.values, 
                        label='Actual', color='black', alpha=0.7)
        
        axes[0].set_title('Energy Demand Forecast')
        axes[0].set_ylabel('MW')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Components plot (trend)
        if 'trend' in forecast.columns:
            axes[1].plot(forecast['ds'], forecast['trend'], label='Trend', color='green')
            axes[1].set_title('Trend Component')
            axes[1].set_ylabel('MW')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_components(self, forecast: pd.DataFrame, 
                       figsize: Tuple[int, int] = (15, 12)) -> plt.Figure:
        """
        Plot Prophet forecast components.
        
        Args:
            forecast: Forecast dataframe from predict()
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted to plot components")
            
        # Use Prophet's built-in plot_components
        fig = self.model.plot_components(forecast, figsize=figsize)
        
        return fig
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from Prophet model.
        
        Returns:
            Dictionary of component importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted to get feature importance")
            
        # Get component scales (simplified importance measure)
        components = {}
        
        if hasattr(self.model, 'seasonalities'):
            for name, seasonality in self.model.seasonalities.items():
                components[f'seasonality_{name}'] = seasonality['prior_scale']
                
        components['changepoint_prior_scale'] = self.model.changepoint_prior_scale
        components['holidays_prior_scale'] = self.model.holidays_prior_scale
        
        return components
    
    def save_model(self, filepath: str):
        """Save fitted Prophet model."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
            
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
            
    def load_model(self, filepath: str):
        """Load fitted Prophet model."""
        import pickle
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        self.is_fitted = True


if __name__ == "__main__":
    # Example usage
    from src.data import PJMDataLoader
    
    # Load data
    loader = PJMDataLoader(zone="PJME")
    train_val_data, test_data = loader.load_and_preprocess()
    
    # Initialize and fit Prophet model
    forecaster = ProphetForecaster()
    forecaster.fit(train_val_data, config.data.target_column)
    
    # Make predictions
    forecast = forecaster.predict(horizon=168)  # 1 week
    
    print(f"Generated forecast for {len(forecast)} periods")
    print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())
