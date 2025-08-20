"""
Feature engineering utilities for time series forecasting.

This module provides:
- Calendar features (hour, day, month, holidays)
- Lag features (1h, 24h, 168h lags)
- Rolling statistics (mean, std, min, max)
- Weather features (if available)
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings

from configs.config import config


class FeatureEngineer:
    """Feature engineering for energy demand forecasting."""
    
    def __init__(self):
        """Initialize feature engineer with configuration."""
        self.config = config.features
        self.scalers = {}
        
    def create_calendar_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create calendar-based features.
        
        Args:
            data: DataFrame with datetime index
            
        Returns:
            DataFrame with added calendar features
        """
        data = data.copy()
        
        if 'hour' in self.config.calendar_features:
            data['hour'] = data.index.hour
            # Cyclical encoding for hour
            data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
            data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24)
            
        if 'day_of_week' in self.config.calendar_features:
            data['day_of_week'] = data.index.dayofweek
            # Cyclical encoding for day of week
            data['dow_sin'] = np.sin(2 * np.pi * data['day_of_week'] / 7)
            data['dow_cos'] = np.cos(2 * np.pi * data['day_of_week'] / 7)
            
        if 'month' in self.config.calendar_features:
            data['month'] = data.index.month
            # Cyclical encoding for month
            data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
            data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
            
        if 'quarter' in self.config.calendar_features:
            data['quarter'] = data.index.quarter
            
        if 'is_weekend' in self.config.calendar_features:
            data['is_weekend'] = data.index.dayofweek.isin([5, 6]).astype(int)
            
        if 'is_holiday' in self.config.calendar_features:
            # This would need holidays package - simplified for now
            data['is_holiday'] = 0  # Placeholder
            
        return data
    
    def create_lag_features(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Create lag features for the target variable.
        
        Args:
            data: DataFrame with target column
            target_col: Name of target column
            
        Returns:
            DataFrame with added lag features
        """
        data = data.copy()
        
        for lag in self.config.lag_features:
            col_name = f'{target_col}_lag_{lag}'
            data[col_name] = data[target_col].shift(lag)
            
        return data
    
    def create_rolling_features(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Create rolling window statistics.
        
        Args:
            data: DataFrame with target column
            target_col: Name of target column
            
        Returns:
            DataFrame with added rolling features
        """
        data = data.copy()
        
        for window in self.config.rolling_windows:
            for stat in self.config.rolling_stats:
                col_name = f'{target_col}_rolling_{window}_{stat}'
                
                if stat == 'mean':
                    data[col_name] = data[target_col].rolling(window=window, min_periods=1).mean()
                elif stat == 'std':
                    data[col_name] = data[target_col].rolling(window=window, min_periods=1).std()
                elif stat == 'min':
                    data[col_name] = data[target_col].rolling(window=window, min_periods=1).min()
                elif stat == 'max':
                    data[col_name] = data[target_col].rolling(window=window, min_periods=1).max()
                    
        return data
    
    def create_seasonal_features(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """
        Create seasonal decomposition features.
        
        Args:
            data: DataFrame with target column
            target_col: Name of target column
            
        Returns:
            DataFrame with seasonal features
        """
        data = data.copy()
        
        # Daily seasonality (24h pattern)
        data[f'{target_col}_daily_mean'] = (
            data.groupby(data.index.hour)[target_col]
            .transform(lambda x: x.expanding().mean())
        )
        
        # Weekly seasonality (168h pattern)
        data[f'{target_col}_weekly_mean'] = (
            data.groupby([data.index.dayofweek, data.index.hour])[target_col]
            .transform(lambda x: x.expanding().mean())
        )
        
        return data
    
    def create_interaction_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between calendar variables.
        
        Args:
            data: DataFrame with calendar features
            
        Returns:
            DataFrame with interaction features
        """
        data = data.copy()
        
        # Weekend x Hour interaction
        if 'is_weekend' in data.columns and 'hour' in data.columns:
            data['weekend_hour'] = data['is_weekend'] * data['hour']
            
        # Season x Hour interaction (simplified)
        if 'month' in data.columns and 'hour' in data.columns:
            # Winter months (Dec, Jan, Feb)
            data['is_winter'] = data['month'].isin([12, 1, 2]).astype(int)
            data['winter_hour'] = data['is_winter'] * data['hour']
            
            # Summer months (Jun, Jul, Aug)
            data['is_summer'] = data['month'].isin([6, 7, 8]).astype(int)
            data['summer_hour'] = data['is_summer'] * data['hour']
            
        return data
    
    def engineer_features(self, data: pd.DataFrame, target_col: str, 
                         fit_scalers: bool = False) -> pd.DataFrame:
        """
        Complete feature engineering pipeline.
        
        Args:
            data: Raw data with datetime index
            target_col: Name of target column
            fit_scalers: Whether to fit scalers (True for training data)
            
        Returns:
            DataFrame with engineered features
        """
        print("Starting feature engineering...")
        
        # Create all features
        data = self.create_calendar_features(data)
        data = self.create_lag_features(data, target_col)
        data = self.create_rolling_features(data, target_col)
        data = self.create_seasonal_features(data, target_col)
        data = self.create_interaction_features(data)
        
        # Scale features if requested
        if fit_scalers:
            data = self._fit_and_scale_features(data, target_col)
        else:
            data = self._scale_features(data, target_col)
            
        print(f"Feature engineering complete. Final shape: {data.shape}")
        print(f"Feature columns: {[col for col in data.columns if col != target_col]}")
        
        return data
    
    def _fit_and_scale_features(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Fit scalers and transform features."""
        data = data.copy()
        
        # Identify numeric feature columns (exclude target)
        feature_cols = [col for col in data.columns 
                       if col != target_col and data[col].dtype in ['int64', 'float64']]
        
        # Fit scaler for features
        self.scalers['features'] = StandardScaler()
        data[feature_cols] = self.scalers['features'].fit_transform(data[feature_cols])
        
        # Fit scaler for target (useful for neural networks)
        self.scalers['target'] = StandardScaler()
        data[target_col] = self.scalers['target'].fit_transform(data[[target_col]])
        
        return data
    
    def _scale_features(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Transform features using fitted scalers."""
        if not self.scalers:
            warnings.warn("No fitted scalers found. Returning data unchanged.")
            return data
            
        data = data.copy()
        
        # Transform features
        feature_cols = [col for col in data.columns 
                       if col != target_col and data[col].dtype in ['int64', 'float64']]
        
        if 'features' in self.scalers:
            data[feature_cols] = self.scalers['features'].transform(data[feature_cols])
            
        if 'target' in self.scalers:
            data[target_col] = self.scalers['target'].transform(data[[target_col]])
            
        return data
    
    def inverse_transform_target(self, values: np.ndarray) -> np.ndarray:
        """Inverse transform target values."""
        if 'target' in self.scalers:
            return self.scalers['target'].inverse_transform(values.reshape(-1, 1)).flatten()
        return values
    
    def get_feature_importance_names(self, data: pd.DataFrame, target_col: str) -> List[str]:
        """Get list of feature names for importance analysis."""
        return [col for col in data.columns if col != target_col]
    
    def create_sequences(self, data: pd.DataFrame, target_col: str, 
                        sequence_length: int, forecast_horizon: int) -> tuple:
        """
        Create sequences for LSTM training.
        
        Args:
            data: Feature-engineered data
            target_col: Target column name
            sequence_length: Length of input sequences
            forecast_horizon: Number of steps to forecast
            
        Returns:
            Tuple of (X, y) arrays for LSTM
        """
        # Get feature columns
        feature_cols = [col for col in data.columns if col != target_col]
        
        # Prepare data
        feature_data = data[feature_cols].values
        target_data = data[target_col].values
        
        X, y = [], []
        
        for i in range(sequence_length, len(data) - forecast_horizon + 1):
            # Input sequence
            X.append(feature_data[i-sequence_length:i])
            
            # Target sequence
            if forecast_horizon == 1:
                y.append(target_data[i])
            else:
                y.append(target_data[i:i+forecast_horizon])
                
        return np.array(X), np.array(y)


class WeatherFeatureEngineer:
    """Additional feature engineering for weather data (if available)."""
    
    def __init__(self):
        self.weather_features = [
            'temperature', 'humidity', 'wind_speed', 
            'solar_radiation', 'cloud_cover'
        ]
        
    def add_weather_features(self, energy_data: pd.DataFrame, 
                           weather_data: pd.DataFrame) -> pd.DataFrame:
        """
        Add weather features to energy data.
        
        Args:
            energy_data: Energy consumption data
            weather_data: Weather data with matching datetime index
            
        Returns:
            Combined dataset with weather features
        """
        # Align weather data with energy data
        weather_aligned = weather_data.reindex(energy_data.index, method='nearest')
        
        # Add weather features
        for feature in self.weather_features:
            if feature in weather_aligned.columns:
                energy_data[f'weather_{feature}'] = weather_aligned[feature]
                
                # Add lag features for weather
                energy_data[f'weather_{feature}_lag_1'] = weather_aligned[feature].shift(1)
                energy_data[f'weather_{feature}_lag_24'] = weather_aligned[feature].shift(24)
                
        return energy_data
    
    def create_cooling_heating_degree_days(self, temperature: pd.Series, 
                                         base_temp: float = 65.0) -> tuple:
        """
        Create cooling and heating degree days from temperature.
        
        Args:
            temperature: Temperature series in Fahrenheit
            base_temp: Base temperature for degree day calculation
            
        Returns:
            Tuple of (cooling_degree_days, heating_degree_days)
        """
        cdd = np.maximum(temperature - base_temp, 0)
        hdd = np.maximum(base_temp - temperature, 0)
        
        return cdd, hdd


if __name__ == "__main__":
    # Example usage
    from src.data import PJMDataLoader
    
    # Load sample data
    loader = PJMDataLoader(zone="PJME")
    train_val_data, test_data = loader.load_and_preprocess()
    
    # Engineer features
    feature_engineer = FeatureEngineer()
    
    # Create features for training data
    train_features = feature_engineer.engineer_features(
        train_val_data, 
        target_col=config.data.target_column,
        fit_scalers=True
    )
    
    # Create features for test data
    test_features = feature_engineer.engineer_features(
        test_data,
        target_col=config.data.target_column,
        fit_scalers=False
    )
    
    print(f"Training features shape: {train_features.shape}")
    print(f"Test features shape: {test_features.shape}")
    print(f"Feature columns: {feature_engineer.get_feature_importance_names(train_features, config.data.target_column)}")
