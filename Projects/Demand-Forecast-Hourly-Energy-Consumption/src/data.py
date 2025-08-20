"""
Data loading, preprocessing and validation utilities.

This module handles:
- Loading raw PJM data files
- Data cleaning and preprocessing
- Train/validation/test splits
- Time series validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import warnings
from sklearn.model_selection import TimeSeriesSplit
import holidays

from configs.config import config, DATA_RAW, DATA_PROCESSED


class PJMDataLoader:
    """Load and preprocess PJM hourly energy consumption data."""
    
    def __init__(self, zone: str = "PJME"):
        """
        Initialize data loader.
        
        Args:
            zone: PJM zone code (PJME, AEP, COMED, etc.)
        """
        self.zone = zone
        self.config = config.data
        
    def load_raw_data(self) -> pd.DataFrame:
        """Load raw CSV data for the specified zone."""
        filename = f"{self.zone}_hourly.csv"
        filepath = DATA_RAW / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")
            
        print(f"Loading data from {filepath}")
        data = pd.read_csv(filepath)
        
        print(f"Loaded {len(data)} rows")
        print(f"Columns: {list(data.columns)}")
        print(f"Date range: {data[self.config.datetime_column].min()} to {data[self.config.datetime_column].max()}")
        
        return data
    
    def preprocess_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess the raw data.
        
        Steps:
        1. Parse datetime and set as index
        2. Remove duplicates
        3. Enforce hourly frequency
        4. Handle missing values
        5. Add basic time features
        """
        print("Starting data preprocessing...")
        
        # Parse datetime
        data = data.copy()
        data[self.config.datetime_column] = pd.to_datetime(data[self.config.datetime_column])
        
        # Remove exact duplicates
        initial_len = len(data)
        data = data.drop_duplicates(subset=self.config.datetime_column)
        print(f"Removed {initial_len - len(data)} duplicate rows")
        
        # Handle multiple readings for same datetime (aggregate)
        if data[self.config.datetime_column].duplicated().any():
            print("Found duplicate timestamps, aggregating by mean...")
            data = data.groupby(self.config.datetime_column).mean().reset_index()
        
        # Set datetime index
        data.set_index(self.config.datetime_column, inplace=True)
        data.index.name = 'datetime'
        
        # Enforce hourly frequency
        data = data.asfreq(self.config.frequency)
        print(f"Resampled to {self.config.frequency} frequency: {len(data)} rows")
        
        # Handle missing values
        missing_before = data[self.config.target_column].isna().sum()
        print(f"Missing values before interpolation: {missing_before}")
        
        # Interpolate small gaps
        data[self.config.target_column] = data[self.config.target_column].interpolate(
            method='linear', 
            limit=self.config.interpolation_limit
        )
        
        missing_after = data[self.config.target_column].isna().sum()
        print(f"Missing values after interpolation: {missing_after}")
        
        # Add basic time features
        data = self._add_time_features(data)
        
        return data
    
    def _add_time_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add basic calendar features."""
        data['hour'] = data.index.hour
        data['day_of_week'] = data.index.dayofweek
        data['month'] = data.index.month
        data['quarter'] = data.index.quarter
        data['is_weekend'] = data.index.dayofweek.isin([5, 6]).astype(int)
        
        # Add US holidays
        us_holidays = holidays.US()
        data['is_holiday'] = data.index.date.map(lambda x: x in us_holidays).astype(int)
        
        return data
    
    def create_splits(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create train/validation/test splits.
        
        Strategy:
        - Test: Last 6 months
        - Train/Val: Everything before test, with time-based CV
        """
        # Calculate split points
        total_hours = len(data)
        test_hours = self.config.test_months * 30 * 24  # Approximate
        
        # Ensure we have enough data
        if total_hours < self.config.min_train_size + test_hours:
            raise ValueError(f"Insufficient data. Need at least {self.config.min_train_size + test_hours} hours")
        
        # Split data
        test_start_idx = len(data) - test_hours
        
        train_val_data = data.iloc[:test_start_idx].copy()
        test_data = data.iloc[test_start_idx:].copy()
        
        print(f"Train/Val period: {train_val_data.index[0]} to {train_val_data.index[-1]} ({len(train_val_data)} hours)")
        print(f"Test period: {test_data.index[0]} to {test_data.index[-1]} ({len(test_data)} hours)")
        
        return train_val_data, test_data
    
    def get_cv_splits(self, train_val_data: pd.DataFrame) -> TimeSeriesSplit:
        """Create time series cross-validation splits."""
        tscv = TimeSeriesSplit(
            n_splits=self.config.cv_folds,
            test_size=24*7*4  # 4 weeks test per fold
        )
        return tscv
    
    def load_and_preprocess(self, save_processed: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Complete data loading and preprocessing pipeline.
        
        Returns:
            Tuple of (train_val_data, test_data)
        """
        # Check if processed data already exists
        processed_file = DATA_PROCESSED / f"{self.zone}_processed.csv"
        
        if processed_file.exists():
            print(f"Loading existing processed data from {processed_file}")
            data = pd.read_csv(processed_file, index_col='datetime', parse_dates=True)
        else:
            # Load and process raw data
            raw_data = self.load_raw_data()
            data = self.preprocess_data(raw_data)
            
            # Save processed data
            if save_processed:
                DATA_PROCESSED.mkdir(exist_ok=True)
                data.to_csv(processed_file)
                print(f"Saved processed data to {processed_file}")
        
        # Create splits
        train_val_data, test_data = self.create_splits(data)
        
        return train_val_data, test_data
    
    def validate_data(self, data: pd.DataFrame) -> Dict[str, any]:
        """Validate data quality and return summary statistics."""
        validation_results = {
            'total_hours': len(data),
            'missing_values': data[self.config.target_column].isna().sum(),
            'missing_percentage': data[self.config.target_column].isna().mean() * 100,
            'date_range': {
                'start': data.index.min(),
                'end': data.index.max()
            },
            'target_stats': data[self.config.target_column].describe().to_dict(),
            'frequency_check': data.index.inferred_freq,
            'duplicates': data.index.duplicated().sum(),
            'outliers': self._detect_outliers(data[self.config.target_column])
        }
        
        return validation_results
    
    def _detect_outliers(self, series: pd.Series, method: str = 'iqr') -> Dict[str, int]:
        """Detect outliers using IQR method."""
        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (series < lower_bound) | (series > upper_bound)
            
            return {
                'count': outliers.sum(),
                'percentage': outliers.mean() * 100,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }


def get_multiple_zones() -> Dict[str, pd.DataFrame]:
    """Load data for multiple PJM zones."""
    zones = ['PJME', 'AEP', 'COMED', 'PJMW', 'DOM']
    zone_data = {}
    
    for zone in zones:
        try:
            loader = PJMDataLoader(zone=zone)
            train_val, test = loader.load_and_preprocess()
            zone_data[zone] = pd.concat([train_val, test])
            print(f"Loaded {zone}: {len(zone_data[zone])} hours")
        except FileNotFoundError:
            print(f"Warning: Data file for {zone} not found, skipping...")
    
    return zone_data


if __name__ == "__main__":
    # Load and preprocess PJME data
    loader = PJMDataLoader(zone="PJME")
    train_val_data, test_data = loader.load_and_preprocess()
    
    # Validate data
    validation_results = loader.validate_data(pd.concat([train_val_data, test_data]))
    
    print("\n=== Data Validation Results ===")
    for key, value in validation_results.items():
        print(f"{key}: {value}")
    
    print(f"\nData successfully processed!")
    print(f"Train/Val data shape: {train_val_data.shape}")
    print(f"Test data shape: {test_data.shape}")

