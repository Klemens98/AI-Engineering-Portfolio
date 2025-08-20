"""Configuration settings for the energy forecasting project."""

import os
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, field

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

@dataclass
class DataConfig:
    """Data processing configuration."""
    target_column: str = "PJME_MW"
    datetime_column: str = "Datetime"
    frequency: str = "H"
    interpolation_limit: int = 6  # hours
    test_months: int = 6
    cv_folds: int = 5
    min_train_size: int = 8760  # 1 year in hours

@dataclass
class ForecastConfig:
    """Forecasting configuration."""
    horizons: List[int] = field(default_factory=lambda: [24, 168])  # 1 day, 1 week
    metrics: List[str] = field(default_factory=lambda: ["rmse", "mae", "smape", "mase"])
    confidence_intervals: List[float] = field(default_factory=lambda: [0.8, 0.95])

@dataclass
class ProphetConfig:
    """Prophet model configuration."""
    daily_seasonality: bool = True
    weekly_seasonality: bool = True
    yearly_seasonality: bool = True
    holidays_prior_scale: float = 10.0
    changepoint_prior_scale: float = 0.05
    seasonality_prior_scale: float = 10.0
    seasonality_mode: str = "additive"
    interval_width: float = 0.8
    mcmc_samples: int = 0
    
@dataclass
class XGBoostConfig:
    """XGBoost model configuration."""
    n_estimators: int = 1000
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 1
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    random_state: int = 42

@dataclass
class LSTMConfig:
    """LSTM model configuration."""
    sequence_length: int = 168  # 1 week
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 32
    max_epochs: int = 100
    patience: int = 10
    
@dataclass
class FeatureConfig:
    """Feature engineering configuration."""
    calendar_features: List[str] = field(default_factory=lambda: [
        "hour", "day_of_week", "month", "quarter", "is_weekend", "is_holiday"
    ])
    lag_features: List[int] = field(default_factory=lambda: [1, 2, 3, 24, 48, 72, 168])
    rolling_windows: List[int] = field(default_factory=lambda: [24, 48, 168])
    rolling_stats: List[str] = field(default_factory=lambda: ["mean", "std", "min", "max"])
    weather_features: bool = False  # Enable if weather data available

# Main configuration class
@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    prophet: ProphetConfig = field(default_factory=ProphetConfig)
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    
    # Experiment tracking
    experiment_name: str = "energy_forecast"
    run_name: str = "experiment_001"
    
    # Random seed for reproducibility
    random_state: int = 42

# Create default config instance
config = Config()

# Environment variables (for sensitive data)
MLflow_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "energy-forecasting")
WANDB_API_KEY = os.getenv("WANDB_API_KEY", None)
