"""
XGBoost model implementation for energy demand forecasting.

This module provides:
- XGBoost regression with time series features
- Hyperparameter tuning with time series cross-validation
- Feature importance analysis
- Multi-step forecasting
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings

try:
    import xgboost as xgb
    from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost scikit-learn")

import matplotlib.pyplot as plt
import seaborn as sns

from configs.config import config
from src.features import FeatureEngineer


class XGBoostForecaster:
    """XGBoost-based forecasting for energy demand."""
    
    def __init__(self, xgb_config=None):
        """
        Initialize XGBoost forecaster.
        
        Args:
            xgb_config: XGBoost configuration parameters
        """
        if not XGB_AVAILABLE:
            raise ImportError("XGBoost and scikit-learn are required but not installed")
            
        self.config = xgb_config or config.xgboost
        self.model = None
        self.feature_engineer = FeatureEngineer()
        self.feature_names = None
        self.is_fitted = False
        
    def prepare_features(self, data: pd.DataFrame, target_col: str, 
                        fit_features: bool = False) -> pd.DataFrame:
        """
        Prepare features for XGBoost training.
        
        Args:
            data: Input data with datetime index
            target_col: Target column name
            fit_features: Whether to fit feature engineering (True for training)
            
        Returns:
            DataFrame with engineered features
        """
        # Engineer features
        if fit_features:
            featured_data = self.feature_engineer.engineer_features(
                data, target_col, fit_scalers=False  # Don't scale for tree models
            )
        else:
            featured_data = self.feature_engineer.engineer_features(
                data, target_col, fit_scalers=False
            )
        
        # Store feature names (excluding target)
        self.feature_names = [col for col in featured_data.columns if col != target_col]
        
        return featured_data
    
    def create_train_data(self, data: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create training data matrices for XGBoost.
        
        Args:
            data: Feature-engineered data
            target_col: Target column name
            
        Returns:
            Tuple of (X, y) arrays
        """
        # Remove rows with NaN values (from lag features)
        clean_data = data.dropna()
        
        # Separate features and target
        X = clean_data[self.feature_names].values
        y = clean_data[target_col].values
        
        return X, y
    
    def fit(self, data: pd.DataFrame, target_col: str) -> 'XGBoostForecaster':
        """
        Fit XGBoost model to training data.
        
        Args:
            data: Training data
            target_col: Target column name
            
        Returns:
            Fitted forecaster instance
        """
        print("Fitting XGBoost model...")
        
        # Prepare features
        featured_data = self.prepare_features(data, target_col, fit_features=True)
        
        # Create training data
        X, y = self.create_train_data(featured_data, target_col)
        
        # Initialize XGBoost model
        self.model = xgb.XGBRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            min_child_weight=self.config.min_child_weight,
            reg_alpha=self.config.reg_alpha,
            reg_lambda=self.config.reg_lambda,
            random_state=self.config.random_state,
            n_jobs=-1
        )
        
        # Fit model
        self.model.fit(
            X, y,
            eval_set=[(X, y)],
            early_stopping_rounds=self.config.early_stopping_rounds,
            verbose=False
        )
        
        self.is_fitted = True
        print(f"XGBoost model fitted on {len(X)} samples with {len(self.feature_names)} features")
        
        return self
    
    def predict(self, data: pd.DataFrame, target_col: str) -> np.ndarray:
        """
        Make predictions using fitted XGBoost model.
        
        Args:
            data: Input data for prediction
            target_col: Target column name
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Prepare features
        featured_data = self.prepare_features(data, target_col, fit_features=False)
        
        # Handle missing features by forward filling
        featured_data = featured_data.fillna(method='ffill').fillna(method='bfill')
        
        # Get feature matrix
        X = featured_data[self.feature_names].values
        
        # Make predictions
        predictions = self.model.predict(X)
        
        return predictions
    
    def forecast_multi_step(self, data: pd.DataFrame, target_col: str, 
                           horizon: int, method: str = 'recursive') -> np.ndarray:
        """
        Multi-step ahead forecasting.
        
        Args:
            data: Historical data
            target_col: Target column name
            horizon: Number of steps to forecast
            method: 'recursive' or 'direct'
            
        Returns:
            Array of multi-step predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before forecasting")
            
        if method == 'recursive':
            return self._forecast_recursive(data, target_col, horizon)
        elif method == 'direct':
            return self._forecast_direct(data, target_col, horizon)
        else:
            raise ValueError("method must be 'recursive' or 'direct'")
    
    def _forecast_recursive(self, data: pd.DataFrame, target_col: str, 
                          horizon: int) -> np.ndarray:
        """Recursive multi-step forecasting."""
        # Start with a copy of the data
        forecast_data = data.copy()
        predictions = []
        
        for step in range(horizon):
            # Prepare features for current step
            featured_data = self.prepare_features(forecast_data, target_col, fit_features=False)
            featured_data = featured_data.fillna(method='ffill').fillna(method='bfill')
            
            # Get the last row for prediction
            last_features = featured_data[self.feature_names].iloc[-1:].values
            
            # Make prediction
            pred = self.model.predict(last_features)[0]
            predictions.append(pred)
            
            # Create new row with prediction
            next_timestamp = forecast_data.index[-1] + pd.Timedelta(hours=1)
            new_row = pd.DataFrame({target_col: [pred]}, index=[next_timestamp])
            
            # Append to forecast data
            forecast_data = pd.concat([forecast_data, new_row])
            
        return np.array(predictions)
    
    def _forecast_direct(self, data: pd.DataFrame, target_col: str, 
                        horizon: int) -> np.ndarray:
        """Direct multi-step forecasting (requires separate models for each horizon)."""
        # This is a simplified version - in practice, you'd train separate models
        # for each horizon or use a multi-output model
        
        # For now, use recursive approach
        warnings.warn("Direct forecasting not fully implemented, using recursive method")
        return self._forecast_recursive(data, target_col, horizon)
    
    def tune_hyperparameters(self, data: pd.DataFrame, target_col: str,
                           n_iter: int = 50, cv_folds: int = 3) -> Dict[str, any]:
        """
        Tune XGBoost hyperparameters using randomized search.
        
        Args:
            data: Training data
            target_col: Target column name
            n_iter: Number of iterations for random search
            cv_folds: Number of CV folds
            
        Returns:
            Best hyperparameters
        """
        # Prepare features and data
        featured_data = self.prepare_features(data, target_col, fit_features=True)
        X, y = self.create_train_data(featured_data, target_col)
        
        # Parameter distribution for random search
        param_distributions = {
            'n_estimators': [100, 200, 500, 1000, 1500],
            'max_depth': [3, 4, 5, 6, 7, 8],
            'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
            'min_child_weight': [1, 3, 5, 7],
            'reg_alpha': [0, 0.1, 0.5, 1.0],
            'reg_lambda': [0, 0.1, 0.5, 1.0, 2.0]
        }
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=cv_folds, test_size=168)  # 1 week test
        
        # XGBoost base model
        xgb_model = xgb.XGBRegressor(
            random_state=self.config.random_state,
            n_jobs=-1
        )
        
        # Randomized search
        print(f"Tuning hyperparameters with {n_iter} iterations and {cv_folds} CV folds...")
        
        random_search = RandomizedSearchCV(
            estimator=xgb_model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring='neg_mean_squared_error',
            cv=tscv,
            random_state=self.config.random_state,
            n_jobs=-1,
            verbose=1
        )
        
        random_search.fit(X, y)
        
        best_params = random_search.best_params_
        best_score = -random_search.best_score_  # Convert back to positive RMSE
        
        print(f"Best parameters: {best_params}")
        print(f"Best CV RMSE: {np.sqrt(best_score):.4f}")
        
        return best_params
    
    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        Get feature importance from fitted XGBoost model.
        
        Args:
            importance_type: Type of importance ('gain', 'weight', 'cover')
            
        Returns:
            DataFrame with feature importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted to get feature importance")
        
        # Get importance values
        importance_values = self.model.feature_importances_
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_values
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def plot_feature_importance(self, top_n: int = 20, 
                              figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Plot feature importance.
        
        Args:
            top_n: Number of top features to plot
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        importance_df = self.get_feature_importance()
        top_features = importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.barplot(data=top_features, x='importance', y='feature', ax=ax)
        ax.set_title(f'Top {top_n} Feature Importance (XGBoost)')
        ax.set_xlabel('Importance')
        
        plt.tight_layout()
        return fig
    
    def plot_learning_curves(self, figsize: Tuple[int, int] = (12, 5)) -> plt.Figure:
        """
        Plot XGBoost learning curves.
        
        Args:
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted to plot learning curves")
        
        # Get evaluation results
        eval_results = self.model.evals_result()
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Training loss
        train_loss = eval_results['validation_0']['rmse']
        axes[0].plot(train_loss, label='Training')
        axes[0].set_title('Learning Curve')
        axes[0].set_xlabel('Boosting Round')
        axes[0].set_ylabel('RMSE')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Feature importance plot (simplified)
        importance_df = self.get_feature_importance().head(10)
        axes[1].barh(range(len(importance_df)), importance_df['importance'])
        axes[1].set_yticks(range(len(importance_df)))
        axes[1].set_yticklabels(importance_df['feature'])
        axes[1].set_title('Top 10 Feature Importance')
        axes[1].set_xlabel('Importance')
        
        plt.tight_layout()
        return fig
    
    def save_model(self, filepath: str):
        """Save fitted XGBoost model."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        self.model.save_model(filepath)
        
        # Save feature names and config
        import pickle
        with open(filepath + '.meta', 'wb') as f:
            pickle.dump({
                'feature_names': self.feature_names,
                'config': self.config
            }, f)
    
    def load_model(self, filepath: str):
        """Load fitted XGBoost model."""
        self.model = xgb.XGBRegressor()
        self.model.load_model(filepath)
        
        # Load feature names and config
        import pickle
        with open(filepath + '.meta', 'rb') as f:
            meta = pickle.load(f)
            self.feature_names = meta['feature_names']
            
        self.is_fitted = True


if __name__ == "__main__":
    # Example usage
    from src.data import PJMDataLoader
    
    # Load data
    loader = PJMDataLoader(zone="PJME")
    train_val_data, test_data = loader.load_and_preprocess()
    
    # Initialize and fit XGBoost model
    forecaster = XGBoostForecaster()
    forecaster.fit(train_val_data, config.data.target_column)
    
    # Make predictions
    predictions = forecaster.predict(test_data, config.data.target_column)
    
    print(f"Generated {len(predictions)} predictions")
    print(f"Feature importance shape: {forecaster.get_feature_importance().shape}")
    
    # Plot feature importance
    fig = forecaster.plot_feature_importance()
    plt.show()
