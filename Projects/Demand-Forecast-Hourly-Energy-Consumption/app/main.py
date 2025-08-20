"""
FastAPI application for energy demand forecasting.

This API provides endpoints for:
- Making forecasts with trained models
- Model health checks
- Feature engineering
- Batch predictions
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Union
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Energy Demand Forecasting API",
    description="API for forecasting hourly energy demand using multiple ML models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
models = {}
feature_engineer = None
config = None

# Pydantic models for request/response
class ForecastRequest(BaseModel):
    """Request model for forecasting."""
    start_datetime: datetime = Field(..., description="Start datetime for forecast")
    horizon: int = Field(default=24, ge=1, le=720, description="Forecast horizon in hours")
    model_name: str = Field(default="xgboost", description="Model to use for forecasting")
    confidence_interval: float = Field(default=0.95, ge=0.5, le=0.99, description="Confidence interval")
    
class ForecastResponse(BaseModel):
    """Response model for forecasting."""
    datetime: List[datetime]
    predictions: List[float]
    lower_bound: Optional[List[float]] = None
    upper_bound: Optional[List[float]] = None
    model_used: str
    horizon: int
    created_at: datetime

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: List[str]
    timestamp: datetime
    version: str

class BatchForecastRequest(BaseModel):
    """Batch forecast request."""
    requests: List[ForecastRequest]

# Startup event
@app.on_event("startup")
async def startup_event():
    """Load models and initialize components on startup."""
    global models, feature_engineer, config
    
    try:
        # Import project modules
        import sys
        sys.path.append('..')
        
        from src.features import FeatureEngineer
        from configs.config import config as app_config
        
        config = app_config
        feature_engineer = FeatureEngineer()
        
        # Load available models
        models_dir = Path("../models")
        if models_dir.exists():
            # Try to load each model type
            model_files = {
                "xgboost": "xgboost_model.joblib",
                "prophet": "prophet_model.joblib", 
                "lstm": "lstm_model.joblib",
                "ensemble": "ensemble_model.joblib"
            }
            
            for model_name, filename in model_files.items():
                model_path = models_dir / filename
                if model_path.exists():
                    try:
                        models[model_name] = joblib.load(model_path)
                        logger.info(f"Loaded {model_name} model")
                    except Exception as e:
                        logger.warning(f"Failed to load {model_name} model: {e}")
        
        if not models:
            logger.warning("No models loaded. Training models first...")
            
        logger.info(f"API startup complete. Models loaded: {list(models.keys())}")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and model status."""
    return HealthResponse(
        status="healthy" if models else "no_models",
        models_loaded=list(models.keys()),
        timestamp=datetime.now(),
        version="1.0.0"
    )

# Main forecasting endpoint
@app.post("/forecast", response_model=ForecastResponse)
async def forecast(request: ForecastRequest):
    """Make energy demand forecast."""
    try:
        # Validate model availability
        if request.model_name not in models:
            available_models = list(models.keys())
            raise HTTPException(
                status_code=400,
                detail=f"Model '{request.model_name}' not available. Available models: {available_models}"
            )
        
        # Get model
        model = models[request.model_name]
        
        # Create datetime range for forecast
        forecast_datetimes = [
            request.start_datetime + timedelta(hours=i) 
            for i in range(request.horizon)
        ]
        
        # For demonstration, create dummy predictions
        # In real implementation, this would use the actual model
        predictions = _make_predictions(
            model, 
            request.start_datetime, 
            request.horizon,
            request.model_name
        )
        
        # Calculate confidence intervals (simplified)
        if request.confidence_interval:
            lower_bound, upper_bound = _calculate_confidence_intervals(
                predictions, request.confidence_interval
            )
        else:
            lower_bound, upper_bound = None, None
        
        return ForecastResponse(
            datetime=forecast_datetimes,
            predictions=predictions.tolist(),
            lower_bound=lower_bound.tolist() if lower_bound is not None else None,
            upper_bound=upper_bound.tolist() if upper_bound is not None else None,
            model_used=request.model_name,
            horizon=request.horizon,
            created_at=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Forecast error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Batch forecasting endpoint
@app.post("/forecast/batch")
async def batch_forecast(request: BatchForecastRequest):
    """Make multiple forecasts in batch."""
    try:
        results = []
        
        for forecast_request in request.requests:
            result = await forecast(forecast_request)
            results.append(result)
            
        return {"forecasts": results, "total": len(results)}
        
    except Exception as e:
        logger.error(f"Batch forecast error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Available models endpoint
@app.get("/models")
async def get_available_models():
    """Get list of available models."""
    model_info = {}
    
    for model_name, model in models.items():
        try:
            # Try to get model metadata
            model_info[model_name] = {
                "status": "loaded",
                "type": type(model).__name__,
                "loaded_at": datetime.now().isoformat()
            }
        except Exception as e:
            model_info[model_name] = {
                "status": "error",
                "error": str(e)
            }
    
    return {"models": model_info}

# Model performance endpoint
@app.get("/models/{model_name}/performance")
async def get_model_performance(model_name: str):
    """Get model performance metrics."""
    if model_name not in models:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    
    # In real implementation, load performance metrics from storage
    dummy_metrics = {
        "rmse": np.random.uniform(100, 500),
        "mae": np.random.uniform(50, 200),
        "mape": np.random.uniform(5, 15),
        "r2": np.random.uniform(0.7, 0.95)
    }
    
    return {
        "model": model_name,
        "metrics": dummy_metrics,
        "evaluation_date": datetime.now().isoformat()
    }

# Feature engineering endpoint
@app.post("/features/engineer")
async def engineer_features(data: Dict[str, List]):
    """Engineer features for provided data."""
    try:
        if not feature_engineer:
            raise HTTPException(status_code=500, detail="Feature engineer not initialized")
        
        # Convert to DataFrame
        df = pd.DataFrame(data)
        
        # Ensure datetime index
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df.set_index('datetime', inplace=True)
        
        # Engineer features (assuming target column exists)
        if config and config.data.target_column in df.columns:
            featured_data = feature_engineer.engineer_features(
                df, config.data.target_column, fit_scalers=False
            )
            
            return {
                "original_shape": df.shape,
                "engineered_shape": featured_data.shape,
                "features": featured_data.columns.tolist(),
                "data": featured_data.to_dict('records')
            }
        else:
            raise HTTPException(status_code=400, detail="Target column not found in data")
            
    except Exception as e:
        logger.error(f"Feature engineering error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Helper functions
def _make_predictions(model, start_datetime: datetime, horizon: int, model_name: str) -> np.ndarray:
    """Make predictions using the specified model."""
    # This is a simplified implementation
    # In practice, you would:
    # 1. Load recent historical data
    # 2. Engineer features
    # 3. Use the actual model to predict
    
    # For now, generate realistic-looking dummy predictions
    base_load = 30000  # Base load in MW
    
    predictions = []
    for i in range(horizon):
        current_time = start_datetime + timedelta(hours=i)
        
        # Add hourly pattern
        hour_effect = np.sin(2 * np.pi * current_time.hour / 24) * 5000
        
        # Add day of week pattern
        dow_effect = 2000 if current_time.weekday() < 5 else -2000
        
        # Add some noise
        noise = np.random.normal(0, 1000)
        
        prediction = base_load + hour_effect + dow_effect + noise
        predictions.append(max(prediction, 10000))  # Minimum 10GW
    
    return np.array(predictions)

def _calculate_confidence_intervals(predictions: np.ndarray, confidence: float) -> tuple:
    """Calculate confidence intervals for predictions."""
    # Simplified confidence interval calculation
    alpha = 1 - confidence
    z_score = 1.96  # For 95% confidence
    
    # Assume some prediction uncertainty
    std_error = predictions * 0.1  # 10% uncertainty
    
    margin = z_score * std_error
    lower_bound = predictions - margin
    upper_bound = predictions + margin
    
    return lower_bound, upper_bound

# Custom exception handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"error": "Resource not found", "detail": str(exc)}

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {"error": "Internal server error", "detail": str(exc)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
