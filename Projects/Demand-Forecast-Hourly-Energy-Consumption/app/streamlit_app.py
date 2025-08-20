"""
Streamlit dashboard for energy demand forecasting.

This dashboard provides:
- Interactive forecast visualization
- Model comparison
- Historical data exploration
- Real-time predictions
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta, date
import requests
import json
from pathlib import Path
import sys

# Page configuration
st.set_page_config(
    page_title="Energy Demand Forecasting Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'forecast_data' not in st.session_state:
    st.session_state.forecast_data = None
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = None

# Utility functions
@st.cache_data(ttl=3600)
def load_sample_data():
    """Load sample historical data for demonstration."""
    # Generate sample data
    date_range = pd.date_range(
        start=datetime.now() - timedelta(days=30),
        end=datetime.now(),
        freq='H'
    )
    
    # Create realistic energy consumption pattern
    np.random.seed(42)
    base_load = 30000
    
    consumption = []
    for dt in date_range:
        # Daily pattern
        hour_effect = np.sin(2 * np.pi * dt.hour / 24) * 8000
        
        # Weekly pattern
        dow_effect = 3000 if dt.weekday() < 5 else -2000
        
        # Monthly trend
        month_effect = np.sin(2 * np.pi * dt.month / 12) * 5000
        
        # Random noise
        noise = np.random.normal(0, 2000)
        
        value = base_load + hour_effect + dow_effect + month_effect + noise
        consumption.append(max(value, 10000))
    
    return pd.DataFrame({
        'datetime': date_range,
        'consumption': consumption
    }).set_index('datetime')

def make_api_request(endpoint, data=None):
    """Make request to FastAPI backend."""
    base_url = "http://localhost:8000"
    
    try:
        if data:
            response = requests.post(f"{base_url}/{endpoint}", json=data)
        else:
            response = requests.get(f"{base_url}/{endpoint}")
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.warning("⚠️ API not available. Using demo mode.")
        return None
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None

def generate_dummy_forecast(start_date, horizon, model_name):
    """Generate dummy forecast data when API is not available."""
    forecast_dates = pd.date_range(start=start_date, periods=horizon, freq='H')
    
    # Generate realistic predictions
    np.random.seed(42)
    base_load = 32000
    
    predictions = []
    for i, dt in enumerate(forecast_dates):
        hour_effect = np.sin(2 * np.pi * dt.hour / 24) * 7000
        dow_effect = 2000 if dt.weekday() < 5 else -1500
        trend = i * 10  # Slight upward trend
        noise = np.random.normal(0, 1500)
        
        prediction = base_load + hour_effect + dow_effect + trend + noise
        predictions.append(max(prediction, 15000))
    
    # Calculate confidence intervals
    predictions = np.array(predictions)
    uncertainty = predictions * 0.08
    lower_bound = predictions - uncertainty
    upper_bound = predictions + uncertainty
    
    return {
        'datetime': forecast_dates.tolist(),
        'predictions': predictions.tolist(),
        'lower_bound': lower_bound.tolist(),
        'upper_bound': upper_bound.tolist(),
        'model_used': model_name
    }

# Main dashboard
def main():
    st.markdown('<h1 class="main-header">⚡ Energy Demand Forecasting Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Model selection
        available_models = ["xgboost", "prophet", "lstm", "ensemble"]
        selected_model = st.selectbox("Select Model", available_models, index=0)
        
        # Forecast parameters
        st.subheader("Forecast Parameters")
        
        forecast_date = st.date_input(
            "Start Date",
            value=datetime.now().date(),
            min_value=date.today(),
            max_value=date.today() + timedelta(days=30)
        )
        
        forecast_hour = st.selectbox("Start Hour", range(24), index=datetime.now().hour)
        
        horizon = st.slider("Forecast Horizon (hours)", 1, 168, 24)
        
        confidence_level = st.slider("Confidence Interval", 0.80, 0.99, 0.95, 0.01)
        
        # Action buttons
        if st.button("🔮 Generate Forecast", type="primary"):
            generate_forecast(selected_model, forecast_date, forecast_hour, horizon, confidence_level)
        
        st.divider()
        
        # API Status
        st.subheader("🔗 API Status")
        api_status = make_api_request("health")
        if api_status:
            st.success("✅ API Connected")
            st.json(api_status)
        else:
            st.warning("⚠️ Demo Mode")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Forecast visualization
        st.subheader("📈 Forecast Visualization")
        
        if st.session_state.forecast_data:
            plot_forecast()
        else:
            st.info("👆 Generate a forecast using the sidebar controls")
            
            # Show sample historical data
            st.subheader("📊 Historical Data (Last 30 Days)")
            historical_data = load_sample_data()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=historical_data.index,
                y=historical_data['consumption'],
                mode='lines',
                name='Historical Consumption',
                line=dict(color='blue', width=1)
            ))
            
            fig.update_layout(
                title="Historical Energy Consumption",
                xaxis_title="Date",
                yaxis_title="Energy Consumption (MW)",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Metrics and information
        st.subheader("📊 Forecast Metrics")
        
        if st.session_state.forecast_data:
            display_forecast_metrics()
        else:
            # Show sample metrics
            st.markdown("""
            <div class="metric-card">
                <h4>🎯 Model Performance</h4>
                <p><strong>RMSE:</strong> 1,245 MW</p>
                <p><strong>MAE:</strong> 892 MW</p>
                <p><strong>MAPE:</strong> 3.2%</p>
                <p><strong>R²:</strong> 0.94</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Model comparison
        st.subheader("🔬 Model Comparison")
        
        comparison_data = pd.DataFrame({
            'Model': ['XGBoost', 'Prophet', 'LSTM', 'Ensemble'],
            'RMSE': [1245, 1456, 1367, 1189],
            'MAE': [892, 1023, 978, 845],
            'MAPE': [3.2, 3.8, 3.5, 2.9]
        })
        
        st.dataframe(comparison_data, use_container_width=True)
        
        # Best model indicator
        best_model = comparison_data.loc[comparison_data['RMSE'].idxmin(), 'Model']
        st.success(f"🏆 Best Model: {best_model}")
    
    # Additional tabs
    st.divider()
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Detailed Analysis", "📊 Model Performance", "🔧 Feature Importance", "📋 Export Data"])
    
    with tab1:
        detailed_analysis()
    
    with tab2:
        model_performance_analysis()
    
    with tab3:
        feature_importance_analysis()
    
    with tab4:
        export_data_section()

def generate_forecast(model_name, forecast_date, forecast_hour, horizon, confidence_level):
    """Generate forecast using API or dummy data."""
    start_datetime = datetime.combine(forecast_date, datetime.min.time()) + timedelta(hours=forecast_hour)
    
    # Try API first
    api_data = {
        "start_datetime": start_datetime.isoformat(),
        "horizon": horizon,
        "model_name": model_name,
        "confidence_interval": confidence_level
    }
    
    forecast_result = make_api_request("forecast", api_data)
    
    if not forecast_result:
        # Use dummy data
        forecast_result = generate_dummy_forecast(start_datetime, horizon, model_name)
    
    st.session_state.forecast_data = forecast_result
    st.success(f"✅ Forecast generated using {model_name} model!")

def plot_forecast():
    """Plot the forecast with historical data."""
    forecast_data = st.session_state.forecast_data
    
    # Load historical data
    historical_data = load_sample_data()
    
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.7, 0.3],
        subplot_titles=("Energy Consumption Forecast", "Prediction Intervals"),
        vertical_spacing=0.1
    )
    
    # Historical data
    fig.add_trace(
        go.Scatter(
            x=historical_data.index,
            y=historical_data['consumption'],
            mode='lines',
            name='Historical',
            line=dict(color='blue', width=1),
            opacity=0.7
        ),
        row=1, col=1
    )
    
    # Forecast data
    forecast_dates = pd.to_datetime(forecast_data['datetime'])
    
    # Confidence interval
    if forecast_data.get('lower_bound') and forecast_data.get('upper_bound'):
        fig.add_trace(
            go.Scatter(
                x=list(forecast_dates) + list(forecast_dates[::-1]),
                y=forecast_data['upper_bound'] + forecast_data['lower_bound'][::-1],
                fill='toself',
                fillcolor='rgba(255, 182, 193, 0.3)',
                line=dict(color='rgba(255,255,255,0)'),
                name='Confidence Interval',
                showlegend=True
            ),
            row=1, col=1
        )
    
    # Predictions
    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=forecast_data['predictions'],
            mode='lines+markers',
            name=f'Forecast ({forecast_data["model_used"]})',
            line=dict(color='red', width=2),
            marker=dict(size=4)
        ),
        row=1, col=1
    )
    
    # Prediction intervals plot
    if forecast_data.get('lower_bound'):
        interval_width = np.array(forecast_data['upper_bound']) - np.array(forecast_data['lower_bound'])
        fig.add_trace(
            go.Scatter(
                x=forecast_dates,
                y=interval_width,
                mode='lines',
                name='Interval Width',
                line=dict(color='orange', width=2)
            ),
            row=2, col=1
        )
    
    fig.update_layout(
        title=f"Energy Demand Forecast - {forecast_data['model_used'].title()} Model",
        height=600,
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="Date/Time")
    fig.update_yaxes(title_text="Energy Consumption (MW)", row=1, col=1)
    fig.update_yaxes(title_text="Interval Width (MW)", row=2, col=1)
    
    st.plotly_chart(fig, use_container_width=True)

def display_forecast_metrics():
    """Display forecast metrics and statistics."""
    forecast_data = st.session_state.forecast_data
    
    if forecast_data:
        predictions = np.array(forecast_data['predictions'])
        
        # Calculate basic statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Min Forecast", f"{predictions.min():.0f} MW")
            st.metric("Max Forecast", f"{predictions.max():.0f} MW")
        
        with col2:
            st.metric("Mean Forecast", f"{predictions.mean():.0f} MW")
            st.metric("Std Deviation", f"{predictions.std():.0f} MW")
        
        # Peak demand information
        peak_idx = np.argmax(predictions)
        peak_time = pd.to_datetime(forecast_data['datetime'][peak_idx])
        
        st.info(f"🔴 **Peak Demand**: {predictions[peak_idx]:.0f} MW at {peak_time.strftime('%Y-%m-%d %H:%M')}")
        
        # Model confidence
        if forecast_data.get('lower_bound'):
            avg_interval = np.mean(np.array(forecast_data['upper_bound']) - np.array(forecast_data['lower_bound']))
            st.metric("Avg Prediction Interval", f"±{avg_interval/2:.0f} MW")

def detailed_analysis():
    """Detailed forecast analysis."""
    if st.session_state.forecast_data:
        forecast_data = st.session_state.forecast_data
        
        # Create DataFrame for analysis
        df = pd.DataFrame({
            'datetime': pd.to_datetime(forecast_data['datetime']),
            'prediction': forecast_data['predictions'],
            'lower_bound': forecast_data.get('lower_bound', []),
            'upper_bound': forecast_data.get('upper_bound', [])
        })
        
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.day_name()
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Hourly pattern
            hourly_avg = df.groupby('hour')['prediction'].mean()
            fig = px.line(x=hourly_avg.index, y=hourly_avg.values,
                         title="Average Consumption by Hour")
            fig.update_xaxes(title="Hour of Day")
            fig.update_yaxes(title="MW")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Daily pattern
            daily_avg = df.groupby('day_of_week')['prediction'].mean()
            fig = px.bar(x=daily_avg.index, y=daily_avg.values,
                        title="Average Consumption by Day")
            fig.update_xaxes(title="Day of Week")
            fig.update_yaxes(title="MW")
            st.plotly_chart(fig, use_container_width=True)
        
        # Data table
        st.subheader("📋 Forecast Details")
        st.dataframe(df, use_container_width=True)
    
    else:
        st.info("Generate a forecast to see detailed analysis")

def model_performance_analysis():
    """Model performance comparison and analysis."""
    st.subheader("🎯 Model Performance Metrics")
    
    # Sample performance data
    performance_data = {
        'XGBoost': {'RMSE': 1245, 'MAE': 892, 'MAPE': 3.2, 'R²': 0.94, 'Training_Time': '5.2 min'},
        'Prophet': {'RMSE': 1456, 'MAE': 1023, 'MAPE': 3.8, 'R²': 0.91, 'Training_Time': '2.1 min'},
        'LSTM': {'RMSE': 1367, 'MAE': 978, 'MAPE': 3.5, 'R²': 0.92, 'Training_Time': '15.7 min'},
        'Ensemble': {'RMSE': 1189, 'MAE': 845, 'MAPE': 2.9, 'R²': 0.95, 'Training_Time': '22.4 min'}
    }
    
    # Convert to DataFrame
    perf_df = pd.DataFrame(performance_data).T
    
    # Display metrics
    st.dataframe(perf_df, use_container_width=True)
    
    # Visualization
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(x=perf_df.index, y=perf_df['RMSE'], title="RMSE Comparison")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(x=perf_df.index, y=perf_df['R²'], title="R² Comparison")
        st.plotly_chart(fig, use_container_width=True)

def feature_importance_analysis():
    """Feature importance visualization."""
    st.subheader("🔬 Feature Importance Analysis")
    
    # Sample feature importance data
    features = ['hour', 'day_of_week', 'lag_24h', 'lag_168h', 'rolling_mean_24h', 
               'rolling_mean_168h', 'month', 'is_weekend', 'temperature', 'lag_1h']
    importance = [0.25, 0.18, 0.15, 0.12, 0.10, 0.08, 0.05, 0.03, 0.02, 0.02]
    
    fig = px.bar(x=importance, y=features, orientation='h',
                title="Feature Importance (XGBoost Model)")
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature description
    st.markdown("""
    **Feature Descriptions:**
    - **hour**: Hour of the day (0-23)
    - **day_of_week**: Day of the week (Monday=0, Sunday=6)
    - **lag_24h**: Energy consumption 24 hours ago
    - **lag_168h**: Energy consumption 1 week ago
    - **rolling_mean_24h**: 24-hour rolling average
    - **rolling_mean_168h**: 1-week rolling average
    """)

def export_data_section():
    """Data export functionality."""
    st.subheader("📁 Export Forecast Data")
    
    if st.session_state.forecast_data:
        forecast_data = st.session_state.forecast_data
        
        # Create export DataFrame
        export_df = pd.DataFrame({
            'datetime': forecast_data['datetime'],
            'prediction_mw': forecast_data['predictions'],
            'lower_bound_mw': forecast_data.get('lower_bound', []),
            'upper_bound_mw': forecast_data.get('upper_bound', []),
            'model_used': forecast_data['model_used']
        })
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            csv = export_df.to_csv(index=False)
            st.download_button(
                label="📄 Download CSV",
                data=csv,
                file_name=f"energy_forecast_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv"
            )
        
        with col2:
            json_data = export_df.to_json(orient='records', indent=2)
            st.download_button(
                label="📋 Download JSON",
                data=json_data,
                file_name=f"energy_forecast_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json"
            )
        
        with col3:
            # Excel export would require additional dependencies
            st.info("Excel export available in full version")
        
        # Preview data
        st.subheader("📊 Export Preview")
        st.dataframe(export_df.head(10), use_container_width=True)
    
    else:
        st.info("Generate a forecast first to export data")

if __name__ == "__main__":
    main()
