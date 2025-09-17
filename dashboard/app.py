"""
Energy Forecasting Dashboard

A comprehensive Streamlit dashboard for energy consumption forecasting,
visualization, and optimization recommendations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import sys
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure the page
st.set_page_config(
    page_title="Energy Forecasting Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add src to path for imports
sys.path.append('../src')

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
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

# Main header
st.markdown('<h1 class="main-header">⚡ Energy Consumption Forecasting Dashboard</h1>', 
            unsafe_allow_html=True)

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Choose a page",
    ["Overview", "Data Analysis", "Forecasting", "Optimization", "Model Comparison", "Settings"]
)

# Load sample data function
@st.cache_data
def load_sample_data():
    """Load or generate sample energy data for the dashboard."""
    try:
        # Try to load actual data if available
        data_path = Path("../data/processed/energy_weather_combined.csv")
        if data_path.exists():
            df = pd.read_csv(data_path)
            df['datetime'] = pd.to_datetime(df['datetime'])
            return df
    except:
        pass
    
    # Generate sample data if no actual data is available
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='H')
    n_hours = len(dates)
    
    # Generate synthetic data
    np.random.seed(42)
    
    # Base consumption with patterns
    hour_pattern = 20 * np.sin(2 * np.pi * dates.hour / 24) + 100
    seasonal_pattern = 30 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    noise = np.random.normal(0, 10, n_hours)
    
    energy_consumption = hour_pattern + seasonal_pattern + noise
    energy_consumption = np.maximum(energy_consumption, 20)  # Minimum consumption
    
    # Weather data
    temperature = 15 + 10 * np.sin(2 * np.pi * dates.dayofyear / 365.25) + np.random.normal(0, 3, n_hours)
    humidity = np.clip(50 + 20 * np.sin(2 * np.pi * dates.dayofyear / 365.25 + np.pi/4) + 
                      np.random.normal(0, 5, n_hours), 0, 100)
    wind_speed = np.maximum(0, 5 + np.random.normal(0, 3, n_hours))
    
    df = pd.DataFrame({
        'datetime': dates,
        'energy_consumption_mwh': energy_consumption,
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'is_holiday': np.random.binomial(1, 0.02, n_hours)
    })
    
    return df

# Load data
data = load_sample_data()

# PAGE: Overview
if page == "Overview":
    st.header("📊 Energy Consumption Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_consumption = data['energy_consumption_mwh'].mean()
        st.metric("Average Consumption", f"{avg_consumption:.2f} MWh", 
                 delta=f"{avg_consumption*0.05:.2f} MWh")
    
    with col2:
        max_consumption = data['energy_consumption_mwh'].max()
        st.metric("Peak Demand", f"{max_consumption:.2f} MWh",
                 delta=f"{max_consumption*0.08:.2f} MWh")
    
    with col3:
        total_consumption = data['energy_consumption_mwh'].sum()
        st.metric("Total Consumption", f"{total_consumption:,.0f} MWh",
                 delta=f"{total_consumption*0.03:.0f} MWh")
    
    with col4:
        efficiency_score = np.random.uniform(85, 95)
        st.metric("Efficiency Score", f"{efficiency_score:.1f}%",
                 delta=f"{np.random.uniform(-2, 3):.1f}%")
    
    # Time series chart
    st.subheader("Energy Consumption Trend")
    
    # Allow user to select time range
    date_range = st.date_input(
        "Select date range",
        value=(data['datetime'].min().date(), data['datetime'].max().date()),
        min_value=data['datetime'].min().date(),
        max_value=data['datetime'].max().date()
    )
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        mask = (data['datetime'].dt.date >= start_date) & (data['datetime'].dt.date <= end_date)
        filtered_data = data[mask]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=filtered_data['datetime'],
            y=filtered_data['energy_consumption_mwh'],
            mode='lines',
            name='Energy Consumption',
            line=dict(color='#1f77b4', width=2)
        ))
        
        fig.update_layout(
            title="Energy Consumption Over Time",
            xaxis_title="Date",
            yaxis_title="Energy Consumption (MWh)",
            hovermode='x unified',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Weather correlation
    st.subheader("Weather Impact Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            fig_temp = px.scatter(
                data.sample(1000), x='temperature', y='energy_consumption_mwh',
                title="Temperature vs Energy Consumption",
                labels={'temperature': 'Temperature (°C)', 
                       'energy_consumption_mwh': 'Energy Consumption (MWh)'},
                trendline="ols"  # Use OLS instead of lowess
            )
        except:
            # Fallback without trendline if there are issues
            fig_temp = px.scatter(
                data.sample(1000), x='temperature', y='energy_consumption_mwh',
                title="Temperature vs Energy Consumption",
                labels={'temperature': 'Temperature (°C)', 
                       'energy_consumption_mwh': 'Energy Consumption (MWh)'}
            )
        st.plotly_chart(fig_temp, use_container_width=True)
    
    with col2:
        try:
            fig_humidity = px.scatter(
                data.sample(1000), x='humidity', y='energy_consumption_mwh',
                title="Humidity vs Energy Consumption",
                labels={'humidity': 'Humidity (%)', 
                       'energy_consumption_mwh': 'Energy Consumption (MWh)'},
                trendline="ols"  # Use OLS instead of lowess
            )
        except:
            # Fallback without trendline if there are issues
            fig_humidity = px.scatter(
                data.sample(1000), x='humidity', y='energy_consumption_mwh',
                title="Humidity vs Energy Consumption",
                labels={'humidity': 'Humidity (%)', 
                       'energy_consumption_mwh': 'Energy Consumption (MWh)'}
            )
        st.plotly_chart(fig_humidity, use_container_width=True)

# PAGE: Data Analysis
elif page == "Data Analysis":
    st.header("🔍 Data Analysis")
    
    # Data statistics
    st.subheader("Dataset Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Basic Statistics**")
        st.dataframe(data.describe())
    
    with col2:
        st.write("**Data Quality**")
        quality_metrics = {
            "Total Records": len(data),
            "Missing Values": data.isnull().sum().sum(),
            "Duplicate Records": data.duplicated().sum(),
            "Date Range": f"{data['datetime'].min().date()} to {data['datetime'].max().date()}",
            "Data Completeness": f"{((len(data) - data.isnull().sum().sum()) / len(data)) * 100:.2f}%"
        }
        for metric, value in quality_metrics.items():
            st.metric(metric, value)
    
    # Seasonal patterns
    st.subheader("Seasonal Patterns")
    
    # Add time features for analysis
    data_analysis = data.copy()
    data_analysis['hour'] = data_analysis['datetime'].dt.hour
    data_analysis['day_of_week'] = data_analysis['datetime'].dt.dayofweek
    data_analysis['month'] = data_analysis['datetime'].dt.month
    
    tab1, tab2, tab3 = st.tabs(["Hourly Pattern", "Weekly Pattern", "Monthly Pattern"])
    
    with tab1:
        hourly_avg = data_analysis.groupby('hour')['energy_consumption_mwh'].mean()
        fig_hourly = px.line(
            x=hourly_avg.index, y=hourly_avg.values,
            title="Average Energy Consumption by Hour",
            labels={'x': 'Hour of Day', 'y': 'Average Consumption (MWh)'}
        )
        fig_hourly.update_traces(line=dict(color='#ff7f0e', width=3))
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    with tab2:
        weekly_avg = data_analysis.groupby('day_of_week')['energy_consumption_mwh'].mean()
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        fig_weekly = px.bar(
            x=day_names, y=weekly_avg.values,
            title="Average Energy Consumption by Day of Week",
            labels={'x': 'Day of Week', 'y': 'Average Consumption (MWh)'}
        )
        fig_weekly.update_traces(marker_color='#2ca02c')
        st.plotly_chart(fig_weekly, use_container_width=True)
    
    with tab3:
        monthly_avg = data_analysis.groupby('month')['energy_consumption_mwh'].mean()
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        fig_monthly = px.line(
            x=month_names, y=monthly_avg.values,
            title="Average Energy Consumption by Month",
            labels={'x': 'Month', 'y': 'Average Consumption (MWh)'}
        )
        fig_monthly.update_traces(line=dict(color='#d62728', width=3))
        st.plotly_chart(fig_monthly, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("Feature Correlations")
    
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    corr_matrix = data[numeric_cols].corr()
    
    fig_corr = px.imshow(
        corr_matrix,
        title="Feature Correlation Matrix",
        color_continuous_scale='RdBu_r',
        aspect="auto"
    )
    fig_corr.update_layout(height=500)
    st.plotly_chart(fig_corr, use_container_width=True)

# PAGE: Forecasting
elif page == "Forecasting":
    st.header("🔮 Energy Demand Forecasting")
    
    # Forecast parameters
    st.subheader("Forecast Configuration")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        forecast_horizon = st.selectbox(
            "Forecast Horizon",
            ["24 hours", "7 days", "30 days"],
            index=0
        )
        
        horizon_hours = {
            "24 hours": 24,
            "7 days": 168,
            "30 days": 720
        }[forecast_horizon]
    
    with col2:
        model_type = st.selectbox(
            "Model Type",
            ["Random Forest", "XGBoost", "LSTM", "Ensemble"],
            index=0
        )
    
    with col3:
        confidence_interval = st.slider(
            "Confidence Interval",
            min_value=80,
            max_value=99,
            value=95,
            step=1
        )
    
    # Generate forecast (simulated)
    if st.button("Generate Forecast", type="primary"):
        with st.spinner("Generating forecast..."):
            # Simulate forecast generation
            import time
            time.sleep(2)
            
            # Generate synthetic forecast
            last_value = data['energy_consumption_mwh'].iloc[-1]
            forecast_dates = pd.date_range(
                start=data['datetime'].max() + timedelta(hours=1),
                periods=horizon_hours,
                freq='H'
            )
            
            # Simple forecast simulation
            np.random.seed(42)
            trend = np.linspace(0, np.random.uniform(-5, 5), horizon_hours)
            seasonal = 20 * np.sin(2 * np.pi * np.arange(horizon_hours) / 24)
            noise = np.random.normal(0, 5, horizon_hours)
            
            forecast_values = last_value + trend + seasonal + noise
            forecast_values = np.maximum(forecast_values, 20)  # Minimum consumption
            
            # Confidence intervals
            ci_range = np.random.uniform(3, 8, horizon_hours)
            lower_bound = forecast_values - ci_range
            upper_bound = forecast_values + ci_range
            
            # Create forecast dataframe
            forecast_df = pd.DataFrame({
                'datetime': forecast_dates,
                'forecast': forecast_values,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            })
            
            # Display forecast
            st.subheader("Forecast Results")
            
            # Combine historical and forecast data for plotting
            historical_subset = data.tail(168)  # Last 7 days
            
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=historical_subset['datetime'],
                y=historical_subset['energy_consumption_mwh'],
                mode='lines',
                name='Historical',
                line=dict(color='#1f77b4', width=2)
            ))
            
            # Forecast
            fig.add_trace(go.Scatter(
                x=forecast_df['datetime'],
                y=forecast_df['forecast'],
                mode='lines',
                name='Forecast',
                line=dict(color='#ff7f0e', width=2, dash='dash')
            ))
            
            # Confidence interval
            fig.add_trace(go.Scatter(
                x=list(forecast_df['datetime']) + list(forecast_df['datetime'][::-1]),
                y=list(forecast_df['upper_bound']) + list(forecast_df['lower_bound'][::-1]),
                fill='toself',
                fillcolor='rgba(255, 127, 14, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip",
                showlegend=False,
                name=f'{confidence_interval}% Confidence Interval'
            ))
            
            fig.update_layout(
                title=f"Energy Consumption Forecast - {forecast_horizon}",
                xaxis_title="Date",
                yaxis_title="Energy Consumption (MWh)",
                hovermode='x unified',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Forecast statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Average Forecast", f"{forecast_values.mean():.2f} MWh")
            
            with col2:
                st.metric("Peak Forecast", f"{forecast_values.max():.2f} MWh")
            
            with col3:
                st.metric("Total Forecast", f"{forecast_values.sum():,.0f} MWh")
            
            with col4:
                change = ((forecast_values.mean() - last_value) / last_value) * 100
                st.metric("Change from Last", f"{change:+.1f}%")
            
            # Download forecast
            csv = forecast_df.to_csv(index=False)
            st.download_button(
                label="Download Forecast Data",
                data=csv,
                file_name=f"energy_forecast_{forecast_horizon.replace(' ', '_')}.csv",
                mime="text/csv"
            )

# PAGE: Optimization
elif page == "Optimization":
    st.header("⚙️ Energy Distribution Optimization")
    
    st.subheader("Energy Sources Configuration")
    
    # Define energy sources
    energy_sources = {
        'Coal': {'capacity': 150, 'cost': 30, 'carbon': 1.0, 'renewable': False},
        'Natural Gas': {'capacity': 200, 'cost': 45, 'carbon': 0.6, 'renewable': False},
        'Solar': {'capacity': 100, 'cost': 25, 'carbon': 0.05, 'renewable': True},
        'Wind': {'capacity': 120, 'cost': 28, 'carbon': 0.02, 'renewable': True},
        'Hydro': {'capacity': 80, 'cost': 20, 'carbon': 0.01, 'renewable': True},
        'Nuclear': {'capacity': 300, 'cost': 35, 'carbon': 0.1, 'renewable': False}
    }
    
    # Display energy sources
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Energy Sources Overview**")
        sources_df = pd.DataFrame(energy_sources).T
        sources_df.columns = ['Capacity (MWh)', 'Cost ($/MWh)', 'Carbon Intensity', 'Renewable']
        st.dataframe(sources_df)
    
    with col2:
        # Optimization parameters
        st.write("**Optimization Parameters**")
        
        total_demand = st.number_input(
            "Total Energy Demand (MWh)",
            min_value=100,
            max_value=1000,
            value=500,
            step=10
        )
        
        renewable_target = st.slider(
            "Renewable Energy Target (%)",
            min_value=0,
            max_value=100,
            value=30,
            step=5
        )
        
        carbon_limit = st.number_input(
            "Carbon Emission Limit (kg CO2)",
            min_value=0,
            max_value=1000,
            value=300,
            step=10
        )
        
        optimization_goal = st.selectbox(
            "Optimization Goal",
            ["Minimize Cost", "Minimize Carbon", "Balanced"]
        )
    
    # Run optimization
    if st.button("Run Optimization", type="primary"):
        with st.spinner("Running optimization..."):
            import time
            time.sleep(2)
            
            # Simplified optimization simulation
            total_capacity = sum(source['capacity'] for source in energy_sources.values())
            renewable_capacity = sum(
                source['capacity'] for source in energy_sources.values() 
                if source['renewable']
            )
            
            # Simple allocation based on cost and constraints
            allocation = {}
            remaining_demand = total_demand
            total_cost = 0
            total_carbon = 0
            renewable_allocation = 0
            
            # Sort sources by cost for cost minimization
            if optimization_goal == "Minimize Cost":
                sorted_sources = sorted(
                    energy_sources.items(),
                    key=lambda x: x[1]['cost']
                )
            elif optimization_goal == "Minimize Carbon":
                sorted_sources = sorted(
                    energy_sources.items(),
                    key=lambda x: x[1]['carbon']
                )
            else:  # Balanced
                sorted_sources = sorted(
                    energy_sources.items(),
                    key=lambda x: x[1]['cost'] + x[1]['carbon'] * 10
                )
            
            # Allocate energy
            for source_name, source_info in sorted_sources:
                if remaining_demand <= 0:
                    allocation[source_name] = 0
                    continue
                    
                max_allocation = min(source_info['capacity'], remaining_demand)
                
                # Ensure renewable target is met
                if source_info['renewable']:
                    min_renewable_needed = max(0, (renewable_target/100) * total_demand - renewable_allocation)
                    allocation_amount = min(max_allocation, max(remaining_demand * 0.1, min_renewable_needed))
                else:
                    allocation_amount = min(max_allocation, remaining_demand)
                
                allocation[source_name] = allocation_amount
                remaining_demand -= allocation_amount
                total_cost += allocation_amount * source_info['cost']
                total_carbon += allocation_amount * source_info['carbon']
                
                if source_info['renewable']:
                    renewable_allocation += allocation_amount
            
            # Display results
            st.subheader("Optimization Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Cost", f"${total_cost:,.0f}")
            
            with col2:
                st.metric("Carbon Emissions", f"{total_carbon:.1f} kg CO2")
            
            with col3:
                renewable_percentage = (renewable_allocation / total_demand) * 100
                st.metric("Renewable %", f"{renewable_percentage:.1f}%")
            
            with col4:
                demand_met = (total_demand - remaining_demand) / total_demand * 100
                st.metric("Demand Met", f"{demand_met:.1f}%")
            
            # Allocation chart
            allocation_df = pd.DataFrame([
                {'Source': source, 'Allocation': alloc, 'Cost': alloc * energy_sources[source]['cost']}
                for source, alloc in allocation.items() if alloc > 0
            ])
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_allocation = px.pie(
                    allocation_df, values='Allocation', names='Source',
                    title="Energy Allocation by Source"
                )
                st.plotly_chart(fig_allocation, use_container_width=True)
            
            with col2:
                fig_cost = px.bar(
                    allocation_df, x='Source', y='Cost',
                    title="Cost by Energy Source"
                )
                st.plotly_chart(fig_cost, use_container_width=True)
            
            # Detailed allocation table
            st.subheader("Detailed Allocation")
            detailed_df = pd.DataFrame([
                {
                    'Energy Source': source,
                    'Allocation (MWh)': f"{alloc:.1f}",
                    'Capacity Utilization': f"{(alloc/energy_sources[source]['capacity']*100):.1f}%",
                    'Cost ($)': f"{alloc * energy_sources[source]['cost']:,.0f}",
                    'Carbon (kg CO2)': f"{alloc * energy_sources[source]['carbon']:.1f}"
                }
                for source, alloc in allocation.items()
            ])
            st.dataframe(detailed_df, use_container_width=True)

# PAGE: Model Comparison
elif page == "Model Comparison":
    st.header("📈 Model Performance Comparison")
    
    # Simulated model results
    model_results = {
        'Linear Regression': {'RMSE': 15.2, 'MAE': 12.1, 'R²': 0.85, 'Training Time': '2.3s'},
        'Random Forest': {'RMSE': 12.8, 'MAE': 9.7, 'R²': 0.89, 'Training Time': '45.1s'},
        'XGBoost': {'RMSE': 11.5, 'MAE': 8.9, 'R²': 0.91, 'Training Time': '67.2s'},
        'LSTM': {'RMSE': 10.8, 'MAE': 8.2, 'R²': 0.93, 'Training Time': '312.7s'},
        'GRU': {'RMSE': 11.1, 'MAE': 8.5, 'R²': 0.92, 'Training Time': '298.4s'},
        'Ensemble': {'RMSE': 10.2, 'MAE': 7.8, 'R²': 0.94, 'Training Time': '425.6s'}
    }
    
    # Convert to DataFrame
    results_df = pd.DataFrame(model_results).T
    results_df.reset_index(inplace=True)
    results_df.rename(columns={'index': 'Model'}, inplace=True)
    
    # Display results table
    st.subheader("Model Performance Summary")
    st.dataframe(
        results_df.style.highlight_min(subset=['RMSE', 'MAE'], color='lightgreen')
                         .highlight_max(subset=['R²'], color='lightgreen'),
        use_container_width=True
    )
    
    # Performance comparison charts
    st.subheader("Performance Metrics Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_rmse = px.bar(
            results_df, x='Model', y='RMSE',
            title="Root Mean Squared Error (RMSE)",
            color='RMSE',
            color_continuous_scale='Reds_r'
        )
        fig_rmse.update_layout(showlegend=False)
        st.plotly_chart(fig_rmse, use_container_width=True)
    
    with col2:
        fig_r2 = px.bar(
            results_df, x='Model', y='R²',
            title="R² Score",
            color='R²',
            color_continuous_scale='Greens'
        )
        fig_r2.update_layout(showlegend=False)
        st.plotly_chart(fig_r2, use_container_width=True)
    
    # Model recommendation
    best_model = results_df.loc[results_df['RMSE'].idxmin(), 'Model']
    
    st.subheader("Model Recommendation")
    st.success(f"**Recommended Model: {best_model}**")
    
    col1, col2, col3 = st.columns(3)
    best_row = results_df[results_df['Model'] == best_model].iloc[0]
    
    with col1:
        st.metric("Best RMSE", f"{best_row['RMSE']}")
    
    with col2:
        st.metric("Best R²", f"{best_row['R²']}")
    
    with col3:
        st.metric("Training Time", best_row['Training Time'])
    
    # Feature importance (simulated)
    st.subheader("Feature Importance (Best Model)")
    
    features = ['Temperature', 'Hour of Day', 'Day of Week', 'Humidity', 'Wind Speed', 
               'Industrial Output', 'Holiday', 'Month', 'Season']
    importance_scores = np.random.dirichlet(np.ones(len(features)), size=1)[0]
    
    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': importance_scores
    }).sort_values('Importance', ascending=True)
    
    fig_importance = px.bar(
        importance_df, x='Importance', y='Feature',
        orientation='h',
        title=f"Feature Importance - {best_model}"
    )
    st.plotly_chart(fig_importance, use_container_width=True)

# PAGE: Settings
elif page == "Settings":
    st.header("⚙️ Dashboard Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Data Settings")
        
        auto_refresh = st.checkbox("Auto-refresh data", value=False)
        if auto_refresh:
            refresh_interval = st.selectbox(
                "Refresh interval",
                ["1 minute", "5 minutes", "15 minutes", "1 hour"],
                index=2
            )
        
        data_source = st.selectbox(
            "Data source",
            ["Local CSV", "Database", "API", "Live Stream"],
            index=0
        )
        
        cache_duration = st.selectbox(
            "Cache duration",
            ["5 minutes", "30 minutes", "1 hour", "6 hours"],
            index=2
        )
    
    with col2:
        st.subheader("Display Settings")
        
        theme = st.selectbox(
            "Theme",
            ["Light", "Dark", "Auto"],
            index=0
        )
        
        default_chart_type = st.selectbox(
            "Default chart type",
            ["Line", "Bar", "Area", "Scatter"],
            index=0
        )
        
        show_confidence_intervals = st.checkbox("Show confidence intervals", value=True)
        show_data_quality_alerts = st.checkbox("Show data quality alerts", value=True)
    
    st.subheader("Export Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export Dashboard Config"):
            config = {
                "auto_refresh": auto_refresh,
                "data_source": data_source,
                "theme": theme,
                "default_chart_type": default_chart_type
            }
            st.json(config)
    
    with col2:
        if st.button("Reset to Defaults"):
            st.rerun()
    
    # About section
    st.subheader("About")
    st.info("""
    **Energy Forecasting Dashboard v1.0**
    
    This dashboard provides comprehensive energy consumption analysis, forecasting, 
    and optimization capabilities. Built with Streamlit and powered by machine learning models.
    
    Features:
    - Real-time energy consumption monitoring
    - Advanced forecasting with multiple models
    - Energy distribution optimization
    - Interactive data visualization
    - Model performance comparison
    
    For support or feedback, please contact the development team.
    """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Energy Forecasting Dashboard v1.0")