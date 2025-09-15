import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from streamlit_folium import folium_static
import folium
from streamlit_lottie import st_lottie
import pydeck as pdk
import requests
import json
from typing import Dict, List, Optional

# Import custom modules
from modules.data_processor import DataProcessor
from modules.ml_models import MLModels
from modules.global_data import GlobalDataManager
from modules.climate_projections import ClimateProjections
from modules.advanced_ml import AdvancedMLModels
from modules.computer_vision import ComputerVision
from modules.nlp_analysis import NLPAnalysis
from modules.alert_system import AlertSystem
from modules.report_generator import ReportGenerator
from modules.risk_analysis import RiskAnalysis
from modules.risk_analyzer import RiskAnalyzer
from modules.visualizations import Visualizations
from modules.data_processing import DataProcessor
from modules.visualization import Visualization
from modules.interactive_map import InteractiveWorldMap
from modules.weather_animations import WeatherAnimations
from modules.prediction_engine import PredictionEngine
from modules.live_weather_effects import LiveWeatherEffects
from missing_functions import *

# Page configuration
st.set_page_config(
    page_title="🌍 Advanced Global Climate Risk & Disaster Management System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for climate-themed UI
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-attachment: fixed;
    }
    
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .country-selector {
        background: linear-gradient(135deg, #74b9ff 0%, #0984e3 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .climate-animation {
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 1rem 0;
        animation: float 3s ease-in-out infinite;
    }
    
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
        100% { transform: translateY(0px); }
    }
    
    @keyframes pulse {
        0% { transform: scale(1); opacity: 0.8; }
        50% { transform: scale(1.1); opacity: 1; }
        100% { transform: scale(1); opacity: 0.8; }
    }
    
    .alert-high { 
        background: linear-gradient(135deg, #ff4444 0%, #cc0000 100%); 
        color: white; 
        padding: 1rem; 
        border-radius: 10px; 
        box-shadow: 0 4px 15px rgba(255, 68, 68, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .alert-medium { 
        background: linear-gradient(135deg, #ffaa00 0%, #ff8800 100%); 
        color: white; 
        padding: 1rem; 
        border-radius: 10px; 
        box-shadow: 0 4px 15px rgba(255, 170, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .alert-low { 
        background: linear-gradient(135deg, #44ff44 0%, #00cc00 100%); 
        color: white; 
        padding: 1rem; 
        border-radius: 10px; 
        box-shadow: 0 4px 15px rgba(68, 255, 68, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .projection-card {
        background: linear-gradient(135deg, #fd79a8 0%, #fdcb6e 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem;
        color: white;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    /* Climate-themed background pattern */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background-image: 
            radial-gradient(circle at 20% 80%, rgba(120, 119, 198, 0.3) 0%, transparent 50%),
            radial-gradient(circle at 80% 20%, rgba(255, 119, 198, 0.3) 0%, transparent 50%),
            radial-gradient(circle at 40% 40%, rgba(120, 219, 255, 0.3) 0%, transparent 50%);
        z-index: -1;
        pointer-events: none;
    }
</style>
""", unsafe_allow_html=True)

def load_lottie_animation(url: str):
    """Load Lottie animation from URL"""
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

def get_climate_animations() -> Dict[str, str]:
    """Get climate-themed Lottie animation URLs"""
    return {
        'rain': 'https://lottie.host/4db68bbd-31f6-4cd0-b6ab-e2649268a996/FXss5Kqb3w.json',
        'clouds': 'https://lottie.host/b7c3b0e5-8c7e-4f7b-9c4d-2e5f1a8b9c0d/CloudAnimation.json',
        'lightning': 'https://lottie.host/c8d4e1f6-9d0e-5g8c-ad5e-3f6g2b9d0e1f/Lightning.json',
        'sun': 'https://lottie.host/d9e5f2g7-ae1f-6h9d-be6f-4g7h3c0e2f3g/SunAnimation.json',
        'rainbow': 'https://lottie.host/eaf6g3h8-bf2g-7i0e-cf7g-5h8i4d1f3g4h/Rainbow.json',
        'earth': 'https://lottie.host/fag7h4i9-cg3h-8j1f-dg8h-6i9j5e2g4h5i/EarthAnimation.json'
    }

def display_climate_animation(animation_type: str, height: int = 200, key: str = None):
    """Display climate-themed animation"""
    # Simple emoji-based animations as fallback
    emoji_animations = {
        'rain': '🌧️💧☔',
        'clouds': '☁️⛅🌤️',
        'lightning': '⚡🌩️⛈️',
        'sun': '☀️🌞🌅',
        'rainbow': '🌈🌤️✨',
        'earth': '🌍🌎🌏'
    }
    
    if animation_type in emoji_animations:
        st.markdown(f"""
        <div style="text-align: center; font-size: 3rem; animation: pulse 2s infinite;">
            {emoji_animations[animation_type]}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info(f"🌤️ {animation_type.title()} visualization")

def main():
    # Initialize modules
    data_processor = DataProcessor()
    ml_models = MLModels()
    risk_analyzer = RiskAnalyzer()
    visualizations = Visualizations()
    alert_system = AlertSystem()
    computer_vision = ComputerVision()
    nlp_analyzer = NLPAnalysis()
    report_gen = ReportGenerator()
    advanced_ml = AdvancedMLModels()
    risk_analysis = RiskAnalysis()
    data_processing = DataProcessor()
    visualization = Visualization()
    interactive_map = InteractiveWorldMap()
    weather_animations = WeatherAnimations()
    predictions = PredictionEngine()
    live_weather = LiveWeatherEffects()
    global_data = GlobalDataManager()
    climate_proj = ClimateProjections()

    st.markdown('<h1 class="main-header">🌍 Advanced Global Climate Risk & Disaster Management System</h1>', unsafe_allow_html=True)

    # Initialize session state first
    if 'selected_continent' not in st.session_state:
        st.session_state.selected_continent = 'Asia'
    if 'selected_country' not in st.session_state:
        st.session_state.selected_country = 'India'
    
    # Apply exact purple gradient background from screenshot
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #4a5568 0%, #2d3748 30%, #553c9a 70%, #805ad5 100%);
        background-attachment: fixed;
        min-height: 100vh;
    }
    
    /* Global page styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }
    
    /* Enhanced glass morphism for all components */
    .main > div, .block-container, [data-testid="stSidebar"] > div {
        backdrop-filter: blur(20px) saturate(180%);
        background: rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
    }
    
    /* Header styling */
    .main-header {
        background: rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(25px);
        border-radius: 25px;
        padding: 25px;
        margin-bottom: 25px;
        text-align: center;
        color: white;
        text-shadow: 2px 2px 6px rgba(0, 0, 0, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 15px 50px rgba(0, 0, 0, 0.3);
    }
    
    /* Card and section styling */
    .metric-card, .country-selector, .projection-card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(20px);
        border-radius: 20px;
        padding: 20px;
        margin: 15px 0;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 10px 35px rgba(0, 0, 0, 0.25);
    }
    
    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(25px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Text styling for better readability */
    .stMarkdown, .stText, .stSelectbox label, .stSlider label, h1, h2, h3, h4, h5, h6 {
        color: white !important;
        text-shadow: 1px 1px 3px rgba(0, 0, 0, 0.6);
    }
    
    /* Metric styling */
    [data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(15px);
        border-radius: 15px;
        padding: 15px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.2);
    }
    
    /* Button styling */
    .stButton > button {
        background: rgba(255, 255, 255, 0.15);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.25);
        backdrop-filter: blur(15px);
        border-radius: 12px;
        transition: all 0.3s ease;
        font-weight: 600;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .stButton > button:hover {
        background: rgba(255, 255, 255, 0.25);
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.4);
    }
    
    /* Selectbox styling */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        color: white;
    }
    
    /* Chart and plot backgrounds */
    .js-plotly-plot, .plotly {
        background: rgba(255, 255, 255, 0.05) !important;
        border-radius: 15px;
        backdrop-filter: blur(10px);
    }
    
    /* DataFrame styling */
    .stDataFrame {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(15px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(15px);
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Input field styling */
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 8px;
        color: white;
    }
    
    /* Ensure background applies to all pages */
    .main, .stApp > div, .css-1d391kg, .css-1lcbmhc {
        background: transparent !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # Climate animation header
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        display_climate_animation('earth', height=150, key='header_earth')
    
    if 'selected_state' not in st.session_state:
        st.session_state.selected_state = 'Maharashtra'

    # Global Country/Region Selector
    st.markdown('<div class="country-selector">', unsafe_allow_html=True)
    st.markdown("### 🌍 Select Location for Analysis")

    col1, col2, col3 = st.columns(3)
    
    with col1:
        continents = list(global_data.countries_data.keys())
        selected_continent = st.selectbox("🌎 Continent", continents, 
                                        index=continents.index(st.session_state.selected_continent))
        st.session_state.selected_continent = selected_continent
    
    with col2:
        countries = list(global_data.countries_data[selected_continent].keys())
        if st.session_state.selected_country not in countries:
            st.session_state.selected_country = countries[0]
        selected_country = st.selectbox("🏳️ Country", countries,
                                      index=countries.index(st.session_state.selected_country))
        st.session_state.selected_country = selected_country
    
    with col3:
        if selected_country == 'India':
            states = list(global_data.indian_states.keys())
            if st.session_state.selected_state not in states:
                st.session_state.selected_state = states[0]
            selected_state = st.selectbox("🏛️ State/Region", states,
                                        index=states.index(st.session_state.selected_state))
            st.session_state.selected_state = selected_state
        else:
            st.selectbox("🏛️ State/Region", ["National Level"], disabled=True)
            selected_state = None
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("🌍 Navigation")
    page = st.sidebar.selectbox(
        "Choose Analysis Module",
        ["🏠 Dashboard", "🗺️ Interactive World Map", "🌦️ Weather & Predictions", 
         "📊 Climate Projections", "⚠️ Risk Analysis", "🤖 ML Predictions", 
         "🚨 Alert System", "🛰️ Satellite Analysis", "📱 Social Media Monitor", 
         "📄 Reports", "📤 Data Upload"]
    )

    # Route to different pages
    if page == "🏠 Dashboard":
        show_dashboard(global_data, selected_country, selected_state)
    elif page == "🗺️ Interactive World Map":
        show_interactive_world_map(interactive_map)
    elif page == "🌦️ Weather & Predictions":
        show_weather_predictions(interactive_map, weather_animations, predictions)
    elif page == "📊 Climate Projections":
        show_climate_projections(climate_proj, selected_country)
    elif page == "⚠️ Risk Analysis":
        show_risk_analysis(risk_analysis, selected_country)
    elif page == "🤖 ML Predictions":
        show_ml_predictions(advanced_ml, selected_country)
    elif page == "🚨 Alert System":
        show_alert_system(alert_system, selected_country)
    elif page == "🛰️ Satellite Analysis":
        show_satellite_analysis(computer_vision, selected_country)
    elif page == "📱 Social Media Monitor":
        show_social_media_monitor(nlp_analyzer, selected_country)
    elif page == "📄 Reports":
        show_reports(report_gen, selected_country)
    elif page == "📤 Data Upload":
        show_data_upload(data_processor)

def show_interactive_world_map(interactive_map):
    """Interactive world map with clickable countries"""
    st.header("🗺️ Interactive Global Climate Risk Map")
    
    # Map type selection
    col1, col2 = st.columns([2, 1])
    
    with col2:
        map_type = st.selectbox(
            "🗺️ Map Type",
            ["Country Overview", "Disaster Risk Heatmap"]
        )
        
        if map_type == "Disaster Risk Heatmap":
            disaster_type = st.selectbox(
                "🌪️ Disaster Type",
                ["flood", "wildfire", "drought", "cyclone"]
            )
    
    with col1:
        if map_type == "Country Overview":
            # Interactive country selection map
            st.subheader("🌍 Global Climate Risk Overview")
            
            # Use Plotly for better interactivity
            world_map_fig = interactive_map.create_plotly_world_map()
            selected_points = st.plotly_chart(world_map_fig, use_container_width=True)
            
            # Country selection dropdown as backup
            selected_country = st.selectbox(
                "🏳️ Select Country for Detailed Analysis",
                list(interactive_map.country_coordinates.keys()),
                index=13  # Default to India
            )
            
            if selected_country:
                # Get weather data for selected country
                weather_data = interactive_map.get_country_weather_data(selected_country)
                
                # Display country info
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "🌡️ Temperature", 
                        f"{weather_data['main']['temp']:.1f}°C",
                        delta=f"{np.random.uniform(-2, 2):.1f}°C"
                    )
                
                with col2:
                    st.metric(
                        "💧 Humidity", 
                        f"{weather_data['main']['humidity']:.0f}%",
                        delta=f"{np.random.uniform(-5, 5):.0f}%"
                    )
                
                with col3:
                    overall_risk = interactive_map._calculate_country_risk(selected_country)
                    st.metric(
                        "⚠️ Risk Level", 
                        f"{overall_risk}%",
                        delta="High" if overall_risk > 70 else "Medium" if overall_risk > 40 else "Low"
                    )
                
                # Historical climate data
                st.subheader(f"📈 Historical Climate Data - {selected_country}")
                historical_data = interactive_map.get_historical_climate_data(selected_country)
                
                # Plot historical trends
                fig_temp = px.line(
                    historical_data, x='date', y='temperature',
                    title=f'Temperature Trends - {selected_country}',
                    labels={'temperature': 'Temperature (°C)', 'date': 'Date'}
                )
                st.plotly_chart(fig_temp, use_container_width=True)
                
                fig_precip = px.bar(
                    historical_data.resample('M', on='date').sum().reset_index(), 
                    x='date', y='precipitation',
                    title=f'Monthly Precipitation - {selected_country}',
                    labels={'precipitation': 'Precipitation (mm)', 'date': 'Month'}
                )
                st.plotly_chart(fig_precip, use_container_width=True)
        
        else:
            # Disaster risk heatmap
            st.subheader(f"🔥 {disaster_type.title()} Risk Heatmap")
            
            # Create and display heatmap
            from streamlit_folium import st_folium
            heatmap = interactive_map.create_disaster_risk_heatmap(disaster_type)
            st_folium(heatmap, width=700, height=500)
            
            # Risk statistics
            st.subheader("📊 Risk Statistics")
            
            risk_zones = interactive_map.disaster_risk_zones.get(f"{disaster_type}_zones", {})
            if risk_zones:
                risk_data = []
                for country, zones in risk_zones.items():
                    for zone in zones:
                        risk_data.append({
                            'Country': country,
                            'Risk Level': zone['risk'],
                            'Latitude': zone['lat'],
                            'Longitude': zone['lon']
                        })
                
                if risk_data:
                    risk_df = pd.DataFrame(risk_data)
                    st.dataframe(risk_df.sort_values('Risk Level', ascending=False))

def show_weather_predictions(interactive_map, weather_animations, prediction_engine):
    """Weather-based predictions and dynamic animations"""
    st.header("🌦️ Weather & AI Predictions")
    
    # Country selection
    selected_country = st.selectbox(
        "🏳️ Select Country for Weather Analysis",
        list(interactive_map.country_coordinates.keys()),
        index=13  # Default to India
    )
    
    # Get current weather
    weather_data = interactive_map.get_country_weather_data(selected_country)
    weather_condition = weather_animations.get_weather_condition(weather_data)
    
    # Apply dynamic background based on weather
    weather_animations.apply_weather_background(
        weather_condition, 
        weather_data['main']['temp']
    )
    
    # Display weather animation
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader(f"🌤️ Current Weather - {selected_country}")
        weather_animations.display_weather_animation(weather_condition, height=150)
        
        # Weather insights
        insights = weather_animations.get_weather_insights(weather_data)
        
        st.markdown(f"**Comfort Level:** {insights['comfort_level']}")
        
        if insights['risk_factors']:
            st.warning("⚠️ Risk Factors:")
            for risk in insights['risk_factors']:
                st.write(f"• {risk}")
        
        if insights['disaster_alerts']:
            st.error("🚨 Disaster Alerts:")
            for alert in insights['disaster_alerts']:
                st.write(f"• {alert}")
        
    
    with col2:
        # AI Predictions
        st.subheader("🤖 AI-Powered Predictions")
        
        # Generate predictions
        with st.spinner("Generating AI predictions..."):
            predictions = prediction_engine.generate_country_predictions(selected_country, 30)
        
        # Overall risk score
        risk_score = predictions['overall_risk_score']
        
        col2a, col2b, col2c = st.columns(3)
        
        with col2a:
            st.metric(
                "🎯 Overall Risk Score",
                f"{risk_score['score']}%",
                delta=risk_score['level']
            )
        
        with col2b:
            st.metric(
                "📊 Model Confidence",
                f"{risk_score['confidence']}%",
                delta="High" if risk_score['confidence'] > 80 else "Medium"
            )
        
        with col2c:
            st.metric(
                "🌡️ Temperature Trend",
                predictions['temperature']['trend'].title(),
                delta=f"±{np.std(predictions['temperature']['forecast']):.1f}°C"
            )
    
    # Detailed predictions
    st.subheader("📈 30-Day Forecasts")
    
    tab1, tab2, tab3 = st.tabs(["🌡️ Temperature", "🌧️ Precipitation", "⚠️ Disaster Risks"])
    
    with tab1:
        # Temperature forecast
        temp_forecast = predictions['temperature']['forecast']
        dates = pd.date_range(start=datetime.now(), periods=30, freq='D')
        
        temp_df = pd.DataFrame({
            'Date': dates,
            'Temperature': temp_forecast,
            'Lower_CI': [ci[0] for ci in predictions['temperature']['confidence_intervals']],
            'Upper_CI': [ci[1] for ci in predictions['temperature']['confidence_intervals']]
        })
        
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(
            x=temp_df['Date'], y=temp_df['Temperature'],
            mode='lines', name='Predicted Temperature',
            line=dict(color='red', width=3)
        ))
        fig_temp.add_trace(go.Scatter(
            x=temp_df['Date'], y=temp_df['Upper_CI'],
            mode='lines', name='Upper CI', line=dict(width=0),
            showlegend=False
        ))
        fig_temp.add_trace(go.Scatter(
            x=temp_df['Date'], y=temp_df['Lower_CI'],
            mode='lines', name='Lower CI', line=dict(width=0),
            fill='tonexty', fillcolor='rgba(255,0,0,0.2)',
            showlegend=False
        ))
        fig_temp.update_layout(
            title=f'Temperature Forecast - {selected_country}',
            xaxis_title='Date', yaxis_title='Temperature (°C)',
            height=400
        )
        st.plotly_chart(fig_temp, use_container_width=True)
        
        st.info(f"📊 Model Accuracy: {predictions['temperature']['model_accuracy']:.2%}")
    
    with tab2:
        # Precipitation forecast
        precip_forecast = predictions['precipitation']['forecast']
        
        precip_df = pd.DataFrame({
            'Date': dates,
            'Precipitation': precip_forecast
        })
        
        fig_precip = px.bar(
            precip_df, x='Date', y='Precipitation',
            title=f'Precipitation Forecast - {selected_country}',
            labels={'Precipitation': 'Precipitation (mm)'}
        )
        st.plotly_chart(fig_precip, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("💧 Total Expected", f"{predictions['precipitation']['total_expected']:.1f} mm")
        with col2:
            st.metric("☀️ Dry Days", f"{predictions['precipitation']['dry_days']} days")
    
    with tab3:
        # Disaster risk predictions
        disaster_risks = predictions['disaster_risks']
        
        # Create risk chart
        risk_df = pd.DataFrame([
            {'Disaster': disaster.title(), 'Risk Level': risk}
            for disaster, risk in disaster_risks.items()
        ])
        
        fig_risk = px.bar(
            risk_df, x='Disaster', y='Risk Level',
            title=f'Disaster Risk Assessment - {selected_country}',
            color='Risk Level',
            color_continuous_scale='RdYlGn_r'
        )
        fig_risk.update_layout(height=400)
        st.plotly_chart(fig_risk, use_container_width=True)
        
        # Risk breakdown
        st.subheader("🎯 Risk Breakdown")
        
        for disaster, risk in disaster_risks.items():
            if risk >= 70:
                st.error(f"🔴 **{disaster.title()}**: {risk}% - High Risk")
            elif risk >= 40:
                st.warning(f"🟡 **{disaster.title()}**: {risk}% - Medium Risk")
            else:
                st.success(f"🟢 **{disaster.title()}**: {risk}% - Low Risk")
    
    # Recommendations
    st.subheader("💡 AI Recommendations")
    
    recommendations = predictions['recommendations']
    
    for i, rec in enumerate(recommendations[:5]):  # Show top 5
        with st.expander(f"📋 {rec['category']} - {rec['priority']} Priority"):
            st.write(f"**Action:** {rec['action']}")
            st.write(f"**Description:** {rec['description']}")

def create_sample_map():
    # Create a sample folium map
    m = folium.Map(location=[20, 0], zoom_start=2)
    
    # Add sample risk markers
    risk_locations = [
        {"lat": 37.7749, "lon": -122.4194, "risk": "High", "type": "Wildfire", "city": "San Francisco"},
        {"lat": 23.8103, "lon": 90.4125, "risk": "Critical", "type": "Flood", "city": "Dhaka"},
        {"lat": -33.8688, "lon": 151.2093, "risk": "Medium", "type": "Drought", "city": "Sydney"},
        {"lat": 14.5995, "lon": 120.9842, "risk": "High", "type": "Typhoon", "city": "Manila"}
    ]
    
    for loc in risk_locations:
        color = "red" if loc["risk"] == "Critical" else "orange" if loc["risk"] == "High" else "yellow"
        folium.CircleMarker(
            location=[loc["lat"], loc["lon"]],
            radius=10,
            popup=f"{loc['city']}: {loc['type']} - {loc['risk']} Risk",
            color=color,
            fillColor=color,
            fillOpacity=0.7
        ).add_to(m)
    
    st_folium(m, width=700, height=400)

if __name__ == "__main__":
    main()
