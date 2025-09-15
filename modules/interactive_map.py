import folium
import pandas as pd
import numpy as np
import requests
import json
from typing import Dict, List, Optional, Tuple
import streamlit as st
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

class InteractiveWorldMap:
    """Interactive world map with clickable countries and real-time data"""
    
    def __init__(self):
        self.country_coordinates = self._initialize_country_coordinates()
        self.disaster_risk_zones = self._initialize_disaster_zones()
        
    def _initialize_country_coordinates(self) -> Dict:
        """Initialize country coordinates and basic info"""
        return {
            'United States': {'lat': 39.8283, 'lon': -98.5795, 'zoom': 4},
            'Canada': {'lat': 56.1304, 'lon': -106.3468, 'zoom': 3},
            'Mexico': {'lat': 23.6345, 'lon': -102.5528, 'zoom': 5},
            'Brazil': {'lat': -14.2350, 'lon': -51.9253, 'zoom': 4},
            'Argentina': {'lat': -38.4161, 'lon': -63.6167, 'zoom': 4},
            'Chile': {'lat': -35.6751, 'lon': -71.5430, 'zoom': 4},
            'United Kingdom': {'lat': 55.3781, 'lon': -3.4360, 'zoom': 6},
            'France': {'lat': 46.2276, 'lon': 2.2137, 'zoom': 6},
            'Germany': {'lat': 51.1657, 'lon': 10.4515, 'zoom': 6},
            'Spain': {'lat': 40.4637, 'lon': -3.7492, 'zoom': 6},
            'Italy': {'lat': 41.8719, 'lon': 12.5674, 'zoom': 6},
            'Russia': {'lat': 61.5240, 'lon': 105.3188, 'zoom': 3},
            'China': {'lat': 35.8617, 'lon': 104.1954, 'zoom': 4},
            'India': {'lat': 20.5937, 'lon': 78.9629, 'zoom': 5},
            'Japan': {'lat': 36.2048, 'lon': 138.2529, 'zoom': 6},
            'South Korea': {'lat': 35.9078, 'lon': 127.7669, 'zoom': 7},
            'Indonesia': {'lat': -0.7893, 'lon': 113.9213, 'zoom': 5},
            'Australia': {'lat': -25.2744, 'lon': 133.7751, 'zoom': 4},
            'New Zealand': {'lat': -40.9006, 'lon': 174.8860, 'zoom': 6},
            'South Africa': {'lat': -30.5595, 'lon': 22.9375, 'zoom': 5},
            'Nigeria': {'lat': 9.0820, 'lon': 8.6753, 'zoom': 6},
            'Egypt': {'lat': 26.0975, 'lon': 31.1095, 'zoom': 6},
            'Kenya': {'lat': -0.0236, 'lon': 37.9062, 'zoom': 6},
            'Morocco': {'lat': 31.7917, 'lon': -7.0926, 'zoom': 6},
            'Turkey': {'lat': 38.9637, 'lon': 35.2433, 'zoom': 6}
        }
    
    def _initialize_disaster_zones(self) -> Dict:
        """Initialize disaster risk zones for different countries"""
        return {
            'flood_zones': {
                'Bangladesh': [{'lat': 23.6850, 'lon': 90.3563, 'risk': 95}],
                'Netherlands': [{'lat': 52.1326, 'lon': 5.2913, 'risk': 85}],
                'India': [
                    {'lat': 22.5726, 'lon': 88.3639, 'risk': 90},  # Kolkata
                    {'lat': 26.9124, 'lon': 75.7873, 'risk': 75},  # Jaipur
                ],
                'United States': [
                    {'lat': 29.7604, 'lon': -95.3698, 'risk': 80},  # Houston
                    {'lat': 25.7617, 'lon': -80.1918, 'risk': 85},  # Miami
                ]
            },
            'wildfire_zones': {
                'Australia': [
                    {'lat': -33.8688, 'lon': 151.2093, 'risk': 90},  # Sydney
                    {'lat': -37.8136, 'lon': 144.9631, 'risk': 85},  # Melbourne
                ],
                'United States': [
                    {'lat': 34.0522, 'lon': -118.2437, 'risk': 95},  # Los Angeles
                    {'lat': 37.7749, 'lon': -122.4194, 'risk': 90},  # San Francisco
                ],
                'Canada': [
                    {'lat': 53.5461, 'lon': -113.4938, 'risk': 80},  # Edmonton
                ]
            },
            'drought_zones': {
                'Australia': [{'lat': -25.2744, 'lon': 133.7751, 'risk': 85}],
                'South Africa': [{'lat': -30.5595, 'lon': 22.9375, 'risk': 80}],
                'India': [
                    {'lat': 26.9124, 'lon': 75.7873, 'risk': 70},  # Rajasthan
                ],
                'United States': [
                    {'lat': 36.7783, 'lon': -119.4179, 'risk': 75},  # California Central Valley
                ]
            },
            'cyclone_zones': {
                'India': [
                    {'lat': 13.0827, 'lon': 80.2707, 'risk': 85},  # Chennai
                    {'lat': 19.0760, 'lon': 72.8777, 'risk': 80},  # Mumbai
                ],
                'Philippines': [{'lat': 14.5995, 'lon': 120.9842, 'risk': 95}],
                'United States': [
                    {'lat': 25.7617, 'lon': -80.1918, 'risk': 90},  # Miami
                    {'lat': 29.9511, 'lon': -90.0715, 'risk': 85},  # New Orleans
                ]
            }
        }
    
    def create_interactive_world_map(self, selected_country: str = None) -> folium.Map:
        """Create interactive world map with clickable countries"""
        
        # Center map on selected country or world view
        if selected_country and selected_country in self.country_coordinates:
            center_lat = self.country_coordinates[selected_country]['lat']
            center_lon = self.country_coordinates[selected_country]['lon']
            zoom_level = self.country_coordinates[selected_country]['zoom']
        else:
            center_lat, center_lon, zoom_level = 20, 0, 2
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=zoom_level,
            tiles='OpenStreetMap'
        )
        
        # Add country markers
        for country, coords in self.country_coordinates.items():
            # Determine marker color based on overall risk
            risk_level = self._calculate_country_risk(country)
            color = self._get_risk_color(risk_level)
            
            # Create popup content
            popup_content = f"""
            <div style="width: 200px;">
                <h4>{country}</h4>
                <p><b>Overall Risk:</b> {risk_level}%</p>
                <p><b>Coordinates:</b> {coords['lat']:.2f}, {coords['lon']:.2f}</p>
                <p><i>Click to analyze this country</i></p>
            </div>
            """
            
            folium.CircleMarker(
                location=[coords['lat'], coords['lon']],
                radius=8 if country == selected_country else 6,
                popup=folium.Popup(popup_content, max_width=250),
                color='black',
                fillColor=color,
                fillOpacity=0.8,
                weight=2 if country == selected_country else 1
            ).add_to(m)
        
        return m
    
    def create_disaster_risk_heatmap(self, disaster_type: str = 'flood') -> folium.Map:
        """Create heatmap for specific disaster risks"""
        
        m = folium.Map(location=[20, 0], zoom_start=2)
        
        # Get risk zones for selected disaster type
        risk_zones_key = f"{disaster_type}_zones"
        if risk_zones_key not in self.disaster_risk_zones:
            return m
        
        risk_zones = self.disaster_risk_zones[risk_zones_key]
        
        # Add heatmap points
        heat_data = []
        for country, zones in risk_zones.items():
            for zone in zones:
                heat_data.append([zone['lat'], zone['lon'], zone['risk']])
                
                # Add detailed markers
                color = self._get_risk_color(zone['risk'])
                folium.CircleMarker(
                    location=[zone['lat'], zone['lon']],
                    radius=zone['risk'] / 10,
                    popup=f"{country}<br>{disaster_type.title()} Risk: {zone['risk']}%",
                    color='darkred' if zone['risk'] > 80 else 'orange' if zone['risk'] > 60 else 'yellow',
                    fillColor=color,
                    fillOpacity=0.7,
                    weight=2
                ).add_to(m)
        
        # Add heatmap layer
        if heat_data:
            from folium.plugins import HeatMap
            HeatMap(heat_data, radius=50, blur=30, max_zoom=10).add_to(m)
        
        return m
    
    def get_country_weather_data(self, country: str, api_key: str = None) -> Dict:
        """Get real-time weather data for selected country"""
        
        if not api_key:
            # Return sample weather data
            return self._generate_sample_weather(country)
        
        try:
            # OpenWeatherMap API call
            base_url = "http://api.openweathermap.org/data/2.5/weather"
            params = {
                'q': country,
                'appid': api_key,
                'units': 'metric'
            }
            
            response = requests.get(base_url, params=params)
            if response.status_code == 200:
                return response.json()
            else:
                return self._generate_sample_weather(country)
                
        except Exception as e:
            st.error(f"Weather API error: {str(e)}")
            return self._generate_sample_weather(country)
    
    def get_historical_climate_data(self, country: str, years: int = 5) -> pd.DataFrame:
        """Get historical climate data for country"""
        
        # Generate sample historical data
        dates = pd.date_range(
            start=f'{2024-years}-01-01', 
            end='2024-12-31', 
            freq='D'
        )
        
        # Base climate patterns by country
        climate_patterns = {
            'India': {'base_temp': 28, 'temp_var': 8, 'base_precip': 3.5},
            'United States': {'base_temp': 15, 'temp_var': 15, 'base_precip': 2.8},
            'Australia': {'base_temp': 22, 'temp_var': 12, 'base_precip': 1.8},
            'Brazil': {'base_temp': 26, 'temp_var': 6, 'base_precip': 4.2},
            'United Kingdom': {'base_temp': 10, 'temp_var': 8, 'base_precip': 3.1},
        }
        
        pattern = climate_patterns.get(country, {'base_temp': 20, 'temp_var': 10, 'base_precip': 2.5})
        
        # Generate data with seasonal patterns
        day_of_year = dates.dayofyear
        seasonal_temp = pattern['base_temp'] + pattern['temp_var'] * np.sin(2 * np.pi * day_of_year / 365)
        temperature = seasonal_temp + np.random.normal(0, 3, len(dates))
        
        # Precipitation with seasonal variation
        seasonal_precip = pattern['base_precip'] * (1 + 0.5 * np.sin(2 * np.pi * day_of_year / 365))
        precipitation = np.random.exponential(seasonal_precip, len(dates))
        
        return pd.DataFrame({
            'date': dates,
            'temperature': temperature,
            'precipitation': precipitation,
            'humidity': 60 + 30 * np.random.random(len(dates)),
            'wind_speed': 5 + 15 * np.random.random(len(dates)),
            'pressure': 1013 + 20 * np.random.normal(0, 1, len(dates))
        })
    
    def _calculate_country_risk(self, country: str) -> int:
        """Calculate overall disaster risk for country"""
        
        total_risk = 0
        risk_count = 0
        
        for disaster_type, zones in self.disaster_risk_zones.items():
            if country in zones:
                country_zones = zones[country]
                avg_risk = np.mean([zone['risk'] for zone in country_zones])
                total_risk += avg_risk
                risk_count += 1
        
        if risk_count > 0:
            return int(total_risk / risk_count)
        else:
            # Default risk based on country characteristics
            default_risks = {
                'Bangladesh': 85, 'Philippines': 90, 'India': 75,
                'Australia': 70, 'United States': 65, 'Japan': 80,
                'Indonesia': 85, 'Brazil': 60, 'China': 70
            }
            return default_risks.get(country, 50)
    
    def _get_risk_color(self, risk_level: int) -> str:
        """Get color based on risk level"""
        if risk_level >= 80:
            return '#ff0000'  # Red - Very High
        elif risk_level >= 60:
            return '#ff8800'  # Orange - High
        elif risk_level >= 40:
            return '#ffff00'  # Yellow - Medium
        else:
            return '#00ff00'  # Green - Low
    
    def _generate_sample_weather(self, country: str) -> Dict:
        """Generate sample weather data"""
        
        # Weather patterns by country
        weather_patterns = {
            'India': {'temp': 32, 'humidity': 75, 'condition': 'Clouds'},
            'United States': {'temp': 18, 'humidity': 60, 'condition': 'Clear'},
            'Australia': {'temp': 25, 'humidity': 55, 'condition': 'Clear'},
            'Brazil': {'temp': 28, 'humidity': 80, 'condition': 'Rain'},
            'United Kingdom': {'temp': 12, 'humidity': 85, 'condition': 'Clouds'},
            'Japan': {'temp': 20, 'humidity': 70, 'condition': 'Clouds'},
            'China': {'temp': 16, 'humidity': 65, 'condition': 'Clear'},
        }
        
        pattern = weather_patterns.get(country, {'temp': 22, 'humidity': 65, 'condition': 'Clear'})
        
        return {
            'name': country,
            'main': {
                'temp': pattern['temp'] + np.random.normal(0, 3),
                'humidity': pattern['humidity'] + np.random.normal(0, 10),
                'pressure': 1013 + np.random.normal(0, 15)
            },
            'weather': [{
                'main': pattern['condition'],
                'description': f"Current weather in {country}"
            }],
            'wind': {
                'speed': 5 + np.random.uniform(0, 10)
            },
            'visibility': int(np.random.uniform(8000, 10000))
        }
    
    def create_plotly_world_map(self, selected_country: str = None) -> go.Figure:
        """Create interactive Plotly world map"""
        
        # Prepare data for plotting
        countries = list(self.country_coordinates.keys())
        lats = [self.country_coordinates[c]['lat'] for c in countries]
        lons = [self.country_coordinates[c]['lon'] for c in countries]
        risks = [self._calculate_country_risk(c) for c in countries]
        
        # Create scatter mapbox
        fig = go.Figure(go.Scattermapbox(
            lat=lats,
            lon=lons,
            mode='markers',
            marker=dict(
                size=12,
                color=risks,
                colorscale='RdYlGn_r',
                cmin=0,
                cmax=100,
                colorbar=dict(title="Risk Level (%)")
            ),
            text=countries,
            hovertemplate='<b>%{text}</b><br>' +
                         'Risk Level: %{marker.color}%<br>' +
                         'Lat: %{lat}<br>' +
                         'Lon: %{lon}<extra></extra>',
            name='Countries'
        ))
        
        fig.update_layout(
            mapbox=dict(
                style="open-street-map",
                center=dict(lat=20, lon=0),
                zoom=1.5
            ),
            height=600,
            margin=dict(l=0, r=0, t=0, b=0)
        )
        
        return fig
