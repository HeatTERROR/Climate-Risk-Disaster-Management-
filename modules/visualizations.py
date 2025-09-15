import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium import plugins
import streamlit as st
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

class Visualizations:
    """Handles all visualization components for the climate risk dashboard"""
    
    def __init__(self):
        self.color_schemes = {
            'risk_levels': {
                'Low': '#2ECC71',
                'Medium': '#F39C12', 
                'High': '#E74C3C',
                'Critical': '#8E44AD'
            },
            'disaster_types': {
                'flood': '#3498DB',
                'drought': '#E67E22',
                'wildfire': '#E74C3C',
                'hurricane': '#9B59B6',
                'earthquake': '#34495E'
            }
        }
    
    def create_risk_heatmap(self, df: pd.DataFrame, risk_column: str = 'composite_risk') -> go.Figure:
        """Create a heatmap showing risk levels across regions"""
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            st.warning("Latitude and longitude required for heatmap")
            return None
        
        fig = px.density_mapbox(
            df,
            lat='latitude',
            lon='longitude',
            z=risk_column,
            radius=10,
            center=dict(lat=df['latitude'].mean(), lon=df['longitude'].mean()),
            zoom=5,
            mapbox_style="open-street-map",
            color_continuous_scale="Reds",
            title=f"Risk Heatmap - {risk_column.replace('_', ' ').title()}"
        )
        
        fig.update_layout(
            mapbox_style="open-street-map",
            height=600,
            margin={"r":0,"t":50,"l":0,"b":0}
        )
        
        return fig
    
    def create_time_series_plot(self, df: pd.DataFrame, y_columns: List[str], 
                               title: str = "Time Series Analysis") -> go.Figure:
        """Create interactive time series plot"""
        if 'date' not in df.columns:
            st.warning("Date column required for time series plot")
            return None
        
        fig = go.Figure()
        
        for col in y_columns:
            if col in df.columns:
                fig.add_trace(go.Scatter(
                    x=df['date'],
                    y=df[col],
                    mode='lines+markers',
                    name=col.replace('_', ' ').title(),
                    line=dict(width=2)
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Value",
            hovermode='x unified',
            height=500,
            showlegend=True
        )
        
        return fig
    
    def create_risk_distribution_chart(self, df: pd.DataFrame, 
                                     risk_columns: List[str]) -> go.Figure:
        """Create distribution chart for different risk types"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[col.replace('_', ' ').title() for col in risk_columns[:4]],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        positions = [(1,1), (1,2), (2,1), (2,2)]
        
        for i, col in enumerate(risk_columns[:4]):
            if col in df.columns:
                row, col_pos = positions[i]
                
                fig.add_trace(
                    go.Histogram(
                        x=df[col],
                        nbinsx=20,
                        name=col.replace('_', ' ').title(),
                        showlegend=False
                    ),
                    row=row, col=col_pos
                )
        
        fig.update_layout(
            title="Risk Distribution Analysis",
            height=600,
            showlegend=False
        )
        
        return fig
    
    def create_correlation_matrix(self, df: pd.DataFrame, 
                                variables: List[str] = None) -> go.Figure:
        """Create correlation matrix heatmap"""
        if variables is None:
            # Select numeric columns
            variables = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Filter available columns
        available_vars = [var for var in variables if var in df.columns]
        
        if len(available_vars) < 2:
            st.warning("Need at least 2 numeric variables for correlation matrix")
            return None
        
        corr_matrix = df[available_vars].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Variable Correlation Matrix",
            height=500,
            width=500
        )
        
        return fig
    
    def create_risk_gauge_chart(self, risk_score: float, 
                              risk_type: str = "Composite") -> go.Figure:
        """Create gauge chart for risk score"""
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = risk_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"{risk_type} Risk Score"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 60], 'color': "yellow"},
                    {'range': [60, 80], 'color': "orange"},
                    {'range': [80, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 80
                }
            }
        ))
        
        fig.update_layout(height=300)
        return fig
    
    def create_regional_comparison_chart(self, regional_stats: Dict) -> go.Figure:
        """Create bar chart comparing risk levels across regions"""
        regions = list(regional_stats.keys())
        avg_risks = [stats.get('avg_composite_risk', 0) for stats in regional_stats.values()]
        high_risk_counts = [stats.get('high_risk_locations', 0) for stats in regional_stats.values()]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Average Risk Score', 'High Risk Locations'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Average risk scores
        fig.add_trace(
            go.Bar(
                x=regions,
                y=avg_risks,
                name="Avg Risk Score",
                marker_color='lightblue',
                showlegend=False
            ),
            row=1, col=1
        )
        
        # High risk location counts
        fig.add_trace(
            go.Bar(
                x=regions,
                y=high_risk_counts,
                name="High Risk Locations",
                marker_color='red',
                showlegend=False
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title="Regional Risk Comparison",
            height=400
        )
        
        return fig
    
    def create_forecast_plot(self, historical_data: pd.DataFrame, 
                           predictions: np.ndarray, 
                           forecast_dates: pd.DatetimeIndex,
                           variable_name: str) -> go.Figure:
        """Create forecast visualization with historical data"""
        fig = go.Figure()
        
        # Historical data
        if 'date' in historical_data.columns:
            fig.add_trace(go.Scatter(
                x=historical_data['date'],
                y=historical_data.get(variable_name, []),
                mode='lines',
                name='Historical',
                line=dict(color='blue', width=2)
            ))
        
        # Predictions
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=predictions,
            mode='lines+markers',
            name='Forecast',
            line=dict(color='red', width=2, dash='dash'),
            marker=dict(size=4)
        ))
        
        # Add vertical line to separate historical and forecast
        if len(historical_data) > 0 and 'date' in historical_data.columns:
            last_date = historical_data['date'].iloc[-1]
            fig.add_vline(
                x=last_date,
                line_dash="dot",
                line_color="gray",
                annotation_text="Forecast Start"
            )
        
        fig.update_layout(
            title=f"{variable_name.replace('_', ' ').title()} Forecast",
            xaxis_title="Date",
            yaxis_title=variable_name.replace('_', ' ').title(),
            hovermode='x unified',
            height=500
        )
        
        return fig
    
    def create_folium_risk_map(self, df: pd.DataFrame, 
                              risk_column: str = 'composite_risk') -> folium.Map:
        """Create interactive Folium map with risk markers"""
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            st.warning("Latitude and longitude required for map")
            return None
        
        # Calculate map center
        center_lat = df['latitude'].mean()
        center_lon = df['longitude'].mean()
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=6,
            tiles='OpenStreetMap'
        )
        
        # Add risk markers
        for idx, row in df.iterrows():
            risk_value = row.get(risk_column, 0)
            
            # Determine marker color based on risk level
            if risk_value >= 80:
                color = 'red'
                risk_level = 'Critical'
            elif risk_value >= 60:
                color = 'orange'
                risk_level = 'High'
            elif risk_value >= 30:
                color = 'yellow'
                risk_level = 'Medium'
            else:
                color = 'green'
                risk_level = 'Low'
            
            # Create popup text
            popup_text = f"""
            <b>Risk Level:</b> {risk_level}<br>
            <b>Risk Score:</b> {risk_value:.1f}%<br>
            <b>Location:</b> ({row['latitude']:.3f}, {row['longitude']:.3f})
            """
            
            if 'dominant_risk' in row:
                popup_text += f"<br><b>Primary Risk:</b> {row['dominant_risk'].title()}"
            
            folium.CircleMarker(
                location=[row['latitude'], row['longitude']],
                radius=8,
                popup=folium.Popup(popup_text, max_width=200),
                color='black',
                weight=1,
                fillColor=color,
                fillOpacity=0.7
            ).add_to(m)
        
        # Add heatmap layer
        if len(df) > 10:
            heat_data = [[row['latitude'], row['longitude'], row.get(risk_column, 0)] 
                        for idx, row in df.iterrows()]
            
            plugins.HeatMap(
                heat_data,
                min_opacity=0.2,
                max_zoom=18,
                radius=15,
                blur=10,
                gradient={0.4: 'blue', 0.65: 'lime', 0.8: 'orange', 1.0: 'red'}
            ).add_to(m)
        
        # Add legend
        legend_html = '''
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 150px; height: 120px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <p><b>Risk Levels</b></p>
        <p><i class="fa fa-circle" style="color:green"></i> Low (0-30%)</p>
        <p><i class="fa fa-circle" style="color:yellow"></i> Medium (30-60%)</p>
        <p><i class="fa fa-circle" style="color:orange"></i> High (60-80%)</p>
        <p><i class="fa fa-circle" style="color:red"></i> Critical (80-100%)</p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))
        
        return m
    
    def create_feature_importance_chart(self, importance_dict: Dict[str, float]) -> go.Figure:
        """Create horizontal bar chart for feature importance"""
        features = list(importance_dict.keys())
        importances = list(importance_dict.values())
        
        # Sort by importance
        sorted_data = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
        features, importances = zip(*sorted_data)
        
        fig = go.Figure(go.Bar(
            x=importances,
            y=features,
            orientation='h',
            marker_color='lightblue'
        ))
        
        fig.update_layout(
            title="Feature Importance",
            xaxis_title="Importance Score",
            yaxis_title="Features",
            height=400,
            margin=dict(l=150)
        )
        
        return fig
    
    def create_alert_timeline(self, alerts_data: List[Dict]) -> go.Figure:
        """Create timeline visualization for alerts"""
        if not alerts_data:
            return go.Figure().add_annotation(
                text="No alerts data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
        
        fig = go.Figure()
        
        # Convert to DataFrame for easier handling
        df_alerts = pd.DataFrame(alerts_data)
        
        # Create timeline
        for i, alert in enumerate(alerts_data):
            color = self.color_schemes['risk_levels'].get(alert.get('level', 'Medium'), 'blue')
            
            fig.add_trace(go.Scatter(
                x=[alert.get('timestamp', i)],
                y=[alert.get('region', f'Alert {i}')],
                mode='markers',
                marker=dict(
                    size=15,
                    color=color,
                    symbol='circle'
                ),
                name=alert.get('type', 'Unknown'),
                text=f"{alert.get('type', 'Unknown')} - {alert.get('level', 'Medium')}",
                hovertemplate="<b>%{y}</b><br>%{text}<br><extra></extra>"
            ))
        
        fig.update_layout(
            title="Alert Timeline",
            xaxis_title="Time",
            yaxis_title="Region",
            height=400,
            showlegend=True
        )
        
        return fig
    
    def create_vulnerability_map(self, df: pd.DataFrame) -> go.Figure:
        """Create vulnerability assessment map"""
        if 'vulnerability_index' not in df.columns:
            st.warning("Vulnerability index not found in data")
            return None
        
        fig = px.scatter_mapbox(
            df,
            lat='latitude',
            lon='longitude',
            color='vulnerability_index',
            size='vulnerability_index',
            hover_name='region' if 'region' in df.columns else None,
            hover_data=['vulnerability_level'] if 'vulnerability_level' in df.columns else None,
            color_continuous_scale="Viridis",
            size_max=15,
            zoom=5,
            title="Vulnerability Assessment Map"
        )
        
        fig.update_layout(
            mapbox_style="open-street-map",
            height=600,
            margin={"r":0,"t":50,"l":0,"b":0}
        )
        
        return fig
