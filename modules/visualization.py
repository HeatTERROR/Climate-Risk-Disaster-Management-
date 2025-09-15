import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class Visualization:
    """Advanced visualization utilities for climate data"""
    
    def __init__(self):
        self.color_schemes = {
            'temperature': ['#313695', '#4575b4', '#74add1', '#abd9e9', '#e0f3f8', 
                           '#ffffcc', '#fee090', '#fdae61', '#f46d43', '#d73027', '#a50026'],
            'precipitation': ['#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6', 
                             '#4292c6', '#2171b5', '#08519c', '#08306b'],
            'risk': ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#f7f7f7', 
                    '#fdbf6f', '#ff7f00', '#e31a1c', '#b10026']
        }
    
    def create_time_series_plot(self, df: pd.DataFrame, x_col: str, y_col: str, 
                               title: str = None, color_col: str = None) -> go.Figure:
        """Create interactive time series plot"""
        
        if title is None:
            title = f"{y_col.title()} Over Time"
        
        fig = go.Figure()
        
        if color_col and color_col in df.columns:
            # Multi-series plot
            unique_values = df[color_col].unique()
            for value in unique_values:
                subset = df[df[color_col] == value]
                fig.add_trace(go.Scatter(
                    x=subset[x_col],
                    y=subset[y_col],
                    mode='lines+markers',
                    name=str(value),
                    hovertemplate=f'<b>{value}</b><br>' +
                                 f'{x_col}: %{{x}}<br>' +
                                 f'{y_col}: %{{y}}<extra></extra>'
                ))
        else:
            # Single series plot
            fig.add_trace(go.Scatter(
                x=df[x_col],
                y=df[y_col],
                mode='lines+markers',
                name=y_col.title(),
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=4),
                hovertemplate=f'{x_col}: %{{x}}<br>' +
                             f'{y_col}: %{{y}}<extra></extra>'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title=x_col.title(),
            yaxis_title=y_col.title(),
            hovermode='x unified',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_heatmap(self, df: pd.DataFrame, x_col: str, y_col: str, 
                      value_col: str, title: str = None) -> go.Figure:
        """Create interactive heatmap"""
        
        # Pivot data for heatmap
        pivot_df = df.pivot_table(values=value_col, index=y_col, columns=x_col, aggfunc='mean')
        
        if title is None:
            title = f"{value_col.title()} Heatmap"
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot_df.values,
            x=pivot_df.columns,
            y=pivot_df.index,
            colorscale='RdYlBu_r',
            hovertemplate=f'{x_col}: %{{x}}<br>' +
                         f'{y_col}: %{{y}}<br>' +
                         f'{value_col}: %{{z}}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title=x_col.title(),
            yaxis_title=y_col.title(),
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_distribution_plot(self, df: pd.DataFrame, column: str, 
                               plot_type: str = 'histogram') -> go.Figure:
        """Create distribution plot (histogram, box plot, or violin plot)"""
        
        fig = go.Figure()
        
        if plot_type == 'histogram':
            fig.add_trace(go.Histogram(
                x=df[column],
                nbinsx=30,
                name=column.title(),
                opacity=0.7,
                hovertemplate='Range: %{x}<br>Count: %{y}<extra></extra>'
            ))
            
        elif plot_type == 'box':
            fig.add_trace(go.Box(
                y=df[column],
                name=column.title(),
                boxpoints='outliers',
                hovertemplate='Value: %{y}<extra></extra>'
            ))
            
        elif plot_type == 'violin':
            fig.add_trace(go.Violin(
                y=df[column],
                name=column.title(),
                box_visible=True,
                meanline_visible=True,
                hovertemplate='Value: %{y}<extra></extra>'
            ))
        
        fig.update_layout(
            title=f"{column.title()} Distribution ({plot_type.title()})",
            xaxis_title=column.title() if plot_type == 'histogram' else '',
            yaxis_title='Frequency' if plot_type == 'histogram' else column.title(),
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_correlation_matrix(self, df: pd.DataFrame, columns: List[str] = None) -> go.Figure:
        """Create correlation matrix heatmap"""
        
        if columns is None:
            # Use all numeric columns
            numeric_df = df.select_dtypes(include=[np.number])
        else:
            numeric_df = df[columns]
        
        correlation_matrix = numeric_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=correlation_matrix.round(2).values,
            texttemplate='%{text}',
            textfont={"size": 10},
            hovertemplate='%{x} vs %{y}<br>Correlation: %{z}<extra></extra>'
        ))
        
        fig.update_layout(
            title='Correlation Matrix',
            xaxis_title='Variables',
            yaxis_title='Variables',
            template='plotly_white',
            height=600,
            width=600
        )
        
        return fig
    
    def create_scatter_plot(self, df: pd.DataFrame, x_col: str, y_col: str,
                           color_col: str = None, size_col: str = None,
                           title: str = None) -> go.Figure:
        """Create interactive scatter plot"""
        
        if title is None:
            title = f"{y_col.title()} vs {x_col.title()}"
        
        fig = go.Figure()
        
        if color_col and color_col in df.columns:
            if df[color_col].dtype in ['object', 'category']:
                # Categorical color
                unique_values = df[color_col].unique()
                for value in unique_values:
                    subset = df[df[color_col] == value]
                    fig.add_trace(go.Scatter(
                        x=subset[x_col],
                        y=subset[y_col],
                        mode='markers',
                        name=str(value),
                        marker=dict(
                            size=subset[size_col] if size_col and size_col in df.columns else 8,
                            opacity=0.7
                        ),
                        hovertemplate=f'<b>{value}</b><br>' +
                                     f'{x_col}: %{{x}}<br>' +
                                     f'{y_col}: %{{y}}<extra></extra>'
                    ))
            else:
                # Continuous color
                fig.add_trace(go.Scatter(
                    x=df[x_col],
                    y=df[y_col],
                    mode='markers',
                    marker=dict(
                        size=df[size_col] if size_col and size_col in df.columns else 8,
                        color=df[color_col],
                        colorscale='Viridis',
                        colorbar=dict(title=color_col.title()),
                        opacity=0.7
                    ),
                    hovertemplate=f'{x_col}: %{{x}}<br>' +
                                 f'{y_col}: %{{y}}<br>' +
                                 f'{color_col}: %{{marker.color}}<extra></extra>'
                ))
        else:
            fig.add_trace(go.Scatter(
                x=df[x_col],
                y=df[y_col],
                mode='markers',
                marker=dict(
                    size=df[size_col] if size_col and size_col in df.columns else 8,
                    opacity=0.7
                ),
                hovertemplate=f'{x_col}: %{{x}}<br>' +
                             f'{y_col}: %{{y}}<extra></extra>'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title=x_col.title(),
            yaxis_title=y_col.title(),
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_multi_axis_plot(self, df: pd.DataFrame, x_col: str, 
                              y_cols: List[str], title: str = None) -> go.Figure:
        """Create plot with multiple y-axes"""
        
        if title is None:
            title = "Multi-Variable Time Series"
        
        # Create subplots with secondary y-axis
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, y_col in enumerate(y_cols):
            secondary = i >= len(y_cols) // 2  # Put half on secondary axis
            
            fig.add_trace(
                go.Scatter(
                    x=df[x_col],
                    y=df[y_col],
                    mode='lines+markers',
                    name=y_col.title(),
                    line=dict(color=colors[i % len(colors)]),
                    hovertemplate=f'{x_col}: %{{x}}<br>' +
                                 f'{y_col}: %{{y}}<extra></extra>'
                ),
                secondary_y=secondary
            )
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title=x_col.title(),
            template='plotly_white',
            height=500,
            hovermode='x unified'
        )
        
        # Set y-axes titles
        fig.update_yaxes(title_text="Primary Variables", secondary_y=False)
        fig.update_yaxes(title_text="Secondary Variables", secondary_y=True)
        
        return fig
    
    def create_gauge_chart(self, value: float, title: str, 
                          min_val: float = 0, max_val: float = 100,
                          thresholds: Dict[str, float] = None) -> go.Figure:
        """Create gauge chart for risk indicators"""
        
        if thresholds is None:
            thresholds = {'low': 30, 'medium': 60, 'high': 80}
        
        # Determine color based on value
        if value <= thresholds['low']:
            color = 'green'
        elif value <= thresholds['medium']:
            color = 'yellow'
        elif value <= thresholds['high']:
            color = 'orange'
        else:
            color = 'red'
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=value,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': title},
            delta={'reference': thresholds['medium']},
            gauge={
                'axis': {'range': [None, max_val]},
                'bar': {'color': color},
                'steps': [
                    {'range': [min_val, thresholds['low']], 'color': "lightgray"},
                    {'range': [thresholds['low'], thresholds['medium']], 'color': "gray"},
                    {'range': [thresholds['medium'], thresholds['high']], 'color': "lightcoral"},
                    {'range': [thresholds['high'], max_val], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': thresholds['high']
                }
            }
        ))
        
        fig.update_layout(height=400)
        
        return fig
    
    def create_animated_plot(self, df: pd.DataFrame, x_col: str, y_col: str,
                           animation_frame: str, title: str = None) -> go.Figure:
        """Create animated plot"""
        
        if title is None:
            title = f"Animated {y_col.title()} vs {x_col.title()}"
        
        fig = px.scatter(
            df, x=x_col, y=y_col,
            animation_frame=animation_frame,
            title=title,
            template='plotly_white',
            height=500
        )
        
        fig.update_traces(marker=dict(size=8, opacity=0.7))
        
        return fig
    
    def create_3d_surface_plot(self, df: pd.DataFrame, x_col: str, y_col: str,
                              z_col: str, title: str = None) -> go.Figure:
        """Create 3D surface plot"""
        
        # Create pivot table for surface
        pivot_df = df.pivot_table(values=z_col, index=y_col, columns=x_col, aggfunc='mean')
        
        if title is None:
            title = f"3D Surface: {z_col.title()}"
        
        fig = go.Figure(data=[go.Surface(
            z=pivot_df.values,
            x=pivot_df.columns,
            y=pivot_df.index,
            colorscale='Viridis',
            hovertemplate=f'{x_col}: %{{x}}<br>' +
                         f'{y_col}: %{{y}}<br>' +
                         f'{z_col}: %{{z}}<extra></extra>'
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title=x_col.title(),
                yaxis_title=y_col.title(),
                zaxis_title=z_col.title()
            ),
            height=600
        )
        
        return fig
    
    def create_radar_chart(self, data: Dict[str, float], title: str = None) -> go.Figure:
        """Create radar chart for multi-dimensional data"""
        
        if title is None:
            title = "Radar Chart"
        
        categories = list(data.keys())
        values = list(data.values())
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='Values',
            hovertemplate='%{theta}: %{r}<extra></extra>'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max(values) * 1.1]
                )),
            showlegend=False,
            title=title,
            height=500
        )
        
        return fig
    
    def create_sunburst_chart(self, df: pd.DataFrame, path_cols: List[str],
                             value_col: str = None, title: str = None) -> go.Figure:
        """Create sunburst chart for hierarchical data"""
        
        if title is None:
            title = "Sunburst Chart"
        
        fig = go.Figure(go.Sunburst(
            labels=df[path_cols].apply(lambda x: ' - '.join(x.astype(str)), axis=1),
            parents=df[path_cols[:-1]].apply(lambda x: ' - '.join(x.astype(str)), axis=1) if len(path_cols) > 1 else [''] * len(df),
            values=df[value_col] if value_col and value_col in df.columns else [1] * len(df),
            hovertemplate='<b>%{label}</b><br>Value: %{value}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            height=500
        )
        
        return fig
    
    def create_dashboard_layout(self, figures: List[go.Figure], 
                               titles: List[str] = None,
                               layout: str = 'grid') -> go.Figure:
        """Create dashboard with multiple plots"""
        
        n_plots = len(figures)
        
        if layout == 'grid':
            # Determine grid dimensions
            cols = int(np.ceil(np.sqrt(n_plots)))
            rows = int(np.ceil(n_plots / cols))
            
            fig = make_subplots(
                rows=rows, cols=cols,
                subplot_titles=titles,
                specs=[[{"type": "xy"} for _ in range(cols)] for _ in range(rows)]
            )
            
            for i, figure in enumerate(figures):
                row = i // cols + 1
                col = i % cols + 1
                
                for trace in figure.data:
                    fig.add_trace(trace, row=row, col=col)
        
        fig.update_layout(
            height=300 * rows,
            showlegend=False,
            title_text="Climate Data Dashboard"
        )
        
        return fig
