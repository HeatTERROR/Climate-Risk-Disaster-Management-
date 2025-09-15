import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import requests
from typing import Dict, List, Optional, Tuple
import streamlit as st

class DataProcessor:
    """Handles data loading, preprocessing, and validation for climate data"""
    
    def __init__(self):
        self.supported_formats = ['csv', 'json', 'xlsx', 'parquet']
        self.required_columns = {
            'weather': ['date', 'temperature', 'humidity', 'precipitation'],
            'satellite': ['date', 'latitude', 'longitude', 'ndvi', 'lst'],
            'river': ['date', 'station_id', 'water_level', 'flow_rate'],
            'soil': ['date', 'latitude', 'longitude', 'moisture_content']
        }
    
    def load_file(self, file_path: str, file_type: str = None) -> pd.DataFrame:
        """Load data from various file formats"""
        try:
            if file_type == 'csv' or file_path.endswith('.csv'):
                return pd.read_csv(file_path)
            elif file_type == 'json' or file_path.endswith('.json'):
                return pd.read_json(file_path)
            elif file_type == 'xlsx' or file_path.endswith('.xlsx'):
                return pd.read_excel(file_path)
            elif file_type == 'parquet' or file_path.endswith('.parquet'):
                return pd.read_parquet(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_type}")
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
            return None
    
    def validate_data(self, df: pd.DataFrame, data_type: str) -> Tuple[bool, List[str]]:
        """Validate if the dataframe has required columns for the data type"""
        errors = []
        
        if data_type not in self.required_columns:
            errors.append(f"Unknown data type: {data_type}")
            return False, errors
        
        required_cols = self.required_columns[data_type]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")
        
        # Check for date column format
        if 'date' in df.columns:
            try:
                pd.to_datetime(df['date'])
            except:
                errors.append("Date column is not in a valid datetime format")
        
        return len(errors) == 0, errors
    
    def preprocess_data(self, df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """Clean and preprocess the data"""
        df_processed = df.copy()
        
        # Convert date column
        if 'date' in df_processed.columns:
            df_processed['date'] = pd.to_datetime(df_processed['date'])
            df_processed = df_processed.sort_values('date')
        
        # Handle missing values
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        df_processed[numeric_columns] = df_processed[numeric_columns].fillna(
            df_processed[numeric_columns].median()
        )
        
        # Remove outliers using IQR method
        for col in numeric_columns:
            if col != 'date':
                Q1 = df_processed[col].quantile(0.25)
                Q3 = df_processed[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df_processed[col] = df_processed[col].clip(lower_bound, upper_bound)
        
        return df_processed
    
    def generate_sample_data(self, data_type: str, days: int = 365) -> pd.DataFrame:
        """Generate sample data for testing purposes"""
        np.random.seed(42)
        dates = pd.date_range(start=datetime.now() - timedelta(days=days), 
                             end=datetime.now(), freq='D')
        
        if data_type == 'weather':
            data = {
                'date': dates,
                'temperature': 25 + 10 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365) + np.random.normal(0, 3, len(dates)),
                'humidity': 60 + 20 * np.random.random(len(dates)),
                'precipitation': np.random.exponential(2, len(dates)),
                'wind_speed': 5 + 10 * np.random.random(len(dates)),
                'pressure': 1013 + 20 * np.random.normal(0, 1, len(dates))
            }
        elif data_type == 'satellite':
            data = {
                'date': dates,
                'latitude': 40.7128 + np.random.normal(0, 0.1, len(dates)),
                'longitude': -74.0060 + np.random.normal(0, 0.1, len(dates)),
                'ndvi': 0.3 + 0.4 * np.random.random(len(dates)),
                'lst': 20 + 15 * np.random.random(len(dates)),
                'cloud_cover': 100 * np.random.random(len(dates))
            }
        elif data_type == 'river':
            data = {
                'date': dates,
                'station_id': ['ST001'] * len(dates),
                'water_level': 5 + 3 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365) + np.random.normal(0, 0.5, len(dates)),
                'flow_rate': 100 + 50 * np.random.random(len(dates)),
                'turbidity': 10 + 20 * np.random.random(len(dates))
            }
        elif data_type == 'soil':
            data = {
                'date': dates,
                'latitude': 40.7128 + np.random.normal(0, 0.05, len(dates)),
                'longitude': -74.0060 + np.random.normal(0, 0.05, len(dates)),
                'moisture_content': 30 + 20 * np.random.random(len(dates)),
                'temperature': 15 + 10 * np.random.random(len(dates)),
                'ph_level': 6.5 + np.random.normal(0, 0.5, len(dates))
            }
        else:
            raise ValueError(f"Unknown data type: {data_type}")
        
        return pd.DataFrame(data)
    
    def fetch_api_data(self, api_source: str, api_key: str, params: Dict) -> Optional[pd.DataFrame]:
        """Fetch data from external APIs"""
        try:
            if api_source == "weather":
                # Example OpenWeatherMap API call
                url = f"http://api.openweathermap.org/data/2.5/weather"
                params['appid'] = api_key
                response = requests.get(url, params=params)
                
                if response.status_code == 200:
                    data = response.json()
                    return self._parse_weather_api(data)
                else:
                    st.error(f"API request failed: {response.status_code}")
                    return None
            
            # Add more API integrations here
            else:
                st.warning(f"API source '{api_source}' not implemented yet")
                return None
                
        except Exception as e:
            st.error(f"Error fetching API data: {str(e)}")
            return None
    
    def _parse_weather_api(self, api_data: Dict) -> pd.DataFrame:
        """Parse weather API response into DataFrame"""
        try:
            weather_data = {
                'date': [datetime.now()],
                'temperature': [api_data['main']['temp'] - 273.15],  # Convert K to C
                'humidity': [api_data['main']['humidity']],
                'pressure': [api_data['main']['pressure']],
                'wind_speed': [api_data['wind']['speed']],
                'description': [api_data['weather'][0]['description']]
            }
            return pd.DataFrame(weather_data)
        except KeyError as e:
            st.error(f"Error parsing API response: missing key {e}")
            return None
    
    def aggregate_data(self, df: pd.DataFrame, time_period: str = 'daily') -> pd.DataFrame:
        """Aggregate data by time periods"""
        if 'date' not in df.columns:
            return df
        
        df_agg = df.copy()
        df_agg['date'] = pd.to_datetime(df_agg['date'])
        
        if time_period == 'weekly':
            df_agg = df_agg.groupby(pd.Grouper(key='date', freq='W')).mean().reset_index()
        elif time_period == 'monthly':
            df_agg = df_agg.groupby(pd.Grouper(key='date', freq='M')).mean().reset_index()
        elif time_period == 'yearly':
            df_agg = df_agg.groupby(pd.Grouper(key='date', freq='Y')).mean().reset_index()
        
        return df_agg
    
    def calculate_statistics(self, df: pd.DataFrame) -> Dict:
        """Calculate basic statistics for the dataset"""
        stats = {}
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            stats[col] = {
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'missing_count': df[col].isnull().sum()
            }
        
        return stats
