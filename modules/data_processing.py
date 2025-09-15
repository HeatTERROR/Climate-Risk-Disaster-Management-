import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import streamlit as st
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    """Data processing and cleaning utilities for climate data"""
    
    def __init__(self):
        self.data_quality_thresholds = {
            'missing_data_threshold': 0.3,  # 30% missing data threshold
            'outlier_std_threshold': 3,     # 3 standard deviations for outliers
            'temporal_gap_threshold': 7     # 7 days maximum gap
        }
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess climate data"""
        
        if df.empty:
            return df
        
        cleaned_df = df.copy()
        
        # Remove completely empty rows
        cleaned_df = cleaned_df.dropna(how='all')
        
        # Handle missing values
        cleaned_df = self._handle_missing_values(cleaned_df)
        
        # Remove outliers
        cleaned_df = self._remove_outliers(cleaned_df)
        
        # Standardize column names
        cleaned_df = self._standardize_columns(cleaned_df)
        
        # Validate data types
        cleaned_df = self._validate_data_types(cleaned_df)
        
        return cleaned_df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset"""
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            missing_ratio = df[col].isnull().sum() / len(df)
            
            if missing_ratio > self.data_quality_thresholds['missing_data_threshold']:
                # Drop columns with too much missing data
                df = df.drop(columns=[col])
                st.warning(f"Dropped column '{col}' due to {missing_ratio:.1%} missing data")
            else:
                # Fill missing values with interpolation or median
                if 'date' in df.columns or 'time' in df.columns:
                    df[col] = df[col].interpolate(method='time')
                else:
                    df[col] = df[col].fillna(df[col].median())
        
        # Handle categorical columns
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else 'Unknown')
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove statistical outliers from numeric columns"""
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if col in ['date', 'year', 'month', 'day']:  # Skip date-related columns
                continue
                
            mean = df[col].mean()
            std = df[col].std()
            
            if std > 0:  # Avoid division by zero
                threshold = self.data_quality_thresholds['outlier_std_threshold']
                outlier_mask = np.abs((df[col] - mean) / std) > threshold
                
                outlier_count = outlier_mask.sum()
                if outlier_count > 0:
                    df = df[~outlier_mask]
                    st.info(f"Removed {outlier_count} outliers from column '{col}'")
        
        return df
    
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names"""
        
        # Convert to lowercase and replace spaces with underscores
        df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
        
        # Standardize common climate variable names
        column_mapping = {
            'temp': 'temperature',
            'precip': 'precipitation',
            'rainfall': 'precipitation',
            'humid': 'humidity',
            'wind': 'wind_speed',
            'press': 'pressure',
            'lat': 'latitude',
            'lon': 'longitude',
            'lng': 'longitude'
        }
        
        for old_name, new_name in column_mapping.items():
            matching_cols = [col for col in df.columns if old_name in col]
            for col in matching_cols:
                if new_name not in df.columns:
                    df = df.rename(columns={col: new_name})
        
        return df
    
    def _validate_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and convert data types"""
        
        # Convert date columns
        date_columns = [col for col in df.columns if any(date_word in col.lower() for date_word in ['date', 'time', 'timestamp'])]
        for col in date_columns:
            try:
                df[col] = pd.to_datetime(df[col])
            except:
                st.warning(f"Could not convert column '{col}' to datetime")
        
        # Ensure numeric columns are properly typed
        numeric_columns = ['temperature', 'precipitation', 'humidity', 'wind_speed', 'pressure', 'latitude', 'longitude']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    
    def analyze_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze data quality and provide summary statistics"""
        
        if df.empty:
            return {"error": "Empty dataset"}
        
        analysis = {
            "basic_info": {
                "rows": len(df),
                "columns": len(df.columns),
                "memory_usage": df.memory_usage(deep=True).sum(),
                "date_range": self._get_date_range(df)
            },
            "data_quality": {
                "missing_values": df.isnull().sum().to_dict(),
                "duplicate_rows": df.duplicated().sum(),
                "data_types": df.dtypes.astype(str).to_dict()
            },
            "numeric_summary": {},
            "categorical_summary": {}
        }
        
        # Numeric column analysis
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            analysis["numeric_summary"][col] = {
                "mean": float(df[col].mean()),
                "median": float(df[col].median()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "quartiles": df[col].quantile([0.25, 0.5, 0.75]).to_dict()
            }
        
        # Categorical column analysis
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col not in date_columns:
                analysis["categorical_summary"][col] = {
                    "unique_values": int(df[col].nunique()),
                    "most_common": df[col].value_counts().head().to_dict()
                }
        
        return analysis
    
    def _get_date_range(self, df: pd.DataFrame) -> Dict[str, str]:
        """Get date range from dataset"""
        
        date_columns = df.select_dtypes(include=['datetime64']).columns
        
        if len(date_columns) > 0:
            date_col = date_columns[0]
            return {
                "start_date": str(df[date_col].min()),
                "end_date": str(df[date_col].max()),
                "duration_days": (df[date_col].max() - df[date_col].min()).days
            }
        
        return {"message": "No date columns found"}
    
    def aggregate_temporal_data(self, df: pd.DataFrame, time_column: str, frequency: str = 'D') -> pd.DataFrame:
        """Aggregate temporal data by specified frequency"""
        
        if time_column not in df.columns:
            st.error(f"Time column '{time_column}' not found in dataset")
            return df
        
        # Ensure time column is datetime
        df[time_column] = pd.to_datetime(df[time_column])
        
        # Set time column as index
        df_indexed = df.set_index(time_column)
        
        # Aggregate numeric columns
        numeric_columns = df_indexed.select_dtypes(include=[np.number]).columns
        
        aggregation_functions = {
            'temperature': 'mean',
            'precipitation': 'sum',
            'humidity': 'mean',
            'wind_speed': 'mean',
            'pressure': 'mean'
        }
        
        agg_dict = {}
        for col in numeric_columns:
            if col in aggregation_functions:
                agg_dict[col] = aggregation_functions[col]
            else:
                agg_dict[col] = 'mean'  # Default to mean
        
        # Perform aggregation
        aggregated_df = df_indexed.resample(frequency).agg(agg_dict)
        
        # Reset index to make time column regular column again
        aggregated_df = aggregated_df.reset_index()
        
        return aggregated_df
    
    def detect_anomalies(self, df: pd.DataFrame, column: str, method: str = 'zscore') -> pd.DataFrame:
        """Detect anomalies in specified column"""
        
        if column not in df.columns:
            st.error(f"Column '{column}' not found in dataset")
            return df
        
        df_copy = df.copy()
        
        if method == 'zscore':
            # Z-score method
            mean = df[column].mean()
            std = df[column].std()
            df_copy['zscore'] = np.abs((df[column] - mean) / std)
            df_copy['is_anomaly'] = df_copy['zscore'] > 3
            
        elif method == 'iqr':
            # Interquartile range method
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_copy['is_anomaly'] = (df[column] < lower_bound) | (df[column] > upper_bound)
        
        return df_copy
    
    def create_features(self, df: pd.DataFrame, time_column: str = None) -> pd.DataFrame:
        """Create additional features from existing data"""
        
        df_featured = df.copy()
        
        # Time-based features
        if time_column and time_column in df.columns:
            df_featured[time_column] = pd.to_datetime(df_featured[time_column])
            df_featured['year'] = df_featured[time_column].dt.year
            df_featured['month'] = df_featured[time_column].dt.month
            df_featured['day'] = df_featured[time_column].dt.day
            df_featured['day_of_year'] = df_featured[time_column].dt.dayofyear
            df_featured['week_of_year'] = df_featured[time_column].dt.isocalendar().week
            df_featured['season'] = df_featured['month'].apply(self._get_season)
        
        # Climate-based features
        if 'temperature' in df.columns and 'humidity' in df.columns:
            # Heat index calculation (simplified)
            df_featured['heat_index'] = df_featured['temperature'] + (df_featured['humidity'] / 100) * 5
        
        if 'temperature' in df.columns:
            # Temperature categories
            df_featured['temp_category'] = pd.cut(
                df_featured['temperature'], 
                bins=[-np.inf, 10, 25, 35, np.inf], 
                labels=['Cold', 'Moderate', 'Hot', 'Extreme']
            )
        
        if 'precipitation' in df.columns:
            # Precipitation categories
            df_featured['precip_category'] = pd.cut(
                df_featured['precipitation'], 
                bins=[-np.inf, 0.1, 2.5, 10, np.inf], 
                labels=['No Rain', 'Light', 'Moderate', 'Heavy']
            )
        
        # Rolling averages (if enough data)
        numeric_columns = ['temperature', 'precipitation', 'humidity', 'wind_speed']
        for col in numeric_columns:
            if col in df_featured.columns and len(df_featured) > 7:
                df_featured[f'{col}_7day_avg'] = df_featured[col].rolling(window=7, min_periods=1).mean()
                df_featured[f'{col}_30day_avg'] = df_featured[col].rolling(window=30, min_periods=1).mean()
        
        return df_featured
    
    def _get_season(self, month: int) -> str:
        """Get season from month number"""
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Autumn'
    
    def validate_coordinates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean geographic coordinates"""
        
        df_clean = df.copy()
        
        if 'latitude' in df.columns:
            # Latitude should be between -90 and 90
            invalid_lat = (df['latitude'] < -90) | (df['latitude'] > 90)
            if invalid_lat.any():
                st.warning(f"Found {invalid_lat.sum()} invalid latitude values")
                df_clean = df_clean[~invalid_lat]
        
        if 'longitude' in df.columns:
            # Longitude should be between -180 and 180
            invalid_lon = (df['longitude'] < -180) | (df['longitude'] > 180)
            if invalid_lon.any():
                st.warning(f"Found {invalid_lon.sum()} invalid longitude values")
                df_clean = df_clean[~invalid_lon]
        
        return df_clean
    
    def export_processed_data(self, df: pd.DataFrame, filename: str, format: str = 'csv') -> bytes:
        """Export processed data in specified format"""
        
        if format.lower() == 'csv':
            return df.to_csv(index=False).encode('utf-8')
        elif format.lower() == 'json':
            return df.to_json(orient='records', date_format='iso').encode('utf-8')
        elif format.lower() == 'excel':
            import io
            buffer = io.BytesIO()
            df.to_excel(buffer, index=False, engine='openpyxl')
            return buffer.getvalue()
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def generate_data_quality_report(self, df: pd.DataFrame) -> str:
        """Generate a comprehensive data quality report"""
        
        analysis = self.analyze_data(df)
        
        report = "# Data Quality Report\n\n"
        
        # Basic information
        report += "## Basic Information\n"
        report += f"- **Rows**: {analysis['basic_info']['rows']:,}\n"
        report += f"- **Columns**: {analysis['basic_info']['columns']}\n"
        report += f"- **Memory Usage**: {analysis['basic_info']['memory_usage'] / 1024 / 1024:.2f} MB\n"
        
        if 'date_range' in analysis['basic_info'] and 'start_date' in analysis['basic_info']['date_range']:
            report += f"- **Date Range**: {analysis['basic_info']['date_range']['start_date']} to {analysis['basic_info']['date_range']['end_date']}\n"
            report += f"- **Duration**: {analysis['basic_info']['date_range']['duration_days']} days\n"
        
        # Data quality issues
        report += "\n## Data Quality Issues\n"
        
        missing_values = analysis['data_quality']['missing_values']
        if any(count > 0 for count in missing_values.values()):
            report += "### Missing Values\n"
            for col, count in missing_values.items():
                if count > 0:
                    percentage = (count / analysis['basic_info']['rows']) * 100
                    report += f"- **{col}**: {count} ({percentage:.1f}%)\n"
        else:
            report += "✅ No missing values found\n"
        
        if analysis['data_quality']['duplicate_rows'] > 0:
            report += f"\n⚠️ **Duplicate Rows**: {analysis['data_quality']['duplicate_rows']}\n"
        else:
            report += "\n✅ No duplicate rows found\n"
        
        # Recommendations
        report += "\n## Recommendations\n"
        
        total_missing = sum(missing_values.values())
        if total_missing > 0:
            report += "- Consider handling missing values through interpolation or imputation\n"
        
        if analysis['data_quality']['duplicate_rows'] > 0:
            report += "- Remove duplicate rows to improve data quality\n"
        
        if analysis['basic_info']['rows'] < 100:
            report += "- Dataset is relatively small; consider collecting more data for robust analysis\n"
        
        report += "- Validate data ranges and remove outliers if necessary\n"
        report += "- Consider creating additional features for better analysis\n"
        
        return report
