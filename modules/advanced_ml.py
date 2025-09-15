import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import streamlit as st

# Advanced ML imports with fallbacks
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    st.warning("Prophet not available. Using alternative forecasting methods.")

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    st.warning("Statsmodels not available. Using basic time series analysis.")

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class AdvancedMLModels:
    """Advanced ML models for climate prediction including Prophet and ARIMA"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.model_performance = {}
    
    def prophet_forecast(self, data: pd.DataFrame, target_col: str, 
                        periods: int = 30, seasonality_mode: str = 'additive') -> Dict:
        """Advanced time series forecasting using Prophet"""
        if not PROPHET_AVAILABLE:
            return self._fallback_forecast(data, target_col, periods)
        
        try:
            # Prepare data for Prophet
            prophet_data = data[['date', target_col]].copy()
            prophet_data.columns = ['ds', 'y']
            prophet_data['ds'] = pd.to_datetime(prophet_data['ds'])
            
            # Initialize and fit Prophet model
            model = Prophet(
                seasonality_mode=seasonality_mode,
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                changepoint_prior_scale=0.05
            )
            
            # Add custom seasonalities for climate data
            model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
            
            model.fit(prophet_data)
            
            # Make future predictions
            future = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)
            
            # Calculate performance metrics on historical data
            historical_forecast = forecast[:-periods]
            mae = mean_absolute_error(prophet_data['y'], historical_forecast['yhat'])
            rmse = np.sqrt(mean_squared_error(prophet_data['y'], historical_forecast['yhat']))
            
            return {
                'model_type': 'Prophet',
                'forecast': forecast,
                'model': model,
                'performance': {
                    'mae': mae,
                    'rmse': rmse,
                    'trend': 'increasing' if forecast['trend'].iloc[-1] > forecast['trend'].iloc[0] else 'decreasing'
                },
                'components': {
                    'trend': forecast['trend'].tolist(),
                    'seasonal': forecast['seasonal'].tolist() if 'seasonal' in forecast.columns else [],
                    'yearly': forecast['yearly'].tolist()
                }
            }
            
        except Exception as e:
            st.error(f"Prophet forecasting failed: {str(e)}")
            return self._fallback_forecast(data, target_col, periods)
    
    def arima_forecast(self, data: pd.DataFrame, target_col: str, 
                      periods: int = 30, order: Tuple = None) -> Dict:
        """ARIMA time series forecasting"""
        if not STATSMODELS_AVAILABLE:
            return self._fallback_forecast(data, target_col, periods)
        
        try:
            # Prepare time series data
            ts_data = data[target_col].dropna()
            
            # Auto-determine ARIMA order if not provided
            if order is None:
                order = self._auto_arima_order(ts_data)
            
            # Fit ARIMA model
            model = ARIMA(ts_data, order=order)
            fitted_model = model.fit()
            
            # Make predictions
            forecast_result = fitted_model.forecast(steps=periods)
            confidence_intervals = fitted_model.get_forecast(steps=periods).conf_int()
            
            # Calculate performance metrics
            residuals = fitted_model.resid
            mae = np.mean(np.abs(residuals))
            rmse = np.sqrt(np.mean(residuals**2))
            
            # Create forecast dataframe
            future_dates = pd.date_range(
                start=data['date'].iloc[-1] + timedelta(days=1),
                periods=periods,
                freq='D'
            )
            
            forecast_df = pd.DataFrame({
                'date': future_dates,
                'forecast': forecast_result,
                'lower_ci': confidence_intervals.iloc[:, 0],
                'upper_ci': confidence_intervals.iloc[:, 1]
            })
            
            return {
                'model_type': 'ARIMA',
                'order': order,
                'forecast': forecast_df,
                'model': fitted_model,
                'performance': {
                    'mae': mae,
                    'rmse': rmse,
                    'aic': fitted_model.aic,
                    'bic': fitted_model.bic
                },
                'diagnostics': {
                    'residuals': residuals.tolist(),
                    'ljung_box_pvalue': fitted_model.test_serial_correlation('ljungbox')[0, 1]
                }
            }
            
        except Exception as e:
            st.error(f"ARIMA forecasting failed: {str(e)}")
            return self._fallback_forecast(data, target_col, periods)
    
    def ensemble_forecast(self, data: pd.DataFrame, target_col: str, 
                         periods: int = 30) -> Dict:
        """Ensemble forecasting combining multiple models"""
        
        models_results = []
        
        # Prophet forecast
        if PROPHET_AVAILABLE:
            prophet_result = self.prophet_forecast(data, target_col, periods)
            models_results.append(prophet_result)
        
        # ARIMA forecast
        if STATSMODELS_AVAILABLE:
            arima_result = self.arima_forecast(data, target_col, periods)
            models_results.append(arima_result)
        
        # Random Forest forecast
        rf_result = self._random_forest_forecast(data, target_col, periods)
        models_results.append(rf_result)
        
        # Gradient Boosting forecast
        gb_result = self._gradient_boosting_forecast(data, target_col, periods)
        models_results.append(gb_result)
        
        if not models_results:
            return self._fallback_forecast(data, target_col, periods)
        
        # Combine forecasts using weighted average based on performance
        weights = self._calculate_ensemble_weights(models_results)
        ensemble_forecast = self._weighted_ensemble(models_results, weights)
        
        return {
            'model_type': 'Ensemble',
            'individual_models': models_results,
            'ensemble_forecast': ensemble_forecast,
            'weights': weights,
            'performance': self._calculate_ensemble_performance(models_results, weights)
        }
    
    def climate_anomaly_detection(self, data: pd.DataFrame, target_col: str, 
                                 threshold: float = 2.0) -> Dict:
        """Detect climate anomalies using statistical methods"""
        
        values = data[target_col].dropna()
        
        # Calculate rolling statistics
        rolling_mean = values.rolling(window=30).mean()
        rolling_std = values.rolling(window=30).std()
        
        # Z-score based anomaly detection
        z_scores = np.abs((values - rolling_mean) / rolling_std)
        anomalies = z_scores > threshold
        
        # Seasonal decomposition for trend analysis
        if STATSMODELS_AVAILABLE and len(values) > 365:
            try:
                decomposition = seasonal_decompose(values, model='additive', period=365)
                trend_anomalies = np.abs(decomposition.resid) > (threshold * np.std(decomposition.resid))
            except:
                trend_anomalies = anomalies
        else:
            trend_anomalies = anomalies
        
        anomaly_dates = data.loc[anomalies, 'date'].tolist()
        anomaly_values = values[anomalies].tolist()
        
        return {
            'total_anomalies': int(anomalies.sum()),
            'anomaly_percentage': float(anomalies.mean() * 100),
            'anomaly_dates': anomaly_dates,
            'anomaly_values': anomaly_values,
            'severity_scores': z_scores[anomalies].tolist(),
            'trend_anomalies': int(trend_anomalies.sum()) if STATSMODELS_AVAILABLE else int(anomalies.sum())
        }
    
    def extreme_event_prediction(self, data: pd.DataFrame, target_col: str, 
                               extreme_threshold: float = None) -> Dict:
        """Predict probability of extreme events"""
        
        values = data[target_col].dropna()
        
        if extreme_threshold is None:
            extreme_threshold = np.percentile(values, 95)  # 95th percentile as extreme
        
        # Identify extreme events
        extreme_events = values > extreme_threshold
        
        # Calculate features for prediction
        features = self._create_extreme_event_features(data, target_col)
        
        # Train classification model
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        
        if len(features) > 50:  # Minimum data requirement
            X_train, X_test, y_train, y_test = train_test_split(
                features, extreme_events[:len(features)], test_size=0.2, random_state=42
            )
            
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # Predictions
            predictions = model.predict_proba(X_test)[:, 1]
            accuracy = model.score(X_test, y_test)
            
            # Feature importance
            feature_importance = dict(zip(
                ['temp_lag1', 'temp_lag7', 'temp_rolling_mean', 'temp_rolling_std', 'month', 'day_of_year'],
                model.feature_importances_
            ))
            
            return {
                'extreme_threshold': extreme_threshold,
                'historical_extreme_events': int(extreme_events.sum()),
                'extreme_event_rate': float(extreme_events.mean()),
                'model_accuracy': accuracy,
                'feature_importance': feature_importance,
                'next_30_days_probability': float(np.mean(predictions))
            }
        else:
            return {
                'extreme_threshold': extreme_threshold,
                'historical_extreme_events': int(extreme_events.sum()),
                'extreme_event_rate': float(extreme_events.mean()),
                'warning': 'Insufficient data for ML prediction'
            }
    
    def _auto_arima_order(self, ts_data: pd.Series) -> Tuple:
        """Automatically determine ARIMA order using AIC"""
        best_aic = float('inf')
        best_order = (1, 1, 1)
        
        # Grid search for optimal parameters
        for p in range(0, 3):
            for d in range(0, 2):
                for q in range(0, 3):
                    try:
                        model = ARIMA(ts_data, order=(p, d, q))
                        fitted = model.fit()
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_order = (p, d, q)
                    except:
                        continue
        
        return best_order
    
    def _random_forest_forecast(self, data: pd.DataFrame, target_col: str, periods: int) -> Dict:
        """Random Forest time series forecasting"""
        # Create lagged features
        features = self._create_time_series_features(data, target_col)
        
        if len(features) < 10:
            return {'model_type': 'Random Forest', 'error': 'Insufficient data'}
        
        # Create target array with correct alignment
        target = data[target_col].iloc[len(data) - len(features):].values
        
        # Ensure features and target have same length
        min_length = min(len(features), len(target))
        features = features[:min_length]
        target = target[:min_length]
        
        if len(features) == 0 or len(target) == 0:
            return {'model_type': 'Random Forest', 'error': 'No valid data after alignment'}
        
        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(features, target)
        
        # Generate forecasts
        forecasts = []
        last_features = features[-1:].copy()
        
        for _ in range(periods):
            pred = model.predict(last_features)[0]
            forecasts.append(pred)
            
            # Update features for next prediction
            last_features = np.roll(last_features, -1, axis=1)
            last_features[0, -1] = pred
        
        return {
            'model_type': 'Random Forest',
            'forecast': forecasts,
            'feature_importance': dict(zip([f'lag_{i}' for i in range(features.shape[1])], 
                                         model.feature_importances_))
        }
    
    def _gradient_boosting_forecast(self, data: pd.DataFrame, target_col: str, periods: int) -> Dict:
        """Gradient Boosting time series forecasting"""
        features = self._create_time_series_features(data, target_col)
        
        if len(features) < 10:
            return {'model_type': 'Gradient Boosting', 'error': 'Insufficient data'}
        
        # Create target array with correct alignment
        target = data[target_col].iloc[len(data) - len(features):].values
        
        # Ensure features and target have same length
        min_length = min(len(features), len(target))
        features = features[:min_length]
        target = target[:min_length]
        
        if len(features) == 0 or len(target) == 0:
            return {'model_type': 'Gradient Boosting', 'error': 'No valid data after alignment'}
        
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        model.fit(features, target)
        
        forecasts = []
        last_features = features[-1:].copy()
        
        for _ in range(periods):
            pred = model.predict(last_features)[0]
            forecasts.append(pred)
            last_features = np.roll(last_features, -1, axis=1)
            last_features[0, -1] = pred
        
        return {
            'model_type': 'Gradient Boosting',
            'forecast': forecasts,
            'feature_importance': dict(zip([f'lag_{i}' for i in range(features.shape[1])], 
                                         model.feature_importances_))
        }
    
    def _create_time_series_features(self, data: pd.DataFrame, target_col: str, lags: int = 7) -> np.ndarray:
        """Create lagged features for time series prediction"""
        values = data[target_col].values
        features = []
        
        for i in range(lags, len(values)):
            features.append(values[i-lags:i])
        
        return np.array(features)
    
    def _create_extreme_event_features(self, data: pd.DataFrame, target_col: str) -> np.ndarray:
        """Create features for extreme event prediction"""
        df = data.copy()
        df['date'] = pd.to_datetime(df['date'])
        
        # Lagged features
        df[f'{target_col}_lag1'] = df[target_col].shift(1)
        df[f'{target_col}_lag7'] = df[target_col].shift(7)
        
        # Rolling statistics
        df[f'{target_col}_rolling_mean'] = df[target_col].rolling(7).mean()
        df[f'{target_col}_rolling_std'] = df[target_col].rolling(7).std()
        
        # Temporal features
        df['month'] = df['date'].dt.month
        df['day_of_year'] = df['date'].dt.dayofyear
        
        feature_cols = [f'{target_col}_lag1', f'{target_col}_lag7', 
                       f'{target_col}_rolling_mean', f'{target_col}_rolling_std',
                       'month', 'day_of_year']
        
        return df[feature_cols].dropna().values
    
    def _calculate_ensemble_weights(self, models_results: List[Dict]) -> Dict:
        """Calculate weights for ensemble based on model performance"""
        weights = {}
        total_inverse_error = 0
        
        for result in models_results:
            if 'performance' in result and 'mae' in result['performance']:
                inverse_error = 1 / (result['performance']['mae'] + 1e-6)
                weights[result['model_type']] = inverse_error
                total_inverse_error += inverse_error
        
        # Normalize weights
        for model_type in weights:
            weights[model_type] /= total_inverse_error
        
        return weights
    
    def _weighted_ensemble(self, models_results: List[Dict], weights: Dict) -> List[float]:
        """Create weighted ensemble forecast"""
        ensemble_forecast = None
        
        for result in models_results:
            if 'forecast' in result and result['model_type'] in weights:
                weight = weights[result['model_type']]
                
                if isinstance(result['forecast'], list):
                    forecast_values = np.array(result['forecast'])
                elif hasattr(result['forecast'], 'yhat'):
                    forecast_values = result['forecast']['yhat'].iloc[-30:].values
                else:
                    continue
                
                if ensemble_forecast is None:
                    ensemble_forecast = weight * forecast_values
                else:
                    ensemble_forecast += weight * forecast_values
        
        return ensemble_forecast.tolist() if ensemble_forecast is not None else []
    
    def _calculate_ensemble_performance(self, models_results: List[Dict], weights: Dict) -> Dict:
        """Calculate ensemble performance metrics"""
        total_mae = 0
        total_rmse = 0
        model_count = 0
        
        for result in models_results:
            if 'performance' in result and result['model_type'] in weights:
                weight = weights[result['model_type']]
                total_mae += weight * result['performance'].get('mae', 0)
                total_rmse += weight * result['performance'].get('rmse', 0)
                model_count += 1
        
        return {
            'weighted_mae': total_mae,
            'weighted_rmse': total_rmse,
            'models_used': model_count,
            'ensemble_method': 'weighted_average'
        }
    
    def _fallback_forecast(self, data: pd.DataFrame, target_col: str, periods: int) -> Dict:
        """Fallback forecasting method using simple techniques"""
        values = data[target_col].dropna()
        
        # Simple moving average forecast
        window = min(30, len(values) // 4)
        recent_mean = values.tail(window).mean()
        trend = (values.tail(window).mean() - values.head(window).mean()) / len(values)
        
        forecasts = []
        for i in range(periods):
            forecast = recent_mean + (trend * i)
            forecasts.append(forecast)
        
        return {
            'model_type': 'Simple Moving Average',
            'forecast': forecasts,
            'performance': {
                'mae': np.mean(np.abs(values.diff().dropna())),
                'method': 'fallback'
            }
        }
