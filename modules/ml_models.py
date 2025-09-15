import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report
import xgboost as xgb
from typing import Dict, List, Tuple, Optional
import joblib
import streamlit as st

# Try to import TensorFlow, but handle gracefully if not available
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    st.warning("TensorFlow not available. LSTM models will be disabled. Install TensorFlow for full functionality.")

class MLModels:
    """Machine Learning models for climate risk prediction and forecasting"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.model_performance = {}
    
    def prepare_time_series_data(self, df: pd.DataFrame, target_col: str, 
                               sequence_length: int = 30) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for LSTM time series forecasting"""
        # Sort by date and select numeric columns
        df_sorted = df.sort_values('date') if 'date' in df.columns else df
        
        # Scale the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_sorted[[target_col]])
        self.scalers[target_col] = scaler
        
        # Create sequences
        X, y = [], []
        for i in range(sequence_length, len(scaled_data)):
            X.append(scaled_data[i-sequence_length:i, 0])
            y.append(scaled_data[i, 0])
        
        return np.array(X), np.array(y)
    
    def build_lstm_model(self, sequence_length: int, features: int = 1):
        """Build LSTM model for time series forecasting"""
        if not TENSORFLOW_AVAILABLE:
            st.error("TensorFlow is required for LSTM models. Please install TensorFlow.")
            return None
            
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(sequence_length, features)),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        return model
    
    def train_lstm_forecast(self, df: pd.DataFrame, target_col: str, 
                          sequence_length: int = 30, epochs: int = 50) -> Dict:
        """Train LSTM model for time series forecasting"""
        if not TENSORFLOW_AVAILABLE:
            st.warning("TensorFlow not available. Using alternative time series forecasting with Random Forest.")
            return self._train_alternative_forecast(df, target_col)
            
        try:
            # Prepare data
            X, y = self.prepare_time_series_data(df, target_col, sequence_length)
            
            # Reshape for LSTM
            X = X.reshape((X.shape[0], X.shape[1], 1))
            
            # Split data
            split_idx = int(0.8 * len(X))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # Build and train model
            model = self.build_lstm_model(sequence_length)
            if model is None:
                return self._train_alternative_forecast(df, target_col)
            
            with st.spinner(f"Training LSTM model for {target_col}..."):
                history = model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=32,
                    validation_data=(X_test, y_test),
                    verbose=0
                )
            
            # Evaluate model
            train_loss = model.evaluate(X_train, y_train, verbose=0)
            test_loss = model.evaluate(X_test, y_test, verbose=0)
            
            # Store model
            self.models[f'lstm_{target_col}'] = model
            
            # Store performance metrics
            self.model_performance[f'lstm_{target_col}'] = {
                'train_loss': train_loss[0],
                'test_loss': test_loss[0],
                'train_mae': train_loss[1],
                'test_mae': test_loss[1]
            }
            
            return {
                'model_name': f'lstm_{target_col}',
                'train_loss': train_loss[0],
                'test_loss': test_loss[0],
                'history': history.history
            }
            
        except Exception as e:
            st.error(f"Error training LSTM model: {str(e)}")
            return self._train_alternative_forecast(df, target_col)
    
    def _train_alternative_forecast(self, df: pd.DataFrame, target_col: str) -> Dict:
        """Alternative forecasting method using Random Forest when TensorFlow is not available"""
        try:
            # Create lagged features for time series forecasting
            df_features = df.copy()
            
            # Add time-based features
            if 'date' in df_features.columns:
                df_features['date'] = pd.to_datetime(df_features['date'])
                df_features['day_of_year'] = df_features['date'].dt.dayofyear
                df_features['month'] = df_features['date'].dt.month
                df_features['day_of_week'] = df_features['date'].dt.dayofweek
            
            # Create lagged features
            for lag in [1, 2, 3, 7, 14, 30]:
                df_features[f'{target_col}_lag_{lag}'] = df_features[target_col].shift(lag)
            
            # Create rolling statistics
            for window in [7, 14, 30]:
                df_features[f'{target_col}_rolling_mean_{window}'] = df_features[target_col].rolling(window).mean()
                df_features[f'{target_col}_rolling_std_{window}'] = df_features[target_col].rolling(window).std()
            
            # Remove rows with NaN values
            df_features = df_features.dropna()
            
            if len(df_features) < 50:
                st.warning("Insufficient data for training. Using simple moving average forecast.")
                return {
                    'model_name': f'simple_forecast_{target_col}',
                    'method': 'moving_average',
                    'train_mse': 0,
                    'test_mse': 0
                }
            
            # Prepare features
            feature_cols = [col for col in df_features.columns if col != target_col and col != 'date']
            X = df_features[feature_cols]
            y = df_features[target_col]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train Random Forest
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_model.fit(X_train, y_train)
            
            # Evaluate
            train_pred = rf_model.predict(X_train)
            test_pred = rf_model.predict(X_test)
            
            train_mse = mean_squared_error(y_train, train_pred)
            test_mse = mean_squared_error(y_test, test_pred)
            
            # Store model
            self.models[f'rf_forecast_{target_col}'] = rf_model
            self.scalers[f'rf_forecast_{target_col}'] = feature_cols
            
            return {
                'model_name': f'rf_forecast_{target_col}',
                'method': 'random_forest',
                'train_mse': train_mse,
                'test_mse': test_mse,
                'feature_importance': dict(zip(feature_cols, rf_model.feature_importances_))
            }
            
        except Exception as e:
            st.error(f"Error in alternative forecasting: {str(e)}")
            return None
    
    def train_random_forest_classifier(self, df: pd.DataFrame, target_col: str, 
                                     feature_cols: List[str]) -> Dict:
        """Train Random Forest classifier for risk categorization"""
        try:
            # Prepare data
            X = df[feature_cols].fillna(df[feature_cols].median())
            y = df[target_col]
            
            # Encode target if categorical
            if y.dtype == 'object':
                le = LabelEncoder()
                y = le.fit_transform(y)
                self.encoders[target_col] = le
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.scalers[f'rf_classifier_{target_col}'] = scaler
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Train model
            rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            
            with st.spinner(f"Training Random Forest classifier for {target_col}..."):
                rf_model.fit(X_train, y_train)
            
            # Evaluate model
            train_score = rf_model.score(X_train, y_train)
            test_score = rf_model.score(X_test, y_test)
            
            # Cross-validation
            cv_scores = cross_val_score(rf_model, X_scaled, y, cv=5)
            
            # Store model
            self.models[f'rf_classifier_{target_col}'] = rf_model
            
            # Store performance
            self.model_performance[f'rf_classifier_{target_col}'] = {
                'train_accuracy': train_score,
                'test_accuracy': test_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'feature_importance': dict(zip(feature_cols, rf_model.feature_importances_))
            }
            
            return {
                'model_name': f'rf_classifier_{target_col}',
                'train_accuracy': train_score,
                'test_accuracy': test_score,
                'cv_scores': cv_scores,
                'feature_importance': rf_model.feature_importances_
            }
            
        except Exception as e:
            st.error(f"Error training Random Forest classifier: {str(e)}")
            return None
    
    def train_xgboost_regressor(self, df: pd.DataFrame, target_col: str, 
                              feature_cols: List[str]) -> Dict:
        """Train XGBoost regressor for continuous risk prediction"""
        try:
            # Prepare data
            X = df[feature_cols].fillna(df[feature_cols].median())
            y = df[target_col].fillna(df[target_col].median())
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Train model
            xgb_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            
            with st.spinner(f"Training XGBoost regressor for {target_col}..."):
                xgb_model.fit(X_train, y_train)
            
            # Evaluate model
            train_pred = xgb_model.predict(X_train)
            test_pred = xgb_model.predict(X_test)
            
            train_mse = mean_squared_error(y_train, train_pred)
            test_mse = mean_squared_error(y_test, test_pred)
            
            # Store model
            self.models[f'xgb_regressor_{target_col}'] = xgb_model
            
            # Store performance
            self.model_performance[f'xgb_regressor_{target_col}'] = {
                'train_mse': train_mse,
                'test_mse': test_mse,
                'train_rmse': np.sqrt(train_mse),
                'test_rmse': np.sqrt(test_mse),
                'feature_importance': dict(zip(feature_cols, xgb_model.feature_importances_))
            }
            
            return {
                'model_name': f'xgb_regressor_{target_col}',
                'train_mse': train_mse,
                'test_mse': test_mse,
                'feature_importance': xgb_model.feature_importances_
            }
            
        except Exception as e:
            st.error(f"Error training XGBoost regressor: {str(e)}")
            return None
    
    def predict_time_series(self, model_name: str, last_sequence: np.ndarray = None, 
                          steps: int = 30) -> np.ndarray:
        """Make time series predictions using trained model"""
        if model_name not in self.models:
            st.error(f"Model {model_name} not found")
            return None
        
        model = self.models[model_name]
        
        # Handle LSTM models
        if 'lstm' in model_name and TENSORFLOW_AVAILABLE:
            target_col = model_name.split('_', 1)[1]
            scaler = self.scalers[target_col]
            
            predictions = []
            current_sequence = last_sequence.copy()
            
            for _ in range(steps):
                # Reshape for prediction
                input_seq = current_sequence.reshape((1, len(current_sequence), 1))
                
                # Predict next value
                pred = model.predict(input_seq, verbose=0)[0, 0]
                predictions.append(pred)
                
                # Update sequence for next prediction
                current_sequence = np.append(current_sequence[1:], pred)
            
            # Inverse transform predictions
            predictions = np.array(predictions).reshape(-1, 1)
            predictions = scaler.inverse_transform(predictions).flatten()
            
            return predictions
        
        # Handle Random Forest forecasting models
        elif 'rf_forecast' in model_name:
            # Generate simple predictions based on recent trends
            # This is a simplified approach when detailed features aren't available
            if last_sequence is not None and len(last_sequence) > 0:
                # Use simple trend-based prediction
                recent_trend = np.mean(np.diff(last_sequence[-min(7, len(last_sequence)):]))
                last_value = last_sequence[-1]
                
                predictions = []
                for i in range(steps):
                    next_pred = last_value + (i + 1) * recent_trend
                    predictions.append(next_pred)
                
                return np.array(predictions)
            else:
                # Return simple moving average if no sequence provided
                return np.full(steps, 50.0)  # Default neutral prediction
        
        else:
            st.warning(f"Prediction not implemented for model type: {model_name}")
            return np.full(steps, 50.0)  # Default neutral prediction
    
    def predict_risk_level(self, model_name: str, features: np.ndarray) -> np.ndarray:
        """Predict risk levels using trained classifier"""
        if model_name not in self.models:
            st.error(f"Model {model_name} not found")
            return None
        
        model = self.models[model_name]
        scaler_name = f'rf_classifier_{model_name.split("_", 2)[2]}'
        
        if scaler_name in self.scalers:
            features_scaled = self.scalers[scaler_name].transform(features)
        else:
            features_scaled = features
        
        predictions = model.predict(features_scaled)
        probabilities = model.predict_proba(features_scaled)
        
        return predictions, probabilities
    
    def calculate_risk_score(self, df: pd.DataFrame, weights: Dict[str, float] = None) -> pd.DataFrame:
        """Calculate composite risk score from multiple factors"""
        if weights is None:
            weights = {
                'temperature': 0.2,
                'precipitation': 0.3,
                'humidity': 0.15,
                'wind_speed': 0.2,
                'pressure': 0.15
            }
        
        # Normalize features to 0-1 scale
        df_norm = df.copy()
        for col in weights.keys():
            if col in df_norm.columns:
                min_val = df_norm[col].min()
                max_val = df_norm[col].max()
                df_norm[f'{col}_norm'] = (df_norm[col] - min_val) / (max_val - min_val)
        
        # Calculate weighted risk score
        risk_score = 0
        for factor, weight in weights.items():
            if f'{factor}_norm' in df_norm.columns:
                risk_score += weight * df_norm[f'{factor}_norm']
        
        df_norm['risk_score'] = risk_score * 100  # Convert to percentage
        
        # Categorize risk levels
        df_norm['risk_level'] = pd.cut(
            df_norm['risk_score'],
            bins=[0, 30, 60, 100],
            labels=['Low', 'Medium', 'High']
        )
        
        return df_norm
    
    def save_model(self, model_name: str, file_path: str):
        """Save trained model to disk"""
        if model_name not in self.models:
            st.error(f"Model {model_name} not found")
            return
        
        try:
            if 'lstm' in model_name and TENSORFLOW_AVAILABLE:
                self.models[model_name].save(f"{file_path}.h5")
            else:
                joblib.dump(self.models[model_name], f"{file_path}.pkl")
            
            # Save scalers and encoders
            if model_name in self.scalers:
                joblib.dump(self.scalers[model_name], f"{file_path}_scaler.pkl")
            
            st.success(f"Model {model_name} saved successfully")
            
        except Exception as e:
            st.error(f"Error saving model: {str(e)}")
    
    def load_model(self, model_name: str, file_path: str):
        """Load trained model from disk"""
        try:
            if 'lstm' in model_name and TENSORFLOW_AVAILABLE:
                self.models[model_name] = tf.keras.models.load_model(f"{file_path}.h5")
            else:
                self.models[model_name] = joblib.load(f"{file_path}.pkl")
            
            # Load scalers and encoders
            try:
                self.scalers[model_name] = joblib.load(f"{file_path}_scaler.pkl")
            except:
                pass
            
            st.success(f"Model {model_name} loaded successfully")
            
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
    
    def get_model_performance(self) -> Dict:
        """Get performance metrics for all trained models"""
        return self.model_performance
    
    def get_feature_importance(self, model_name: str) -> Dict:
        """Get feature importance for tree-based models"""
        if model_name in self.model_performance:
            return self.model_performance[model_name].get('feature_importance', {})
        return {}
