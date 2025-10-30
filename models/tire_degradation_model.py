"""
Tire degradation prediction model using machine learning
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from typing import List, Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

class TireDegradationModel:
    """Machine learning model for predicting tire degradation"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = [
            'tire_age', 'tire_temperature', 'tire_pressure', 'track_temperature',
            'air_temperature', 'humidity', 'wind_speed', 'lap_time', 'sector_1_time',
            'sector_2_time', 'sector_3_time', 'position', 'gap_to_leader'
        ]
        self.is_trained = False
    
    def prepare_features(self, telemetry_data: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and targets from telemetry data"""
        features = []
        targets = []
        
        for i, data in enumerate(telemetry_data):
            if i == 0:
                continue  # Skip first data point (no previous wear to compare)
            
            # Extract features
            feature_vector = [
                data.get('tire_age', 0),
                data.get('tire_temperature', 20),
                data.get('tire_pressure', 20),
                data.get('track_temperature', 20),
                data.get('air_temperature', 20),
                data.get('humidity', 50),
                data.get('wind_speed', 0),
                data.get('lap_time', 90),
                data.get('sector_1_time', 30),
                data.get('sector_2_time', 30),
                data.get('sector_3_time', 30),
                data.get('position', 10),
                data.get('gap_to_leader', 0)
            ]
            
            # Target is the wear increase from previous lap
            current_wear = data.get('tire_wear', 0)
            previous_wear = telemetry_data[i-1].get('tire_wear', 0)
            wear_increase = current_wear - previous_wear
            
            features.append(feature_vector)
            targets.append(wear_increase)
        
        return np.array(features), np.array(targets)
    
    def train(self, telemetry_data: List[Dict], test_size: float = 0.2):
        """Train the tire degradation model"""
        if len(telemetry_data) < 10:
            print("Warning: Not enough data for training. Using default model.")
            self._create_default_model()
            return
        
        X, y = self.prepare_features(telemetry_data)
        
        if len(X) == 0:
            print("Warning: No valid training data. Using default model.")
            self._create_default_model()
            return
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model (using ensemble of different models)
        self.model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Tire Degradation Model Performance:")
        print(f"MSE: {mse:.4f}")
        print(f"R²: {r2:.4f}")
        
        self.is_trained = True
    
    def _create_default_model(self):
        """Create a default model with basic heuristics"""
        self.model = None
        self.is_trained = True
    
    def predict_degradation(self, current_telemetry: Dict, laps_ahead: int = 1) -> float:
        """Predict tire degradation for upcoming laps"""
        if not self.is_trained or self.model is None:
            return self._default_degradation_prediction(current_telemetry, laps_ahead)
        
        # Prepare feature vector
        feature_vector = np.array([[
            current_telemetry.get('tire_age', 0),
            current_telemetry.get('tire_temperature', 20),
            current_telemetry.get('tire_pressure', 20),
            current_telemetry.get('track_temperature', 20),
            current_telemetry.get('air_temperature', 20),
            current_telemetry.get('humidity', 50),
            current_telemetry.get('wind_speed', 0),
            current_telemetry.get('lap_time', 90),
            current_telemetry.get('sector_1_time', 30),
            current_telemetry.get('sector_2_time', 30),
            current_telemetry.get('sector_3_time', 30),
            current_telemetry.get('position', 10),
            current_telemetry.get('gap_to_leader', 0)
        ]])
        
        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        # Predict degradation
        degradation = self.model.predict(feature_vector_scaled)[0]
        
        # Ensure non-negative degradation
        return max(0.0, degradation * laps_ahead)
    
    def _default_degradation_prediction(self, current_telemetry: Dict, laps_ahead: int) -> float:
        """Default degradation prediction using heuristics"""
        tire_age = current_telemetry.get('tire_age', 0)
        tire_temperature = current_telemetry.get('tire_temperature', 20)
        track_temperature = current_telemetry.get('track_temperature', 20)
        
        # Base degradation rate
        base_rate = 0.01  # 1% per lap for new tires
        
        # Age factor (tires degrade faster as they age)
        age_factor = 1.0 + (tire_age * 0.1)
        
        # Temperature factor (hotter = more degradation)
        temp_factor = 1.0 + ((tire_temperature - 20) / 100)
        
        # Track temperature factor
        track_temp_factor = 1.0 + ((track_temperature - 20) / 50)
        
        degradation = base_rate * age_factor * temp_factor * track_temp_factor * laps_ahead
        
        return max(0.0, min(0.1, degradation))  # Cap at 10% per lap
    
    def predict_tire_life(self, current_telemetry: Dict, max_laps: int = 50) -> int:
        """Predict remaining tire life in laps"""
        current_wear = current_telemetry.get('tire_wear', 0)
        max_wear = 0.8  # Change tires when wear reaches 80%
        
        if current_wear >= max_wear:
            return 0
        
        remaining_wear = max_wear - current_wear
        
        # Predict degradation for each lap until wear threshold
        for lap in range(1, max_laps + 1):
            degradation = self.predict_degradation(current_telemetry, lap)
            if degradation >= remaining_wear:
                return lap - 1
        
        return max_laps
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if self.is_trained:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'is_trained': self.is_trained
            }
            joblib.dump(model_data, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        try:
            model_data = joblib.load(filepath)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            self.is_trained = model_data['is_trained']
        except FileNotFoundError:
            print(f"Model file {filepath} not found. Using default model.")
            self._create_default_model()
