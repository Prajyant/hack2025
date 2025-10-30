"""
Fuel consumption prediction model using machine learning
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

class FuelConsumptionModel:
    """Machine learning model for predicting fuel consumption"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = [
            'lap_time', 'sector_1_time', 'sector_2_time', 'sector_3_time',
            'position', 'gap_to_leader', 'gap_to_car_ahead', 'gap_to_car_behind',
            'track_temperature', 'air_temperature', 'humidity', 'wind_speed',
            'drs_active', 'fuel_save_mode', 'tire_age', 'tire_wear'
        ]
        self.is_trained = False
    
    def prepare_features(self, telemetry_data: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and targets from telemetry data"""
        features = []
        targets = []
        
        for i, data in enumerate(telemetry_data):
            if i == 0:
                continue  # Skip first data point (no previous fuel to compare)
            
            # Extract features
            feature_vector = [
                data.get('lap_time', 90),
                data.get('sector_1_time', 30),
                data.get('sector_2_time', 30),
                data.get('sector_3_time', 30),
                data.get('position', 10),
                data.get('gap_to_leader', 0),
                data.get('gap_to_car_ahead', 0),
                data.get('gap_to_car_behind', 0),
                data.get('track_temperature', 20),
                data.get('air_temperature', 20),
                data.get('humidity', 50),
                data.get('wind_speed', 0),
                1.0 if data.get('drs_active', False) else 0.0,
                1.0 if data.get('fuel_save_mode', False) else 0.0,
                data.get('tire_age', 0),
                data.get('tire_wear', 0)
            ]
            
            # Target is the fuel consumption from previous lap
            current_fuel = data.get('fuel_level', 100)
            previous_fuel = telemetry_data[i-1].get('fuel_level', 100)
            fuel_consumption = previous_fuel - current_fuel
            
            features.append(feature_vector)
            targets.append(fuel_consumption)
        
        return np.array(features), np.array(targets)
    
    def train(self, telemetry_data: List[Dict], test_size: float = 0.2):
        """Train the fuel consumption model"""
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
        
        # Train model
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Fuel Consumption Model Performance:")
        print(f"MSE: {mse:.4f}")
        print(f"R²: {r2:.4f}")
        
        self.is_trained = True
    
    def _create_default_model(self):
        """Create a default model with basic heuristics"""
        self.model = None
        self.is_trained = True
    
    def predict_consumption(self, current_telemetry: Dict, laps_ahead: int = 1) -> float:
        """Predict fuel consumption for upcoming laps"""
        if not self.is_trained or self.model is None:
            return self._default_consumption_prediction(current_telemetry, laps_ahead)
        
        # Prepare feature vector
        feature_vector = np.array([[
            current_telemetry.get('lap_time', 90),
            current_telemetry.get('sector_1_time', 30),
            current_telemetry.get('sector_2_time', 30),
            current_telemetry.get('sector_3_time', 30),
            current_telemetry.get('position', 10),
            current_telemetry.get('gap_to_leader', 0),
            current_telemetry.get('gap_to_car_ahead', 0),
            current_telemetry.get('gap_to_car_behind', 0),
            current_telemetry.get('track_temperature', 20),
            current_telemetry.get('air_temperature', 20),
            current_telemetry.get('humidity', 50),
            current_telemetry.get('wind_speed', 0),
            1.0 if current_telemetry.get('drs_active', False) else 0.0,
            1.0 if current_telemetry.get('fuel_save_mode', False) else 0.0,
            current_telemetry.get('tire_age', 0),
            current_telemetry.get('tire_wear', 0)
        ]])
        
        # Scale features
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        # Predict consumption
        consumption = self.model.predict(feature_vector_scaled)[0]
        
        # Ensure positive consumption
        return max(0.1, consumption * laps_ahead)
    
    def _default_consumption_prediction(self, current_telemetry: Dict, laps_ahead: int) -> float:
        """Default consumption prediction using heuristics"""
        base_consumption = 2.0  # kg per lap base consumption
        
        # Lap time factor (faster laps = more fuel)
        lap_time = current_telemetry.get('lap_time', 90)
        time_factor = 1.0 + (90 - lap_time) / 100  # Faster = more fuel
        
        # Position factor (leading = more fuel due to clean air)
        position = current_telemetry.get('position', 10)
        position_factor = 1.0 + (position - 1) * 0.05  # Leading = more fuel
        
        # DRS factor
        drs_factor = 1.1 if current_telemetry.get('drs_active', False) else 1.0
        
        # Fuel save mode factor
        save_factor = 0.8 if current_telemetry.get('fuel_save_mode', False) else 1.0
        
        # Tire wear factor (worn tires = more fuel)
        tire_wear = current_telemetry.get('tire_wear', 0)
        tire_factor = 1.0 + tire_wear * 0.2
        
        consumption = base_consumption * time_factor * position_factor * drs_factor * save_factor * tire_factor * laps_ahead
        
        return max(0.1, consumption)
    
    def predict_fuel_life(self, current_telemetry: Dict, max_laps: int = 100) -> int:
        """Predict remaining fuel life in laps"""
        current_fuel = current_telemetry.get('fuel_level', 100)
        
        if current_fuel <= 0:
            return 0
        
        # Predict consumption for each lap until fuel runs out
        for lap in range(1, max_laps + 1):
            consumption = self.predict_consumption(current_telemetry, lap)
            if consumption >= current_fuel:
                return lap - 1
        
        return max_laps
    
    def predict_fuel_needed(self, current_telemetry: Dict, target_laps: int) -> float:
        """Predict fuel needed for target number of laps"""
        total_consumption = 0.0
        
        for lap in range(1, target_laps + 1):
            consumption = self.predict_consumption(current_telemetry, lap)
            total_consumption += consumption
        
        return total_consumption
    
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
