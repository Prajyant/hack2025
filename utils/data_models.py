"""
Data models for Formula One telemetry data
"""
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from datetime import datetime
import pandas as pd
import numpy as np

@dataclass
class TireData:
    """Tire condition and performance data"""
    compound: str  # 'soft', 'medium', 'hard', 'intermediate', 'wet'
    age: int  # laps since last change
    wear: float  # 0.0 (new) to 1.0 (completely worn)
    temperature: float  # Celsius
    pressure: float  # PSI
    degradation_rate: float  # wear per lap
    performance_factor: float  # 0.0 to 1.0, affects lap time

@dataclass
class FuelData:
    """Fuel level and consumption data"""
    current_level: float  # kg
    consumption_rate: float  # kg per lap
    estimated_remaining_laps: int
    fuel_save_mode: bool  # if driver is fuel saving

@dataclass
class PositionData:
    """Track position and timing data"""
    current_position: int
    lap_number: int
    sector_times: List[float]  # [sector1, sector2, sector3]
    lap_time: float
    gap_to_leader: float  # seconds
    gap_to_car_ahead: float  # seconds
    gap_to_car_behind: float  # seconds

@dataclass
class WeatherData:
    """Weather and track conditions"""
    air_temperature: float  # Celsius
    track_temperature: float  # Celsius
    humidity: float  # percentage
    wind_speed: float  # km/h
    wind_direction: float  # degrees
    rain_probability: float  # 0.0 to 1.0

@dataclass
class TelemetryData:
    """Complete telemetry data for a single car at a point in time"""
    timestamp: datetime
    car_number: int
    driver_name: str
    tire_data: TireData
    fuel_data: FuelData
    position_data: PositionData
    weather_data: WeatherData
    safety_car_status: bool
    virtual_safety_car_status: bool
    drs_available: bool
    drs_active: bool

@dataclass
class PitStopRecommendation:
    """AI-generated pit stop recommendation"""
    recommended_lap: int
    confidence: float  # 0.0 to 1.0
    reasoning: str
    expected_position_change: int  # positive = gain positions
    time_lost_in_pit: float  # seconds
    tire_compound_suggestion: str
    fuel_amount: float  # kg to add
    risk_level: str  # 'low', 'medium', 'high'

@dataclass
class RaceState:
    """Current state of the race"""
    current_lap: int
    total_laps: int
    race_time_remaining: float  # seconds
    safety_car_laps_remaining: int
    virtual_safety_car_laps_remaining: int
    track_status: str  # 'green', 'yellow', 'red', 'safety_car', 'virtual_safety_car'

class TelemetryProcessor:
    """Process and analyze telemetry data"""
    
    def __init__(self):
        self.telemetry_history: List[TelemetryData] = []
        self.tire_degradation_model = None
        self.fuel_consumption_model = None
    
    def add_telemetry(self, telemetry: TelemetryData):
        """Add new telemetry data point"""
        self.telemetry_history.append(telemetry)
    
    def get_tire_degradation_trend(self, car_number: int, lookback_laps: int = 10) -> float:
        """Calculate tire degradation trend for a specific car"""
        car_telemetry = [t for t in self.telemetry_history if t.car_number == car_number]
        if len(car_telemetry) < 2:
            return 0.0
        
        recent_telemetry = car_telemetry[-lookback_laps:]
        wear_values = [t.tire_data.wear for t in recent_telemetry]
        
        if len(wear_values) < 2:
            return 0.0
        
        # Calculate degradation rate (wear increase per lap)
        degradation_rates = []
        for i in range(1, len(wear_values)):
            rate = (wear_values[i] - wear_values[i-1]) / 1.0  # per lap
            degradation_rates.append(rate)
        
        return np.mean(degradation_rates)
    
    def predict_tire_life_remaining(self, car_number: int) -> int:
        """Predict remaining laps before tire change needed"""
        car_telemetry = [t for t in self.telemetry_history if t.car_number == car_number]
        if not car_telemetry:
            return 0
        
        current_tire = car_telemetry[-1].tire_data
        degradation_rate = self.get_tire_degradation_trend(car_number)
        
        if degradation_rate <= 0:
            return 50  # Conservative estimate if no degradation detected
        
        # Calculate laps until wear reaches 0.8 (change threshold)
        remaining_wear = 0.8 - current_tire.wear
        if remaining_wear <= 0:
            return 0
        
        return int(remaining_wear / degradation_rate)
    
    def get_fuel_consumption_trend(self, car_number: int, lookback_laps: int = 10) -> float:
        """Calculate fuel consumption trend for a specific car"""
        car_telemetry = [t for t in self.telemetry_history if t.car_number == car_number]
        if len(car_telemetry) < 2:
            return 0.0
        
        recent_telemetry = car_telemetry[-lookback_laps:]
        fuel_levels = [t.fuel_data.current_level for t in recent_telemetry]
        
        if len(fuel_levels) < 2:
            return 0.0
        
        # Calculate consumption rate (fuel decrease per lap)
        consumption_rates = []
        for i in range(1, len(fuel_levels)):
            rate = (fuel_levels[i-1] - fuel_levels[i]) / 1.0  # per lap
            consumption_rates.append(rate)
        
        return np.mean(consumption_rates)
    
    def predict_fuel_life_remaining(self, car_number: int) -> int:
        """Predict remaining laps before fuel runs out"""
        car_telemetry = [t for t in self.telemetry_history if t.car_number == car_number]
        if not car_telemetry:
            return 0
        
        current_fuel = car_telemetry[-1].fuel_data
        consumption_rate = self.get_fuel_consumption_trend(car_number)
        
        if consumption_rate <= 0:
            return 100  # Conservative estimate if no consumption detected
        
        return int(current_fuel.current_level / consumption_rate)
    
    def get_traffic_analysis(self, car_number: int) -> Dict[str, Any]:
        """Analyze traffic situation for pit stop opportunities"""
        car_telemetry = [t for t in self.telemetry_history if t.car_number == car_number]
        if not car_telemetry:
            return {}
        
        current_telemetry = car_telemetry[-1]
        position_data = current_telemetry.position_data
        
        return {
            'gap_to_leader': position_data.gap_to_leader,
            'gap_to_car_ahead': position_data.gap_to_car_ahead,
            'gap_to_car_behind': position_data.gap_to_car_behind,
            'undercut_opportunity': position_data.gap_to_car_ahead > 2.0,  # 2+ seconds gap
            'overcut_opportunity': position_data.gap_to_car_behind > 2.0,  # 2+ seconds gap
            'traffic_density': self._calculate_traffic_density(car_number)
        }
    
    def _calculate_traffic_density(self, car_number: int) -> float:
        """Calculate traffic density around a car (0.0 = no traffic, 1.0 = heavy traffic)"""
        # This would analyze gaps to nearby cars
        # For now, return a simple heuristic
        return 0.5  # Placeholder
    
    def get_safety_car_probability(self) -> float:
        """Calculate probability of Safety Car or VSC deployment"""
        if not self.telemetry_history:
            return 0.0
        
        # Simple heuristic based on recent incidents and weather
        recent_telemetry = self.telemetry_history[-5:] if len(self.telemetry_history) >= 5 else self.telemetry_history
        
        weather_risk = 0.0
        for telemetry in recent_telemetry:
            if telemetry.weather_data.rain_probability > 0.3:
                weather_risk += 0.2
            if telemetry.weather_data.track_temperature < 20:  # Cold track
                weather_risk += 0.1
        
        # Normalize to 0-1 range
        return min(weather_risk, 1.0)
