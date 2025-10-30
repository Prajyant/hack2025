"""
Race simulation engine for testing and validation
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import random
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_models import TelemetryData, TireData, FuelData, PositionData, WeatherData

@dataclass
class Car:
    """Represents a single car in the race"""
    car_number: int
    driver_name: str
    team: str
    current_position: int
    tire_compound: str
    tire_age: int
    tire_wear: float
    fuel_level: float
    lap_time: float
    gap_to_leader: float
    pit_stops: int
    last_pit_lap: int

@dataclass
class RaceEvent:
    """Represents a race event (pit stop, crash, etc.)"""
    lap: int
    event_type: str  # 'pit_stop', 'crash', 'safety_car', 'virtual_safety_car'
    car_number: int
    description: str
    timestamp: datetime

class RaceSimulator:
    """Simulates a Formula One race with realistic dynamics"""
    
    def __init__(self, num_cars: int = 20, total_laps: int = 50):
        self.num_cars = num_cars
        self.total_laps = total_laps
        self.current_lap = 1
        self.race_events: List[RaceEvent] = []
        self.cars: List[Car] = []
        self.weather_data = self._initialize_weather()
        self.safety_car_active = False
        self.virtual_safety_car_active = False
        self.safety_car_laps_remaining = 0
        
        # Initialize cars
        self._initialize_cars()
    
    def _initialize_cars(self):
        """Initialize all cars with realistic starting positions"""
        driver_names = [
            "Lewis Hamilton", "Max Verstappen", "Charles Leclerc", "Lando Norris",
            "Carlos Sainz", "George Russell", "Fernando Alonso", "Oscar Piastri",
            "Sergio Perez", "Lance Stroll", "Pierre Gasly", "Esteban Ocon",
            "Valtteri Bottas", "Zhou Guanyu", "Nico Hulkenberg", "Kevin Magnussen",
            "Yuki Tsunoda", "Daniel Ricciardo", "Alex Albon", "Logan Sargeant"
        ]
        
        teams = [
            "Mercedes", "Red Bull", "Ferrari", "McLaren", "McLaren",
            "Mercedes", "Aston Martin", "McLaren", "Red Bull", "Aston Martin",
            "Alpine", "Alpine", "Sauber", "Sauber", "Haas", "Haas",
            "AlphaTauri", "AlphaTauri", "Williams", "Williams"
        ]
        
        for i in range(self.num_cars):
            car = Car(
                car_number=44 + i,
                driver_name=driver_names[i],
                team=teams[i],
                current_position=i + 1,
                tire_compound=random.choice(['soft', 'medium', 'hard']),
                tire_age=0,
                tire_wear=0.0,
                fuel_level=100.0,
                lap_time=90.0 + random.uniform(-2, 2),
                gap_to_leader=0.0,
                pit_stops=0,
                last_pit_lap=0
            )
            self.cars.append(car)
    
    def _initialize_weather(self) -> WeatherData:
        """Initialize weather conditions"""
        return WeatherData(
            air_temperature=random.uniform(15, 35),
            track_temperature=random.uniform(20, 50),
            humidity=random.uniform(30, 80),
            wind_speed=random.uniform(0, 15),
            wind_direction=random.uniform(0, 360),
            rain_probability=random.uniform(0, 0.3)
        )
    
    def simulate_lap(self) -> List[TelemetryData]:
        """Simulate one lap of the race"""
        telemetry_data = []
        
        # Update weather (gradual changes)
        self._update_weather()
        
        # Simulate each car's lap
        for car in self.cars:
            # Update car state
            self._update_car_state(car)
            
            # Create telemetry data
            telemetry = self._create_telemetry_data(car)
            telemetry_data.append(telemetry)
        
        # Check for race events
        self._check_race_events()
        
        # Update positions based on lap times
        self._update_positions()
        
        self.current_lap += 1
        return telemetry_data
    
    def _update_car_state(self, car: Car):
        """Update a car's state for the current lap"""
        # Tire degradation
        degradation_rate = self._calculate_tire_degradation(car)
        car.tire_wear = min(1.0, car.tire_wear + degradation_rate)
        car.tire_age += 1
        
        # Fuel consumption
        consumption_rate = self._calculate_fuel_consumption(car)
        car.fuel_level = max(0, car.fuel_level - consumption_rate)
        
        # Lap time calculation
        car.lap_time = self._calculate_lap_time(car)
        
        # Update gap to leader
        if car.current_position > 1:
            leader = next(c for c in self.cars if c.current_position == 1)
            car.gap_to_leader = leader.gap_to_leader + car.lap_time - leader.lap_time
    
    def _calculate_tire_degradation(self, car: Car) -> float:
        """Calculate tire degradation for a car"""
        base_degradation = 0.01  # 1% per lap base
        
        # Age factor (tires degrade faster as they age)
        age_factor = 1.0 + (car.tire_age * 0.05)
        
        # Compound factor
        compound_factors = {'soft': 1.2, 'medium': 1.0, 'hard': 0.8}
        compound_factor = compound_factors.get(car.tire_compound, 1.0)
        
        # Temperature factor
        temp_factor = 1.0 + ((self.weather_data.track_temperature - 25) / 50)
        
        # Position factor (following cars have more degradation)
        position_factor = 1.0 + (car.current_position * 0.01)
        
        degradation = base_degradation * age_factor * compound_factor * temp_factor * position_factor
        
        return min(0.05, degradation)  # Cap at 5% per lap
    
    def _calculate_fuel_consumption(self, car: Car) -> float:
        """Calculate fuel consumption for a car"""
        base_consumption = 2.0  # kg per lap base
        
        # Position factor (leading cars use more fuel)
        position_factor = 1.0 + (car.current_position * 0.02)
        
        # Tire wear factor (worn tires = more fuel)
        tire_factor = 1.0 + (car.tire_wear * 0.3)
        
        # Weather factor
        weather_factor = 1.0 + (self.weather_data.wind_speed * 0.01)
        
        consumption = base_consumption * position_factor * tire_factor * weather_factor
        
        return consumption
    
    def _calculate_lap_time(self, car: Car) -> float:
        """Calculate lap time for a car"""
        base_time = 90.0  # Base lap time
        
        # Tire wear penalty
        tire_penalty = car.tire_wear * 2.0  # Up to 2 seconds penalty
        
        # Fuel load penalty
        fuel_penalty = (car.fuel_level / 100) * 1.0  # Up to 1 second penalty
        
        # Position factor (traffic)
        traffic_penalty = (car.current_position - 1) * 0.1
        
        # Weather factor
        weather_factor = 1.0 + (self.weather_data.wind_speed * 0.005)
        
        lap_time = base_time + tire_penalty + fuel_penalty + traffic_penalty
        lap_time *= weather_factor
        
        # Add some randomness
        lap_time += random.uniform(-0.5, 0.5)
        
        return max(85.0, lap_time)  # Minimum lap time
    
    def _create_telemetry_data(self, car: Car) -> TelemetryData:
        """Create telemetry data for a car"""
        # Find cars ahead and behind
        car_ahead = next((c for c in self.cars if c.current_position == car.current_position - 1), None)
        car_behind = next((c for c in self.cars if c.current_position == car.current_position + 1), None)
        
        gap_ahead = car_ahead.gap_to_leader - car.gap_to_leader if car_ahead else 0
        gap_behind = car.gap_to_leader - car_behind.gap_to_leader if car_behind else 0
        
        return TelemetryData(
            timestamp=datetime.now(),
            car_number=car.car_number,
            driver_name=car.driver_name,
            tire_data=TireData(
                compound=car.tire_compound,
                age=car.tire_age,
                wear=car.tire_wear,
                temperature=80 + random.uniform(-10, 20),
                pressure=20 + random.uniform(-1, 1),
                degradation_rate=self._calculate_tire_degradation(car),
                performance_factor=max(0.5, 1.0 - car.tire_wear * 0.5)
            ),
            fuel_data=FuelData(
                current_level=car.fuel_level,
                consumption_rate=self._calculate_fuel_consumption(car),
                estimated_remaining_laps=int(car.fuel_level / self._calculate_fuel_consumption(car)),
                fuel_save_mode=car.fuel_level < 30
            ),
            position_data=PositionData(
                current_position=car.current_position,
                lap_number=self.current_lap,
                sector_times=[
                    car.lap_time / 3 + random.uniform(-0.5, 0.5),
                    car.lap_time / 3 + random.uniform(-0.5, 0.5),
                    car.lap_time / 3 + random.uniform(-0.5, 0.5)
                ],
                lap_time=car.lap_time,
                gap_to_leader=car.gap_to_leader,
                gap_to_car_ahead=gap_ahead,
                gap_to_car_behind=gap_behind
            ),
            weather_data=self.weather_data,
            safety_car_status=self.safety_car_active,
            virtual_safety_car_status=self.virtual_safety_car_active,
            drs_available=car.current_position > 3,
            drs_active=car.current_position > 3 and random.random() < 0.3
        )
    
    def _update_weather(self):
        """Update weather conditions gradually"""
        # Temperature changes
        self.weather_data.air_temperature += random.uniform(-0.5, 0.5)
        self.weather_data.track_temperature += random.uniform(-1, 1)
        
        # Keep within realistic bounds
        self.weather_data.air_temperature = max(10, min(40, self.weather_data.air_temperature))
        self.weather_data.track_temperature = max(15, min(60, self.weather_data.track_temperature))
        
        # Wind changes
        self.weather_data.wind_speed += random.uniform(-1, 1)
        self.weather_data.wind_speed = max(0, min(20, self.weather_data.wind_speed))
    
    def _check_race_events(self):
        """Check for race events (crashes, safety car, etc.)"""
        # Safety car probability
        if not self.safety_car_active and random.random() < 0.05:  # 5% chance per lap
            self.safety_car_active = True
            self.safety_car_laps_remaining = random.randint(3, 8)
            
            # Add event
            event = RaceEvent(
                lap=self.current_lap,
                event_type='safety_car',
                car_number=0,
                description="Safety Car deployed",
                timestamp=datetime.now()
            )
            self.race_events.append(event)
        
        # End safety car
        if self.safety_car_active:
            self.safety_car_laps_remaining -= 1
            if self.safety_car_laps_remaining <= 0:
                self.safety_car_active = False
        
        # Virtual Safety Car probability
        if not self.virtual_safety_car_active and not self.safety_car_active and random.random() < 0.02:
            self.virtual_safety_car_active = True
            
            event = RaceEvent(
                lap=self.current_lap,
                event_type='virtual_safety_car',
                car_number=0,
                description="Virtual Safety Car deployed",
                timestamp=datetime.now()
            )
            self.race_events.append(event)
        elif self.virtual_safety_car_active and random.random() < 0.3:
            self.virtual_safety_car_active = False
    
    def _update_positions(self):
        """Update car positions based on lap times"""
        # Sort cars by lap time (fastest first)
        self.cars.sort(key=lambda x: x.lap_time)
        
        # Update positions
        for i, car in enumerate(self.cars):
            car.current_position = i + 1
    
    def execute_pit_stop(self, car_number: int, tire_compound: str = None, fuel_amount: float = None):
        """Execute a pit stop for a car"""
        car = next((c for c in self.cars if c.car_number == car_number), None)
        if not car:
            return False
        
        # Change tires if specified
        if tire_compound:
            car.tire_compound = tire_compound
            car.tire_age = 0
            car.tire_wear = 0.0
        
        # Add fuel if specified
        if fuel_amount:
            car.fuel_level = min(100, car.fuel_level + fuel_amount)
        
        # Record pit stop
        car.pit_stops += 1
        car.last_pit_lap = self.current_lap
        
        # Add time penalty (pit stop takes time)
        car.lap_time += random.uniform(20, 25)  # 20-25 seconds in pit
        
        # Add event
        event = RaceEvent(
            lap=self.current_lap,
            event_type='pit_stop',
            car_number=car_number,
            description=f"Pit stop - {tire_compound or 'no tire change'} - {fuel_amount or 0}kg fuel",
            timestamp=datetime.now()
        )
        self.race_events.append(event)
        
        return True
    
    def get_race_status(self) -> Dict[str, Any]:
        """Get current race status"""
        return {
            'current_lap': self.current_lap,
            'total_laps': self.total_laps,
            'safety_car_active': self.safety_car_active,
            'virtual_safety_car_active': self.virtual_safety_car_active,
            'weather': {
                'air_temperature': self.weather_data.air_temperature,
                'track_temperature': self.weather_data.track_temperature,
                'humidity': self.weather_data.humidity,
                'wind_speed': self.weather_data.wind_speed,
                'rain_probability': self.weather_data.rain_probability
            },
            'leader': self.cars[0].driver_name if self.cars else None,
            'total_events': len(self.race_events)
        }
    
    def get_leaderboard(self) -> List[Dict[str, Any]]:
        """Get current leaderboard"""
        leaderboard = []
        for car in self.cars:
            leaderboard.append({
                'position': car.current_position,
                'car_number': car.car_number,
                'driver': car.driver_name,
                'team': car.team,
                'tire_compound': car.tire_compound,
                'tire_age': car.tire_age,
                'fuel_level': car.fuel_level,
                'gap_to_leader': car.gap_to_leader,
                'pit_stops': car.pit_stops
            })
        return leaderboard
    
    def get_recent_events(self, num_events: int = 10) -> List[Dict[str, Any]]:
        """Get recent race events"""
        recent_events = self.race_events[-num_events:]
        return [
            {
                'lap': event.lap,
                'type': event.event_type,
                'car_number': event.car_number,
                'description': event.description,
                'timestamp': event.timestamp
            }
            for event in recent_events
        ]
    
    def is_race_finished(self) -> bool:
        """Check if race is finished"""
        return self.current_lap > self.total_laps
    
    def reset_race(self):
        """Reset the race to initial state"""
        self.current_lap = 1
        self.race_events = []
        self.safety_car_active = False
        self.virtual_safety_car_active = False
        self.safety_car_laps_remaining = 0
        self.weather_data = self._initialize_weather()
        self._initialize_cars()
