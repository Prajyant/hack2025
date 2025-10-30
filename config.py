"""
Configuration file for Dynamic Pit Strategy Engine (DPSE)
"""
import os
from typing import Dict, Any

# Application settings
APP_NAME = "Dynamic Pit Strategy Engine (DPSE)"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = "AI-powered Formula One pit stop strategy optimization"

# Model settings
MODEL_SETTINGS = {
    'tire_degradation': {
        'model_type': 'gradient_boosting',
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 6,
        'random_state': 42
    },
    'fuel_consumption': {
        'model_type': 'random_forest',
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': 42
    },
    'rl_agent': {
        'algorithm': 'PPO',
        'total_timesteps': 10000,
        'learning_rate': 0.0003,
        'n_steps': 2048,
        'batch_size': 64
    }
}

# Race simulation settings
SIMULATION_SETTINGS = {
    'default_cars': 20,
    'default_laps': 50,
    'tire_compounds': ['soft', 'medium', 'hard'],
    'base_lap_time': 90.0,
    'pit_stop_time': 22.0,  # seconds
    'safety_car_probability': 0.05,
    'virtual_safety_car_probability': 0.02
}

# Dashboard settings
DASHBOARD_SETTINGS = {
    'refresh_interval': 1.0,  # seconds
    'max_telemetry_history': 1000,
    'chart_colors': {
        'tire_wear': '#FF6B6B',
        'fuel_level': '#4ECDC4',
        'position': '#45B7D1',
        'lap_time': '#96CEB4',
        'temperature': '#FFEAA7'
    }
}

# File paths
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
DASHBOARD_DIR = os.path.join(os.path.dirname(__file__), 'dashboard')
SIMULATION_DIR = os.path.join(os.path.dirname(__file__), 'simulation')
UTILS_DIR = os.path.join(os.path.dirname(__file__), 'utils')

# Model file paths
TIRE_MODEL_PATH = os.path.join(MODELS_DIR, 'tire_degradation_model.pkl')
FUEL_MODEL_PATH = os.path.join(MODELS_DIR, 'fuel_consumption_model.pkl')
RL_MODEL_PATH = os.path.join(MODELS_DIR, 'pit_stop_agent.pkl')

# Logging settings
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
    },
    'handlers': {
        'default': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.StreamHandler',
        },
    },
    'loggers': {
        '': {
            'handlers': ['default'],
            'level': 'INFO',
            'propagate': False
        }
    }
}

# API settings (for future real-time data integration)
API_SETTINGS = {
    'f1_api_base_url': 'https://api.formula1.com',
    'telemetry_endpoint': '/v1/telemetry',
    'race_data_endpoint': '/v1/race-data',
    'update_interval': 1.0,  # seconds
    'timeout': 10.0  # seconds
}

# Performance settings
PERFORMANCE_SETTINGS = {
    'max_telemetry_points': 10000,
    'prediction_batch_size': 100,
    'cache_size': 1000,
    'parallel_processing': True,
    'num_workers': 4
}

# Safety thresholds
SAFETY_THRESHOLDS = {
    'tire_wear_warning': 0.7,
    'tire_wear_critical': 0.85,
    'fuel_level_warning': 30.0,  # kg
    'fuel_level_critical': 15.0,  # kg
    'min_gap_for_undercut': 2.0,  # seconds
    'min_gap_for_overcut': 2.0,  # seconds
}

# Weather impact factors
WEATHER_FACTORS = {
    'temperature_impact': {
        'tire_degradation': 0.01,  # per degree above 25°C
        'fuel_consumption': 0.005,  # per degree above 25°C
        'lap_time': 0.002  # per degree above 25°C
    },
    'humidity_impact': {
        'tire_degradation': 0.001,  # per 10% humidity
        'fuel_consumption': 0.0005,  # per 10% humidity
    },
    'wind_impact': {
        'fuel_consumption': 0.01,  # per km/h wind speed
        'lap_time': 0.005  # per km/h wind speed
    }
}

# Strategy parameters
STRATEGY_PARAMETERS = {
    'undercut_threshold': 2.0,  # seconds gap needed
    'overcut_threshold': 2.0,  # seconds gap needed
    'safety_car_bonus': 2.0,  # bonus for pitting under SC
    'position_weight': 0.1,  # weight for position in reward
    'tire_penalty_weight': 2.0,  # weight for tire wear penalty
    'fuel_penalty_weight': 0.1,  # weight for fuel level penalty
    'pit_penalty_weight': 1.0,  # weight for pit stop penalty
}

def get_config() -> Dict[str, Any]:
    """Get complete configuration dictionary"""
    return {
        'app': {
            'name': APP_NAME,
            'version': APP_VERSION,
            'description': APP_DESCRIPTION
        },
        'models': MODEL_SETTINGS,
        'simulation': SIMULATION_SETTINGS,
        'dashboard': DASHBOARD_SETTINGS,
        'logging': LOGGING_CONFIG,
        'api': API_SETTINGS,
        'performance': PERFORMANCE_SETTINGS,
        'safety': SAFETY_THRESHOLDS,
        'weather': WEATHER_FACTORS,
        'strategy': STRATEGY_PARAMETERS,
        'paths': {
            'data': DATA_DIR,
            'models': MODELS_DIR,
            'dashboard': DASHBOARD_DIR,
            'simulation': SIMULATION_DIR,
            'utils': UTILS_DIR
        }
    }
