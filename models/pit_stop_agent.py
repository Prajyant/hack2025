"""
Reinforcement Learning agent for pit stop strategy optimization
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Try to import stable-baselines3, fall back to simple implementation if not available
try:
    from stable_baselines3 import PPO, DQN
    from stable_baselines3.common.env_util import make_vec_env
    STABLE_BASELINES_AVAILABLE = True
except ImportError:
    STABLE_BASELINES_AVAILABLE = False
    # print("Warning: stable-baselines3 not available. Using simple RL implementation.")

@dataclass
class RaceEnvironment:
    """Environment state for the race"""
    current_lap: int
    total_laps: int
    tire_wear: float
    tire_age: int
    fuel_level: float
    position: int
    gap_to_leader: float
    gap_to_car_ahead: float
    gap_to_car_behind: float
    track_temperature: float
    air_temperature: float
    safety_car_active: bool
    virtual_safety_car_active: bool
    drs_available: bool
    drs_active: bool

class PitStopEnvironment:
    """Environment for pit stop strategy optimization (minimal, gym-free)"""
    
    def __init__(self, max_laps: int = 50):
        self.max_laps = max_laps
        self.current_lap = 0
        self.race_state = None
        
        self.reset()
    
    def reset(self):
        """Reset the environment to initial state"""
        self.current_lap = 0
        self.race_state = RaceEnvironment(
            current_lap=0,
            total_laps=self.max_laps,
            tire_wear=0.0,
            tire_age=0,
            fuel_level=100.0,
            position=10,
            gap_to_leader=0.0,
            gap_to_car_ahead=2.0,
            gap_to_car_behind=2.0,
            track_temperature=25.0,
            air_temperature=20.0,
            safety_car_active=False,
            virtual_safety_car_active=False,
            drs_available=True,
            drs_active=False
        )
        
        return self._get_observation()
    
    def step(self, action: int):
        """Execute one step in the environment"""
        if self.current_lap >= self.max_laps:
            return self._get_observation(), 0, True, {}
        
        # Execute action
        reward = self._execute_action(action)
        
        # Update race state
        self._update_race_state()
        
        # Calculate reward
        reward = self._calculate_reward(action)
        
        # Check if race is finished
        done = self.current_lap >= self.max_laps
        
        return self._get_observation(), reward, done, {}
    
    def _execute_action(self, action: int):
        """Execute the pit stop action"""
        if action == 0:  # Stay out
            return 0
        elif action == 1:  # Pit for tires
            self.race_state.tire_wear = 0.0
            self.race_state.tire_age = 0
            return -3.0  # 3 seconds lost in pit
        elif action == 2:  # Pit for fuel
            self.race_state.fuel_level = 100.0
            return -2.0  # 2 seconds lost in pit
        elif action == 3:  # Pit for both
            self.race_state.tire_wear = 0.0
            self.race_state.tire_age = 0
            self.race_state.fuel_level = 100.0
            return -4.0  # 4 seconds lost in pit
    
    def _update_race_state(self):
        """Update the race state for the next lap"""
        self.current_lap += 1
        
        # Simulate tire degradation
        degradation_rate = 0.01 + (self.race_state.tire_age * 0.001)
        self.race_state.tire_wear = min(1.0, self.race_state.tire_wear + degradation_rate)
        self.race_state.tire_age += 1
        
        # Simulate fuel consumption
        consumption_rate = 2.0 + (self.race_state.position * 0.1)
        self.race_state.fuel_level = max(0, self.race_state.fuel_level - consumption_rate)
        
        # Simulate position changes (simplified)
        if self.race_state.tire_wear > 0.7:
            self.race_state.position = min(20, self.race_state.position + 1)
        
        # Update gaps (simplified)
        self.race_state.gap_to_leader += np.random.normal(0, 0.5)
        self.race_state.gap_to_car_ahead += np.random.normal(0, 0.3)
        self.race_state.gap_to_car_behind += np.random.normal(0, 0.3)
    
    def _calculate_reward(self, action: int) -> float:
        """Calculate reward for the action"""
        reward = 0.0
        
        # Position-based reward
        position_reward = (20 - self.race_state.position) * 0.1
        
        # Tire condition penalty
        tire_penalty = -self.race_state.tire_wear * 2.0
        
        # Fuel level penalty
        fuel_penalty = -max(0, 20 - self.race_state.fuel_level) * 0.1
        
        # Pit stop penalty
        pit_penalty = 0.0
        if action > 0:
            pit_penalty = -1.0
        
        # Safety car bonus
        safety_car_bonus = 0.0
        if self.race_state.safety_car_active and action > 0:
            safety_car_bonus = 2.0
        
        reward = position_reward + tire_penalty + fuel_penalty + pit_penalty + safety_car_bonus
        
        return reward
    
    def _get_observation(self):
        """Get current observation"""
        return np.array([
            self.race_state.tire_wear,
            self.race_state.tire_age,
            self.race_state.fuel_level,
            self.race_state.position,
            self.race_state.gap_to_leader,
            self.race_state.gap_to_car_ahead,
            self.race_state.gap_to_car_behind,
            self.race_state.track_temperature,
            self.race_state.air_temperature,
            1.0 if self.race_state.safety_car_active else 0.0,
            1.0 if self.race_state.drs_active else 0.0
        ], dtype=np.float32)

class PitStopAgent:
    """Reinforcement Learning agent for pit stop optimization"""
    
    def __init__(self, use_stable_baselines: bool = True):
        self.use_stable_baselines = use_stable_baselines and STABLE_BASELINES_AVAILABLE
        self.model = None
        self.env = None
        
        if self.use_stable_baselines:
            self._setup_stable_baselines()
        else:
            self._setup_simple_rl()
    
    def _setup_stable_baselines(self):
        """Setup stable-baselines3 model"""
        self.env = PitStopEnvironment()
        self.model = PPO("MlpPolicy", self.env, verbose=1)
    
    def _setup_simple_rl(self):
        """Setup simple RL implementation"""
        self.env = PitStopEnvironment()
        self.model = SimpleRLAgent()
    
    def train(self, total_timesteps: int = 10000):
        """Train the RL agent"""
        if self.use_stable_baselines:
            self.model.learn(total_timesteps=total_timesteps)
        else:
            self.model.train(self.env, episodes=1000)
    
    def predict_action(self, observation: np.ndarray) -> Tuple[int, float]:
        """Predict the best action for given observation"""
        if self.use_stable_baselines:
            action, _ = self.model.predict(observation, deterministic=True)
            return action, 1.0  # Confidence not available in stable-baselines3
        else:
            return self.model.predict(observation)
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if self.use_stable_baselines and self.model:
            self.model.save(filepath)
        else:
            # Save simple model
            import joblib
            joblib.dump(self.model, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        if self.use_stable_baselines:
            self.model = PPO.load(filepath)
        else:
            import joblib
            self.model = joblib.load(filepath)

class SimpleRLAgent:
    """Simple RL agent implementation (fallback when stable-baselines3 is not available)"""
    
    def __init__(self):
        self.q_table = {}
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.epsilon = 0.1
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
    
    def _get_state_key(self, observation: np.ndarray) -> str:
        """Convert observation to state key"""
        # Discretize continuous observations
        tire_wear_bin = int(observation[0] * 10)  # 0-10
        tire_age_bin = min(int(observation[1]), 10)  # 0-10
        fuel_bin = int(observation[2] / 10)  # 0-10
        position_bin = min(int(observation[3]), 19)  # 0-19
        
        return f"{tire_wear_bin}_{tire_age_bin}_{fuel_bin}_{position_bin}"
    
    def predict(self, observation: np.ndarray) -> Tuple[int, float]:
        """Predict action and confidence"""
        state_key = self._get_state_key(observation)
        
        if state_key not in self.q_table:
            # Initialize Q-values for new state
            self.q_table[state_key] = [0.0, 0.0, 0.0, 0.0]
        
        # Epsilon-greedy action selection
        if np.random.random() < self.epsilon:
            action = np.random.randint(0, 4)
        else:
            action = np.argmax(self.q_table[state_key])
        
        # Calculate confidence based on Q-value difference
        q_values = self.q_table[state_key]
        max_q = max(q_values)
        second_max_q = sorted(q_values)[-2]
        confidence = (max_q - second_max_q) / (max_q + 1e-8)
        
        return action, min(1.0, max(0.0, confidence))
    
    def train(self, env, episodes: int = 1000):
        """Train the agent"""
        for episode in range(episodes):
            observation = env.reset()
            done = False
            
            while not done:
                state_key = self._get_state_key(observation)
                
                if state_key not in self.q_table:
                    self.q_table[state_key] = [0.0, 0.0, 0.0, 0.0]
                
                # Choose action
                if np.random.random() < self.epsilon:
                    action = np.random.randint(0, 4)
                else:
                    action = np.argmax(self.q_table[state_key])
                
                # Execute action
                next_observation, reward, done, _ = env.step(action)
                
                # Update Q-value
                next_state_key = self._get_state_key(next_observation)
                if next_state_key not in self.q_table:
                    self.q_table[next_state_key] = [0.0, 0.0, 0.0, 0.0]
                
                # Q-learning update
                current_q = self.q_table[state_key][action]
                max_next_q = max(self.q_table[next_state_key])
                new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
                self.q_table[state_key][action] = new_q
                
                observation = next_observation
            
            # Decay epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
            if episode % 100 == 0:
                print(f"Episode {episode}, Epsilon: {self.epsilon:.3f}")

class PitStopStrategyEngine:
    """Main engine that combines all components for pit stop strategy optimization"""
    
    def __init__(self):
        self.tire_model = None
        self.fuel_model = None
        self.rl_agent = None
        self.telemetry_processor = None
    
    def initialize_models(self):
        """Initialize all ML models"""
        from models.tire_degradation_model import TireDegradationModel
        from models.fuel_consumption_model import FuelConsumptionModel
        
        self.tire_model = TireDegradationModel()
        self.fuel_model = FuelConsumptionModel()
        # Use simple RL agent by default to avoid heavy dependencies and API mismatches
        self.rl_agent = PitStopAgent(use_stable_baselines=False)
    
    def get_pit_stop_recommendation(self, telemetry_data: Dict) -> Dict[str, Any]:
        """Get pit stop recommendation based on current telemetry"""
        if not self.tire_model or not self.fuel_model or not self.rl_agent:
            self.initialize_models()
        
        # Prepare observation for RL agent
        observation = np.array([
            telemetry_data.get('tire_wear', 0),
            telemetry_data.get('tire_age', 0),
            telemetry_data.get('fuel_level', 100),
            telemetry_data.get('position', 10),
            telemetry_data.get('gap_to_leader', 0),
            telemetry_data.get('gap_to_car_ahead', 2),
            telemetry_data.get('gap_to_car_behind', 2),
            telemetry_data.get('track_temperature', 25),
            telemetry_data.get('air_temperature', 20),
            1.0 if telemetry_data.get('safety_car_active', False) else 0.0,
            1.0 if telemetry_data.get('drs_active', False) else 0.0
        ])
        
        # Get RL recommendation
        action, confidence = self.rl_agent.predict_action(observation)
        
        # Convert action to integer if it's a numpy array
        action = int(action) if hasattr(action, '__iter__') else action
        
        # Get tire and fuel predictions
        tire_life = self.tire_model.predict_tire_life(telemetry_data)
        fuel_life = self.fuel_model.predict_fuel_life(telemetry_data)
        
        # Generate recommendation
        recommendation = {
            'action': action,
            'confidence': confidence,
            'tire_life_remaining': tire_life,
            'fuel_life_remaining': fuel_life,
            'recommended_lap': telemetry_data.get('current_lap', 0) + self._calculate_optimal_lap(action, tire_life, fuel_life),
            'reasoning': self._generate_reasoning(action, tire_life, fuel_life, telemetry_data)
        }
        
        return recommendation
    
    def _calculate_optimal_lap(self, action: int, tire_life: int, fuel_life: int) -> int:
        """Calculate optimal lap for pit stop"""
        if action == 0:  # Stay out
            return 0
        elif action == 1:  # Pit for tires
            return max(1, tire_life - 2)  # Pit 2 laps before tires are done
        elif action == 2:  # Pit for fuel
            return max(1, fuel_life - 5)  # Pit 5 laps before fuel runs out
        else:  # Pit for both
            return max(1, min(tire_life - 2, fuel_life - 5))
    
    def _generate_reasoning(self, action: int, tire_life: int, fuel_life: int, telemetry_data: Dict) -> str:
        """Generate human-readable reasoning for the recommendation"""
        if action == 0:
            return "Stay out - tires and fuel are in good condition"
        elif action == 1:
            return f"Pit for tires - {tire_life} laps remaining before tire change needed"
        elif action == 2:
            return f"Pit for fuel - {fuel_life} laps remaining before fuel runs out"
        else:
            return f"Pit for both tires and fuel - tire life: {tire_life} laps, fuel life: {fuel_life} laps"
