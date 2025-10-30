"""
Main application entry point for Dynamic Pit Strategy Engine (DPSE)
"""
import sys
import os
import argparse
from typing import Dict, Any

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_models import TelemetryProcessor
from models.pit_stop_agent import PitStopStrategyEngine
from simulation.race_simulator import RaceSimulator

def run_dashboard():
    """Run the Streamlit dashboard"""
    print("Starting Dynamic Pit Strategy Engine Dashboard...")
    print("Open your browser and go to: http://localhost:8501")
    # Lazy import to avoid Streamlit warnings during non-dashboard runs
    from dashboard.app import main as dashboard_main
    dashboard_main()

def run_simulation(num_cars: int = 20, total_laps: int = 50):
    """Run a race simulation for testing"""
    print("Starting Race Simulation...")
    
    # Initialize components
    simulator = RaceSimulator(num_cars=num_cars, total_laps=total_laps)
    strategy_engine = PitStopStrategyEngine()
    strategy_engine.initialize_models()
    telemetry_processor = TelemetryProcessor()
    
    print(f"Simulating {simulator.total_laps} lap race with {simulator.num_cars} cars...")
    
    # Run simulation
    for lap in range(1, simulator.total_laps + 1):
        print(f"\n--- Lap {lap} ---")
        
        # Simulate lap
        telemetry_data = simulator.simulate_lap()
        
        # Process telemetry for each car
        for telemetry in telemetry_data:
            telemetry_processor.add_telemetry(telemetry)
            
            # Get pit stop recommendation for car 44 (Lewis Hamilton)
            if telemetry.car_number == 44:
                recommendation = strategy_engine.get_pit_stop_recommendation({
                    'tire_wear': telemetry.tire_data.wear,
                    'tire_age': telemetry.tire_data.age,
                    'fuel_level': telemetry.fuel_data.current_level,
                    'position': telemetry.position_data.current_position,
                    'gap_to_leader': telemetry.position_data.gap_to_leader,
                    'gap_to_car_ahead': telemetry.position_data.gap_to_car_ahead,
                    'gap_to_car_behind': telemetry.position_data.gap_to_car_behind,
                    'track_temperature': telemetry.weather_data.track_temperature,
                    'air_temperature': telemetry.weather_data.air_temperature,
                    'safety_car_active': telemetry.safety_car_status,
                    'drs_active': telemetry.drs_active,
                    'current_lap': telemetry.position_data.lap_number
                })
                
                print(f"Car {telemetry.car_number} ({telemetry.driver_name}):")
                print(f"  Position: P{telemetry.position_data.current_position}")
                print(f"  Tire Wear: {telemetry.tire_data.wear:.1%} (Age: {telemetry.tire_data.age} laps)")
                print(f"  Fuel Level: {telemetry.fuel_data.current_level:.1f} kg")
                print(f"  Recommendation: {recommendation['reasoning']}")
                print(f"  Confidence: {recommendation['confidence']:.1%}")
                
                # Execute pit stop if recommended
                if recommendation['action'] > 0 and recommendation['confidence'] > 0.7:
                    tire_compound = 'medium' if recommendation['action'] in [1, 3] else None
                    fuel_amount = 50 if recommendation['action'] in [2, 3] else None
                    
                    if simulator.execute_pit_stop(44, tire_compound, fuel_amount):
                        print(f"  ✅ Pit stop executed: {tire_compound or 'no tire change'}, {fuel_amount or 0}kg fuel")
        
        # Check for race events
        if simulator.safety_car_active:
            print("🟡 Safety Car deployed")
        elif simulator.virtual_safety_car_active:
            print("🟡 Virtual Safety Car deployed")
        
        # Show leaderboard every 10 laps
        if lap % 10 == 0:
            print(f"\nLeaderboard after Lap {lap}:")
            leaderboard = simulator.get_leaderboard()
            for i, car in enumerate(leaderboard[:5]):  # Top 5
                print(f"  P{car['position']}: {car['driver']} ({car['team']}) - {car['tire_compound']} tires, {car['fuel_level']:.1f}kg fuel")
    
    print(f"\n🏁 Race finished!")
    print("Final Results:")
    final_leaderboard = simulator.get_leaderboard()
    for i, car in enumerate(final_leaderboard[:10]):  # Top 10
        print(f"  P{car['position']}: {car['driver']} ({car['team']}) - {car['pit_stops']} pit stops")

def run_training():
    """Train the ML models with sample data"""
    print("Training ML models...")
    
    # This would typically load real telemetry data
    # For now, we'll use the default models
    strategy_engine = PitStopStrategyEngine()
    strategy_engine.initialize_models()
    
    print("✅ Models initialized with default parameters")
    print("Note: For production use, train models with real F1 telemetry data")

def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(description='Dynamic Pit Strategy Engine (DPSE)')
    parser.add_argument('--mode', choices=['dashboard', 'simulation', 'train'], 
                       default='dashboard', help='Application mode')
    parser.add_argument('--cars', type=int, default=20, help='Number of cars in simulation')
    parser.add_argument('--laps', type=int, default=50, help='Number of laps in simulation')
    
    args = parser.parse_args()
    
    print("Dynamic Pit Strategy Engine (DPSE)")
    print("=" * 50)
    
    if args.mode == 'dashboard':
        run_dashboard()
    elif args.mode == 'simulation':
        run_simulation(num_cars=args.cars, total_laps=args.laps)
    elif args.mode == 'train':
        run_training()
    else:
        print("Invalid mode. Use --help for options.")

if __name__ == "__main__":
    main()
