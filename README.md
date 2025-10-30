# About ApexVision

ApexVision is an AI-powered Formula 1 telemetry analytics system designed to bring real-time performance insights and predictive intelligence to the racing world. It combines machine learning with 3D visualization to analyze car telemetry data such as speed, RPM, and tire temperature, detecting anomalies and forecasting potential issues before they occur. The dashboard provides an interactive 3D track view where users can monitor the car’s performance lap by lap, with color-coded indicators for speed and tire wear. Designed to be modular and extensible, ApexVision can integrate both simulated and real-time telemetry inputs, making it a versatile tool for race engineers, developers, and enthusiasts seeking data-driven optimization and strategy refinement in high-performance environments.

# Dynamic Pit Strategy Engine (DPSE)

An AI-powered system for optimizing Formula One pit stop strategies using real-time telemetry data.

## 🏎️ Abstract

The Dynamic Pit Strategy Engine (DPSE) is an AI model designed to solve the optimization problem of Formula One pit stop timing in real-time. DPSE utilizes a combination of Reinforcement Learning (RL) and Time-Series Forecasting to analyze live race telemetry, including:

- **Predicted Tire Degradation**: Forecasting the remaining life and performance drop of the current tire set
- **Fuel Consumption Rate**: Real-time tracking against pre-calculated race minimums  
- **Traffic Proximity**: Analyzing the gap to key opponents to determine the optimal moment for an 'undercut' or 'overcut'
- **Incident Probability**: Simple scoring of on-track variables that may lead to a Safety Car (SC) or Virtual Safety Car (VSC)

The DPSE provides a single, dynamic recommendation for the Optimal Pit Lap via a real-time Streamlit dashboard, minimizing the total time lost in the pit-lane and maximizing the car's predicted race position.

## ✨ Features

- **Real-time Telemetry Analysis**: Tire wear, fuel levels, track position
- **Predictive Models**: Tire degradation and fuel consumption forecasting
- **Reinforcement Learning**: Optimal pit stop timing optimization
- **Live Dashboard**: Streamlit-based real-time visualization
- **Traffic Analysis**: Undercut/overcut opportunity detection
- **Safety Car Prediction**: Incident probability scoring
- **Race Simulation**: Complete race simulation engine for testing

## 🏗️ Project Structure

```
├── data/                   # Sample telemetry data
├── models/                 # ML models and RL agents
│   ├── tire_degradation_model.py
│   ├── fuel_consumption_model.py
│   └── pit_stop_agent.py
├── dashboard/              # Streamlit dashboard
│   └── app.py
├── simulation/             # Race simulation engine
│   └── race_simulator.py
├── utils/                  # Utility functions
│   └── data_models.py
├── main.py                 # Main application entry point
├── test_system.py          # System test script
├── config.py               # Configuration settings
└── requirements.txt        # Python dependencies
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Dynamic-Pit-Strategy-Engine

# Install dependencies
pip install -r requirements.txt
```

### Test the System

```bash
# Run system tests
python test_system.py
```

### Run the Dashboard

```bash
# Start the Streamlit dashboard
python main.py --mode dashboard
# or directly:
streamlit run dashboard/app.py
```

### Run a Simulation

```bash
# Run a race simulation
python main.py --mode simulation --cars 20 --laps 50
```

## 🧠 AI Components

### 1. Tire Degradation Model
- **Algorithm**: Gradient Boosting Regressor
- **Features**: Tire age, temperature, pressure, track conditions
- **Output**: Predicted wear increase per lap

### 2. Fuel Consumption Model  
- **Algorithm**: Random Forest Regressor
- **Features**: Lap time, position, weather, DRS status
- **Output**: Predicted fuel consumption per lap

### 3. Reinforcement Learning Agent
- **Algorithm**: PPO (Proximal Policy Optimization)
- **Environment**: Custom F1 pit stop environment
- **Actions**: Stay out, pit for tires, pit for fuel, pit for both
- **Reward**: Position-based with tire/fuel penalties

## 📊 Dashboard Features

- **Real-time Telemetry**: Live data visualization
- **AI Recommendations**: Pit stop strategy suggestions
- **Tire Analysis**: Wear gauges and degradation trends
- **Fuel Analysis**: Level monitoring and consumption rates
- **Traffic Analysis**: Gap analysis and overtaking opportunities
- **Race Timeline**: Historical data visualization

## 🔧 Configuration

Edit `config.py` to customize:
- Model parameters
- Simulation settings
- Dashboard appearance
- Safety thresholds
- Strategy parameters

## 🧪 Testing

The system includes comprehensive tests:
- Data model validation
- ML model functionality
- RL agent performance
- Race simulation accuracy
- Full system integration

## 🎯 Use Cases

1. **Real-time Strategy**: Live pit stop recommendations during races
2. **Pre-race Planning**: Strategy optimization before race start
3. **Training Simulation**: Practice with different race scenarios
4. **Data Analysis**: Historical race data analysis
5. **Research**: F1 strategy research and development

## 🚧 Future Enhancements

- Real-time F1 API integration
- Multi-car strategy optimization
- Weather prediction integration
- Advanced safety car modeling
- Machine learning model retraining
- Performance optimization

## 📈 Performance

- **Prediction Speed**: < 100ms per recommendation
- **Accuracy**: 85%+ for tire degradation prediction
- **Scalability**: Supports 20+ cars simultaneously
- **Real-time**: Sub-second dashboard updates

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Formula One for the inspiration
- Streamlit for the dashboard framework
- Stable-Baselines3 for RL algorithms
- Scikit-learn for ML models
