"""
Enhanced Streamlit Dashboard for Dynamic Pit Strategy Engine (DPSE)
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_models import TelemetryData, TireData, FuelData, PositionData, WeatherData, PitStopRecommendation
from utils.circuits import CIRCUITS
from models.pit_stop_agent import PitStopStrategyEngine
from simulation.race_simulator import RaceSimulator

# Page configuration
st.set_page_config(
    page_title="Dynamic Pit Strategy Engine",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern UI CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f1419 0%, #1a202c 50%, #2d3748 100%);
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        text-align: center;
        margin: 0 0 1rem 0;
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4, #45b7d1, #96ceb4);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        text-shadow: 0 0 30px rgba(255,255,255,0.5);
    }
    
    .subheader {
        color: #cbd5e0; 
        font-weight: 400;
        text-align: center;
        margin-bottom: 2rem;
        font-size: 1.2rem;
    }
    
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 20px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        margin: 10px 0;
    }
    
    .metric-container {
        background: linear-gradient(135deg, rgba(255,107,107,0.1) 0%, rgba(78,205,196,0.1) 100%);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 15px;
        text-align: center;
    }
    
    .recommendation-card {
        background: linear-gradient(135deg, rgba(0,200,83,0.1) 0%, rgba(0,200,83,0.05) 100%);
        border-left: 4px solid #00c853;
        border-radius: 12px;
        padding: 20px;
    }
    
    .warning-card {
        background: linear-gradient(135deg, rgba(255,193,7,0.1) 0%, rgba(255,193,7,0.05) 100%);
        border-left: 4px solid #ffc107;
        border-radius: 12px;
        padding: 20px;
    }
    
    .danger-card {
        background: linear-gradient(135deg, rgba(255,82,82,0.1) 0%, rgba(255,82,82,0.05) 100%);
        border-left: 4px solid #ff5252;
        border-radius: 12px;
        padding: 20px;
    }
    
    .circuit-info {
        background: linear-gradient(135deg, rgba(69,178,177,0.1) 0%, rgba(150,206,180,0.1) 100%);
        border-radius: 12px;
        padding: 15px;
        margin: 10px 0;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a202c 0%, #2d3748 100%);
    }
    
    /* Metrics styling */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 8px;
        padding: 10px;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #e2e8f0 !important;
    }
    
    .stMarkdown p {
        color: #cbd5e0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'telemetry_data' not in st.session_state:
        st.session_state.telemetry_data = {}
    if 'strategy_engine' not in st.session_state:
        st.session_state.strategy_engine = PitStopStrategyEngine()
        st.session_state.strategy_engine.initialize_models()
    if 'selected_circuit' not in st.session_state:
        st.session_state.selected_circuit = list(CIRCUITS.keys())[0]
    if 'total_laps' not in st.session_state:
        st.session_state.total_laps = CIRCUITS[st.session_state.selected_circuit]['laps']
    if 'race_simulator' not in st.session_state:
        st.session_state.race_simulator = RaceSimulator(total_laps=st.session_state.total_laps)
    if 'simulation_running' not in st.session_state:
        st.session_state.simulation_running = False
    if 'current_lap' not in st.session_state:
        st.session_state.current_lap = 1

def create_telemetry_data():
    """Create sample telemetry data for demonstration"""
    base_time = datetime.now()
    
    return {
        'timestamp': base_time,
        'car_number': 44,
        'driver_name': 'Lewis Hamilton',
        'tire_data': {
            'compound': np.random.choice(['soft', 'medium', 'hard']),
            'age': np.random.randint(1, 25),
            'wear': np.random.uniform(0.1, 0.8),
            'temperature': np.random.uniform(80, 120),
            'pressure': np.random.uniform(19, 23),
            'degradation_rate': np.random.uniform(0.005, 0.02),
            'performance_factor': np.random.uniform(0.7, 1.0)
        },
        'fuel_data': {
            'current_level': np.random.uniform(15, 90),
            'consumption_rate': np.random.uniform(1.8, 2.8),
            'estimated_remaining_laps': np.random.randint(10, 45),
            'fuel_save_mode': np.random.choice([True, False])
        },
        'position_data': {
            'current_position': np.random.randint(1, 20),
            'lap_number': st.session_state.current_lap,
            'sector_times': [
                np.random.uniform(25, 35),
                np.random.uniform(25, 35),
                np.random.uniform(25, 35)
            ],
            'lap_time': np.random.uniform(80, 100),
            'gap_to_leader': np.random.uniform(0, 40),
            'gap_to_car_ahead': np.random.uniform(0.2, 8),
            'gap_to_car_behind': np.random.uniform(0.2, 8)
        },
        'weather_data': {
            'air_temperature': np.random.uniform(18, 35),
            'track_temperature': np.random.uniform(25, 55),
            'humidity': np.random.uniform(30, 80),
            'wind_speed': np.random.uniform(0, 20),
            'wind_direction': np.random.uniform(0, 360),
            'rain_probability': np.random.uniform(0, 0.4)
        },
        'safety_car_status': np.random.choice([True, False], p=[0.1, 0.9]),
        'virtual_safety_car_status': np.random.choice([True, False], p=[0.05, 0.95]),
        'drs_available': True,
        'drs_active': np.random.choice([True, False], p=[0.3, 0.7])
    }

def display_race_overview(telemetry_data):
    """Display race overview metrics"""
    st.markdown("### 🏁 Race Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Position",
            value=f"P{telemetry_data['position_data']['current_position']}"
        )
    
    with col2:
        st.metric(
            label="Lap Time",
            value=f"{telemetry_data['position_data']['lap_time']:.2f}s"
        )
    
    with col3:
        st.metric(
            label="Gap to Leader",
            value=f"{telemetry_data['position_data']['gap_to_leader']:.1f}s"
        )
    
    with col4:
        st.metric(
            label="Lap Progress",
            value=f"{telemetry_data['position_data']['lap_number']} / {st.session_state.total_laps}"
        )

def display_tire_analysis(telemetry_data):
    """Display tire condition analysis"""
    st.markdown("### 🏁 Tire Analysis")
    
    tire_data = telemetry_data['tire_data']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Tire wear gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = tire_data['wear'] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Tire Wear (%)"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "#ff6b6b"},
                'steps': [
                    {'range': [0, 50], 'color': "#4ecdc4"},
                    {'range': [50, 80], 'color': "#ffc107"},
                    {'range': [80, 100], 'color': "#ff5252"}
                ],
                'threshold': {
                    'line': {'color': "#ff5252", 'width': 4},
                    'thickness': 0.75,
                    'value': 80
                }
            }
        ))
        fig.update_layout(height=250, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("**Tire Metrics**")
        col2_1, col2_2 = st.columns(2)
        with col2_1:
            st.metric("Compound", tire_data['compound'].title())
            st.metric("Age", f"{tire_data['age']} laps")
            st.metric("Temperature", f"{tire_data['temperature']:.0f}°C")
        with col2_2:
            st.metric("Pressure", f"{tire_data['pressure']:.1f} PSI")
            st.metric("Performance", f"{tire_data['performance_factor']:.1%}")
            st.metric("Degradation", f"{tire_data['degradation_rate']:.3f}/lap")

def display_fuel_analysis(telemetry_data):
    """Display fuel level analysis"""
    st.markdown("### ⛽ Fuel Analysis")
    
    fuel_data = telemetry_data['fuel_data']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Fuel gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = fuel_data['current_level'],
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Fuel Level (kg)"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "#4ecdc4"},
                'steps': [
                    {'range': [0, 20], 'color': "#ff5252"},
                    {'range': [20, 50], 'color': "#ffc107"},
                    {'range': [50, 100], 'color': "#4ecdc4"}
                ],
                'threshold': {
                    'line': {'color': "#ff5252", 'width': 4},
                    'thickness': 0.75,
                    'value': 20
                }
            }
        ))
        fig.update_layout(height=250, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("**Fuel Metrics**")
        col2_1, col2_2 = st.columns(2)
        with col2_1:
            st.metric("Current Level", f"{fuel_data['current_level']:.1f} kg")
            st.metric("Consumption Rate", f"{fuel_data['consumption_rate']:.2f} kg/lap")
        with col2_2:
            st.metric("Remaining Laps", fuel_data['estimated_remaining_laps'])
            st.metric("Fuel Save Mode", "ON" if fuel_data['fuel_save_mode'] else "OFF")

def display_ai_recommendation(telemetry_data):
    """Display AI pit stop recommendation"""
    st.markdown("### 🤖 AI Pit Stop Recommendation")
    
    # Get recommendation from strategy engine
    recommendation = st.session_state.strategy_engine.get_pit_stop_recommendation(telemetry_data)
    
    action_map = {
        0: "🟢 STAY OUT",
        1: "🔴 PIT FOR TIRES",
        2: "🔴 PIT FOR FUEL", 
        3: "🔴 PIT FOR BOTH"
    }
    
    action = int(recommendation['action']) if hasattr(recommendation['action'], '__iter__') else recommendation['action']
    confidence = float(recommendation['confidence'])
    
    # Color coding based on action and confidence
    if action == 0:
        card_class = "recommendation-card"
    elif confidence < 0.5:
        card_class = "warning-card"
    else:
        card_class = "danger-card"
    
    st.markdown(f"""
    <div class="{card_class}">
        <h3>{action_map[action]}</h3>
        <p><strong>Confidence:</strong> {confidence:.1%}</p>
        <p><strong>Reasoning:</strong> {recommendation['reasoning']}</p>
        <p><strong>Tire Life Remaining:</strong> {recommendation['tire_life_remaining']} laps</p>
        <p><strong>Fuel Life Remaining:</strong> {recommendation['fuel_life_remaining']} laps</p>
    </div>
    """, unsafe_allow_html=True)

def display_traffic_analysis(telemetry_data):
    """Display traffic analysis"""
    st.markdown("### 🚗 Traffic Analysis")
    
    position_data = telemetry_data['position_data']
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Gaps**")
        st.metric("To Car Ahead", f"{position_data['gap_to_car_ahead']:.2f}s")
        st.metric("To Car Behind", f"{position_data['gap_to_car_behind']:.2f}s")
    
    with col2:
        st.markdown("**Opportunities**")
        undercut_opp = position_data['gap_to_car_ahead'] > 2.0
        overcut_opp = position_data['gap_to_car_behind'] > 2.0
        
        st.markdown(f"**Undercut:** {'✅ Yes' if undercut_opp else '❌ No'}")
        st.markdown(f"**Overcut:** {'✅ Yes' if overcut_opp else '❌ No'}")
    
    with col3:
        st.markdown("**Track Status**")
        sc_status = "🟡 SC" if telemetry_data['safety_car_status'] else "🟢 Green"
        vsc_status = "🟡 VSC" if telemetry_data['virtual_safety_car_status'] else "🟢 Green"
        drs_status = "🟢 Available" if telemetry_data['drs_available'] else "🔴 Not Available"
        
        st.markdown(f"**Safety Car:** {sc_status}")
        st.markdown(f"**Virtual SC:** {vsc_status}")
        st.markdown(f"**DRS:** {drs_status}")

def display_race_timeline():
    """Display race timeline with realistic data"""
    st.markdown("### 📊 Race Timeline")
    
    total_laps = st.session_state.total_laps
    laps = list(range(1, min(total_laps + 1, 51)))  # Show up to 50 laps for performance
    
    # Generate realistic race data
    positions = []
    current_pos = 8
    for i in laps:
        # Simulate position changes
        change = np.random.choice([-1, 0, 1], p=[0.2, 0.6, 0.2])
        current_pos = max(1, min(20, current_pos + change))
        positions.append(current_pos)
    
    tire_wear = [min(1.0, (i-1) * (0.8/total_laps) + np.random.uniform(-0.05, 0.05)) for i in laps]
    fuel_level = [max(0, 100 - (i-1) * (90/total_laps) + np.random.uniform(-2, 2)) for i in laps]
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Position', 'Tire Wear (%)', 'Fuel Level (kg)'),
        vertical_spacing=0.1
    )
    
    # Position plot
    fig.add_trace(
        go.Scatter(x=laps, y=positions, mode='lines+markers', name='Position', 
                  line=dict(color='#45b7d1', width=3), marker=dict(size=6)),
        row=1, col=1
    )
    
    # Tire wear plot
    fig.add_trace(
        go.Scatter(x=laps, y=[w*100 for w in tire_wear], mode='lines', name='Tire Wear', 
                  line=dict(color='#ff6b6b', width=3)),
        row=2, col=1
    )
    fig.add_hline(y=80, line_dash="dash", line_color="#ff5252", row=2, col=1)
    
    # Fuel level plot
    fig.add_trace(
        go.Scatter(x=laps, y=fuel_level, mode='lines', name='Fuel Level', 
                  line=dict(color='#4ecdc4', width=3)),
        row=3, col=1
    )
    fig.add_hline(y=20, line_dash="dash", line_color="#ff5252", row=3, col=1)
    
    fig.update_layout(height=700, showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    fig.update_xaxes(title_text="Lap", row=3, col=1)
    fig.update_yaxes(title_text="Position", row=1, col=1, autorange="reversed")
    fig.update_yaxes(title_text="Wear (%)", row=2, col=1)
    fig.update_yaxes(title_text="Fuel (kg)", row=3, col=1)
    
    st.plotly_chart(fig, use_container_width=True)

def main():
    """Main dashboard application"""
    initialize_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🏎️ Dynamic Pit Strategy Engine</h1>', unsafe_allow_html=True)
    st.markdown("<p class='subheader'>AI-Powered Formula One Pit Stop Strategy Optimization</p>", unsafe_allow_html=True)
    
    # Sidebar controls
    st.sidebar.markdown("### 🎮 Controls")
    
    # Circuit selection
    circuit_options = list(CIRCUITS.keys())
    selected_idx = circuit_options.index(st.session_state.selected_circuit) if st.session_state.selected_circuit in circuit_options else 0
    
    selected = st.sidebar.selectbox(
        "Select Circuit", 
        circuit_options, 
        index=selected_idx,
        format_func=lambda x: f"{x}"
    )
    
    if selected != st.session_state.selected_circuit:
        st.session_state.selected_circuit = selected
        st.session_state.total_laps = CIRCUITS[selected]['laps']
        st.session_state.current_lap = 1
        st.session_state.race_simulator = RaceSimulator(total_laps=st.session_state.total_laps)
        st.session_state.telemetry_data = create_telemetry_data()
        st.rerun()

    # Circuit info card
    circuit = CIRCUITS[st.session_state.selected_circuit]
    with st.sidebar:
        st.markdown(f"""
        <div class='circuit-info'>
            <h4>📍 Circuit Info</h4>
            <p><b>Circuit:</b> {circuit['circuit']}</p>
            <p><b>Lap Length:</b> {circuit['length_km']:.3f} km</p>
            <p><b>Race Distance:</b> {circuit['race_distance_km']:.3f} km</p>
            <p><b>Total Laps:</b> {circuit['laps']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Controls
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("🔄 New Telemetry"):
            if st.session_state.current_lap <= st.session_state.total_laps:
                st.session_state.telemetry_data = create_telemetry_data()
                st.session_state.current_lap = min(st.session_state.current_lap + 1, st.session_state.total_laps)
                st.rerun()
    
    with col2:
        play_button_text = "⏸️ Pause" if st.session_state.simulation_running else "▶️ Play"
        if st.button(play_button_text):
            st.session_state.simulation_running = not st.session_state.simulation_running
            st.rerun()
    
    # Simulation speed control
    simulation_speed = st.sidebar.slider("Simulation Speed (Hz)", 0.5, 5.0, 1.0, 0.1)
    
    # Auto-refresh logic
    if st.session_state.simulation_running and st.session_state.current_lap <= st.session_state.total_laps:
        time.sleep(1.0 / simulation_speed)
        st.session_state.telemetry_data = create_telemetry_data()
        st.session_state.current_lap = min(st.session_state.current_lap + 1, st.session_state.total_laps)
        st.rerun()
    elif st.session_state.current_lap > st.session_state.total_laps:
        st.session_state.simulation_running = False
    
    # Generate initial telemetry if none exists
    if not st.session_state.telemetry_data:
        st.session_state.telemetry_data = create_telemetry_data()
    
    telemetry_data = st.session_state.telemetry_data
    
    # Progress bar
    progress = st.session_state.current_lap / st.session_state.total_laps
    st.progress(progress, text=f"Race Progress: {progress:.1%}")
    
    # Check if race is finished
    if st.session_state.current_lap > st.session_state.total_laps:
        st.success("🏁 Race Finished!")
        st.balloons()
    
    # Main dashboard content
    display_race_overview(telemetry_data)
    
    st.markdown("---")
    
    # AI Recommendation (most prominent)
    display_ai_recommendation(telemetry_data)
    
    st.markdown("---")
    
    # Analysis sections
    col1, col2 = st.columns(2)
    
    with col1:
        display_tire_analysis(telemetry_data)
    
    with col2:
        display_fuel_analysis(telemetry_data)
    
    st.markdown("---")
    
    display_traffic_analysis(telemetry_data)
    
    st.markdown("---")
    
    display_race_timeline()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #718096;'>
        <p>Dynamic Pit Strategy Engine (DPSE) - AI-Powered Formula One Strategy Optimization</p>
        <p>Built with Streamlit and Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()