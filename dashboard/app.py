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
import importlib

# CIRCUIT DATA
CIRCUITS = [
    {"emoji":"🇦🇺", "name":"Australian Grand Prix", "location":"Melbourne Grand Prix Circuit", "lap_length":5.303, "total_distance":307.574, "laps":58},
    {"emoji":"🇨🇳", "name":"Chinese Grand Prix", "location":"Shanghai International Circuit", "lap_length":5.451, "total_distance":305.066, "laps":56},
    {"emoji":"🇯🇵", "name":"Japanese Grand Prix", "location":"Suzuka", "lap_length":5.807, "total_distance":307.471, "laps":53},
    {"emoji":"🇧🇭", "name":"Bahrain Grand Prix", "location":"Bahrain International Circuit", "lap_length":5.412, "total_distance":308.238, "laps":57},
    {"emoji":"🇸🇦", "name":"Saudi Arabia Grand Prix", "location":"Jeddah Street Circuit", "lap_length":6.175, "total_distance":308.750, "laps":50},
    {"emoji":"🇺🇸", "name":"Miami Grand Prix", "location":"Hard Rock Stadium Circuit", "lap_length":5.41, "total_distance":308.37, "laps":57},
    {"emoji":"🇮🇹", "name":"Imola Grand Prix", "location":"Autodromo Internazionale Enzo e Dino Ferrari", "lap_length":4.909, "total_distance":309.949, "laps":63},
    {"emoji":"🇲🇨", "name":"Monaco Grand Prix", "location":"Circuit de Monaco", "lap_length":3.337, "total_distance":260.286, "laps":78},
    {"emoji":"🇪🇸", "name":"Spanish Grand Prix", "location":"Circuit de Barcelona-Catalunya", "lap_length":4.655, "total_distance":307.104, "laps":66},
    {"emoji":"🇨🇦", "name":"Canadian Grand Prix", "location":"Circuit Gilles Villeneuve", "lap_length":4.361, "total_distance":305.270, "laps":70},
    {"emoji":"🇦🇹", "name":"Austrian Grand Prix", "location":"Red Bull Ring", "lap_length":4.318, "total_distance":306.452, "laps":71},
    {"emoji":"🇬🇧", "name":"British Grand Prix", "location":"Silverstone Circuit", "lap_length":5.891, "total_distance":306.198, "laps":52},
    {"emoji":"🇧🇪", "name":"Belgian Grand Prix", "location":"Circuit de Spa-Francorchamps", "lap_length":7.004, "total_distance":308.052, "laps":44},
    {"emoji":"🇭🇺", "name":"Hungarian Grand Prix", "location":"Hungaroring", "lap_length":4.381, "total_distance":306.630, "laps":70},
    {"emoji":"🇳🇱", "name":"Dutch Grand Prix", "location":"Zandvoort", "lap_length":4.259, "total_distance":306.648, "laps":72},
    {"emoji":"🇮🇹", "name":"Italian Grand Prix", "location":"Autodromo Nazionale di Monza", "lap_length":5.793, "total_distance":306.720, "laps":53},
    {"emoji":"🇦🇿", "name":"Azerbaijan Grand Prix", "location":"Baku City Circuit", "lap_length":6.003, "total_distance":306.049, "laps":51},
    {"emoji":"🇸🇬", "name":"Singapore Grand Prix", "location":"Marina Bay Street Circuit", "lap_length":5.063, "total_distance":308.706, "laps":61},
    {"emoji":"🇺🇸", "name":"United States Grand Prix", "location":"Circuit of the Americas", "lap_length":5.513, "total_distance":308.405, "laps":56},
    {"emoji":"🇲🇽", "name":"Mexican Grand Prix", "location":"Autodromo Hermanos Rodriguez", "lap_length":4.304, "total_distance":305.354, "laps":71},
    {"emoji":"🇧🇷", "name":"Brazilian Grand Prix", "location":"Autodromo Jose Carlos Pace", "lap_length":4.309, "total_distance":305.879, "laps":71},
    {"emoji":"🇺🇸", "name":"Las Vegas Grand Prix", "location":"Las Vegas Street Circuit", "lap_length":6.201, "total_distance":310.05, "laps":50},
    {"emoji":"🇶🇦", "name":"Qatar Grand Prix", "location":"Lusail Circuit", "lap_length":5.419, "total_distance":308.826, "laps":57},
    {"emoji":"🇦🇪", "name":"Abu Dhabi Grand Prix", "location":"Yas Marina Circuit", "lap_length":5.554, "total_distance":305.355, "laps":55},
]

# Add telemetry csv loader
data_loader = importlib.import_module('utils.data_loader')
TELEMETRY_CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'sample_telemetry.csv')

# SESSION STATE
CIRCUIT_NAMES = [f"{c['emoji']} {c['name']}" for c in CIRCUITS]
def circuit_by_select(select_val):
    for c in CIRCUITS:
        if select_val.endswith(c['name']):
            return c
    return CIRCUITS[0]

def ensure_csv_loaded():
    if 'telemetry_df' not in st.session_state:
        df = pd.read_csv(TELEMETRY_CSV_PATH)
        st.session_state.telemetry_df = df
        st.session_state.circuit_index = 0
        st.session_state.playback_index = 0
        st.session_state.playback_playing = False
        st.session_state.playback_speed = 1.0

# --- UI ---
st.set_page_config(page_title="ApexVision F1 Telemetry Dashboard", page_icon="🏎️", layout="wide", initial_sidebar_state="expanded")

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<h2 style='margin-bottom:-5px'>🏁 <span style='color:#e056fd'>Playback Controls</span></h2>", unsafe_allow_html=True)
    selected = st.selectbox("Select Circuit", CIRCUIT_NAMES, key="selected_circuit")
    circuit = circuit_by_select(selected)
    st.session_state.circuit_index = CIRCUIT_NAMES.index(selected)
    st.session_state.max_laps = circuit['laps']
    
    # --- Circuit Info Card ---
    st.markdown(f"""
    <div style='background:#191970aa;border-radius:10px;padding:1rem;margin-top:0.5rem;margin-bottom:1rem;'>
      <span style='font-size:1.4rem;'>{circuit['emoji']}</span> <b style='font-size:1.2rem;'>{circuit['name']}</b><br>
      <span style='font-size:0.95rem;color:#aaa;'>{circuit['location']}</span><br>
      <b>Laps:</b> {circuit['laps']}  <b>Lap Length:</b> {circuit['lap_length']} km<br>
      <b>Total Distance:</b> {circuit['total_distance']} km
    </div>
    """, unsafe_allow_html=True)

# --- LOAD CSV DATA ---
ensure_csv_loaded()
df = st.session_state.telemetry_df
max_lap = min(circuit['laps'], len(df))  # data-robust

# --- Playback UI ---
row_end = max_lap-1
play_idx = st.session_state.playback_index
if play_idx > row_end:
    play_idx = row_end
    st.session_state.playback_index = row_end

# Play controls (modern horizontal)
colA, colB, colC, colSpeed = st.columns([1,1,1,2])
with colA:
    st.button("⏮️", key="prev_btn", help="Previous Lap", on_click=lambda: st.session_state.update({'playback_index': max(play_idx-1, 0), 'playback_playing': False}))
with colB:
    play_lab = "⏸️" if st.session_state.playback_playing else "▶️"
    st.button(play_lab, key="playpause_btn", help="Play/Pause", on_click=lambda: st.session_state.update({'playback_playing': not st.session_state.playback_playing}))
with colC:
    st.button("⏭️", key="next_btn", help="Next Lap", on_click=lambda: st.session_state.update({'playback_index': min(play_idx+1, row_end), 'playback_playing': False}))
with colSpeed:
    st.session_state.playback_speed = st.slider("Speed (Hz)", 0.2, 5.0, float(st.session_state.get('playback_speed',1.0)), 0.1, key="speed_slider", help="Playback speed (laps per second)")

lap_value = st.slider(
    "Jump to Lap",
    min_value=1, max_value=max_lap, value=play_idx+1,
    key='slider_lap', format="%d", help="Skip directly to any lap of this circuit."
)
st.session_state.playback_index = lap_value-1

# --- Playback logic ---
if st.session_state.playback_playing:
    time.sleep(1.0/max(0.1, st.session_state.playback_speed))
    if st.session_state.playback_index < row_end:
        st.session_state.playback_index += 1
        st.experimental_rerun()
    else:
        st.session_state.playback_playing = False

# --- MAIN DASHBOARD (only render if enough laps) ---
if max_lap < circuit['laps']:
    st.warning(f"Only {max_lap} laps of telemetry available, circuit requires {circuit['laps']}. Displaying available laps only.")

if play_idx < max_lap:
    row = df.iloc[play_idx].to_dict()
    try:
        telemetry_data = {
            'timestamp': row.get('timestamp', ''),
            'car_number': row.get('car_number', 0),
            'driver_name': row.get('driver_name', 'N/A'),
            'tire_data': {
                'compound': row.get('tire_compound', 'medium'),
                'age': row.get('tire_age', 0),
                'wear': row.get('tire_wear', 0.0),
                'temperature': row.get('tire_temperature', 90.0),
                'pressure': row.get('tire_pressure', 21.0),
                'degradation_rate': 0.01,
                'performance_factor': max(0.0, 1.0 - float(row.get('tire_wear', 0.0)))
            },
            'fuel_data': {
                'current_level': float(row.get('current_fuel', 0.0)),
                'consumption_rate': float(row.get('consumption_rate', 2.0)),
                'estimated_remaining_laps': int(float(row.get('current_fuel', 0.0)) / max(float(row.get('consumption_rate', 2.0)), 1e-4)),
                'fuel_save_mode': False
            },
            'position_data': {
                'current_position': int(row.get('position', 1)),
                'lap_number': play_idx+1,
                'sector_times': [0,0,0],
                'lap_time': float(row.get('lap_time', 0.0)),
                'gap_to_leader': float(row.get('gap_to_leader', 0.0)),
                'gap_to_car_ahead': float(row.get('gap_to_car_ahead', 0.0)),
                'gap_to_car_behind': float(row.get('gap_to_car_behind', 0.0))
            },
            'weather_data': {
                'air_temperature': float(row.get('air_temperature', 25)),
                'track_temperature': float(row.get('track_temperature', 30)),
                'humidity': float(row.get('humidity', 50)),
                'wind_speed': float(row.get('wind_speed', 0)),
                'wind_direction': 0.0,
                'rain_probability': 0.0
            },
            'safety_car_status': bool(row.get('safety_car', False)),
            'virtual_safety_car_status': bool(row.get('virtual_safety_car', False)),
            'drs_available': True,
            'drs_active': bool(row.get('drs_active', False))
        }
    except Exception as e:
        st.error(f"Telemetry mapping error at lap {play_idx+1}: {e}")
        st.stop()

    # --- MAIN CONTENT (unchanged analytics/visuals) ---
    display_race_overview(telemetry_data)
    st.markdown("---")
    display_ai_recommendation(telemetry_data)
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        display_tire_analysis(telemetry_data)
    with col2:
        display_fuel_analysis(telemetry_data)
    st.markdown("---")
    display_traffic_analysis(telemetry_data)
    st.markdown("---")
    display_race_timeline()
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Dynamic Pit Strategy Engine (DPSE) - AI-Powered Formula One Strategy Optimization</p>
        <p>Built with Streamlit, TensorFlow, and Reinforcement Learning</p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.error('Not enough telemetry data for selected circuit. Please choose a different circuit.')

# --- CUSTOM CSS ---
st.markdown("""
<style>
    section[data-testid="stSidebar"] div.stButton > button {
        border-radius: 2rem;
        color: #fff;
        font-size: 1.35rem;
        background: linear-gradient(90deg, #a18cd1 0%, #fbc2eb 100%);
        border: none;
        margin-bottom: 8px;
        width: 100%;
        box-shadow: 0 2px 10px #10103522;
        transition: background 0.2s;
    }
    div[data-baseweb="slider"] > div, .stSlider > div {
        background: linear-gradient(90deg, #43cea2 0%, #185a9d 100%) !important;
        border-radius: 2rem !important;
    }
    section[data-testid="stSidebar"] .stSlider > label {
        font-size:1.05rem;
        color:#fa8d00;
    }
    section[data-testid="stSidebar"] .stSlider .css-1dp5vir, section[data-testid="stSidebar"] .stSlider .css-1b9e5ed {
        color: #fa8d00 !important;
    }
</style>
""", unsafe_allow_html=True)
