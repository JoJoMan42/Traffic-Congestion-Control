"""
web.py — Adaptive Traffic Control Dashboard

Real-time visualization of ML-driven traffic signal decisions.
Reads controller output from traffic_data.txt and displays:
  - Per-lane traffic signals (green/red) with congestion scores
  - Predicted vehicle counts and system metrics
  - Regional traffic heatmap (Folium)

Usage:
    streamlit run web.py
"""

import streamlit as st
import json
import time
import os
from streamlit_folium import folium_static
import folium
from folium.plugins import Search


st.set_page_config(
    page_title="Adaptive Traffic Control System",
    page_icon="🚦",
    layout="wide"
)


# ── Custom CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .traffic-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px 16px;
        text-align: center;
        transition: all 0.3s ease;
    }
    .traffic-card:hover {
        border-color: rgba(255, 255, 255, 0.15);
        transform: translateY(-2px);
    }
    .traffic-card-green {
        background: linear-gradient(135deg, #0a2e1a 0%, #0d3320 100%);
        border: 1px solid rgba(34, 197, 94, 0.3);
        box-shadow: 0 0 30px rgba(34, 197, 94, 0.1);
    }

    .lane-label {
        font-size: 1.4rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 12px;
        letter-spacing: 2px;
    }

    .traffic-light-container {
        background-color: #111827;
        padding: 12px;
        border-radius: 12px;
        display: inline-flex;
        flex-direction: column;
        align-items: center;
        gap: 8px;
        border: 2px solid #1f2937;
        margin: 8px auto;
    }
    .traffic-light-circle {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        background-color: #1f2937;
        transition: all 0.4s ease;
    }
    .glow-red {
        background-color: #ef4444;
        box-shadow: 0 0 20px 6px rgba(239, 68, 68, 0.4);
    }
    .glow-green {
        background-color: #22c55e;
        box-shadow: 0 0 20px 6px rgba(34, 197, 94, 0.4);
    }

    .vehicle-count {
        font-size: 2rem;
        font-weight: 700;
        margin: 8px 0 2px;
    }
    .vehicle-count-green { color: #22c55e; }
    .vehicle-count-red { color: #94a3b8; }

    .vehicle-label {
        font-size: 0.75rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .congestion-bar-bg {
        background-color: #1f2937;
        border-radius: 8px;
        height: 10px;
        margin-top: 14px;
        overflow: hidden;
    }
    .congestion-bar-fill {
        height: 100%;
        border-radius: 8px;
        transition: width 0.5s ease;
    }
    .bar-green { background: linear-gradient(90deg, #22c55e, #4ade80); }
    .bar-red { background: linear-gradient(90deg, #475569, #64748b); }

    .status-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 10px;
    }
    .badge-green { background: rgba(34, 197, 94, 0.15); color: #22c55e; }
    .badge-red { background: rgba(239, 68, 68, 0.15); color: #ef4444; }

    .header-subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-top: -10px;
    }

    .timestamp-display {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 8px 16px;
        color: #94a3b8;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────
# DATA READING
# ────────────────────────────────────────────────

def read_traffic_data(filepath="traffic_data.txt"):
    """
    Read the latest signal decision from the controller's JSON output.
    Falls back to legacy Python dict format for compatibility.
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        return data
    except (FileNotFoundError, json.JSONDecodeError):
        # Fallback: try legacy format (Python dict literal)
        try:
            import ast
            with open(filepath, 'r') as f:
                legacy_data = ast.literal_eval(f.read())
            return {
                "timestamp": "—",
                "predictions": {},
                "signals": legacy_data,
                "green_lane": next((l for l, v in legacy_data.items() if v), None)
            }
        except Exception:
            return None


# ────────────────────────────────────────────────
# UI COMPONENTS
# ────────────────────────────────────────────────

def render_traffic_light(is_green):
    """Render an HTML traffic light (red or green active)."""
    top = "glow-red" if not is_green else ""
    bottom = "glow-green" if is_green else ""
    return f'''
    <div class="traffic-light-container">
        <div class="traffic-light-circle {top}"></div>
        <div class="traffic-light-circle"></div>
        <div class="traffic-light-circle {bottom}"></div>
    </div>
    '''


def render_lane_card(lane, is_green, predicted_count, max_count):
    """Render a full lane card with traffic light, vehicle count, and congestion bar."""
    card_class = "traffic-card traffic-card-green" if is_green else "traffic-card"
    count_class = "vehicle-count-green" if is_green else "vehicle-count-red"
    bar_class = "bar-green" if is_green else "bar-red"
    badge_class = "badge-green" if is_green else "badge-red"
    badge_text = "GREEN — ACTIVE" if is_green else "RED — HOLDING"

    bar_width = (predicted_count / max_count * 100) if max_count > 0 else 0
    count_display = f"{predicted_count:.0f}" if predicted_count else "—"

    light_html = render_traffic_light(is_green)

    return f'''
    <div class="{card_class}">
        <div class="lane-label">{lane}</div>
        {light_html}
        <div class="vehicle-count {count_class}">{count_display}</div>
        <div class="vehicle-label">predicted vehicles</div>
        <div class="congestion-bar-bg">
            <div class="congestion-bar-fill {bar_class}" style="width: {bar_width}%"></div>
        </div>
        <div class="status-badge {badge_class}">{badge_text}</div>
    </div>
    '''


# ────────────────────────────────────────────────
# SIDEBAR
# ────────────────────────────────────────────────

with st.sidebar:
    st.header("🚦 Controls")
    view_mode = st.radio("Select View", ("Traffic Signals", "Congestion Heatmap"))
    st.markdown("---")
    st.markdown("**System Configuration**")
    st.markdown("Model: `LightGBM Regressor`")
    st.markdown("Policy: `Argmax (greedy)`")
    st.markdown("Lanes: `4 (L1 – L4)`")
    st.markdown("Cycle: `2s simulation`")
    st.markdown("---")
    st.caption("Signal decisions are driven by the ML controller. "
               "Run `controller.py` to start the simulation.")


# ────────────────────────────────────────────────
# HEADER
# ────────────────────────────────────────────────

st.title("🚦 Adaptive Traffic Control System")
st.markdown(
    '<p class="header-subtitle">'
    'Real-time ML-driven signal optimization · LightGBM + YOLOv8'
    '</p>',
    unsafe_allow_html=True
)
st.markdown("---")


# ────────────────────────────────────────────────
# TRAFFIC SIGNALS VIEW
# ────────────────────────────────────────────────

if view_mode == "Traffic Signals":
    traffic_data = read_traffic_data()

    if traffic_data:
        signals = traffic_data.get("signals", {})
        predictions = traffic_data.get("predictions", {})
        timestamp = traffic_data.get("timestamp", "—")
        green_lane = traffic_data.get("green_lane", "—")

        # Timestamp display
        st.markdown(
            f'<div class="timestamp-display">'
            f'📍 Cycle Timestamp: <strong>{timestamp}</strong>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown("")

        # Lane cards — 4 columns
        lanes = ["L1", "L2", "L3", "L4"]
        max_count = max(predictions.values()) if predictions else 1

        cols = st.columns(4)
        for i, lane in enumerate(lanes):
            with cols[i]:
                is_green = signals.get(lane, False)
                predicted = predictions.get(lane, 0)
                st.markdown(
                    render_lane_card(lane, is_green, predicted, max_count),
                    unsafe_allow_html=True
                )

        # Summary metrics
        st.markdown("---")

        m1, m2, m3 = st.columns(3)
        total_vehicles = sum(predictions.values()) if predictions else 0
        m1.metric("Total Predicted Vehicles", f"{total_vehicles:.0f}")
        m2.metric("Active Green Lane", green_lane if green_lane else "—")

        if predictions:
            delta = max(predictions.values()) - min(predictions.values())
            m3.metric("Congestion Delta", f"{delta:.0f} vehicles",
                      help="Difference between most and least congested lanes")
        else:
            m3.metric("Congestion Delta", "—")

    else:
        st.warning(
            "⚠️ No signal data available. Run the controller to start simulation."
        )
        st.code("cd model\npython controller.py", language="bash")

    # Auto-refresh to pick up new controller decisions
    time.sleep(2)
    st.rerun()


# ────────────────────────────────────────────────
# CONGESTION HEATMAP VIEW
# ────────────────────────────────────────────────

elif view_mode == "Congestion Heatmap":
    m = folium.Map(
        location=[20.2961, 85.8245],
        zoom_start=13,
        tiles="OpenStreetMap"
    )

    locations = {
        "KIIT University": [20.2961, 85.8245],
        "Bhubaneswar Railway Station": [20.2686, 85.8436],
        "Nandankanan Zoo": [20.3965, 85.8175],
    }

    for name, coords in locations.items():
        folium.Marker(coords, popup=name, tooltip=name).add_to(m)

    fg = folium.FeatureGroup(name="Searchable Locations").add_to(m)
    for name, coords in locations.items():
        folium.Marker(coords, popup=name, tooltip=name).add_to(fg)

    Search(
        layer=fg,
        search_label="name",
        placeholder="Search for a place...",
        collapsed=False
    ).add_to(m)

    st.header("Traffic Congestion Heatmap")
    st.write(
        "Regional traffic congestion overlaid on the Bhubaneswar road network."
    )
    folium_static(m)
