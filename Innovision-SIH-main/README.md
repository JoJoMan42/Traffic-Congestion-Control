# 🚦 Adaptive Traffic Congestion Control System

An intelligent, end-to-end traffic management and adaptive signal control system combining **edge computer vision** (YOLOv8 + ByteTrack) for real-time vehicle perception with **machine learning** (LightGBM) for predictive congestion forecasting and automated signal scheduling.

Developed as a prototype for **Smart India Hackathon (SIH)** and designed for real-world intelligent transportation system (ITS) deployment.

---

## 📌 Key Highlights & Results

- **Perception Layer**: YOLOv8 vehicle detection and ByteTrack multi-class persistent tracking across 5 vehicle classes (`bicycle`, `car`, `motorcycle`, `bus`, `truck`) with tripwire counting.
- **Predictive Engine**: LightGBM Regressor trained on **48,112 time-series records** across 4 junction streams.
- **Feature Engineering**: Per-junction lag features (`t-1h`, `t-2h`), 3-hour rolling averages, and temporal cyclics (`day_of_week`, `hour_of_day`, `is_weekend`).
- **Performance Benchmark**: Achieved **MAE of 1.37 vehicles** (RMSE: **2.88 vehicles**), an improvement over the 2.82 baseline through per-junction grouped time-series feature engineering.
- **Signal Policy**: Congestion-aware **Argmax dynamic policy** that dynamically allocates green light priority based on forecasted queue volumes.
- **Real-Time Monitoring**: Dark-themed glassmorphism **Streamlit dashboard** synchronized with the signal controller alongside a **Folium regional heatmap** for geospatial traffic density tracking.

---

## 🏛 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                 1. Edge Perception Layer                    │
│                   (object_detection/)                       │
│                                                             │
│   YOLOv8n + ByteTrack + OpenCV                              │
│   • Multi-class vehicle detection                           │
│   • Persistent trajectory ID tracking                       │
│   • Virtual tripwire line crossing logic                    │
│   • Structured exports: vehicle_counts.json & data.csv      │
└──────────────────────────────┬──────────────────────────────┘
                               │  vehicle counts & flow rates
                               ▼
┌─────────────────────────────────────────────────────────────┐
│             2. Prediction & Control Layer                   │
│                       (model/)                              │
│                                                             │
│   LightGBM Regressor + Adaptive Controller                  │
│   • 48,112 historical time-series traffic records           │
│   • Per-junction lag & temporal feature pipeline            │
│   • Real-time multi-lane congestion forecasting             │
│   • Argmax green-phase prioritization scheduler             │
│   • Dynamic state output: website/traffic_data.txt          │
└──────────────────────────────┬──────────────────────────────┘
                               │  signal decisions & predictions (JSON)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 3. Monitoring Dashboard                     │
│                       (website/)                            │
│                                                             │
│   Streamlit + Folium Geospatial Suite                       │
│   • Real-time animated traffic light states                 │
│   • Per-lane predicted vehicle density gauges               │
│   • Live junction timestamp & controller status             │
│   • Regional Odisha district traffic density heatmap        │
└─────────────────────────────────────────────────────────────┘
```

---

## 📂 Repository Structure

```
Traffic-Congestion-Control/
├── object_detection/
│   ├── main.py                 # YOLOv8 vehicle detection, tracking & tripwire counting
│   ├── kiit2.mp4               # Sample traffic camera footage for testing
│   └── requirments.txt         # Vision stack dependencies (ultralytics, opencv, etc.)
├── model/
│   ├── train_model.py          # Production LightGBM model training pipeline
│   ├── controller.py           # Real-time adaptive signal controller & simulator
│   ├── traffic.csv             # Historical traffic dataset (48,112 records)
│   ├── traffic_model.pkl       # Serialized LightGBM regression model
│   ├── X_test_data.csv         # Exported test features for controller simulation
│   └── trafficModel.ipynb      # Exploratory data analysis & prototyping notebook
├── website/
│   ├── web.py                  # Main real-time Streamlit traffic signal dashboard
│   ├── heatmap.py              # Geospatial regional traffic heatmap interface
│   ├── traffic_data.txt        # Inter-process JSON bridge (controller → dashboard)
│   ├── heatmap_data_inspired_odisha.csv # Geospatial traffic dataset
│   └── requirments.txt         # Dashboard dependencies (streamlit, folium, etc.)
└── README.md                   # System documentation
```

---

## 🔍 Detailed Component Overview

### 1. Edge Perception (`object_detection/main.py`)
- Processes raw traffic video feeds frame-by-frame.
- Uses `yolov8n.pt` with class filtering (COCO IDs: 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck).
- Employs a virtual tripwire boundary (`line_y = 310`) to count unique vehicle trajectories using persistent track IDs to prevent double counting.
- Outputs structured summaries: `vehicle_counts.json` and `data.csv`.

### 2. Machine Learning & Signal Controller (`model/`)

#### Feature Engineering Pipeline
To forecast vehicle volume per junction accurately, time-series features are grouped strictly by junction to avoid temporal data leakage:

| Feature Name | Type | Description |
|---|---|---|
| `day_of_week` | Temporal | Day index (Monday = 0 to Sunday = 6) |
| `hour_of_day` | Temporal | Hour of day (0 to 23) capturing diurnal rush hours |
| `is_weekend` | Temporal | Binary flag (1 for Saturday/Sunday, 0 for weekdays) |
| `vehicles_1_hour_ago` | Lag Feature | Vehicle count from preceding hour ($t-1$) per junction |
| `vehicles_2_hours_ago` | Lag Feature | Vehicle count from 2 hours prior ($t-2$) per junction |
| `vehicles_rolling_mean_3h` | Rolling Mean | 3-hour moving average vehicle density per junction |

#### Model Benchmark

| Metric | Baseline (Global Lags) | Optimized Pipeline (Per-Junction Lags) |
|---|---|---|
| **Mean Absolute Error (MAE)** | 2.82 vehicles | **1.37 vehicles** |
| **Root Mean Squared Error (RMSE)** | 4.43 vehicles | **2.88 vehicles** |
| **Feature Importance Rank 1** | — | `vehicles_rolling_mean_3h` |

#### Adaptive Controller (`controller.py`)
- Reads test time-series data and runs batch inference across all lanes ($L_1, L_2, L_3, L_4$).
- Executes an **Argmax decision rule**:
  $$\text{Green Lane} = \arg\max_{i \in \{1, 2, 3, 4\}} \hat{y}_i$$
- Periodically serializes atomic state updates to `website/traffic_data.txt` in JSON format:
  ```json
  {
    "timestamp": "2017-05-12 14:00:00",
    "predictions": { "L1": 89.7, "L2": 29.4, "L3": 16.1, "L4": 9.7 },
    "signals": { "L1": true, "L2": false, "L3": false, "L4": false },
    "green_lane": "L1"
  }
  ```

### 3. Monitoring Dashboard (`website/`)
- **`web.py`**: Modern dark-theme glassmorphism dashboard built with Streamlit. Reads the live JSON state from `traffic_data.txt` and renders glowing active green/red signal lights, per-lane congestion progress indicators, and system metrics.
- **`heatmap.py`**: Folium-powered interactive map visualizing spatial traffic density and regional congestion patterns across Odisha districts.

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.10+
- Recommended: Virtual Environment (`venv` or `conda`)

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/JoJoMan42/Traffic-Congestion-Control.git
cd Traffic-Congestion-Control/Innovision-SIH-main

# Create and activate virtual environment
python -m venv venv

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Linux / macOS:
# source venv/bin/activate

# Install core dependencies
pip install pandas numpy lightgbm scikit-learn streamlit folium streamlit-folium ultralytics opencv-python
```

### 2. Train the Traffic Prediction Model

```bash
cd model
python train_model.py
```
*Outputs `traffic_model.pkl` and `X_test_data.csv`.*

### 3. Launch the Complete System

Open two terminal windows:

**Terminal 1 — Run the Adaptive Signal Controller:**
```bash
cd model
python controller.py
```

**Terminal 2 — Run the Streamlit Dashboard:**
```bash
cd website
streamlit run web.py
```

*Optional: To view the regional geospatial heatmap:*
```bash
cd website
streamlit run heatmap.py
```

### 4. Run Edge Object Detection on Video Footage

```bash
cd object_detection
python main.py
```
*Processes `kiit2.mp4` and exports vehicle counts.*

---

## 🛠 Tech Stack

| Category | Technology |
|---|---|
| **Computer Vision** | YOLOv8 (Ultralytics), OpenCV |
| **Object Tracking** | ByteTrack |
| **Machine Learning** | LightGBM, Scikit-Learn |
| **Data Processing** | Pandas, NumPy |
| **Web Dashboard** | Streamlit, CSS3 (Glassmorphism) |
| **Geospatial Visualization** | Folium, Leaflet.js |
| **Language & Environment** | Python 3.10+, PowerShell / Bash |

---

## 📄 License
This project was developed for the Smart India Hackathon (SIH) prototype demonstration. Free to use for research and educational purposes.