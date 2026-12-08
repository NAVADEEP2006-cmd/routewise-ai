# RouteWise AI – Intelligent Urban Commute Recommendation Assistant

**RouteWise AI** is a portable Python + Streamlit application that helps Bengaluru commuters compare five transportation modes (**Namma Metro**, **Bike**, **Car**, **Cab**, and **BMTC Bus**) across cost, duration, stress, budget, and weather conditions, paired with a context-injected **Groq AI** (`openai/gpt-oss-20b`) assistant and a deterministic **rule-based fallback engine**.

---

## 1. Project Overview

RouteWise AI is organized into five clean sections:
- **A. Overview Dashboard:** Summary cards (Best Recommended, Cheapest, Fastest, Weather, Recent & AI Status), Quick-Start Demonstration Mode, and Favourite Routes.
- **B. Journey Planner:** Origin, destination, travel date, arrival time, budget, preference, weather selector, departure schedule timeline, weather transparency card, and recent journeys.
- **C. Route Comparison:** Five-mode cards with tie-aware badges (*Best Overall*, *Cheapest*, *Fastest*, *Least Stress*, *Rain Safe*), comparison table, and interactive Plotly charts.
- **D. Smart What-If Simulator:** Real-time recalculation of rankings and score deltas when varying budget, preference, or weather.
- **E. AI Commute Assistant:** Multi-turn conversational assistant powered by Groq (`openai/gpt-oss-20b`) with suggested question chips, timestamps, and automatic rule-based fallback.

---

## 2. Requirements

- **Python:** Python 3.10 or newer (tested on Python 3.15)
- **Operating System:** Windows, macOS, or Linux

---

## 3. Installation & Setup (Portable Windows Guide)

### Step 1: Open a terminal inside the project folder
```powershell
cd RouteWise-AI
```

### Step 2: Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or invoke `.\.venv\Scripts\python.exe` directly.)*

### Step 3: Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Configure API keys (Optional)
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Open `.env` and fill in your free-tier keys if desired:
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.8-flash
OPENWEATHER_API_KEY=your_openweathermap_api_key_here
```
> **Note:** RouteWise AI works completely offline without API keys using its built-in rule-based fallback assistant and manual/fallback weather mode.

---

## 4. Running the Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Open the local URL displayed in the terminal (typically `http://localhost:8501`).

---

## 5. Running the Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 6. Demonstration Mode

From **A. Overview Dashboard**, click any of the four preconfigured sample journeys (*BMSCE → Whitefield*, *BMSCE → Majestic*, *BMSCE → Manyata Tech Park*, *HSR Layout → Manyata Tech Park*) and expand the **Guided Presentation Walkthrough** to step through inputs, 5-mode comparisons, what-if simulations, weather impact, and AI follow-ups without needing any API keys.

---

## 7. Live API vs. Sample Data Transparency

- **Illustrative Route Estimates:** Fares, travel times, and stress scores in `data/sample_routes.json` (and the distance-based fallback in `route_engine.py`) are **illustrative academic estimates**, not live GPS traffic or real-time cab surge pricing.
- **Departure Timing:** Calculated arithmetically from estimated duration and user buffer, not live traffic forecasting.
- **Weather & Flood Data:** When `OPENWEATHER_API_KEY` is configured, live temperature and precipitation are fetched from OpenWeatherMap (cached for 5 minutes). Otherwise, manual presets or a dry fallback are used. OpenWeatherMap is never presented as a verified local flood-warning service.
- **AI Grounding:** Groq AI receives only the Python-computed numbers in its system prompt and falls back automatically to the local rule-based engine on missing keys, timeouts, or rate limits.

---

## 8. Troubleshooting

- **Execution Policy Error on `Activate.ps1`:** Run `.\.venv\Scripts\streamlit.exe run app.py` directly without activating, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
- **Groq shows "Fallback Mode":** Verify `.env` exists in the project root, `GROQ_API_KEY` is set without quotes/spaces, and restart Streamlit.
- **Port 8501 already in use:** Run `.\.venv\Scripts\streamlit.exe run app.py --server.port 8502`.
