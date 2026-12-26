# Soccermatics Course - Streamlit Walkthrough

This repository contains an interactive web application built with Streamlit. It serves as an unofficial, hands-on companion to the excellent [Soccermatics course](https://soccermatics.github.io/) led by David Sumpter. The goal of this app is to provide a structured learning experience for football analytics, covering everything from data handling to statistical modelling and visualisation.

The course content is based on the work of David Sumpter and other leading researchers in football analytics.

## ✨ Features

*   **Structured Course Content**: The application is organized into clear, sequential modules that guide you through the core concepts of football analytics.
*   **Data Handling Guides**: Detailed instructions on how to load, parse, and work with major open football data sources, including **StatsBomb** (via `mplsoccer` and `statsbombpy`) and **Wyscout**.
*   **Practical Code Examples**: Real-world Python code for plotting passes, analysing shots, and performing statistical tests.
*   **Interactive Tools**: Engage with concepts directly through interactive widgets:
    *   **Poisson Goal Simulator**: Simulate goal distributions for a set of matches.
    *   **Match Odds Calculator**: Calculate win/draw/loss probabilities based on Expected Goals (xG).
*   **Modern Tech Stack**: Built with Python, Streamlit, Pandas, and Matplotlib.

## 🚀 Getting Started

To run the application locally, follow these steps:

### 1. Prerequisites

Make sure you have Python 3.13+ installed on your system. [uv](https://docs.astral.sh/uv/) is recommended but not required.

### 2. Clone the Repository

```bash
git clone https://github.com/your-username/soccermatics-walkthrough.git
cd soccermatics-walkthrough
```

### 3. Install Dependencies

With uv (uses the committed `uv.lock` for reproducible installs):

```bash
uv sync
```

Or with pip:

```bash
pip install streamlit pandas numpy matplotlib altair mplsoccer statsmodels scipy scikit-learn xgboost shap
```

> **Note:** The app reads StatsBomb data live through `mplsoccer.Sbopen()` — no API key needed. The official
> [`statsbombpy`](https://github.com/hudl/statsbombpy) package is a useful alternative for streaming the same
> open data (`pip install statsbombpy`), but is not required by the app itself.

### 4. Add the Wyscout dataset (required for most pages)

Many pages analyse the 2017/18 Wyscout event data locally. Download the
[Soccer match event dataset](https://figshare.com/collections/Soccer_match_event_dataset/4415000/2) and extract it
into `data/Wyscout/` so the folder contains, at minimum:

```
data/Wyscout/
├── events_England.json      # raw events (large, ~180 MB)
├── events_England.parquet   # optional: derived, much faster to load
├── matches_England.json
├── players.json
├── teams.json
└── ...                      # other competitions (Spain, Italy, Germany, France, World Cup, ...)
```

Pages that need this data degrade gracefully — they show a notice instead of crashing — but the xG/xT models,
scouting pages, and interactive tools need `events_England.parquet` (or the JSON) plus `players.json` and
`matches_England.json`.

To regenerate the parquet from the raw JSON:

```python
import pandas as pd
df = pd.read_json("data/Wyscout/events_England.json")
df.to_parquet("data/Wyscout/events_England.parquet", index=False)
```

### 5. Run the Application

```bash
streamlit run app.py
# or: uv run streamlit run app.py
```

Your web browser will open with the application running locally at `http://localhost:8501`.

> **Note:** If port `8501` is already in use (for example, another Streamlit app is running), start this one on a different port:
>
> ```bash
> streamlit run app.py --server.port 8502
> ```

## 📂 Project Structure

The project is organized to be easily extensible:

*   `app.py`: The main entry point for the Streamlit application. It defines the multi-page navigation structure.
*   `pages/`: This directory contains all the individual pages (modules) of the course. Each `.py` file corresponds to a page in the sidebar navigation.
*   `data/`: Gitignored directory for local data files — the Wyscout dataset described above.