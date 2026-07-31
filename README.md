# Soccermatics Course - Streamlit Walkthrough

This repository contains an interactive web application built with Streamlit to serve as a companion for the [Soccermatics course](https://soccermatics.github.io/). The application provides a structured, hands-on learning experience for football analytics, covering everything from data handling to statistical modeling and visualization.

The course content is based on the work of David Sumpter and other leading researchers in football analytics.

## ✨ Features

*   **Structured Course Content**: The application is organized into clear, sequential modules that guide you through the core concepts of football analytics.
*   **Data Handling Guides**: Detailed instructions on how to load, parse, and work with major open football data sources, including **StatsBomb** (via `mplsoccer` and `statsbombpy`) and **Wyscout**.
*   **Practical Code Examples**: Real-world Python code for plotting passes, analyzing shots, and performing statistical tests.
*   **Interactive Tools**: Engage with concepts directly through interactive widgets:
    *   **Poisson Goal Simulator**: Simulate goal distributions for a set of matches.
    *   **Match Odds Calculator**: Calculate win/draw/loss probabilities based on Expected Goals (xG).
*   **Modern Tech Stack**: Built with Python, Streamlit, Pandas, and Matplotlib.

## 🚀 Getting Started

To run the application locally, follow these steps:

### 1. Prerequisites

Make sure you have Python 3.8+ installed on your system.

### 2. Clone the Repository

```bash
git clone https://github.com/your-username/soccermatics-walkthrough.git
cd soccermatics-walkthrough
```

### 3. Install Dependencies

The application relies on several Python libraries. You can install them using pip:

```bash
pip install streamlit pandas numpy matplotlib mplsoccer statsmodels
```

### 4. Run the Application

Once the dependencies are installed, you can launch the Streamlit app with a single command:

```bash
streamlit run app.py
```

Your web browser will open with the application running locally at `http://localhost:8501`.

## 📂 Project Structure

The project is organized to be easily extensible:

*   `app.py`: The main entry point for the Streamlit application. It defines the multi-page navigation structure.
*   `pages/`: This directory contains all the individual pages (modules) of the course. Each `.py` file corresponds to a page in the sidebar navigation.
*   `data/`: (Optional) A directory where you can store local data files, such as the Wyscout JSON dataset.