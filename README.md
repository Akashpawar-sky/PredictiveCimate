# Predictive Climate Modeling — CO₂ Emissions Forecasting

A beginner-friendly M.Sc. college project built with **Python, Pandas, Scikit-learn and Streamlit**.

The app downloads the real Our World in Data (OWID) CO₂ dataset the first time it runs, prepares a clean dataset, explores historical emissions, compares two regression models and demonstrates a one-year-ahead estimate.

## Features

- Country selector (India is selected by default)
- Historical CO₂ trend chart
- GDP vs CO₂ and energy vs CO₂ charts
- Linear Regression and Random Forest Regression
- Chronological train/test split (past years train; latest years test)
- MAE, RMSE and R² model evaluation
- One-year-ahead CO₂ estimate using previous-year indicators
- View and download the cleaned dataset

## Requirements

- Windows 10/11, macOS or Linux
- Python 3.10 or 3.11 recommended
- VS Code (recommended)
- Internet connection on the first run to download the OWID dataset

## Run in VS Code — beginner steps

### 1. Install Python and VS Code

Install Python from https://www.python.org/downloads/ and VS Code from https://code.visualstudio.com/.

During Python installation on Windows, tick **Add Python to PATH**.

In VS Code, install the Microsoft **Python** extension.

### 2. Clone this repository

Open VS Code, choose **Terminal → New Terminal**, then run:

```bash
git clone https://github.com/Akashpawar-sky/PredictiveCimate.git
cd PredictiveCimate
```

If you have already cloned it, open the existing `PredictiveCimate` folder in VS Code and run:

```bash
git pull
```

### 3. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install project libraries

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Start the web application

```bash
streamlit run app.py
```

The browser should open automatically. If it does not, copy the Local URL shown in the terminal (usually http://localhost:8501) into your browser.

### 6. Stop the application

Click the terminal and press **Ctrl + C**.

## Dataset and academic transparency

- Source: [Our World in Data — CO₂ and Greenhouse Gas Emissions](https://catalog.ourworldindata.org/emissions/owid_co2/)
- Raw CSV: https://catalog.ourworldindata.org/emissions/owid_co2/owid_co2.csv
- The app uses annual country data from 1990 onward and keeps records where CO₂, GDP, population and total energy supply are all available.
- Units follow the OWID dataset: CO₂ is in million tonnes; total energy supply is in TWh; GDP and population use the units supplied by OWID.
- The cleaned file is generated locally at `data/climate_data.csv` on first launch. It is not committed as a fabricated or illustrative research dataset.

**Important:** OWID data is updated periodically. Record the download date and dataset version used in your dissertation. Cite OWID as the data source.

## How prediction works

For each year *t*, the model uses the previous year's CO₂, GDP, population and energy consumption to estimate CO₂ in year *t*. The data is sorted by year and split chronologically: earlier years train the models and the latest 20% are held out for testing.

The app then uses the latest available year's values to estimate the following year. This is a simple educational one-step-ahead estimate, not an official climate projection. It assumes the latest observed indicators are useful predictors and does not include future economic, policy or technology scenarios.

## Project structure

```text
PredictiveCimate/
├── app.py                 # Streamlit user interface and model workflow
├── data_loader.py         # Downloads and cleans OWID data
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
```

The `data/` folder and cleaned CSV are created automatically on first launch.

## Common issues

**'python' is not recognized:** Reinstall Python and enable **Add Python to PATH**, then restart VS Code.

**'streamlit' is not recognized:** Activate `.venv` and run `python -m pip install -r requirements.txt` again. You can also run `python -m streamlit run app.py`.

**Dataset download fails:** Check your internet connection and retry. The raw OWID dataset is downloaded only on the first run; later runs use the local cleaned CSV.

**Wrong Python interpreter:** In VS Code press `Ctrl + Shift + P`, choose **Python: Select Interpreter**, and select the interpreter inside `.venv`.

## Academic note

This repository is a practical implementation of a simplified scope. It includes data preprocessing, exploratory visualization, two machine-learning algorithms, model evaluation and a demonstration forecast. It does not implement every advanced model listed in the research synopsis (such as XGBoost, ANN or LSTM); those can be considered future enhancements.
