"""Download and prepare the Our World in Data CO2 dataset.

The raw OWID CSV is downloaded only when the cleaned local file is missing.
"""

from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATA_FILE = DATA_DIR / "climate_data.csv"
OWID_CSV_URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"

REQUIRED_COLUMNS = [
    "country",
    "year",
    "co2",
    "gdp",
    "population",
    "primary_energy_consumption",
]


def load_climate_data() -> pd.DataFrame:
    """Return cleaned country/year data, downloading the OWID source if needed."""
    if DATA_FILE.exists():
        try:
            cached = pd.read_csv(DATA_FILE)
            expected = {"Country", "Year", "CO2", "GDP", "Population", "Energy"}
            if expected.issubset(cached.columns) and not cached.empty:
                return cached
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            pass

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(
        OWID_CSV_URL,
        usecols=lambda column: column in REQUIRED_COLUMNS,
        low_memory=False,
    )

    missing = set(REQUIRED_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(
            "The OWID source is missing expected columns: " + ", ".join(sorted(missing))
        )

    cleaned = raw.rename(
        columns={
            "country": "Country",
            "year": "Year",
            "co2": "CO2",
            "gdp": "GDP",
            "population": "Population",
            "primary_energy_consumption": "Energy",
        }
    )
    cleaned["Year"] = pd.to_numeric(cleaned["Year"], errors="coerce")
    for column in ["CO2", "GDP", "Population", "Energy"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.loc[cleaned["Year"] >= 1990].copy()
    cleaned = cleaned.dropna(
        subset=["Country", "Year", "CO2", "GDP", "Population", "Energy"]
    )
    cleaned["Year"] = cleaned["Year"].astype(int)
    cleaned = cleaned.sort_values(["Country", "Year"])
    cleaned = cleaned.drop_duplicates(subset=["Country", "Year"], keep="last")
    cleaned = cleaned[
        ["Country", "Year", "CO2", "GDP", "Population", "Energy"]
    ].reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No complete country-year records were found in the OWID data.")

    cleaned.to_csv(DATA_FILE, index=False)
    return cleaned
