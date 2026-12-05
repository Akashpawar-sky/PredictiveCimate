from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_loader import load_climate_data

st.set_page_config(
    page_title="Predictive Climate | CO2 Forecasting",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Predictive Climate Modeling")
st.subheader("CO₂ Emissions Analysis and One-Year-Ahead Prediction")
st.caption(
    "College-level machine-learning project using historical data from "
    "Our World in Data (OWID). Educational research prototype."
)

with st.spinner("Loading verified climate data (first run may take a minute)..."):
    try:
        climate = load_climate_data()
    except Exception as exc:
        st.error("The climate dataset could not be downloaded or prepared.")
        st.write("Check your internet connection, then restart the app.")
        st.exception(exc)
        st.stop()

countries = sorted(\n    name\n    for name, group in climate.groupby("Country")\n    if len(group.dropna(subset=["CO2", "GDP", "Population", "Energy"])) >= 13\n)
default_country = countries.index("India") if "India" in countries else 0

with st.sidebar:
    st.header("Project settings")
    country = st.selectbox("Select country", countries, index=default_country)
    st.caption("The dataset is downloaded once and saved locally in data/.")

country_data = climate.loc[climate["Country"] == country].copy()
country_data = country_data.sort_values("Year").reset_index(drop=True)

FEATURES = [
    "Year",
    "Previous_CO2",
    "Previous_GDP",
    "Previous_Population",
    "Previous_Energy",
]
TARGET = "CO2"

# For year t, use year t-1 indicators to predict CO2 in year t.
for column in ["CO2", "GDP", "Population", "Energy"]:
    country_data[f"Previous_{column}"] = country_data[column].shift(1)

model_data = country_data.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

if len(model_data) < 12:
    st.error(
        f"Not enough complete annual records for {country}. "
        "Choose another country with more historical data."
    )
    st.stop()

# Keep the latest 20% of years for testing; do not randomly shuffle time-series data.
split_at = max( int(len(model_data) * 0.8), 1)
if len(model_data) - split_at < 2:
    split_at = len(model_data) - 2

train = model_data.iloc[:split_at]
test = model_data.iloc[split_at:]
X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=42, min_samples_leaf=1
    ),
}

metrics_rows = []
fitted_models = {}
test_predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    fitted_models[name] = model
    test_predictions[name] = predictions
    metrics_rows.append(
        {
            "Model": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
            "R²": r2_score(y_test, predictions),
        }
    )

metrics = pd.DataFrame(metrics_rows)

latest = country_data.dropna(subset=["CO2", "GDP", "Population", "Energy"]).iloc[-1]
forecast_year = int(latest["Year"]) + 1
forecast_input = pd.DataFrame(
    [
        {
            "Year": forecast_year,
            "Previous_CO2": latest["CO2"],
            "Previous_GDP": latest["GDP"],
            "Previous_Population": latest["Population"],
            "Previous_Energy": latest["Energy"],
        }
    ]
)

tab_dashboard, tab_models, tab_forecast, tab_data, tab_about = st.tabs(
    ["📊 Dashboard", "🤖 Model comparison", "🔮 Prediction", "📁 Dataset", "ℹ️ About"]
)

with tab_dashboard:
    st.markdown(f"### {country}: historical overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest available year", f"{int(latest['Year'])}")
    c2.metric("CO₂ emissions", f"{latest['CO2']:,.2f} Mt")
    c3.metric("Annual records", f"{len(country_data):,}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(country_data["Year"], country_data["CO2"], marker="o", linewidth=2)
    ax.set_title(f"Annual CO₂ emissions — {country}")
    ax.set_xlabel("Year")
    ax.set_ylabel("CO₂ emissions (million tonnes)")
    ax.grid(alpha=0.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(country_data["GDP"], country_data["CO2"], alpha=0.7)
        ax.set_title("GDP vs CO₂ emissions")
        ax.set_xlabel("GDP (OWID units)")
        ax.set_ylabel("CO₂ (million tonnes)")
        ax.grid(alpha=0.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(country_data["Energy"], country_data["CO2"], alpha=0.7)
        ax.set_title("Energy consumption vs CO₂")
        ax.set_xlabel("Primary energy consumption (TWh)")
        ax.set_ylabel("CO₂ (million tonnes)")
        ax.grid(alpha=0.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

with tab_models:
    st.markdown("### Test-set performance")
    st.write(
        "Models are trained on earlier years and evaluated on the latest 20% "
        "of available years. This avoids randomly mixing past and future records."
    )
    st.dataframe(
        metrics.style.format({"MAE": "{:,.3f}", "RMSE": "{:,.3f}", "R²": "{:.3f}"}),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Lower MAE/RMSE is better. R² closer to 1 is generally better; it can be "
        "negative when predictions perform worse than a simple mean baseline."
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(test["Year"], y_test, marker="o", label="Actual")
    for name, values in test_predictions.items():
        ax.plot(test["Year"], values, marker=".", label=name)
    ax.set_title("Actual vs predicted CO₂ on the test period")
    ax.set_xlabel("Year")
    ax.set_ylabel("CO₂ (million tonnes)")
    ax.legend()
    ax.grid(alpha=0.2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_forecast:
    st.markdown("### One-year-ahead CO₂ estimate")
    st.write(
        f"Using the latest available historical values for {country}, "
        f"the models estimate emissions for **{forecast_year}**."
    )
    selected_model = st.selectbox("Choose prediction model", list(fitted_models.keys()))
    predicted_co2 = float(fitted_models[selected_model].predict(forecast_input[FEATURES])[0])
    st.metric(f"Estimated CO₂ for {forecast_year}", f"{predicted_co2:,.2f} million tonnes")
    st.caption(
        "This is a one-year-ahead educational estimate based on the previous year's "
        "CO₂, GDP, population and energy values. It is not an official climate projection."
    )

    st.markdown("**Input values used (latest observed year)**")
    st.dataframe(
        pd.DataFrame(
            [
                {"Variable": "Previous year", "Value": int(latest["Year"])},
                {"Variable": "CO₂ (million tonnes)", "Value": latest["CO2"]},
                {"Variable": "GDP (OWID units)", "Value": latest["GDP"]},
                {"Variable": "Population (persons)", "Value": latest["Population"]},
                {"Variable": "Energy (TWh)", "Value": latest["Energy"]},
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

with tab_data:
    st.markdown("### Cleaned annual dataset")
    st.write(
        "The downloaded OWID dataset is filtered to country-year records with "
        "available CO₂, GDP, population and primary energy consumption."
    )
    st.dataframe(country_data, use_container_width=True, hide_index=True)
    st.download_button(
        "Download cleaned dataset",
        data=country_data.to_csv(index=False).encode("utf-8"),
        file_name=f"{country.lower().replace(' ', '_')}_climate_data.csv",
        mime="text/csv",
    )

with tab_about:
    st.markdown(
        """
        **Project:** Predictive Climate Modeling Using Artificial Intelligence: CO₂ Emissions Forecasting

        **College-level implementation**
        - Data source: Our World in Data CO₂ and Greenhouse Gas Emissions dataset.
        - Input indicators: previous-year CO₂, GDP, population and primary energy consumption.
        - Target: current-year CO₂ emissions.
        - Algorithms: Linear Regression and Random Forest Regression.
        - Evaluation: MAE, RMSE and R².
        - Interface: Streamlit.

        **Limitations:** This is an educational regression model, not a full climate
        system model. The next-year estimate assumes the most recent observed
        indicators are useful predictors. It does not model future policy, technology,
        economic shocks or emissions scenarios.
        """
    )
    st.markdown(
        "[OWID dataset and documentation](https://github.com/owid/co2-data)"
    )
