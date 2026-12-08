from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="India GDP Estimator",
    page_icon="📈",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "economyr.pkl"
DATA_PATH = PROJECT_DIR / "india_macro_worldbank.csv"


@st.cache_data
def load_history():
    history = pd.read_csv(DATA_PATH)
    required_columns = {"year", "gdp_usd"}
    if not required_columns.issubset(history.columns):
        missing_columns = ", ".join(sorted(required_columns - set(history.columns)))
        raise ValueError(f"The dataset is missing required columns: {missing_columns}")
    return history.dropna(subset=["year", "gdp_usd"]).sort_values("year")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f7f9fc 0%, #edf3fa 100%);
    }
    .block-container {
        max-width: 1100px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5eaf1;
        padding: 1.1rem 1.3rem;
        border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not DATA_PATH.is_file():
    st.error(f"Could not find the historical dataset: {DATA_PATH.name}")
    st.stop()
if not MODEL_PATH.is_file():
    st.error(f"Could not find the trained model: {MODEL_PATH.name}")
    st.stop()

try:
    history = load_history()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not load the historical dataset: {error}")
    st.stop()

if history.empty:
    st.error("The historical dataset contains no usable year and GDP values.")
    st.stop()

try:
    model = load_model()
except (OSError, ValueError, EOFError) as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()

first_year = int(history["year"].min())
last_year = int(history["year"].max())
latest_gdp = float(
    history.loc[history["year"] == last_year, "gdp_usd"].iloc[-1]
)

with st.sidebar:
    st.header("About this estimator")
    st.write(
        "A trained linear regression model estimates India's GDP from the "
        "selected calendar year."
    )
    st.caption(
        f"Historical data: {first_year}–{last_year} · "
        "Source: World Bank dataset included with this project"
    )
    st.info(
        "This is a simple year-only trend model. Estimates—especially for "
        "future years—are projections, not official forecasts."
    )

st.title("India GDP Estimator")
st.write("Explore historical GDP and estimate a value for a selected year.")

with st.form("gdp_estimate_form"):
    selected_year = st.number_input(
        "Year to estimate",
        min_value=first_year,
        max_value=2100,
        value=min(last_year + 1, 2100),
        step=1,
        help="Choose a historical year or a future year to estimate.",
    )
    submitted = st.form_submit_button("Estimate GDP", type="primary")

if submitted:
    prediction = float(
        model.predict(pd.DataFrame({"year": [int(selected_year)]})).item()
    )
    prediction_trillions = prediction / 1_000_000_000_000
    st.subheader(f"GDP estimate for {int(selected_year)}")
    metric_col, context_col = st.columns(2)
    metric_col.metric("Estimated GDP", f"${prediction_trillions:,.2f}T")
    metric_col.caption(f"Full estimate: ${prediction:,.0f} USD")
    context_col.metric(f"Latest observed GDP ({last_year})", f"${latest_gdp / 1e12:,.2f}T")
    context_col.caption(f"Observed value: ${latest_gdp:,.0f} USD")

st.divider()
st.subheader("Historical GDP")
st.caption("GDP in current US dollars, from the project dataset.")
chart_data = history.set_index("year")[["gdp_usd"]].rename(
    columns={"gdp_usd": "Historical GDP (USD)"}
)
st.line_chart(chart_data, y="Historical GDP (USD)", width="stretch")
