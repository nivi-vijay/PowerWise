
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PowerWise | Energy Analytics",
    page_icon="⚡",
    layout="wide"
)


def load_css():
    with open("style.css", "r", encoding="utf-8") as f:
        css = f.read()

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


load_css()


# ==========================================
# 2. LOAD DATA AND MODELS
# ==========================================

@st.cache_data
def load_data():

    power = pd.read_csv(
        "data/processed/academic_hourly.csv"
    )

    power["timestamp"] = pd.to_datetime(
        power["timestamp"]
    )

    power = power.set_index("timestamp").sort_index()

    predictions = pd.read_csv(
        "outputs/test_predictions.csv",
        index_col=0,
        parse_dates=True
    )

    anomalies = pd.read_csv(
        "outputs/anomaly_results.csv",
        index_col=0,
        parse_dates=True
    )

    metrics = pd.read_csv(
        "outputs/model_metrics.csv",
        index_col=0
    )

    importance = pd.read_csv(
        "outputs/feature_importance.csv"
    )

    return power, predictions, anomalies, metrics, importance


@st.cache_resource
def load_models():

    # Load compressed Random Forest model
    forecast_model = joblib.load(
        "models/power_model_compressed.pkl"
    )

    # Load Isolation Forest model
    anomaly_model = joblib.load(
        "models/anomaly_model.pkl"
    )

    return forecast_model, anomaly_model


try:

    power, predictions, anomalies, metrics, importance = load_data()

    forecast_model, anomaly_model = load_models()

except Exception as error:

    st.error(f"Could not load project files: {error}")
    st.stop()


# ==========================================
# 3. SIDEBAR - CHERRY VELVET DESIGN
# ==========================================

with st.sidebar:

    # PowerWise branding
    st.markdown("""
        <div class="brand-area">
            <div class="brand-icon">⚡</div>
            <div class="brand-name">PowerWise</div>
            <div class="brand-caption">
                Smart Energy Analytics
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Navigation heading
    st.markdown(
        '<div class="nav-label">NAVIGATION</div>',
        unsafe_allow_html=True
    )

    # Navigation menu
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Forecast",
            "Anomaly Detection",
            "Model Performance"
        ],
        label_visibility="collapsed"
    )

    # Sidebar footer
    st.markdown("""
        <div class="sidebar-footer">
            <span class="footer-icon">🌿</span>
            <div>
                <strong>Smarter Energy.</strong><br>
                Greener Tomorrow.
            </div>
        </div>
    """, unsafe_allow_html=True)


# ==========================================
# 4. COMMON INFORMATION
# ==========================================

valid_power = power["power_kw"].dropna()

latest_power = valid_power.iloc[-1]

latest_time = valid_power.index[-1]

average_power = valid_power.mean()

maximum_power = valid_power.max()


# ==========================================
# 5. NEXT-HOUR FORECAST
# ==========================================

def create_next_hour_features(power_series):

    next_time = power_series.index[-1] + pd.Timedelta(hours=1)

    extended = pd.concat([
        power_series,
        pd.Series(
            [np.nan],
            index=[next_time]
        )
    ])

    features = pd.DataFrame(index=extended.index)

    features["lag_1"] = extended.shift(1)

    features["lag_24"] = extended.shift(24)

    features["lag_168"] = extended.shift(168)

    features["rolling_mean_24"] = (
        extended.shift(1)
        .rolling(24, min_periods=18)
        .mean()
    )

    features["rolling_mean_168"] = (
        extended.shift(1)
        .rolling(168, min_periods=126)
        .mean()
    )

    features["hour"] = extended.index.hour

    features["day_of_week"] = (
        extended.index.day_of_week
    )

    features["is_weekend"] = (
        extended.index.day_of_week >= 5
    ).astype(int)

    features["month"] = extended.index.month

    next_features = features.loc[[next_time]]

    if next_features.isna().any().any():

        raise ValueError(
            "Not enough recent historical data for forecasting."
        )

    return next_features


try:

    next_features = create_next_hour_features(
        power["power_kw"]
    )

    next_forecast = forecast_model.predict(
        next_features
    )[0]

    next_forecast_time = next_features.index[0]

except Exception as error:

    next_forecast = None

    st.warning(f"Next-hour forecast unavailable: {error}")


# ==========================================
# 6. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title("⚡ PowerWise")

    st.caption(
        "AI-powered electricity forecasting and anomaly detection"
    )

    st.header("Energy Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Average Power",
        f"{average_power:.2f} kW"
    )

    col2.metric(
        "Latest Power",
        f"{latest_power:.2f} kW"
    )

    col3.metric(
        "Maximum Power",
        f"{maximum_power:.2f} kW"
    )

    col4.metric(
        "Detected Anomalies",
        f"{int(anomalies['is_anomaly'].sum()):,}"
    )

    st.divider()

    st.subheader("Next-Hour Electricity Forecast")

    if next_forecast is not None:

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Power",
            f"{next_forecast:.2f} kW"
        )

        col2.metric(
            "Forecast Time",
            next_forecast_time.strftime("%d %b %Y, %I:%M %p")
        )

    st.divider()

    st.subheader("Historical Electricity Consumption")

    fig = px.line(
        power,
        x=power.index,
        y="power_kw",
        title="Academic Building Power Consumption"
    )

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Power (kW)"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 7. FORECAST PAGE
# ==========================================

elif page == "Forecast":

    st.header("Electricity Forecasting")

    st.write(
        "Compare actual electricity demand "
        "with Random Forest predictions."
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Random Forest MAE",
        f"{metrics.loc['MAE', 'Random Forest']:.3f} kW"
    )

    col2.metric(
        "Random Forest R²",
        f"{metrics.loc['R2', 'Random Forest']:.4f}"
    )

    # Show recent test predictions
    recent = predictions.tail(168)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["actual_power_kw"],
            name="Actual Power",
            mode="lines"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent["predicted_power_kw"],
            name="Predicted Power",
            mode="lines"
        )
    )

    fig.update_layout(
        title="Actual vs Predicted Power - Last 168 Test Hours",
        xaxis_title="Date",
        yaxis_title="Power (kW)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Next-Hour Forecast")

    if next_forecast is not None:

        st.success(
            f"Predicted electricity demand: {next_forecast:.2f} kW"
        )

        st.write(
            "Forecast time:",
            next_forecast_time
        )


# ==========================================
# 8. ANOMALY DETECTION PAGE
# ==========================================

elif page == "Anomaly Detection":

    st.header("Unusual Consumption Detection")

    anomaly_data = anomalies.copy()

    anomaly_data.index = pd.to_datetime(
        anomaly_data.index
    )

    anomaly_data["is_anomaly"] = (
        anomaly_data["is_anomaly"].astype(bool)
    )

    anomaly_count = int(
        anomaly_data["is_anomaly"].sum()
    )

    normal_count = len(anomaly_data) - anomaly_count

    col1, col2 = st.columns(2)

    col1.metric(
        "Normal Observations",
        f"{normal_count:,}"
    )

    col2.metric(
        "Flagged Observations",
        f"{anomaly_count:,}"
    )

    st.info(
        "Flagged observations are unusual patterns "
        "identified by Isolation Forest. They are not "
        "confirmed electrical faults."
    )

    # Show power readings and flagged points
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=anomaly_data.index,
            y=anomaly_data["power_kw"],
            name="Power Consumption",
            mode="lines",
            line=dict(width=1)
        )
    )

    flagged = anomaly_data[
        anomaly_data["is_anomaly"]
    ]

    fig.add_trace(
        go.Scatter(
            x=flagged.index,
            y=flagged["power_kw"],
            name="Unusual Consumption",
            mode="markers",
            marker=dict(
                color="red",
                size=6
            )
        )
    )

    fig.update_layout(
        title="Electricity Consumption and Unusual Observations",
        xaxis_title="Date",
        yaxis_title="Power (kW)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Most Unusual Observations")

    unusual = anomaly_data[
        anomaly_data["is_anomaly"]
    ].sort_values("anomaly_score")

    st.dataframe(
        unusual.head(30),
        use_container_width=True
    )


# ==========================================
# 9. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.subheader("Forecasting Model Comparison")

    st.dataframe(
        metrics,
        use_container_width=True
    )

    st.subheader("Feature Importance")

    fig = px.bar(
        importance.sort_values(
            "importance",
            ascending=True
        ),
        x="importance",
        y="feature",
        orientation="h",
        title="Random Forest Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Information")

    st.write(
        "**Forecasting:** Random Forest Regressor"
    )

    st.write(
        "**Anomaly Detection:** Isolation Forest"
    )

    st.write(
        "**Forecast Evaluation:** MAE, RMSE and R²"
    )

    st.write(
        "**Train/Test Split:** Chronological 80/20"
    )


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.caption(
    "PowerWise | Indian Building Energy Analytics | "
    "Machine Learning Project"
)
