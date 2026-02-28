

import streamlit as st

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
from tensorflow.keras.models import load_model

# -----------------------
# Page Setup
# -----------------------
st.set_page_config(page_title="Apple Stock AI Forecast", layout="wide")

# -----------------------
# Custom CSS Styling
# -----------------------
st.markdown("""
<style>
.main-title {
    font-size:40px;
    font-weight:bold;
    color:#FF4B4B;
}
.section-title {
    font-size:22px;
    font-weight:bold;
    margin-top:20px;
}
.metric-box {
    background-color:#1e222b;
    padding:15px;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🍎 Apple Stock price prediction </p>', unsafe_allow_html=True)

# -----------------------
# Load Models
# -----------------------
@st.cache_resource
def load_models():
    lstm_model = load_model("lstm_model.keras", compile=False)
    scaler = joblib.load("lstm_scaler.pkl")
    return lstm_model, scaler

lstm_model, lstm_scaler = load_models()

# -----------------------
# Load Data
# -----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("P639 DATASET.csv", parse_dates=["Date"])
    df.set_index("Date", inplace=True)
    return df

df = load_data()

# -----------------------
# Sidebar Controls
# -----------------------
st.sidebar.header("⚙ Forecast Settings")


forecast_days = st.sidebar.slider(
    "Forecast Horizon (Days)",
    30, 90, 30
)

# -----------------------
# Feature Engineering
# -----------------------
def create_features(data):
    df = data.copy()

    df["MA_7"] = df["Close"].rolling(7).mean()
    df["MA_30"] = df["Close"].rolling(30).mean()
    df["Rolling_STD_30"] = df["Close"].rolling(30).std()

    for lag in [1, 3, 5, 10]:
        df[f"Close_lag_{lag}"] = df["Close"].shift(lag)

    return df

# -----------------------
# Forecast Logic
# -----------------------
future_predictions = []


data = df["Close"].values.reshape(-1,1)
data_scaled = lstm_scaler.transform(data)

window = 30
last_sequence = data_scaled[-window:]

for _ in range(forecast_days):
    X_input = last_sequence.reshape(1, window, 1)
    next_scaled = lstm_model.predict(X_input, verbose=0)
    next_price = lstm_scaler.inverse_transform(next_scaled)[0][0]

    future_predictions.append(next_price)

    next_scaled_value = next_scaled[0][0]
    last_sequence = np.append(last_sequence[1:], next_scaled_value)
    last_sequence = last_sequence.reshape(-1,1)

# -----------------------
# Forecast DataFrame
# -----------------------
future_dates = pd.date_range(
    start=df.index[-1] + pd.Timedelta(days=1),
    periods=forecast_days,
    freq="B"
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Close": future_predictions
}).set_index("Date")

# -----------------------
# Metrics Section
# -----------------------
st.markdown('<p class="section-title">📊 Key Metrics</p>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Final predicted Price",
    f"{forecast_df['Predicted Close'].iloc[-1]:.2f}"
)

col2.metric("Forecast Days", forecast_days)
col3.metric("Model Used",'LSTM')

# -----------------------
# Chart Section
# -----------------------
st.markdown('<p class="section-title">📈 Forecast Visualization</p>', unsafe_allow_html=True)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df.index,
    y=df["Close"],
    mode="lines",
    name="Historical",
    line=dict(color="cyan")
))

fig.add_trace(go.Scatter(
    x=forecast_df.index,
    y=forecast_df["Predicted Close"],
    mode="lines",
    name="Forecast",
    line=dict(color="orange")
))

fig.update_layout(
    template="plotly_dark",
    height=550
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------
# Display Forecast Table
# -----------------------
st.markdown('<p class="section-title">📋 Forecast Data</p>', unsafe_allow_html=True)

st.dataframe(
    forecast_df.style.format({"Predicted Close": "{:.2f}"}),
    use_container_width=True
)

# -----------------------
# Download Button
# -----------------------
st.download_button(
    "⬇ Download Forecast CSV",
    forecast_df.to_csv(),
    file_name="apple_forecast.csv"
)
