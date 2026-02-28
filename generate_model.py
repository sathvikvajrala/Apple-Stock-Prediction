import yfinance as yf
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Fetch AAPL data
ticker = yf.Ticker("AAPL")
data = ticker.history(period="5y")['Close'].values.reshape(-1, 1)

# Scale
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# Sequences (adjust lookback if app expects different)
lookback = 60
X, y = [], []
for i in range(lookback, len(scaled_data)):
    X.append(scaled_data[i-lookback:i, 0])
    y.append(scaled_data[i, 0])
X, y = np.array(X), np.array(y)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Split
split = int(0.8 * len(X))
X_train, y_train = X[:split], y[:split]

# LSTM model (standard for stock apps)
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(lookback, 1)),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

# Train briefly
model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)

# Save
model.save('lstm_model.keras')
joblib.dump(scaler, 'lstm_scaler.pkl')  
print("Saved: lstm_model.keras and lstm_scaler.pkl")
