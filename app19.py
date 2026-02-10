import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense #type:ignore
from tensorflow.keras.models import Sequential  # type: ignore
from sklearn.preprocessing import MinMaxScaler

st.title("Stock Market Prediction App")

# Sidebar for user input
ticker = st.sidebar.text_input("Enter Stock Ticker", "AAPL")
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2015-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("today"))

# Fetch stock data
data = yf.download(ticker, start=start_date, end=end_date)
st.subheader(f"Stock Data for {ticker}")
st.write(data.tail())

# Plot closing price
st.subheader("Closing Price Over Time")
fig, ax = plt.subplots()
ax.plot(data['Close'], label='Closing Price')
ax.legend()
st.pyplot(fig)

# Prepare data for LSTM
st.subheader("Stock Price Prediction with LSTM")

scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data['Close'].values.reshape(-1,1))

train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:(i+time_step), 0])
        y.append(dataset[i+time_step, 0])
    return np.array(X), np.array(y)

time_step = 60
X_train, y_train = create_dataset(train_data, time_step)
X_test, y_test = create_dataset(test_data, time_step)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build LSTM model
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Train model
model.fit(X_train, y_train, batch_size=32, epochs=5, verbose=0)

# Predictions
train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

train_predict = scaler.inverse_transform(train_predict)
test_predict = scaler.inverse_transform(test_predict)

# Plot predictions
st.subheader("Predicted vs Actual Stock Prices")
fig2, ax2 = plt.subplots()
ax2.plot(data['Close'].values, label="Actual Price")
ax2.plot(range(time_step, time_step+len(train_predict)), train_predict, label="Train Prediction")
ax2.plot(range(len(data)-len(test_predict), len(data)), test_predict, label="Test Prediction")
ax2.legend()
st.pyplot(fig2)