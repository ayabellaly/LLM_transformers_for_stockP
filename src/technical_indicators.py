from pathlib import Path
import pandas as pd
import ta

# -----------------------------------
# Paths
# -----------------------------------
project_root = Path(__file__).resolve().parent.parent

input_file = project_root / "data" / "raw" / "AAPL.csv"
output_file = project_root / "data" / "processed" / "technical_indicators.csv"

# -----------------------------------
# Read Yahoo Finance CSV
# -----------------------------------
df = pd.read_csv(input_file, header=[0, 1])

# Keep only the first level of the MultiIndex
df.columns = df.columns.get_level_values(0)

# Rename "Price" column to "Date"
df.rename(columns={"Price": "Date"}, inplace=True)

# Remove the first row ("Date", NaN, NaN, ...)
df = df.iloc[1:].reset_index(drop=True)

# Keep required columns
df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]

# Convert types
df["Date"] = pd.to_datetime(df["Date"])

for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.dropna(inplace=True)

# -----------------------------------
# Technical Indicators
# -----------------------------------
df["SMA20"] = ta.trend.sma_indicator(df["Close"], window=20)
df["EMA20"] = ta.trend.ema_indicator(df["Close"], window=20)
df["RSI"] = ta.momentum.rsi(df["Close"], window=14)

df["MACD"] = ta.trend.macd(df["Close"])
df["MACD_SIGNAL"] = ta.trend.macd_signal(df["Close"])

df["BB_UPPER"] = ta.volatility.bollinger_hband(df["Close"])
df["BB_LOWER"] = ta.volatility.bollinger_lband(df["Close"])

df["ATR"] = ta.volatility.average_true_range(
    high=df["High"],
    low=df["Low"],
    close=df["Close"]
)

df["OBV"] = ta.volume.on_balance_volume(
    close=df["Close"],
    volume=df["Volume"]
)

df["RETURN"] = df["Close"].pct_change()
df["VOLATILITY"] = df["RETURN"].rolling(20).std()

# -----------------------------------
# Save
# -----------------------------------
output_file.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_file, index=False)

print(df.head())
print(df.dtypes)

print("\nSaved to:")
print(output_file)