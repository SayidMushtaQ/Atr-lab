'''
# Phase 2 — Build the ATR Calculation Engine 
'''


# ---------------------------------------------------------
# Imports
# ---------------------------------------------------------
import pandas as pd                          # Data handling and calculations
import yfinance as yf                        # Download stock market data from Yahoo Finance
import plotly.graph_objects as go            # Chart objects (candlestick, line, etc.)
from plotly.subplots import make_subplots    # Create charts with multiple panels


# ---------------------------------------------------------
# Step 1: Download historical stock data
# ---------------------------------------------------------
# Download 1 year of daily data for NHPC on the NSE (National Stock Exchange)
df = yf.download(
    tickers='NHPC.NS',   # Ticker symbol (.NS = NSE India)
    period='1y',         # Time range: last 1 year
    interval='1d',       # Candle size: 1 day
    progress=False       # Hide the download progress bar
)

# Newer yfinance versions return MultiIndex columns like ('Close', 'NHPC.NS').
# Flatten them to simple names such as 'Close', 'High', 'Low', etc.
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)


# ---------------------------------------------------------
# Step 2: Calculate True Range (TR)
# ---------------------------------------------------------
# True Range measures a day's price movement, including gaps from the previous close.
# TR = the largest of these three values:
#   1. High - Low
#   2. |High - Previous Close|
#   3. |Low - Previous Close|
def calculate_tru_range(df):
    # Previous day's closing price (shifted down by one row)
    previous_close = df['Close'].shift(1)

    # Distance between today's high and low
    high_low = df['High'] - df['Low']

    # Distance between today's high and yesterday's close (absolute value)
    high_previous_close = (
        df['High'] - previous_close
    ).abs()

    # Distance between today's low and yesterday's close (absolute value)
    low_previous_close = (
        df['Low'] - previous_close
    ).abs()

    # Combine the three series side by side and take the maximum for each row
    true_range = pd.concat(
        [
            high_low,
            high_previous_close,
            low_previous_close
        ],
        axis=1
    ).max(axis=1)

    # Debug: print the True Range values
    print(true_range)
    return true_range


# Check the data before adding True Range
print('Before', df.head())

# Pass the DataFrame into the function and store the result as a new column
df["True_Range"] = calculate_tru_range(df)

# Check the data after adding True Range
print("After", df.head())


# ---------------------------------------------------------
# Step 3: Calculate Average True Range (ATR)
# ---------------------------------------------------------
# ATR is a volatility indicator: the smoothed average of True Range
# over a set number of days (default 14), using Wilder's smoothing method.
def calculate_atr(df, period=14):
    # Get the True Range values
    tr = calculate_tru_range(df)

    # Create an empty series (filled with NaN) to store ATR values
    atr = pd.Series(
        index=df.index,
        dtype=float
    )

    # Not enough data to calculate ATR, so return the empty series
    if len(df) < period + 1:
        return atr

    # First ATR value: a simple average of the first 'period' True Range values.
    # We start from index 1 because the first row's TR has no previous close.
    atr.iloc[period] = tr.iloc[1:period + 1].mean()

    # Remaining ATR values use Wilder's smoothing:
    # ATR = ((previous ATR * (period - 1)) + current TR) / period
    for i in range(period + 1, len(df)):
        atr.iloc[i] = (
            atr.iloc[i - 1] * (period - 1)
            + tr.iloc[i]
        ) / period

    return atr


# Calculate 14-day ATR and store it in a new column
df["ATR_14"] = calculate_atr(
    df,
    period=14
)

# Check the data after adding ATR
print('After adding ATR: ', df.head(20))


# ---------------------------------------------------------
# Step 4: Build the chart
# ---------------------------------------------------------
# Create a figure with 2 rows and 1 column:
# the top panel for price, the bottom panel for ATR
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,      # Both panels share the same date axis (zoom together)
    vertical_spacing=0.08   # Gap between the two panels
)

# Top panel: candlestick chart showing price action
fig.add_trace(
    go.Candlestick(
        x=df.index,           # Dates
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price"
    ),
    row=1,
    col=1
)

# Bottom panel: ATR line showing volatility over time
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["ATR_14"],
        name="ATR (14)"
    ),
    row=2,
    col=1
)

# Chart appearance settings
fig.update_layout(
    title="Price Action and ATR Analysis",
    height=750,
    xaxis_rangeslider_visible=False   # Hide the range slider below the candlestick chart
)

# Display the chart in the browser or notebook
fig.show()




# Save the full final data to a CSV file
df.to_csv("NHPC_ATR_data.csv")
print("File saved successfully!")