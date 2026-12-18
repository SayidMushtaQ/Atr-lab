
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

from plotly.subplots import make_subplots


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

TICKERS = {
    "RELIANCE": "RELIANCE.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "TCS": "TCS.NS",
    "INFOSYS": "INFY.NS",
    "NIFTY50": "^NSEI"
}

PERIOD = "5y"
INTERVAL = "1d"

ATR_PERIOD = 14
ATR_ROLLING_PERIOD = 50

LOW_VOL_THRESHOLD = 0.8
HIGH_VOL_THRESHOLD = 1.2


# ==========================================================
# 2. DOWNLOAD MARKET DATA
# ==========================================================

def download_market_data(ticker, period="5y"):

    print(f"Downloading data: {ticker}")

    data = yf.download(
        ticker,
        period=period,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError(f"No market data found for {ticker}")

    # Handle MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    data = data[required_columns].copy()

    data = data[~data.index.duplicated(keep="last")]

    data = data.sort_index()

    data = data.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    if (data["High"] < data["Low"]).any():
        raise ValueError("Invalid OHLC data detected")

    if (data["Close"] <= 0).any():
        raise ValueError("Non-positive closing prices detected")

    return data


# ==========================================================
# 3. CALCULATE TRUE RANGE
# ==========================================================

def calculate_true_range(df):

    previous_close = df["Close"].shift(1)

    high_low = df["High"] - df["Low"]

    high_previous_close = (
        df["High"] - previous_close
    ).abs()

    low_previous_close = (
        df["Low"] - previous_close
    ).abs()

    true_range = pd.concat(
        [
            high_low,
            high_previous_close,
            low_previous_close
        ],
        axis=1
    ).max(axis=1)

    return true_range


# ==========================================================
# 4. CALCULATE ATR USING WILDER'S SMOOTHING
# ==========================================================

def calculate_atr(df, period=14):

    tr = calculate_true_range(df)

    atr = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    if len(df) <= period:
        return atr

    # Initial ATR
    atr.iloc[period] = (
        tr.iloc[1:period + 1].mean()
    )

    # Wilder's smoothing
    for i in range(period + 1, len(df)):

        atr.iloc[i] = (
            (atr.iloc[i - 1] * (period - 1))
            + tr.iloc[i]
        ) / period

    return atr


# ==========================================================
# 5. CALCULATE ATR PERCENTAGE
# ==========================================================

def calculate_atr_percent(df):

    atr_percent = (
        df["ATR_14"] / df["Close"]
    ) * 100

    return atr_percent


# ==========================================================
# 6. CALCULATE ATR CHANGE
# ==========================================================

def calculate_atr_change(df):

    atr_change = (
        df["ATR_14"].pct_change() * 100
    )

    return atr_change


# ==========================================================
# 7. CALCULATE ATR ROLLING AVERAGE
# ==========================================================

def calculate_atr_rolling_average(
    df,
    period=50
):

    atr_average = (
        df["ATR_14"]
        .rolling(window=period)
        .mean()
    )

    return atr_average


# ==========================================================
# 8. CALCULATE ATR RATIO
# ==========================================================

def calculate_atr_ratio(df):

    atr_ratio = (
        df["ATR_14"] / df["ATR_Mean"]
    )

    return atr_ratio


# ==========================================================
# 9. CLASSIFY VOLATILITY REGIME
# ==========================================================

def classify_volatility(
    ratio,
    low_threshold=0.8,
    high_threshold=1.2
):

    if pd.isna(ratio):
        return "Insufficient Data"

    if ratio < low_threshold:
        return "Low"

    elif ratio > high_threshold:
        return "High"

    return "Normal"


# ==========================================================
# 10. CALCULATE ALL VOLATILITY METRICS
# ==========================================================

def calculate_volatility_metrics(df):

    df = df.copy()

    # True Range
    df["TR"] = calculate_true_range(df)

    # ATR
    df["ATR_14"] = calculate_atr(
        df,
        period=ATR_PERIOD
    )

    # ATR Percentage
    df["ATRP"] = calculate_atr_percent(df)

    # ATR Change Percentage
    df["ATR_Change"] = calculate_atr_change(df)

    # ATR Rolling Average
    df["ATR_Mean"] = calculate_atr_rolling_average(
        df,
        period=ATR_ROLLING_PERIOD
    )

    # ATR Ratio
    df["ATR_Ratio"] = calculate_atr_ratio(df)

    # Volatility Regime
    df["Volatility_Regime"] = (
        df["ATR_Ratio"].apply(
            lambda x: classify_volatility(
                x,
                LOW_VOL_THRESHOLD,
                HIGH_VOL_THRESHOLD
            )
        )
    )

    # Volatility Direction
    df["Volatility_Direction"] = np.select(
        [
            df["ATR_Change"] > 0,
            df["ATR_Change"] < 0
        ],
        [
            "Expanding",
            "Contracting"
        ],
        default="Unchanged"
    )

    return df


# ==========================================================
# 11. VOLATILITY SUMMARY
# ==========================================================

def generate_volatility_summary(df, ticker):

    valid = df.dropna(
        subset=["ATR_14", "ATRP", "ATR_Ratio"]
    )

    if valid.empty:
        raise ValueError(
            f"Insufficient data to analyze {ticker}"
        )

    latest = valid.iloc[-1]

    summary = {
        "Ticker": ticker,
        "Date": valid.index[-1],
        "Close": latest["Close"],
        "ATR": latest["ATR_14"],
        "ATRP": latest["ATRP"],
        "ATR_Change": latest["ATR_Change"],
        "ATR_Mean": latest["ATR_Mean"],
        "ATR_Ratio": latest["ATR_Ratio"],
        "Volatility_Regime": latest["Volatility_Regime"],
        "Volatility_Direction": latest["Volatility_Direction"]
    }

    return summary


# ==========================================================
# 12. VOLATILITY REGIME ANALYSIS
# ==========================================================

def analyze_volatility_regimes(df):

    valid = df[
        df["Volatility_Regime"] != "Insufficient Data"
    ]

    regime_counts = (
        valid["Volatility_Regime"]
        .value_counts()
    )

    regime_percentages = (
        valid["Volatility_Regime"]
        .value_counts(normalize=True) * 100
    )

    result = pd.DataFrame({
        "Days": regime_counts,
        "Percentage": regime_percentages
    })

    return result


# ==========================================================
# 13. ATR VISUALIZATION
# ==========================================================

def plot_atr_analysis(df, ticker):

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[
            "Price Action",
            "ATR (14) and ATR Average",
            "ATR Percentage"
        ]
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price"
        ),
        row=1,
        col=1
    )

    # ATR
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ATR_14"],
            name="ATR 14"
        ),
        row=2,
        col=1
    )

    # ATR rolling mean
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ATR_Mean"],
            name="ATR 50 SMA"
        ),
        row=2,
        col=1
    )

    # ATR Percentage
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ATRP"],
            name="ATRP"
        ),
        row=3,
        col=1
    )

    fig.update_layout(
        title=f"{ticker} - Volatility Analysis",
        height=950,
        xaxis_rangeslider_visible=False,
        template="plotly_white"
    )

    fig.show()


# ==========================================================
# 14. ATR RATIO VISUALIZATION
# ==========================================================

def plot_volatility_regime(df, ticker):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ATR_Ratio"],
            name="ATR Ratio"
        )
    )

    fig.add_hline(
        y=LOW_VOL_THRESHOLD,
        line_dash="dash",
        annotation_text="Low Volatility"
    )

    fig.add_hline(
        y=HIGH_VOL_THRESHOLD,
        line_dash="dash",
        annotation_text="High Volatility"
    )

    fig.update_layout(
        title=f"{ticker} - Volatility Regime",
        xaxis_title="Date",
        yaxis_title="ATR Ratio",
        template="plotly_white",
        height=500
    )

    fig.show()


# ==========================================================
# 15. MULTI-ASSET VOLATILITY COMPARISON
# ==========================================================

def compare_multiple_assets():

    comparison = []

    all_data = {}

    for name, ticker in TICKERS.items():

        try:

            data = download_market_data(
                ticker,
                period=PERIOD
            )

            data = calculate_volatility_metrics(data)

            all_data[name] = data

            summary = generate_volatility_summary(
                data,
                name
            )

            comparison.append(summary)

        except Exception as error:

            print(f"Error processing {ticker}: {error}")

    if not comparison:
        raise RuntimeError("No instruments could be analyzed")

    comparison_df = pd.DataFrame(comparison)

    return comparison_df, all_data


# ==========================================================
# 16. ATRP COMPARISON CHART
# ==========================================================

def plot_atrp_comparison(comparison_df):

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=comparison_df["Ticker"],
            y=comparison_df["ATRP"],
            name="ATRP"
        )
    )

    fig.update_layout(
        title="Relative Volatility Comparison",
        xaxis_title="Instrument",
        yaxis_title="ATR Percentage (%)",
        template="plotly_white",
        height=500
    )

    fig.show()


# ==========================================================
# 17. EXPORT RESULTS
# ==========================================================

def export_results(comparison_df, all_data):

    comparison_df.to_csv(
        "volatility_comparison.csv",
        index=False
    )

    for name, data in all_data.items():

        data.to_csv(
            f"{name}_volatility_analysis.csv"
        )

    print("\nCSV files exported successfully.")


# ==========================================================
# 18. MAIN EXECUTION
# ==========================================================

def main():

    print("=" * 60)
    print("ATR LAB - VOLATILITY RESEARCH ENGINE")
    print("=" * 60)

    comparison_df, all_data = (
        compare_multiple_assets()
    )

    # Display multi-asset comparison
    print("\nMULTI-ASSET VOLATILITY SUMMARY")

    print(
        comparison_df[
            [
                "Ticker",
                "Close",
                "ATR",
                "ATRP",
                "ATR_Change",
                "ATR_Ratio",
                "Volatility_Regime"
            ]
        ].round(3).to_string(index=False)
    )

    # Analyze each instrument
    for name, data in all_data.items():

        print("\n" + "=" * 60)
        print(f"VOLATILITY ANALYSIS: {name}")
        print("=" * 60)

        print("\nLatest observations:")

        print(
            data[
                [
                    "Close",
                    "ATR_14",
                    "ATRP",
                    "ATR_Change",
                    "ATR_Ratio",
                    "Volatility_Regime",
                    "Volatility_Direction"
                ]
            ].tail(10).round(3)
        )

        print("\nVolatility Regime Distribution:")

        print(
            analyze_volatility_regimes(data).round(2)
        )

        # Visualizations
        plot_atr_analysis(data, name)

        plot_volatility_regime(data, name)

    # Compare assets
    plot_atrp_comparison(comparison_df)

    # Export CSV
    export_results(
        comparison_df,
        all_data
    )

    print("\nResearch completed successfully!")


# ==========================================================
# RUN PROGRAM
# ==========================================================

if __name__ == "__main__":
    main()
