
"""
ATR LAB - QUANTITATIVE BACKTESTING ENGINE

Strategy:
    Entry       : EMA 20 crosses above EMA 50
    Stop Loss   : Entry Price - (ATR * Multiplier)
    Risk        : 1% of current equity
    Execution   : Next trading day's open
    Exit        : ATR stop-loss
    Direction   : Long only

Features:
    1. Historical market data
    2. True Range and Wilder ATR
    3. EMA crossover signals
    4. ATR-based position sizing
    5. Stop-loss execution and gap handling
    6. Brokerage and slippage
    7. Trade log
    8. Performance metrics
    9. ATR multiplier comparison
    10. Out-of-sample testing
    11. Interactive charts
    12. CSV exports
"""

import os
import math

import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go

from plotly.subplots import make_subplots


# ============================================================
# 1. CONFIGURATION
# ============================================================

TICKER = "RELIANCE.NS"

PERIOD = "5y"
INTERVAL = "1d"

INITIAL_CAPITAL = 100000

RISK_PERCENTAGE = 0.01

ATR_PERIOD = 14

EMA_FAST = 20
EMA_SLOW = 50

ATR_MULTIPLIERS = [
    1.0,
    1.5,
    2.0,
    2.5,
    3.0
]

# Trading costs in basis points.
# 10 bps = 0.10%

COMMISSION_BPS = 5
SLIPPAGE_BPS = 5

# Maximum capital allocation
MAX_CAPITAL_FRACTION = 1.0

# Out-of-sample split
TRAIN_RATIO = 0.70

OUTPUT_DIR = "backtest_results"


# ============================================================
# 2. DOWNLOAD HISTORICAL MARKET DATA
# ============================================================

def download_market_data(ticker):

    print(f"\nDownloading {ticker} data...")

    df = yf.download(
        ticker,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False
    )

    if df.empty:
        raise ValueError("No market data downloaded.")

    # Handle MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    df = df[required].copy()

    df = df[
        ~df.index.duplicated(keep="last")
    ]

    df = df.sort_index()

    df = df.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    # Basic OHLC validation
    if not (df["High"] >= df["Low"]).all():
        raise ValueError("Invalid High/Low prices.")

    if not (df["High"] >= df["Open"]).all():
        raise ValueError("Invalid High/Open prices.")

    if not (df["High"] >= df["Close"]).all():
        raise ValueError("Invalid High/Close prices.")

    if not (df["Low"] <= df["Open"]).all():
        raise ValueError("Invalid Low/Open prices.")

    if not (df["Low"] <= df["Close"]).all():
        raise ValueError("Invalid Low/Close prices.")

    if (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Non-positive prices detected.")

    print(f"Downloaded {len(df)} rows.")

    return df


# ============================================================
# 3. TRUE RANGE
# ============================================================

def calculate_true_range(df):

    previous_close = df["Close"].shift(1)

    high_low = df["High"] - df["Low"]

    high_previous_close = (
        df["High"] - previous_close
    ).abs()

    low_previous_close = (
        df["Low"] - previous_close
    ).abs()

    tr = pd.concat(
        [
            high_low,
            high_previous_close,
            low_previous_close
        ],
        axis=1
    ).max(axis=1)

    return tr


# ============================================================
# 4. ATR - WILDER'S SMOOTHING
# ============================================================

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
            atr.iloc[i - 1] * (period - 1)
            + tr.iloc[i]
        ) / period

    return atr


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

def prepare_data(df):

    df = df.copy()

    # ATR
    df["TR"] = calculate_true_range(df)

    df["ATR"] = calculate_atr(
        df,
        ATR_PERIOD
    )

    # EMA
    df["EMA_FAST"] = (
        df["Close"].ewm(
            span=EMA_FAST,
            adjust=False
        ).mean()
    )

    df["EMA_SLOW"] = (
        df["Close"].ewm(
            span=EMA_SLOW,
            adjust=False
        ).mean()
    )

    # EMA crossover entry signal
    df["ENTRY_SIGNAL"] = (
        (df["EMA_FAST"] > df["EMA_SLOW"])
        &
        (
            df["EMA_FAST"].shift(1)
            <= df["EMA_SLOW"].shift(1)
        )
    )

    return df


# ============================================================
# 6. EXECUTION PRICE
# ============================================================

def buy_execution_price(price):

    slippage = SLIPPAGE_BPS / 10000

    return price * (1 + slippage)


def sell_execution_price(price):

    slippage = SLIPPAGE_BPS / 10000

    return price * (1 - slippage)


def calculate_commission(quantity, price):

    commission_rate = COMMISSION_BPS / 10000

    return (
        quantity * price * commission_rate
    )


# ============================================================
# 7. STOP-LOSS EXECUTION
# ============================================================

def check_long_stop(
    open_price,
    low_price,
    stop_price
):

    # Gap through stop:
    # Execute at the opening price.

    if open_price <= stop_price:

        raw_exit_price = open_price

        return True, raw_exit_price, "Gap Stop"

    # Intraday stop:
    # Assume execution at stop price.

    if low_price <= stop_price:

        raw_exit_price = stop_price

        return True, raw_exit_price, "ATR Stop"

    return False, None, None


# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================

def calculate_performance(
    equity_curve,
    trades,
    initial_capital
):

    equity = equity_curve["Equity"]

    if equity.empty:
        raise ValueError("Empty equity curve.")

    final_equity = equity.iloc[-1]

    total_return = (
        (final_equity / initial_capital) - 1
    ) * 100

    # Annualized return
    days = (
        equity_curve.index[-1]
        - equity_curve.index[0]
    ).days

    if days > 0 and final_equity > 0:

        cagr = (
            (final_equity / initial_capital)
            ** (365.25 / days)
            - 1
        ) * 100

    else:
        cagr = np.nan

    # Daily returns
    daily_returns = equity.pct_change().dropna()

    # Sharpe ratio, assuming zero risk-free rate
    if (
        len(daily_returns) > 1
        and daily_returns.std() > 0
    ):

        sharpe = (
            daily_returns.mean()
            / daily_returns.std()
        ) * np.sqrt(252)

    else:
        sharpe = np.nan

    # Drawdown
    running_peak = equity.cummax()

    drawdown = (
        equity / running_peak - 1
    ) * 100

    max_drawdown = drawdown.min()

    # Trade metrics
    trade_count = len(trades)

    if trade_count > 0:

        pnl = pd.Series(
            [t["Net_PnL"] for t in trades]
        )

        winners = pnl[pnl > 0]

        losers = pnl[pnl < 0]

        win_rate = (
            len(winners) / trade_count
        ) * 100

        gross_profit = winners.sum()

        gross_loss = abs(losers.sum())

        if gross_loss > 0:

            profit_factor = (
                gross_profit / gross_loss
            )

        elif gross_profit > 0:

            profit_factor = np.inf

        else:

            profit_factor = np.nan

        average_win = (
            winners.mean()
            if len(winners) > 0
            else 0
        )

        average_loss = (
            losers.mean()
            if len(losers) > 0
            else 0
        )

        expectancy = pnl.mean()

        average_r = np.mean(
            [t["R_Multiple"] for t in trades]
        )

    else:

        win_rate = 0
        profit_factor = np.nan
        average_win = 0
        average_loss = 0
        expectancy = 0
        average_r = 0
        gross_profit = 0
        gross_loss = 0

    # Consecutive losing trades
    max_losing_streak = 0
    current_losing_streak = 0

    for trade in trades:

        if trade["Net_PnL"] < 0:

            current_losing_streak += 1

            max_losing_streak = max(
                max_losing_streak,
                current_losing_streak
            )

        else:

            current_losing_streak = 0

    return {

        "Initial Capital": initial_capital,

        "Final Equity": final_equity,

        "Total Return (%)": total_return,

        "CAGR (%)": cagr,

        "Total Trades": trade_count,

        "Win Rate (%)": win_rate,

        "Profit Factor": profit_factor,

        "Gross Profit": gross_profit,

        "Gross Loss": gross_loss,

        "Average Win": average_win,

        "Average Loss": average_loss,

        "Expectancy": expectancy,

        "Average R Multiple": average_r,

        "Sharpe Ratio": sharpe,

        "Maximum Drawdown (%)": max_drawdown,

        "Max Losing Streak": max_losing_streak
    }


# ============================================================
# 9. BACKTESTING ENGINE
# ============================================================

def run_backtest(
    df,
    atr_multiplier=2.0,
    initial_capital=100000,
    risk_percentage=0.01
):

    if len(df) < 2:
        raise ValueError("Insufficient data for backtesting.")

    cash = float(initial_capital)

    position = None

    pending_signal = None

    trades = []

    equity_records = []

    fee_rate = COMMISSION_BPS / 10000

    # Record initial equity
    equity_records.append({
        "Date": df.index[0],
        "Equity": cash
    })

    # Iterate through trading days
    for i in range(1, len(df)):

        date = df.index[i]

        row = df.iloc[i]

        exited_today = False

        # ----------------------------------------------------
        # A. MANAGE EXISTING POSITION
        # ----------------------------------------------------

        if position is not None:

            stopped, raw_exit, exit_reason = check_long_stop(
                row["Open"],
                row["Low"],
                position["Stop_Loss"]
            )

            if stopped:

                exit_price = sell_execution_price(
                    raw_exit
                )

                quantity = position["Quantity"]

                exit_fee = calculate_commission(
                    quantity,
                    exit_price
                )

                cash += (
                    quantity * exit_price
                    - exit_fee
                )

                entry_fee = position["Entry_Fee"]

                net_pnl = (
                    (exit_price - position["Entry_Price"])
                    * quantity
                    - entry_fee
                    - exit_fee
                )

                initial_risk = (
                    position["Entry_Price"]
                    - position["Stop_Loss"]
                ) * quantity

                r_multiple = (
                    net_pnl / initial_risk
                    if initial_risk > 0
                    else np.nan
                )

                trades.append({

                    "Entry_Date": position["Entry_Date"],

                    "Exit_Date": date,

                    "Entry_Price": position["Entry_Price"],

                    "Exit_Price": exit_price,

                    "ATR_At_Entry": position["ATR"],

                    "ATR_Multiplier": atr_multiplier,

                    "Stop_Loss": position["Stop_Loss"],

                    "Quantity": quantity,

                    "Entry_Fee": entry_fee,

                    "Exit_Fee": exit_fee,

                    "Gross_PnL": (
                        (exit_price - position["Entry_Price"])
                        * quantity
                    ),

                    "Net_PnL": net_pnl,

                    "Initial_Risk": initial_risk,

                    "R_Multiple": r_multiple,

                    "Exit_Reason": exit_reason

                })

                position = None

                exited_today = True

        # ----------------------------------------------------
        # B. EXECUTE PENDING ENTRY
        # ----------------------------------------------------

        if position is None and pending_signal is not None:

            signal_atr = pending_signal["ATR"]

            # Actual entry at today's opening price
            entry_price = buy_execution_price(
                row["Open"]
            )

            stop_distance = (
                signal_atr * atr_multiplier
            )

            stop_price = (
                entry_price - stop_distance
            )

            if stop_price > 0:

                # Equity before entry
                equity_before_entry = cash

                risk_amount = (
                    equity_before_entry * risk_percentage
                )

                # Position size from planned risk
                quantity_by_risk = math.floor(
                    risk_amount / stop_distance
                )

                # Position size from available capital
                quantity_by_capital = math.floor(
                    (
                        cash * MAX_CAPITAL_FRACTION
                    )
                    /
                    (
                        entry_price * (1 + fee_rate)
                    )
                )

                quantity = min(
                    quantity_by_risk,
                    quantity_by_capital
                )

                if quantity > 0:

                    entry_fee = calculate_commission(
                        quantity,
                        entry_price
                    )

                    total_entry_cost = (
                        quantity * entry_price
                        + entry_fee
                    )

                    if total_entry_cost <= cash:

                        cash -= total_entry_cost

                        position = {

                            "Entry_Date": date,

                            "Entry_Price": entry_price,

                            "ATR": signal_atr,

                            "Stop_Loss": stop_price,

                            "Quantity": quantity,

                            "Entry_Fee": entry_fee

                        }

            pending_signal = None

            # Check if the newly opened position hits
            # its stop during the same trading day.
            if position is not None:

                stopped, raw_exit, exit_reason = check_long_stop(
                    row["Open"],
                    row["Low"],
                    position["Stop_Loss"]
                )

                if stopped:

                    exit_price = sell_execution_price(
                        raw_exit
                    )

                    quantity = position["Quantity"]

                    exit_fee = calculate_commission(
                        quantity,
                        exit_price
                    )

                    cash += (
                        quantity * exit_price
                        - exit_fee
                    )

                    net_pnl = (
                        (
                            exit_price
                            - position["Entry_Price"]
                        ) * quantity
                        - position["Entry_Fee"]
                        - exit_fee
                    )

                    initial_risk = (
                        position["Entry_Price"]
                        - position["Stop_Loss"]
                    ) * quantity

                    trades.append({

                        "Entry_Date": position["Entry_Date"],

                        "Exit_Date": date,

                        "Entry_Price": position["Entry_Price"],

                        "Exit_Price": exit_price,

                        "ATR_At_Entry": position["ATR"],

                        "ATR_Multiplier": atr_multiplier,

                        "Stop_Loss": position["Stop_Loss"],

                        "Quantity": quantity,

                        "Entry_Fee": position["Entry_Fee"],

                        "Exit_Fee": exit_fee,

                        "Gross_PnL": (
                            (
                                exit_price
                                - position["Entry_Price"]
                            ) * quantity
                        ),

                        "Net_PnL": net_pnl,

                        "Initial_Risk": initial_risk,

                        "R_Multiple": (
                            net_pnl / initial_risk
                            if initial_risk > 0
                            else np.nan
                        ),

                        "Exit_Reason": exit_reason

                    })

                    position = None

                    exited_today = True

        # ----------------------------------------------------
        # C. MARK-TO-MARKET EQUITY
        # ----------------------------------------------------

        if position is not None:

            equity = (
                cash
                + position["Quantity"] * row["Close"]
            )

        else:

            equity = cash

        # ----------------------------------------------------
        # D. GENERATE SIGNAL AT TODAY'S CLOSE
        # ----------------------------------------------------

        if position is None and not exited_today:

            if (
                bool(row["ENTRY_SIGNAL"])
                and pd.notna(row["ATR"])
                and row["ATR"] > 0
            ):

                pending_signal = {
                    "ATR": row["ATR"],
                    "Signal_Date": date
                }

        equity_records.append({

            "Date": date,

            "Equity": equity

        })

    # ========================================================
    # 10. FORCE CLOSE ANY OPEN POSITION AT FINAL CLOSE
    # ========================================================

    if position is not None:

        last_row = df.iloc[-1]

        date = df.index[-1]

        exit_price = sell_execution_price(
            last_row["Close"]
        )

        quantity = position["Quantity"]

        exit_fee = calculate_commission(
            quantity,
            exit_price
        )

        cash += (
            quantity * exit_price
            - exit_fee
        )

        net_pnl = (
            (
                exit_price
                - position["Entry_Price"]
            ) * quantity
            - position["Entry_Fee"]
            - exit_fee
        )

        initial_risk = (
            position["Entry_Price"]
            - position["Stop_Loss"]
        ) * quantity

        trades.append({

            "Entry_Date": position["Entry_Date"],

            "Exit_Date": date,

            "Entry_Price": position["Entry_Price"],

            "Exit_Price": exit_price,

            "ATR_At_Entry": position["ATR"],

            "ATR_Multiplier": atr_multiplier,

            "Stop_Loss": position["Stop_Loss"],

            "Quantity": quantity,

            "Entry_Fee": position["Entry_Fee"],

            "Exit_Fee": exit_fee,

            "Gross_PnL": (
                (exit_price - position["Entry_Price"])
                * quantity
            ),

            "Net_PnL": net_pnl,

            "Initial_Risk": initial_risk,

            "R_Multiple": (
                net_pnl / initial_risk
                if initial_risk > 0
                else np.nan
            ),

            "Exit_Reason": "End of Backtest"

        })

        # Update final marked equity after liquidation
        equity_records[-1]["Equity"] = cash

        position = None

    # ========================================================
    # 11. CREATE RESULTS
    # ========================================================

    equity_curve = pd.DataFrame(
        equity_records
    ).set_index("Date")

    trade_df = pd.DataFrame(trades)

    metrics = calculate_performance(
        equity_curve,
        trades,
        initial_capital
    )

    return {

        "equity_curve": equity_curve,

        "trades": trade_df,

        "metrics": metrics

    }


# ============================================================
# 12. VISUALIZE EQUITY CURVE
# ============================================================

def plot_equity_curve(result, multiplier):

    equity = result["equity_curve"]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity["Equity"],
            mode="lines",
            name="Portfolio Equity"
        )
    )

    fig.add_hline(
        y=INITIAL_CAPITAL,
        line_dash="dash",
        annotation_text="Initial Capital"
    )

    fig.update_layout(

        title=f"Equity Curve - {multiplier} ATR",

        xaxis_title="Date",

        yaxis_title="Portfolio Equity",

        template="plotly_white",

        height=550

    )

    fig.show()


# ============================================================
# 13. VISUALIZE DRAWDOWN
# ============================================================

def plot_drawdown(result, multiplier):

    equity = result["equity_curve"]["Equity"]

    peak = equity.cummax()

    drawdown = (
        equity / peak - 1
    ) * 100

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            fill="tozeroy",
            name="Drawdown"
        )
    )

    fig.update_layout(

        title=f"Portfolio Drawdown - {multiplier} ATR",

        xaxis_title="Date",

        yaxis_title="Drawdown (%)",

        template="plotly_white",

        height=450

    )

    fig.show()


# ============================================================
# 14. MULTIPLIER EXPERIMENT
# ============================================================

def compare_atr_multipliers(df):

    results = {}

    comparison = []

    for multiplier in ATR_MULTIPLIERS:

        print(
            f"\nRunning {multiplier} ATR backtest..."
        )

        result = run_backtest(
            df=df,
            atr_multiplier=multiplier,
            initial_capital=INITIAL_CAPITAL,
            risk_percentage=RISK_PERCENTAGE
        )

        results[multiplier] = result

        row = {
            "ATR_Multiplier": multiplier,
            **result["metrics"]
        }

        comparison.append(row)

    comparison_df = pd.DataFrame(comparison)

    return comparison_df, results


# ============================================================
# 15. OUT-OF-SAMPLE VALIDATION
# ============================================================

def run_out_of_sample_test(df):

    split_index = int(
        len(df) * TRAIN_RATIO
    )

    train_data = df.iloc[:split_index].copy()

    test_data = df.iloc[split_index:].copy()

    if len(train_data) < 2 or len(test_data) < 2:
        raise ValueError("Insufficient data for train/test split.")

    print("\nTRAIN PERIOD")

    print(
        train_data.index[0],
        "to",
        train_data.index[-1]
    )

    print("\nOUT-OF-SAMPLE PERIOD")

    print(
        test_data.index[0],
        "to",
        test_data.index[-1]
    )

    train_results = []

    test_results = []

    for multiplier in ATR_MULTIPLIERS:

        train_result = run_backtest(
            train_data,
            multiplier,
            INITIAL_CAPITAL,
            RISK_PERCENTAGE
        )

        test_result = run_backtest(
            test_data,
            multiplier,
            INITIAL_CAPITAL,
            RISK_PERCENTAGE
        )

        train_results.append({

            "ATR_Multiplier": multiplier,

            **train_result["metrics"]

        })

        test_results.append({

            "ATR_Multiplier": multiplier,

            **test_result["metrics"]

        })

    train_df = pd.DataFrame(train_results)

    test_df = pd.DataFrame(test_results)

    return train_df, test_df


# ============================================================
# 16. EXPORT RESULTS
# ============================================================

def export_results(
    comparison_df,
    results,
    train_df,
    test_df
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # Multiplier comparison
    comparison_df.to_csv(
        f"{OUTPUT_DIR}/atr_multiplier_comparison.csv",
        index=False
    )

    # Train and test reports
    train_df.to_csv(
        f"{OUTPUT_DIR}/train_results.csv",
        index=False
    )

    test_df.to_csv(
        f"{OUTPUT_DIR}/out_of_sample_results.csv",
        index=False
    )

    # Individual trade logs and equity curves
    for multiplier, result in results.items():

        label = str(multiplier).replace(".", "_")

        result["trades"].to_csv(
            f"{OUTPUT_DIR}/trades_{label}_atr.csv",
            index=False
        )

        result["equity_curve"].to_csv(
            f"{OUTPUT_DIR}/equity_{label}_atr.csv"
        )

    print(
        f"\nAll reports exported to '{OUTPUT_DIR}/'."
    )


# ============================================================
# 17. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 65)

    print("ATR LAB - QUANTITATIVE BACKTESTING ENGINE")

    print("=" * 65)

    # Download data
    raw_data = download_market_data(TICKER)

    # Calculate indicators and signals
    data = prepare_data(raw_data)

    # Remove initial indicator warm-up period
    data = data.dropna(
        subset=[
            "ATR",
            "EMA_FAST",
            "EMA_SLOW"
        ]
    )

    if len(data) < 100:
        raise ValueError("Insufficient valid data for research.")

    print("\nDATA INFORMATION")

    print(f"Instrument: {TICKER}")

    print(f"Start: {data.index[0]}")

    print(f"End: {data.index[-1]}")

    print(f"Observations: {len(data)}")

    # --------------------------------------------------------
    # A. FULL PERIOD MULTIPLIER COMPARISON
    # --------------------------------------------------------

    comparison_df, results = compare_atr_multipliers(
        data
    )

    print("\n" + "=" * 65)

    print("ATR MULTIPLIER COMPARISON")

    print("=" * 65)

    display_columns = [
        "ATR_Multiplier",
        "Final Equity",
        "Total Return (%)",
        "Total Trades",
        "Win Rate (%)",
        "Profit Factor",
        "Sharpe Ratio",
        "Maximum Drawdown (%)"
    ]

    print(
        comparison_df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # B. TRAIN AND OUT-OF-SAMPLE TEST
    # --------------------------------------------------------

    train_df, test_df = run_out_of_sample_test(
        data
    )

    print("\n" + "=" * 65)

    print("TRAINING RESULTS")

    print("=" * 65)

    print(
        train_df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n" + "=" * 65)

    print("OUT-OF-SAMPLE RESULTS")

    print("=" * 65)

    print(
        test_df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # C. VISUALIZE THE 2 ATR BASELINE
    # --------------------------------------------------------

    baseline_multiplier = 2.0

    baseline_result = results[
        baseline_multiplier
    ]

    plot_equity_curve(
        baseline_result,
        baseline_multiplier
    )

    plot_drawdown(
        baseline_result,
        baseline_multiplier
    )

    # --------------------------------------------------------
    # D. VISUALIZE MULTIPLIER COMPARISON
    # --------------------------------------------------------

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=comparison_df["ATR_Multiplier"].astype(str),
            y=comparison_df["Total Return (%)"],
            name="Total Return"
        )
    )

    fig.update_layout(

        title="ATR Multiplier - Return Comparison",

        xaxis_title="ATR Multiplier",

        yaxis_title="Total Return (%)",

        template="plotly_white"

    )

    fig.show()

    # --------------------------------------------------------
    # E. EXPORT
    # --------------------------------------------------------

    export_results(
        comparison_df,
        results,
        train_df,
        test_df
    )

    print("\n" + "=" * 65)

    print("BACKTESTING COMPLETED")

    print("=" * 65)


# ============================================================
# 18. EXECUTE
# ============================================================

if __name__ == "__main__":

    main()
