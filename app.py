
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ATR Lab | Trading Research Dashboard",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    div[data-testid="stMetric"] {
        background-color: #1c2333;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #30363d;
    }

    h1, h2, h3 {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# TITLE
# ============================================================

st.title("📊 ATR Lab")
st.subheader("Volatility-Based Trading & Risk Management System")

st.caption(
    "Analyze market volatility, ATR stop-losses, position sizing, "
    "and trading strategy performance."
)

st.divider()


# ============================================================
# SIDEBAR — CONFIGURATION
# ============================================================

st.sidebar.header("⚙️ Backtesting Configuration")

ticker = st.sidebar.text_input(
    "Stock Symbol",
    value="RELIANCE.NS"
).strip().upper()

period = st.sidebar.selectbox(
    "Historical Data Period",
    ["1y", "2y", "5y", "10y"],
    index=1
)

atr_period = st.sidebar.number_input(
    "ATR Period",
    min_value=2,
    max_value=100,
    value=14
)

atr_multiplier = st.sidebar.slider(
    "ATR Stop-Loss Multiplier",
    min_value=0.5,
    max_value=5.0,
    value=2.0,
    step=0.5
)

risk_percent = st.sidebar.slider(
    "Risk Per Trade (%)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.1
)

initial_capital = st.sidebar.number_input(
    "Initial Capital (₹)",
    min_value=1000,
    max_value=100000000,
    value=100000,
    step=10000
)

fast_ema = st.sidebar.number_input(
    "Fast EMA",
    min_value=2,
    max_value=200,
    value=20
)

slow_ema = st.sidebar.number_input(
    "Slow EMA",
    min_value=3,
    max_value=300,
    value=50
)

commission_bps = st.sidebar.number_input(
    "Commission (bps)",
    min_value=0.0,
    max_value=100.0,
    value=5.0,
    step=1.0
)

slippage_bps = st.sidebar.number_input(
    "Slippage (bps)",
    min_value=0.0,
    max_value=100.0,
    value=2.0,
    step=1.0
)

run_button = st.sidebar.button(
    "🚀 Run Analysis",
    type="primary",
    use_container_width=True
)


# ============================================================
# MARKET DATA
# ============================================================

@st.cache_data(ttl=3600)
def download_data(symbol, selected_period):

    data = yf.download(
        symbol,
        period=selected_period,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No market data found.")

    # Handle recent yfinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = ["Open", "High", "Low", "Close", "Volume"]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = data[required_columns].copy()

    data = data.apply(pd.to_numeric, errors="coerce")

    data = data[~data.index.duplicated(keep="last")]

    data = data.sort_index()

    data = data.dropna()

    if data.empty:
        raise ValueError("No valid market data after cleaning.")

    return data


# ============================================================
# ATR CALCULATION
# ============================================================

def calculate_atr(data, period=14):

    df = data.copy()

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

    atr = true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    df["True_Range"] = true_range
    df["ATR"] = atr

    return df


# ============================================================
# ATR PERCENTAGE
# ============================================================

def calculate_atr_percent(data):

    df = data.copy()

    df["ATRP"] = (
        df["ATR"] / df["Close"]
    ) * 100

    return df


# ============================================================
# EMA SIGNALS
# ============================================================

def calculate_signals(data, fast, slow):

    df = data.copy()

    df["EMA_Fast"] = df["Close"].ewm(
        span=fast,
        adjust=False
    ).mean()

    df["EMA_Slow"] = df["Close"].ewm(
        span=slow,
        adjust=False
    ).mean()

    previous_fast = df["EMA_Fast"].shift(1)
    previous_slow = df["EMA_Slow"].shift(1)

    df["Signal"] = 0

    # Bullish crossover
    df.loc[
        (df["EMA_Fast"] > df["EMA_Slow"]) &
        (previous_fast <= previous_slow),
        "Signal"
    ] = 1

    # Bearish crossover
    df.loc[
        (df["EMA_Fast"] < df["EMA_Slow"]) &
        (previous_fast >= previous_slow),
        "Signal"
    ] = -1

    return df


# ============================================================
# BACKTESTING ENGINE
# ============================================================

def run_backtest(
    data,
    capital,
    risk_pct,
    multiplier,
    commission,
    slippage
):

    df = data.copy()

    cash = float(capital)
    position = None
    pending_signal = None

    equity_values = []
    trades = []

    for i in range(len(df)):

        row = df.iloc[i]
        date = df.index[i]

        exited_today = False

        # ----------------------------------------------------
        # 1. EXECUTE PENDING ENTRY AT NEXT DAY OPEN
        # ----------------------------------------------------

        if position is None and pending_signal is not None:

            entry_atr = pending_signal["atr"]

            if (
                np.isfinite(entry_atr)
                and entry_atr > 0
                and row["Open"] > 0
            ):

                raw_entry = float(row["Open"])

                entry_price = raw_entry * (
                    1 + slippage
                )

                stop_loss = (
                    entry_price -
                    entry_atr * multiplier
                )

                risk_per_share = entry_price - stop_loss

                risk_amount = cash * risk_pct

                quantity_by_risk = (
                    int(risk_amount / risk_per_share)
                    if risk_per_share > 0
                    else 0
                )

                quantity_by_cash = int(
                    cash / (
                        entry_price * (1 + commission)
                    )
                )

                quantity = min(
                    quantity_by_risk,
                    quantity_by_cash
                )

                if quantity > 0:

                    entry_fee = (
                        quantity * entry_price * commission
                    )

                    total_cost = (
                        quantity * entry_price + entry_fee
                    )

                    if total_cost <= cash:

                        cash -= total_cost

                        position = {
                            "entry_date": date,
                            "entry_price": entry_price,
                            "quantity": quantity,
                            "stop_loss": stop_loss,
                            "entry_fee": entry_fee,
                            "entry_atr": entry_atr
                        }

            pending_signal = None

        # ----------------------------------------------------
        # 2. CHECK STOP LOSS
        # ----------------------------------------------------

        if position is not None:

            exit_price = None
            exit_reason = None

            # Gap below stop: exit at opening price
            if row["Open"] <= position["stop_loss"]:

                exit_price = float(row["Open"])
                exit_reason = "Gap Stop Loss"

            # Price touched stop during the day
            elif row["Low"] <= position["stop_loss"]:

                exit_price = position["stop_loss"]
                exit_reason = "ATR Stop Loss"

            if exit_price is not None:

                exit_fill = exit_price * (
                    1 - slippage
                )

                quantity = position["quantity"]

                exit_fee = (
                    quantity * exit_fill * commission
                )

                proceeds = (
                    quantity * exit_fill - exit_fee
                )

                cash += proceeds

                net_pnl = (
                    proceeds
                    - quantity * position["entry_price"]
                    - position["entry_fee"]
                )

                trades.append({
                    "Entry Date": position["entry_date"],
                    "Exit Date": date,
                    "Entry Price": position["entry_price"],
                    "Exit Price": exit_fill,
                    "Quantity": quantity,
                    "Stop Loss": position["stop_loss"],
                    "Entry ATR": position["entry_atr"],
                    "Gross PnL": (
                        quantity * (
                            exit_fill - position["entry_price"]
                        )
                    ),
                    "Net PnL": net_pnl,
                    "Exit Reason": exit_reason
                })

                position = None
                exited_today = True

        # ----------------------------------------------------
        # 3. MARK TO MARKET EQUITY
        # ----------------------------------------------------

        if position is not None:

            current_equity = (
                cash +
                position["quantity"] * float(row["Close"])
            )

        else:

            current_equity = cash

        equity_values.append(current_equity)

        # ----------------------------------------------------
        # 4. GENERATE NEXT-DAY SIGNAL
        # ----------------------------------------------------

        if (
            position is None
            and not exited_today
            and i < len(df) - 1
            and row["Signal"] == 1
            and pd.notna(row["ATR"])
        ):

            pending_signal = {
                "atr": float(row["ATR"])
            }

    # --------------------------------------------------------
    # 5. CLOSE OPEN POSITION AT FINAL CLOSE
    # --------------------------------------------------------

    if position is not None:

        final_date = df.index[-1]
        final_close = float(df.iloc[-1]["Close"])

        exit_fill = final_close * (
            1 - slippage
        )

        quantity = position["quantity"]

        exit_fee = (
            quantity * exit_fill * commission
        )

        proceeds = (
            quantity * exit_fill - exit_fee
        )

        cash += proceeds

        net_pnl = (
            proceeds
            - quantity * position["entry_price"]
            - position["entry_fee"]
        )

        trades.append({
            "Entry Date": position["entry_date"],
            "Exit Date": final_date,
            "Entry Price": position["entry_price"],
            "Exit Price": exit_fill,
            "Quantity": quantity,
            "Stop Loss": position["stop_loss"],
            "Entry ATR": position["entry_atr"],
            "Gross PnL": (
                quantity * (
                    exit_fill - position["entry_price"]
                )
            ),
            "Net PnL": net_pnl,
            "Exit Reason": "End of Backtest"
        })

        # Update final equity after liquidation
        equity_values[-1] = cash

    df["Equity"] = equity_values

    df["Daily Return"] = df["Equity"].pct_change().fillna(0)

    df["Peak"] = df["Equity"].cummax()

    df["Drawdown"] = (
        df["Equity"] / df["Peak"] - 1
    ) * 100

    trades_df = pd.DataFrame(trades)

    return df, trades_df


# ============================================================
# PERFORMANCE METRICS
# ============================================================

def calculate_metrics(data, trades, initial_capital):

    equity = data["Equity"]

    final_equity = float(equity.iloc[-1])

    total_return = (
        final_equity / initial_capital - 1
    ) * 100

    days = (
        data.index[-1] - data.index[0]
    ).days

    if days > 0 and final_equity > 0:
        cagr = (
            (final_equity / initial_capital)
            ** (365.25 / days) - 1
        ) * 100
    else:
        cagr = 0

    daily_returns = data["Daily Return"]

    if daily_returns.std() > 0:
        sharpe = (
            daily_returns.mean() /
            daily_returns.std()
        ) * np.sqrt(252)
    else:
        sharpe = 0

    max_drawdown = float(data["Drawdown"].min())

    if trades.empty:

        return {
            "Final Equity": final_equity,
            "Total Return": total_return,
            "CAGR": cagr,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": max_drawdown,
            "Win Rate": 0,
            "Profit Factor": 0,
            "Total Trades": 0,
            "Net PnL": 0
        }

    pnl = trades["Net PnL"]

    winners = pnl[pnl > 0]
    losers = pnl[pnl < 0]

    win_rate = (
        len(winners) / len(trades)
    ) * 100

    gross_profit = winners.sum()
    gross_loss = abs(losers.sum())

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf if gross_profit > 0 else 0
    )

    return {
        "Final Equity": final_equity,
        "Total Return": total_return,
        "CAGR": cagr,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_drawdown,
        "Win Rate": win_rate,
        "Profit Factor": profit_factor,
        "Total Trades": len(trades),
        "Net PnL": pnl.sum()
    }


# ============================================================
# CHARTS
# ============================================================

def create_price_chart(data):

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3]
    )

    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="Price"
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["EMA_Fast"],
            name="Fast EMA",
            line=dict(width=1.5)
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["EMA_Slow"],
            name="Slow EMA",
            line=dict(width=1.5)
        ),
        row=1,
        col=1
    )

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["ATR"],
            name="ATR",
            line=dict(width=2)
        ),
        row=2,
        col=1
    )

    fig.update_layout(
        title="Price, EMA & ATR Analysis",
        template="plotly_dark",
        height=700,
        xaxis_rangeslider_visible=False
    )

    return fig


def create_atrp_chart(data):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["ATRP"],
            name="ATRP",
            fill="tozeroy"
        )
    )

    fig.update_layout(
        title="Average True Range Percentage",
        yaxis_title="ATRP (%)",
        template="plotly_dark",
        height=350
    )

    return fig


def create_equity_chart(data):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Equity"],
            name="Equity Curve",
            fill="tozeroy"
        )
    )

    fig.update_layout(
        title="Backtesting Equity Curve",
        yaxis_title="Portfolio Value (₹)",
        template="plotly_dark",
        height=400
    )

    return fig


def create_drawdown_chart(data):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Drawdown"],
            name="Drawdown",
            fill="tozeroy"
        )
    )

    fig.update_layout(
        title="Portfolio Drawdown",
        yaxis_title="Drawdown (%)",
        template="plotly_dark",
        height=350
    )

    return fig


# ============================================================
# MAIN DASHBOARD
# ============================================================

if run_button:

    if fast_ema >= slow_ema:

        st.error("Fast EMA must be smaller than Slow EMA.")

        st.stop()

    with st.spinner("Downloading data and running backtest..."):

        try:

            # 1. Download data
            market_data = download_data(
                ticker,
                period
            )

            # 2. Calculate ATR
            market_data = calculate_atr(
                market_data,
                int(atr_period)
            )

            # 3. Calculate ATRP
            market_data = calculate_atr_percent(
                market_data
            )

            # 4. Calculate EMA signals
            market_data = calculate_signals(
                market_data,
                int(fast_ema),
                int(slow_ema)
            )

            # 5. Remove indicator warmup rows
            market_data = market_data.dropna(
                subset=[
                    "ATR",
                    "ATRP",
                    "EMA_Fast",
                    "EMA_Slow"
                ]
            )

            if len(market_data) < 2:
                raise ValueError(
                    "Not enough data to run the backtest."
                )

            # 6. Run backtest
            backtest_data, trades = run_backtest(
                data=market_data,
                capital=float(initial_capital),
                risk_pct=float(risk_percent) / 100,
                multiplier=float(atr_multiplier),
                commission=float(commission_bps) / 10000,
                slippage=float(slippage_bps) / 10000
            )

            # 7. Calculate metrics
            metrics = calculate_metrics(
                backtest_data,
                trades,
                float(initial_capital)
            )

            st.session_state["backtest_data"] = backtest_data
            st.session_state["trades"] = trades
            st.session_state["metrics"] = metrics
            st.session_state["ticker"] = ticker
            st.session_state["market_data"] = market_data

        except Exception as error:

            st.error(f"Analysis failed: {error}")

            st.stop()


# ============================================================
# DISPLAY RESULTS
# ============================================================

if "backtest_data" in st.session_state:

    data = st.session_state["backtest_data"]
    trades = st.session_state["trades"]
    metrics = st.session_state["metrics"]
    market_data = st.session_state["market_data"]

    st.success(
        f"Analysis completed for {st.session_state['ticker']}"
    )

    st.caption(
        f"Data range: {data.index[0].date()} "
        f"to {data.index[-1].date()}"
    )

    # --------------------------------------------------------
    # PERFORMANCE METRICS
    # --------------------------------------------------------

    st.header("📈 Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Return",
        f"{metrics['Total Return']:.2f}%"
    )

    col2.metric(
        "CAGR",
        f"{metrics['CAGR']:.2f}%"
    )

    col3.metric(
        "Sharpe Ratio",
        f"{metrics['Sharpe Ratio']:.2f}"
    )

    col4.metric(
        "Max Drawdown",
        f"{metrics['Max Drawdown']:.2f}%"
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Win Rate",
        f"{metrics['Win Rate']:.2f}%"
    )

    col6.metric(
        "Profit Factor",
        f"{metrics['Profit Factor']:.2f}"
    )

    col7.metric(
        "Total Trades",
        f"{metrics['Total Trades']}"
    )

    col8.metric(
        "Final Equity",
        f"₹{metrics['Final Equity']:,.2f}"
    )

    st.divider()

    # --------------------------------------------------------
    # PRICE AND ATR ANALYSIS
    # --------------------------------------------------------

    st.header("📊 Market & Volatility Analysis")

    st.plotly_chart(
        create_price_chart(market_data),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("ATR Statistics")

        st.metric(
            "Current ATR",
            f"{market_data['ATR'].iloc[-1]:.2f}"
        )

        st.metric(
            "Current ATRP",
            f"{market_data['ATRP'].iloc[-1]:.2f}%"
        )

        st.metric(
            "Average ATR",
            f"{market_data['ATR'].mean():.2f}"
        )

    with col2:

        st.plotly_chart(
            create_atrp_chart(market_data),
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------------
    # EQUITY CURVE
    # --------------------------------------------------------

    st.header("💰 Portfolio Performance")

    st.plotly_chart(
        create_equity_chart(data),
        use_container_width=True
    )

    st.plotly_chart(
        create_drawdown_chart(data),
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------------
    # TRADE HISTORY
    # --------------------------------------------------------

    st.header("📋 Trade History")

    if not trades.empty:

        display_trades = trades.copy()

        display_trades["Entry Date"] = pd.to_datetime(
            display_trades["Entry Date"]
        ).dt.strftime("%Y-%m-%d")

        display_trades["Exit Date"] = pd.to_datetime(
            display_trades["Exit Date"]
        ).dt.strftime("%Y-%m-%d")

        st.dataframe(
            display_trades,
            use_container_width=True,
            hide_index=True
        )

        csv = trades.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Trade History CSV",
            data=csv,
            file_name=f"{ticker}_trade_history.csv",
            mime="text/csv"
        )

    else:

        st.info("No completed trades were generated.")

    st.divider()

    # --------------------------------------------------------
    # RAW MARKET DATA
    # --------------------------------------------------------

    with st.expander("View Historical Market Data"):

        st.dataframe(
            market_data.tail(100),
            use_container_width=True
        )

    # --------------------------------------------------------
    # DOWNLOAD BACKTEST RESULTS
    # --------------------------------------------------------

    equity_csv = data.to_csv().encode("utf-8")

    st.download_button(
        label="⬇️ Download Equity Curve CSV",
        data=equity_csv,
        file_name=f"{ticker}_equity_curve.csv",
        mime="text/csv"
    )

else:

    st.info(
        "👈 Configure your parameters in the sidebar "
        "and click **Run Analysis** to start."
    )

    st.markdown("""
    ### Dashboard Features

    - 📈 Historical market data analysis
    - 📊 ATR and ATRP calculations
    - 🛑 ATR-based stop-loss simulation
    - 💰 Risk-based position sizing
    - 📉 Equity curve and drawdown analysis
    - 📋 Trade history and CSV exports
    - 📊 Performance metrics
    """)
