# 📊 ATR Lab — Volatility-Based Trading & Risk Management System

**A Python-based quantitative trading research project focused on volatility analysis, ATR-based risk management, position sizing, and historical strategy backtesting.**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?logo=plotly)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

---

## 📌 Overview

**ATR Lab** is an end-to-end quantitative trading research project designed to investigate how market volatility can be incorporated into systematic trading and risk management.

The project uses the **Average True Range (ATR)** indicator to analyze market volatility, calculate volatility-adjusted stop-loss levels, determine position sizes based on predefined risk, and evaluate trading strategies through historical backtesting.

Rather than simply calculating and visualizing ATR, ATR Lab aims to build a complete research system that connects mathematical concepts with practical trading applications.

### 🎯 Key Research Questions

- Where should a stop-loss be placed based on current market volatility?
- How many shares should be purchased while maintaining a fixed percentage of capital at risk?
- Is market volatility expanding or contracting?
- Which instruments exhibit higher relative volatility?
- Does ATR-based risk management improve trading performance compared with conventional approaches?

**The primary objective is to investigate whether volatility-adjusted risk management provides measurable benefits under realistic trading and execution assumptions.**

---

## 🚀 Core Features

The project is organized into five major modules.

### 1. ATR Calculation Engine

Calculate and analyze market volatility using:

- True Range (TR).
- Average True Range (ATR).
- Wilder's smoothing method.
- Multiple ATR periods.
- Price and ATR visualization.

### 2. Risk Management Engine

Implement volatility-adjusted risk calculations:

- ATR-based stop-loss calculation.
- Long and short stop-loss levels.
- Fixed ATR stop-loss.
- ATR trailing stop-loss.
- Chandelier-style exit.
- Monetary risk calculation.

### 3. Position Sizing Engine

Determine position quantities using predefined risk constraints.

- Risk-based position sizing.
- Capital allocation constraints.
- ATR-adjusted position quantities.
- Position value calculation.
- Maximum planned price risk.
- Support for derivative lot-size constraints as an extension.

### 4. Volatility Research Engine

Analyze and compare volatility across different financial instruments.

- ATR percentage (ATRP).
- ATR expansion and contraction.
- Volatility regime classification.
- Rolling ATR analysis.
- Multi-instrument volatility comparison.

### 5. Backtesting Engine

Evaluate ATR-based risk management using historical market data.

- EMA crossover entry strategy.
- ATR-based stop-loss execution.
- Position sizing based on current equity.
- Slippage and transaction cost simulation.
- Trade history generation.
- Equity curve analysis.
- Performance metrics.
- ATR multiplier comparison.
- Out-of-sample evaluation.

---

## 🧮 Mathematical Foundation

ATR Lab is built around several mathematical concepts.

### 1. True Range (TR)

True Range accounts for the current trading range and gaps relative to the previous closing price.

\[
TR_t=\max
\begin{cases}
H_t-L_t\\
|H_t-C_{t-1}|\\
|L_t-C_{t-1}|
\end{cases}
\]

Where:

- \(H_t\) = Current High.
- \(L_t\) = Current Low.
- \(C_{t-1}\) = Previous Close.

### 2. Average True Range (ATR)

ATR measures market volatility using Wilder's smoothing method.

Initial ATR:

\[
ATR_n=\frac{1}{n}\sum_{i=1}^{n}TR_i
\]

Subsequent ATR:

\[
ATR_t=\frac{(n-1)ATR_{t-1}+TR_t}{n}
\]

### 3. ATR-Based Stop-Loss

**Long Position:**

\[
SL=EntryPrice-(ATR\times k)
\]

**Short Position:**

\[
SL=EntryPrice+(ATR\times k)
\]

Where \(k\) represents the ATR multiplier.

### 4. Position Sizing

Risk Capital:

\[
RiskCapital=Capital\times RiskPercentage
\]

Risk Per Share:

\[
RiskPerShare=|EntryPrice-StopLoss|
\]

Position Quantity:

\[
Quantity=
\left\lfloor
\frac{RiskCapital}{RiskPerShare}
\right\rfloor
\]

The final quantity must also respect available capital and other trading constraints.

### 5. ATR Percentage (ATRP)

\[
ATRP=\frac{ATR}{Close}\times100
\]

ATRP helps compare relative volatility across instruments with different price levels.

### 6. Volatility Regime

\[
ATRRatio_t=\frac{ATR_t}{SMA(ATR,50)_t}
\]

Initial experimental classification:

| ATR Ratio | Volatility Regime |
|---|---|
| Below 0.8 | Low |
| 0.8–1.2 | Normal |
| Above 1.2 | High |

These thresholds are experimental and will be evaluated through historical research.

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas |
| Numerical Computing | NumPy |
| Market Data | yfinance |
| Data Visualization | Plotly |
| Dashboard | Streamlit |
| Backtesting | Custom Python Engine |
| Testing | Pytest |
| Development | Jupyter Notebook |
| Version Control | Git & GitHub |
| Deployment | Streamlit Community Cloud |

---

## 📂 Project Structure

```text
atr-lab/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── config/
│   └── settings.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data/
│   │   └── market_data.py
│   │
│   ├── indicators/
│   │   └── atr.py
│   │
│   ├── risk/
│   │   ├── stop_loss.py
│   │   └── position_sizing.py
│   │
│   ├── volatility/
│   │   ├── volatility_analysis.py
│   │   └── atr_percent.py
│   │
│   ├── backtesting/
│   │   ├── engine.py
│   │   ├── execution.py
│   │   └── metrics.py
│   │
│   └── visualization/
│       └── charts.py
│
├── notebooks/
│   ├── 01_market_data.ipynb
│   ├── 02_true_range_atr.ipynb
│   ├── 03_atr_stop_loss.ipynb
│   ├── 04_position_sizing.ipynb
│   ├── 05_volatility_analysis.ipynb
│   └── 06_backtesting.ipynb
│
└── tests/
    ├── test_atr.py
    ├── test_risk.py
    └── test_backtesting.py
```

---

## 📈 Supported Financial Instruments

The initial research focuses on daily historical market data.

| Instrument | Yahoo Finance Symbol |
|---|---|
| NIFTY 50 | `^NSEI` |
| Reliance Industries | `RELIANCE.NS` |
| HDFC Bank | `HDFCBANK.NS` |
| TCS | `TCS.NS` |
| Infosys | `INFY.NS` |
| Bitcoin | `BTC-USD` |

The system is designed to support additional instruments available through the selected market-data provider.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL

cd atr-lab
```

### 2. Create a Virtual Environment

**Windows:**

```bash
python -m venv venv

venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv

source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Application

```bash
streamlit run app.py
```

The application will be accessible at:

```text
http://localhost:8501
```

---

## 📊 Dashboard Modules

The planned Streamlit dashboard contains five major sections.

| Module | Functionality |
|---|---|
| Market Analysis | OHLCV charts, True Range, ATR and ATRP |
| Risk Calculator | Stop-loss and position sizing calculations |
| Volatility Research | Volatility regimes and multi-asset comparison |
| Backtesting | Historical strategy simulation and performance evaluation |
| Strategy Comparison | Compare ATR multipliers and different stop-loss methods |

---

## 🔬 Quantitative Research Experiments

The project will investigate several experimental scenarios.

### Experiment 1: ATR Multiplier Optimization

Compare different stop-loss multipliers:

- 1.0 ATR
- 1.5 ATR
- 2.0 ATR
- 2.5 ATR
- 3.0 ATR

Evaluate their impact on stop-out frequency, average holding period, returns and maximum drawdown.

### Experiment 2: Position Sizing Under Different Volatility Conditions

Investigate how position quantity changes when ATR increases or decreases while capital and risk percentage remain constant.

### Experiment 3: Stop-Loss Method Comparison

Compare:

1. Fixed percentage stop-loss.
2. Fixed ATR stop-loss.
3. ATR trailing stop-loss.

### Experiment 4: Multi-Asset Volatility Analysis

Compare ATRP across different instruments to investigate their relative volatility characteristics.

### Experiment 5: Out-of-Sample Backtesting

Evaluate strategy performance across different historical periods without repeatedly optimizing parameters on the final test dataset.

**Important:** All performance results will be generated through actual experiments. No hypothetical performance figures will be presented as real trading results.

---

## 📉 Backtesting Performance Metrics

The backtesting engine will calculate:

| Metric | Purpose |
|---|---|
| Total Return | Overall strategy return |
| Win Rate | Percentage of profitable trades |
| Profit Factor | Gross profit divided by absolute gross loss |
| Maximum Drawdown | Largest peak-to-trough equity decline |
| Expectancy | Average expected outcome per trade |
| Average R Multiple | Average return relative to initial trade risk |
| Sharpe Ratio | Risk-adjusted performance |
| Average Winning Trade | Average profit per winning trade |
| Average Losing Trade | Average loss per losing trade |
| Maximum Consecutive Losses | Longest losing streak |
| Exposure | Percentage of time invested |

Backtesting will account for transaction costs, slippage and gap-through-stop execution assumptions.

---

## 🧪 Testing & Validation

Testing is an essential part of this project because incorrect calculations can produce misleading quantitative research.

Run the test suite:

```bash
pytest -v
```

Key validation requirements:

- ATR must never be negative.
- Position quantity must never be negative.
- Long stop-loss must be below entry.
- Short stop-loss must be above entry.
- Position sizing must respect capital constraints.
- No future information should be used in trade decisions.
- Stop-loss execution must respect historical OHLC prices and gap assumptions.
- Transaction costs must reduce net P&L.
- Zero-trade backtests must be handled correctly.

---

## 🗺️ Development Roadmap

| Phase | Development Focus | Status |
|---|---|---|
| 1 | Market Data Collection | ⬜ Planned |
| 2 | ATR Calculation Engine | ⬜ Planned |
| 3 | ATR Stop-Loss Engine | ⬜ Planned |
| 4 | Position Sizing Engine | ⬜ Planned |
| 5 | Volatility Research Engine | ⬜ Planned |
| 6 | Custom Backtesting Engine | ⬜ Planned |
| 7 | Streamlit Dashboard | ⬜ Planned |
| 8 | Testing & Validation | ⬜ Planned |
| 9 | Deployment | ⬜ Planned |

### Six-Week Development Plan

- **Week 1:** Financial data collection and ATR mathematics.
- **Week 2:** Stop-loss calculations and position sizing.
- **Week 3:** ATRP and volatility regime analysis.
- **Week 4:** Custom backtesting engine.
- **Week 5:** Quantitative experiments and out-of-sample validation.
- **Week 6:** Dashboard development, testing and deployment.

---

## 🔭 Future Improvements

After completing the initial implementation, the project can be extended with:

- ATR vs. realized volatility comparison.
- Adaptive ATR multipliers.
- ATR + ADX analysis.
- ATR + Bollinger Bands.
- Portfolio-level ATR risk management.
- Volatility targeting.
- Monte Carlo simulation.
- Advanced trailing-stop mechanisms.
- Multi-timeframe volatility analysis.
- More realistic transaction-cost and execution models.

---

## ⚠️ Limitations & Disclaimer

- Historical performance does not guarantee future results.
- ATR measures volatility, not market direction.
- ATR-based stop-losses cannot guarantee a maximum loss during market gaps.
- Backtesting results depend on data quality and execution assumptions.
- yfinance is intended here as a convenient research data source, not a guaranteed professional-grade market-data feed.
- The project is designed for educational and quantitative research purposes, not as financial advice or a recommendation to buy or sell securities.

---

## 📚 Learning Resources

**Books**

1. *Technical Analysis of the Financial Markets* — John J. Murphy.
2. *Systematic Trading* — Robert Carver.
3. *Python for Data Analysis* — Wes McKinney.

**Official Documentation**

- [Pandas](https://pandas.pydata.org/docs/)
- [NumPy](https://numpy.org/doc/)
- [Plotly](https://plotly.com/python/)
- [Streamlit](https://docs.streamlit.io/)
- [Pytest](https://docs.pytest.org/)
- [yfinance](https://github.com/ranaroussi/yfinance)

---

## 👨‍💻 Project Philosophy

ATR Lab follows a research-oriented development approach:

**Learn → Implement → Experiment → Validate → Document**

The goal is not simply to build another technical indicator dashboard.

The goal is to understand how volatility influences trading decisions, how risk can be quantified mathematically, and whether systematic volatility-based risk management can improve trading performance under realistic market conditions.

> **A working indicator is not a trading edge. Evidence from rigorous testing is what matters.**

---

**Project:** ATR Lab  
**Domain:** Quantitative Trading | Financial Data Science | Risk Management  
**Language:** Python  
**Application:** Streamlit  
**Status:** In Development

*Built for quantitative trading research and practical experimentation.*
