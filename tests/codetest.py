import pandas as pd 
import yfinance as yf 

df = yf.download(
    tickers='NHPC.NS', 
    period='6mo', 
    interval='1d', 
    progress=False
)

# Handle MultiIndex columns
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
    

atr = pd.Series(
    index=df.index, 
    dtype=float
)

print(atr)