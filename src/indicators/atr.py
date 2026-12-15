import pandas as pd 
import yfinance as yf 

df = yf.download(
    tickers='NHPC.NS', 
    period='1y', 
    interval='1d', 
    progress=False
)
# Handle MultiIndex columns
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
    
def calculate_tru_range(df):
    previous_close = df['Close'].shift(1)
    
    high_low = df['High'] - df['Low']
    
    high_previous_close = (
        df['High'] - previous_close
    ).abs()
    
    low_previous_close = ( 
        df['Low'] - previous_close                     
    ).abs()
    
    true_range = pd.concat( 
        [ 
            high_low, 
            high_previous_close, 
            low_previous_close
        ], 
        axis=1
    ).max(axis=1)
    print(true_range)
    return true_range


print('Before',df.head())
# Pass DataFrame into function
df["True_Range"] = calculate_tru_range(df)
print("After",df.head())


def calculate_atr(df,period=14): 
    tr = calculate_tru_range(df)
    
    atr = pd.Series(
        index=df.index, 
        dtype=float
    )
    
    if len(df) < period+1: 
        return atr 
    
    # Initial ATR
    atr.iloc[period] = tr.iloc[1:period + 1].mean()
    
    # Wilder smoothing
    for i in range(period + 1,len(df)): 
        atr.iloc[i] = ( 
            atr.iloc[i-1]*(period - 1)
            + tr.iloc[i]
        ) / period 
        
    return atr


df["ATR_14"] = calculate_atr(
    df,
    period=14
)

print('After adding ATR: ',df.head())