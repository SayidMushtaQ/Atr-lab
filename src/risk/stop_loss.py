'''
# Phase 3 — Build the Volatility-Adjusted Stop-Loss Engine 
'''

def calculate_stop_loss(
    entry_price,          # Price at which the trade is entered
    atr,                  # Average True Range: a measure of recent volatility
    multiplier = 2,       # How many ATRs away the stop-loss is placed
    side = 'long'         # Trade direction: 'long' (buy) or 'short' (sell)
): 
    """
    Calculate a volatility-adjusted stop-loss price using ATR.

    Long trade:  stop-loss = entry_price - (atr * multiplier)
    Short trade: stop-loss = entry_price + (atr * multiplier)

    Raises ValueError for invalid inputs or a non-positive result.
    """
    # Price and ATR must both be greater than zero
    if entry_price <= 0 or atr <= 0: 
        raise ValueError('Prices and ATR must be positive')

    # A zero or negative multiplier would put the stop at the entry price
    # or on the wrong side of it
    if multiplier <= 0: 
        raise ValueError("Multiplier must be positive")
    
    
    # A long position loses when price falls, so the stop goes below entry
    if side == 'long': 
        stop_loss = (
            entry_price - (atr * multiplier)
        )
    # A short position loses when price rises, so the stop goes above entry
    elif side == 'short': 
        stop_loss = (
            entry_price + (atr * multiplier)
        )
    # Reject anything other than 'long' or 'short' (case-sensitive)
    else: 
        raise ValueError('Invalid trade direction')
    
    
    # A large ATR or multiplier can push a long stop to zero or below
    if stop_loss <= 0: 
        raise ValueError('Calculated stop-loss is non-positive')
    
    return stop_loss


# Example: short trade, entry 500, ATR 30, multiplier 3
# stop-loss = 500 + (30 * 3) = 590
st1_short = calculate_stop_loss(500,30,3,side='short')
st2_short = calculate_stop_loss(500,30,2,side='short')

st3_long = calculate_stop_loss(500,30,3)
st2_long = calculate_stop_loss(500,30,2)


print(st1_short)   # Output: 590
print(st2_short)

print(st3_long)
print(st2_long)