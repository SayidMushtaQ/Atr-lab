'''
# Phase 4 — Build the Position Sizing Engine
'''
import math  # needed for math.floor (rounding shares down to whole numbers)


def calculate_position_size(
    capital,                    # total trading capital available
    risk_percentage,            # fraction of capital you are willing to lose (0.02 = 2%)
    entry_price,                # price at which you plan to buy
    stop_loss,                  # price at which you will exit if the trade goes wrong
    max_capital_fraction=1.0    # max share of capital allowed in one position (1.0 = 100%)
):
    # ---------- Input validation ----------
    # Capital must be a positive number
    if capital <= 0:
        raise ValueError("Capital must be positive")

    # Risk must be between 0 and 100% (0 < risk <= 1)
    if not 0 < risk_percentage <= 1:
        raise ValueError("Invalid risk percentage")

    # A price can never be zero or negative
    if entry_price <= 0:
        raise ValueError("Entry price must be positive")

    # Stop-loss must be positive and different from entry,
    # otherwise risk per share would be zero (division by zero below)
    if stop_loss <= 0 or stop_loss == entry_price:
        raise ValueError("Invalid stop-loss")

    # ---------- Step 1: How much money can we afford to lose? ----------
    # Example: 100000 * 0.02 = 2000
    risk_amount = capital * risk_percentage

    # ---------- Step 2: How much do we lose per share if stop-loss hits? ----------
    # abs() makes this work for both long and short trades
    # Example: |500 - 480| = 20
    risk_per_share = abs(
        entry_price - stop_loss
    )

    # ---------- Step 3: Quantity based on risk ----------
    # Shares we can buy so that a stop-loss hit costs at most risk_amount
    # Example: 2000 / 20 = 100 shares (floor -> whole shares only)
    quantity_by_risk = math.floor(
        risk_amount / risk_per_share
    )

    # ---------- Step 4: Quantity based on available capital ----------
    # Shares we can actually afford, limited by max_capital_fraction
    # Example: 100000 * 1.0 / 500 = 200 shares
    quantity_by_capital = math.floor(
        capital * max_capital_fraction / entry_price
    )

    # ---------- Step 5: Take the safer (smaller) quantity ----------
    # Ensures we respect both the risk limit and the capital limit
    quantity = min(
        quantity_by_risk,
        quantity_by_capital
    )

    # ---------- Step 6: Real money at risk with the final quantity ----------
    # May be slightly below risk_amount due to rounding down
    actual_risk = quantity * risk_per_share

    # ---------- Return all results as a dictionary ----------
    return {
        "risk_amount": risk_amount,                  # max loss allowed
        "risk_per_share": risk_per_share,            # loss per share at stop-loss
        "quantity": quantity,                        # number of shares to buy
        "position_value": quantity * entry_price,    # total money invested
        "actual_price_risk": actual_risk             # real loss if stop-loss hits
    }


# ---------- Example usage ----------
# Capital 1,00,000 | risk 2% | buy at 500 | stop-loss at 480
result = calculate_position_size(
    capital=100000,
    risk_percentage=0.02,
    entry_price=500,
    stop_loss=480
)

# Expected output: quantity = 100, position_value = 50000, actual risk = 2000
print(result)