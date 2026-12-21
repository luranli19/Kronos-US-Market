"""Forecast a US ticker using the general profile or the SPY-specific profile."""
from prediction_spy import main, MARKET_DIR

if __name__ == "__main__":
    main(equity_output=MARKET_DIR / "output", profile="us_general")
