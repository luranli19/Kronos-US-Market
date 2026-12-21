
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

FIELDS = ["open", "high", "low", "close", "volume"]


def sessions(start, end=None, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    last = now.tz_convert("America/New_York").tz_localize(None).normalize()
    if end:
        last = min(last, pd.Timestamp(end))
    schedule = mcal.get_calendar("NYSE").schedule(start, last + pd.Timedelta(days=50))
    done = schedule.index[(schedule.market_close <= now) & (schedule.index <= last)]
    if done.empty:
        raise ValueError("No completed sessions in range")
    return done, schedule.index


def normalize(frame):
    frame = frame.copy()
    if frame.index.tz:
        frame.index = frame.index.tz_convert("America/New_York").tz_localize(None)
    frame.index = frame.index.normalize()
    frame.columns = frame.columns.str.lower()
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def adjusted(frame):
    # Yahoo OHLC and dividends share a split basis. Cancel the common scale
    # using ratios and reinvest distributions only on their ex-date.
    prices = frame[FIELDS[:4]]
    if (not np.isfinite(frame.to_numpy()).all() or (prices <= 0).any().any()
            or (frame.volume <= 0).any() or (frame.high < prices.max(axis=1)).any()
            or (frame.low > prices.min(axis=1)).any()):
        raise ValueError("Missing or invalid daily bar. Refresh the cache or narrow the range")
    cash = frame.dividends + frame.get("capital gains", 0)
    growth = (frame.close + cash) / frame.close.shift()
    growth.iloc[0] = 1
    index = 100 * growth.cumprod()
    out = prices.mul(index / frame.close, axis=0)
    out["volume"] = 1e6 * frame.volume / frame.volume.iloc[0]
    return out


