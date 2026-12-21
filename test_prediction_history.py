from pathlib import Path
import runpy

import pandas as pd
import pytest

app = runpy.run_path(str(Path(__file__).parent / "prediction_spy.py"))
validate = app["validated_history"]


def test_session_after_requested_date():
    dates = app["mcal"].get_calendar("NYSE").schedule("2026-12-10", "2027-01-31").index
    cutoff = pd.Timestamp("2026-12-16")
    for last in (cutoff, cutoff - pd.Timedelta(days=1)):
        path = app["forecast_sessions"](dates, last, cutoff)
        assert path[0] == last + pd.Timedelta(days=1)
        shown = path[path > cutoff]
        assert len(shown) == 15 and shown[0] == pd.Timestamp("2026-12-17")
        assert shown[-1] == pd.Timestamp("2027-01-08")
        assert pd.Timestamp("2026-12-25") not in shown and pd.Timestamp("2027-01-01") not in shown


def test_weekend_and_date_formats():
    assert app["parse_date"]("12/12/2026") == app["parse_date"]("2026-12-12")
    path = app["forecast_sessions"](pd.bdate_range("2026-12-11", periods=20),
                                    pd.Timestamp("2026-12-11"), pd.Timestamp("2026-12-12"))
    assert len(path) == 15 and path[0] == pd.Timestamp("2026-12-14")


def test_missing_close_at_end_and_old_bad_row():
    dates = pd.bdate_range("2026-01-02", periods=66)
    bars = pd.DataFrame(dict(open=10, high=11, low=9, close=10., volume=100, dividends=0), index=dates)
    bars.loc[dates[-1], "close"] = float("nan")
    bars.loc[dates[0], "volume"] = 0
    result = validate("TEST", bars, dates, 64)
    pd.testing.assert_frame_equal(result, bars.iloc[1:-1])
    assert pd.isna(bars.close.iloc[-1])
    with pytest.raises(RuntimeError, match="64 consecutive"):
        validate("TEST", bars.drop(dates[-5]), dates, 64)
