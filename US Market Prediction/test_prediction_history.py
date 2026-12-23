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


def test_daily_origins_do_not_overlap():
    origins = app["daily_origins"](400)
    assert len(origins) == 18 and origins[-1] + 15 == 399
    assert all(b - a == 15 for a, b in zip(origins, origins[1:]))
    assert app["daily_origins"](15) == []


def test_daily_backtest_scores_against_unchanged_price(tmp_path, capsys):
    dates = pd.bdate_range("2024-01-01", periods=400)
    close = pd.Series([100 * 1.001 ** i for i in range(400)], index=dates)
    history = pd.DataFrame({c: close for c in ("open", "high", "low", "close")})
    history = history.assign(volume=1.0, quote=close, volume_scale=1.0)

    class Flat:
        def predict_batch(self, frames, _, targets, pred_len, **kwargs):
            assert frames[0].index[-1] < targets[0].iloc[0]
            last = frames[0].iloc[-1]
            return [pd.DataFrame([dict(last, amount=1.0)] * pred_len, index=targets[0])]

    params = dict(lookback=32, temperature=1.0, top_k=0, top_p=0.9, sample_count=1)
    errors = app["backtest_daily"](Flat(), history, app["daily_origins"](400), tmp_path / "x.csv", "TEST", params)
    assert errors.shape == (18, 15)
    assert errors[15].iloc[0] == pytest.approx(1.001 ** 15 - 1)
    assert "Average loss 1.000" in capsys.readouterr().out
