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


@pytest.fixture
def daily_data(monkeypatch):
    import prediction_spy as spy

    dates = spy.mcal.get_calendar("NYSE").schedule("2026-06-01", "2026-12-23").index
    bars = pd.DataFrame(100.0, index=dates, columns=spy.COLUMNS)
    bars["dividends"] = bars["stock splits"] = 0.0
    monkeypatch.setattr(spy, "current_utc", lambda: pd.Timestamp("2026-12-23 22:00", tz="UTC"))
    monkeypatch.setattr(spy.yf, "Ticker", lambda ticker: pytest.fail("Unexpected network access"))
    return bars


def mock_daily(monkeypatch, *responses):
    import prediction_spy as spy

    queue = iter(responses)
    calls = []

    class Source:
        def history(self, **kwargs):
            calls.append(kwargs)
            return next(queue).copy()

    monkeypatch.setattr(spy.yf, "Ticker", lambda ticker: Source())
    return calls


@pytest.mark.parametrize("invalid_row", [True, False])
def test_retry_only_gap(daily_data, monkeypatch, invalid_row):
    import prediction_spy as spy

    gap = daily_data.index[-2]
    daily_data.loc[gap, ["dividends", "stock splits"]] = [0.25, 2.0]
    original = daily_data.drop(gap)
    if invalid_row:
        original = daily_data.copy()
        original.loc[gap, "close"] = float("nan")
    retry = daily_data.copy()
    retry.loc[retry.index[-1], "dividends"] = 9.0
    calls = mock_daily(monkeypatch, retry)
    recovered = spy.retry_gaps("INTC", original, daily_data.index)
    pd.testing.assert_frame_equal(recovered, daily_data, check_freq=False)
    assert len(calls) == 1 and calls[0]["end"] == "2026-12-24"


@pytest.mark.parametrize("side,field", [(-3, "high"), (-1, "volume")])
def test_refuse_mismatch(daily_data, monkeypatch, capsys, side, field):
    import prediction_spy as spy

    original = daily_data.drop(daily_data.index[-2])
    retry = daily_data.copy()
    retry.loc[retry.index[side], field] += 1
    mock_daily(monkeypatch, retry)
    pd.testing.assert_frame_equal(spy.retry_gaps("INTC", original, daily_data.index), original)
    assert "retry rejected" in capsys.readouterr().out


@pytest.mark.parametrize("explicit", [True, False])
def test_gap_cli_csv(daily_data, monkeypatch, tmp_path, explicit, capsys):
    import sys
    import prediction_spy as spy

    original = daily_data.drop("2026-12-22")
    calls = mock_daily(monkeypatch, original, original)
    checked = []

    def profile(name, ticker, last):
        checked.append(str(last.date()))
        return dict(lookback=64, temperature=1, top_k=0, top_p=1, sample_count=1), "test"

    class Model:
        device = "cpu"

        def predict_batch(self, frames, _, targets, pred_len, **kwargs):
            assert len(frames[0]) == 64 and pred_len == 17
            assert str(targets[0].iloc[0].date()) == "2026-12-22"
            return [pd.DataFrame(1., index=targets[0], columns=spy.COLUMNS + ["amount"])]

    monkeypatch.setattr(spy, "ticker_parameters", profile)
    monkeypatch.setattr(spy, "load_predictor", lambda *a, **kw: Model())
    args = ["prediction_equity.py", "INTC", "--no-show", "--forecast-only"]
    monkeypatch.setattr(sys, "argv", args + (["--as-of", "2026-12-23"] if explicit else []))
    spy.main(equity_output=tmp_path)
    assert checked == ["2026-12-23", "2026-12-21"]
    assert len(calls) == 2
    result = pd.read_csv(next(tmp_path.rglob("*forecast.csv")))
    assert len(result) == 15
    assert result.date.iloc[[0, -1]].tolist() == ["2026-12-24", "2027-01-15"]
    assert set(result.last_observed) == {"2026-12-21"}
    assert set(result.requested_date) == {"2026-12-23"}
    assert "unused valid bars ['2026-12-23']" in capsys.readouterr().out


def test_long_lookback_rejects_stale_block(daily_data, monkeypatch):
    import prediction_spy as spy

    original = daily_data.drop(daily_data.index[-31])
    mock_daily(monkeypatch, original, original)
    monkeypatch.setattr(spy, "ticker_parameters", lambda *a: (dict(lookback=64), "test"))
    with pytest.raises(ValueError, match="more than 15 sessions"):
        spy.load_history("INTC", forecast_profile="us_general")


def test_offline_gap(daily_data, monkeypatch, tmp_path):
    import prediction_spy as spy

    monkeypatch.setattr(spy, "MARKET_DIR", tmp_path)
    monkeypatch.setattr(spy, "ticker_parameters", lambda *a: (dict(lookback=64), "test"))
    (tmp_path / "optimization_data").mkdir()
    daily_data.drop("2026-12-22").to_parquet(tmp_path / "optimization_data/INTC.parquet")
    history, *_ = spy.load_history("INTC", offline=True, forecast_profile="us_general")
    assert history.index[-1] == pd.Timestamp("2026-12-21")


def test_optimizer_still_rejects_gap(daily_data, monkeypatch, tmp_path):
    from kronos_optimization import ticker

    calls = mock_daily(monkeypatch, daily_data.drop("2026-12-22"))
    with pytest.raises(RuntimeError, match="64 consecutive"):
        ticker.optimize("INTC", "Auto", "2026-06-01", "2026-09-30", "2026-10-01",
                        "2026-12-23", trials=3, device="cpu", root=tmp_path)
    assert len(calls) == 1


def test_sufficient_suffix_keeps_latest_block(daily_data, monkeypatch):
    import prediction_spy as spy

    original = daily_data.drop(daily_data.index[-65])
    mock_daily(monkeypatch, original, original)
    monkeypatch.setattr(spy, "ticker_parameters", lambda *a: (dict(lookback=64), "test"))
    history, _, _, _, _, daily = spy.load_history("INTC", forecast_profile="us_general")
    assert history.index.equals(daily_data.index[-64:])
    assert len(daily) == 15


def test_retry_failure_rechecks_changed_profile(daily_data, monkeypatch):
    import prediction_spy as spy

    original = daily_data.iloc[-42:].drop("2026-12-22")
    mock_daily(monkeypatch, original, pd.DataFrame())

    def profile(name, ticker, last):
        if last >= pd.Timestamp("2026-12-22"):
            return dict(lookback=64), "new"
        return dict(lookback=32), "earlier"

    monkeypatch.setattr(spy, "ticker_parameters", profile)
    history, _, params, selected, _, _ = spy.load_history("INTC", forecast_profile="us_general")
    assert selected == "earlier" and params["lookback"] == 32
    assert len(history) == 40 and history.index[-1] == pd.Timestamp("2026-12-21")


@pytest.mark.parametrize("end,first,last", [
    ("2025-09-30", "2025-10-01", "2025-10-21"),
    ("2026-12-11", "2026-12-14", "2027-01-05"),
    ("2026-12-23", "2026-12-24", "2027-01-15"),
])
def test_offline_default_uses_valid_cache_end(daily_data, monkeypatch, tmp_path, end, first, last):
    import prediction_spy as spy

    calendar = spy.mcal.get_calendar("NYSE").schedule("2025-01-01", end)
    cache = pd.DataFrame(100., index=calendar.index, columns=spy.COLUMNS)
    cache["dividends"] = cache["stock splits"] = 0.
    observed = end
    if end == "2026-12-23":
        cache = cache.drop("2026-12-22")
        observed = "2026-12-21"
    else:
        cache.loc[pd.Timestamp(end) + pd.Timedelta(days=1)] = float("nan")
    monkeypatch.setattr(spy, "MARKET_DIR", tmp_path)
    monkeypatch.setattr(spy, "ticker_parameters", lambda *a: (dict(lookback=64), "test"))
    (tmp_path / "optimization_data").mkdir()
    cache.to_parquet(tmp_path / "optimization_data/INTC.parquet")
    history, _, _, _, cutoff, daily = spy.load_history("INTC", offline=True, forecast_profile="us_general")
    shown = daily[daily > cutoff]
    assert cutoff == pd.Timestamp(end)
    assert history.index[-1] == pd.Timestamp(observed)
    assert len(shown) == 15
    assert (shown[0], shown[-1]) == (pd.Timestamp(first), pd.Timestamp(last))


@pytest.mark.parametrize("hour,stale", [(17, False), (22, True)])
def test_output_uses_closed_session(daily_data, monkeypatch, tmp_path, hour, stale):
    import sys
    from types import SimpleNamespace
    import prediction_spy as spy

    monkeypatch.setattr(spy, "current_utc", lambda: pd.Timestamp(f"2026-12-23 {hour}:00", tz="UTC"))
    bars = daily_data.drop("2026-12-22") if stale else daily_data
    calls = mock_daily(monkeypatch, bars, pd.DataFrame())
    monkeypatch.setattr(spy, "ticker_parameters", lambda *a: (dict(lookback=64), "test"))
    monkeypatch.setattr(spy, "load_predictor", lambda *a, **kw: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(spy, "OUTPUT_DIR", tmp_path)
    saved = []

    def capture(model, history, daily, output, *args):
        assert history.index[-1] == pd.Timestamp("2026-12-21" if stale else "2026-12-22")
        saved.append(output)

    monkeypatch.setattr(spy, "save_forecast", capture)
    monkeypatch.setattr(sys, "argv", ["prediction_spy.py", "--as-of", "2026-12-23",
                                      "--no-show", "--forecast-only"])
    spy.main()
    assert len(calls) == (2 if stale else 1)
    assert ("stale" in saved[0].relative_to(tmp_path).parts) == stale


@pytest.mark.parametrize("price_change,volume_change,accept", [
    (1e-12, 0.0001, True), (0.1, 0, False), (0, 0.0011, False),
])
def test_retry_relative_tolerance(daily_data, monkeypatch, price_change, volume_change, accept):
    import prediction_spy as spy

    original = daily_data.drop("2026-12-22")
    retry = daily_data.copy()
    retry.loc["2026-12-21", "high"] += price_change
    retry.loc["2026-12-23", "volume"] *= 1 + volume_change
    mock_daily(monkeypatch, retry)
    result = spy.retry_gaps("INTC", original, daily_data.index)
    pd.testing.assert_frame_equal(result, daily_data if accept else original, check_freq=False)
