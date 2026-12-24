"""Synthetic fixtures only. Never read or write a user's manual bars."""
import sys

import pandas as pd
import pytest

import manual_bars as mb
import prediction_spy as spy

GAP = pd.Timestamp("2026-12-22")
END = pd.Timestamp("2026-12-23")
ENTRY = dict(open=100., high=104., low=98., close=102., volume=1200., dividends=0.)


@pytest.fixture
def source(tmp_path, monkeypatch):
    days = spy.mcal.get_calendar("NYSE").schedule("2026-01-01", END).index
    bars = pd.DataFrame(100., index=days, columns=spy.COLUMNS)
    bars["volume"] = 1000.
    bars["dividends"] = bars["stock splits"] = 0.
    bars.loc[GAP, "close"] = float("nan")

    class Source:
        def history(self, **kwargs):
            return bars.copy()

    monkeypatch.setattr(spy, "MARKET_DIR", tmp_path)
    monkeypatch.setattr(spy, "current_utc", lambda: pd.Timestamp("2026-12-23 22:00Z"))
    monkeypatch.setattr(spy.yf, "Ticker", lambda ticker: Source())
    monkeypatch.setattr(mb, "ask_bar", lambda *a: pytest.fail("Unexpected prompt"))
    params = dict(lookback=64, model="test", temperature=1, top_k=0, top_p=1, sample_count=1)
    monkeypatch.setattr(spy, "ticker_parameters", lambda *a: (params, "test"))
    return bars


def load(**kw):
    return spy.load_history("TEST", forecast_profile="us_general", prompt_manual=True, **kw)[0]


def seed(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(mb, "ask_bar", lambda *a: ENTRY)
        assert load().attrs["manual_dates"] == [GAP]


@pytest.mark.parametrize("cancel", [False, True])
def test_cli_forecast(source, tmp_path, monkeypatch, cancel, capsys):
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)

    def ask(ticker, day, before, after):
        assert ticker == "TEST" and day == GAP
        assert before.index[-1] == pd.Timestamp("2026-12-21") and after.index[0] == END
        return None if cancel else ENTRY

    class Model:
        device = "cpu"

        def predict_batch(self, frames, _, targets, pred_len, **kwargs):
            assert pred_len == (17 if cancel else 15)
            return [pd.DataFrame(100., index=targets[0], columns=spy.COLUMNS + ["amount"])]

    monkeypatch.setattr(mb, "ask_bar", ask)
    monkeypatch.setattr(spy, "load_predictor", lambda *a, **kw: Model())
    monkeypatch.setattr(sys, "argv", ["prediction_equity.py", "TEST", "--as-of", "2026-12-23",
                                      "--forecast-only"])
    spy.main(equity_output=tmp_path)
    result = pd.read_csv(next(tmp_path.rglob("*forecast.csv")), keep_default_na=False)
    assert len(result) == 15
    assert result.date.iloc[[0, -1]].tolist() == ["2026-12-24", "2027-01-15"]
    assert set(result.last_observed) == {"2026-12-21" if cancel else "2026-12-23"}
    assert set(result.manual_sessions) == {"" if cancel else "2026-12-22"}
    assert (tmp_path / "manual_data/TEST.csv").exists() != cancel
    assert ("manual data" in plt.gca().get_title()) != cancel
    assert ("Manual sessions used: 2026-12-22" in capsys.readouterr().out) != cancel
    plt.close("all")


@pytest.mark.parametrize("field,value", [("high", 101), ("volume", 0), ("close", float("nan")),
                                         ("dividends", -1), ("open", float("inf")), ("low", 103)])
def test_values(field, value):
    with pytest.raises(ValueError):
        mb.validate({**ENTRY, field: value})


@pytest.mark.parametrize("changes", [dict(high=130, close=130), dict(volume=5100), dict(volume=199)])
def test_no_confirm_no_save(source, tmp_path, monkeypatch, changes):
    prompts = []

    def ask(ticker, day, before, after):
        values = mb.validate({**ENTRY, **changes})
        if mb.confirm_values(values, before, after, lambda msg: prompts.append(msg)):
            return values
        return None

    monkeypatch.setattr(mb, "ask_bar", ask)
    assert not load().attrs["manual_dates"]
    assert len(prompts) == 1 and not (tmp_path / "manual_data/TEST.csv").exists()


def test_reuse_and_yahoo_priority(source, monkeypatch, capsys):
    seed(monkeypatch)
    assert load().at[GAP, "quote"] == 102
    source.loc[GAP, "close"] = 100.
    history = load()
    assert history.at[GAP, "quote"] == 100 and not history.attrs["manual_dates"]
    assert "Using Yahoo" in capsys.readouterr().out


def test_changed_anchor(source, monkeypatch, capsys):
    seed(monkeypatch)
    source.loc["2026-12-21", ["high", "close"]] = 101.
    history = spy.load_history("TEST", forecast_profile="us_general")[0]
    assert not history.attrs["manual_dates"]
    assert "adjustment change" in capsys.readouterr().out


@pytest.mark.parametrize("intraday", [True, False])
def test_request_boundary(source, monkeypatch, intraday):
    seed(monkeypatch)
    if intraday:
        monkeypatch.setattr(spy, "current_utc", lambda: pd.Timestamp("2026-12-22 15:00Z"))
    history = load(as_of=None if intraday else pd.Timestamp("2026-12-21").date())
    assert history.index[-1] == pd.Timestamp("2026-12-21")
    assert not history.attrs["manual_dates"]


def test_no_show_and_offline(source, monkeypatch, tmp_path):
    def quiet():
        return spy.load_history("TEST", forecast_profile="us_general", prompt_manual=False)[0]
    assert not quiet().attrs["manual_dates"]
    seed(monkeypatch)
    assert quiet().attrs["manual_dates"] == [GAP]
    (tmp_path / "optimization_data").mkdir()
    source.to_parquet(tmp_path / "optimization_data/TEST.parquet")
    monkeypatch.setattr(mb, "read_rows", lambda *a: pytest.fail("Manual CSV read"))
    monkeypatch.setattr(spy.yf, "Ticker", lambda *a: pytest.fail("Network"))
    assert not load(offline=True).attrs["manual_dates"]


def test_strict_optimizer(source, monkeypatch, tmp_path):
    from kronos_optimization import ticker
    seed(monkeypatch)
    monkeypatch.setattr(mb, "read_rows", lambda *a: pytest.fail("Manual CSV read"))
    with pytest.raises(RuntimeError, match="64 consecutive"):
        ticker.optimize("TEST", "Auto", "2026-06-01", "2026-09-30", "2026-10-01",
                        "2026-12-23", trials=3, device="cpu", root=tmp_path)


def test_too_many_or_old_gaps(source, capsys):
    source.loc[source.index[-7:-1], "close"] = float("nan")
    assert not load().attrs["manual_dates"]
    assert "at most 5" in capsys.readouterr().out
    source["close"] = 100.
    source.iloc[-70, source.columns.get_loc("close")] = float("nan")
    assert load().index[-1] == END


def test_split(source, monkeypatch):
    import tkinter.messagebox
    messages = []
    monkeypatch.setattr(tkinter.messagebox, "showwarning", lambda title, msg: messages.append(msg))
    source.at[GAP, "stock splits"] = 2.
    assert not load().attrs["manual_dates"]
    assert "split" in messages[0]


def test_saved_value_revalidated_and_replaced(source, tmp_path, monkeypatch):
    seed(monkeypatch)
    path = tmp_path / "manual_data/TEST.csv"
    rows = mb.read_rows(path)
    rows[GAP.date()]["volume"] = "0"
    mb.save_rows(path, rows)
    assert not spy.load_history("TEST", forecast_profile="us_general")[0].attrs["manual_dates"]
    seed(monkeypatch)
    assert len(pd.read_csv(path)) == 1


def test_missing_last_session_and_batch_cancel(source, monkeypatch, tmp_path):
    source.loc[END, "close"] = float("nan")
    seen = []

    def ask(ticker, day, before, after):
        seen.append(day)
        assert after.empty
        if day == END:
            assert before.index[-1] == GAP
            return None
        return ENTRY

    monkeypatch.setattr(mb, "ask_bar", ask)
    history = load()
    assert seen == [GAP, END]
    assert history.index[-1] == pd.Timestamp("2026-12-21")
    assert not (tmp_path / "manual_data/TEST.csv").exists()


def test_atomic_save_preserves_existing_on_failure(source, monkeypatch, tmp_path):
    seed(monkeypatch)
    path = tmp_path / "manual_data/TEST.csv"
    first = path.read_bytes()

    def fail(*args):
        raise PermissionError("locked")

    monkeypatch.setattr(mb.os, "replace", fail)
    with pytest.raises(PermissionError):
        mb.save_rows(path, {})
    assert path.read_bytes() == first
    assert list(path.parent.iterdir()) == [path]


def test_no_manual_in_backtests(source, monkeypatch, tmp_path):
    from types import SimpleNamespace
    seed(monkeypatch)
    seen = []

    def daily(model, history, *args):
        assert history.index[-1] < GAP
        seen.append("daily")

    def forecast(model, history, *args):
        assert history.at[GAP, "quote"] == 102
        seen.append("forecast")

    monkeypatch.setattr(spy, "load_predictor", lambda *a, **kw: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(spy, "backtest_daily", daily)
    monkeypatch.setattr(spy, "save_forecast", forecast)
    monkeypatch.setattr(sys, "argv", ["prediction_equity.py", "TEST", "--no-show"])
    spy.main(equity_output=tmp_path)
    assert seen == ["daily", "forecast"]
