import json

import numpy as np
import pandas as pd
import pytest
import yaml

import lightgbm_model as lg
import prediction_lightgbm as app
from kronos_optimization import ticker as opt

CONFIG = yaml.safe_load((app.MARKET_DIR / "configs/lightgbm.yaml").read_text())


@pytest.fixture
def bars():
    n = 900
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(.0003, .01, n)))
    opened = close * np.exp(rng.normal(0, .003, n))
    return pd.DataFrame(dict(open=opened, high=np.maximum(opened, close) * 1.004,
                             low=np.minimum(opened, close) * .996, close=close,
                             volume=1e6 * np.exp(rng.normal(0, .2, n)), quote=close * 2),
                        index=pd.bdate_range("2021-01-04", periods=n))


def test_features_are_causal_and_complete(bars):
    full = lg.build_features(bars)
    assert np.isfinite(full.iloc[lg.WARMUP - 1:]).all().all()
    pd.testing.assert_frame_equal(full.iloc[:700], lg.build_features(bars.iloc[:700]))


def test_training_uses_only_matured_labels(bars, monkeypatch):
    seen = {}
    train = lg.lgb.train

    def spy(params, dataset, **kwargs):
        seen.update(x=dataset.data, y=dataset.label)
        return train(params, dataset, **kwargs)
    monkeypatch.setattr(lg.lgb, "train", spy)
    lg.Forecaster(CONFIG).predict(bars, 15)
    n = len(bars) - lg.WARMUP          # Origins with at least one matured label
    assert len(seen["y"]) == n * 15 - 15 * 14 // 2
    assert seen["x"][-1, -1] == 1 and set(seen["x"][:, -1]) == set(range(1, 16))
    scale = np.log(bars.close).diff().rolling(20).std().iloc[-2]
    assert seen["y"][-1] == pytest.approx(np.log(bars.close.iloc[-1] / bars.close.iloc[-2]) / scale)


def test_future_prices_do_not_change_forecasts(bars):
    model, idx = lg.Forecaster(CONFIG), np.array([700, 750])
    before = lg.forecast_origins(model, bars, idx)
    changed = bars.copy()
    changed.iloc[751:] *= 3
    np.testing.assert_array_equal(before, lg.forecast_origins(model, changed, idx))
    np.testing.assert_array_equal(lg.drift_origins(bars, idx), lg.drift_origins(changed, idx))
    context, forecast = lg.predict_sessions(model, changed, changed.index[751:771])
    assert context.index[-1] == bars.index[750] and len(forecast) == 20
    _, shorter = lg.predict_sessions(model, bars, bars.index[751:756])
    np.testing.assert_allclose(shorter.close, bars.quote.iloc[750] * (1 + before[0, 1, :5]))


def test_learns_a_predictable_series(bars):
    # Alternate 20-session up and down regimes, which momentum features can identify.
    drift = np.where(np.arange(len(bars)) // 20 % 2, .01, -.01)
    close = 100 * np.exp(np.cumsum(drift + np.random.default_rng(1).normal(0, .002, len(bars))))
    data = bars.assign(open=close, high=close * 1.001, low=close * .999, close=close, quote=close)
    idx = np.arange(700, 860, 8)
    truth = close[idx[:, None] + np.arange(1, 16)] / close[idx, None] - 1
    assert opt.loss(truth, lg.forecast_origins(lg.Forecaster(CONFIG), data, idx)).mean() < .5


def test_evaluation_matches_kronos_dates_and_loss(bars, tmp_path, monkeypatch):
    calls = []

    def kronos(data, idx, *args):
        calls.append(idx)
        return np.zeros((2, len(idx), 15))
    monkeypatch.setattr(app, "kronos_forecast", kronos)
    dates = [str(bars.index[i].date()) for i in (600, 699, 700, 780)]
    scores = app.evaluate(lg.Forecaster(CONFIG), bars, "TEST", *dates[2:], 5, tmp_path / "run", True)
    np.testing.assert_array_equal(calls[0], opt.plan(bars.index, *dates, 0, 5, 128)[1])
    assert scores["zero"] == 1 and scores["kronos"] == pytest.approx(1) and np.isfinite(scores).all()
    assert json.loads((tmp_path / "run/scores.json").read_text())["loss"] == scores.to_dict()


def test_short_history_is_rejected(bars):
    with pytest.raises(RuntimeError, match="consecutive daily bars"):
        lg.Forecaster(CONFIG).predict(bars.iloc[:400], 15)
