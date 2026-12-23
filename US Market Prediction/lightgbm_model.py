"""Direct multi-horizon LightGBM forecasts from one ticker's completed daily bars."""
import lightgbm as lgb
import numpy as np
import pandas as pd

WARMUP = 121  # Bars needed before every feature is defined


def build_features(data):
    """Scale-free features. Row t uses bars up to and including t only."""
    close, volume = data.close, data.volume
    step = np.log(close).diff()
    vol = step.rolling(20).std()
    span = np.log(data.high / data.low)
    out = {f"return_{n}": np.log(close).diff(n) for n in (1, 2, 5, 10, 20, 60, 120)}
    out.update({f"ma_gap_{n}": close / close.rolling(n).mean() - 1 for n in (10, 50, 100)})
    gain = step.clip(lower=0).rolling(14).mean()
    move = step.abs().rolling(14).mean()
    out.update(
        volatility_5=step.rolling(5).std(), volatility_20=vol, volatility_60=step.rolling(60).std(),
        range_1=span, range_20=span.rolling(20).mean(),
        overnight=np.log(data.open / close.shift()),
        close_location=((close - data.low) / (data.high - data.low)).where(data.high > data.low, .5),
        up_share_14=(gain / move).where(move > 0, .5),
        drawdown_60=close / close.rolling(60).max() - 1,
        volume_ratio_1=np.log(volume / volume.rolling(20).mean()),
        volume_ratio_5=np.log(volume.rolling(5).mean() / volume.rolling(60).mean()),
    )
    return pd.DataFrame(out, index=data.index)


def _matrix(features, positions, horizons):
    x = features.to_numpy()[positions]
    return np.column_stack([np.repeat(x, len(horizons), axis=0), np.tile(horizons, len(positions))])


class Forecaster:
    """Refit at each origin on labels that had already matured by that origin."""

    def __init__(self, config):
        self.config = config
        self.min_bars = WARMUP + config["min_origins"] + 15

    def predict(self, data, steps):
        """Return expected log returns for 1..steps sessions after the last bar in data."""
        if len(data) < self.min_bars:
            raise RuntimeError(f"LightGBM needs {self.min_bars} consecutive daily bars, found {len(data)}.")
        features = build_features(data)
        # The floor keeps halted or constant prices from producing a zero scale.
        scale = features.volatility_20.clip(lower=1e-4).to_numpy()
        price = np.log(data.close.to_numpy())
        horizons = np.arange(1, steps + 1)
        last = len(data) - 1
        origins = np.repeat(np.arange(WARMUP - 1, last), steps)
        ahead = np.tile(horizons, last - WARMUP + 1)
        mature = origins + ahead <= last
        i, h = origins[mature], ahead[mature]
        target = (price[i + h] - price[i]) / (scale[i] * np.sqrt(h))
        x = _matrix(features, np.arange(WARMUP - 1, last), horizons)[mature]
        names = list(features) + ["horizon"]
        model = lgb.train(self.config["parameters"], lgb.Dataset(x, target, feature_name=names),
                          num_boost_round=self.config["rounds"])
        return model.predict(_matrix(features, [last], horizons)) * scale[last] * np.sqrt(horizons)


def predict_sessions(forecaster, history, future, params=None):
    """Match prediction_spy.predict_sessions, with a close-only forecast."""
    context = history.loc[history.index < future[0]]
    returns = forecaster.predict(context, max(15, len(future)))[:len(future)]
    forecast = pd.DataFrame({"close": context.quote.iloc[-1] * np.exp(returns)},
                            index=pd.DatetimeIndex(future, name="date"))
    return context, forecast


def forecast_origins(forecaster, data, idx):
    """Simple returns for 15 sessions after each origin, shaped like Kronos: (1, origins, 15)."""
    return np.stack([np.expm1(forecaster.predict(data.iloc[:i + 1], 15)) for i in idx])[None]


def drift_origins(data, idx):
    """Expanding mean of daily log returns, known at each origin."""
    price = np.log(data.close.to_numpy())
    return np.stack([np.expm1((price[i] - price[0]) / i * np.arange(1, 16)) for i in idx])[None]
