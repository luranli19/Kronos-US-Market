"""Backtest 54 weeks and forecast 15 sessions for a US ticker with LightGBM."""
import argparse
import re
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from kronos_optimization.engine import write
from kronos_optimization.stages import metrics
from kronos_optimization.ticker import H, forecast as kronos_forecast, origin_indices
from lightgbm_model import Forecaster, drift_origins, forecast_origins, predict_sessions
from prediction_spy import (DAILY_HORIZON, MARKET_DIR, backtest_weekly, choose_date, choose_ticker,
                            forecast_sessions, load_history, load_parameters, parse_date, run_directory,
                            save_forecast)


def evaluate(forecaster, data, ticker, start, end, stride, output, compare_kronos=False,
             device="cpu", offline=False):
    """Score every method on the forecast dates parameter_optimization.py uses for its backtest."""
    idx = origin_indices(data.index, pd.Timestamp(start), pd.Timestamp(end), stride, forecaster.min_bars)
    close = data.close.to_numpy()
    truth = close[idx[:, None] + np.arange(1, 16)] / close[idx, None] - 1
    print(f"Scoring {len(idx)} forecast dates from {data.index[idx[0]].date()} to {data.index[idx[-1]].date()}.")
    methods = {"lightgbm": forecast_origins(forecaster, data, idx),
               "drift": drift_origins(data, idx), "zero": np.zeros_like(truth)[None]}
    if compare_kronos:
        params = load_parameters("spy_optimized" if ticker == "SPY" else "us_general")
        methods["kronos"] = kronos_forecast(data, idx, params, device, offline)
    table = pd.concat([metrics(truth, data.quote.to_numpy()[idx], values, H).assign(method=name)
                       for name, values in methods.items()])
    output.mkdir(parents=True)
    table.to_csv(output / "backtest.csv", index=False)
    np.savez_compressed(output / "predictions.npz", dates=data.index[idx].values, actual=truth, **methods)
    scores = table.groupby("method").objective.first().sort_values()
    write(output / "scores.json", dict(ticker=ticker, start=str(start), end=str(end), stride=stride,
                                       origins=len(idx), config=forecaster.config, loss=scores.to_dict()))
    print("Backtest loss (lower is better, zero return = 1)")
    print(scores.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"Saved {output.resolve()}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker", nargs="?", help="Yahoo Finance ticker, such as SPY, AAPL or BRK-B.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backtest", action="store_true", help="Run only the 54-week backtest.")
    mode.add_argument("--forecast-only", action="store_true", help="Run only the 15-session forecast.")
    mode.add_argument("--evaluate", nargs=2, type=parse_date, metavar=("START", "END"),
                      help="Score 15-session forecasts inside this period against zero return and drift.")
    parser.add_argument("--stride", type=int, default=5, help="Sessions between --evaluate forecasts.")
    parser.add_argument("--compare-kronos", action="store_true",
                        help="Also score the built-in Kronos profile on the --evaluate dates.")
    parser.add_argument("--device", default="auto", help="Kronos comparison device: auto, cpu or cuda.")
    parser.add_argument("--no-show", action="store_true", help="Save charts without opening windows.")
    parser.add_argument("--offline", action="store_true", help="Use cached daily bars and weights.")
    parser.add_argument("--as-of", type=parse_date, help="Forecast after MM/DD/YYYY or YYYY-MM-DD (New York).")
    args = parser.parse_args()
    if args.compare_kronos and not args.evaluate:
        parser.error("--compare-kronos requires --evaluate START END.")
    if args.evaluate and (args.as_of or args.evaluate[0] >= args.evaluate[1] or args.stride < 1):
        parser.error("--evaluate needs START before END, a positive --stride and no --as-of.")
    if args.ticker is None and (args.no_show or args.evaluate):
        parser.error("Supply a ticker, for example SPY.")
    ticker = args.ticker.strip().upper() if args.ticker is not None else choose_ticker()
    if ticker is None:
        return
    if not re.fullmatch(r"[A-Z0-9]+(?:[-.][A-Z0-9]+)*", ticker):
        parser.error("Enter a Yahoo Finance ticker such as AAPL or BRK-B.")
    if args.as_of is None and not (args.no_show or args.backtest or args.evaluate):
        args.as_of = choose_date(ticker)
        if args.as_of is None:
            return

    config = yaml.safe_load((MARKET_DIR / "configs" / "lightgbm.yaml").read_text(encoding="utf-8"))
    forecaster = Forecaster(config)
    print(f"Loading completed daily bars for {ticker}.")
    as_of = args.evaluate[1] if args.evaluate else args.as_of
    history, schedule = load_history(ticker, args.offline, forecaster.min_bars, as_of)
    base = MARKET_DIR / "output" / ticker / "lightgbm"
    if args.evaluate:
        expected = schedule.index[(schedule.market_close <= pd.Timestamp.now(tz="UTC")) &
                                  (schedule.index <= pd.Timestamp(as_of))][-1]
        if history.index[-1] != expected:
            parser.error(f"Daily data ends on {history.index[-1].date()}. Choose an earlier END.")
        device = args.device
        if args.compare_kronos and device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            evaluate(forecaster, history, ticker, *args.evaluate, args.stride,
                     base / "evaluate" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
                     args.compare_kronos, device, args.offline)
        except ValueError as exc:
            parser.error(str(exc))
        return

    from matplotlib import pyplot
    if args.no_show:
        pyplot.switch_backend("Agg")
    cutoff = pd.Timestamp(as_of) if as_of else history.index[-1]
    output = run_directory(base, history, schedule, as_of, cutoff, args.offline)
    if not args.forecast_only:
        weeks = list(schedule.groupby(schedule.index.to_period("W-SUN")))
        complete = [week.index for _, week in weeks if week.index[-1] <= history.index[-1]]
        first = complete[-54][0] if len(complete) >= 54 else history.index[0]
        if (history.index < first).sum() < forecaster.min_bars:
            message = f"{ticker}: insufficient history to train before the 54-week backtest."
            if args.backtest:
                parser.error(message)
            print(message, "Skipping backtest and running forecast only.")
        else:
            backtest_weekly(forecaster, history, weeks, output / f"{ticker.lower()}_weekly_backtest.csv",
                            ticker, pyplot, None, predict=predict_sessions, label="LightGBM")
    if not args.backtest:
        sessions = forecast_sessions(schedule.index, history.index[-1], cutoff)
        if len(sessions) > DAILY_HORIZON:
            print(f"Projecting {len(sessions)-DAILY_HORIZON} intervening session(s) before the displayed forecast.")
        save_forecast(forecaster, history, sessions, output / f"{ticker.lower()}_forecast.csv",
                      ticker, pyplot, None, cutoff, predict=predict_sessions, label="LightGBM")
    if not args.no_show:
        pyplot.show()


if __name__ == "__main__":
    main()
