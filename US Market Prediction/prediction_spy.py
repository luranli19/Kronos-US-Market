"""Backtest 54 weeks of SPY closes and forecast the next 15 trading sessions."""

import argparse
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import torch
import yfinance as yf
import yaml
from huggingface_hub import snapshot_download

MARKET_DIR = Path(__file__).resolve().parent
from kronos_optimization.engine import REVISIONS, adjusted, normalize, predictor as cached_predictor, tokenizer, validate


OUTPUT_DIR = MARKET_DIR / "output" / "SPY"
DAILY_HORIZON = 15
COLUMNS = ["open", "high", "low", "close", "volume"]


def load_parameters(profile):
    path = MARKET_DIR / "configs" / f"kronos_{profile}.yaml"
    params = yaml.safe_load(path.read_text(encoding="utf-8"))["parameters"]
    validate(params)
    return params


def ticker_parameters(profile, ticker, cutoff, root=None):
    path = (root or MARKET_DIR) / "configs" / "optimized" / f"{ticker}.yaml"
    if path.is_file():
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if doc["ticker"] != ticker:
            raise ValueError(f"Ticker mismatch in {path}")
        if pd.Timestamp(doc["optimized_through"]) <= pd.Timestamp(cutoff):
            validate(doc["parameters"])
            if not re.fullmatch(r"[0-9-]+", str(doc["run"])):
                raise ValueError(f"Invalid run ID in {path}")
            return doc["parameters"], f"optimized/{doc['run']}"
        print(f"Using default profile because {ticker} optimization ends after the forecast origin.")
    return load_parameters(profile), profile


def validated_history(ticker, history, sessions, lookback):
    """Keep the contiguous clean suffix without bridging gaps or inventing prices."""
    fields = COLUMNS + ["dividends"]
    if "capital gains" in history:
        fields.append("capital gains")
    bars = history.reindex(sessions)[fields].apply(pd.to_numeric, errors="coerce")
    prices = bars[COLUMNS[:4]]
    bad = (~np.isfinite(bars).all(axis=1) | (bars[COLUMNS] <= 0).any(axis=1)
           | (bars.high < prices.max(axis=1)) | (bars.low > prices.min(axis=1)))
    if bad.iloc[-1] and (~bad).any():
        last_valid = bars.index[~bad][-1]
        print(f"WARNING: {ticker} incomplete or invalid through {sessions[-1].date()}. "
              f"Last valid close is {last_valid.date()}. No prices were filled.")
        bars = bars.loc[:last_valid]
        bad = bad.loc[:last_valid]
    if bad.any():
        date = bars.index[bad][-1]
        detail = bars.loc[date].to_dict() if date in history.index else "missing session"
        bars = bars.loc[bars.index > date]
        print(f"{ticker}: invalid daily bar on {date.date()} ({detail}). "
              f"Using only the {len(bars)} consecutive sessions after it.")
    if len(bars) < lookback:
        raise RuntimeError(f"{ticker} needs {lookback} consecutive valid sessions through "
                           f"{sessions[-1].date()}, found {len(bars)}. Check the daily data source.")
    return bars


def parse_date(value):
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            date = datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
        if date > pd.Timestamp.now(tz="America/New_York").date():
            raise argparse.ArgumentTypeError("Choose today or an earlier date in New York.")
        return date
    raise argparse.ArgumentTypeError("Use MM/DD/YYYY or YYYY-MM-DD.")


def choose_date(ticker):
    from tkinter import Tk, messagebox, simpledialog

    root = Tk()
    root.withdraw()
    try:
        while True:
            value = simpledialog.askstring(
                f"{ticker} forecast date", "Enter a date in New York time (MM/DD/YYYY or YYYY-MM-DD).\nThe forecast covers the next 15 trading sessions after that date.",
                initialvalue=pd.Timestamp.now(tz="America/New_York").strftime("%m/%d/%Y"), parent=root)
            if value is None:
                return None
            try:
                return parse_date(value)
            except argparse.ArgumentTypeError as exc:
                messagebox.showerror("Invalid date", str(exc), parent=root)
    finally:
        root.destroy()


def load_history(ticker, offline=False, lookback=64, as_of=None):
    if offline:
        cache = MARKET_DIR / "optimization_data" / f"{ticker}.parquet"
        if not cache.is_file():
            raise FileNotFoundError(f"No cached daily bars for {ticker}: {cache}")
        history = pd.read_parquet(cache)
        print(f"Offline daily bars: {cache}")
    else:
        end = (as_of + timedelta(days=1)).isoformat() if as_of else None
        history = yf.Ticker(ticker).history(start="2015-01-01", end=end, interval="1d", auto_adjust=False, actions=True)
    if history.empty:
        raise RuntimeError(f"No daily bars for {ticker}.")
    history = normalize(history).drop(columns=["adj close"], errors="ignore")

    now = pd.Timestamp.now(tz="UTC")
    today = as_of or now.tz_convert("America/New_York").date()
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(
        start_date=min(today - timedelta(days=800), history.index[0].date()),
        end_date=today + timedelta(days=45),
    )
    completed = schedule.index[(schedule["market_close"] <= now) & (schedule.index <= pd.Timestamp(today))]
    latest_available = completed.intersection(history.index)
    if latest_available.empty:
        raise RuntimeError(f"No {ticker} bars for completed sessions.")
    last_bar = latest_available[-1]
    if last_bar < completed[-1]:
        print(
            f"Latest complete {ticker} bar is {last_bar.date()}. "
            f"The exchange has completed sessions through {completed[-1].date()}."
        )
    sessions = completed[(completed >= latest_available[0]) & (completed <= last_bar)]
    bars = validated_history(ticker, history, sessions, lookback)
    # Use the study's causal total-return index. Keep the units for display.
    data = adjusted(bars)
    data["quote"] = bars.close
    data["volume_scale"] = bars.volume.iloc[0] / 1e6
    return data, schedule


def load_predictor(params, device=None, offline=False):
    name = params["model"]
    for key in (name, tokenizer(name)):
        try:
            snapshot_download("NeoQuasar/" + key, revision=REVISIONS[key], local_files_only=True)
        except FileNotFoundError:
            if offline:
                raise
            snapshot_download("NeoQuasar/" + key, revision=REVISIONS[key])
    return cached_predictor(name, device)


@torch.inference_mode()
def predict_sessions(predictor, history, future, params):
    lookback = params["lookback"]
    context = history.loc[history.index < future[0]].tail(lookback)
    if len(context) < lookback:
        raise RuntimeError(f"Fewer than {lookback} complete daily bars before {future[0].date()}.")
    torch.manual_seed(42)
    forecast = predictor.predict_batch(
        [context[COLUMNS]], [context.index.to_series()], [pd.Series(future)],
        pred_len=len(future),
        T=params["temperature"], top_k=params["top_k"], top_p=params["top_p"],
        sample_count=params["sample_count"],
        verbose=False,
    )[0].astype(float)
    price_scale = context.quote.iloc[-1] / context.close.iloc[-1]
    volume_scale = context.volume_scale.iloc[-1]
    forecast[COLUMNS[:4]] *= price_scale
    forecast["volume"] *= volume_scale
    forecast["amount"] *= price_scale * volume_scale
    forecast.index.name = "date"
    return context, forecast


def plot_weekly_backtest(results, output, ticker, pyplot, label="Kronos"):
    dates = results["week_close_date"]
    prior_close = results["baseline_close"]
    series = [
        ("Actual", results["actual_close"], "#263547", "-"),
        (label, results["predicted_close"], "#0079a8", "--"),
    ]
    figure = pyplot.figure(figsize=(12, 7), layout="constrained")
    price_axis, move_axis = figure.subplots(2, 1, sharex=True)
    for name, close, color, linestyle in series:
        price_axis.plot(dates, close, label=name, color=color, linestyle=linestyle)
        move = 100 * (close / prior_close - 1)
        move_axis.plot(dates, move, color=color, linestyle=linestyle, marker=".", markersize=4)

    figure.suptitle(f"{ticker} weekly backtest · {len(results)} weeks", fontsize=16)
    price_axis.set_ylabel("Week-end total-return equivalent ($)")
    price_axis.legend(loc="upper left", frameon=False, ncols=2)
    move_axis.axhline(0, linewidth=0.8, color="#89939e")
    move_axis.set_ylabel("Move from prior close (%)")
    move_axis.set_xlabel("Last trading session of the week")
    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    move_axis.xaxis.set_major_locator(locator)
    move_axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for axis in (price_axis, move_axis):
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output, dpi=160)


def forecast_sessions(calendar, last, cutoff):
    # Generate intervening sessions in sequence, including today's unfinished bar.
    targets = calendar[calendar > cutoff][:DAILY_HORIZON]
    if len(targets) != DAILY_HORIZON:
        raise ValueError("Insufficient future NYSE sessions.")
    sessions = calendar[(calendar > last) & (calendar <= targets[-1])]
    if len(sessions) > 2 * DAILY_HORIZON:
        raise ValueError("History is more than 15 sessions behind the requested date. Refresh daily bars.")
    return sessions


def save_forecast(predictor, history, sessions, output, ticker, pyplot, params, cutoff,
                  predict=predict_sessions, label="Kronos"):
    context, forecast = predict(predictor, history, sessions, params)
    forecast = forecast.loc[forecast.index > cutoff].copy()
    forecast["requested_date"] = cutoff.date()
    forecast["last_observed"] = context.index[-1].date()
    forecast.to_csv(output)
    title = f"{ticker} · 15 sessions after {cutoff.date()} · last close {context.index[-1].date()}"
    print(f"\n{title}")
    print(f"Last complete {ticker} bar used: {context.index[-1].date()}")
    print(forecast[[c for c in COLUMNS if c in forecast]].to_string(float_format=lambda value: f"{value:.2f}"))

    figure, axis = pyplot.subplots(figsize=(10, 5), layout="constrained")
    actual = context["quote"].tail(20)
    projected = pd.concat([actual.tail(1), forecast["close"]])
    axis.plot(actual.index, actual, color="#263547", label="Actual close")
    axis.plot(projected.index, projected, color="#0079a8", linestyle="--", marker="o",
              markersize=4, label=f"{label} total-return equivalent")
    axis.axvline(actual.index[-1], color="#89939e", linewidth=0.8)
    axis.set(title=title, xlabel="Trading date", ylabel="Close ($)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    chart = output.with_suffix(".png")
    figure.savefig(chart, dpi=160)
    print(f"Saved {output.resolve()}")
    print(f"Saved {chart.resolve()}")


def backtest_weekly(predictor, history, weeks, output, ticker, pyplot, params,
                    predict=predict_sessions, label="Kronos"):
    completed = [week.index for _, week in weeks if week.index[-1] <= history.index[-1]]
    if len(completed) < 54:
        raise RuntimeError(f"The {ticker} history does not cover 54 completed trading weeks.")
    rows = []
    for sessions in completed[-54:]:
        if sessions[-1] not in history.index:
            raise RuntimeError(f"Missing actual {ticker} closing bar for {sessions[-1].date()}.")
        context, forecast = predict(predictor, history, sessions, params)
        baseline = context.quote.iloc[-1]
        rows.append({
            "week_start": sessions[0],
            "week_close_date": sessions[-1],
            "sessions": len(sessions),
            "as_of": context.index[-1],
            "baseline_close": baseline,
            "predicted_close": forecast["close"].iloc[-1],
            "actual_close": baseline * history.at[sessions[-1], "close"] / context.close.iloc[-1],
            "quoted_close": history.at[sessions[-1], "quote"],
        })
        if len(rows) % 9 == 0:
            print(f"Scored {len(rows)}/54 weeks.", flush=True)

    results = pd.DataFrame(rows)
    results["model_error"] = results["predicted_close"] - results["actual_close"]
    results["baseline_error"] = results["baseline_close"] - results["actual_close"]
    results.to_csv(output, index=False)
    chart = output.with_suffix(".png")
    plot_weekly_backtest(results, chart, ticker, pyplot, label)
    actual_move = results["actual_close"] - results["baseline_close"]
    predicted_move = results["predicted_close"] - results["baseline_close"]
    direction = ((actual_move * predicted_move > 0) | ((actual_move == 0) & (predicted_move == 0))).mean()
    print(f"Week-end closes: {results['week_close_date'].iloc[0].date()} through "
          f"{results['week_close_date'].iloc[-1].date()}")
    for name, column in [(label, "model_error"), ("Carry-forward", "baseline_error")]:
        errors = results[column]
        print(f"{name}: MAE ${errors.abs().mean():.2f}, "
              f"RMSE ${(errors.pow(2).mean()) ** 0.5:.2f}, "
              f"MAPE {(errors.abs() / results['actual_close']).mean():.2%}")
    print(f"{label} direction accuracy: {direction:.2%}")
    print(f"Always-up direction accuracy: {(actual_move > 0).mean():.2%}")
    wins = (results["model_error"].abs() < results["baseline_error"].abs()).sum()
    print(f"{label} had the lower absolute error in {wins}/{len(results)} weeks.")
    print(f"Saved {output.resolve()}")
    print(f"Saved {chart.resolve()}")


def run_directory(base, history, schedule, as_of, cutoff, offline):
    """Separate dated, offline and stale runs so they never overwrite a current forecast."""
    if as_of:
        base = base / "as_of" / as_of.isoformat()
    if offline:
        base = base / "offline" / str(history.index[-1].date())
    elif history.index[-1] < schedule.index[(schedule.market_close <= pd.Timestamp.now(tz="UTC")) &
                                            (schedule.index <= (cutoff if as_of else schedule.index[-1]))][-1]:
        base = base / "stale" / str(history.index[-1].date())
    base.mkdir(parents=True, exist_ok=True)
    return base


def choose_ticker():
    from tkinter import Tk, messagebox, simpledialog

    root = Tk()
    root.withdraw()
    try:
        while True:
            ticker = simpledialog.askstring(
                "Equity Prediction", "Enter a US ticker (e.g. AAPL or BRK-B):", parent=root,
            )
            if ticker is None:
                return None
            ticker = ticker.strip().upper()
            if re.fullmatch(r"[A-Z0-9]+(?:[-.][A-Z0-9]+)*", ticker):
                return ticker
            messagebox.showerror("Invalid ticker", "Enter a ticker such as AAPL or BRK-B.", parent=root)
    finally:
        root.destroy()


def main(equity_output=None, profile="us_general"):
    parser = argparse.ArgumentParser(
        description=__doc__ if equity_output is None else
        "Backtest 54 weeks and forecast the next 15 trading sessions for a US equity."
    )
    if equity_output is not None:
        parser.add_argument("ticker", nargs="?", help="Yahoo Finance ticker, such as AAPL or BRK-B.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backtest", action="store_true", help="Run only the 54-week backtest.")
    mode.add_argument("--forecast-only", action="store_true", help="Run only the 15-session forecast.")
    parser.add_argument("--no-show", action="store_true", help="Save charts without opening windows.")
    parser.add_argument("--offline", action="store_true",
                        help="Use cached daily bars and weights. Save in the offline folder.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0 or mps")
    parser.add_argument("--as-of", type=parse_date, help="Forecast after MM/DD/YYYY or YYYY-MM-DD (New York).")
    args = parser.parse_args()
    ticker = "SPY"
    output_dir = OUTPUT_DIR
    if equity_output is not None:
        if args.ticker is None and args.no_show:
            parser.error("--no-show requires a ticker argument, for example AAPL.")
        ticker = args.ticker.strip().upper() if args.ticker is not None else choose_ticker()
        if ticker is None:
            return
        if not re.fullmatch(r"[A-Z0-9]+(?:[-.][A-Z0-9]+)*", ticker):
            parser.error("Enter a Yahoo Finance ticker such as AAPL or BRK-B.")
        output_dir = equity_output / ticker

    if args.as_of is None and not args.no_show and not args.backtest:
        args.as_of = choose_date(ticker)
        if args.as_of is None:
            return

    from matplotlib import pyplot

    if args.no_show:
        pyplot.switch_backend("Agg")

    if ticker == "SPY":
        profile = "spy_optimized"
    print(f"Loading completed daily bars for {ticker}.")
    history, schedule = load_history(ticker, offline=args.offline, lookback=16, as_of=args.as_of)
    cutoff = pd.Timestamp(args.as_of) if args.as_of else history.index[-1]
    params, selected = ticker_parameters(profile, ticker, history.index[-1])
    output_dir = run_directory(output_dir / selected, history, schedule, args.as_of, cutoff, args.offline)
    file_prefix = ticker.lower()
    predictor = load_predictor(params, None if args.device == "auto" else args.device, offline=args.offline)
    print(f"Forecast profile {selected}: {params}. Prices are total-return equivalents.")
    print(f"Kronos device: {predictor.device}")
    if not args.forecast_only:
        weeks = list(schedule.groupby(schedule.index.to_period("W-SUN")))
        weekly_params = params
        if selected != profile:
            complete = [d for _, d in weeks if d.index[-1] <= history.index[-1]]
            first = complete[-54].index[0] if len(complete) >= 54 else history.index[0]
            weekly_params, weekly_name = ticker_parameters(profile, ticker, history.index[history.index < first][-1] if history.index[0] < first else first - pd.Timedelta(days=1))
            print(f"Weekly comparison profile: {weekly_name}")
        eligible = [dates for _, dates in weeks if dates.index[-1] <= history.index[-1]
                    and len(history) >= weekly_params["lookback"]
                    and dates.index[0] > history.index[weekly_params["lookback"] - 1]]
        if len(eligible) < 54:
            message = f"{ticker}: only {len(eligible)} complete weeks with sufficient context for the 54-week backtest."
            if args.backtest:
                parser.error(message)
            print(message, "Skipping backtest and running forecast only.")
        else:
            backtest_weekly(
                load_predictor(weekly_params, predictor.device, args.offline) if weekly_params["model"] != params["model"] else predictor,
                history, weeks, output_dir / f"{file_prefix}_weekly_backtest.csv",
                ticker, pyplot, weekly_params,
            )
    if not args.backtest:
        daily = forecast_sessions(schedule.index, history.index[-1], cutoff)
        if len(daily) > DAILY_HORIZON:
            print(f"Projecting {len(daily)-DAILY_HORIZON} intervening session(s) before the displayed forecast.")
        save_forecast(
            predictor, history, daily, output_dir / f"{file_prefix}_forecast.csv",
            ticker, pyplot, params, cutoff,
        )
    if not args.no_show:
        pyplot.show()


if __name__ == "__main__":
    main()
