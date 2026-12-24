"""Backtest weekly and 15-session SPY forecasts, then forecast the next 15 trading sessions."""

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
DAILY_ORIGINS = 18
SCORED_HORIZONS = [1, 3, 5, 10, 15]
UNTUNED = "untuned"
COLUMNS = ["open", "high", "low", "close", "volume"]


def load_parameters(profile):
    path = MARKET_DIR / "configs" / f"kronos_{profile}.yaml"
    params = yaml.safe_load(path.read_text(encoding="utf-8"))["parameters"]
    validate(params)
    return params


def default_parameters(profile, cutoff):
    """Return the built-in profile, or the original settings if it was selected on later data."""
    doc = yaml.safe_load((MARKET_DIR / "configs" / f"kronos_{profile}.yaml").read_text(encoding="utf-8"))
    selected_through = pd.Timestamp(doc["validation"][1])
    if selected_through <= pd.Timestamp(cutoff):
        if doc["objective"] >= 1:
            print(f"WARNING: {profile} scored {doc['objective']:.3f} during selection, worse than an "
                  "unchanged price (1.000), and has no held-out test on individual stocks.")
        return load_parameters(profile), profile
    print(f"Using the original untuned settings because {profile} was selected on data through "
          f"{selected_through.date()}, after the forecast origin {pd.Timestamp(cutoff).date()}.")
    study = yaml.safe_load((MARKET_DIR / "configs" / "kronos_optimization.yaml").read_text(encoding="utf-8"))
    validate(study["baseline"])
    return study["baseline"], UNTUNED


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
        print(f"Skipping the {ticker} profile because its optimization ends after the forecast origin.")
    return default_parameters(profile, cutoff)


def checked_bars(history, sessions):
    fields = COLUMNS + ["dividends"]
    fields.extend(c for c in ("capital gains", "stock splits") if c in history)
    bars = history.reindex(sessions)[fields].apply(pd.to_numeric, errors="coerce")
    prices = bars[COLUMNS[:4]]
    bad = (~np.isfinite(bars).all(axis=1) | (bars[COLUMNS] <= 0).any(axis=1)
           | (bars.high < prices.max(axis=1)) | (bars.low > prices.min(axis=1)))
    return bars, bad


def retry_gaps(ticker, history, sessions, splits=None):
    """Retry recent daily gaps once, requiring agreement on the surrounding bars."""
    bars, bad = checked_bars(history, sessions)
    # Limit retries to the longest built-in context, retaining earlier overlap for verification.
    gaps = bad[bad].index.intersection(sessions[-128:])
    if gaps.empty:
        return history
    window = sessions[max(0, sessions.get_loc(gaps[0]) - 4):sessions.get_loc(gaps[-1]) + 5]
    print(f"{ticker}: retrying missing or invalid daily bars: {list(gaps.strftime('%Y-%m-%d'))}")
    try:
        raw = yf.Ticker(ticker).history(
            start=window[0].date().isoformat(), end=(window[-1].date() + timedelta(days=1)).isoformat(),
            interval="1d", auto_adjust=False, actions=True, keepna=True)
    except Exception as exc:
        print(f"WARNING: {ticker} daily retry failed: {exc}")
        return history
    if raw is None or raw.empty:
        print(f"WARNING: {ticker} daily retry returned no rows.")
        return history
    fresh = normalize(raw)
    if splits is not None and "stock splits" in fresh:
        splits.update(fresh.index[fresh["stock splits"].fillna(0) != 0].intersection(window))
    if set(fresh.columns).intersection({"capital gains", "stock splits"}) - set(bars.columns):
        print(f"WARNING: {ticker} retry rejected: inconsistent corporate action fields.")
        return history
    fresh = fresh.reindex(index=window, columns=bars.columns)
    retry, invalid = checked_bars(fresh, window)
    overlap = window[~bad.loc[window]]
    if (overlap.empty or invalid.loc[overlap].any()
            or (gaps[0] > sessions[0] and overlap[0] >= gaps[0])
            or not np.allclose(retry.loc[overlap, COLUMNS[:4]], bars.loc[overlap, COLUMNS[:4]],
                               rtol=1e-6, atol=0)
            or not np.allclose(retry.loc[overlap, "volume"], bars.loc[overlap, "volume"],
                               rtol=1e-3, atol=0)):
        print(f"WARNING: {ticker} retry rejected: missing or inconsistent overlapping OHLC/volume.")
        return history
    added = gaps[~invalid.loc[gaps]]
    if added.empty:
        return history
    print(f"{ticker}: recovered {list(added.strftime('%Y-%m-%d'))}")
    return pd.concat([history.drop(index=added, errors="ignore"), retry.loc[added]]).sort_index()


def forecast_history(ticker, history, sessions, profile):
    """Select a complete block without crossing a gap or using a later profile."""
    bars, bad = checked_bars(history, sessions)
    valid = bars.index[~bad]
    end = len(bars)
    while end:
        while end and bad.iloc[end - 1]:
            end -= 1
        if not end:
            break
        last = bars.index[end - 1]
        params, selected = ticker_parameters(profile, ticker, last)
        gaps = bars.index[:end][bad.iloc[:end]]
        start = bars.index.get_loc(gaps[-1]) + 1 if len(gaps) else 0
        if end - start >= params["lookback"]:
            if end < len(bars):
                missing = bars.index[end:][bad.iloc[end:]]
                print(f"WARNING: {ticker} missing or invalid sessions {list(missing.strftime('%Y-%m-%d'))}; "
                      f"last close used {last.date()}; unused valid bars "
                      f"{list(valid[valid > last].strftime('%Y-%m-%d'))}; "
                      f"projecting {len(bars) - end} extra completed session(s).")
            return bars.iloc[start:end], params, selected
        if not start:
            break
        end = start - 1
    raise RuntimeError(f"{ticker}: no consecutive valid history long enough for the selected lookback.")


def validated_history(ticker, history, sessions, lookback):
    """Keep the contiguous clean suffix without bridging gaps or inventing prices."""
    bars, bad = checked_bars(history, sessions)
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


def current_utc():
    return pd.Timestamp.now(tz="UTC")


def completed_sessions(schedule, cutoff, now):
    return schedule.index[(schedule["market_close"] <= now) & (schedule.index <= pd.Timestamp(cutoff))]


def load_history(ticker, offline=False, lookback=64, as_of=None, *, forecast_profile=None, now=None,
                 prompt_manual=False, allow_manual=True):
    if offline:
        cache = MARKET_DIR / "optimization_data" / f"{ticker}.parquet"
        if not cache.is_file():
            raise FileNotFoundError(f"No cached daily bars for {ticker}: {cache}")
        history = pd.read_parquet(cache)
        print(f"Offline daily bars: {cache}")
    else:
        end = (as_of + timedelta(days=1)).isoformat() if as_of else None
        history = yf.Ticker(ticker).history(
            start="2015-01-01", end=end, interval="1d", auto_adjust=False, actions=True,
            keepna=forecast_profile is not None)
    if history.empty:
        raise RuntimeError(f"No daily bars for {ticker}.")
    history = normalize(history).drop(columns=["adj close"], errors="ignore")

    now = current_utc() if now is None else now
    today = as_of or now.tz_convert("America/New_York").date()
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(
        start_date=min(today - timedelta(days=800), history.index[0].date()),
        end_date=today + timedelta(days=45),
    )
    completed = completed_sessions(schedule, today, now)
    latest_available = completed.intersection(history.index)
    if latest_available.empty:
        raise RuntimeError(f"No {ticker} bars for completed sessions.")
    if offline and forecast_profile is not None and as_of is None:
        # Anchor before selecting a continuous block. A gap may move only the observation date.
        _, bad = checked_bars(history, latest_available)
        valid = latest_available[~bad]
        if valid.empty:
            raise RuntimeError(f"No valid completed daily bars in the {ticker} cache.")
        completed = completed[completed <= valid[-1]]
        latest_available = valid
    last_bar = latest_available[-1]
    if last_bar < completed[-1]:
        print(
            f"Latest complete {ticker} bar is {last_bar.date()}. "
            f"The exchange has completed sessions through {completed[-1].date()}."
        )
    sessions = completed[(completed >= latest_available[0]) & (completed <= last_bar)]
    manual_dates = []
    if forecast_profile is None:
        bars = validated_history(ticker, history, sessions, lookback)
    else:
        sessions = completed[completed >= latest_available[0]]
        history = history.loc[history.index.isin(sessions)]
        if not offline:
            splits = set()
            if "stock splits" in history:
                splits.update(history.index[history["stock splits"].fillna(0) != 0])
            history = retry_gaps(ticker, history, sessions, splits)
            if allow_manual:
                from manual_bars import supplement

                path = MARKET_DIR / "manual_data" / f"{ticker}.csv"
                raw, bad = checked_bars(history, sessions)
                if path.is_file() or (prompt_manual and bad.any()):
                    latest, _ = ticker_parameters(forecast_profile, ticker, sessions[-1])
                    history, manual_dates = supplement(
                        ticker, path, raw, bad, latest["lookback"], prompt_manual, splits)
        bars, params, selected = forecast_history(ticker, history, sessions, forecast_profile)
        cutoff = pd.Timestamp(as_of) if as_of else completed[-1]
        daily = forecast_sessions(schedule.index, bars.index[-1], cutoff)
    # Use the study's causal total-return index. Keep the units for display.
    data = adjusted(bars)
    data["quote"] = bars.close
    data["volume_scale"] = bars.volume.iloc[0] / 1e6
    if forecast_profile is not None:
        data.attrs["manual_dates"] = sorted(set(manual_dates).intersection(data.index))
        return data, schedule, params, selected, cutoff, daily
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


def plot_weekly_backtest(results, output, ticker, pyplot):
    dates = results["week_close_date"]
    prior_close = results["baseline_close"]
    series = [
        ("Actual", results["actual_close"], "#263547", "-"),
        ("Kronos", results["predicted_close"], "#0079a8", "--"),
    ]
    figure = pyplot.figure(figsize=(12, 7), layout="constrained")
    price_axis, move_axis = figure.subplots(2, 1, sharex=True)
    for label, close, color, linestyle in series:
        price_axis.plot(dates, close, label=label, color=color, linestyle=linestyle)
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


def save_forecast(predictor, history, sessions, output, ticker, pyplot, params, cutoff, errors=None):
    context, forecast = predict_sessions(predictor, history, sessions, params)
    last_close = context.quote.iloc[-1]
    forecast["baseline_close"] = last_close
    if errors is not None:
        # Errors are indexed by sessions since the last observed close. Steps past 15 stay empty.
        steps = np.arange(1, len(forecast) + 1)
        for name, q in [("close_low", 0.1), ("close_high", 0.9)]:
            offset = errors.quantile(q).reindex(steps).to_numpy()
            forecast[name] = forecast["close"] + last_close * offset
    forecast = forecast.loc[forecast.index > cutoff].copy()
    forecast["requested_date"] = cutoff.date()
    forecast["last_observed"] = context.index[-1].date()
    used = history.attrs.get("manual_dates", [])
    forecast["manual_sessions"] = ";".join(str(day.date()) for day in used if day in context.index)
    forecast.to_csv(output)
    title = f"{ticker} · 15 sessions after {cutoff.date()} · last close {context.index[-1].date()}"
    if forecast["manual_sessions"].iloc[0]:
        title += " · manual data"
        print(f"Manual sessions used: {forecast['manual_sessions'].iloc[0]}")
    print(f"\n{title}")
    print(f"Last complete {ticker} bar used: {context.index[-1].date()}")
    shown = COLUMNS + [c for c in ("close_low", "close_high") if c in forecast]
    print(forecast[shown].to_string(float_format=lambda value: f"{value:.2f}"))
    print(f"Unchanged-price baseline: {last_close:.2f}")
    if errors is None:
        print("No error range: these settings were not checked by a 15-session backtest in this run.")
    else:
        print(f"close_low and close_high add the 10th to 90th percentile of {len(errors)} past errors. "
              "This is a rough range from a small sample.")

    figure, axis = pyplot.subplots(figsize=(10, 5), layout="constrained")
    actual = context["quote"].tail(20)
    projected = pd.concat([actual.tail(1), forecast["close"]])
    axis.plot(actual.index, actual, color="#263547", label="Actual close")
    axis.plot(projected.index, projected, color="#0079a8", linestyle="--", marker="o",
              markersize=4, label="Kronos total-return equivalent")
    axis.axhline(last_close, color="#89939e", linewidth=0.8, linestyle=":", label="Unchanged price")
    if errors is not None:
        axis.fill_between(forecast.index, forecast["close_low"], forecast["close_high"],
                          color="#0079a8", alpha=0.15, linewidth=0, label="10–90% of past errors")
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


def daily_origins(length):
    """Latest non-overlapping origins whose 15 target sessions have all been observed."""
    return list(range(length - 1 - DAILY_HORIZON, -1, -DAILY_HORIZON))[:DAILY_ORIGINS][::-1]


def backtest_daily(predictor, history, origins, output, ticker, params):
    """Score every step of past 15-session forecasts. Returns actual minus predicted returns."""
    close = history.close.to_numpy()
    rows = []
    for i in origins:
        future = history.index[i + 1:i + 1 + DAILY_HORIZON]
        context, forecast = predict_sessions(predictor, history, future, params)
        predicted = forecast["close"].to_numpy() / context.quote.iloc[-1] - 1
        actual = close[i + 1:i + 1 + DAILY_HORIZON] / close[i] - 1
        for h in range(DAILY_HORIZON):
            rows.append(dict(origin=history.index[i], horizon=h + 1, session=future[h],
                             predicted_return=predicted[h], actual_return=actual[h]))
    results = pd.DataFrame(rows)
    results["model_error"] = results.actual_return - results.predicted_return
    results.to_csv(output, index=False)
    mse = results.assign(model=results.model_error ** 2, zero=results.actual_return ** 2).groupby("horizon")[["model", "zero"]].mean()
    table = pd.DataFrame({"Kronos RMSE %": 100 * mse.model ** 0.5, "Unchanged RMSE %": 100 * mse.zero ** 0.5,
                          "loss": mse.model / mse.zero}).loc[SCORED_HORIZONS]
    score = table.loss.mean()
    print(f"\n{ticker} 15-session backtest: {len(origins)} non-overlapping forecasts, "
          f"{history.index[origins[0]].date()} through {history.index[origins[-1] + DAILY_HORIZON].date()}")
    print(table.to_string(float_format=lambda value: f"{value:.3f}"))
    verdict = "better than" if score < 1 else "NOT better than"
    print(f"Average loss {score:.3f} (unchanged price = 1.000): {verdict} an unchanged price. "
          "Small sample, so treat differences with caution.")
    print(f"Saved {output.resolve()}")
    return results.pivot(index="origin", columns="horizon", values="model_error")


def backtest_weekly(predictor, history, weeks, output, ticker, pyplot, params):
    completed = [week.index for _, week in weeks if week.index[-1] <= history.index[-1]]
    if len(completed) < 54:
        raise RuntimeError(f"The {ticker} history does not cover 54 completed trading weeks.")
    rows = []
    for sessions in completed[-54:]:
        if sessions[-1] not in history.index:
            raise RuntimeError(f"Missing actual {ticker} closing bar for {sessions[-1].date()}.")
        context, forecast = predict_sessions(predictor, history, sessions, params)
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
    plot_weekly_backtest(results, chart, ticker, pyplot)
    actual_move = results["actual_close"] - results["baseline_close"]
    predicted_move = results["predicted_close"] - results["baseline_close"]
    direction = ((actual_move * predicted_move > 0) | ((actual_move == 0) & (predicted_move == 0))).mean()
    print(f"Week-end closes: {results['week_close_date'].iloc[0].date()} through "
          f"{results['week_close_date'].iloc[-1].date()}")
    for name, column in [("Kronos", "model_error"), ("Carry-forward", "baseline_error")]:
        errors = results[column]
        print(f"{name}: MAE ${errors.abs().mean():.2f}, "
              f"RMSE ${(errors.pow(2).mean()) ** 0.5:.2f}, "
              f"MAPE {(errors.abs() / results['actual_close']).mean():.2%}")
    print(f"Kronos direction accuracy: {direction:.2%}")
    print(f"Always-up direction accuracy: {(actual_move > 0).mean():.2%}")
    wins = (results["model_error"].abs() < results["baseline_error"].abs()).sum()
    print(f"Kronos had the lower absolute error in {wins}/{len(results)} weeks.")
    print(f"Saved {output.resolve()}")
    print(f"Saved {chart.resolve()}")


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
    mode.add_argument("--backtest", action="store_true", help="Run only the 54-week and 15-session backtests.")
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

    if args.as_of is None and not args.offline and not args.no_show and not args.backtest:
        args.as_of = choose_date(ticker)
        if args.as_of is None:
            return

    from matplotlib import pyplot

    if args.no_show:
        pyplot.switch_backend("Agg")

    if ticker == "SPY":
        profile = "spy_optimized"
    print(f"Loading completed daily bars for {ticker}.")
    now = current_utc()
    history, schedule, params, selected, cutoff, daily = load_history(
        ticker, offline=args.offline, as_of=args.as_of, forecast_profile=profile, now=now,
        prompt_manual=not args.no_show, allow_manual=not args.backtest)
    output_dir = output_dir / selected
    if args.as_of:
        output_dir = output_dir / "as_of" / args.as_of.isoformat()
    if args.offline:
        output_dir = output_dir / "offline" / str(history.index[-1].date())
    if history.index[-1] < completed_sessions(schedule, cutoff, now)[-1]:
        output_dir = output_dir / "stale" / str(history.index[-1].date())
    output_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = ticker.lower()
    predictor = load_predictor(params, None if args.device == "auto" else args.device, offline=args.offline)
    print(f"Forecast profile {selected}: {params}. Prices are total-return equivalents.")
    print(f"Kronos device: {predictor.device}")
    forecast_data = history
    if history.attrs.get("manual_dates") and not args.forecast_only:
        # Earlier adjusted rows depend only on earlier Yahoo observations.
        first_manual = history.attrs["manual_dates"][0]
        history = history.loc[history.index < first_manual]
        print(f"Backtests exclude manual data and stop before {first_manual.date()}.")
    if not args.forecast_only and not history.empty:
        weeks = list(schedule.groupby(schedule.index.to_period("W-SUN")))
        # Use settings that were already available at the first backtest origin.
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
    errors = None
    if not args.forecast_only:
        origins = daily_origins(len(history))
        if origins:
            daily_params, daily_name = ticker_parameters(profile, ticker, history.index[origins[0]])
            origins = [i for i in origins if i >= daily_params["lookback"] - 1]
        if len(origins) < 10:
            print(f"{ticker}: too little history for the 15-session backtest. Skipping it.")
        else:
            print(f"15-session comparison profile: {daily_name}")
            errors = backtest_daily(
                load_predictor(daily_params, predictor.device, args.offline) if daily_params["model"] != params["model"] else predictor,
                history, origins, output_dir / f"{file_prefix}_15day_backtest.csv", ticker, daily_params,
            )
            if daily_params != params:
                errors = None
    if not args.backtest:
        if len(daily) > DAILY_HORIZON:
            print(f"Projecting {len(daily)-DAILY_HORIZON} intervening session(s) before the displayed forecast.")
        save_forecast(
            predictor, forecast_data, daily, output_dir / f"{file_prefix}_forecast.csv",
            ticker, pyplot, params, cutoff, errors,
        )
    if not args.no_show:
        pyplot.show()


if __name__ == "__main__":
    main()
