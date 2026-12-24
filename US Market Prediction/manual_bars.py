"""Local, explicitly supplied daily bars for interactive forecasts only."""
import csv
import math
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

OHLCV = ("open", "high", "low", "close", "volume")
FIELDS = (*OHLCV, "dividends")
HEADER = ("date", *FIELDS, "entered_utc", "previous_date", "previous_close")


def validate(row):
    values = {}
    for name in FIELDS:
        try:
            value = float(row[name])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Enter a number for {name}.") from None
        if not math.isfinite(value):
            raise ValueError(f"{name.title()} must be finite.")
        if name == "dividends":
            if value < 0:
                raise ValueError("Dividend cannot be negative.")
        elif value <= 0:
            raise ValueError(f"{name.title()} must be positive.")
        values[name] = value
    prices = [values[key] for key in OHLCV[:4]]
    if values["high"] < max(prices) or values["low"] > min(prices):
        raise ValueError("High and low must bracket all four prices.")
    return values


def warnings_for(values, before, after):
    notes = []
    for neighbor in (before.tail(1), after.head(1)):
        if not neighbor.empty and abs(values["close"] - neighbor.close.iloc[0]) > 0.2 * neighbor.close.iloc[0]:
            notes.append(f"Close differs by over 20% from {neighbor.index[0].date()}.")
    median = before.volume.tail(20).median()
    if not median / 5 <= values["volume"] <= median * 5:
        notes.append(f"Volume is outside 0.2 to 5 times recent median ({median:,.0f} shares).")
    return notes


def confirm_values(values, before, after, confirm):
    notes = warnings_for(values, before, after)
    return not notes or confirm("\n".join(notes + ["Save these values anyway?"]))


def ask_bar(ticker, day, before, after):
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk

    class Form(simpledialog.Dialog):
        def body(self, box):
            def label(text):
                ttk.Label(box, text=text, justify="left").pack(anchor="w", pady=3)

            label(f"{ticker}   |   {day.date()}   |   Missing daily bar")
            label("Use regular-session prices, not dividend-adjusted. Volume in shares.\n"
                  "Split days are unsupported. If a split occurred, cancel to use fallback.")
            for title, frame in (("Previous", before.tail(1)), ("Next", after.head(1))):
                if frame.empty:
                    label(f"{title}: unavailable")
                else:
                    row = frame.iloc[0]
                    details = "   ".join(f"{k.title()} {row[k]:,.8g}" for k in OHLCV)
                    label(f"{title} {row.name.date()}   {details}")
            self.entries = {}
            for name in FIELDS:
                line = ttk.Frame(box)
                line.pack(fill="x", pady=2)
                ttk.Label(line, text="Dividend per share" if name == "dividends" else name.title(),
                          width=22).pack(side="left")
                entry = ttk.Entry(line)
                entry.pack(side="left", fill="x", expand=True)
                self.entries[name] = entry
            self.entries["dividends"].insert(0, "0")
            label("OK saves this bar locally. Cancel keeps the existing fallback.")
            return self.entries["open"]

        def validate(self):
            try:
                values = validate({k: e.get() for k, e in self.entries.items()})
            except ValueError as exc:
                messagebox.showerror("Invalid bar", str(exc), parent=self)
                return False
            def confirm(message):
                return messagebox.askyesno("Confirm unusual bar", message, parent=self, default="no")

            if not confirm_values(values, before, after, confirm):
                return False
            self.result = values
            return True

    root = tk.Tk()
    root.withdraw()
    try:
        return Form(root, title=f"Manual bar - {ticker} - {day.date()}").result
    finally:
        root.destroy()


def read_rows(path):
    if not path.is_file():
        return {}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(HEADER):
            raise ValueError("Unexpected manual CSV columns")
        for row in reader:
            try:
                day = date.fromisoformat(row["date"])
                entered = datetime.fromisoformat(row["entered_utc"])
                if entered.utcoffset() != timezone.utc.utcoffset(None) or None in row:
                    raise ValueError("Expected UTC timestamp and exact fields")
                if day not in rows or entered >= datetime.fromisoformat(rows[day]["entered_utc"]):
                    rows[day] = row
            except (TypeError, ValueError) as exc:
                print(f"WARNING: ignoring malformed manual record at line {reader.line_num}: {exc}")
    return rows


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                         newline="", delete=False) as stream:
            tmp = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=HEADER)
            writer.writeheader()
            writer.writerows(rows[d] for d in sorted(rows))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def differs(value, reference):
    return abs(value - reference) > 0.001 * reference


def supplement(ticker, path, bars, bad, lookback, prompt, splits):
    """All input dates are completed sessions bounded by the request. Preserve Yahoo anchors."""
    try:
        rows = read_rows(path)
    except (OSError, csv.Error, ValueError) as exc:
        print(f"WARNING: cannot read {path}: {exc}. Using Yahoo only.")
        return bars, []
    yahoo = bars.loc[~bad]
    merged = bars.copy()
    used = []
    recent = bars.index[-lookback:]

    def insert(day, values):
        merged.loc[day, list(FIELDS)] = [values[k] for k in FIELDS]
        if "stock splits" in merged:
            merged.at[day, "stock splits"] = 0
        used.append(day)

    for day in bars.index.intersection(pd.DatetimeIndex(list(rows))):
        row = rows[day.date()]
        try:
            values = validate(row)
            if day in yahoo.index:
                if differs(values["close"], yahoo.at[day, "close"]):
                    print(f"WARNING: {ticker} {day.date()} manual close differs by over 0.1%. Using Yahoo.")
                continue
            if day not in recent or day in splits:
                continue
            anchor = pd.Timestamp(date.fromisoformat(row["previous_date"]))
            reference = float(row["previous_close"])
            if (anchor >= day or anchor not in yahoo.index or not math.isfinite(reference)
                    or reference <= 0 or differs(yahoo.at[anchor, "close"], reference)):
                raise ValueError("Yahoo previous close unavailable or changed; possible adjustment change")
            insert(day, values)
        except (KeyError, TypeError, ValueError) as exc:
            print(f"WARNING: ignoring manual {ticker} {day.date()}: {exc}")

    gaps = recent[bad.loc[recent]].difference(used)
    if not prompt or gaps.empty:
        return merged, used
    if len(gaps) > 5 or len(bars) < lookback:
        print(f"WARNING: {ticker} has {len(gaps)} gap(s) or insufficient context. "
              "Manual entry requires sufficient history and at most 5 gaps. Using fallback.")
        return merged, used
    for day in gaps:
        if day in splits or ("capital gains" in bars and pd.isna(bars.at[day, "capital gains"])):
            from tkinter import messagebox
            message = (f"{ticker} {day.date()}: split or missing capital gains information. "
                       "Manual entry is unsupported. Cancelling entry and using fallback.")
            print(f"WARNING: {message}")
            messagebox.showwarning("Manual bar unavailable", message)
            return merged, used
    original = merged.copy()
    saved = used.copy()
    pending = {}
    for day in gaps:
        previous = yahoo.loc[yahoo.index < day]
        if previous.empty:
            print(f"WARNING: no prior Yahoo close for {day.date()}. Using fallback.")
            return original, saved
        valid = merged.loc[yahoo.index.union(pd.DatetimeIndex(used))]
        entry = ask_bar(ticker, day, valid.loc[valid.index < day], valid.loc[valid.index > day])
        if entry is None:
            print(f"{ticker}: manual entry cancelled. Using fallback.")
            return original, saved
        values = validate(entry)
        pending[day.date()] = dict(date=day.date().isoformat(), **values,
            entered_utc=datetime.now(timezone.utc).isoformat(),
            previous_date=previous.index[-1].date().isoformat(), previous_close=previous.close.iloc[-1])
        insert(day, values)
    try:
        save_rows(path, {**rows, **pending})
    except OSError as exc:
        print(f"WARNING: could not save manual bars: {exc}. Using fallback.")
        return original, saved
    return merged, used
