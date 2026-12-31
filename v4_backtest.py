import os
import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import namedtuple

from strategy import ALL_SYMBOLS, CORE_SYMBOL, VOLATILITY_SYMBOL, select_targets, build_weights, needs_trade

START_DATE = "2018-01-01"
EVAL_START = "2019-01-01"
INITIAL_CAPITAL = 100000.0
TX_COST = 0.0005          # 5 bps per dollar traded
LOOKBACK_BARS = 233       # about the 340 calendar days the live bot fetches
CHART_FILE = "scout_backtest_chart.png"
Bar = namedtuple("Bar", "high low close volume")

VARIANTS = {
    "All rules": {},
    "No VIXY breaker": {"vixy_breaker": False},
    "No ATR stops": {"atr_stops": False},
    "No volume filter": {"volume_filter": False},
    "Test version": {"volume_filter": False, "atr_stops": False},
    "No scouts": {"scouts": False},   # scout 15% stays in cash
}


def fetch_data():
    print(f"Downloading {len(ALL_SYMBOLS)} tickers...")
    raw = yf.download(ALL_SYMBOLS, start=START_DATE, auto_adjust=True, progress=False)
    if raw.empty or raw["Close"][CORE_SYMBOL].dropna().empty:
        raise RuntimeError("Price download failed: no VOO data.")
    dates = raw["Close"][CORE_SYMBOL].dropna().index
    history = {}
    for sym in ALL_SYMBOLS:
        frame = pd.DataFrame({
            "high": raw["High"][sym], "low": raw["Low"][sym],
            "close": raw["Close"][sym], "volume": raw["Volume"][sym],
        }).dropna()
        if frame.empty:
            print(f"Warning: no data for {sym}")
        history[sym] = (frame.index, [Bar(*row) for row in frame.itertuples(index=False)])
    return dates, history


def run_strategy(dates, history, rules):
    """Each day: signals from prior completed bars, fills at that day's close."""
    cash = INITIAL_CAPITAL
    shares = {s: 0.0 for s in ALL_SYMBOLS}
    last_price = {s: 0.0 for s in ALL_SYMBOLS}
    curve = []

    for date in dates:
        bars, today = {}, {}
        for sym, (index, rows) in history.items():
            end = index.searchsorted(date)                       # excludes today
            bars[sym] = rows[max(0, end - LOOKBACK_BARS):end]
            if end < len(index) and index[end] == date:
                today[sym] = last_price[sym] = rows[end].close
        if date < pd.Timestamp(EVAL_START):
            continue

        equity = cash + sum(shares[s] * last_price[s] for s in ALL_SYMBOLS)
        selection = select_targets(bars, lambda s: today.get(s, 0.0), rules)
        weights, _ = build_weights(selection)

        buys = {}
        for sym in ALL_SYMBOLS:
            if sym == VOLATILITY_SYMBOL or sym not in today:
                continue
            current = shares[sym] * today[sym]
            if not needs_trade(weights[sym], current / equity):
                continue
            diff = equity * weights[sym] - current
            if diff < -10:
                value = current if weights[sym] == 0 else -diff
                shares[sym] -= value / today[sym]
                cash += value * (1 - TX_COST)
            elif diff > 10:
                buys[sym] = diff

        wanted = sum(buys.values())
        scale = min(1.0, max(cash, 0.0) * 0.995 / wanted) if wanted > 0 else 0.0
        for sym, value in buys.items():
            value *= scale
            shares[sym] += value / today[sym]
            cash -= value * (1 + TX_COST)

        curve.append((date, cash + sum(shares[s] * last_price[s] for s in ALL_SYMBOLS)))

    return pd.Series(dict(curve))


def benchmark(dates, history):
    index, rows = history[CORE_SYMBOL]
    closes = pd.Series([b.close for b in rows], index=index).loc[EVAL_START:]
    return closes / closes.iloc[0] * INITIAL_CAPITAL


def compute_metrics(equity):
    daily = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return {
        "final": equity.iloc[-1],
        "cagr": ((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1) * 100,
        "sharpe": daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0.0,
        "max_dd": ((equity - equity.cummax()) / equity.cummax()).min() * 100,
    }


def yearly_table(curves):
    """Return and worst drop for each calendar year."""
    names = {"All rules": "All rules", "No volume filter": "No vol filt", "Test version": "Test version", "Buy & hold VOO": "VOO"}
    lines = ["Year  " + "".join(f"{n:>15}" for n in names.values())]
    for year in sorted(set(curves["All rules"].index.year)):
        row = f"{year}  "
        for key in names:
            curve = curves[key]
            prior = curve[curve.index.year < year]
            part = curve[curve.index.year == year]
            if not prior.empty:
                part = pd.concat([prior.iloc[-1:], part])
            ret = (part.iloc[-1] / part.iloc[0] - 1) * 100
            drop = ((part - part.cummax()) / part.cummax()).min() * 100
            row += f"{ret:>7.1f}/{drop:>6.1f}%"
        lines.append(row)
    return "Return / worst drop by year\n" + "\n".join(lines)


def save_chart(curves, filename=CHART_FILE):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, curve in curves.items():
        ax.plot(curve.index, curve.values, label=name, linewidth=1.6)
    ax.set_title("Backtest: live rules, one switched off at a time", fontweight="bold")
    ax.set_ylabel("Portfolio Value ($)")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def send_to_discord(table, chart_path=CHART_FILE):
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not webhook_url:
        print("DISCORD_WEBHOOK_URL not set; skipping Discord notification.")
        return
    with open(chart_path, "rb") as f:
        payload = {"content": f"**Backtest: rule comparison**\n```\n{table}\n```"}
        files = {
            "payload_json": (None, json.dumps(payload), "application/json"),
            "file": (chart_path, f, "image/png"),
        }
        resp = requests.post(webhook_url, files=files, timeout=20)
        print(f"Discord response status: {resp.status_code}")


if __name__ == "__main__":
    dates, history = fetch_data()
    curves = {name: run_strategy(dates, history, rules) for name, rules in VARIANTS.items()}
    curves["Buy & hold VOO"] = benchmark(dates, history)

    lines = [f"{'Variant':<18}{'CAGR':>8}{'Sharpe':>8}{'MaxDD':>8}"]
    for name, curve in curves.items():
        m = compute_metrics(curve)
        lines.append(f"{name:<18}{m['cagr']:>7.1f}%{m['sharpe']:>8.2f}{m['max_dd']:>7.1f}%")
    table = "\n".join(lines) + "\n\n" + yearly_table(curves)
    print(table)
    save_chart(curves)
    send_to_discord(table)
