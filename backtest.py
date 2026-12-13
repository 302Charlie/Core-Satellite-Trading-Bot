import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

CORE_SYMBOL = "VOO"
SAFE_HAVEN_SYMBOL = "SHV"
VOLATILITY_SYMBOL = "VIXY"
SATELLITE_SYMBOLS = ["NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "AVGO"]
ALL_SYMBOLS = [CORE_SYMBOL, SAFE_HAVEN_SYMBOL, VOLATILITY_SYMBOL] + SATELLITE_SYMBOLS

START_DATE = "2019-01-01"
INITIAL_CAPITAL = 100000.0
SMA_WINDOW = 200
MOMENTUM_WINDOW = 63
ATR_WINDOW = 14
ATR_STOP_MULTIPLIER = 2.5
TOP_N_SATELLITES = 3
CORE_TARGET_WEIGHT = 0.70
SATELLITE_BASE_WEIGHT = 0.30
CHART_FILE = "backtest_results.png"


def send_discord(message: str, image_path: str = None):
    if not DISCORD_WEBHOOK_URL:
        print("DISCORD_WEBHOOK_URL not set.")
        return
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as img:
            requests.post(
                DISCORD_WEBHOOK_URL,
                data={"content": message},
                files={"file": (os.path.basename(image_path), img, "image/png")},
                timeout=20
            )
    else:
        requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=10)


def compute_metrics(equity_series: pd.Series) -> dict:
    total_ret = (equity_series.iloc[-1] / equity_series.iloc[0] - 1.0) * 100
    years = (equity_series.index[-1] - equity_series.index[0]).days / 365.25
    cagr = ((equity_series.iloc[-1] / equity_series.iloc[0]) ** (1 / years) - 1.0) * 100
    daily_rets = equity_series.pct_change().dropna()
    sharpe = (daily_rets.mean() / daily_rets.std()) * np.sqrt(252) if daily_rets.std() > 0 else 0.0
    rolling_max = equity_series.cummax()
    max_dd = ((equity_series - rolling_max) / rolling_max).min() * 100
    return {
        "final": equity_series.iloc[-1],
        "total_ret": total_ret,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd
    }


def run_backtest():
    print("Downloading historical daily data...")
    raw = yf.download(ALL_SYMBOLS, start=START_DATE, auto_adjust=True, progress=False)
    closes = raw["Close"].ffill().dropna()
    highs = raw["High"].ffill().reindex(closes.index)
    lows = raw["Low"].ffill().reindex(closes.index)

    # Precompute 200-day SMAs, 63-day momentum, 20-day VIXY SMA, and 14-day ATR stops
    sma200 = closes.rolling(SMA_WINDOW).mean()
    mom63 = closes.pct_change(MOMENTUM_WINDOW)
    vixy_sma20 = closes[VOLATILITY_SYMBOL].rolling(20).mean()

    atr_stops = pd.DataFrame(index=closes.index, columns=SATELLITE_SYMBOLS, dtype=float)
    for sym in SATELLITE_SYMBOLS:
        prev_close = closes[sym].shift(1)
        tr = pd.concat([
            highs[sym] - lows[sym],
            (highs[sym] - prev_close).abs(),
            (lows[sym] - prev_close).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(ATR_WINDOW).mean()
        peak14 = highs[sym].rolling(ATR_WINDOW).max()
        atr_stops[sym] = peak14 - (ATR_STOP_MULTIPLIER * atr)

    daily_returns = closes.pct_change().fillna(0.0)
    dates = closes.index[SMA_WINDOW:]

    bot_equity = [INITIAL_CAPITAL]
    voo_equity = [INITIAL_CAPITAL]
    current_weights = {sym: 0.0 for sym in ALL_SYMBOLS}

    for i in range(len(dates) - 1):
        today = dates[i]
        tomorrow = dates[i + 1]

        # Rebalance weekly (every 5 trading days) or immediately if an ATR stop triggers
        triggered_stop = any(
            current_weights[sym] > 0 and closes.loc[today, sym] < atr_stops.loc[today, sym]
            for sym in SATELLITE_SYMBOLS
        )

        if i % 5 == 0 or triggered_stop:
            new_weights = {sym: 0.0 for sym in ALL_SYMBOLS}

            # 1. VIXY Circuit Breaker
            if closes.loc[today, VOLATILITY_SYMBOL] > vixy_sma20.loc[today] * 1.20:
                sat_budget = SATELLITE_BASE_WEIGHT * 0.50
                core_budget = 1.0 - sat_budget
            else:
                sat_budget = SATELLITE_BASE_WEIGHT
                core_budget = CORE_TARGET_WEIGHT

            # 2. Core Trend Filter (VOO vs SHV Treasury Hedge)
            if closes.loc[today, CORE_SYMBOL] > sma200.loc[today, CORE_SYMBOL]:
                new_weights[CORE_SYMBOL] = core_budget
            else:
                new_weights[SAFE_HAVEN_SYMBOL] = core_budget

            # 3. Momentum Satellites above 200 SMA & above 2.5x ATR Stop
            candidates = []
            for sym in SATELLITE_SYMBOLS:
                p = closes.loc[today, sym]
                if p > sma200.loc[today, sym] and p >= atr_stops.loc[today, sym]:
                    candidates.append((sym, mom63.loc[today, sym]))

            candidates.sort(key=lambda x: x[1], reverse=True)
            top3 = candidates[:TOP_N_SATELLITES]

            if top3:
                shifted = [max(m, 0.01) + 0.15 for _, m in top3]
                total_s = sum(shifted)
                for (sym, _), sc in zip(top3, shifted):
                    new_weights[sym] = sat_budget * (sc / total_s)

            current_weights = new_weights

        # Apply next day's asset returns
        port_ret = sum(current_weights[sym] * daily_returns.loc[tomorrow, sym] for sym in ALL_SYMBOLS)
        bot_equity.append(bot_equity[-1] * (1.0 + port_ret))
        voo_equity.append(voo_equity[-1] * (1.0 + daily_returns.loc[tomorrow, CORE_SYMBOL]))

    bot_series = pd.Series(bot_equity, index=dates)
    voo_series = pd.Series(voo_equity, index=dates)

    b_stats = compute_metrics(bot_series)
    v_stats = compute_metrics(voo_series)

    # Render High-Contrast Backtest Chart
    plt.figure(figsize=(10, 5), dpi=150)
    plt.style.use("dark_background")
    plt.plot(bot_series.index, bot_series.values, linewidth=2.4, color="#00FF88", label=f"Core-Satellite v3.0 (${b_stats['final']:,.0f})")
    plt.plot(voo_series.index, voo_series.values, linewidth=1.8, linestyle="--", color="#4DA6FF", label=f"Buy & Hold VOO (${v_stats['final']:,.0f})")
    plt.title(f"Historical Stress Test ({dates[0].strftime('%Y-%m-%d')} to {dates[-1].strftime('%Y-%m-%d')})", fontsize=13, fontweight="bold")
    plt.ylabel("Portfolio Value ($)")
    plt.grid(alpha=0.2)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(CHART_FILE, facecolor="#121212", edgecolor="none")
    plt.close()

    summary = (
        f"🧪 **HISTORICAL CRASH BACKTEST (`{dates[0].strftime('%Y')}`–`{dates[-1].strftime('%Y')}`)**\n"
        f"• **Core-Satellite v3.0:** `${b_stats['final']:,.0f}` (`{b_stats['total_ret']:+.1f}%` total | `{b_stats['cagr']:.1f}%` CAGR)\n"
        f"• **Buy & Hold `VOO`:** `${v_stats['final']:,.0f}` (`{v_stats['total_ret']:+.1f}%` total | `{v_stats['cagr']:.1f}%` CAGR)\n"
        f"• **Max Drawdown (Crash Risk):** Bot **`{b_stats['max_dd']:.1f}%`** vs. VOO **`{v_stats['max_dd']:.1f}%`**\n"
        f"• **Sharpe Ratio (Risk-Adjusted):** Bot **`{b_stats['sharpe']:.2f}`** vs. VOO **`{v_stats['sharpe']:.2f}`**"
    )
    print(summary)
    send_discord(summary, CHART_FILE)


if __name__ == "__main__":
    run_backtest()
