import os
import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# v4.5 SCOUT SCREENER BACKTEST (2019-2026)
# Compares v4.0 All-Weather vs. v4.5 Scout Sleeve
# ==========================================

START_DATE = "2018-06-01"
EVAL_START = "2019-01-01"
INITIAL_CAPITAL = 100000.0
TX_COST = 0.0005  # 5 bps slippage + spread per turnover

CORE_RISK_ON = "VOO"
SAFE_HAVENS = ["SHV", "GLD", "TLT"]
MEGA_SATELLITES = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "AVGO"]

# 30 lesser-known / mid-cap breakout candidates across tech, consumer, space, power & industrial
SCOUT_UNIVERSE = [
    "SMCI", "CELH", "ELF", "DUOL", "CAVA", "ONON", "CRWD", "NET", "DDOG", "ZS",
    "MDB", "PLTR", "SOFI", "HOOD", "AXON", "DECK", "TOST", "IOT", "GTLB", "AFRM",
    "RKLB", "ASTS", "HIMS", "FSLR", "ENPH", "VST", "CEG", "GEV", "FIX", "EME"
]

ALL_TICKERS = list(dict.fromkeys([CORE_RISK_ON] + SAFE_HAVENS + MEGA_SATELLITES + SCOUT_UNIVERSE))

def fetch_data():
    print(f"Downloading historical prices & volume for {len(ALL_TICKERS)} tickers...")
    raw = yf.download(ALL_TICKERS, start=START_DATE, auto_adjust=True, progress=False)
    prices = raw["Close"].dropna(how="all").ffill()
    volumes = raw["Volume"].dropna(how="all").fillna(0.0)
    return prices, volumes

def run_strategy(prices, volumes, use_scout=False):
    returns = prices.pct_change().fillna(0.0)
    sma200 = prices.rolling(200).mean()
    sma50 = prices.rolling(50).mean()
    mom63 = prices.pct_change(63)
    vol20 = returns.rolling(20).std()
    vol_avg5 = volumes.rolling(5).mean()
    vol_avg20 = volumes.rolling(20).mean()

    eval_dates = prices.loc[EVAL_START:].index
    portfolio_val = INITIAL_CAPITAL
    equity_curve = []
    current_weights = {t: 0.0 for t in ALL_TICKERS}

    for i, date in enumerate(eval_dates):
        if i > 0:
            daily_ret = sum(current_weights[t] * returns.loc[date, t] for t in ALL_TICKERS)
            portfolio_val *= 1.0 + daily_ret

        if date.weekday() == 4 or i == 0:
            target_weights = {t: 0.0 for t in ALL_TICKERS}

            # 1. ALL-WEATHER CORE (70%)
            voo_bull = prices.loc[date, CORE_RISK_ON] > sma200.loc[date, CORE_RISK_ON]
            if voo_bull:
                target_weights[CORE_RISK_ON] = 0.70
                best_haven = "SHV"
            else:
                valid_havens = []
                for h in SAFE_HAVENS:
                    if h == "SHV":
                        valid_havens.append((mom63.loc[date, h], h))
                    elif prices.loc[date, h] > sma50.loc[date, h]:
                        valid_havens.append((mom63.loc[date, h], h))
                valid_havens.sort(reverse=True)
                best_haven = valid_havens[0][1]
                target_weights[best_haven] = 0.70

            # 2. SATELLITE SLEEVE (30% total: 30% Mega in v4.0, or 15% Mega + 15% Scout in v4.5)
            total_sat_budget = 0.30 if voo_bull else 0.15
            unused_budget = 0.30 - total_sat_budget

            if not use_scout:
                mega_budget = total_sat_budget
                scout_budget = 0.0
                top_n_mega = 3
            else:
                mega_budget = total_sat_budget * 0.50
                scout_budget = total_sat_budget * 0.50
                top_n_mega = 2

            # Mega-Cap Momentum Selection
            mega_cands = []
            for s in MEGA_SATELLITES:
                p = prices.loc[date, s]
                if pd.notna(p) and p > sma50.loc[date, s] and mom63.loc[date, s] > 0:
                    mega_cands.append((mom63.loc[date, s], s))
            mega_cands.sort(reverse=True)
            top_megas = [s for _, s in mega_cands[:top_n_mega]]

            if top_megas:
                inv_vols = {s: 1.0 / max(vol20.loc[date, s], 0.005) for s in top_megas}
                tot_iv = sum(inv_vols.values())
                for s in top_megas:
                    target_weights[s] += mega_budget * (inv_vols[s] / tot_iv)
            else:
                unused_budget += mega_budget

            # Scout Breakout Screener Selection (Price > $15, Volume Surge >= 1.2x, Above 50 SMA)
            if use_scout and scout_budget > 0:
                scout_cands = []
                for s in SCOUT_UNIVERSE:
                    p = prices.loc[date, s]
                    v5 = vol_avg5.loc[date, s]
                    v20 = vol_avg20.loc[date, s]
                    m = mom63.loc[date, s]
                    sd = vol20.loc[date, s]
                    if (
                        pd.notna(p) and p > 15.0
                        and pd.notna(sma50.loc[date, s]) and p > sma50.loc[date, s]
                        and pd.notna(m) and m > 0.05
                        and v20 > 0 and (v5 / v20) >= 1.20
                    ):
                        risk_adj_mom = m / max(sd, 0.01)
                        scout_cands.append((risk_adj_mom, s))

                scout_cands.sort(reverse=True)
                top_scouts = [s for _, s in scout_cands[:2]]

                if top_scouts:
                    inv_vols = {s: 1.0 / max(vol20.loc[date, s], 0.008) for s in top_scouts}
                    tot_iv = sum(inv_vols.values())
                    for s in top_scouts:
                        target_weights[s] += scout_budget * (inv_vols[s] / tot_iv)
                else:
                    unused_budget += scout_budget

            # Park any unused satellite budget into active Core asset
            if unused_budget > 0:
                if voo_bull:
                    target_weights[CORE_RISK_ON] += unused_budget
                else:
                    target_weights[best_haven] += unused_budget

            turnover = sum(abs(target_weights[t] - current_weights[t]) for t in ALL_TICKERS)
            portfolio_val *= 1.0 - (turnover * TX_COST)
            current_weights = target_weights

        equity_curve.append((date, portfolio_val))

    return pd.DataFrame(equity_curve, columns=["Date", "Equity"]).set_index("Date")

def compute_metrics(df_eq):
    daily_rets = df_eq["Equity"].pct_change().dropna()
    years = (df_eq.index[-1] - df_eq.index[0]).days / 365.25
    cagr = (df_eq["Equity"].iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0
    sharpe = (daily_rets.mean() / daily_rets.std()) * np.sqrt(252)
    rolling_max = df_eq["Equity"].cummax()
    max_dd = ((df_eq["Equity"] - rolling_max) / rolling_max).min()
    return {
        "final": df_eq["Equity"].iloc[-1],
        "cagr": cagr * 100,
        "sharpe": sharpe,
        "max_dd": max_dd * 100,
    }

def save_chart(eq_v4, eq_v45, filename="scout_backtest_chart.png"):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(eq_v4.index, eq_v4["Equity"], label="v4.0 All-Weather Core", color="#8892b0", linewidth=1.8)
    ax.plot(eq_v45.index, eq_v45["Equity"], label="v4.5 + Mid-Cap Scout Screener", color="#00e676", linewidth=2.2)
    ax.set_title("Backtest Lab: v4.0 All-Weather vs. v4.5 Mid-Cap Breakout Scout (2019–2026)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Portfolio Value ($)")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

def send_to_discord(m_v4, m_v45, chart_path="scout_backtest_chart.png"):
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not webhook_url:
        print("DISCORD_WEBHOOK_URL not set; skipping Discord notification.")
        return

    wins = m_v45["sharpe"] > m_v4["sharpe"] and m_v45["cagr"] > m_v4["cagr"]
    color = 0x00E676 if wins else 0xFFA726
    verdict = "SCOUT SCREENER WINS — CONSIDER v4.5" if wins else "STICK WITH v4.0 (CLEANER SHARPE)"

    embed = {
        "title": "🔭 Backtest Lab: v4.0 vs. v4.5 Mid-Cap Breakout Scout",
        "description": f"**Verdict:** `{verdict}`\nFilters: `Price > $15` | `5d Vol >= 1.2x 20d Vol` | `Above 50 SMA`",
        "color": color,
        "fields": [
            {
                "name": "🚀 v4.0 All-Weather Baseline",
                "value": (
                    f"• **Final Value:** `${m_v4['final']:,.2f}`\n"
                    f"• **CAGR:** `{m_v4['cagr']:.2f}%`\n"
                    f"• **Sharpe Ratio:** `{m_v4['sharpe']:.2f}`\n"
                    f"• **Max Drawdown:** `{m_v4['max_dd']:.2f}%`"
                ),
                "inline": True,
            },
            {
                "name": "🔭 v4.5 + Scout Breakout Sleeve",
                "value": (
                    f"• **Final Value:** `${m_v45['final']:,.2f}`\n"
                    f"• **CAGR:** `{m_v45['cagr']:.2f}%`\n"
                    f"• **Sharpe Ratio:** `{m_v45['sharpe']:.2f}`\n"
                    f"• **Max Drawdown:** `{m_v45['max_dd']:.2f}%`"
                ),
                "inline": True,
            },
        ],
        "image": {"url": f"attachment://{chart_path}"},
    }

    with open(chart_path, "rb") as f:
        payload = {"embeds": [embed]}
        files = {
            "payload_json": (None, json.dumps(payload), "application/json"),
            "file": (chart_path, f, "image/png"),
        }
        resp = requests.post(webhook_url, files=files)
        print(f"Discord response status: {resp.status_code}")

if __name__ == "__main__":
    prices, volumes = fetch_data()
    eq_v4 = run_strategy(prices, volumes, use_scout=False)
    eq_v45 = run_strategy(prices, volumes, use_scout=True)

    m_v4 = compute_metrics(eq_v4)
    m_v45 = compute_metrics(eq_v45)

    print("\n================ SCOUT BACKTEST RESULTS (2019-2026) ================")
    print(f"v4.0  -> Final: ${m_v4['final']:,.2f} | CAGR: {m_v4['cagr']:.2f}% | Sharpe: {m_v4['sharpe']:.2f} | MaxDD: {m_v4['max_dd']:.2f}%")
    print(f"v4.5  -> Final: ${m_v45['final']:,.2f} | CAGR: {m_v45['cagr']:.2f}% | Sharpe: {m_v45['sharpe']:.2f} | MaxDD: {m_v45['max_dd']:.2f}%")
    print("====================================================================\n")
    save_chart(eq_v4, eq_v45)
    send_to_discord(m_v4, m_v45)
    m_v4 = compute_metrics(eq_v4)
    m_v45 = compute_metrics(eq_v45)

    print("\n================ SCOUT BACKTEST RESULTS (2019-2026) ================")
    print(f"v4.0  -> Final: ${m_v4['final']:,.2f} | CAGR: {m_v4['cagr']:.2f}% | Sharpe: {m_v4['sharpe']:.2f} | MaxDD: {m_v4['max_dd']:.2f}%")
    print(f"v4.5  -> Final: ${m_v45['final']:,.2f} | CAGR: {m_v45['cagr']:.2f}% | Sharpe: {m_v45['sharpe']:.2f} | MaxDD: {m_v45['max_dd']:.2f}%")
    print("====================================================================\n")

    save_chart(eq_v4, eq_v45)
    send_to_discord(m_v4, m_v45)

