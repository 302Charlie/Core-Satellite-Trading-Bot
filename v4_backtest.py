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
# v4.0 OPTION A BACKTEST: ALL-WEATHER CORE
# Posts scorecard & chart to #backtest-lab
# ==========================================

START_DATE = "2018-06-01"
EVAL_START = "2019-01-01"
INITIAL_CAPITAL = 100000.0
TX_COST = 0.0005  # 5 bps slippage + spread per turnover

CORE_RISK_ON = "VOO"
SAFE_HAVENS = ["SHV", "GLD", "TLT"]
SATELLITES = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA"]
ALL_TICKERS = [CORE_RISK_ON] + SAFE_HAVENS + SATELLITES


def fetch_data():
    print("Downloading historical daily closes (2018-2026)...")
    raw = yf.download(ALL_TICKERS, start=START_DATE, auto_adjust=True, progress=False)
    prices = raw["Close"].dropna(how="all").ffill()
    return prices


def run_strategy(prices, use_all_weather=False):
    returns = prices.pct_change().fillna(0.0)
    sma200 = prices.rolling(200).mean()
    sma50 = prices.rolling(50).mean()
    mom60 = prices.pct_change(60)
    vol20 = returns.rolling(20).std()

    eval_dates = prices.loc[EVAL_START:].index
    portfolio_val = INITIAL_CAPITAL
    equity_curve = []
    current_weights = {t: 0.0 for t in ALL_TICKERS}

    for i, date in enumerate(eval_dates):
        if i > 0:
            daily_ret = sum(
                current_weights[t] * returns.loc[date, t] for t in ALL_TICKERS
            )
            portfolio_val *= 1.0 + daily_ret

        if date.weekday() == 4 or i == 0:
            target_weights = {t: 0.0 for t in ALL_TICKERS}

            # 1. CORE ALLOCATION (70%)
            voo_bull = prices.loc[date, CORE_RISK_ON] > sma200.loc[date, CORE_RISK_ON]
            if voo_bull:
                target_weights[CORE_RISK_ON] = 0.70
            else:
                if not use_all_weather:
                    target_weights["SHV"] = 0.70
                else:
                    valid_havens = []
                    for h in SAFE_HAVENS:
                        if h == "SHV":
                            valid_havens.append((mom60.loc[date, h], h))
                        elif prices.loc[date, h] > sma50.loc[date, h]:
                            valid_havens.append((mom60.loc[date, h], h))
                    valid_havens.sort(reverse=True)
                    best_haven = valid_havens[0][1]
                    target_weights[best_haven] = 0.70

            # 2. SATELLITE ALLOCATION (30%)
            sat_budget = 0.30 if voo_bull else 0.15
            unused_sat = 0.30 - sat_budget

            candidates = []
            for s in SATELLITES:
                if prices.loc[date, s] > sma50.loc[date, s] and mom60.loc[date, s] > 0:
                    candidates.append((mom60.loc[date, s], s))

            candidates.sort(reverse=True)
            top_sats = [s for _, s in candidates[:3]]

            if top_sats:
                inv_vols = {
                    s: 1.0 / max(vol20.loc[date, s], 0.005) for s in top_sats
                }
                total_inv_vol = sum(inv_vols.values())
                for s in top_sats:
                    target_weights[s] = sat_budget * (inv_vols[s] / total_inv_vol)
            else:
                unused_sat += sat_budget

            if unused_sat > 0:
                if use_all_weather and not voo_bull:
                    target_weights[best_haven] += unused_sat
                else:
                    target_weights["SHV"] += unused_sat

            turnover = sum(
                abs(target_weights[t] - current_weights[t]) for t in ALL_TICKERS
            )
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
    final_val = df_eq["Equity"].iloc[-1]
    return {
        "final": final_val,
        "cagr": cagr * 100,
        "sharpe": sharpe,
        "max_dd": max_dd * 100,
    }


def save_chart(eq_v3, eq_v4, filename="v4_backtest_chart.png"):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(eq_v3.index, eq_v3["Equity"], label="v3.0 (SHV Defense)", color="#8892b0", linewidth=1.8)
    ax.plot(eq_v4.index, eq_v4["Equity"], label="v4.0 (GLD + TLT + SHV)", color="#00e676", linewidth=2.2)
    ax.set_title("Core-Satellite Backtest: v3.0 vs. v4.0 All-Weather Core (2019–2026)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Portfolio Value ($)")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def send_to_discord(m_v3, m_v4, chart_path="v4_backtest_chart.png"):
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not webhook_url:
        print("DISCORD_WEBHOOK_URL not set; skipping Discord notification.")
        return

    v4_wins = m_v4["sharpe"] >= m_v3["sharpe"] and m_v4["cagr"] >= m_v3["cagr"]
    color = 0x00E676 if v4_wins else 0xFFA726
    verdict = "PROMOTE v4.0 TO LIVE BOT" if v4_wins else "KEEP v3.0 (MIXED RESULTS)"

    embed = {
        "title": "🧪 Backtest Lab: v3.0 vs. v4.0 All-Weather Core",
        "description": f"**Verdict:** `{verdict}`\nPeriod: **2019–2026** | Starting Capital: **$100,000**",
        "color": color,
        "fields": [
            {
                "name": "🛡️ v3.0 Baseline (SHV Defense)",
                "value": (
                    f"• **Final Value:** `${m_v3['final']:,.2f}`\n"
                    f"• **CAGR:** `{m_v3['cagr']:.2f}%`\n"
                    f"• **Sharpe Ratio:** `{m_v3['sharpe']:.2f}`\n"
                    f"• **Max Drawdown:** `{m_v3['max_dd']:.2f}%`"
                ),
                "inline": True,
            },
            {
                "name": "🚀 v4.0 All-Weather (GLD+TLT+SHV)",
                "value": (
                    f"• **Final Value:** `${m_v4['final']:,.2f}`\n"
                    f"• **CAGR:** `{m_v4['cagr']:.2f}%`\n"
                    f"• **Sharpe Ratio:** `{m_v4['sharpe']:.2f}`\n"
                    f"• **Max Drawdown:** `{m_v4['max_dd']:.2f}%`"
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
    prices = fetch_data()
    eq_v3 = run_strategy(prices, use_all_weather=False)
    eq_v4 = run_strategy(prices, use_all_weather=True)

    m_v3 = compute_metrics(eq_v3)
    m_v4 = compute_metrics(eq_v4)

    print("\n================ BACKTEST RESULTS (2019-2026) ================")
    print(f"v3.0 -> Final: ${m_v3['final']:,.2f} | CAGR: {m_v3['cagr']:.2f}% | Sharpe: {m_v3['sharpe']:.2f} | MaxDD: {m_v3['max_dd']:.2f}%")
    print(f"v4.0 -> Final: ${m_v4['final']:,.2f} | CAGR: {m_v4['cagr']:.2f}% | Sharpe: {m_v4['sharpe']:.2f} | MaxDD: {m_v4['max_dd']:.2f}%")
    print("==============================================================\n")

    save_chart(eq_v3, eq_v4)
    send_to_discord(m_v3, m_v4)
