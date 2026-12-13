import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# v4.0 OPTION A BACKTEST: ALL-WEATHER CORE
# Compares v3.0 (SHV-only defense) vs.
# v4.0 (Dynamic GLD + TLT + SHV defense)
# ==========================================

START_DATE = "2018-06-01"  # Extra buffer for 200-day SMA warm-up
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

    # Weekly rebalance on Fridays (weekday == 4) to match live bot cadence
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
                    # v3.0 Baseline: 100% of defensive core goes to SHV
                    target_weights["SHV"] = 0.70
                else:
                    # v4.0 All-Weather: Rank SHV, GLD, TLT by 60-day momentum
                    # Require asset to be above its own 50-day SMA (or fall back to SHV)
                    valid_havens = []
                    for h in SAFE_HAVENS:
                        if h == "SHV":
                            valid_havens.append((mom60.loc[date, h], h))
                        elif prices.loc[date, h] > sma50.loc[date, h]:
                            valid_havens.append((mom60.loc[date, h], h))
                    valid_havens.sort(reverse=True)
                    best_haven = valid_havens[0][1]
                    target_weights[best_haven] = 0.70

            # 2. SATELLITE ALLOCATION (30%) - Top 3 Momentum + Inverse Volatility
            # Scaled down by 50% in bear regimes (matching v3.0 defensive posture)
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

            # Park any unused satellite budget into the active defensive asset
            if unused_sat > 0:
                if use_all_weather and not voo_bull:
                    target_weights[best_haven] += unused_sat
                else:
                    target_weights["SHV"] += unused_sat

            # Apply transaction costs on turnover
            turnover = sum(
                abs(target_weights[t] - current_weights[t]) for t in ALL_TICKERS
            )
            portfolio_val *= 1.0 - (turnover * TX_COST)
            current_weights = target_weights

        equity_curve.append((date, portfolio_val))

    df_eq = pd.DataFrame(equity_curve, columns=["Date", "Equity"]).set_index("Date")
    return df_eq


def compute_metrics(df_eq):
    daily_rets = df_eq["Equity"].pct_change().dropna()
    years = (df_eq.index[-1] - df_eq.index[0]).days / 365.25
    cagr = (df_eq["Equity"].iloc[-1] / INITIAL_CAPITAL) ** (1.0 / years) - 1.0
    sharpe = (daily_rets.mean() / daily_rets.std()) * np.sqrt(252)
    rolling_max = df_eq["Equity"].cummax()
    max_dd = ((df_eq["Equity"] - rolling_max) / rolling_max).min()
    final_val = df_eq["Equity"].iloc[-1]
    return {
        "Final Value": f"${final_val:,.2f}",
        "CAGR": f"{cagr * 100:.2f}%",
        "Sharpe Ratio": f"{sharpe:.2f}",
        "Max Drawdown": f"{max_dd * 100:.2f}%",
    }


if __name__ == "__main__":
    prices = fetch_data()

    eq_v3 = run_strategy(prices, use_all_weather=False)
    eq_v4 = run_strategy(prices, use_all_weather=True)

    m_v3 = compute_metrics(eq_v3)
    m_v4 = compute_metrics(eq_v4)

    summary = pd.DataFrame([m_v3, m_v4], index=["v3.0 (SHV Defense)", "v4.0 (GLD+TLT+SHV)"])
    print("\n================ BACKTEST RESULTS (2019-2026) ================")
    print(summary.to_string())
    print("==============================================================\n")
