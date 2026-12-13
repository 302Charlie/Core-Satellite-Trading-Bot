import os
import csv
from datetime import datetime
from zoneinfo import ZoneInfo

EQUITY_FILE = "equity_history.csv"
TRADES_FILE = "trade_log.csv"

def log_session(regime: str, equity: float, cash: float, holdings: dict, trades: list):
    """
    Appends daily portfolio snapshot to equity_history.csv and executed orders to trade_log.csv.
    holdings: dict like {'VOO': 0.70, 'NVDA': 0.12}
    trades: list of dicts [{'ticker': 'NVDA', 'side': 'BUY', 'qty': 2.5, 'price': 142.10}, ...]
    """
    now_est = datetime.now(ZoneInfo("America/New_York"))
    date_str = now_est.strftime("%Y-%m-%d")
    time_str = now_est.strftime("%H:%M:%S")

    # 1. Log Daily Equity Snapshot
    equity_exists = os.path.isfile(EQUITY_FILE)
    with open(EQUITY_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not equity_exists:
            writer.writerow(["Date", "Time_EST", "Regime", "Portfolio_Equity", "Cash", "Holdings"])
        holdings_str = ", ".join(f"{k}:{v:.1%}" for k, v in holdings.items()) if holdings else "NONE"
        writer.writerow([date_str, time_str, regime, round(equity, 2), round(cash, 2), holdings_str])

    # 2. Log Executed Trades (if any occurred today)
    if trades:
        trades_exists = os.path.isfile(TRADES_FILE)
        with open(TRADES_FILE, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not trades_exists:
                writer.writerow(["Date", "Time_EST", "Regime", "Ticker", "Side", "Qty", "Price", "Notional_USD"])
            for t in trades:
                qty = float(t.get("qty", 0))
                price = float(t.get("price", 0))
                writer.writerow([
                    date_str,
                    time_str,
                    regime,
                    t.get("ticker", ""),
                    t.get("side", "").upper(),
                    round(qty, 6),
                    round(price, 2),
                    round(qty * price, 2),
                ])
