import os
import csv
import time
import math
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed, Adjustment
from strategy import (
    ALL_SYMBOLS, CORE_SYMBOL, SAFE_HAVEN_SYMBOLS, VOLATILITY_SYMBOL,
    RSI_TRIM_LEVEL, SMA_WINDOW, select_targets, build_weights, needs_trade,
)

# ==========================================
# 1. CLOUD SECRETS & v4.5 CONFIGURATION
# ==========================================
API_KEY = os.environ.get("ALPACA_API_KEY")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

LIMIT_BUFFER = 0.002             # 0.2% limit buffer for reliable fills
RSI_PERIOD = 14                  # 14-bar (15-minute) intraday RSI
RSI_BUY_MAX = 70.0               # Pause new buys if 15m RSI > 70
VWAP_BUFFER = 1.005              # Only buy intraday if price <= VWAP * 1.005
LOG_FILE = "performance_log.csv"
CHART_FILE = "equity_curve.png"
PRICE_CACHE = {}

def send_discord(message: str, image_path: str = None):
    """Sends a formatted update (and optional chart PNG) to Discord."""
    if not DISCORD_WEBHOOK_URL:
        print("Warning: DISCORD_WEBHOOK_URL is not set.")
        return
    try:
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as img:
                response = requests.post(
                    DISCORD_WEBHOOK_URL,
                    data={"content": message},
                    files={"file": (os.path.basename(image_path), img, "image/png")},
                    timeout=15
                )
        else:
            response = requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=10)
        response.raise_for_status()
    except Exception as err:
        print(f"Discord delivery failed: {err}")

def generate_equity_chart() -> str:
    """Builds a Portfolio vs VOO return chart from performance_log.csv."""
    if not os.path.exists(LOG_FILE):
        return None
    dates, port_rets, voo_rets = [], [], []
    with open(LOG_FILE, mode="r", newline="") as f:
        for row in csv.DictReader(f):
            dates.append(row["Date"][5:])
            port_rets.append(float(row["Total_Return_Pct"].replace("%", "")))
            voo_rets.append(float(row["VOO_Return_Pct"].replace("%", "")))
    if len(dates) < 1:
        return None

    plt.figure(figsize=(8, 4), dpi=140)
    plt.style.use("dark_background")
    plt.plot(dates, port_rets, marker="o", linewidth=2.5, color="#00FF88", label="Core-Satellite v4.5 (%)")
    plt.plot(dates, voo_rets, marker="s", linewidth=2.0, linestyle="--", color="#4DA6FF", label="VOO Benchmark (%)")
    plt.axhline(0, color="#666666", linewidth=1)
    plt.title("Core-Satellite Bot v4.5 vs. S&P 500 (VOO) Cumulative Return", fontsize=12, fontweight="bold")
    plt.ylabel("Cumulative Return (%)")
    plt.grid(alpha=0.2)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(CHART_FILE)
    plt.close()
    return CHART_FILE

def get_historical_bars(data_client: StockHistoricalDataClient, symbols: list) -> dict:
    """Fetches ~340 calendar days of adjusted, completed daily bars from IEX."""
    eastern = ZoneInfo("America/New_York")
    today_et = datetime.now(eastern).date()
    start_date = datetime.now(timezone.utc) - timedelta(days=340)
    result = {}
    chunk_size = 15
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        request_params = StockBarsRequest(
            symbol_or_symbols=chunk,
            timeframe=TimeFrame.Day,
            start=start_date,
            feed=DataFeed.IEX,
            adjustment=Adjustment.ALL
        )
        bars = data_client.get_stock_bars(request_params)
        for sym in chunk:
            result[sym] = [
                b for b in bars.data.get(sym, [])
                if b.timestamp.astimezone(eastern).date() < today_et
            ]
    return result

def check_data(daily_bars: dict):
    """Stops the run if VOO history is too short to judge the trend."""
    count = len(daily_bars.get(CORE_SYMBOL, []))
    if count < SMA_WINDOW:
        raise RuntimeError(f"Data guard: only {count} {CORE_SYMBOL} bars, need {SMA_WINDOW}. No new orders placed.")

def get_intraday_indicators(data_client: StockHistoricalDataClient, symbols: list) -> dict:
    """Computes 15-minute RSI(14) and today's session VWAP for active candidate symbols."""
    start_time = datetime.now(timezone.utc) - timedelta(days=5)
    tf_15m = TimeFrame(15, TimeFrameUnit.Minute)
    request_params = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=tf_15m,
        start=start_time,
        feed=DataFeed.IEX
    )
    bars = data_client.get_stock_bars(request_params)
    today_utc = datetime.now(timezone.utc).date()
    indicators = {}

    for sym in symbols:
        sym_bars = bars.data.get(sym, [])
        if len(sym_bars) < RSI_PERIOD + 2:
            indicators[sym] = {"rsi": 50.0, "vwap": None}
            continue

        closes = [b.close for b in sym_bars[-(RSI_PERIOD + 1):]]
        gains = [max(closes[i] - closes[i - 1], 0.0) for i in range(1, len(closes))]
        losses = [max(closes[i - 1] - closes[i], 0.0) for i in range(1, len(closes))]
        avg_gain = sum(gains) / RSI_PERIOD
        avg_loss = sum(losses) / RSI_PERIOD
        rsi = 100.0 if avg_loss == 0 else 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss)))

        today_bars = [b for b in sym_bars if b.timestamp.date() == today_utc]
        cum_pv = sum(((b.high + b.low + b.close) / 3.0) * b.volume for b in today_bars)
        cum_vol = sum(b.volume for b in today_bars)
        vwap = (cum_pv / cum_vol) if cum_vol > 0 else None
        indicators[sym] = {"rsi": round(rsi, 1), "vwap": round(vwap, 2) if vwap else None}

    return indicators

def load_price_cache(data_client: StockHistoricalDataClient, symbols: list):
    """Fetches the latest IEX trade for all symbols in one request."""
    request = StockLatestTradeRequest(symbol_or_symbols=symbols, feed=DataFeed.IEX)
    trades = data_client.get_stock_latest_trade(request)
    PRICE_CACHE.clear()
    for sym, trade in trades.items():
        if trade.price > 0:
            PRICE_CACHE[sym] = round(float(trade.price), 2)

def get_latest_mid_price(data_client: StockHistoricalDataClient, symbol: str) -> float:
    """Returns the cached last trade price (name kept so callers still work)."""
    if not PRICE_CACHE:
        load_price_cache(data_client, ALL_SYMBOLS)
    price = PRICE_CACHE.get(symbol, 0.0)
    if price <= 0 and symbol in (CORE_SYMBOL, VOLATILITY_SYMBOL):
        raise RuntimeError(f"No latest price for {symbol}")
    return price

def log_performance(equity: float, cash: float, voo_price: float, active_holdings: str) -> dict:
    """Appends daily equity and benchmark comparison to performance_log.csv."""
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = []

    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="r", newline="") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r.get("Date") != today_str]

    if rows:
        start_equity = float(rows[0]["Portfolio_Equity"])
        start_voo = float(rows[0]["VOO_Price"])
        prev_equity = float(rows[-1]["Portfolio_Equity"])
    else:
        start_equity = equity
        start_voo = voo_price
        prev_equity = equity

    daily_ret = ((equity - prev_equity) / prev_equity * 100) if prev_equity > 0 else 0.0
    total_ret = ((equity - start_equity) / start_equity * 100) if start_equity > 0 else 0.0
    voo_ret = ((voo_price - start_voo) / start_voo * 100) if start_voo > 0 else 0.0
    alpha = total_ret - voo_ret

    new_row = {
        "Date": today_str,
        "Portfolio_Equity": f"{equity:.2f}",
        "Cash": f"{cash:.2f}",
        "Daily_Return_Pct": f"{daily_ret:+.2f}%",
        "Total_Return_Pct": f"{total_ret:+.2f}%",
        "VOO_Price": f"{voo_price:.2f}",
        "VOO_Return_Pct": f"{voo_ret:+.2f}%",
        "Alpha_vs_VOO_Pct": f"{alpha:+.2f}%",
        "Target_Holdings": active_holdings
    }
    rows.append(new_row)

    fieldnames = [
        "Date", "Portfolio_Equity", "Cash", "Daily_Return_Pct",
        "Total_Return_Pct", "VOO_Price", "VOO_Return_Pct",
        "Alpha_vs_VOO_Pct", "Target_Holdings"
    ]
    with open(LOG_FILE, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return new_row

def execute_orders(trading_client, sell_orders: list, buy_orders: list,
                   fill_timeout: int = 60, poll_every: int = 5) -> list:
    """Submits sells, waits for them, then sizes buys to the cash actually available."""
    executed = []
    for sym, qty, limit_price in sell_orders:
        trading_client.submit_order(LimitOrderRequest(
            symbol=sym, qty=qty, side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY, limit_price=limit_price))
        executed.append(f"SELL {qty:g} {sym} @ ${limit_price:.2f}")

    if sell_orders:
        deadline = time.monotonic() + fill_timeout
        while time.monotonic() < deadline:
            open_orders = trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
            if not any(o.side == OrderSide.SELL for o in open_orders):
                break
            time.sleep(poll_every)

    if not buy_orders:
        return executed

    budget = max(float(trading_client.get_account().cash), 0.0) * 0.995
    wanted = sum(qty * price for _, qty, price in buy_orders)
    scale = min(1.0, budget / wanted) if wanted > 0 else 0.0

    for sym, qty, limit_price in buy_orders:
        qty = math.floor(qty * scale * 10000) / 10000
        if qty < 0.01:
            continue
        trading_client.submit_order(LimitOrderRequest(
            symbol=sym, qty=qty, side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY, limit_price=limit_price))
        executed.append(f"BUY {qty:g} {sym} @ ${limit_price:.2f}")
    return executed

def run_bot():
    if not API_KEY or not SECRET_KEY:
        raise ValueError("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY in environment variables.")

    trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
    data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

    clock = trading_client.get_clock()
    account = trading_client.get_account()
    equity = float(account.equity)
    cash = float(account.cash)
    voo_now = get_latest_mid_price(data_client, CORE_SYMBOL)

    if not clock.is_open:
        stats = log_performance(equity, cash, voo_now, "Market Closed (Snapshot)")
        chart = generate_equity_chart()
        msg = (
            f"⏸️ **CORE-SATELLITE v4.5 — MARKET CLOSED**\n"
            f"• Portfolio Equity: ${equity:,.2f} ({stats['Total_Return_Pct']} total | {stats['Alpha_vs_VOO_Pct']} vs VOO)\n"
            f"• Cash: ${cash:,.2f} | VOO Price: ${voo_now:.2f}\n"
            f"• Next Market Open: {clock.next_open.strftime('%Y-%m-%d %I:%M %p %Z')}"
        )
        print(msg)
        send_discord(msg, chart)
        return

    # 2. Cancel stale open orders before evaluating
    open_orders = trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    for order in open_orders:
        trading_client.cancel_order_by_id(order.id)

    # 3. Select targets using the shared rules in strategy.py
    daily_bars = get_historical_bars(data_client, ALL_SYMBOLS)
    check_data(daily_bars)
    selection = select_targets(
        daily_bars,
        lambda sym: get_latest_mid_price(data_client, sym),
        {"volume_filter": False, "atr_stops": False},  # test version
    )
    regime_note = selection["regime_note"]
    core_status = selection["core_status"]
    selected_megas = selection["megas"]
    selected_scouts = selection["scouts"]

    # Fetch 15m Intraday Indicators only for selected candidates + active positions
    positions = trading_client.get_all_positions()
    active_syms = list(dict.fromkeys(
        [s for s, _ in selected_megas] + [s for s, _ in selected_scouts] + [p.symbol for p in positions]
    ))
    intraday = get_intraday_indicators(data_client, active_syms) if active_syms else {}

    target_weights, stop_alerts = build_weights(selection, intraday)

    # 7. Read Current Positions & Execute Fractional Rebalance
    current_values = {sym: 0.0 for sym in ALL_SYMBOLS}
    current_qtys = {sym: 0.0 for sym in ALL_SYMBOLS}
    for pos in positions:
        if pos.symbol in current_values:
            current_values[pos.symbol] = float(pos.market_value)
            current_qtys[pos.symbol] = float(pos.qty)

    skipped_notes = []
    sell_orders = []
    buy_orders = []
    projected_cash = cash

    # Last 30 minutes of the session, including daylight saving and early closes
    is_late_session = (clock.next_close - clock.timestamp) <= timedelta(minutes=30)
    core_and_havens = [CORE_SYMBOL] + SAFE_HAVEN_SYMBOLS

    for sym in ALL_SYMBOLS:
        if sym == VOLATILITY_SYMBOL:
            continue
        target_dollars = equity * target_weights[sym]
        current_dollars = current_values[sym]
        diff_dollars = target_dollars - current_dollars

        if not needs_trade(target_weights[sym], current_dollars / equity):
            continue

        price = get_latest_mid_price(data_client, sym)
        if price <= 0:
            continue

        sym_rsi = intraday.get(sym, {}).get("rsi", 50.0)
        sym_vwap = intraday.get(sym, {}).get("vwap")

        if diff_dollars < -10:
            if target_weights[sym] == 0.0:
                qty = round(current_qtys[sym], 4)
            else:
                qty = round(min(abs(diff_dollars) / price, current_qtys[sym]), 4)
            if qty >= 0.01:
                limit_price = round(price * (1 - LIMIT_BUFFER), 2)
                sell_orders.append((sym, qty, limit_price))
                projected_cash += qty * limit_price

        elif diff_dollars > 10:
            if not is_late_session and sym not in core_and_havens:
                if sym_rsi > RSI_BUY_MAX:
                    skipped_notes.append(f"{sym} paused (15m RSI {sym_rsi} > {RSI_BUY_MAX})")
                    continue
                if sym_vwap and price > sym_vwap * VWAP_BUFFER:
                    skipped_notes.append(f"{sym} paused (${price:.2f} > VWAP ${sym_vwap:.2f})")
                    continue

            buy_dollars = min(diff_dollars, projected_cash * 0.995)
            qty = round(buy_dollars / price, 4)
            if qty >= 0.01:
                limit_price = round(price * (1 + LIMIT_BUFFER), 2)
                buy_orders.append((sym, qty, limit_price))
                projected_cash -= qty * limit_price

    executed_trades = execute_orders(trading_client, sell_orders, buy_orders)

    # 8. Log Performance & Send Discord Scorecard
    active_list = [f"{s} ({round(w * 100)}%)" for s, w in target_weights.items() if w > 0]
    active_str = ", ".join(active_list) if active_list else "100% Cash"
    stats = log_performance(equity, cash, voo_now, active_str)
    chart = generate_equity_chart()

    mega_summary = ", ".join(
        f"{s} [{round(target_weights[s] * 100)}%, {round(m * 100, 1):+.1f}%]" for s, m in selected_megas
    ) or "None"
    scout_summary = ", ".join(
        f"{s} [{round(target_weights[s] * 100)}%, {round(m * 100, 1):+.1f}%]" for s, m in selected_scouts
    ) or "None (No Volume Breakouts)"

    activity_lines = executed_trades if executed_trades else ["No trades executed this check"]
    if stop_alerts:
        activity_lines.append(f"Risk Trigger: {'; '.join(stop_alerts)}")
    if skipped_notes:
        activity_lines.append(f"Intraday Filter: {'; '.join(skipped_notes)}")

    msg = (
        f"🏆 **CORE-SATELLITE v4.5 SCORECARD**\n"
        f"• **Equity:** ${equity:,.2f} ({stats['Daily_Return_Pct']} today | {stats['Total_Return_Pct']} total)\n"
        f"• **Benchmark (VOO):** {stats['VOO_Return_Pct']} | **Alpha:** {stats['Alpha_vs_VOO_Pct']}\n"
        f"• **Regime:** {regime_note} | **Core:** {core_status}\n"
        f"• **Mega Satellites (15%):** {mega_summary}\n"
        f"• **Breakout Scouts (15%):** {scout_summary}\n"
        f"• **Activity:**\n" + "\n".join(f"  • {line}" for line in activity_lines)
    )
    print(msg)
    send_discord(msg, chart)

if __name__ == "__main__":
    try:
        run_bot()
    except Exception as e:
        err_msg = f"🚨 **QUANT BOT ERROR:** {e}"
        print(err_msg)
        send_discord(err_msg)
