import os
import csv
import math
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, timezone
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

# ==========================================
# 1. CLOUD SECRETS & v3.0 CONFIGURATION
# ==========================================
API_KEY = os.environ.get("ALPACA_API_KEY")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

CORE_SYMBOL = "VOO"
SAFE_HAVEN_SYMBOL = "SHV"        # Short Treasury ETF when VOO < 200 SMA
VOLATILITY_SYMBOL = "VIXY"       # Volatility spike circuit breaker
SATELLITE_SYMBOLS = ["NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "AVGO"]
ALL_SYMBOLS = [CORE_SYMBOL, SAFE_HAVEN_SYMBOL, VOLATILITY_SYMBOL] + SATELLITE_SYMBOLS

CORE_TARGET_WEIGHT = 0.70        # 70% Core (VOO or SHV)
SATELLITE_BASE_WEIGHT = 0.30     # 30% Satellite (cut to 15% if VIXY spikes)
TOP_N_SATELLITES = 3             # Hold top 3 momentum stocks
SMA_WINDOW = 200                 # 200-day trend filter
MOMENTUM_WINDOW = 63             # ~3-month momentum lookback
ATR_WINDOW = 14                  # 14-day volatility window
ATR_STOP_MULTIPLIER = 2.5        # Trailing stop = 2.5x ATR below 14-day high
REBALANCE_DRIFT_THRESHOLD = 0.02 # 2% drift tolerance before rebalancing
LIMIT_BUFFER = 0.002             # 0.2% limit buffer for reliable fills
RSI_PERIOD = 14                  # 14-bar (15-minute) intraday RSI
RSI_BUY_MAX = 70.0               # Pause new buys if 15m RSI > 70
RSI_TRIM_LEVEL = 82.0            # Trim 50% of winner if 15m RSI > 82
VWAP_BUFFER = 1.005              # Only buy intraday if price <= VWAP * 1.005
LOG_FILE = "performance_log.csv"
CHART_FILE = "equity_curve.png"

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
            dates.append(row["Date"][5:])  # MM-DD
            port_rets.append(float(row["Total_Return_Pct"].replace("%", "")))
            voo_rets.append(float(row["VOO_Return_Pct"].replace("%", "")))
    if len(dates) < 1:
        return None

    plt.figure(figsize=(8, 4), dpi=140)
    plt.style.use("dark_background")
    plt.plot(dates, port_rets, marker="o", linewidth=2.5, color="#00FF88", label="Core-Satellite Bot (%)")
    plt.plot(dates, voo_rets, marker="s", linewidth=2.0, linestyle="--", color="#4DA6FF", label="VOO Benchmark (%)")
    plt.axhline(0, color="#666666", linewidth=1)
    plt.title("Core-Satellite Bot vs. S&P 500 (VOO) Cumulative Return", fontsize=12, fontweight="bold")
    plt.ylabel("Cumulative Return (%)")
    plt.grid(alpha=0.2)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(CHART_FILE)
    plt.close()
    return CHART_FILE

def get_historical_bars(data_client: StockHistoricalDataClient, symbols: list) -> dict:
    """Fetches ~340 calendar days of daily OHLC bars using the free IEX feed."""
    start_date = datetime.now(timezone.utc) - timedelta(days=340)
    request_params = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start_date,
        feed=DataFeed.IEX
    )
    bars = data_client.get_stock_bars(request_params)
    return {sym: list(bars.data.get(sym, [])) for sym in symbols}

def compute_atr_stop(daily_bars: list) -> float:
    """Computes trailing stop price = 14-day High - (2.5 * 14-day ATR)."""
    if len(daily_bars) < ATR_WINDOW + 1:
        return 0.0
    recent = daily_bars[-(ATR_WINDOW + 1):]
    true_ranges = [
        max(recent[i].high - recent[i].low, abs(recent[i].high - recent[i - 1].close), abs(recent[i].low - recent[i - 1].close))
        for i in range(1, len(recent))
    ]
    atr = sum(true_ranges) / ATR_WINDOW
    peak_high = max(b.high for b in recent[1:])
    return round(peak_high - (ATR_STOP_MULTIPLIER * atr), 2)

def get_intraday_indicators(data_client: StockHistoricalDataClient, symbols: list) -> dict:
    """Computes 15-minute RSI(14) and today's session VWAP for each symbol."""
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

def get_latest_mid_price(data_client: StockHistoricalDataClient, symbol: str) -> float:
    """Gets latest bid/ask midpoint (or fallback price) from IEX feed."""
    quote_req = StockLatestQuoteRequest(symbol_or_symbols=[symbol], feed=DataFeed.IEX)
    quotes = data_client.get_stock_latest_quote(quote_req)
    q = quotes[symbol]
    if q.bid_price > 0 and q.ask_price > 0:
        return round((q.bid_price + q.ask_price) / 2, 2)
    return round(q.ask_price or q.bid_price, 2)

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
            f"⏸️ **CORE-SATELLITE v3.0 — MARKET CLOSED**\n"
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

    # 3. Fetch Daily OHLC & 15-Minute Intraday Indicators
    daily_bars = get_historical_bars(data_client, ALL_SYMBOLS)
    intraday = get_intraday_indicators(data_client, ALL_SYMBOLS)
    target_weights = {sym: 0.0 for sym in ALL_SYMBOLS}
    stop_alerts = []

    # Volatility Circuit Breaker (VIXY > 20-day SMA * 1.20 cuts tech risk in half)
    vixy_closes = [b.close for b in daily_bars.get(VOLATILITY_SYMBOL, [])]
    vixy_live = get_latest_mid_price(data_client, VOLATILITY_SYMBOL)
    high_volatility = False
    if len(vixy_closes) >= 20 and vixy_live > (sum(vixy_closes[-20:]) / 20) * 1.20:
        high_volatility = True
        satellite_budget = SATELLITE_BASE_WEIGHT * 0.50
        core_budget = 1.0 - satellite_budget
        regime_note = "⚠️ HIGH VIXY SPIKE (Tech Risk Cut 50%)"
    else:
        satellite_budget = SATELLITE_BASE_WEIGHT
        core_budget = CORE_TARGET_WEIGHT
        regime_note = "✅ Normal Volatility"

    # Core Signal: VOO above 200-day SMA -> VOO, else park Core in SHV Treasury Yield
    voo_closes = [b.close for b in daily_bars.get(CORE_SYMBOL, [])]
    if len(voo_closes) >= SMA_WINDOW and voo_closes[-1] > (sum(voo_closes[-SMA_WINDOW:]) / SMA_WINDOW):
        target_weights[CORE_SYMBOL] = core_budget
        core_status = f"VOO ({int(core_budget*100)}% Bull Trend)"
    else:
        target_weights[SAFE_HAVEN_SYMBOL] = core_budget
        core_status = f"SHV Treasury Hedge ({int(core_budget*100)}% Defensive)"

    # Satellite Signal: Top 3 momentum stocks above 200 SMA & above 2.5x ATR Trailing Stop
    momentum_scores = []
    for sym in SATELLITE_SYMBOLS:
        sym_bars = daily_bars.get(sym, [])
        closes = [b.close for b in sym_bars]
        if len(closes) >= SMA_WINDOW:
            sma200 = sum(closes[-SMA_WINDOW:]) / SMA_WINDOW
            last_price = closes[-1]
            past_price = closes[-MOMENTUM_WINDOW]
            atr_stop = compute_atr_stop(sym_bars)
            live_price = get_latest_mid_price(data_client, sym)

            if live_price > 0 and atr_stop > 0 and live_price < atr_stop:
                stop_alerts.append(f"{sym} ATR stop (${live_price:.2f} < ${atr_stop:.2f})")
                continue

            if last_price > sma200 and past_price > 0:
                mom_return = (last_price - past_price) / past_price
                momentum_scores.append((sym, mom_return))

    momentum_scores.sort(key=lambda x: x[1], reverse=True)
    selected_satellites = momentum_scores[:TOP_N_SATELLITES]

    if selected_satellites:
        shifted_scores = [max(m, 0.01) + 0.15 for _, m in selected_satellites]
        total_score = sum(shifted_scores)
        for (sym, _), score in zip(selected_satellites, shifted_scores):
            w = round(satellite_budget * (score / total_score), 4)
            # Parabolic Profit-Taking: cut target in half if 15m RSI > 82
            if intraday.get(sym, {}).get("rsi", 50.0) > RSI_TRIM_LEVEL:
                w = round(w * 0.50, 4)
                stop_alerts.append(f"{sym} parabolic trim (15m RSI > {RSI_TRIM_LEVEL})")
            target_weights[sym] = w

    # 4. Read Current Positions
    positions = trading_client.get_all_positions()
    current_values = {sym: 0.0 for sym in ALL_SYMBOLS}
    for pos in positions:
        if pos.symbol in current_values:
            current_values[pos.symbol] = float(pos.market_value)

    # 5. Execute Sells First, Then Cash-Only Buys
    executed_trades = []
    skipped_notes = []
    sell_orders = []
    buy_orders = []
    projected_cash = cash

    now_utc = datetime.now(timezone.utc)
    is_late_session = (now_utc.hour == 20 and now_utc.minute >= 30)

    for sym in ALL_SYMBOLS:
        if sym == VOLATILITY_SYMBOL:
            continue
        target_dollars = equity * target_weights[sym]
        current_dollars = current_values[sym]
        diff_dollars = target_dollars - current_dollars

        if abs(diff_dollars) / equity < REBALANCE_DRIFT_THRESHOLD and target_weights[sym] > 0:
            continue

        price = get_latest_mid_price(data_client, sym)
        if price <= 0:
            continue

        sym_rsi = intraday.get(sym, {}).get("rsi", 50.0)
        sym_vwap = intraday.get(sym, {}).get("vwap")

        if diff_dollars < -10:
            qty = math.floor(abs(diff_dollars) / price)
            if target_weights[sym] == 0.0:
                for pos in positions:
                    if pos.symbol == sym:
                        qty = int(float(pos.qty))
            if qty >= 1:
                limit_price = round(price * (1 - LIMIT_BUFFER), 2)
                sell_orders.append((sym, qty, limit_price))
                projected_cash += qty * limit_price

        elif diff_dollars > 10:
            if not is_late_session and sym not in (CORE_SYMBOL, SAFE_HAVEN_SYMBOL):
                if sym_rsi > RSI_BUY_MAX:
                    skipped_notes.append(f"{sym} paused (15m RSI {sym_rsi} > {RSI_BUY_MAX})")
                    continue
                if sym_vwap and price > sym_vwap * VWAP_BUFFER:
                    skipped_notes.append(f"{sym} paused (${price:.2f} > VWAP ${sym_vwap:.2f})")
                    continue
            buy_orders.append((sym, diff_dollars, price))

    for sym, qty, limit_price in sell_orders:
        trading_client.submit_order(LimitOrderRequest(
            symbol=sym, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY, limit_price=limit_price
        ))
        executed_trades.append(f"SELL {qty} {sym} @ ${limit_price:.2f}")

    available_cash = max(projected_cash * 0.995, 0.0)
    for sym, diff_dollars, price in buy_orders:
        spend_dollars = min(diff_dollars, available_cash)
        limit_price = round(price * (1 + LIMIT_BUFFER), 2)
        qty = math.floor(spend_dollars / limit_price)
        if qty >= 1:
            trading_client.submit_order(LimitOrderRequest(
                symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY, limit_price=limit_price
            ))
            available_cash -= qty * limit_price
            executed_trades.append(f"BUY {qty} {sym} @ ${limit_price:.2f}")

    # 6. Log Performance, Render Equity Chart & Send v3.0 Discord Scorecard
    active_list = [f"{s}({int(w*100)}%)" for s, w in target_weights.items() if w > 0]
    active_str = " + ".join(active_list) if active_list else "100% Cash"
    stats = log_performance(equity, cash, voo_now, active_str)
    chart = generate_equity_chart() if now_utc.hour >= 20 else None

    sat_summary = ", ".join([
        f"{s} [{int(target_weights[s]*100)}%, {m*100:+.1f}%, RSI {intraday.get(s, {}).get('rsi', 'N/A')}]"
        for s, m in selected_satellites
    ]) or "None (Cash)"

    trades_summary = "\n".join([f"  • {t}" for t in executed_trades]) if executed_trades else "  • No trades executed this check"
    if stop_alerts:
        trades_summary += "\n  • **Risk Trigger:** " + "; ".join(stop_alerts)
    if skipped_notes:
        trades_summary += "\n  • **Intraday Filter:** " + "; ".join(skipped_notes)

    scorecard = (
        f"🏆 **CORE-SATELLITE v3.0 SCORECARD**\n"
        f"• **Equity:** `${equity:,.2f}` (`{stats['Daily_Return_Pct']}` today | `{stats['Total_Return_Pct']}` total)\n"
        f"• **Benchmark (`VOO`):** `{stats['VOO_Return_Pct']}` | **Alpha:** `{stats['Alpha_vs_VOO_Pct']}`\n"
        f"• **Regime:** `{regime_note}` | **Core:** `{core_status}`\n"
        f"• **Momentum Satellites:** `{sat_summary}`\n"
        f"• **Activity:**\n{trades_summary}"
    )
    print(scorecard)

    if executed_trades or stop_alerts or now_utc.hour >= 20:
        send_discord(scorecard, chart)

if __name__ == "__main__":
    try:
        run_bot()
    except Exception as e:
        error_msg = f"🚨 **QUANT BOT ERROR:** `{e}`"
        print(error_msg)
        send_discord(error_msg)
