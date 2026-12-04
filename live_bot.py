import os
import csv
import math
import requests
from datetime import datetime, timedelta, timezone
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

# ==========================================
# 1. CLOUD SECRETS & CONFIGURATION
# ==========================================
API_KEY = os.environ.get("ALPACA_API_KEY")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

CORE_SYMBOL = "VOO"
SATELLITE_SYMBOLS = ["NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "AVGO"]
ALL_SYMBOLS = [CORE_SYMBOL] + SATELLITE_SYMBOLS

CORE_TARGET_WEIGHT = 0.70        # 70% Core (VOO)
SATELLITE_TOTAL_WEIGHT = 0.30    # 30% Satellite (Momentum Tech)
TOP_N_SATELLITES = 3             # Hold top 3 momentum stocks (10% each)
SMA_WINDOW = 200                 # 200-day trend filter
MOMENTUM_WINDOW = 63             # ~3-month (63 trading days) momentum lookback
REBALANCE_DRIFT_THRESHOLD = 0.02 # 2% drift tolerance before trading
LIMIT_BUFFER = 0.002             # 0.2% limit buffer for reliable fills
RSI_PERIOD = 14                  # 14-bar (15-minute) intraday RSI
RSI_BUY_MAX = 70.0               # Skip new buys if 15m RSI > 70 (overbought)
VWAP_BUFFER = 1.005              # Only buy intraday if price <= VWAP * 1.005
LOG_FILE = "performance_log.csv"


def send_discord(message: str):
    """Sends a formatted update or error alert to Discord."""
    if not DISCORD_WEBHOOK_URL:
        print("Warning: DISCORD_WEBHOOK_URL is not set.")
        return
    try:
        response = requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=10)
        response.raise_for_status()
    except Exception as err:
        print(f"Discord delivery failed: {err}")


def get_historical_closes(data_client: StockHistoricalDataClient, symbols: list) -> dict:
    """Fetches ~340 calendar days of daily bars using the free IEX feed."""
    start_date = datetime.now(timezone.utc) - timedelta(days=340)
    request_params = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=start_date,
        feed=DataFeed.IEX
    )
    bars = data_client.get_stock_bars(request_params)
    closes = {}
    for sym in symbols:
        if sym in bars.data and len(bars.data[sym]) > 0:
            closes[sym] = [bar.close for bar in bars.data[sym]]
        else:
            closes[sym] = []
    return closes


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

        # 1. Calculate 14-period RSI on 15-min closes
        closes = [b.close for b in sym_bars[-(RSI_PERIOD + 1):]]
        gains, losses = [], []
        for i in range(1, len(closes)):
            diff = closes[i] - closes[i - 1]
            gains.append(max(diff, 0.0))
            losses.append(max(-diff, 0.0))

        avg_gain = sum(gains) / RSI_PERIOD
        avg_loss = sum(losses) / RSI_PERIOD
        if avg_loss == 0:
            rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
        # 2. Calculate today's session VWAP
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

    # 1. Check Market Clock & Account
    clock = trading_client.get_clock()
    account = trading_client.get_account()
    equity = float(account.equity)
    cash = float(account.cash)
    voo_now = get_latest_mid_price(data_client, CORE_SYMBOL)

    if not clock.is_open:
        stats = log_performance(equity, cash, voo_now, "Market Closed (Snapshot)")
        msg = (
            f"⏸️ **CORE-SATELLITE BOT — MARKET CLOSED**\n"
            f"• **Portfolio Equity:** `${equity:,.2f}` (`{stats['Total_Return_Pct']}` total | `{stats['Alpha_vs_VOO_Pct']}` vs VOO)\n"
            f"• **Cash:** `${cash:,.2f}` | **VOO Price:** `${voo_now:.2f}`\n"
            f"• **Next Market Open:** `{clock.next_open.strftime('%Y-%m-%d %I:%M %p %Z')}`\n"
            f"• Saved snapshot to `{LOG_FILE}`!"
        )
        print(msg)
        send_discord(msg)
        return

    # 2. Cancel any stale open orders before rebalancing
    open_orders = trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    for order in open_orders:
        trading_client.cancel_order_by_id(order.id)

    # 3. Fetch Daily & 15-Minute Intraday Data
    closes = get_historical_closes(data_client, ALL_SYMBOLS)
    intraday = get_intraday_indicators(data_client, ALL_SYMBOLS)
    target_weights = {sym: 0.0 for sym in ALL_SYMBOLS}

    # Core Signal: VOO above 200-day SMA
    voo_prices = closes.get(CORE_SYMBOL, [])
    if len(voo_prices) >= SMA_WINDOW:
        voo_sma200 = sum(voo_prices[-SMA_WINDOW:]) / SMA_WINDOW
        if voo_prices[-1] > voo_sma200:
            target_weights[CORE_SYMBOL] = CORE_TARGET_WEIGHT

    # Satellite Signal: Top 3 momentum stocks above their 200-day SMA
    momentum_scores = []
    for sym in SATELLITE_SYMBOLS:
        prices = closes.get(sym, [])
        if len(prices) >= SMA_WINDOW:
            sma200 = sum(prices[-SMA_WINDOW:]) / SMA_WINDOW
            last_price = prices[-1]
            past_price = prices[-MOMENTUM_WINDOW]
            if last_price > sma200 and past_price > 0:
                mom_return = (last_price - past_price) / past_price
                momentum_scores.append((sym, mom_return))

    momentum_scores.sort(key=lambda x: x[1], reverse=True)
    selected_satellites = momentum_scores[:TOP_N_SATELLITES]

    if selected_satellites:
        weight_per_sat = SATELLITE_TOTAL_WEIGHT / TOP_N_SATELLITES
        for sym, _ in selected_satellites:
            target_weights[sym] = weight_per_sat

    # 4. Read Current Positions
    positions = trading_client.get_all_positions()
    current_values = {sym: 0.0 for sym in ALL_SYMBOLS}
    for pos in positions:
        if pos.symbol in current_values:
            current_values[pos.symbol] = float(pos.market_value)

    # 5. Execute Sells First, Then Intraday-Filtered Buys
    executed_trades = []
    skipped_notes = []
    sell_orders = []
    buy_orders = []

    now_utc = datetime.now(timezone.utc)
    is_late_session = (now_utc.hour == 20 and now_utc.minute >= 30)  # >= 3:30 PM EST

    for sym in ALL_SYMBOLS:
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

        elif diff_dollars > 10:
            # Intraday Entry Timing Filter (waived after 3:30 PM EST so daily targets fill)
            if not is_late_session:
                if sym_rsi > RSI_BUY_MAX:
                    skipped_notes.append(f"{sym} paused (15m RSI {sym_rsi} > {RSI_BUY_MAX})")
                    continue
                if sym != CORE_SYMBOL and sym_vwap and price > sym_vwap * VWAP_BUFFER:
                    skipped_notes.append(f"{sym} paused (${price:.2f} above VWAP ${sym_vwap:.2f})")
                    continue

            qty = math.floor(diff_dollars / price)
            if qty >= 1:
                limit_price = round(price * (1 + LIMIT_BUFFER), 2)
                buy_orders.append((sym, qty, limit_price))

    for sym, qty, limit_price in sell_orders:
        order_data = LimitOrderRequest(
            symbol=sym,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price
        )
        trading_client.submit_order(order_data)
        executed_trades.append(f"SELL {qty} {sym} @ ${limit_price:.2f}")

    for sym, qty, limit_price in buy_orders:
        order_data = LimitOrderRequest(
            symbol=sym,
            qty=qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price
        )
        trading_client.submit_order(order_data)
        executed_trades.append(f"BUY {qty} {sym} @ ${limit_price:.2f}")

    # 6. Log Performance & Send Smart Discord Scorecard
    active_list = [s for s, w in target_weights.items() if w > 0]
    active_str = " + ".join(active_list) if active_list else "100% Cash"
    stats = log_performance(equity, cash, voo_now, active_str)

    sat_summary = ", ".join([
        f"{s} ({m*100:+.1f}%, RSI {intraday.get(s, {}).get('rsi', 'N/A')})"
        for s, m in selected_satellites
    ]) or "None (Cash)"

    trades_summary = "\n".join([f"  • {t}" for t in executed_trades]) if executed_trades else "  • No trades executed this check"
    if skipped_notes:
        trades_summary += "\n  • **Intraday Filter:** " + "; ".join(skipped_notes)

    scorecard = (
        f"📊 **CORE-SATELLITE INTRADAY SCORECARD**\n"
        f"• **Equity:** `${equity:,.2f}` (`{stats['Daily_Return_Pct']}` today | `{stats['Total_Return_Pct']}` total)\n"
        f"• **Benchmark (`VOO`):** `{stats['VOO_Return_Pct']}` | **Alpha:** `{stats['Alpha_vs_VOO_Pct']}`\n"
        f"• **Core (`VOO` 70%):** `{'ACTIVE' if target_weights[CORE_SYMBOL] > 0 else 'CASH (Below 200 SMA)'}`\n"
        f"• **Top Satellites (30%):** `{sat_summary}`\n"
        f"• **Activity:**\n{trades_summary}"
    )
    print(scorecard)

    # Ping Discord whenever trades execute OR during the final 3:45 PM / 4:00 PM EST checks
    if executed_trades or now_utc.hour >= 20:
        send_discord(scorecard)


if __name__ == "__main__":
    try:
        run_bot()
    except Exception as e:
        error_msg = f"🚨 **QUANT BOT ERROR:** `{e}`"
        print(error_msg)
        send_discord(error_msg)
