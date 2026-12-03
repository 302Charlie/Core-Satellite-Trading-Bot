import os
import math
import requests
from datetime import datetime, timedelta
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

# ==========================================
# 1. CLOUD SECRETS & CONFIGURATION
# ==========================================
API_KEY = os.environ.get("PKFQBRSTRKPBHBJINJJ3ND72N3")
SECRET_KEY = os.environ.get("8X4RwFfN2x5QcAoj4C92netWrWGc4R4B5uDT58R1tYXR")
DISCORD_WEBHOOK_URL = os.environ.get("https://discord.com/api/webhooks/1578163048898891877/K1WSW4e-xXeIILj2YcL2FO3K44ZQN6nYt7wJqopqXkqpk-afrmElz2Uve_Q-QC59qOaO")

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
    """Fetches ~320 calendar days of daily bars using the free IEX feed."""
    start_date = datetime.now() - timedelta(days=340)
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


def get_latest_mid_price(data_client: StockHistoricalDataClient, symbol: str) -> float:
    """Gets latest bid/ask midpoint (or fallback price) from IEX feed."""
    quote_req = StockLatestQuoteRequest(symbol_or_symbols=[symbol], feed=DataFeed.IEX)
    quotes = data_client.get_latest_quote(quote_req)
    q = quotes[symbol]
    if q.bid_price > 0 and q.ask_price > 0:
        return round((q.bid_price + q.ask_price) / 2, 2)
    return round(q.ask_price or q.bid_price, 2)


def run_bot():
    if not API_KEY or not SECRET_KEY:
        raise ValueError("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY in environment variables.")

    trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
    data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

    # 1. Check Market Clock
    clock = trading_client.get_clock()
    account = trading_client.get_account()
    equity = float(account.equity)
    cash = float(account.cash)

    if not clock.is_open:
        msg = (
            f"⏸️ **CORE-SATELLITE BOT — MARKET CLOSED**\n"
            f"• **Portfolio Equity:** `${equity:,.2f}` | **Cash:** `${cash:,.2f}`\n"
            f"• **Next Market Open:** `{clock.next_open.strftime('%Y-%m-%d %I:%M %p %Z')}`\n"
            f"• Cloud connection & Discord webhook verified!"
        )
        print(msg)
        send_discord(msg)
        return

    # 2. Cancel any stale open orders before rebalancing
    open_orders = trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    for order in open_orders:
        trading_client.cancel_order_by_id(order.id)

    # 3. Fetch Historical Data & Compute Signals
    closes = get_historical_closes(data_client, ALL_SYMBOLS)
    target_weights = {sym: 0.0 for sym in ALL_SYMBOLS}

    # Core Signal: VOO above 200-day SMA
    voo_prices = closes.get(CORE_SYMBOL, [])
    if len(voo_prices) >= SMA_WINDOW:
        voo_sma200 = sum(voo_prices[-SMA_WINDOW:]) / SMA_WINDOW
        voo_last = voo_prices[-1]
        if voo_last > voo_sma200:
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

    # 5. Execute Sells First, Then Buys (with 2% drift filter)
    executed_trades = []
    sell_orders = []
    buy_orders = []

    for sym in ALL_SYMBOLS:
        target_dollars = equity * target_weights[sym]
        current_dollars = current_values[sym]
        diff_dollars = target_dollars - current_dollars

        if abs(diff_dollars) / equity < REBALANCE_DRIFT_THRESHOLD and target_weights[sym] > 0:
            continue

        price = get_latest_mid_price(data_client, sym)
        if price <= 0:
            continue

        if diff_dollars < -10:  # Sell excess
            qty = math.floor(abs(diff_dollars) / price)
            if target_weights[sym] == 0.0:
                # Liquidate entire position if signal turned off
                for pos in positions:
                    if pos.symbol == sym:
                        qty = int(float(pos.qty))
            if qty >= 1:
                limit_price = round(price * (1 - LIMIT_BUFFER), 2)
                sell_orders.append((sym, qty, limit_price))

        elif diff_dollars > 10:  # Buy underweight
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

    # 6. Send Daily Discord Scorecard
    sat_summary = ", ".join([f"{s} ({m*100:+.1f}%)" for s, m in selected_satellites]) or "None (Cash)"
    trades_summary = "\n".join([f"  • {t}" for t in executed_trades]) if executed_trades else "  • No trades needed (within 2% drift)"

    scorecard = (
        f"📊 **DAILY CORE-SATELLITE SCORECARD**\n"
        f"• **Equity:** `${equity:,.2f}` | **Cash:** `${cash:,.2f}`\n"
        f"• **Core (`VOO` 70%):** `{'ACTIVE' if target_weights[CORE_SYMBOL] > 0 else 'CASH (Below 200 SMA)'}`\n"
        f"• **Top Satellites (30%):** `{sat_summary}`\n"
        f"• **Orders Sent:**\n{trades_summary}"
    )
    print(scorecard)
    send_discord(scorecard)


if __name__ == "__main__":
    try:
        run_bot()
    except Exception as e:
        error_msg = f"🚨 **QUANT BOT ERROR:** `{e}`"
        print(error_msg)
        send_discord(error_msg)
