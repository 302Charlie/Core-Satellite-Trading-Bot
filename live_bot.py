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

# 1. Credentials (Keep your actual Alpaca Paper keys and refreshed Discord URL)
API_KEY = os.environ.get("PKFQBRSTRKPBHBJINJJ3ND72N3")
SECRET_KEY = os.environ.get("8X4RwFfN2x5QcAoj4C92netWrWGc4R4B5uDT58R1tYXR")
DISCORD_WEBHOOK_URL = os.environ.get("https://discord.com/api/webhooks/1578163048898891877/K1WSW4e-xXeIILj2YcL2FO3K44ZQN6nYt7wJqopqXkqpk-afrmElz2Uve_Q-QC59qOaO")

def send_discord_alert(message):
    try:
        if DISCORD_WEBHOOK_URL and "discord.com" in DISCORD_WEBHOOK_URL:
            requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=10)
    except Exception as e:
        print(f"Failed to send Discord alert: {e}")

def log_event(text):
    with open("trade_log.txt", "a") as log:
        log.write(f"{datetime.now()} | {text}\n")

def submit_marketable_limit_order(trading_client, data_client, symbol, dollar_amount, side):
    # Fetch real-time quote from Alpaca (IEX feed)
    quote_req = StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX)
    quote = data_client.get_stock_latest_quote(quote_req)[symbol]

    if side == OrderSide.BUY:
        ref_price = float(quote.ask_price) if quote.ask_price > 0 else float(quote.bid_price)
        limit_price = round(ref_price * 1.001, 2)  # Cap buy price at +0.10% above ask
    else:
        ref_price = float(quote.bid_price) if quote.bid_price > 0 else float(quote.ask_price)
        limit_price = round(ref_price * 0.999, 2)  # Floor sell price at -0.10% below bid

    # Limit orders require whole share quantities (floor to avoid overspending cash)
    qty = math.floor(dollar_amount / limit_price)
    if qty < 1:
        return None

    order = LimitOrderRequest(
        symbol=symbol,
        qty=qty,
        side=side,
        time_in_force=TimeInForce.DAY,
        limit_price=limit_price
    )
    trading_client.submit_order(order)
    return f"{side.value.upper()} {qty} {symbol} @ limit ${limit_price:.2f}"

def run_trading_engine():
    trading_client = TradingClient(API_KEY, SECRET_KEY, paper=True)
    data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

    # GUARD 1: Market Open Check
    clock = trading_client.get_clock()
    if not clock.is_open:
        msg = "Market is closed (holiday, weekend, or after hours). Skipping run."
        print(msg)
        log_event(msg)
        return

    # GUARD 2: Pending Order Guard
    open_orders = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    if len(open_orders) > 0:
        msg = f"Found {len(open_orders)} open order(s) already pending. Skipping to avoid duplicates."
        print(msg)
        log_event(msg)
        send_discord_alert(f"⚠️ **Quant Bot Skipped:** {msg}")
        return

    # 2. Fetch ~350 calendar days of daily SPY bars directly from Alpaca
    start_date = datetime.now() - timedelta(days=350)
    bars_req = StockBarsRequest(
        symbol_or_symbols="SPY",
        timeframe=TimeFrame.Day,
        start=start_date,
        feed=DataFeed.IEX
    )
    bars_df = data_client.get_stock_bars(bars_req).df

    # GUARD 3: Data Sanity Check
    if bars_df.empty or len(bars_df) < 205:
        raise ValueError("Alpaca data feed returned insufficient SPY history.")

    closes = bars_df["close"]
    current_price = float(closes.iloc[-1])
    sma_200 = float(closes.rolling(window=200).mean().iloc[-1])

    # 3. Core-Satellite (60/40) Target Weights
    if current_price > sma_200:
        target_weights = {"SPY": 1.00}
        regime = "BULL (SPY > 200-SMA)"
    else:
        target_weights = {"SPY": 0.60, "SHY": 0.40}
        regime = "DEFENSIVE (SPY < 200-SMA)"

    # 4. Pull Live Account Equity, Daily P&L, and Current Positions
    account = trading_client.get_account()
    equity = float(account.equity)
    last_equity = float(account.last_equity)
    daily_pl_dollars = equity - last_equity
    daily_pl_pct = (daily_pl_dollars / last_equity) if last_equity > 0 else 0.0

    positions = {p.symbol: float(p.market_value) for p in trading_client.get_all_positions()}

    # 5. Close any positions with 0% target weight using a marketable limit order
    actions_taken = []
    for symbol, val in list(positions.items()):
        if symbol not in target_weights and val > 0:
            res = submit_marketable_limit_order(trading_client, data_client, symbol, val, OrderSide.SELL)
            if res:
                actions_taken.append(res)

    # 6. Trim overweight positions first, then buy underweight positions (3% cash buffer)
    investable_equity = equity * 0.97
    for symbol, weight in target_weights.items():
        diff = (investable_equity * weight) - positions.get(symbol, 0.0)
        if diff < -500:
            res = submit_marketable_limit_order(trading_client, data_client, symbol, abs(diff), OrderSide.SELL)
            if res:
                actions_taken.append(res)

    for symbol, weight in target_weights.items():
        diff = (investable_equity * weight) - positions.get(symbol, 0.0)
        if diff > 500:
            res = submit_marketable_limit_order(trading_client, data_client, symbol, diff, OrderSide.BUY)
            if res:
                actions_taken.append(res)

    # 7. Format Holdings & P&L for Discord Scorecard
    holdings_list = [f"{sym}: ${val:,.2f}" for sym, val in positions.items()]
    holdings_text = ", ".join(holdings_list) if holdings_list else "100% Cash"
    pl_emoji = "📈" if daily_pl_dollars >= 0 else "📉"

    alloc_text = ", ".join([f"{sym} ({int(w*100)}%)" for sym, w in target_weights.items()])
    action_summary = ", ".join(actions_taken) if actions_taken else "No trades needed (Already balanced)"

    log_event(f"Equity: ${equity:,.2f} | P&L: {daily_pl_dollars:+.2f} | Target: {alloc_text} | {action_summary}")

    alert_msg = (
        f"✅ **Core-Satellite Quant Scorecard**\n"
        f"• **Portfolio Value:** **${equity:,.2f}**\n"
        f"• **Today's P&L:** {pl_emoji} **${daily_pl_dollars:+,.2f} ({daily_pl_pct:+.2%})**\n"
        f"• **Current Holdings:** {holdings_text}\n"
        f"• **SPY vs 200-SMA:** ${current_price:.2f} vs ${sma_200:.2f} ({regime})\n"
        f"• **Target Allocation:** {alloc_text}\n"
        f"• **Execution:** {action_summary}"
    )
    send_discord_alert(alert_msg)
    print("Run completed cleanly!")

# GUARD 4: Global Crash Catcher
if __name__ == "__main__":
    try:
        run_trading_engine()
    except Exception as error:
        err_msg = f"🚨 **QUANT BOT ERROR:** `{error}`"
        print(err_msg)
        log_event(f"ERROR: {error}")
        send_discord_alert(err_msg)
