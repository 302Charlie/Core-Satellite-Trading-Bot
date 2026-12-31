"""Selection and weighting rules shared by live_bot.py and v4_backtest.py. No API calls here."""

CORE_SYMBOL = "VOO"
SAFE_HAVEN_SYMBOLS = ["SHV", "GLD", "TLT"]
VOLATILITY_SYMBOL = "VIXY"
MEGA_SYMBOLS = ["NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "AVGO"]
SCOUT_SYMBOLS = [
    "SMCI", "CELH", "ELF", "DUOL", "CAVA", "ONON", "CRWD", "NET", "DDOG", "ZS",
    "MDB", "PLTR", "SOFI", "HOOD", "AXON", "DECK", "TOST", "IOT", "GTLB", "AFRM",
    "RKLB", "ASTS", "HIMS", "FSLR", "ENPH", "VST", "CEG", "GEV", "FIX", "EME"
]
ALL_SYMBOLS = list(dict.fromkeys([CORE_SYMBOL] + SAFE_HAVEN_SYMBOLS + [VOLATILITY_SYMBOL] + MEGA_SYMBOLS + SCOUT_SYMBOLS))

CORE_TARGET_WEIGHT = 0.70
SATELLITE_BASE_WEIGHT = 0.30
TOP_N_MEGA = 2
TOP_N_SCOUT = 2
SMA_WINDOW = 200
HAVEN_SMA_WINDOW = 50
MOMENTUM_WINDOW = 63
ATR_WINDOW = 14
ATR_STOP_MULTIPLIER = 2.5
REBALANCE_DRIFT_THRESHOLD = 0.02
RSI_TRIM_LEVEL = 82.0

DEFAULT_RULES = {"vixy_breaker": True, "atr_stops": True, "scouts": True, "volume_filter": True}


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


def select_targets(daily_bars: dict, price_of, rules: dict = None) -> dict:
    """
    Picks the regime, core asset and satellite stocks.
    daily_bars: {symbol: [completed bars with .high .low .close .volume]}
    price_of:   function(symbol) -> current price
    """
    rules = {**DEFAULT_RULES, **(rules or {})}
    stop_alerts = []

    # Volatility regime
    satellite_budget = SATELLITE_BASE_WEIGHT
    core_budget = CORE_TARGET_WEIGHT
    regime_note = "✅ Normal Volatility"
    if rules["vixy_breaker"]:
        vixy_closes = [b.close for b in daily_bars.get(VOLATILITY_SYMBOL, [])]
        vixy_live = price_of(VOLATILITY_SYMBOL)
        if len(vixy_closes) >= 20 and vixy_live > (sum(vixy_closes[-20:]) / 20) * 1.20:
            satellite_budget = SATELLITE_BASE_WEIGHT * 0.50
            core_budget = 1.0 - satellite_budget
            regime_note = "⚠️ HIGH VIXY SPIKE (Tech Risk Cut 50%)"

    # Core trend signal
    voo_closes = [b.close for b in daily_bars.get(CORE_SYMBOL, [])]
    if len(voo_closes) >= SMA_WINDOW and voo_closes[-1] > (sum(voo_closes[-SMA_WINDOW:]) / SMA_WINDOW):
        core_symbol = CORE_SYMBOL
        core_status = f"VOO ({int(core_budget*100)}% Bull Trend)"
    else:
        candidates = []
        for h_sym in SAFE_HAVEN_SYMBOLS:
            h_closes = [b.close for b in daily_bars.get(h_sym, [])]
            if len(h_closes) >= MOMENTUM_WINDOW + 1:
                h_mom = (h_closes[-1] - h_closes[-MOMENTUM_WINDOW]) / h_closes[-MOMENTUM_WINDOW]
                if h_sym == "SHV":
                    candidates.append((h_mom, h_sym))
                elif h_closes[-1] > (sum(h_closes[-HAVEN_SMA_WINDOW:]) / HAVEN_SMA_WINDOW):
                    candidates.append((h_mom, h_sym))
        candidates.sort(reverse=True)
        core_symbol = candidates[0][1] if candidates else "SHV"
        core_status = f"{core_symbol} All-Weather Hedge ({int(core_budget*100)}% Defensive)"

    # Mega-cap momentum
    mega_scores = []
    for sym in MEGA_SYMBOLS:
        bars = daily_bars.get(sym, [])
        closes = [b.close for b in bars]
        if len(closes) >= SMA_WINDOW:
            sma200 = sum(closes[-SMA_WINDOW:]) / SMA_WINDOW
            last_price, past_price = closes[-1], closes[-MOMENTUM_WINDOW]
            if rules["atr_stops"]:
                atr_stop = compute_atr_stop(bars)
                live_price = price_of(sym)
                if live_price > 0 and atr_stop > 0 and live_price < atr_stop:
                    stop_alerts.append(f"{sym} ATR stop (${live_price:.2f} < ${atr_stop:.2f})")
                    continue
            if last_price > sma200 and past_price > 0:
                mega_scores.append((sym, (last_price - past_price) / past_price))
    mega_scores.sort(key=lambda x: x[1], reverse=True)

    # Mid-cap breakout scouts
    scout_scores = []
    for sym in SCOUT_SYMBOLS if rules["scouts"] else []:
        bars = daily_bars.get(sym, [])
        closes = [b.close for b in bars]
        vols = [b.volume for b in bars]
        if len(closes) >= HAVEN_SMA_WINDOW and len(vols) >= 20:
            sma50 = sum(closes[-HAVEN_SMA_WINDOW:]) / HAVEN_SMA_WINDOW
            last_price = closes[-1]
            past_price = closes[-MOMENTUM_WINDOW] if len(closes) >= MOMENTUM_WINDOW else closes[0]
            vol5 = sum(vols[-5:]) / 5.0
            vol20 = sum(vols[-20:]) / 20.0
            if rules["atr_stops"]:
                atr_stop = compute_atr_stop(bars)
                live_price = price_of(sym)
                if live_price > 0 and atr_stop > 0 and live_price < atr_stop:
                    continue
            volume_ok = not rules["volume_filter"] or (vol20 > 0 and (vol5 / vol20) >= 1.20)
            if last_price > 15.0 and last_price > sma50 and past_price > 0 and volume_ok:
                mom_return = (last_price - past_price) / past_price
                if mom_return > 0.05:
                    scout_scores.append((sym, mom_return))
    scout_scores.sort(key=lambda x: x[1], reverse=True)

    return {
        "regime_note": regime_note,
        "core_status": core_status,
        "core_symbol": core_symbol,
        "core_budget": core_budget,
        "satellite_budget": satellite_budget,
        "megas": mega_scores[:TOP_N_MEGA],
        "scouts": scout_scores[:TOP_N_SCOUT],
        "stop_alerts": stop_alerts,
    }


def build_weights(selection: dict, intraday: dict = None):
    """Turns a selection into target weights. Returns (weights, alerts)."""
    intraday = intraday or {}
    weights = {sym: 0.0 for sym in ALL_SYMBOLS}
    alerts = list(selection["stop_alerts"])
    weights[selection["core_symbol"]] = selection["core_budget"]
    sleeve_budget = selection["satellite_budget"] * 0.50

    for picks, label in ((selection["megas"], "parabolic trim"), (selection["scouts"], "scout parabolic trim")):
        if not picks:
            continue
        shifted = [max(m, 0.01) + 0.15 for _, m in picks]
        total = sum(shifted)
        for (sym, _), score in zip(picks, shifted):
            w = round(sleeve_budget * (score / total), 4)
            if intraday.get(sym, {}).get("rsi", 50.0) > RSI_TRIM_LEVEL:
                w = round(w * 0.50, 4)
                alerts.append(f"{sym} {label} (15m RSI > {RSI_TRIM_LEVEL})")
            weights[sym] += w
    return weights, alerts


def needs_trade(target_weight: float, current_weight: float) -> bool:
    """Skip small drift on held targets; always act on exits."""
    return not (abs(target_weight - current_weight) < REBALANCE_DRIFT_THRESHOLD and target_weight > 0)
