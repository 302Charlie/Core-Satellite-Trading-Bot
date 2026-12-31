from datetime import datetime
from zoneinfo import ZoneInfo
import os
import csv
import math
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timezone

DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
LOG_FILE = "performance_log.csv"
WEEKLY_CHART_FILE = "weekly_report.png"

def send_discord(message: str, image_path: str = None):
    if not DISCORD_WEBHOOK_URL:
        print("Warning: DISCORD_WEBHOOK_URL not set.")
        return
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as img:
            requests.post(
                DISCORD_WEBHOOK_URL,
                data={"content": message},
                files={"file": (os.path.basename(image_path), img, "image/png")},
                timeout=15
            )
    else:
        requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=10)

def assign_grade(weekly_alpha: float, win_rate: float) -> str:
    if weekly_alpha >= 1.0 and win_rate >= 60:
        return "A+ (Hedge Fund Tier)"
    elif weekly_alpha >= 0.25:
        return "A (Outperforming Market)"
    elif weekly_alpha >= -0.25:
        return "B+ (On Pace With Market)"
    elif weekly_alpha >= -1.0:
        return "B (Defensive Consolidation)"
    else:
        return "C (Drawdown Defense Active)"

def generate_weekly_report():
    if not os.path.exists(LOG_FILE):
        send_discord("📋 **FRIDAY REPORT CARD:** No `performance_log.csv` data found yet!")
        return

    with open(LOG_FILE, mode="r", newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) < 2:
        send_discord("📋 **FRIDAY REPORT CARD:** Need at least 2 trading days logged to grade the week!")
        return

    # Last 5 trading days = This Week (or whatever days exist so far)
    week_rows = rows[-5:]
    prev_week_close = rows[-6] if len(rows) >= 6 else rows[0]

    start_eq = float(prev_week_close["Portfolio_Equity"])
    end_eq = float(week_rows[-1]["Portfolio_Equity"])
    weekly_ret = ((end_eq - start_eq) / start_eq) * 100

    start_voo = float(prev_week_close["VOO_Price"])
    end_voo = float(week_rows[-1]["VOO_Price"])
    weekly_voo_ret = ((end_voo - start_voo) / start_voo) * 100
    weekly_alpha = weekly_ret - weekly_voo_ret

    # All-Time Live Stats
    all_daily_rets = [float(r["Daily_Return_Pct"].replace("%", "")) for r in rows[1:]]
    win_days = sum(1 for r in all_daily_rets if r > 0)
    win_rate = (win_days / len(all_daily_rets)) * 100 if all_daily_rets else 0.0

    best_day = max(rows[1:], key=lambda r: float(r["Daily_Return_Pct"].replace("%", "")))
    worst_day = min(rows[1:], key=lambda r: float(r["Daily_Return_Pct"].replace("%", "")))

    # Annualized Live Sharpe Ratio
    if len(all_daily_rets) >= 2:
        mean_r = sum(all_daily_rets) / len(all_daily_rets)
        variance = sum((r - mean_r) ** 2 for r in all_daily_rets) / (len(all_daily_rets) - 1)
        std_r = math.sqrt(variance)
        live_sharpe = (mean_r / std_r) * math.sqrt(252) if std_r > 0 else 0.0
    else:
        live_sharpe = 0.0

    # Max Drawdown Since Inception
    equities = [float(r["Portfolio_Equity"]) for r in rows]
    peak = equities[0]
    max_dd = 0.0
    for eq in equities:
        if eq > peak:
            peak = eq
        dd = ((eq - peak) / peak) * 100
        if dd < max_dd:
            max_dd = dd

    grade = assign_grade(weekly_alpha, win_rate)
    latest = rows[-1]

    # Render Weekly Bar Chart (Daily Returns This Week)
    w_dates = [r["Date"][5:] for r in week_rows]
    w_rets = [float(r["Daily_Return_Pct"].replace("%", "")) for r in week_rows]
    colors = ["#00FF88" if r >= 0 else "#FF4D4D" for r in w_rets]

    plt.figure(figsize=(8, 4), dpi=140)
    plt.style.use("dark_background")
    bars = plt.bar(w_dates, w_rets, color=colors, width=0.5)
    plt.axhline(0, color="#888888", linewidth=1)
    plt.title(f"Weekly Daily Returns (%) — Grade: {grade}", fontsize=12, fontweight="bold")
    plt.ylabel("Daily Return (%)")
    plt.grid(axis="y", alpha=0.2)
    for bar, val in zip(bars, w_rets):
        y_pos = val + (0.03 if val >= 0 else -0.08)
        plt.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:+.2f}%", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(WEEKLY_CHART_FILE, facecolor="#121212", edgecolor="none")
    plt.close()

    report = (
        f"🎓 **FRIDAY QUANT REPORT CARD — GRADE: `{grade}`**\n"
        f"• **This Week's Return:** `{weekly_ret:+.2f}%` vs. `VOO` `{weekly_voo_ret:+.2f}%` (**Alpha:** `{weekly_alpha:+.2f}%`)\n"
        f"• **Current Equity:** `${end_eq:,.2f}` (**All-Time:** `{latest['Total_Return_Pct']}` | **Total Alpha:** `{latest['Alpha_vs_VOO_Pct']}`)\n"
        f"• **Live Win Rate:** `{win_rate:.1f}%` (`{win_days}/{len(all_daily_rets)}` green days)\n"
        f"• **Live Sharpe Ratio:** `{live_sharpe:.2f}` | **Max Drawdown:** `{max_dd:.2f}%`\n"
        f"• **Best Day:** `{best_day['Date']}` (`{best_day['Daily_Return_Pct']}`) | **Worst Day:** `{worst_day['Date']}` (`{worst_day['Daily_Return_Pct']}`)\n"
        f"• **Weekend Holdings:** `{latest['Target_Holdings']}`"
    )
    print(report)
    send_discord(report, WEEKLY_CHART_FILE)

if __name__ == "__main__":
    generate_weekly_report()
