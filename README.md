Core-Satellite-Trading-Bot

I built this automated paper-trading bot in Python to learn how quantitative investing, cloud automation, and real-time data pipelines work in practice. Instead of relying on gut feelings or trying to day-trade headlines, the bot follows a rule based Core-Satellite strategy on Alpaca Markets.

How the Strategy Works:
70% of the portfolio sits in a Core index fund (VOO) as long as the S&P 500 stays above its 200-day moving average. When the market enters a downtrend below that average, the bot shifts that 70% into short-term Treasury bills (SHV) to protect capital.

The remaining 30% goes into a Satellite sleeve of top momentum stocks (like NVDA, MSFT, AAPL, GOOGL, AMZN, META, and AVGO). The bot ranks them by 3-month momentum, sizes smaller positions for more volatile stocks, and uses trailing stops plus intraday RSI and VWAP checks so it does not chase sudden price spikes.

Backtesting and Experiments:
Before running anything live, I backtested the strategy from 2019 through 2026 with realistic trading costs included. The v3.0 system averaged a 15.3% annual return with a 1.01 Sharpe ratio. I also built a separate backtest lab to test v4.0 upgrades—such as rotating between Gold (GLD), long-term bonds (TLT), and cash (SHV) during bear markets—to see whether extra complexity actually improves risk-adjusted returns.

How It Runs in the Cloud:
The bot runs automatically during market hours using GitHub Actions and external cron scheduling. Every session logs performance data to a CSV file synced with Google Sheets and sends trade updates, weekly Friday report cards, and backtest charts to organized Discord channels.

Note on Tools and Learning:
I used AI coding assistants to help write API boilerplate, plotting code, and GitHub workflow files while designing the trading rules, debugging errors, and running the experiments myself. Building this taught me how to manage API keys securely, handle real market data feeds, and test financial ideas with data instead of guesswork.

DISCLAIMER: THIS PROJECT USES PAPER-TRADING ACCOUNTS FOR EDUCATIONAL PURPOSES ONLY AND IS NOT FINANCIAL ADVICE.
