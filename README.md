# Time Series Momentum Dashboard

Investment research dashboard for cross-asset futures momentum using `yfinance`.

The signal is exactly:

```text
momentum = latest price / price 20 completed trading bars earlier - 1
```

Covered groups:

- Major equity indices: S&P 500, Nasdaq 100, Dow Jones Industrial Average, Russell
  2000, FTSE 100, DAX, CAC 40, Nikkei 225, Hang Seng, ASX 200, Eurostoxx 50,
  MSCI World, MSCI Emerging Markets
- Equity index futures
- Currency futures and USD index
- Commodity futures: gold, silver, WTI crude, Brent crude, natural gas, copper,
  aluminium, wheat, corn, soybeans, cotton, coffee, sugar, platinum, palladium
- US government bond futures
- Broad equity ETFs: SPY, IVV, VOO, QQQ, IWM, VTI, VEA, VWO, EFA, ACWI
- Commodity ETFs: GLD, IAU, SLV, USO, UNG, PDBC, DJP, CPER, WEAT, CORN, SOYB

The app also includes a merged 200-week SMA trend dashboard for the same expanded
universe:

- Weekly adjusted closes from Yahoo Finance
- 200-week simple moving average
- Distance from the 200-week trend
- Original long-horizon compounder watchlist with custom ticker input

The strategy research lab adds:

- Historical backtesting for the 20-bar time-series momentum strategy
- Forward testing / paper trading target weights
- Walk-forward analysis with rolling train/test windows
- Monte Carlo bootstrap stress tests of realized strategy returns

## Run

```bash
cd "/Users/houtanfroushan/Documents/MiniSummit 2026/tsmom-dashboard"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard is for research only and is not investment advice.
