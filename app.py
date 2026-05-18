from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


LOOKBACK_BARS = 20
SMA_WEEKS = 200

COMPOUNDER_WATCHLIST: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "NFLX",
    "MNST",
    "COST",
    "HD",
    "LLY",
    "NVO",
    "TSM",
    "ADBE",
    "ORLY",
    "BRK-B",
    "TJX",
    "ROST",
    "ISRG",
    "POOL",
    "UNH",
    "TSCO",
)

COMPOUNDER_NAMES: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "Nvidia",
    "AMZN": "Amazon",
    "NFLX": "Netflix",
    "MNST": "Monster Beverage",
    "COST": "Costco",
    "HD": "Home Depot",
    "LLY": "Eli Lilly",
    "NVO": "Novo Nordisk",
    "TSM": "Taiwan Semiconductor",
    "ADBE": "Adobe",
    "ORLY": "O'Reilly Automotive",
    "BRK-B": "Berkshire Hathaway",
    "TJX": "TJX Companies",
    "ROST": "Ross Stores",
    "ISRG": "Intuitive Surgical",
    "POOL": "Pool Corp",
    "UNH": "UnitedHealth",
    "TSCO": "Tractor Supply",
}


@dataclass(frozen=True)
class Instrument:
    ticker: str
    name: str
    sector: str


UNIVERSE: tuple[Instrument, ...] = (
    Instrument("^GSPC", "S&P 500", "Major Equity Index"),
    Instrument("^NDX", "Nasdaq 100", "Major Equity Index"),
    Instrument("^DJI", "Dow Jones Industrial Average", "Major Equity Index"),
    Instrument("^RUT", "Russell 2000", "Major Equity Index"),
    Instrument("^FTSE", "FTSE 100", "Major Equity Index"),
    Instrument("^GDAXI", "DAX", "Major Equity Index"),
    Instrument("^FCHI", "CAC 40", "Major Equity Index"),
    Instrument("^N225", "Nikkei 225", "Major Equity Index"),
    Instrument("^HSI", "Hang Seng", "Major Equity Index"),
    Instrument("^AXJO", "ASX 200", "Major Equity Index"),
    Instrument("^STOXX50E", "Eurostoxx 50", "Major Equity Index"),
    Instrument("URTH", "MSCI World ETF", "Major Equity Index"),
    Instrument("EEM", "MSCI Emerging Markets ETF", "Major Equity Index"),
    Instrument("ES=F", "S&P 500 E-mini", "Equity Index Future"),
    Instrument("NQ=F", "Nasdaq 100 E-mini", "Equity Index Future"),
    Instrument("YM=F", "Dow Jones E-mini", "Equity Index Future"),
    Instrument("RTY=F", "Russell 2000 E-mini", "Equity Index Future"),
    Instrument("GC=F", "Gold", "Commodity Future"),
    Instrument("SI=F", "Silver", "Commodity Future"),
    Instrument("CL=F", "WTI Crude Oil", "Commodity Future"),
    Instrument("BZ=F", "Brent Crude Oil", "Commodity Future"),
    Instrument("NG=F", "Natural Gas", "Commodity Future"),
    Instrument("HG=F", "Copper", "Commodity Future"),
    Instrument("ALI=F", "Aluminium", "Commodity Future"),
    Instrument("ZW=F", "Wheat", "Commodity Future"),
    Instrument("ZC=F", "Corn", "Commodity Future"),
    Instrument("ZS=F", "Soybeans", "Commodity Future"),
    Instrument("CT=F", "Cotton", "Commodity Future"),
    Instrument("KC=F", "Coffee", "Commodity Future"),
    Instrument("SB=F", "Sugar", "Commodity Future"),
    Instrument("PL=F", "Platinum", "Commodity Future"),
    Instrument("PA=F", "Palladium", "Commodity Future"),
    Instrument("SPY", "SPDR S&P 500 ETF", "Broad Equity ETF"),
    Instrument("IVV", "iShares Core S&P 500 ETF", "Broad Equity ETF"),
    Instrument("VOO", "Vanguard S&P 500 ETF", "Broad Equity ETF"),
    Instrument("QQQ", "Invesco QQQ", "Broad Equity ETF"),
    Instrument("IWM", "iShares Russell 2000 ETF", "Broad Equity ETF"),
    Instrument("VTI", "Vanguard Total US Market ETF", "Broad Equity ETF"),
    Instrument("VEA", "Vanguard Developed Markets ex-US ETF", "Broad Equity ETF"),
    Instrument("VWO", "Vanguard Emerging Markets ETF", "Broad Equity ETF"),
    Instrument("EFA", "iShares MSCI EAFE ETF", "Broad Equity ETF"),
    Instrument("ACWI", "iShares MSCI ACWI ETF", "Broad Equity ETF"),
    Instrument("GLD", "SPDR Gold Shares", "Commodity ETF"),
    Instrument("IAU", "iShares Gold Trust", "Commodity ETF"),
    Instrument("SLV", "iShares Silver Trust", "Commodity ETF"),
    Instrument("USO", "United States Oil Fund", "Commodity ETF"),
    Instrument("UNG", "United States Natural Gas Fund", "Commodity ETF"),
    Instrument("PDBC", "Invesco Optimum Yield Diversified Commodity ETF", "Commodity ETF"),
    Instrument("DJP", "iPath Bloomberg Commodity ETN", "Commodity ETF"),
    Instrument("CPER", "United States Copper Index Fund", "Commodity ETF"),
    Instrument("WEAT", "Teucrium Wheat Fund", "Commodity ETF"),
    Instrument("CORN", "Teucrium Corn Fund", "Commodity ETF"),
    Instrument("SOYB", "Teucrium Soybean Fund", "Commodity ETF"),
    Instrument("6E=F", "Euro FX", "Currency Future"),
    Instrument("6J=F", "Japanese Yen", "Currency Future"),
    Instrument("6B=F", "British Pound", "Currency Future"),
    Instrument("6A=F", "Australian Dollar", "Currency Future"),
    Instrument("6C=F", "Canadian Dollar", "Currency Future"),
    Instrument("6S=F", "Swiss Franc", "Currency Future"),
    Instrument("DX-Y.NYB", "US Dollar Index", "Currency"),
    Instrument("ZT=F", "2-Year Treasury Note", "Government Bond Future"),
    Instrument("ZF=F", "5-Year Treasury Note", "Government Bond Future"),
    Instrument("ZN=F", "10-Year Treasury Note", "Government Bond Future"),
    Instrument("ZB=F", "30-Year Treasury Bond", "Government Bond Future"),
    Instrument("UB=F", "Ultra Treasury Bond", "Government Bond Future"),
)

INSTRUMENTS = {item.ticker: item for item in UNIVERSE}
TREND_UNIVERSE = tuple(dict.fromkeys((*[item.ticker for item in UNIVERSE], *COMPOUNDER_WATCHLIST)))


def instrument_label(ticker: str) -> str:
    item = INSTRUMENTS.get(ticker)
    if item:
        return f"{ticker} - {item.name}"
    return f"{ticker} - {COMPOUNDER_NAMES.get(ticker, ticker)}"


def instrument_name(ticker: str) -> str:
    item = INSTRUMENTS.get(ticker)
    if item:
        return item.name
    return COMPOUNDER_NAMES.get(ticker, ticker)


def instrument_sector(ticker: str) -> str:
    item = INSTRUMENTS.get(ticker)
    if item:
        return item.sector
    if ticker in COMPOUNDER_NAMES:
        return "Compounder Stock"
    return "Custom"


def page_setup() -> None:
    st.set_page_config(
        page_title="Time Series Momentum Dashboard",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; }
        [data-testid="stMetricValue"] { font-size: 1.8rem; }
        .small-note { color: #9aa7b8; font-size: 0.9rem; }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(154, 167, 184, 0.18);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            background: rgba(255, 255, 255, 0.025);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=60 * 30, show_spinner=False)
def download_prices(tickers: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
    raw = yf.download(
        tickers=list(tickers),
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        if "Adj Close" in raw.columns.get_level_values(0):
            prices = raw["Adj Close"]
        else:
            prices = raw["Close"]
    else:
        prices = raw[["Adj Close"]] if "Adj Close" in raw.columns else raw[["Close"]]
        prices.columns = list(tickers)

    prices = prices.apply(pd.to_numeric, errors="coerce").sort_index()
    return prices.dropna(axis=1, how="all")


@st.cache_data(ttl=60 * 60, show_spinner=False)
def download_weekly_prices(tickers: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
    raw = yf.download(
        tickers=list(tickers),
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        interval="1wk",
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        if "Adj Close" in raw.columns.get_level_values(0):
            prices = raw["Adj Close"]
        else:
            prices = raw["Close"]
    else:
        prices = raw[["Adj Close"]] if "Adj Close" in raw.columns else raw[["Close"]]
        prices.columns = list(tickers)

    prices = prices.apply(pd.to_numeric, errors="coerce").sort_index()
    return prices.dropna(axis=1, how="all")


def build_signal_table(prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker in prices.columns:
        series = prices[ticker].dropna()
        if len(series) <= LOOKBACK_BARS:
            continue

        latest = series.iloc[-1]
        prior = series.iloc[-(LOOKBACK_BARS + 1)]
        momentum = latest / prior - 1
        volatility = series.pct_change().tail(LOOKBACK_BARS).std() * np.sqrt(252)
        one_day = series.pct_change().iloc[-1]
        signal = "Long" if momentum > 0 else "Short" if momentum < 0 else "Flat"

        rows.append(
            {
                "Ticker": ticker,
                "Name": instrument_name(ticker),
                "Sector": instrument_sector(ticker),
                "Last Price": latest,
                "Lookback Price": prior,
                "Momentum": momentum,
                "1D Return": one_day,
                "Ann. Vol": volatility,
                "Signal": signal,
                "Last Date": series.index[-1].date(),
                "Lookback Date": series.index[-(LOOKBACK_BARS + 1)].date(),
            }
        )

    if not rows:
        return pd.DataFrame()

    table = pd.DataFrame(rows)
    table["Rank"] = table["Momentum"].rank(ascending=False, method="first").astype(int)
    return table.sort_values("Momentum", ascending=False).reset_index(drop=True)


def sector_summary(signals: pd.DataFrame) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame()
    return (
        signals.groupby("Sector", as_index=False)
        .agg(
            Assets=("Ticker", "count"),
            Avg_Momentum=("Momentum", "mean"),
            Longs=("Signal", lambda values: int((values == "Long").sum())),
            Shorts=("Signal", lambda values: int((values == "Short").sum())),
            Avg_Vol=("Ann. Vol", "mean"),
        )
        .sort_values("Avg_Momentum", ascending=False)
    )


def format_signal_table(signals: pd.DataFrame) -> pd.io.formats.style.Styler:
    table = signals[
        [
            "Rank",
            "Ticker",
            "Name",
            "Sector",
            "Signal",
            "Momentum",
            "1D Return",
            "Ann. Vol",
            "Last Price",
            "Lookback Price",
            "Last Date",
            "Lookback Date",
        ]
    ]
    max_abs_momentum = max(float(table["Momentum"].abs().max()), 1e-12)

    def momentum_background(value: float) -> str:
        intensity = min(abs(float(value)) / max_abs_momentum, 1.0)
        alpha = 0.12 + 0.28 * intensity
        if value >= 0:
            return f"background-color: rgba(34, 139, 74, {alpha:.3f})"
        return f"background-color: rgba(190, 57, 43, {alpha:.3f})"

    return (
        table.style.format(
            {
                "Momentum": "{:.2%}",
                "1D Return": "{:.2%}",
                "Ann. Vol": "{:.1%}",
                "Last Price": "{:,.2f}",
                "Lookback Price": "{:,.2f}",
            }
        ).map(momentum_background, subset=["Momentum"])
    )


def plot_momentum(signals: pd.DataFrame) -> go.Figure:
    chart_data = signals.sort_values("Momentum").copy()
    chart_data["Direction"] = np.where(chart_data["Momentum"] >= 0, "Long", "Short")
    fig = px.bar(
        chart_data,
        x="Momentum",
        y="Name",
        color="Direction",
        color_discrete_map={"Long": "#2f9e67", "Short": "#c9463d"},
        orientation="h",
        hover_data=["Ticker", "Sector", "Signal", "Last Price", "Lookback Price", "Lookback Date"],
        title="20-Bar Time Series Momentum by Instrument",
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#3c4043")
    fig.update_layout(
        xaxis_tickformat=".1%",
        yaxis_title="",
        xaxis_title="price[-1] / price[-20] - 1",
        height=max(520, 26 * len(signals)),
        legend_title_text="Signal",
    )
    return fig


def plot_sector_summary(summary: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        summary,
        x="Sector",
        y="Avg_Momentum",
        color="Sector",
        text=summary["Avg_Momentum"].map(lambda value: f"{value:.1%}"),
        title="Average Momentum by Asset Class",
    )
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="#3c4043")
    fig.update_layout(
        xaxis_title="",
        yaxis_title="Average momentum",
        yaxis_tickformat=".1%",
        showlegend=False,
        height=420,
    )
    return fig


def plot_price_history(prices: pd.DataFrame, ticker: str) -> go.Figure:
    series = prices[ticker].dropna()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series,
            mode="lines",
            name=ticker,
            line=dict(width=2),
        )
    )
    if len(series) > LOOKBACK_BARS:
        fig.add_trace(
            go.Scatter(
                x=[series.index[-(LOOKBACK_BARS + 1)], series.index[-1]],
                y=[series.iloc[-(LOOKBACK_BARS + 1)], series.iloc[-1]],
                mode="markers+lines",
                name="Momentum window",
                line=dict(width=3, dash="dot"),
                marker=dict(size=9),
            )
        )
    fig.update_layout(
        title=f"{instrument_name(ticker)} Price History",
        yaxis_title="Price",
        xaxis_title="",
        height=460,
    )
    return fig


def build_sma_table(weekly_prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker in weekly_prices.columns:
        series = weekly_prices[ticker].dropna()
        if len(series) < SMA_WEEKS:
            continue

        sma = series.rolling(SMA_WEEKS).mean()
        latest = series.iloc[-1]
        latest_sma = sma.iloc[-1]
        distance = latest / latest_sma - 1 if latest_sma else np.nan
        cumulative = latest / series.iloc[0] - 1 if series.iloc[0] else np.nan

        rows.append(
            {
                "Ticker": ticker,
                "Name": instrument_name(ticker),
                "Sector": instrument_sector(ticker),
                "Last Price": latest,
                "200W SMA": latest_sma,
                "Distance": distance,
                "Total Return": cumulative,
                "Weekly Bars": len(series),
                "Last Date": series.index[-1].date(),
                "First Date": series.index[0].date(),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Distance", ascending=False).reset_index(drop=True)


def selected_sma_frame(weekly_prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    series = weekly_prices[ticker].dropna()
    frame = pd.DataFrame({"Price": series})
    frame["200W SMA"] = frame["Price"].rolling(SMA_WEEKS).mean()
    frame["Distance"] = frame["Price"] / frame["200W SMA"] - 1
    return frame.dropna(subset=["Price"])


def plot_sma_price(frame: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["Price"],
            mode="lines",
            name="Weekly close",
            line=dict(width=2),
            fill="tozeroy",
            fillcolor="rgba(42, 122, 189, 0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["200W SMA"],
            mode="lines",
            name="200W SMA",
            line=dict(width=2.5, color="#d18f2f"),
        )
    )
    fig.update_layout(
        title=f"{ticker} Weekly Close vs. 200-Week SMA",
        xaxis_title="",
        yaxis_title="Adjusted weekly close",
        yaxis_type="log",
        height=500,
        legend_title_text="",
    )
    return fig


def plot_sma_distance(frame: pd.DataFrame, ticker: str) -> go.Figure:
    distance = frame.dropna(subset=["Distance"]).copy()
    distance["Color"] = np.where(distance["Distance"] >= 0, "Above SMA", "Below SMA")
    fig = px.area(
        distance,
        x=distance.index,
        y="Distance",
        color="Color",
        color_discrete_map={"Above SMA": "#2f9e67", "Below SMA": "#c9463d"},
        title=f"{ticker} Distance from 200-Week SMA",
    )
    fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="#3c4043")
    fig.update_layout(
        xaxis_title="",
        yaxis_title="Distance",
        yaxis_tickformat=".0%",
        height=340,
        legend_title_text="",
    )
    return fig


def format_sma_table(table: pd.DataFrame) -> pd.io.formats.style.Styler:
    table = table[
        [
            "Ticker",
            "Name",
            "Sector",
            "Last Price",
            "200W SMA",
            "Distance",
            "Total Return",
            "Weekly Bars",
            "Last Date",
            "First Date",
        ]
    ]
    max_abs_distance = max(float(table["Distance"].abs().max()), 1e-12)

    def distance_background(value: float) -> str:
        intensity = min(abs(float(value)) / max_abs_distance, 1.0)
        alpha = 0.12 + 0.28 * intensity
        if value >= 0:
            return f"background-color: rgba(34, 139, 74, {alpha:.3f})"
        return f"background-color: rgba(190, 57, 43, {alpha:.3f})"

    return (
        table.style.format(
            {
                "Last Price": "{:,.2f}",
                "200W SMA": "{:,.2f}",
                "Distance": "{:.1%}",
                "Total Return": "{:.0%}",
            }
        ).map(distance_background, subset=["Distance"])
    )


def compute_strategy_returns(
    prices: pd.DataFrame,
    lookback: int,
    cost_bps: float,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.Series]:
    returns = prices.pct_change()
    momentum = prices / prices.shift(lookback) - 1
    if momentum.dropna(how="all").empty:
        return pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)
    positions = np.sign(momentum).shift(1).replace([np.inf, -np.inf], np.nan).fillna(0)
    active_counts = positions.abs().sum(axis=1).replace(0, np.nan)
    weights = positions.div(active_counts, axis=0).fillna(0)
    gross_returns = (weights * returns).sum(axis=1).fillna(0)
    turnover = weights.diff().abs().sum(axis=1).fillna(0)
    net_returns = gross_returns - turnover * (cost_bps / 10000)
    net_returns = net_returns.loc[net_returns.index >= momentum.dropna(how="all").index.min()]
    return net_returns, weights.loc[net_returns.index], momentum.loc[net_returns.index], turnover.loc[net_returns.index]


def performance_metrics(returns: pd.Series) -> dict[str, float]:
    returns = returns.dropna()
    if returns.empty:
        return {
            "Total Return": np.nan,
            "Annual Return": np.nan,
            "Annual Vol": np.nan,
            "Sharpe": np.nan,
            "Max Drawdown": np.nan,
            "Win Rate": np.nan,
        }
    equity = (1 + returns).cumprod()
    annual_return = equity.iloc[-1] ** (252 / max(len(returns), 1)) - 1
    annual_vol = returns.std() * np.sqrt(252)
    sharpe = annual_return / annual_vol if annual_vol else np.nan
    drawdown = equity / equity.cummax() - 1
    return {
        "Total Return": equity.iloc[-1] - 1,
        "Annual Return": annual_return,
        "Annual Vol": annual_vol,
        "Sharpe": sharpe,
        "Max Drawdown": drawdown.min(),
        "Win Rate": (returns > 0).mean(),
    }


def metrics_frame(metrics: dict[str, float]) -> pd.DataFrame:
    rows = []
    for key, value in metrics.items():
        if key == "Sharpe":
            shown = "n/a" if pd.isna(value) else f"{value:.2f}"
        else:
            shown = "n/a" if pd.isna(value) else f"{value:.1%}"
        rows.append({"Metric": key, "Value": shown})
    return pd.DataFrame(rows)


def plot_equity_curve(strategy_returns: pd.Series) -> go.Figure:
    equity = (1 + strategy_returns.dropna()).cumprod()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity, mode="lines", name="Strategy"))
    fig.update_layout(
        title="Backtest Equity Curve",
        xaxis_title="",
        yaxis_title="Growth of $1",
        height=420,
    )
    return fig


def plot_drawdown(strategy_returns: pd.Series) -> go.Figure:
    equity = (1 + strategy_returns.dropna()).cumprod()
    drawdown = equity / equity.cummax() - 1
    fig = px.area(
        x=drawdown.index,
        y=drawdown,
        title="Strategy Drawdown",
        labels={"x": "", "y": "Drawdown"},
    )
    fig.update_layout(yaxis_tickformat=".0%", height=300, showlegend=False)
    return fig


def paper_portfolio_table(momentum: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    latest_momentum = momentum.dropna(how="all").iloc[-1]
    latest_weights = weights.reindex(momentum.index).ffill().iloc[-1]
    table = pd.DataFrame(
        {
            "Ticker": latest_momentum.index,
            "Name": [instrument_name(ticker) for ticker in latest_momentum.index],
            "Sector": [instrument_sector(ticker) for ticker in latest_momentum.index],
            "Momentum": latest_momentum.values,
            "Paper Weight": latest_weights.reindex(latest_momentum.index).fillna(0).values,
        }
    )
    table = table.loc[table["Paper Weight"].abs() > 0].copy()
    table["Paper Signal"] = np.where(table["Paper Weight"] > 0, "Long", "Short")
    return table.sort_values("Paper Weight", ascending=False).reset_index(drop=True)


def format_paper_table(table: pd.DataFrame) -> pd.io.formats.style.Styler:
    return table[
        ["Ticker", "Name", "Sector", "Paper Signal", "Momentum", "Paper Weight"]
    ].style.format({"Momentum": "{:.2%}", "Paper Weight": "{:.2%}"})


def walk_forward_table(
    strategy_returns: pd.Series,
    train_months: int,
    test_months: int,
) -> pd.DataFrame:
    returns = strategy_returns.dropna()
    if returns.empty:
        return pd.DataFrame()

    rows = []
    start = returns.index.min()
    end = returns.index.max()
    train_offset = pd.DateOffset(months=train_months)
    test_offset = pd.DateOffset(months=test_months)
    window_start = start

    while window_start + train_offset + test_offset <= end:
        train_start = window_start
        train_end = train_start + train_offset
        test_end = train_end + test_offset
        train_returns = returns.loc[(returns.index >= train_start) & (returns.index < train_end)]
        test_returns = returns.loc[(returns.index >= train_end) & (returns.index < test_end)]
        if len(train_returns) > 20 and len(test_returns) > 10:
            train_metrics = performance_metrics(train_returns)
            test_metrics = performance_metrics(test_returns)
            rows.append(
                {
                    "Train Start": train_start.date(),
                    "Train End": train_end.date(),
                    "Test End": test_end.date(),
                    "Train Sharpe": train_metrics["Sharpe"],
                    "Test Sharpe": test_metrics["Sharpe"],
                    "Test Return": test_metrics["Total Return"],
                    "Test Max DD": test_metrics["Max Drawdown"],
                    "Test Win Rate": test_metrics["Win Rate"],
                }
            )
        window_start = window_start + test_offset

    return pd.DataFrame(rows)


def monte_carlo_paths(
    strategy_returns: pd.Series,
    simulations: int,
    seed: int,
) -> pd.DataFrame:
    returns = strategy_returns.dropna().to_numpy()
    if len(returns) == 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    sampled = rng.choice(returns, size=(len(returns), simulations), replace=True)
    paths = pd.DataFrame((1 + sampled).cumprod(axis=0), index=strategy_returns.dropna().index)
    return paths


def monte_carlo_summary(paths: pd.DataFrame) -> pd.DataFrame:
    if paths.empty:
        return pd.DataFrame()
    terminal = paths.iloc[-1] - 1
    max_drawdowns = paths.div(paths.cummax()).sub(1).min()
    return pd.DataFrame(
        {
            "Metric": [
                "Terminal Return p5",
                "Terminal Return p50",
                "Terminal Return p95",
                "Max Drawdown p5",
                "Max Drawdown p50",
                "Max Drawdown p95",
            ],
            "Value": [
                np.percentile(terminal, 5),
                np.percentile(terminal, 50),
                np.percentile(terminal, 95),
                np.percentile(max_drawdowns, 5),
                np.percentile(max_drawdowns, 50),
                np.percentile(max_drawdowns, 95),
            ],
        }
    )


def plot_monte_carlo(paths: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if paths.empty:
        return fig
    quantiles = paths.quantile([0.05, 0.5, 0.95], axis=1).T
    fig.add_trace(go.Scatter(x=quantiles.index, y=quantiles[0.95], mode="lines", name="95th percentile"))
    fig.add_trace(go.Scatter(x=quantiles.index, y=quantiles[0.5], mode="lines", name="Median"))
    fig.add_trace(go.Scatter(x=quantiles.index, y=quantiles[0.05], mode="lines", name="5th percentile"))
    fig.update_layout(
        title="Monte Carlo Resampled Equity Paths",
        xaxis_title="",
        yaxis_title="Growth of $1",
        height=420,
    )
    return fig


def render_research_lab(default_tickers: list[str]) -> None:
    st.header("Strategy Research Lab")
    st.caption(
        "Backtest, paper trade, walk-forward test, and stress-test the 20-bar time-series momentum strategy."
    )

    lab_cols = st.columns([0.7, 0.3])
    with lab_cols[0]:
        lab_tickers = st.multiselect(
            "Research universe",
            [item.ticker for item in UNIVERSE],
            default=default_tickers[: min(len(default_tickers), 24)],
            format_func=instrument_label,
        )
    with lab_cols[1]:
        years = st.slider("Backtest history (years)", 2, 20, 10)
        lookback = st.slider("Momentum lookback (bars)", 5, 252, LOOKBACK_BARS)
        cost_bps = st.slider("Trading cost (bps per turnover)", 0.0, 50.0, 5.0, 0.5)

    if not lab_tickers:
        st.info("Choose at least one instrument for the research lab.")
        return

    end = date.today()
    start = end - timedelta(days=round(years * 365.25))
    with st.spinner(f"Loading {years} years of daily history for research lab..."):
        prices = download_prices(tuple(lab_tickers), start, end)

    if prices.empty:
        st.error("No research data returned. Try fewer symbols or a shorter history window.")
        return

    strategy_returns, weights, momentum, turnover = compute_strategy_returns(prices, lookback, cost_bps)
    if strategy_returns.empty:
        st.error("Not enough history to run the strategy with the selected lookback.")
        return

    tabs = st.tabs(["Backtesting", "Paper Trading", "Walk-Forward", "Monte Carlo"])

    with tabs[0]:
        st.caption("Historical simulation of the time-series momentum rule with one-bar signal delay and turnover costs.")
        metrics = performance_metrics(strategy_returns)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Return", f"{metrics['Total Return']:.1%}")
        m2.metric("Annual Return", f"{metrics['Annual Return']:.1%}")
        m3.metric("Annual Vol", f"{metrics['Annual Vol']:.1%}")
        m4.metric("Sharpe", f"{metrics['Sharpe']:.2f}")
        m5.metric("Max Drawdown", f"{metrics['Max Drawdown']:.1%}")
        st.plotly_chart(plot_equity_curve(strategy_returns), use_container_width=True)
        st.plotly_chart(plot_drawdown(strategy_returns), use_container_width=True)
        st.dataframe(metrics_frame(metrics), use_container_width=True, hide_index=True)

    with tabs[1]:
        st.caption("Current no-money target portfolio showing what the strategy would hold on the next session.")
        paper = paper_portfolio_table(momentum, weights)
        if paper.empty:
            st.info("No active paper positions on the latest signal date.")
        else:
            gross = paper["Paper Weight"].abs().sum()
            longs = int((paper["Paper Weight"] > 0).sum())
            shorts = int((paper["Paper Weight"] < 0).sum())
            latest_date = momentum.dropna(how="all").index[-1].date()
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Paper Date", str(latest_date))
            p2.metric("Gross Exposure", f"{gross:.0%}")
            p3.metric("Longs", longs)
            p4.metric("Shorts", shorts)
            st.dataframe(format_paper_table(paper), use_container_width=True, hide_index=True)
            st.caption("Paper weights are target positions for the next trading session. No orders are sent.")

    with tabs[2]:
        st.caption("Rolling train/test windows that show whether performance persists outside the fitting period.")
        train_months = st.slider("Training window (months)", 6, 60, 24)
        test_months = st.slider("Test window (months)", 1, 24, 6)
        wf = walk_forward_table(strategy_returns, train_months, test_months)
        if wf.empty:
            st.info("Not enough history for the selected walk-forward windows.")
        else:
            st.dataframe(
                wf.style.format(
                    {
                        "Train Sharpe": "{:.2f}",
                        "Test Sharpe": "{:.2f}",
                        "Test Return": "{:.1%}",
                        "Test Max DD": "{:.1%}",
                        "Test Win Rate": "{:.1%}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            fig = px.bar(wf, x="Test End", y="Test Sharpe", title="Walk-Forward Test Sharpe by Window")
            fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="#3c4043")
            st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        st.caption("Bootstrap resampling of realized strategy returns to stress-test path dependence and drawdown risk.")
        simulations = st.slider("Simulations", 100, 3000, 1000, step=100)
        seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
        paths = monte_carlo_paths(strategy_returns, simulations, int(seed))
        summary = monte_carlo_summary(paths)
        st.plotly_chart(plot_monte_carlo(paths), use_container_width=True)
        if not summary.empty:
            st.dataframe(
                summary.style.format({"Value": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )
        st.caption(
            "Monte Carlo uses bootstrap resampling of realized strategy returns. "
            "It tests path sensitivity, not a full market microstructure model."
        )


def render_sma_dashboard() -> None:
    st.header("200-Week SMA Dashboard")
    st.caption(
        "Long-horizon trend view for the same expanded cross-asset universe. "
        "Uses weekly adjusted closes from Yahoo Finance."
    )

    custom_tickers = st.text_input(
        "Add tickers",
        value="",
        placeholder="Comma-separated, e.g. GOOGL, META, SPY",
        help="Yahoo tickers only. Use BRK-B rather than BRK.B.",
    )
    extras = tuple(
        ticker.strip().upper()
        for ticker in custom_tickers.split(",")
        if ticker.strip()
    )
    tickers = tuple(dict.fromkeys((*TREND_UNIVERSE, *extras)))
    selected_tickers = st.multiselect(
        "Watchlist",
        tickers,
        default=tickers[: min(len(tickers), len(UNIVERSE))],
        format_func=instrument_label,
    )
    if not selected_tickers:
        st.info("Choose at least one ticker for the 200-week SMA view.")
        return

    end = date.today()
    start = date(2001, 1, 1)
    with st.spinner(f"Loading weekly trend history for {len(selected_tickers)} instruments..."):
        weekly_prices = download_weekly_prices(tuple(selected_tickers), start, end)

    if weekly_prices.empty:
        st.error("No weekly prices returned. Try fewer tickers or different symbols.")
        return

    missing = sorted(set(selected_tickers) - set(weekly_prices.columns))
    if missing:
        st.warning("Yahoo Finance did not return weekly prices for: " + ", ".join(missing))

    sma_table = build_sma_table(weekly_prices)
    if sma_table.empty:
        st.error(f"Need at least {SMA_WEEKS} weekly closes per ticker to compute the SMA.")
        return

    st.subheader("200W SMA Watchlist")
    st.caption("Click a row to load that ticker into the drilldown below.")
    table_event = st.dataframe(
        format_sma_table(sma_table),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="sma_watchlist_table",
    )
    selected_rows = table_event.selection.rows
    if selected_rows:
        selected_from_table = sma_table.iloc[selected_rows[0]]["Ticker"]
        st.session_state["sma_selected_ticker"] = selected_from_table

    tickers_for_drilldown = sma_table["Ticker"].tolist()
    current_selection = st.session_state.get("sma_selected_ticker", tickers_for_drilldown[0])
    if current_selection not in tickers_for_drilldown:
        current_selection = tickers_for_drilldown[0]

    selected = st.selectbox(
        "Ticker drilldown",
        tickers_for_drilldown,
        index=tickers_for_drilldown.index(current_selection),
        format_func=instrument_label,
    )
    st.session_state["sma_selected_ticker"] = selected

    frame = selected_sma_frame(weekly_prices, selected)
    latest_row = sma_table.loc[sma_table["Ticker"].eq(selected)].iloc[0]

    stat_cols = st.columns(4)
    stat_cols[0].metric("Last Price", f"{latest_row['Last Price']:,.2f}")
    stat_cols[1].metric("200W SMA", f"{latest_row['200W SMA']:,.2f}")
    stat_cols[2].metric("Distance", f"{latest_row['Distance']:.1%}")
    stat_cols[3].metric("Total Return", f"{latest_row['Total Return']:.0%}")

    st.plotly_chart(plot_sma_price(frame, selected), use_container_width=True)
    st.plotly_chart(plot_sma_distance(frame, selected), use_container_width=True)


def sidebar_controls() -> tuple[list[str], date, date]:
    st.sidebar.header("Momentum Universe")
    sectors = sorted({item.sector for item in UNIVERSE})
    chosen_sectors = st.sidebar.multiselect(
        "Asset classes",
        sectors,
        default=sectors,
    )
    available = [item for item in UNIVERSE if item.sector in chosen_sectors]
    with st.sidebar.expander("Individual instruments", expanded=False):
        chosen_tickers = st.multiselect(
            "Included instruments",
            [item.ticker for item in available],
            default=[item.ticker for item in available],
            format_func=instrument_label,
        )

    with st.sidebar.expander("Settings", expanded=False):
        end = st.date_input("End date", value=date.today())
        months = st.slider("History window (months)", 2, 36, 12)
    start = end - timedelta(days=round(months * 30.5))

    st.sidebar.markdown(
        "<p class='small-note'>Momentum uses the exact formula "
        "<code>price[-1] / price[-20] - 1</code>.</p>",
        unsafe_allow_html=True,
    )
    return chosen_tickers, start, end


def prior_average_momentum(prices: pd.DataFrame) -> float:
    prior = prices.iloc[:-1]
    if len(prior) <= LOOKBACK_BARS:
        return np.nan
    prior_signals = build_signal_table(prior)
    if prior_signals.empty:
        return np.nan
    return float(prior_signals["Momentum"].mean())


def render_momentum_dashboard() -> list[str]:
    chosen_tickers, start, end = sidebar_controls()
    if not chosen_tickers:
        st.info("Choose at least one instrument from the sidebar.")
        return []

    with st.spinner(f"Loading daily prices for {len(chosen_tickers)} momentum instruments..."):
        prices = download_prices(tuple(chosen_tickers), start, end)

    if prices.empty:
        st.error("No price data returned. Try a longer history window or fewer contracts.")
        return chosen_tickers

    missing = sorted(set(chosen_tickers) - set(prices.columns))
    if missing:
        st.warning(
            "Yahoo Finance did not return usable prices for: "
            + ", ".join(missing)
            + ". They are excluded from the current view."
        )

    signals = build_signal_table(prices)
    if signals.empty:
        st.error(f"Need at least {LOOKBACK_BARS} observations per contract to compute momentum.")
        return chosen_tickers

    summary = sector_summary(signals)
    longs = int((signals["Signal"] == "Long").sum())
    shorts = int((signals["Signal"] == "Short").sum())
    avg_mom = signals["Momentum"].mean()
    prior_avg_mom = prior_average_momentum(prices)
    avg_mom_delta = None if pd.isna(prior_avg_mom) else f"{avg_mom - prior_avg_mom:+.2%} vs prior bar"
    long_share = longs / len(signals) if len(signals) else np.nan
    long_share_delta = None if pd.isna(long_share) else f"{long_share - 0.5:+.0%} vs 50/50"
    short_share = shorts / len(signals) if len(signals) else np.nan
    short_share_delta = None if pd.isna(short_share) else f"{short_share - 0.5:+.0%} vs 50/50"
    best = signals.iloc[0]
    worst = signals.iloc[-1]

    metric_cols = st.columns(5)
    metric_cols[0].metric("Instruments", len(signals), delta=f"{len(missing)} missing")
    metric_cols[1].metric("Long Signals", longs, delta=long_share_delta)
    metric_cols[2].metric("Short Signals", shorts, delta=short_share_delta, delta_color="inverse")
    metric_cols[3].metric("Average Momentum", f"{avg_mom:.2%}", delta=avg_mom_delta)
    metric_cols[4].metric("Last Price Date", str(signals["Last Date"].max()))

    st.divider()

    left, right = st.columns([1.2, 0.8])
    with left:
        st.plotly_chart(plot_momentum(signals), use_container_width=True)
    with right:
        st.plotly_chart(plot_sector_summary(summary), use_container_width=True)
        st.subheader("Extremes")
        st.write(
            f"Strongest: **{best['Name']} ({best['Ticker']})** at "
            f"**{best['Momentum']:.2%}**."
        )
        st.write(
            f"Weakest: **{worst['Name']} ({worst['Ticker']})** at "
            f"**{worst['Momentum']:.2%}**."
        )

    st.subheader("Signal Table")
    st.caption("Click a row to load that instrument into the drilldown below.")
    table_event = st.dataframe(
        format_signal_table(signals),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="momentum_signal_table",
    )
    selected_rows = table_event.selection.rows
    if selected_rows:
        selected_from_table = signals.iloc[selected_rows[0]]["Ticker"]
        st.session_state["momentum_selected_ticker"] = selected_from_table

    tickers_for_drilldown = signals["Ticker"].tolist()
    current_selection = st.session_state.get("momentum_selected_ticker", tickers_for_drilldown[0])
    if current_selection not in tickers_for_drilldown:
        current_selection = tickers_for_drilldown[0]

    st.subheader("Single Contract Drilldown")
    selected = st.selectbox(
        "Contract",
        tickers_for_drilldown,
        index=tickers_for_drilldown.index(current_selection),
        format_func=instrument_label,
    )
    st.session_state["momentum_selected_ticker"] = selected
    st.plotly_chart(plot_price_history(prices, selected), use_container_width=True)

    with st.expander("Method notes"):
        st.markdown(
            f"""
            - Price source: Yahoo Finance via `yfinance`.
            - Momentum: latest price divided by the price {LOOKBACK_BARS} completed trading bars earlier, minus 1.
            - Signal rule: positive momentum = Long, negative momentum = Short, zero = Flat.
            - Annualized volatility uses the most recent {LOOKBACK_BARS} daily returns.
            - Futures prices can contain contract-roll effects, missing data, and Yahoo ticker availability gaps.
            """
        )

    return chosen_tickers


def main() -> None:
    page_setup()

    st.title("Investment Research Dashboard")
    st.caption(
        "Cross-asset momentum, 200-week trend analysis, and strategy research using Yahoo Finance data. "
        "Research output only, not investment advice."
    )

    section = st.sidebar.radio(
        "Section",
        ["Momentum Dashboard", "Research Lab", "200W SMA Dashboard"],
        index=0,
    )

    if section == "Momentum Dashboard":
        render_momentum_dashboard()
    elif section == "Research Lab":
        default_tickers = [item.ticker for item in UNIVERSE[:24]]
        render_research_lab(default_tickers)
    else:
        render_sma_dashboard()


if __name__ == "__main__":
    main()
