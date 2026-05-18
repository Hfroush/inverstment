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
        .small-note { color: #5f6368; font-size: 0.9rem; }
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
    fig = px.bar(
        signals.sort_values("Momentum"),
        x="Momentum",
        y="Name",
        color="Sector",
        orientation="h",
        hover_data=["Ticker", "Signal", "Last Price", "Lookback Price", "Lookback Date"],
        title="20-Bar Time Series Momentum by Instrument",
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#3c4043")
    fig.update_layout(
        xaxis_tickformat=".1%",
        yaxis_title="",
        xaxis_title="price[-1] / price[-20] - 1",
        height=max(520, 26 * len(signals)),
        legend_title_text="Asset Class",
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
    with st.spinner("Downloading weekly equity data from Yahoo Finance..."):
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

    selected = st.selectbox(
        "Ticker drilldown",
        sma_table["Ticker"].tolist(),
        index=0,
        format_func=instrument_label,
    )
    frame = selected_sma_frame(weekly_prices, selected)
    latest_row = sma_table.loc[sma_table["Ticker"].eq(selected)].iloc[0]

    stat_cols = st.columns(4)
    stat_cols[0].metric("Last Price", f"{latest_row['Last Price']:,.2f}")
    stat_cols[1].metric("200W SMA", f"{latest_row['200W SMA']:,.2f}")
    stat_cols[2].metric("Distance", f"{latest_row['Distance']:.1%}")
    stat_cols[3].metric("Total Return", f"{latest_row['Total Return']:.0%}")

    st.plotly_chart(plot_sma_price(frame, selected), use_container_width=True)
    st.plotly_chart(plot_sma_distance(frame, selected), use_container_width=True)

    st.subheader("200W SMA Watchlist")
    st.dataframe(format_sma_table(sma_table), use_container_width=True, hide_index=True)


def sidebar_controls() -> tuple[list[str], date, date]:
    st.sidebar.header("Universe")
    sectors = sorted({item.sector for item in UNIVERSE})
    chosen_sectors = st.sidebar.multiselect(
        "Asset classes",
        sectors,
        default=sectors,
    )
    available = [item for item in UNIVERSE if item.sector in chosen_sectors]
    chosen_tickers = st.sidebar.multiselect(
        "Contracts",
        [item.ticker for item in available],
        default=[item.ticker for item in available],
        format_func=lambda ticker: f"{ticker} - {INSTRUMENTS[ticker].name}",
    )

    st.sidebar.header("Data")
    end = st.sidebar.date_input("End date", value=date.today())
    months = st.sidebar.slider("History window (months)", 2, 36, 12)
    start = end - timedelta(days=round(months * 30.5))

    st.sidebar.markdown(
        "<p class='small-note'>Momentum uses the exact formula "
        "<code>price[-1] / price[-20] - 1</code>.</p>",
        unsafe_allow_html=True,
    )
    return chosen_tickers, start, end


def main() -> None:
    page_setup()

    st.title("Time Series Momentum Dashboard")
    st.caption(
        "Cross-asset futures momentum using Yahoo Finance data. "
        "Signals are descriptive research outputs, not investment advice."
    )

    chosen_tickers, start, end = sidebar_controls()
    if not chosen_tickers:
        st.info("Choose at least one contract from the sidebar.")
        return

    with st.spinner("Downloading futures data from Yahoo Finance..."):
        prices = download_prices(tuple(chosen_tickers), start, end)

    if prices.empty:
        st.error("No price data returned. Try a longer history window or fewer contracts.")
        return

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
        return

    summary = sector_summary(signals)
    longs = int((signals["Signal"] == "Long").sum())
    shorts = int((signals["Signal"] == "Short").sum())
    avg_mom = signals["Momentum"].mean()
    best = signals.iloc[0]
    worst = signals.iloc[-1]

    metric_cols = st.columns(5)
    metric_cols[0].metric("Contracts", len(signals))
    metric_cols[1].metric("Long Signals", longs)
    metric_cols[2].metric("Short Signals", shorts)
    metric_cols[3].metric("Average Momentum", f"{avg_mom:.2%}")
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
    st.dataframe(format_signal_table(signals), use_container_width=True, hide_index=True)

    st.subheader("Single Contract Drilldown")
    selected = st.selectbox(
        "Contract",
        signals["Ticker"].tolist(),
        format_func=lambda ticker: f"{ticker} - {INSTRUMENTS.get(ticker, Instrument(ticker, ticker, 'Custom')).name}",
    )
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

    st.divider()
    render_sma_dashboard()


if __name__ == "__main__":
    main()
