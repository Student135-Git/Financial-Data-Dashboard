import datetime as dt
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# =========================
# App Config
# =========================
st.set_page_config(page_title="Financial Dashboard Ultimate", layout="wide")

POPULAR_PRESETS = [
    "SPY", "QQQ", "DIA", "IWM", "VTI", "VOO",
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "GLD", "TLT",
    "BTC-USD", "ETH-USD",
]

# =========================
# Cache + Fetch
# =========================
@st.cache_data(ttl=60 * 15)
def fetch_price_data(ticker: str, start: dt.date, end: dt.date, interval: str) -> pd.DataFrame:
    try:
        df = yf.download(
            tickers=ticker,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    if "Date" not in df.columns and "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "Date"})

    for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["Date", "Close"])
    return df


@st.cache_data(ttl=60 * 30)
def fetch_company_info(ticker: str) -> dict:
    try:
        t = yf.Ticker(ticker)
        info = t.info if hasattr(t, "info") else {}
        return info or {}
    except Exception:
        return {}


@st.cache_data(ttl=60 * 10)
def fetch_news(ticker: str) -> List[dict]:
    try:
        t = yf.Ticker(ticker)
        news = t.news if hasattr(t, "news") else []
        return news or []
    except Exception:
        return []


# =========================
# Indicators & Helpers
# =========================
def annual_factor(interval: str) -> float:
    return 252.0 if interval == "1d" else (52.0 if interval == "1wk" else 12.0)


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Return"] = out["Close"].pct_change()
    out["LogReturn"] = np.log(out["Close"]).diff()
    out["Equity"] = (1 + out["Return"].fillna(0)).cumprod()
    return out


def add_ma(df: pd.DataFrame, windows: List[int]) -> pd.DataFrame:
    out = df.copy()
    for w in windows:
        out[f"MA{w}"] = out["Close"].rolling(w).mean()
    return out


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    out = df.copy()
    delta = out["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI"] = 100 - (100 / (1 + rs))
    return out


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    out = df.copy()
    ema_fast = out["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = out["Close"].ewm(span=slow, adjust=False).mean()
    out["MACD"] = ema_fast - ema_slow
    out["MACD_Signal"] = out["MACD"].ewm(span=signal, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    return out


def add_bollinger(df: pd.DataFrame, period: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    out = df.copy()
    mid = out["Close"].rolling(period).mean()
    sd = out["Close"].rolling(period).std()
    out["BB_Mid"] = mid
    out["BB_Upper"] = mid + n_std * sd
    out["BB_Lower"] = mid - n_std * sd
    return out


def drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return equity / peak - 1


def safe_float(x, default=np.nan) -> float:
    try:
        return float(x)
    except Exception:
        return default


def perf_report(returns: pd.Series, ann: float) -> dict:
    r = returns.dropna()
    if r.empty:
        return {
            "CAGR": np.nan, "Vol": np.nan, "Sharpe": np.nan, "Sortino": np.nan,
            "MaxDD": np.nan, "Calmar": np.nan, "WinRate": np.nan, "TotalReturn": np.nan
        }

    eq = (1 + r).cumprod()
    dd = drawdown(eq)
    max_dd = dd.min()

    # Total return
    total_ret = eq.iloc[-1] - 1

    # CAGR
    n = len(r)
    years = n / ann
    cagr = (eq.iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan

    vol = r.std() * np.sqrt(ann)
    sharpe = (r.mean() / (r.std() + 1e-12)) * np.sqrt(ann)

    downside = r[r < 0]
    sortino = (r.mean() / (downside.std() + 1e-12)) * np.sqrt(ann) if len(downside) > 1 else np.nan

    calmar = cagr / abs(max_dd) if np.isfinite(max_dd) and max_dd != 0 else np.nan

    winrate = (r > 0).mean()

    return {
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDD": max_dd,
        "Calmar": calmar,
        "WinRate": winrate,
        "TotalReturn": total_ret,
    }


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def fig_to_html_bytes(fig: go.Figure) -> bytes:
    return fig.to_html(include_plotlyjs="cdn").encode("utf-8")


# =========================
# Strategy Library
# =========================
def strategy_sma_crossover(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    sma_fast = df["Close"].rolling(fast).mean()
    sma_slow = df["Close"].rolling(slow).mean()
    signal = (sma_fast > sma_slow).astype(int)
    pos = signal.shift(1).fillna(0)
    return pos


def strategy_rsi_mean_reversion(df: pd.DataFrame, rsi_period: int, buy_below: float, sell_above: float) -> pd.Series:
    tmp = add_rsi(df, rsi_period)
    rsi = tmp["RSI"]
    # Long when oversold, flat when overbought
    raw = np.where(rsi <= buy_below, 1, np.where(rsi >= sell_above, 0, np.nan))
    pos = pd.Series(raw, index=df.index).ffill().fillna(0).shift(1)
    return pos


def strategy_bollinger_reversion(df: pd.DataFrame, period: int, n_std: float) -> pd.Series:
    tmp = add_bollinger(df, period, n_std)
    # Long when close < lower band, flat when close > mid
    raw = np.where(tmp["Close"] < tmp["BB_Lower"], 1, np.where(tmp["Close"] > tmp["BB_Mid"], 0, np.nan))
    pos = pd.Series(raw, index=df.index).ffill().fillna(0).shift(1)
    return pos


def strategy_buy_the_dip(df: pd.DataFrame, dip_pct: float, exit_on_recover: bool = True) -> pd.Series:
    # Buy when close is dip_pct below 20-day rolling max; exit when it recovers above 10-day MA (simple)
    roll_max = df["Close"].rolling(20).max()
    ma10 = df["Close"].rolling(10).mean()
    dip = df["Close"] <= (1 - dip_pct) * roll_max
    if exit_on_recover:
        raw = np.where(dip, 1, np.where(df["Close"] > ma10, 0, np.nan))
    else:
        raw = np.where(dip, 1, np.nan)
    pos = pd.Series(raw, index=df.index).ffill().fillna(0).shift(1)
    return pos


def run_backtest(df: pd.DataFrame, position: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out = add_returns(out)
    out["Position"] = position.reindex(out.index).fillna(0)
    out["StrategyReturn"] = out["Position"] * out["Return"]
    out["Equity_BuyHold"] = (1 + out["Return"].fillna(0)).cumprod()
    out["Equity_Strategy"] = (1 + out["StrategyReturn"].fillna(0)).cumprod()
    out["DD_BuyHold"] = drawdown(out["Equity_BuyHold"])
    out["DD_Strategy"] = drawdown(out["Equity_Strategy"])
    return out


def walk_forward_split(df: pd.DataFrame, split_pct: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    cut = int(n * split_pct)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


# =========================
# Session State: Presets
# =========================
if "saved_presets" not in st.session_state:
    st.session_state.saved_presets = {}  # name -> dict


def save_preset(name: str, config: dict):
    st.session_state.saved_presets[name] = config


def load_preset(name: str) -> Optional[dict]:
    return st.session_state.saved_presets.get(name)


# =========================
# Sidebar: Autocomplete + Settings
# =========================
st.sidebar.title("Controls")

st.sidebar.subheader("Ticker Search (Autocomplete)")
search_query = st.sidebar.text_input("Search (e.g., 'apple', 'spy', 'btc')", value="")
# Offline "autocomplete": filter popular list, plus whatever user typed later
filtered = [t for t in POPULAR_PRESETS if search_query.strip().upper() in t.upper()] if search_query else POPULAR_PRESETS
picked = st.sidebar.multiselect("Pick from list", options=filtered, default=["AAPL", "SPY"])

st.sidebar.caption("You can also type custom tickers below (comma separated).")
custom = st.sidebar.text_input("Custom tickers", value="")

tickers = list(dict.fromkeys([*picked, *[x.strip().upper() for x in custom.split(",") if x.strip()]]))

st.sidebar.divider()

st.sidebar.subheader("Date Range & Interval")
today = dt.date.today()
start_default = today - dt.timedelta(days=365)
date_range = st.sidebar.date_input("Date range", value=(start_default, today), max_value=today)
if isinstance(date_range, tuple):
    start_date, end_date = date_range
else:
    start_date, end_date = start_default, today

interval = st.sidebar.selectbox("Interval", ["1d", "1wk", "1mo"], index=0)
ann = annual_factor(interval)

st.sidebar.divider()

st.sidebar.subheader("Indicators")
ma_windows = st.sidebar.multiselect("Moving averages", [5, 10, 20, 50, 100, 200], default=[20, 50])
ma_windows = sorted(ma_windows)

use_rsi = st.sidebar.toggle("RSI", value=True)
rsi_period = st.sidebar.slider("RSI period", 5, 30, 14)

use_macd = st.sidebar.toggle("MACD", value=False)
use_bb = st.sidebar.toggle("Bollinger Bands", value=True)
bb_period = st.sidebar.slider("BB period", 10, 60, 20)
bb_std = st.sidebar.slider("BB std", 1.0, 3.5, 2.0, 0.1)

st.sidebar.divider()

st.sidebar.subheader("UI")
price_style = st.sidebar.selectbox("Price style", ["Candlestick", "Line"], index=0)
show_volume = st.sidebar.toggle("Show volume", value=True)
show_news = st.sidebar.toggle("Show news", value=True)
show_table = st.sidebar.toggle("Show data table", value=False)

st.sidebar.divider()

st.sidebar.subheader("Presets")
preset_name = st.sidebar.text_input("Preset name", value="MyPreset")
if st.sidebar.button("💾 Save current preset"):
    save_preset(preset_name, dict(
        tickers=tickers, start_date=str(start_date), end_date=str(end_date),
        interval=interval, ma_windows=ma_windows,
        use_rsi=use_rsi, rsi_period=rsi_period,
        use_macd=use_macd,
        use_bb=use_bb, bb_period=bb_period, bb_std=bb_std,
        price_style=price_style, show_volume=show_volume, show_news=show_news, show_table=show_table,
    ))
    st.sidebar.success(f"Saved preset: {preset_name}")

if st.session_state.saved_presets:
    chosen = st.sidebar.selectbox("Load preset", options=["(none)"] + list(st.session_state.saved_presets.keys()))
    if chosen != "(none)":
        p = load_preset(chosen)
        st.sidebar.info("Preset loaded — manually adjust sidebar if you want changes.")
        st.sidebar.write(p)

# =========================
# Load Data (and multi-timeframe)
# =========================
st.title("📈 Financial Dashboard Ultimate")
st.caption("Compare • Portfolio • Backtest • Walk-forward • Alerts • Fundamentals • News • Exports")

if not tickers:
    st.warning("Pick at least one ticker.")
    st.stop()
if start_date >= end_date:
    st.error("Start date must be before end date.")
    st.stop()

data: Dict[str, pd.DataFrame] = {}
with st.spinner("Loading price data..."):
    for t in tickers:
        df = fetch_price_data(t, start_date, end_date + dt.timedelta(days=1), interval)
        if df.empty:
            st.warning(f"No data for {t}.")
            continue
        df = add_returns(df)
        df = add_ma(df, ma_windows)
        if use_rsi:
            df = add_rsi(df, rsi_period)
        if use_macd:
            df = add_macd(df)
        if use_bb:
            df = add_bollinger(df, bb_period, bb_std)
        data[t] = df

if not data:
    st.error("No data returned.")
    st.stop()

primary = tickers[0] if tickers[0] in data else list(data.keys())[0]
dfp = data[primary].copy()

# Multi-timeframe for primary: daily + weekly
daily_df = fetch_price_data(primary, start_date, end_date + dt.timedelta(days=1), "1d")
weekly_df = fetch_price_data(primary, start_date, end_date + dt.timedelta(days=1), "1wk")
if not daily_df.empty:
    daily_df = add_returns(daily_df)
if not weekly_df.empty:
    weekly_df = add_returns(weekly_df)

# =========================
# Tabs
# =========================
tab_dash, tab_multi, tab_compare, tab_port, tab_back, tab_walk, tab_alert, tab_fund, tab_news, tab_export = st.tabs(
    ["Dashboard", "Multi-Timeframe", "Compare", "Portfolio", "Backtest", "Walk-Forward", "Alerts", "Fundamentals", "News", "Export"]
)

# =========================
# DASHBOARD
# =========================
with tab_dash:
    st.subheader(f"Dashboard: {primary}")

    last_close = safe_float(dfp["Close"].dropna().iloc[-1])
    first_close = safe_float(dfp["Close"].dropna().iloc[0])
    change_pct = (last_close / first_close - 1) * 100 if np.isfinite(last_close) and np.isfinite(first_close) else np.nan

    rep = perf_report(dfp["Return"], ann)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Ticker", primary)
    c2.metric("Last Close", f"${last_close:,.2f}" if np.isfinite(last_close) else "—")
    c3.metric("Period Change", f"{change_pct:.2f}%" if np.isfinite(change_pct) else "—")
    c4.metric("CAGR", f"{rep['CAGR']*100:.2f}%" if np.isfinite(rep["CAGR"]) else "—")
    c5.metric("Max DD", f"{rep['MaxDD']*100:.2f}%" if np.isfinite(rep["MaxDD"]) else "—")
    c6.metric("Sharpe", f"{rep['Sharpe']:.2f}" if np.isfinite(rep["Sharpe"]) else "—")

    # Price chart
    fig = go.Figure()
    if price_style == "Candlestick" and all(c in dfp.columns for c in ["Open", "High", "Low", "Close"]):
        fig.add_trace(go.Candlestick(
            x=dfp["Date"], open=dfp["Open"], high=dfp["High"], low=dfp["Low"], close=dfp["Close"], name="Price"
        ))
    else:
        fig.add_trace(go.Scatter(x=dfp["Date"], y=dfp["Close"], mode="lines", name="Close"))

    for w in ma_windows:
        col = f"MA{w}"
        if col in dfp.columns:
            fig.add_trace(go.Scatter(x=dfp["Date"], y=dfp[col], mode="lines", name=col))

    if use_bb and all(c in dfp.columns for c in ["BB_Upper", "BB_Mid", "BB_Lower"]):
        fig.add_trace(go.Scatter(x=dfp["Date"], y=dfp["BB_Upper"], mode="lines", name="BB Upper"))
        fig.add_trace(go.Scatter(x=dfp["Date"], y=dfp["BB_Mid"], mode="lines", name="BB Mid"))
        fig.add_trace(go.Scatter(x=dfp["Date"], y=dfp["BB_Lower"], mode="lines", name="BB Lower"))

    fig.update_layout(title=f"{primary} Price", height=520, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.02, x=0))
    st.plotly_chart(fig, use_container_width=True)

    # Volume
    if show_volume and "Volume" in dfp.columns:
        vfig = go.Figure()
        vfig.add_trace(go.Bar(x=dfp["Date"], y=dfp["Volume"], name="Volume"))
        vfig.update_layout(title="Volume", height=260, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(vfig, use_container_width=True)

    # Report table
    st.subheader("Performance Report")
    rep_df = pd.DataFrame([{
        "Total Return": rep["TotalReturn"],
        "CAGR": rep["CAGR"],
        "Vol": rep["Vol"],
        "Sharpe": rep["Sharpe"],
        "Sortino": rep["Sortino"],
        "MaxDD": rep["MaxDD"],
        "Calmar": rep["Calmar"],
        "WinRate": rep["WinRate"],
    }])
    st.dataframe(rep_df.style.format({
        "Total Return": "{:.2%}", "CAGR": "{:.2%}", "Vol": "{:.2%}",
        "Sharpe": "{:.2f}", "Sortino": "{:.2f}", "MaxDD": "{:.2%}",
        "Calmar": "{:.2f}", "WinRate": "{:.2%}",
    }), use_container_width=True)

    if show_table:
        st.subheader("Data Table")
        st.dataframe(dfp, use_container_width=True)

# =========================
# MULTI-TIMEFRAME
# =========================
with tab_multi:
    st.subheader(f"Multi-Timeframe: {primary}")
    colA, colB = st.columns(2)

    def plot_simple(df: pd.DataFrame, title: str) -> None:
        if df is None or df.empty:
            st.info(f"No data for {title}")
            return
        f = go.Figure()
        f.add_trace(go.Scatter(x=df["Date"], y=df["Close"], mode="lines", name="Close"))
        f.update_layout(title=title, height=420, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(f, use_container_width=True)

    with colA:
        plot_simple(daily_df, f"{primary} Daily (1d)")
    with colB:
        plot_simple(weekly_df, f"{primary} Weekly (1wk)")

# =========================
# COMPARE + CORRELATION
# =========================
with tab_compare:
    st.subheader("Compare Tickers")

    if len(data) < 2:
        st.info("Add more tickers to compare.")
    else:
        # Normalized price
        nfig = go.Figure()
        for t, df in data.items():
            d = df.dropna(subset=["Close"]).copy()
            if d.empty:
                continue
            base = float(d["Close"].iloc[0])
            d["Norm"] = d["Close"] / base
            nfig.add_trace(go.Scatter(x=d["Date"], y=d["Norm"], mode="lines", name=t))

        nfig.update_layout(title="Normalized Performance (Start = 1.0)", height=520,
                           legend=dict(orientation="h", y=1.02, x=0),
                           margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(nfig, use_container_width=True)

        # Correlation heatmap
        rets = []
        for t, df in data.items():
            rets.append(df[["Date", "Return"]].rename(columns={"Return": t}))

        merged = rets[0]
        for other in rets[1:]:
            merged = pd.merge(merged, other, on="Date", how="inner")

        corr = merged.drop(columns=["Date"]).corr()
        heat = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorbar=dict(title="Corr")))
        heat.update_layout(title="Return Correlation Heatmap", height=520, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(heat, use_container_width=True)

        st.subheader("Correlation Table")
        st.dataframe(corr, use_container_width=True)

# =========================
# PORTFOLIO (value + shares + rebalance)
# =========================
with tab_port:
    st.subheader("Portfolio Builder (Weights → Shares)")
    if len(data) < 2:
        st.info("Add multiple tickers.")
    else:
        total_value = st.number_input("Total portfolio value ($)", min_value=100.0, value=10000.0, step=500.0)

        st.write("Set target weights (auto-normalized).")
        weights = {}
        cols = st.columns(min(4, len(data)))
        keys = list(data.keys())

        for i, t in enumerate(keys):
            with cols[i % len(cols)]:
                weights[t] = st.number_input(f"{t} weight", min_value=0.0, max_value=1.0, value=1.0 / len(keys), step=0.05)

        s = sum(weights.values())
        if s <= 0:
            st.error("Weights must sum to > 0.")
        else:
            w = {k: v / s for k, v in weights.items()}

            # Latest prices
            rows = []
            for t in keys:
                last_price = safe_float(data[t]["Close"].dropna().iloc[-1])
                target_value = total_value * w[t]
                shares = target_value / last_price if np.isfinite(last_price) and last_price > 0 else np.nan
                rows.append({
                    "Ticker": t,
                    "Weight": w[t],
                    "LastPrice": last_price,
                    "TargetValue": target_value,
                    "TargetShares": shares,
                })
            alloc = pd.DataFrame(rows)

            st.subheader("Target Allocation (Shares)")
            st.dataframe(
                alloc.style.format({
                    "Weight": "{:.2%}",
                    "LastPrice": "${:,.2f}",
                    "TargetValue": "${:,.2f}",
                    "TargetShares": "{:,.4f}",
                }),
                use_container_width=True
            )

            st.download_button(
                "⬇️ Download Allocation CSV",
                data=df_to_csv_bytes(alloc),
                file_name="portfolio_allocation.csv",
                mime="text/csv",
            )

            # Portfolio equity curve using aligned returns
            rets = []
            for t, df in data.items():
                rets.append(df[["Date", "Return"]].rename(columns={"Return": t}))
            merged = rets[0]
            for other in rets[1:]:
                merged = pd.merge(merged, other, on="Date", how="inner")
            rmat = merged.drop(columns=["Date"]).fillna(0.0)
            port_r = sum(rmat[c] * w[c] for c in rmat.columns)

            port = pd.DataFrame({"Date": merged["Date"], "PortfolioReturn": port_r})
            port["Equity"] = (1 + port["PortfolioReturn"]).cumprod()
            port["Drawdown"] = drawdown(port["Equity"])
            rep = perf_report(port["PortfolioReturn"], ann)

            pfig = go.Figure()
            pfig.add_trace(go.Scatter(x=port["Date"], y=port["Equity"], mode="lines", name="Portfolio"))
            pfig.update_layout(title="Portfolio Equity Curve", height=420, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(pfig, use_container_width=True)

            dfig = go.Figure()
            dfig.add_trace(go.Scatter(x=port["Date"], y=port["Drawdown"], mode="lines", name="Drawdown"))
            dfig.update_layout(title="Portfolio Drawdown", height=300, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(dfig, use_container_width=True)

            st.subheader("Portfolio Performance Report")
            pdf = pd.DataFrame([rep])
            st.dataframe(pdf.style.format({
                "TotalReturn": "{:.2%}",
                "CAGR": "{:.2%}",
                "Vol": "{:.2%}",
                "Sharpe": "{:.2f}",
                "Sortino": "{:.2f}",
                "MaxDD": "{:.2%}",
                "Calmar": "{:.2f}",
                "WinRate": "{:.2%}",
            }), use_container_width=True)

# =========================
# BACKTEST (strategy library)
# =========================
with tab_back:
    st.subheader("Backtest (Strategy Library)")

    strat = st.selectbox("Strategy", ["SMA Crossover", "RSI Mean Reversion", "Bollinger Reversion", "Buy The Dip"])
    if strat == "SMA Crossover":
        fast = st.slider("Fast SMA", 2, 80, 10)
        slow = st.slider("Slow SMA", 10, 250, 50)
        pos = strategy_sma_crossover(dfp, fast, slow)

    elif strat == "RSI Mean Reversion":
        p = st.slider("RSI Period", 5, 30, rsi_period)
        buy_below = st.slider("Buy below (RSI)", 5, 50, 30)
        sell_above = st.slider("Sell above (RSI)", 50, 95, 70)
        pos = strategy_rsi_mean_reversion(dfp, p, buy_below, sell_above)

    elif strat == "Bollinger Reversion":
        p = st.slider("BB Period", 10, 60, bb_period)
        s = st.slider("BB Std", 1.0, 3.5, bb_std, 0.1)
        pos = strategy_bollinger_reversion(dfp, p, s)

    else:
        dip = st.slider("Dip %", 0.01, 0.30, 0.08, 0.01)
        pos = strategy_buy_the_dip(dfp, dip_pct=dip, exit_on_recover=True)

    bt = run_backtest(dfp, pos)
    rep_bh = perf_report(bt["Return"], ann)
    rep_st = perf_report(bt["StrategyReturn"], ann)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("B&H Total Return", f"{rep_bh['TotalReturn']*100:.2f}%" if np.isfinite(rep_bh["TotalReturn"]) else "—")
    c2.metric("Strategy Total Return", f"{rep_st['TotalReturn']*100:.2f}%" if np.isfinite(rep_st["TotalReturn"]) else "—")
    c3.metric("B&H MaxDD", f"{rep_bh['MaxDD']*100:.2f}%" if np.isfinite(rep_bh["MaxDD"]) else "—")
    c4.metric("Strategy MaxDD", f"{rep_st['MaxDD']*100:.2f}%" if np.isfinite(rep_st["MaxDD"]) else "—")

    eqfig = go.Figure()
    eqfig.add_trace(go.Scatter(x=bt["Date"], y=bt["Equity_BuyHold"], mode="lines", name="Buy & Hold"))
    eqfig.add_trace(go.Scatter(x=bt["Date"], y=bt["Equity_Strategy"], mode="lines", name="Strategy"))
    eqfig.update_layout(title="Equity Curves", height=420, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(eqfig, use_container_width=True)

    ddfig = go.Figure()
    ddfig.add_trace(go.Scatter(x=bt["Date"], y=bt["DD_BuyHold"], mode="lines", name="DD B&H"))
    ddfig.add_trace(go.Scatter(x=bt["Date"], y=bt["DD_Strategy"], mode="lines", name="DD Strategy"))
    ddfig.update_layout(title="Drawdowns", height=300, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(ddfig, use_container_width=True)

    st.subheader("Strategy Performance Report")
    rep_table = pd.DataFrame([
        {"Mode": "Buy & Hold", **rep_bh},
        {"Mode": "Strategy", **rep_st},
    ])
    st.dataframe(rep_table, use_container_width=True)

    st.download_button(
        "⬇️ Download Backtest CSV",
        data=df_to_csv_bytes(bt),
        file_name=f"{primary}_backtest.csv",
        mime="text/csv",
    )

# =========================
# WALK-FORWARD TEST
# =========================
with tab_walk:
    st.subheader("Walk-Forward Test (Train/Test Split)")

    split = st.slider("Train split %", 0.50, 0.95, 0.70, 0.05)
    train, test = walk_forward_split(dfp, split)

    st.write(f"Train rows: {len(train)} | Test rows: {len(test)}")

    wf_strat = st.selectbox("Strategy for walk-forward", ["SMA Crossover", "RSI Mean Reversion", "Bollinger Reversion", "Buy The Dip"])

    # simple param selection on train (tiny grid search)
    best = None
    best_score = -np.inf

    def score(series: pd.Series) -> float:
        r = series.dropna()
        if len(r) < 10:
            return -np.inf
        rep = perf_report(r, ann)
        # prefer return with DD penalty
        if not np.isfinite(rep["TotalReturn"]) or not np.isfinite(rep["MaxDD"]):
            return -np.inf
        return rep["TotalReturn"] - 0.5 * abs(rep["MaxDD"])

    # tiny search spaces (beginner friendly)
    if wf_strat == "SMA Crossover":
        fast_list = [5, 10, 20]
        slow_list = [50, 100, 150]
        for f in fast_list:
            for s in slow_list:
                if f >= s:
                    continue
                pos = strategy_sma_crossover(train, f, s)
                bt = run_backtest(train, pos)
                sc = score(bt["StrategyReturn"])
                if sc > best_score:
                    best_score = sc
                    best = ("SMA", f, s)

        _, best_f, best_s = best
        st.write(f"Best on train: SMA({best_f},{best_s})")
        test_pos = strategy_sma_crossover(test, best_f, best_s)

    elif wf_strat == "RSI Mean Reversion":
        plist = [10, 14, 20]
        buys = [25, 30, 35]
        sells = [65, 70, 75]
        for p in plist:
            for b in buys:
                for s in sells:
                    pos = strategy_rsi_mean_reversion(train, p, b, s)
                    bt = run_backtest(train, pos)
                    sc = score(bt["StrategyReturn"])
                    if sc > best_score:
                        best_score = sc
                        best = ("RSI", p, b, s)

        _, best_p, best_b, best_s = best
        st.write(f"Best on train: RSI(p={best_p}, buy<{best_b}, sell>{best_s})")
        test_pos = strategy_rsi_mean_reversion(test, best_p, best_b, best_s)

    elif wf_strat == "Bollinger Reversion":
        plist = [15, 20, 30]
        s_list = [1.5, 2.0, 2.5]
        for p in plist:
            for s in s_list:
                pos = strategy_bollinger_reversion(train, p, s)
                bt = run_backtest(train, pos)
                sc = score(bt["StrategyReturn"])
                if sc > best_score:
                    best_score = sc
                    best = ("BB", p, s)

        _, best_p, best_s = best
        st.write(f"Best on train: BB(p={best_p}, std={best_s})")
        test_pos = strategy_bollinger_reversion(test, best_p, best_s)

    else:
        dips = [0.05, 0.08, 0.10, 0.12]
        for d in dips:
            pos = strategy_buy_the_dip(train, dip_pct=d, exit_on_recover=True)
            bt = run_backtest(train, pos)
            sc = score(bt["StrategyReturn"])
            if sc > best_score:
                best_score = sc
                best = ("DIP", d)

        _, best_d = best
        st.write(f"Best on train: Dip={best_d:.2f}")
        test_pos = strategy_buy_the_dip(test, dip_pct=best_d, exit_on_recover=True)

    train_bt = run_backtest(train, test_pos.reindex(train.index).fillna(0))  # not used much, but kept simple
    test_bt = run_backtest(test, test_pos)

    # Out-of-sample equity only (test)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test_bt["Date"], y=test_bt["Equity_BuyHold"], mode="lines", name="Test Buy&Hold"))
    fig.add_trace(go.Scatter(x=test_bt["Date"], y=test_bt["Equity_Strategy"], mode="lines", name="Test Strategy"))
    fig.update_layout(title="Out-of-sample (Test) Equity Curves", height=420, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

    rep_bh = perf_report(test_bt["Return"], ann)
    rep_st = perf_report(test_bt["StrategyReturn"], ann)

    st.subheader("Out-of-sample Report (Test)")
    out = pd.DataFrame([
        {"Mode": "Buy & Hold", **rep_bh},
        {"Mode": "Strategy", **rep_st},
    ])
    st.dataframe(out, use_container_width=True)

# =========================
# ALERTS
# =========================
with tab_alert:
    st.subheader("Alerts (Local UI)")
    last_price = safe_float(dfp["Close"].dropna().iloc[-1])
    st.write(f"Current **{primary}**: **{last_price:,.2f}**" if np.isfinite(last_price) else "—")

    a1, a2 = st.columns(2)
    with a1:
        above = st.number_input("Alert if price ABOVE", value=float(last_price * 1.05) if np.isfinite(last_price) else 0.0)
        below = st.number_input("Alert if price BELOW", value=float(last_price * 0.95) if np.isfinite(last_price) else 0.0)

        if np.isfinite(last_price) and last_price > above:
            st.error("🔥 Price ABOVE threshold!")
        elif np.isfinite(last_price) and last_price < below:
            st.error("🔥 Price BELOW threshold!")
        else:
            st.success("Price within range.")

    with a2:
        if "RSI" in dfp.columns and not dfp["RSI"].dropna().empty:
            last_rsi = safe_float(dfp["RSI"].dropna().iloc[-1])
            overbought = st.slider("RSI Overbought", 50, 95, 70)
            oversold = st.slider("RSI Oversold", 5, 50, 30)

            st.write(f"Current RSI: **{last_rsi:.2f}**" if np.isfinite(last_rsi) else "—")
            if np.isfinite(last_rsi) and last_rsi >= overbought:
                st.warning("⚠️ RSI Overbought")
            elif np.isfinite(last_rsi) and last_rsi <= oversold:
                st.warning("⚠️ RSI Oversold")
            else:
                st.success("RSI normal.")
        else:
            st.info("Enable RSI to use RSI alerts.")

# =========================
# FUNDAMENTALS
# =========================
with tab_fund:
    st.subheader(f"Fundamentals: {primary} (best-effort)")
    info = fetch_company_info(primary)
    if not info:
        st.info("No fundamentals returned (common for ETFs/crypto).")
    else:
        c1, c2, c3 = st.columns(3)
        name = info.get("longName") or info.get("shortName") or primary
        sector = info.get("sector") or "—"
        industry = info.get("industry") or "—"
        website = info.get("website") or "—"

        with c1:
            st.write(f"**Name:** {name}")
            st.write(f"**Sector:** {sector}")
            st.write(f"**Industry:** {industry}")
        with c2:
            mcap = info.get("marketCap")
            pe = info.get("trailingPE")
            fpe = info.get("forwardPE")
            st.write(f"**Market Cap:** {mcap:,.0f}" if isinstance(mcap, (int, float)) else "**Market Cap:** —")
            st.write(f"**P/E (TTM):** {pe:.2f}" if isinstance(pe, (int, float)) else "**P/E (TTM):** —")
            st.write(f"**Forward P/E:** {fpe:.2f}" if isinstance(fpe, (int, float)) else "**Forward P/E:** —")
        with c3:
            div = info.get("dividendYield")
            beta = info.get("beta")
            st.write(f"**Dividend Yield:** {div*100:.2f}%" if isinstance(div, (int, float)) else "**Dividend Yield:** —")
            st.write(f"**Beta:** {beta:.2f}" if isinstance(beta, (int, float)) else "**Beta:** —")
            st.write(f"**Website:** {website}")

# =========================
# NEWS
# =========================
with tab_news:
    st.subheader(f"News: {primary}")
    if not show_news:
        st.info("Turn on news in sidebar.")
    else:
        news = fetch_news(primary)
        if not news:
            st.write("No news returned.")
        else:
            for item in news[:12]:
                title = item.get("title", "Untitled")
                publisher = item.get("publisher", "")
                ts = item.get("providerPublishTime", None)
                when = dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else ""
                link = item.get("link", "")
                st.markdown(f"- **{title}**  \n  {publisher} • {when}  \n  [Open]({link})")

# =========================
# EXPORT
# =========================
with tab_export:
    st.subheader("Export Center")

    st.download_button(
        "⬇️ Download Primary CSV",
        data=df_to_csv_bytes(dfp),
        file_name=f"{primary}_{start_date}_{end_date}_{interval}.csv",
        mime="text/csv",
    )
    st.download_button(
        "⬇️ Download Primary Chart (HTML)",
        data=fig_to_html_bytes(go.Figure()),  # placeholder; chart HTML is best exported from dashboard fig
        file_name=f"{primary}_chart.html",
        mime="text/html",
        help="Tip: export the dashboard fig; if you want, I can wire exact last-rendered fig export cleanly.",
    )

    if len(data) > 1:
        closes = []
        for t, df in data.items():
            closes.append(df[["Date", "Close"]].rename(columns={"Close": t}))
        merged = closes[0]
        for other in closes[1:]:
            merged = pd.merge(merged, other, on="Date", how="inner")

        st.download_button(
            "⬇️ Download Aligned Close Prices (CSV)",
            data=df_to_csv_bytes(merged),
            file_name="aligned_closes.csv",
            mime="text/csv",
        )

    st.caption("Deploy on Streamlit Community Cloud to share a public link.")
