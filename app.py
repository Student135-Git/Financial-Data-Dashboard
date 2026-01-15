import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Simple Financial Dashboard", layout="wide")

# -----------------------------
# Helpers
# -----------------------------
@st.cache_data(ttl=60 * 10)
def load_data(ticker: str, start: dt.date, end: dt.date, interval: str) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    # handle MultiIndex columns (sometimes happens)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    if "Date" not in df.columns and "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "Date"})
    return df


def add_moving_averages(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    out = df.copy()
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
    for w in windows:
        out[f"MA{w}"] = out["Close"].rolling(w).mean()
    return out


def make_price_chart(df: pd.DataFrame, show_candles: bool, windows: list[int]) -> go.Figure:
    fig = go.Figure()

    if show_candles:
        fig.add_trace(
            go.Candlestick(
                x=df["Date"],
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
            )
        )
    else:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], mode="lines", name="Close"))

    for w in windows:
        col = f"MA{w}"
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df["Date"], y=df[col], mode="lines", name=col))

    fig.update_layout(
        title="Price",
        height=520,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    return fig


def make_volume_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], name="Volume"))
    fig.update_layout(
        title="Volume",
        height=260,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def fig_to_html_bytes(fig: go.Figure) -> bytes:
    return fig.to_html(include_plotlyjs="cdn").encode("utf-8")


# -----------------------------
# UI
# -----------------------------
st.title("📈 Simple Financial Data Dashboard")

with st.sidebar:
    st.header("Controls")

    presets = ["AAPL", "MSFT", "NVDA", "TSLA", "SPY", "QQQ", "BTC-USD", "ETH-USD"]
    preset = st.selectbox("Quick ticker", presets, index=0)

    ticker = st.text_input("Ticker", value=preset).strip().upper()

    today = dt.date.today()
    start_default = today - dt.timedelta(days=365)

    date_range = st.date_input("Date range", value=(start_default, today), max_value=today)
    start_date, end_date = date_range

    interval = st.selectbox("Interval", ["1d", "1wk", "1mo"], index=0)

    st.divider()

    show_candles = st.toggle("Candlestick chart", value=True)
    ma_windows = st.multiselect("Moving averages", [5, 10, 20, 50, 100, 200], default=[20, 50])
    ma_windows = sorted(ma_windows)

    st.divider()
    show_table = st.toggle("Show data table", value=False)

if not ticker:
    st.warning("Please enter a ticker.")
    st.stop()

if start_date >= end_date:
    st.error("Start date must be before end date.")
    st.stop()

# end_date + 1 day so the end date is included
df = load_data(ticker, start_date, end_date + dt.timedelta(days=1), interval)

if df.empty:
    st.error("No data returned. Try another ticker, date range, or interval.")
    st.stop()

df = add_moving_averages(df, ma_windows)

# -----------------------------
# Metrics
# -----------------------------
last_close = float(df["Close"].dropna().iloc[-1])
first_close = float(df["Close"].dropna().iloc[0])
change_pct = (last_close / first_close - 1) * 100

m1, m2, m3 = st.columns(3)
m1.metric("Ticker", ticker)
m2.metric("Last Close", f"${last_close:,.2f}")
m3.metric("Period Change", f"{change_pct:.2f}%")

# -----------------------------
# Charts
# -----------------------------
price_fig = make_price_chart(df, show_candles, ma_windows)
vol_fig = make_volume_chart(df)

st.plotly_chart(price_fig, use_container_width=True)
st.plotly_chart(vol_fig, use_container_width=True)

# -----------------------------
# Downloads
# -----------------------------
st.subheader("Download")

c1, c2 = st.columns(2)
with c1:
    st.download_button(
        "⬇️ Download CSV",
        data=df_to_csv_bytes(df),
        file_name=f"{ticker}_{start_date}_{end_date}_{interval}.csv",
        mime="text/csv",
    )

with c2:
    st.download_button(
        "⬇️ Download Chart (HTML)",
        data=fig_to_html_bytes(price_fig),
        file_name=f"{ticker}_price_chart.html",
        mime="text/html",
    )

if show_table:
    st.subheader("Data Table")
    st.dataframe(df, use_container_width=True)
