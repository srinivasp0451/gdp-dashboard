# -*- coding: utf-8 -*-
"""
ALGO TRADING PLATFORM  -  single-file, multi-user Streamlit app
================================================================
Run:   streamlit run algo_trading_platform.py
Deps:  pip install streamlit pandas numpy yfinance plotly requests openpyxl python-docx matplotlib
       (NO talib / pandas-ta / ta: every indicator is hand-written below)

MULTI-USER DESIGN
  * Every per-user value (config, live position, trade log, backtest results,
    credentials) lives in st.session_state  -> isolated per browser session.
  * No mutable module-level globals. Module level only holds CONSTANTS.
  * The ONE intentionally shared object is the request throttle (cache_resource):
    Yahoo rate-limits per server IP, so all users of this server share a single
    0.3 s spacing between outbound requests.
  * Data is fetched with yf.Ticker(...).history() (not yf.download, which keeps
    shared global state that corrupts concurrent requests).

LIVE REFRESH
  Live tab + trade-history tab use st.fragment(run_every=...) so only those
  blocks re-run - the page itself never reloads.
"""
from __future__ import annotations

import io
import math
import re
import smtplib
import ssl
import threading
import time
from datetime import datetime, timedelta
from email.mime.text import MIMEText

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None

st.set_page_config(page_title="Algo Trading Platform", page_icon="📈", layout="wide")

# ----------------------------------------------------------------------------
# CONSTANTS (read-only)
# ----------------------------------------------------------------------------
IST = "Asia/Kolkata"
REQUEST_DELAY = 0.3          # seconds between ANY two outbound market-data requests
LIVE_REFRESH_SEC = 2         # fragment refresh period while live trading runs

TICKER_GROUPS = {
    "Indices": {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK", "SENSEX": "^BSESN",
                "FINNIFTY": "NIFTY_FIN_SERVICE.NS", "INDIA VIX": "^INDIAVIX"},
    "Broad indices": {"NIFTY NEXT 50": "^NSMIDCP", "NIFTY 100": "^CNX100", "NIFTY 200": "^CNX200",
                      "NIFTY 500": "^CRSLDX", "NIFTY MIDCAP 100": "NIFTY_MIDCAP_100.NS",
                      "NIFTY SMALLCAP 100": "^CNXSC"},
    "Sector indices": {"NIFTY IT": "^CNXIT", "NIFTY AUTO": "^CNXAUTO", "NIFTY FMCG": "^CNXFMCG",
                       "NIFTY METAL": "^CNXMETAL", "NIFTY PHARMA": "^CNXPHARMA",
                       "NIFTY REALTY": "^CNXREALTY", "NIFTY ENERGY": "^CNXENERGY",
                       "NIFTY INFRA": "^CNXINFRA", "NIFTY PSU BANK": "^CNXPSUBANK",
                       "NIFTY MEDIA": "^CNXMEDIA"},
    "Crypto": {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "BNB": "BNB-USD", "XRP": "XRP-USD"},
    "Gold / Silver": {"GOLD (COMEX)": "GC=F", "SILVER (COMEX)": "SI=F",
                      "GOLD BeES": "GOLDBEES.NS", "SILVER BeES": "SILVERBEES.NS"},
    "Forex": {"USDINR": "USDINR=X", "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X",
              "USDJPY": "USDJPY=X", "EURINR": "EURINR=X"},
    "Commodities": {"CRUDE WTI": "CL=F", "BRENT": "BZ=F", "NATURAL GAS": "NG=F", "COPPER": "HG=F"},
    "US bonds / yields": {"US 10Y yield": "^TNX", "US 5Y yield": "^FVX", "US 30Y yield": "^TYX", "US 13W yield": "^IRX",
                          "US T-Bond futures": "ZB=F", "US 10Y T-Note futures": "ZN=F"},
    "Global indices": {"S&P 500": "^GSPC", "NASDAQ": "^IXIC", "DOW JONES": "^DJI", "NIKKEI 225": "^N225",
                       "HANG SENG": "^HSI", "DOLLAR INDEX": "DX-Y.NYB"},
    "Ratio tickers": {"NIFTY/USDINR": "^NSEI/USDINR=X", "NIFTY/GOLD": "^NSEI/GC=F",
                      "BANKNIFTY/NIFTY": "^NSEBANK/^NSEI", "BTC/ETH": "BTC-USD/ETH-USD",
                      "GOLD/SILVER": "GC=F/SI=F"},
}
TICK_FLAT = {f"{g} · {n}": s for g, d in TICKER_GROUPS.items() for n, s in d.items()}
CUSTOM_LABEL = "Custom ticker"
RATIO_LABEL = "Custom ratio (ticker 1 / ticker 2)"
DIFF_LABEL = "Custom difference (ticker 1 − ticker 2)"


def _norm(t):
    return re.sub(r"[^a-z0-9]+", "", str(t).lower())


# friendly names -> symbols (case / space / dash insensitive).  Users can add their own in the sidebar.
ALIAS_BASE = {_norm(n): sy for g, d in TICKER_GROUPS.items() if g != "Ratio tickers" for n, sy in d.items()}
ALIAS_BASE.update({"usbonds": "^TNX", "usbond": "^TNX", "us10y": "^TNX", "us5y": "^FVX", "us30y": "^TYX", "us13w": "^IRX",
                   "ustbond": "ZB=F", "nifty": "^NSEI", "nifty50": "^NSEI", "banknifty": "^NSEBANK", "niftybank": "^NSEBANK",
                   "usdinr": "USDINR=X", "gold": "GC=F", "silver": "SI=F", "btc": "BTC-USD", "eth": "ETH-USD",
                   "dxy": "DX-Y.NYB", "dollarindex": "DX-Y.NYB", "crude": "CL=F", "sp500": "^GSPC", "nasdaq": "^IXIC"})
UNMAPPED_NAMES = {"giftnifty", "giftcity", "sgxnifty", "niftygift"}      # no free Yahoo symbol known
TICK_OPTIONS = list(TICK_FLAT.keys()) + [CUSTOM_LABEL]

NIFTY50_STOCKS = ("ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL "
                  "CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO "
                  "HINDUNILVR ICICIBANK INDUSINDBK INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC "
                  "ONGC POWERGRID RELIANCE SBILIFE SBIN SHRIRAMFIN SUNPHARMA TATACONSUM TATAMOTORS TATASTEEL TCS "
                  "TECHM TITAN TRENT ULTRACEMCO WIPRO").split()

INDEX_YF = {"^NSEI": "NIFTY", "^NSEBANK": "BANKNIFTY", "^BSESN": "SENSEX", "NIFTY_FIN_SERVICE.NS": "FINNIFTY"}
DHAN_INDEX = {"NIFTY": ("13", "IDX_I"), "BANKNIFTY": ("25", "IDX_I"),
              "SENSEX": ("51", "IDX_I"), "FINNIFTY": ("27", "IDX_I")}
DEFAULT_LOT = {"NIFTY": 65, "SENSEX": 20, "BANKNIFTY": 30, "FINNIFTY": 60}   # editable in the UI
DEFAULT_DHAN_CLIENT_ID = "1104779876"      # pre-filled in the sidebar (the access token is never stored - enter it each session)
STRIKE_STEP = {"NIFTY": 50, "BANKNIFTY": 100, "SENSEX": 100, "FINNIFTY": 50}

SEGMENTS = ["Auto", "Stocks intraday", "Stocks delivery", "Index options", "Stocks options",
            "Index futures", "Stocks futures", "Spot / no segment"]

TF_PERIODS = {
    "1m": ["1d", "5d", "7d"], "3m": ["1d", "5d", "7d"],
    "5m": ["5d", "30d", "60d"], "15m": ["5d", "30d", "60d"],
    "1h": ["1mo", "3mo", "6mo", "1y", "2y", "3y"], "4h": ["1mo", "3mo", "6mo", "1y", "2y", "3y"],
    "1d": ["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"],
    "3d": ["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"],
    "1wk": ["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"],
    "1mon": ["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"],
}
TF_DEFAULT_PERIOD = {"1m": "7d", "3m": "7d", "5m": "60d", "15m": "60d", "1h": "3mo", "4h": "3mo",
                     "1d": "1y", "3d": "2y", "1wk": "5y", "1mon": "10y"}
TF_LIST = list(TF_PERIODS.keys())
BASE_TF = {"1m": "1m", "3m": "1m", "5m": "5m", "15m": "15m", "1h": "60m", "4h": "60m",
           "1d": "1d", "3d": "1d", "1wk": "1wk", "1mon": "1mo"}
TF_MIN = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440, "3d": 4320,
          "1wk": 10080, "1mon": 43200}
LIVE_SPAN_DAYS = {"1d": 400, "3d": 900, "1wk": 1500, "1mon": 4000}   # for daily+ live feeds

DHAN_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master-detailed.csv"
DHAN_API = "https://api.dhan.co/v2"


DIFF_SEP = " - "


def is_pair(sym: str) -> bool:
    """Derived ticker: ratio (A/B) or difference (A - B)."""
    return "/" in sym or DIFF_SEP in sym


def split_pair(sym: str):
    if DIFF_SEP in sym and "/" not in sym:
        a, b = sym.split(DIFF_SEP, 1)
        return a.strip(), DIFF_SEP, b.strip()
    a, b = sym.split("/", 1)
    return a.strip(), "/", b.strip()


def ticker_class(sym: str) -> str:
    s = sym.upper()
    if is_pair(s):
        return "ratio"
    if s in INDEX_YF or s.startswith("^"):
        return "index"
    if s.endswith("-USD") or s.endswith("-USDT"):
        return "crypto"
    if s.endswith("=X"):
        return "forex"
    if s.endswith("=F"):
        return "commodity"
    return "stock"


def is_indian(sym: str) -> bool:
    s = sym.upper()
    return (s.endswith((".NS", ".BO")) or s in ("^NSEI", "^NSEBANK", "^BSESN", "^INDIAVIX", "^NSMIDCP", "^CRSLDX")
            or s.startswith("^CNX") or s.startswith("NIFTY_"))


def auto_segment(sym: str) -> str:
    c = ticker_class(sym)
    if c == "index":
        return "Index options" if is_indian(sym) else "Spot / no segment"
    if c == "stock":
        return "Stocks intraday"
    return "Spot / no segment"


def index_name(sym: str) -> str | None:
    return INDEX_YF.get(sym.upper())


def default_qty(sym: str, seg: str) -> int:
    """1 for stocks / spot / ratios; lot size for index & stock options / futures (Dhan master when reachable, else the built-in table)."""
    if seg not in ("Index options", "Index futures", "Stocks options", "Stocks futures"):
        return 1
    nm = index_name(sym)
    if nm and nm in DEFAULT_LOT:
        return DEFAULT_LOT[nm]
    try:
        m = dhan_master()
        name = nm or sym.upper().replace(".NS", "").replace(".BO", "")
        sub = m[(m["UNDERLYING_SYMBOL"].astype(str).str.upper() == name) & (m["INSTRUMENT"].astype(str).str.startswith(("OPT", "FUT")))]
        lots = sub["LOT_SIZE"].dropna()
        if len(lots):
            return int(lots.mode().iloc[0])
    except Exception:
        pass
    return 1


def period_days(p: str) -> int:
    m = re.fullmatch(r"(\d+)(d|mo|y)", p)
    if not m:
        return 7
    n, u = int(m.group(1)), m.group(2)
    return n if u == "d" else n * 30 + (n // 12) * 5 if u == "mo" else n * 365


def reco(side: int, segment: str) -> str:
    if "options" in segment:
        return "BUY CE" if side == 1 else "BUY PE"
    return "BUY" if side == 1 else "SELL"


# ----------------------------------------------------------------------------
# Shared request throttle (the only intentionally shared object)
# ----------------------------------------------------------------------------
class _Throttle:
    def __init__(self, gap: float):
        self.gap = gap
        self.lock = threading.Lock()
        self.last = 0.0

    def wait(self):
        with self.lock:
            d = self.gap - (time.monotonic() - self.last)
            if d > 0:
                time.sleep(d)
            self.last = time.monotonic()


@st.cache_resource
def get_throttle() -> _Throttle:
    return _Throttle(REQUEST_DELAY)


# ----------------------------------------------------------------------------
# Data fetching
# ----------------------------------------------------------------------------
def _clean(df):
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    keep = [c for c in ["open", "high", "low", "close", "volume", "oi"] if c in df.columns]
    df = df[keep]
    if "volume" not in df:
        df["volume"] = 0.0
    df = df.dropna(subset=["open", "high", "low", "close"])
    if len(df) == 0:
        return None
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(IST)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _resample(df, tf, sym):
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "oi" in df:
        agg["oi"] = "last"
    if tf == "3d":
        g = np.arange(len(df)) // 3
        r = df.groupby(g).agg(agg)
        r.index = df.index[::3][: len(r)]
        return r
    if tf == "3m":
        r = df.resample("3min").agg(agg)
    else:  # 4h - align to session start (09:15 IST for India, 00:00 UTC otherwise)
        off = "1h15min" if is_indian(sym) else "1h30min"
        r = df.resample("4h", offset=off).agg(agg)
    return r.dropna(subset=["open"])


def _yf_history(sym, interval, period=None, start=None, retries=3):
    if yf is None:
        return None, "yfinance is not installed"
    th = get_throttle()
    last = None
    for k in range(retries):
        th.wait()
        try:
            t = yf.Ticker(sym)
            if start is None:
                df = t.history(period=period, interval=interval, auto_adjust=False, actions=False)
            else:
                df = t.history(start=start, interval=interval, auto_adjust=False, actions=False)
            if df is not None and len(df) > 0:
                return df, None
            last = "empty response"
        except Exception as e:  # noqa
            last = str(e)[:160]
        time.sleep(0.5 * (k + 1))
    return None, f"yfinance {sym}: {last}"


def fetch_one(sym, tf, source, creds, span_days):
    """Fetch OHLCV (with generous warm-up history) for one plain ticker. Returns (df, msg)."""
    base = BASE_TF[tf]
    msg = None
    raw = None
    if source == "dhan" and creds and creds.get("client_id") and creds.get("token"):
        raw, m = dhan_fetch(sym, tf, span_days, creds)
        if raw is None:
            msg = (m or "Dhan data unavailable") + " - fell back to yfinance"
    if raw is None:
        now = datetime.now()
        if base == "1m":
            raw, m = _yf_history(sym, "1m", period="7d")
        elif base in ("5m", "15m"):
            raw, m = _yf_history(sym, base, period="60d")
        elif base == "60m":
            raw, m = _yf_history(sym, "60m", start=now - timedelta(days=725))
        else:
            extra = {"1d": 900, "1wk": 365 * 6, "1mo": 365 * 20}[base]
            raw, m = _yf_history(sym, base, start=now - timedelta(days=int(span_days) + extra))
        if raw is None:
            return None, m or msg
    df = _clean(raw)
    if df is None:
        return None, "no data"
    if tf in ("3m", "4h", "3d"):
        df = _resample(df, tf, sym)
    return df, msg


def _period_keys(idx, tf):
    """Calendar-period key of every bar (exchange-local wall date): day, Monday of the week, or first day of the month."""
    x = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
    if tf == "1wk":
        y = (x + pd.Timedelta(days=1)).normalize()
        return pd.DatetimeIndex(y - pd.to_timedelta(y.weekday, unit="D"))
    if tf == "1mon":
        return pd.DatetimeIndex(x.to_period("M").to_timestamp())
    return pd.DatetimeIndex(x.normalize())


def make_ratio(d1, d2, tf, op="/"):
    """Ratio OHLC aligned on ticker-1 timestamps; rows where ticker-2 is stale are dropped (non-overlapping hours)."""
    if TF_MIN[tf] >= 1440:
        # Daily / weekly / monthly bars are matched by CALENDAR PERIOD (as TradingView does), not by timestamp: each exchange stamps its bars
        # at its own local midnight, so the raw timestamps of NSE and FX / US / crypto series never coincide. A missing bar on one side
        # (holiday) is filled with that series' previous bar.
        k1, k2 = _period_keys(d1.index, tf), _period_keys(d2.index, tf)
        d2p = d2.copy()
        d2p.index = k2
        d2p = d2p[~d2p.index.duplicated(keep="last")].sort_index()
        u = k1.union(d2p.index)
        srck = pd.Series(d2p.index, index=d2p.index).reindex(u).ffill().reindex(k1)
        d2f = d2p.reindex(u).ffill().reindex(k1)
        age = pd.Series(k1, index=k1) - srck
        tol = {"1wk": pd.Timedelta(days=21), "1mon": pd.Timedelta(days=100)}.get(tf, pd.Timedelta(days=10))
        ok = ((age <= tol) & srck.notna() & d2f["close"].notna()).to_numpy()
        d2f.index = d1.index
    else:
        tol = pd.Timedelta(minutes=max(10, 2 * TF_MIN[tf]))
        u = d1.index.union(d2.index)
        src = pd.Series(d2.index, index=d2.index).reindex(u).ffill().reindex(d1.index)
        d2f = d2.reindex(u).ffill().reindex(d1.index)
        age = pd.Series(d1.index, index=d1.index) - src
        ok = ((age <= tol) & src.notna() & d2f["close"].notna()).to_numpy()
    d1k, d2k = d1[ok], d2f[ok]
    r = pd.DataFrame(index=d1k.index)
    for col in ["open", "high", "low", "close"]:
        r[col] = d1k[col] / d2k[col] if op == "/" else d1k[col] - d2k[col]
    r["high"] = r[["open", "high", "low", "close"]].max(axis=1)
    r["low"] = r[["open", "high", "low", "close"]].min(axis=1)
    r["volume"] = d1k["volume"]
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    return r, d1k, d2k


def fetch_series(sym, tf, source, creds, span_days):
    """Returns (df, extras, msg). extras holds the two legs for ratio tickers."""
    if is_pair(sym):
        a, op, b = split_pair(sym)
        d1, m1 = fetch_one(a, tf, source, creds, span_days)
        d2, m2 = fetch_one(b, tf, source, creds, span_days)
        if d1 is None or d2 is None:
            return None, None, m1 or m2 or "ratio leg unavailable"
        r, d1k, d2k = make_ratio(d1, d2, tf, op)
        if len(r) < 30:
            return None, None, f"Only {len(r)} overlapping candles between {a} and {b} for {tf} (different trading hours)"
        return r, {"t1": (a, d1k), "t2": (b, d2k)}, m1 or m2
    d, m = fetch_one(sym, tf, source, creds, span_days)
    return d, None, m


@st.cache_data(ttl=30, show_spinner=False, max_entries=128)
def cached_series(sym, tf, source, client_id, _token, span_days):
    return fetch_series(sym, tf, source, {"client_id": client_id, "token": _token}, span_days)


def trim_start_index(df, period):
    """First index of the evaluation window; bars before it are warm-up only."""
    days = period_days(period)
    last = df.index[-1]
    cutoff = last.normalize() if days <= 1 else last - pd.Timedelta(days=days)
    i = int(df.index.searchsorted(cutoff))
    return min(max(i, 0), max(len(df) - 2, 0))


# ----------------------------------------------------------------------------
# Indicators (manual, TradingView-compatible)
# ----------------------------------------------------------------------------
def _seeded_ewm(x, alpha, n):
    """TradingView style recursive average: first value seeded with SMA(n), then y = a*x + (1-a)*y[1]."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    ok = np.flatnonzero(~np.isnan(x))
    if len(ok) < n:
        return out
    s = ok[0] + n - 1
    if s >= len(x):
        return out
    y = x.copy()
    y[:s] = np.nan
    y[s] = np.nanmean(x[ok[0]: s + 1])
    r = pd.Series(y).ewm(alpha=alpha, adjust=False).mean().to_numpy().copy()
    r[:s] = np.nan
    return r


def _roll(x, n, how):
    s = pd.Series(x).rolling(n, min_periods=n)
    return getattr(s, how)().to_numpy()


def _linreg(x, n):
    """Rolling least-squares line end value (ta.linreg offset 0)."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    from numpy.lib.stride_tricks import sliding_window_view as swv
    w = swv(x, n)
    xs = np.arange(n) - (n - 1) / 2
    slope = (w * xs).sum(1) / (xs ** 2).sum()
    out[n - 1:] = w.mean(1) + slope * ((n - 1) / 2)
    return out


class Ctx:
    """OHLCV arrays + lazily computed, memoised indicators for one dataframe."""

    def __init__(s, df, tf="1d", swing_k=3):
        s.df, s.tf, s.n, s.t = df, tf, len(df), df.index
        s.o, s.h = df["open"].to_numpy(float), df["high"].to_numpy(float)
        s.l, s.c = df["low"].to_numpy(float), df["close"].to_numpy(float)
        s.v = df["volume"].to_numpy(float)
        s.oi = df["oi"].to_numpy(float) if "oi" in df else None
        s.strat_tgt, s.sym = None, ""
        s.strat_sl, s.strat_rr = None, None       # set by strategies that supply their own SL (+ auto reward:risk target)
        s.hl2, s.hlc3 = (s.h + s.l) / 2, (s.h + s.l + s.c) / 3
        s.dates = np.array(s.t.date)
        s.swing_k = swing_k
        s.warn = []
        s._m = {}

    def _memo(s, k, f):
        if k not in s._m:
            s._m[k] = f()
        return s._m[k]

    def ema(s, n, src="c"):
        return s._memo(("ema", n, src), lambda: _seeded_ewm(getattr(s, src), 2 / (n + 1), n))

    def sma(s, n, src="c"):
        return s._memo(("sma", n, src), lambda: _roll(getattr(s, src), n, "mean"))

    def rma(s, n, src="c"):
        return s._memo(("rma", n, src), lambda: _seeded_ewm(getattr(s, src), 1 / n, n))

    def ma(s, kind, n):
        return {"EMA": s.ema, "SMA": s.sma, "RMA": s.rma}[kind](n)

    def tr(s):
        def f():
            t = s.h - s.l
            if s.n > 1:
                t[1:] = np.maximum(t[1:], np.maximum(np.abs(s.h[1:] - s.c[:-1]), np.abs(s.l[1:] - s.c[:-1])))
            return t
        return s._memo("tr", f)

    def atr(s, n=14):
        return s._memo(("atr", n), lambda: _seeded_ewm(s.tr(), 1 / n, n))

    def rsi(s, n=14):
        def f():
            ch = np.r_[np.nan, np.diff(s.c)]
            up = np.where(ch > 0, ch, 0.0)
            dn = np.where(ch < 0, -ch, 0.0)
            up[0] = dn[0] = np.nan
            au, ad = _seeded_ewm(up, 1 / n, n), _seeded_ewm(dn, 1 / n, n)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(ad == 0, 100.0, 100 - 100 / (1 + au / ad))
            r[np.isnan(au) | np.isnan(ad)] = np.nan
            return r
        return s._memo(("rsi", n), f)

    def macd(s, f=12, sl=26, sg=9):
        def g():
            m = s.ema(f) - s.ema(sl)
            sig = _seeded_ewm(m, 2 / (sg + 1), sg)
            return m, sig, m - sig
        return s._memo(("macd", f, sl, sg), g)

    def bb(s, n=20, mult=2.0):
        def f():
            b = s.sma(n)
            d = pd.Series(s.c).rolling(n, min_periods=n).std(ddof=0).to_numpy() * mult
            return b, b + d, b - d
        return s._memo(("bb", n, mult), f)

    def st(s, factor=3.0, n=10):
        def f():
            atr = s.atr(n)
            hl2 = s.hl2
            ub, lb = hl2 + factor * atr, hl2 - factor * atr
            N = s.n
            fub, flb = np.full(N, np.nan), np.full(N, np.nan)
            trend, line = np.zeros(N, int), np.full(N, np.nan)
            started = False
            c = s.c
            for i in range(N):
                if np.isnan(atr[i]):
                    continue
                if not started:
                    fub[i], flb[i], trend[i], started = ub[i], lb[i], 1, True
                else:
                    fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
                    flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
                    if trend[i - 1] == 1:
                        trend[i] = -1 if c[i] < flb[i] else 1
                    else:
                        trend[i] = 1 if c[i] > fub[i] else -1
                line[i] = flb[i] if trend[i] == 1 else fub[i]
            return line, trend
        return s._memo(("st", factor, n), f)

    def adx(s, n=14, al=14):
        def f():
            up = np.r_[np.nan, s.h[1:] - s.h[:-1]]
            dn = np.r_[np.nan, s.l[:-1] - s.l[1:]]
            plus = np.where((up > dn) & (up > 0), up, 0.0)
            minus = np.where((dn > up) & (dn > 0), dn, 0.0)
            plus[0] = minus[0] = np.nan
            trr = _seeded_ewm(s.tr(), 1 / n, n)
            with np.errstate(divide="ignore", invalid="ignore"):
                pdi = 100 * _seeded_ewm(plus, 1 / n, n) / trr
                mdi = 100 * _seeded_ewm(minus, 1 / n, n) / trr
                dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
            return pdi, mdi, _seeded_ewm(dx, 1 / al, al)
        return s._memo(("adx", n, al), f)

    def vwap(s):
        def f():
            pv = pd.Series(s.hlc3 * s.v).groupby(s.dates).cumsum()
            vv = pd.Series(s.v).groupby(s.dates).cumsum()
            tp = pd.Series(s.hlc3)
            fb = tp.groupby(s.dates).expanding().mean().reset_index(level=0, drop=True).sort_index()
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(vv.to_numpy() > 0, pv.to_numpy() / vv.to_numpy(), fb.to_numpy())
            return r
        return s._memo("vwap", f)

    def hh(s, n):
        return s._memo(("hh", n), lambda: _roll(s.h, n, "max"))

    def ll(s, n):
        return s._memo(("ll", n), lambda: _roll(s.l, n, "min"))

    def stoch(s, k=14, sk=3, d=3):
        def f():
            hh, ll = s.hh(k), s.ll(k)
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = 100 * (s.c - ll) / (hh - ll)
            kk = _roll(raw, sk, "mean")
            return kk, _roll(kk, d, "mean")
        return s._memo(("stoch", k, sk, d), f)

    def cci(s, n=20):
        def f():
            from numpy.lib.stride_tricks import sliding_window_view as swv
            tp = s.hlc3
            ma = _roll(tp, n, "mean")
            dev = np.full(s.n, np.nan)
            if s.n >= n:
                w = swv(tp, n)
                dev[n - 1:] = np.abs(w - w.mean(1, keepdims=True)).mean(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                return (tp - ma) / (0.015 * dev)
        return s._memo(("cci", n), f)

    def sw(s):
        """Confirmed swing pivots: (swing_high, prev_swing_high, swing_low, prev_swing_low) known at each bar."""
        def f():
            k, h, l, N = s.swing_k, s.h, s.l, s.n
            a = [np.full(N, np.nan) for _ in range(4)]
            ch = ph = cl = pl = np.nan
            for i in range(N):
                j = i - k
                if j >= k:
                    if h[j] >= h[j - k: j + k + 1].max():
                        ph, ch = ch, h[j]
                    if l[j] <= l[j - k: j + k + 1].min():
                        pl, cl = cl, l[j]
                a[0][i], a[1][i], a[2][i], a[3][i] = ch, ph, cl, pl
            return tuple(a)
        return s._memo(("sw", s.swing_k), f)

    def daily_sma(s, n):
        def f():
            dc = pd.Series(s.c).groupby(s.dates).last()
            return dc.rolling(n).mean().reindex(s.dates).to_numpy()
        return s._memo(("dsma", n), f)


# ----------------------------------------------------------------------------
# Signal helpers
# ----------------------------------------------------------------------------
def prv(a, k=1):
    a = np.asarray(a)
    r = np.empty_like(a)
    fill = False if a.dtype == bool else (0 if np.issubdtype(a.dtype, np.integer) else np.nan)
    r[:k] = fill
    if len(a) > k:
        r[k:] = a[:-k]
    return r


def _arr(b, a):
    return np.full(len(a), float(b)) if np.isscalar(b) else np.asarray(b, float)


def xup(a, b):
    """TradingView ta.crossover: a > b now and a <= b on the previous bar."""
    a = np.asarray(a, float)
    b = _arr(b, a)
    return (a > b) & (prv(a) <= prv(b))


def xdn(a, b):
    a = np.asarray(a, float)
    b = _arr(b, a)
    return (a < b) & (prv(a) >= prv(b))


def first(m):
    m = np.asarray(m, bool)
    return m & ~prv(m)


def recent(m, k):
    return pd.Series(np.asarray(m, bool).astype(int)).rolling(max(int(k), 1), min_periods=1).max().to_numpy() > 0


def S(n, lg, sh):
    s = np.zeros(n, np.int8)
    lg = np.asarray(lg, bool) if not np.isscalar(lg) else np.zeros(n, bool)
    sh = np.asarray(sh, bool) if not np.isscalar(sh) else np.zeros(n, bool)
    s[lg & ~sh] = 1
    s[sh & ~lg] = -1
    return s


def hold(s, win):
    out = np.zeros(len(s), np.int8)
    last, age = 0, 10 ** 9
    for i, v in enumerate(s):
        if v != 0:
            last, age = v, 0
        else:
            age += 1
        out[i] = last if age < win else 0
    return out


# ----------------------------------------------------------------------------
# Strategies:  fn(X, p) -> (signal[int8: +1 long / -1 short / 0], info, gap)
#   info : {label: (array, overlay_on_price_chart 0/1)}   keys starting "_" are internal
#   gap  : {label: array}  - a signal fires when the array crosses 0 -> used for the "status board"
# ----------------------------------------------------------------------------
def st_cross(X, p):
    f, s = X.ma(p["ma"], p["fast"]), X.ma(p["ma"], p["slow"])
    info = {f"{p['ma']} {p['fast']}": (f, 1), f"{p['ma']} {p['slow']}": (s, 1), "_fast": (f, 0), "_slow": (s, 0)}
    return S(X.n, xup(f, s), xdn(f, s)), info, {"Fast − Slow": f - s}


def st_triple(X, p):
    a, b, c = X.ema(p["fast"]), X.ema(p["mid"]), X.ema(p["slow"])
    lg, sh = (a > b) & (b > c), (a < b) & (b < c)
    info = {f"EMA {p['fast']}": (a, 1), f"EMA {p['mid']}": (b, 1), f"EMA {p['slow']}": (c, 1),
            "_fast": (a, 0), "_slow": (b, 0)}
    return S(X.n, first(lg), first(sh)), info, {"Fast − Mid": a - b, "Mid − Slow": b - c}


def st_rsi(X, p):
    r = X.rsi(p["len"])
    return (S(X.n, xup(r, p["hi"]), xdn(r, p["lo"])), {f"RSI {p['len']}": (r, 0)},
            {"RSI − long level": r - p["hi"], "RSI − short level": r - p["lo"]})


def st_pullback(X, p):
    f, t = X.ema(p["pull"]), X.ema(p["trend"])
    up, dn = (f > t) & (X.c > t), (f < t) & (X.c < t)
    lg = up & (X.l <= f) & (X.c > f) & (X.c > X.o)
    sh = dn & (X.h >= f) & (X.c < f) & (X.c < X.o)
    return (S(X.n, first(lg), first(sh)),
            {f"EMA {p['pull']}": (f, 1), f"EMA {p['trend']}": (t, 1)}, {"Pullback EMA − Trend EMA": f - t})


def st_support_break(X, p):
    sup = prv(X.ll(p["n"]))
    return S(X.n, False, first(X.c < sup)), {f"Support ({p['n']})": (sup, 1)}, {"Close − Support": X.c - sup}


def st_resist_break(X, p):
    res = prv(X.hh(p["n"]))
    return S(X.n, first(X.c > res), False), {f"Resistance ({p['n']})": (res, 1)}, {"Close − Resistance": X.c - res}


def st_smc(X, p):
    swh, _, swl, _ = X.sw()
    bos_up, bos_dn = xup(X.c, prv(swh)), xdn(X.c, prv(swl))
    bf, sf = np.zeros(X.n, bool), np.zeros(X.n, bool)
    bf[2:] = X.l[2:] > X.h[:-2]
    sf[2:] = X.h[2:] < X.l[:-2]
    lg, sh = bos_up & recent(bf, p["win"]), bos_dn & recent(sf, p["win"])
    return S(X.n, lg, sh), {"Swing high": (swh, 1), "Swing low": (swl, 1)}, \
        {"Close − Swing high": X.c - swh, "Close − Swing low": X.c - swl}


def st_elliott(X, p):
    """Heuristic Elliott wave-3 entry: L0-H1-L2 (wave2 retraces rmin..rmax of wave1) then close breaks H1."""
    n, k, h, l, c = X.n, int(p["k"]), X.h, X.l, X.c
    piv = []
    for i in range(2 * k, n):
        j = i - k
        if h[j] >= h[j - k: j + k + 1].max():
            piv.append((i, "H", h[j]))
        if l[j] <= l[j - k: j + k + 1].min():
            piv.append((i, "L", l[j]))
    lg, sh = np.zeros(n, bool), np.zeros(n, bool)
    seq, pp, tl, ts = [], 0, None, None
    for i in range(n):
        while pp < len(piv) and piv[pp][0] == i:
            _, kd, pr = piv[pp]
            pp += 1
            if seq and seq[-1][0] == kd:
                if (kd == "H" and pr > seq[-1][1]) or (kd == "L" and pr < seq[-1][1]):
                    seq[-1] = (kd, pr)
            else:
                seq.append((kd, pr))
            seq = seq[-4:]
            if len(seq) >= 3:
                (k0, p0), (k1, p1), (k2, p2) = seq[-3:]
                if k0 == "L" and k1 == "H" and k2 == "L" and p1 > p0 and p2 > p0:
                    r = (p1 - p2) / (p1 - p0)
                    tl = (p1, p0) if p["rmin"] <= r <= p["rmax"] else None
                if k0 == "H" and k1 == "L" and k2 == "H" and p1 < p0 and p2 < p0:
                    r = (p2 - p1) / (p0 - p1)
                    ts = (p1, p0) if p["rmin"] <= r <= p["rmax"] else None
        if tl is not None:
            lvl, inv = tl
            if l[i] < inv or (i > 0 and c[i - 1] > lvl):
                tl = None
            elif c[i] > lvl:
                lg[i], tl = True, None
        if ts is not None:
            lvl, inv = ts
            if h[i] > inv or (i > 0 and c[i - 1] < lvl):
                ts = None
            elif c[i] < lvl:
                sh[i], ts = True, None
    return S(n, lg, sh), {}, {}


def st_supertrend(X, p):
    line, tr = X.st(p["factor"], p["atr"])
    return (S(X.n, (tr == 1) & (prv(tr) == -1), (tr == -1) & (prv(tr) == 1)),
            {"Supertrend": (line, 1)}, {"Close − Supertrend": X.c - line})


def st_macd(X, p):
    m, sg, h = X.macd(p["fast"], p["slow"], p["sig"])
    return S(X.n, xup(m, sg), xdn(m, sg)), {"MACD": (m, 0), "Signal": (sg, 0)}, {"MACD − Signal": m - sg}


def st_bb_break(X, p):
    b, u, lo = X.bb(p["len"], p["mult"])
    return S(X.n, xup(X.c, u), xdn(X.c, lo)), {"BB upper": (u, 1), "BB basis": (b, 1), "BB lower": (lo, 1)}, \
        {"Close − Upper": X.c - u, "Close − Lower": X.c - lo}


def st_bb_revert(X, p):
    b, u, lo = X.bb(p["len"], p["mult"])
    return S(X.n, xup(X.c, lo), xdn(X.c, u)), {"BB upper": (u, 1), "BB basis": (b, 1), "BB lower": (lo, 1)}, \
        {"Close − Lower": X.c - lo, "Close − Upper": X.c - u}


def st_donchian(X, p):
    up, dn = prv(X.hh(p["n"])), prv(X.ll(p["n"]))
    return S(X.n, first(X.c > up), first(X.c < dn)), {"Donchian high": (up, 1), "Donchian low": (dn, 1)}, \
        {"Close − High": X.c - up, "Close − Low": X.c - dn}


def st_adx_di(X, p):
    pdi, mdi, adx = X.adx(p["len"], p["len"])
    lg, sh = xup(pdi, mdi) & (adx >= p["min"]), xdn(pdi, mdi) & (adx >= p["min"])
    return S(X.n, lg, sh), {"+DI": (pdi, 0), "-DI": (mdi, 0), "ADX": (adx, 0)}, {"+DI − −DI": pdi - mdi}


def st_stoch(X, p):
    k, d = X.stoch(p["k"], p["sk"], p["d"])
    lg, sh = xup(k, d) & (k < p["os"]), xdn(k, d) & (k > p["ob"])
    return S(X.n, lg, sh), {"%K": (k, 0), "%D": (d, 0)}, {"%K − %D": k - d}


def st_vwap(X, p):
    v = X.vwap()
    return S(X.n, xup(X.c, v), xdn(X.c, v)), {"VWAP": (v, 1)}, {"Close − VWAP": X.c - v}


def st_ha(X, p):
    o, h, l, c = X.o, X.h, X.l, X.c
    hc = (o + h + l + c) / 4
    ho = np.empty(X.n)
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, X.n):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    bull = hc > ho
    lg, sh = bull & ~prv(bull), ~bull & prv(bull)
    lg[0] = sh[0] = False
    return S(X.n, lg, sh), {}, {}


def st_inside(X, p):
    ins = (prv(X.h) < prv(X.h, 2)) & (prv(X.l) > prv(X.l, 2))
    return S(X.n, ins & (X.c > prv(X.h, 2)), ins & (X.c < prv(X.l, 2))), {}, {}


def st_engulf(X, p):
    o, c = X.o, X.c
    bull = (prv(c) < prv(o)) & (c > o) & (c >= prv(o)) & (o <= prv(c))
    bear = (prv(c) > prv(o)) & (c < o) & (c <= prv(o)) & (o >= prv(c))
    return S(X.n, bull, bear), {}, {}


def st_orb(X, p):
    n = X.n
    lg, sh = np.zeros(n, bool), np.zeros(n, bool)
    if TF_MIN.get(X.tf, 1) >= 1440:
        X.warn.append("Opening-range breakout needs an intraday timeframe")
        return S(n, lg, sh), {}, {}
    orh, orl = np.full(n, np.nan), np.full(n, np.nan)
    d = X.dates
    cuts = np.r_[0, np.flatnonzero(d[1:] != d[:-1]) + 1, n]
    for a, b in zip(cuts[:-1], cuts[1:]):
        mins = (X.t[a:b] - X.t[a]).total_seconds().to_numpy() / 60
        w = mins < p["min"]
        if not w.any() or w.all():
            continue
        hi, lo = X.h[a:b][w].max(), X.l[a:b][w].min()
        orh[a:b], orl[a:b] = hi, lo
        dl = ds = False
        for i in range(a, b):
            if mins[i - a] < p["min"]:
                continue
            if not dl and X.c[i] > hi:
                lg[i], dl = True, True
            if not ds and X.c[i] < lo:
                sh[i], ds = True, True
    return S(n, lg, sh), {"ORB high": (orh, 1), "ORB low": (orl, 1)}, {}


def st_keltner(X, p):
    m = X.ema(p["len"])
    a = X.atr(p["atr"])
    u, lo = m + p["mult"] * a, m - p["mult"] * a
    return S(X.n, xup(X.c, u), xdn(X.c, lo)), {"KC upper": (u, 1), "KC mid": (m, 1), "KC lower": (lo, 1)}, \
        {"Close − Upper": X.c - u, "Close − Lower": X.c - lo}


def st_ichimoku(X, p):
    def mid(n):
        return (X.hh(n) + X.ll(n)) / 2
    ten, kij = mid(p["t"]), mid(p["k"])
    sa = np.r_[np.full(p["k"], np.nan), ((ten + kij) / 2)[:-p["k"]]] if X.n > p["k"] else np.full(X.n, np.nan)
    sbraw = mid(p["b"])
    sb = np.r_[np.full(p["k"], np.nan), sbraw[:-p["k"]]] if X.n > p["k"] else np.full(X.n, np.nan)
    top, bot = np.fmax(sa, sb), np.fmin(sa, sb)
    lg, sh = xup(ten, kij) & (X.c > top), xdn(ten, kij) & (X.c < bot)
    return S(X.n, lg, sh), {"Tenkan": (ten, 1), "Kijun": (kij, 1)}, {"Tenkan − Kijun": ten - kij}


def st_psar(X, p):
    h, l, n = X.h, X.l, X.n
    af0, afi, afm = p["af"], p["af"], p["maxaf"]
    ps, trend = np.full(n, np.nan), np.zeros(n, int)
    bull, af, ep = True, af0, h[0]
    ps[0], trend[0] = l[0], 1
    for i in range(1, n):
        v = ps[i - 1] + af * (ep - ps[i - 1])
        if bull:
            v = min(v, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < v:
                bull, v, ep, af = False, ep, l[i], af0
            elif h[i] > ep:
                ep, af = h[i], min(af + afi, afm)
        else:
            v = max(v, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > v:
                bull, v, ep, af = True, ep, h[i], af0
            elif l[i] < ep:
                ep, af = l[i], min(af + afi, afm)
        ps[i], trend[i] = v, 1 if bull else -1
    return S(n, (trend == 1) & (prv(trend) == -1), (trend == -1) & (prv(trend) == 1)), {"PSAR": (ps, 1)}, {"Close − PSAR": X.c - ps}


def st_cci(X, p):
    c = X.cci(p["len"])
    return S(X.n, xup(c, p["lvl"]), xdn(c, -p["lvl"])), {f"CCI {p['len']}": (c, 0)}, {"CCI − level": c - p["lvl"]}


def st_roc(X, p):
    roc = 100 * (X.c / prv(X.c, p["n"]) - 1)
    return S(X.n, xup(roc, 0), xdn(roc, 0)), {f"ROC {p['n']}": (roc, 0)}, {"ROC": roc}


def st_squeeze(X, p):
    b, u, lo = X.bb(p["len"], 2.0)
    m, a = X.ema(p["len"]), X.atr(p["len"])
    ku, kl = m + 1.5 * a, m - 1.5 * a
    on = (lo > kl) & (u < ku)
    rel = prv(on) & ~on
    mom = _linreg(X.c - ((X.hh(p["len"]) + X.ll(p["len"])) / 2 + X.sma(p["len"])) / 2, p["len"])
    return S(X.n, rel & (mom > 0), rel & (mom < 0)), {"Momentum": (mom, 0)}, {"Momentum": mom}


def st_pdhl(X, p):
    dh = pd.Series(X.h).groupby(X.dates).max().shift(1).reindex(X.dates).to_numpy()
    dl = pd.Series(X.l).groupby(X.dates).min().shift(1).reindex(X.dates).to_numpy()
    if TF_MIN.get(X.tf, 1) >= 1440:
        dh, dl = prv(X.h), prv(X.l)
    return S(X.n, xup(X.c, dh), xdn(X.c, dl)), {"Prev high": (dh, 1), "Prev low": (dl, 1)}, \
        {"Close − Prev high": X.c - dh, "Close − Prev low": X.c - dl}


DRB_NAME = "Daily Range Breakout (DRB)"
DRB_SCHEMA = [("days", "Range = high / low of the last N completed days", 1), ("buf", "Buffer beyond the range (points)", 0.0),
              ("confirm", "Breakout confirmed by", ["Candle close beyond the level", "Price touches the level"]),
              ("once", "Only the first breakout per side per day", True)]


def drb_levels(X, p):
    """High / low of the last N COMPLETED days, per bar (the current day is never part of its own range)."""
    n_ = max(int(p.get("days", 1)), 1)
    if TF_MIN.get(X.tf, 1) >= 1440:
        hi = pd.Series(X.h).rolling(n_).max().shift(1).to_numpy()
        lo = pd.Series(X.l).rolling(n_).min().shift(1).to_numpy()
        return hi, lo
    dh, dl = pd.Series(X.h).groupby(X.dates).max(), pd.Series(X.l).groupby(X.dates).min()
    hi = dh.rolling(n_).max().shift(1).reindex(X.dates).to_numpy()
    lo = dl.rolling(n_).min().shift(1).reindex(X.dates).to_numpy()
    return hi, lo


def st_drb(X, p):
    hi, lo = drb_levels(X, p)
    up, dn = hi + float(p.get("buf", 0.0)), lo - float(p.get("buf", 0.0))
    with np.errstate(invalid="ignore"):
        if str(p.get("confirm", "")).startswith("Price touches"):
            lg, sh = (X.h >= up) & (prv(X.h) < prv(up)), (X.l <= dn) & (prv(X.l) > prv(dn))
            lg, sh = lg | ((X.h >= up) & np.isnan(prv(up))), sh | ((X.l <= dn) & np.isnan(prv(dn)))
        else:
            lg, sh = xup(X.c, up), xdn(X.c, dn)
    lg, sh = np.asarray(lg & np.isfinite(up), bool), np.asarray(sh & np.isfinite(dn), bool)
    if p.get("once", True):
        for m in (lg, sh):
            seen = set()
            for i in np.flatnonzero(m):
                if X.dates[i] in seen:
                    m[i] = False
                seen.add(X.dates[i])
    return S(X.n, lg, sh), {"DRB high": (up, 1), "DRB low": (dn, 1)}, {"Close − DRB high": X.c - up, "Close − DRB low": X.c - dn}


def st_fvg_retest(X, p):
    n, o, h, l, c = X.n, X.o, X.h, X.l, X.c
    lg, sh = np.zeros(n, bool), np.zeros(n, bool)
    zones = []   # [kind, bottom, top]
    for i in range(2, n):
        for z in zones[:]:
            if z[0] == 1:
                if c[i] < z[1]:
                    zones.remove(z)
                elif l[i] <= z[2] and c[i] > z[1] and c[i] > o[i]:
                    lg[i] = True
                    zones.remove(z)
            else:
                if c[i] > z[2]:
                    zones.remove(z)
                elif h[i] >= z[1] and c[i] < z[2] and c[i] < o[i]:
                    sh[i] = True
                    zones.remove(z)
        if l[i] > h[i - 2] and c[i - 1] > o[i - 1]:
            zones.append([1, h[i - 2], l[i]])
        if h[i] < l[i - 2] and c[i - 1] < o[i - 1]:
            zones.append([-1, h[i], l[i - 2]])
        zones = zones[-p["max"]:]
    return S(n, lg, sh), {}, {}


def st_liqsweep(X, p):
    swh, _, swl, _ = X.sw()
    ll_, hh_ = prv(swl), prv(swh)
    lg = (X.l < ll_) & (X.c > ll_) & (X.c > X.o)
    sh = (X.h > hh_) & (X.c < hh_) & (X.c < X.o)
    return S(X.n, lg, sh), {"Swing high": (swh, 1), "Swing low": (swl, 1)}, {}


def st_volbreak(X, p):
    vm = X.sma(p["len"], "v")
    big = (X.v >= p["mult"] * vm) & ((X.h - X.l) >= X.atr(14))
    lg, sh = big & (X.c > X.o) & (X.c > prv(X.h)), big & (X.c < X.o) & (X.c < prv(X.l))
    return S(X.n, first(lg), first(sh)), {}, {}


def st_rsi_rev(X, p):
    r = X.rsi(p["len"])
    return S(X.n, xup(r, p["os"]), xdn(r, p["ob"])), {f"RSI {p['len']}": (r, 0)}, \
        {"RSI − oversold": r - p["os"], "RSI − overbought": r - p["ob"]}


def st_pin(X, p):
    body = np.abs(X.c - X.o)
    rng = X.h - X.l
    lw, uw = np.minimum(X.o, X.c) - X.l, X.h - np.maximum(X.o, X.c)
    with np.errstate(invalid="ignore"):
        lg = (rng > 0) & (lw >= p["ratio"] * np.maximum(body, 1e-12)) & (uw <= 0.25 * rng) & ((X.c - X.l) >= 0.66 * rng)
        sh = (rng > 0) & (uw >= p["ratio"] * np.maximum(body, 1e-12)) & (lw <= 0.25 * rng) & ((X.h - X.c) >= 0.66 * rng)
    return S(X.n, lg, sh), {}, {}


# ----------------------------------------------------------------------------
# Additional popular systematic strategies
# ----------------------------------------------------------------------------
def _hma(x, n):
    n = max(int(n), 2)
    return _wma(2 * _wma(x, max(n // 2, 1)) - _wma(x, n), max(int(round(math.sqrt(n))), 1))


def _kama(x, n, fast=2, slow=30):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) <= n:
        return out
    fa, sa = 2 / (fast + 1), 2 / (slow + 1)
    out[n - 1] = x[n - 1]
    for i in range(n, len(x)):
        vol = np.abs(np.diff(x[i - n:i + 1])).sum()
        er = abs(x[i] - x[i - n]) / vol if vol > 0 else 0.0
        sc = (er * (fa - sa) + sa) ** 2
        out[i] = out[i - 1] + sc * (x[i] - out[i - 1])
    return out


def _ha(X):
    hc = (X.o + X.h + X.l + X.c) / 4
    ho = np.empty(X.n)
    ho[0] = (X.o[0] + X.c[0]) / 2
    for i in range(1, X.n):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return ho, np.maximum.reduce([X.h, ho, hc]), np.minimum.reduce([X.l, ho, hc]), hc


def st_hma(X, p):
    f, s = _hma(X.c, p["fast"]), _hma(X.c, p["slow"])
    return S(X.n, xup(f, s), xdn(f, s)), {f"HMA {p['fast']}": (f, 1), f"HMA {p['slow']}": (s, 1)}, {"Fast − Slow": f - s}


def st_kama(X, p):
    k = _kama(X.c, p["n"], p["fast"], p["slow"])
    return S(X.n, xup(X.c, k), xdn(X.c, k)), {f"KAMA {p['n']}": (k, 1)}, {"Close − KAMA": X.c - k}


def st_ribbon(X, p):
    lens = [max(int(round(v * p["scale"])), 1) for v in (8, 13, 21, 34, 55)]
    em = [X.ema(n) for n in lens]
    with np.errstate(invalid="ignore"):
        up = np.logical_and.reduce([em[i] > em[i + 1] for i in range(4)]) & (X.c > em[0])
        dn = np.logical_and.reduce([em[i] < em[i + 1] for i in range(4)]) & (X.c < em[0])
    return S(X.n, first(up), first(dn)), {f"EMA {n}": (e, 1) for n, e in zip(lens, em)}, {"EMA fast − slow": em[0] - em[-1]}


def st_tri_st(X, p):
    trs, info = [], {}
    for f, n in ((p["f1"], 10), (p["f2"], 11), (p["f3"], 12)):
        ln, tr = X.st(f, n)
        trs.append(tr)
        info[f"Supertrend {f:g}"] = (ln, 1)
    up, dn = (trs[0] == 1) & (trs[1] == 1) & (trs[2] == 1), (trs[0] == -1) & (trs[1] == -1) & (trs[2] == -1)
    return S(X.n, first(up), first(dn)), info, {}


def st_st_ema(X, p):
    ln, tr = X.st(p["factor"], p["atr"])
    e = X.ema(p["trend"])
    with np.errstate(invalid="ignore"):
        lg = (tr == 1) & (prv(tr) == -1) & (X.c > e)
        sh = (tr == -1) & (prv(tr) == 1) & (X.c < e)
    return S(X.n, lg, sh), {"Supertrend": (ln, 1), f"EMA {p['trend']}": (e, 1)}, {"Close − Supertrend": X.c - ln}


def st_zscore(X, p):
    m, sd = _roll(X.c, p["n"], "mean"), _roll(X.c, p["n"], "std")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (X.c - m) / sd
    return S(X.n, xup(z, -p["z"]), xdn(z, p["z"])), {"Z-score": (z, 0)}, {"Z + threshold": z + p["z"], "Z − threshold": z - p["z"]}


def st_connors(X, p):
    r = X.rsi(p["len"])
    tr = X.sma(p["trend"])
    with np.errstate(invalid="ignore"):
        lg, sh = first((r < p["os"]) & (X.c > tr)), first((r > p["ob"]) & (X.c < tr))
    return S(X.n, lg, sh), {f"RSI {p['len']}": (r, 0), f"SMA {p['trend']}": (tr, 1)}, {"RSI − oversold": r - p["os"]}


def st_aroon(X, p):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    n = int(p["n"])
    up, dn = np.full(X.n, np.nan), np.full(X.n, np.nan)
    if X.n > n:
        up[n:] = 100 * (n - swv(X.h, n + 1)[:, ::-1].argmax(1)) / n
        dn[n:] = 100 * (n - swv(X.l, n + 1)[:, ::-1].argmin(1)) / n
    return S(X.n, xup(up, dn), xdn(up, dn)), {"Aroon up": (up, 0), "Aroon down": (dn, 0)}, {"Up − Down": up - dn}


def st_vortex(X, p):
    n = int(p["n"])
    vmp, vmm = np.abs(X.h - prv(X.l)), np.abs(X.l - prv(X.h))
    tr = pd.Series(X.tr()).rolling(n, min_periods=n).sum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        vp, vm = pd.Series(vmp).rolling(n, min_periods=n).sum().to_numpy() / tr, pd.Series(vmm).rolling(n, min_periods=n).sum().to_numpy() / tr
    return S(X.n, xup(vp, vm), xdn(vp, vm)), {"VI+": (vp, 0), "VI−": (vm, 0)}, {"VI+ − VI−": vp - vm}


def st_ao(X, p):
    ao = X.sma(p["fast"], "hl2") - X.sma(p["slow"], "hl2")
    return S(X.n, xup(ao, 0.0), xdn(ao, 0.0)), {"Awesome Oscillator": (ao, 0)}, {"AO": ao}


def st_trix(X, p):
    e = pd.Series(X.c)
    for _ in range(3):
        e = e.ewm(span=int(p["n"]), adjust=False).mean()
    tx = (e.pct_change() * 100).to_numpy()
    sg = pd.Series(tx).ewm(span=int(p["sig"]), adjust=False).mean().to_numpy()
    return S(X.n, xup(tx, sg), xdn(tx, sg)), {"TRIX": (tx, 0), "Signal": (sg, 0)}, {"TRIX − Signal": tx - sg}


def st_willr(X, p):
    hh, ll = X.hh(p["n"]), X.ll(p["n"])
    with np.errstate(divide="ignore", invalid="ignore"):
        w = -100 * (hh - X.c) / (hh - ll)
    return S(X.n, xup(w, -p["os"]), xdn(w, -p["ob"])), {"Williams %R": (w, 0)}, {"%R + oversold": w + p["os"]}


def st_mfi(X, p):
    if np.nansum(X.v) == 0:
        X.warn.append("MFI Reversion needs volume data")
        return S(X.n, False, False), {}, {}
    m = _mfi(X, int(p["n"]))
    return S(X.n, xup(m, p["os"]), xdn(m, p["ob"])), {"MFI": (m, 0)}, {"MFI − oversold": m - p["os"], "MFI − overbought": m - p["ob"]}


def st_kc_revert(X, p):
    m, a = X.ema(p["len"]), X.atr(p["atr"])
    u, lo = m + p["mult"] * a, m - p["mult"] * a
    return S(X.n, xup(X.c, lo), xdn(X.c, u)), {"KC upper": (u, 1), "KC mid": (m, 1), "KC lower": (lo, 1)}, \
        {"Close − Lower": X.c - lo, "Close − Upper": X.c - u}


def st_turtle(X, p):
    up, dn = prv(X.hh(p["n"])), prv(X.ll(p["n"]))
    e = X.ema(p["trend"])
    with np.errstate(invalid="ignore"):
        lg, sh = first((X.c > up) & (X.c > e)), first((X.c < dn) & (X.c < e))
    return S(X.n, lg, sh), {"Donchian high": (up, 1), "Donchian low": (dn, 1), f"EMA {p['trend']}": (e, 1)}, {"Close − High": X.c - up, "Close − Low": X.c - dn}


def st_ichi_cloud(X, p):
    def mid(n):
        return (X.hh(n) + X.ll(n)) / 2
    k = int(p["k"])
    ten, kij = mid(p["t"]), mid(k)
    if X.n <= k:
        return S(X.n, False, False), {}, {}
    sa = np.r_[np.full(k, np.nan), ((ten + kij) / 2)[:-k]]
    sb = np.r_[np.full(k, np.nan), mid(p["b"])[:-k]]
    top, bot = np.fmax(sa, sb), np.fmin(sa, sb)
    return S(X.n, xup(X.c, top), xdn(X.c, bot)), {"Cloud top": (top, 1), "Cloud bottom": (bot, 1)}, {"Close − top": X.c - top, "Close − bottom": X.c - bot}


def st_ha_trend(X, p):
    ho, hh, hl, hc = _ha(X)
    e = X.ema(p["len"])
    rng = np.maximum(hh - hl, 1e-12)
    with np.errstate(invalid="ignore"):
        bull = (hc > ho) & ((np.minimum(ho, hc) - hl) <= 0.1 * rng) & (hc > e)
        bear = (hc < ho) & ((hh - np.maximum(ho, hc)) <= 0.1 * rng) & (hc < e)
    return S(X.n, first(bull), first(bear)), {f"EMA {p['len']}": (e, 1)}, {}


def st_elder(X, p):
    e = X.ema(p["ema"])
    _, _, h = X.macd(12, 26, 9)
    with np.errstate(invalid="ignore"):
        up, dn = (e > prv(e)) & (h > prv(h)), (e < prv(e)) & (h < prv(h))
    return S(X.n, first(up), first(dn)), {f"EMA {p['ema']}": (e, 1)}, {}


def st_linreg(X, p):
    lr = _linreg(X.c, int(p["n"]))
    sl = lr - prv(lr)
    with np.errstate(invalid="ignore"):
        lg, sh = xup(X.c, lr) & (sl > 0), xdn(X.c, lr) & (sl < 0)
    return S(X.n, lg, sh), {f"LinReg {p['n']}": (lr, 1)}, {"Close − LinReg": X.c - lr}


def st_bb_rsi(X, p):
    b, u, lo = X.bb(p["len"], p["mult"])
    r = X.rsi(14)
    with np.errstate(invalid="ignore"):
        lg, sh = first((X.c < lo) & (r < p["os"])), first((X.c > u) & (r > p["ob"]))
    return S(X.n, lg, sh), {"BB upper": (u, 1), "BB lower": (lo, 1)}, {"Close − Lower": X.c - lo, "Close − Upper": X.c - u}


def st_cpr(X, p):
    """Central Pivot Range breakout (popular in India): previous session H/L/C -> P, BC, TC."""
    if TF_MIN.get(X.tf, 1) >= 1440:
        ph, pl, pc = prv(X.h), prv(X.l), prv(X.c)
    else:
        ph = pd.Series(X.h).groupby(X.dates).max().shift(1).reindex(X.dates).to_numpy()
        pl = pd.Series(X.l).groupby(X.dates).min().shift(1).reindex(X.dates).to_numpy()
        pc = pd.Series(X.c).groupby(X.dates).last().shift(1).reindex(X.dates).to_numpy()
    P = (ph + pl + pc) / 3
    bc = (ph + pl) / 2
    tc = 2 * P - bc
    top, bot = np.fmax(bc, tc), np.fmin(bc, tc)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.ones(X.n, bool) if p["maxw"] <= 0 else ((top - bot) / P * 100 <= p["maxw"])
        lg, sh = xup(X.c, top) & ok, xdn(X.c, bot) & ok
    return S(X.n, lg, sh), {"CPR top": (top, 1), "CPR bottom": (bot, 1), "Pivot": (P, 1)}, {"Close − top": X.c - top, "Close − bottom": X.c - bot}


# ----------------------------------------------------------------------------
# Price-action / ICT / Fibonacci / range / volume-profile strategies
# Strategies with an "auto" parameter can supply their own stop (info["_sl"]) and an automatic reward:risk target.
# ----------------------------------------------------------------------------
def _pivot_lists(X, k):
    """Confirmed swing pivots: ([(idx, price, confirmed_at)] highs, lows)."""
    def f():
        H, L = [], []
        for j in range(k, X.n - k):
            if X.h[j] > X.h[j - k:j].max() and X.h[j] >= X.h[j + 1:j + k + 1].max():     # plateau -> first bar only
                H.append((j, float(X.h[j]), j + k))
            if X.l[j] < X.l[j - k:j].min() and X.l[j] <= X.l[j + 1:j + k + 1].min():
                L.append((j, float(X.l[j]), j + k))
        return H, L
    return X._memo(("pivl", int(k)), f)


def _fib_leg(X, k):
    """Per bar: last confirmed swing high / low (value, index). The later pivot ends the impulse leg."""
    def f():
        H, L = _pivot_lists(X, k)
        n = X.n
        hv, lv = np.full(n, np.nan), np.full(n, np.nan)
        hi_, li_ = np.full(n, -1), np.full(n, -1)
        ph = pl = 0
        ch, cl = (-1, np.nan), (-1, np.nan)
        for i in range(n):
            while ph < len(H) and H[ph][2] <= i:
                ch = (H[ph][0], H[ph][1])
                ph += 1
            while pl < len(L) and L[pl][2] <= i:
                cl = (L[pl][0], L[pl][1])
                pl += 1
            hi_[i], hv[i], li_[i], lv[i] = ch[0], ch[1], cl[0], cl[1]
        return hv, lv, hi_, li_
    return X._memo(("fibleg", int(k)), f)


def _active_fvg(X, maxage=40):
    """Latest un-mitigated bullish / bearish fair value gap at each bar: (bull_bot, bull_top, bear_bot, bear_top)."""
    def f():
        n, o, h, l, c = X.n, X.o, X.h, X.l, X.c
        bb, bt, sb, st_ = (np.full(n, np.nan) for _ in range(4))
        zb, zs = None, None
        for i in range(2, n):
            if zb and (c[i] < zb[0] or i - zb[2] > maxage):
                zb = None
            if zs and (c[i] > zs[1] or i - zs[2] > maxage):
                zs = None
            if l[i] > h[i - 2] and c[i - 1] > o[i - 1]:
                zb = (h[i - 2], l[i], i)
            if h[i] < l[i - 2] and c[i - 1] < o[i - 1]:
                zs = (h[i], l[i - 2], i)
            if zb:
                bb[i], bt[i] = zb[0], zb[1]
            if zs:
                sb[i], st_[i] = zs[0], zs[1]
        return bb, bt, sb, st_
    return X._memo(("afvg", int(maxage)), f)


def _pa_flags(X):
    o, h, l, c = X.o, X.h, X.l, X.c
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-12)
    lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
    with np.errstate(invalid="ignore"):
        hammer = (lw >= 2 * body) & (uw <= np.maximum(body, 0.15 * rng)) & (c >= l + 0.6 * rng)
        star = (uw >= 2 * body) & (lw <= np.maximum(body, 0.15 * rng)) & (c <= l + 0.4 * rng)
        beng = (c > o) & (prv(c) < prv(o)) & (c >= prv(o)) & (o <= prv(c))
        seng = (c < o) & (prv(c) > prv(o)) & (c <= prv(o)) & (o >= prv(c))
        ib_up = (prv(h) < prv(h, 2)) & (prv(l) > prv(l, 2)) & (c > prv(h))
        ib_dn = (prv(h) < prv(h, 2)) & (prv(l) > prv(l, 2)) & (c < prv(l))
    return hammer | beng | ib_up, star | seng | ib_dn


_AUTO = [("auto", "Use strategy SL + auto target (off = sidebar SL / target)", False), ("rr", "Auto target reward : risk", 2.0),
         ("buf", "SL buffer (× ATR)", 0.25)]


def _pack(X, lg, sh, sl, info=None, gap=None):
    info = dict(info or {})
    info["_sl"] = (sl, 0)
    return S(X.n, lg, sh), info, (gap or {})


# ---- EMA + classic pivot (P / R1 / R2 / S1 / S2) break with confirmation ------------------
def st_ema_pivot(X, p):
    pv = _pivots_prev(X)
    e, a, n, m = X.ema(p["ema"]), X.atr(14), X.n, int(p["confirm"])
    lg, sh, sl = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
    for nm in ("P", "R1", "R2"):
        lvl = pv[nm]
        up = xup(X.c, lvl)
        with np.errstate(invalid="ignore"):
            above = X.c > lvl
        for i in range(m, n):
            if up[i - m] and above[i - m:i + 1].all() and X.c[i] > e[i] and e[i] > e[i - 1] and not lg[i]:
                lg[i] = True
                sl[i] = min(float(X.l[i - m:i + 1].min()), float(lvl[i])) - p["buf"] * a[i]
    for nm in ("P", "S1", "S2"):
        lvl = pv[nm]
        dn = xdn(X.c, lvl)
        with np.errstate(invalid="ignore"):
            below = X.c < lvl
        for i in range(m, n):
            if dn[i - m] and below[i - m:i + 1].all() and X.c[i] < e[i] and e[i] < e[i - 1] and not sh[i]:
                sh[i] = True
                sl[i] = max(float(X.h[i - m:i + 1].max()), float(lvl[i])) + p["buf"] * a[i]
    lg, sh = first(lg), first(sh)
    return _pack(X, lg, sh, sl, {f"EMA {p['ema']}": (e, 1), "Pivot": (pv["P"], 1), "R1": (pv["R1"], 1), "S1": (pv["S1"], 1)})


# ---- Price action composite ---------------------------------------------------------------
def st_pa_comp(X, p):
    bull_pa, bear_pa = _pa_flags(X)
    e, r, a = X.ema(p["trend"]), X.rsi(14), X.atr(14)
    swh, _, swl, _ = X.sw()
    avgv = _roll(X.v, 20, "mean")
    with np.errstate(invalid="ignore"):
        nsup, nres = np.abs(X.l - swl) <= 0.5 * a, np.abs(X.h - swh) <= 0.5 * a
        vs = (X.v > 1.2 * avgv) if np.nansum(X.v) > 0 else np.zeros(X.n, bool)
        sc_l = bull_pa * 1 + (X.c > e) + (r > 50) + nsup + vs + (X.c > X.o)
        sc_s = bear_pa * 1 + (X.c < e) + (r < 50) + nres + vs + (X.c < X.o)
        lg, sh = first(bull_pa & (sc_l >= p["need"])), first(bear_pa & (sc_s >= p["need"]))
    sl = np.where(lg, X.l - p["buf"] * a, np.where(sh, X.h + p["buf"] * a, np.nan))
    return _pack(X, lg, sh, sl, {f"EMA {p['trend']}": (e, 1)}, {"Long score": sc_l - p["need"], "Short score": sc_s - p["need"]})


# ---- Macro trend EMA scalper ---------------------------------------------------------------
def st_macro_scalper(X, p):
    macro, f, s_ = X.ema(p["macro"]), X.ema(p["fast"]), X.ema(p["slow"])
    a = X.atr(14)
    with np.errstate(invalid="ignore"):
        up_t, dn_t = (X.c > macro) & (macro > prv(macro, 3)), (X.c < macro) & (macro < prv(macro, 3))
        lg, sh = xup(f, s_) & up_t, xdn(f, s_) & dn_t
        # pullback scalp: touches the slow EMA inside the macro trend and closes back with the trend
        lg |= first(up_t & (X.l <= s_) & (X.c > s_) & (X.c > X.o) & (f > s_))
        sh |= first(dn_t & (X.h >= s_) & (X.c < s_) & (X.c < X.o) & (f < s_))
    sl = np.where(lg, np.minimum(X.l, s_) - p["buf"] * a, np.where(sh, np.maximum(X.h, s_) + p["buf"] * a, np.nan))
    return _pack(X, lg, sh, sl, {f"Macro EMA {p['macro']}": (macro, 1), f"EMA {p['fast']}": (f, 1), f"EMA {p['slow']}": (s_, 1)}, {"Fast − Slow": f - s_})


# ---- ICT kill-zone Judas swing -------------------------------------------------------------
def st_judas(X, p):
    n = X.n
    if TF_MIN.get(X.tf, 1) >= 1440:
        X.warn.append("ICT Kill Zone Judas Swing needs an intraday timeframe")
        return S(n, False, False), {}, {}
    hhmm = np.asarray(X.t.hour * 100 + X.t.minute)
    a = X.atr(14)
    lg, sh, sl = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
    day, open_px, up_x, dn_x, fired = None, None, None, None, False
    for i in range(n):
        if X.dates[i] != day:
            day, open_px, up_x, dn_x, fired = X.dates[i], None, None, None, False
        if not (p["zs"] <= hhmm[i] < p["ze"]) or np.isnan(a[i]):
            continue
        if open_px is None:
            open_px = X.o[i]
        if X.h[i] - open_px >= p["k"] * a[i]:
            up_x = X.h[i] if up_x is None else max(up_x, X.h[i])
        if open_px - X.l[i] >= p["k"] * a[i]:
            dn_x = X.l[i] if dn_x is None else min(dn_x, X.l[i])
        if not fired:
            if up_x is not None and X.c[i] < open_px:
                sh[i], sl[i], fired = True, up_x + p["buf"] * a[i], True
            elif dn_x is not None and X.c[i] > open_px:
                lg[i], sl[i], fired = True, dn_x - p["buf"] * a[i], True
    return _pack(X, lg, sh, sl)


# ---- ICT fair value gap entry (displacement + consequent-encroachment retest) ---------------
def st_ict_fvg(X, p):
    n, o, h, l, c = X.n, X.o, X.h, X.l, X.c
    a, e = X.atr(14), X.ema(p["trend"])
    lg, sh, sl = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
    zones = []
    for i in range(2, n):
        for z in zones[:]:
            z[3] += 1
            kind, bot, top = z[0], z[1], z[2]
            mid = (bot + top) / 2
            if z[3] > p["age"] or (kind == 1 and c[i] < bot) or (kind == -1 and c[i] > top):
                zones.remove(z)
            elif kind == 1 and l[i] <= mid and c[i] > mid and c[i] > o[i] and (not p["use_trend"] or c[i] > e[i]):
                lg[i], sl[i] = True, bot - p["buf"] * a[i]
                zones.remove(z)
            elif kind == -1 and h[i] >= mid and c[i] < mid and c[i] < o[i] and (not p["use_trend"] or c[i] < e[i]):
                sh[i], sl[i] = True, top + p["buf"] * a[i]
                zones.remove(z)
        body = abs(c[i - 1] - o[i - 1])
        if not np.isnan(a[i - 1]) and body >= p["disp"] * a[i - 1]:
            if l[i] > h[i - 2] and c[i - 1] > o[i - 1]:
                zones.append([1, h[i - 2], l[i], 0])
            if h[i] < l[i - 2] and c[i - 1] < o[i - 1]:
                zones.append([-1, h[i], l[i - 2], 0])
        del zones[:-6]
    return _pack(X, lg, sh, sl, {f"EMA {p['trend']}": (e, 1)})


# ---- Fibonacci family -------------------------------------------------------------------------
def _fib_core(X, p, confirm):
    hv, lv, hi_, li_ = _fib_leg(X, int(p["k"]))
    a = X.atr(14)
    R = hv - lv
    bull, bear = (hi_ > li_) & (li_ >= 0), (li_ > hi_) & (hi_ >= 0)
    with np.errstate(invalid="ignore"):
        big = R >= p["minr"] * a
        zt, zb = hv - p["lo"] * R, hv - p["hi"] * R              # bullish leg: pull-back zone (top, bottom)
        bz_b, bz_t = lv + p["lo"] * R, lv + p["hi"] * R           # bearish leg: bounce zone (bottom, top)
        lg = bull & big & (X.l <= zt) & (X.c > zb) & (X.c > X.o)
        sh = bear & big & (X.h >= bz_b) & (X.c < bz_t) & (X.c < X.o)
        cl, cs, extra, gap = confirm(X, p, zb, zt, bz_b, bz_t, a)
        lg, sh = first(lg & cl), first(sh & cs)
        sl = np.where(lg, lv - p["buf"] * a, np.where(sh, hv + p["buf"] * a, np.nan))
    info = {"Fib leg high": (hv, 1), "Fib leg low": (lv, 1), "Pull-back zone top": (zt, 1), "Pull-back zone bottom": (zb, 1), **extra}
    return _pack(X, lg, sh, sl, info, gap)


_FIB_P = [("k", "Swing strength (bars each side)", 5), ("lo", "Retracement zone start", 0.5), ("hi", "Retracement zone end", 0.618),
          ("minr", "Min leg size (× ATR)", 2.0)]


def st_fib_ema(X, p):
    def conf(X, p, zb, zt, bb, bt, a):
        e = X.ema(p["ema"])
        with np.errstate(invalid="ignore"):
            return (X.c > e) & (e > prv(e)), (X.c < e) & (e < prv(e)), {f"EMA {p['ema']}": (e, 1)}, {}
    return _fib_core(X, p, conf)


def st_fib_rsi(X, p):
    def conf(X, p, zb, zt, bb, bt, a):
        r = X.rsi(14)
        rmin = pd.Series(r).rolling(5, min_periods=1).min().to_numpy()
        rmax = pd.Series(r).rolling(5, min_periods=1).max().to_numpy()
        with np.errstate(invalid="ignore"):
            return (r > prv(r)) & (rmin <= p["os"]), (r < prv(r)) & (rmax >= p["ob"]), {"RSI": (r, 0)}, {}
    return _fib_core(X, p, conf)


def st_fib_pivot(X, p):
    def conf(X, p, zb, zt, bb, bt, a):
        pv = _pivots_prev(X)
        tol = p["tol"] * a
        hit_l, hit_s = np.zeros(X.n, bool), np.zeros(X.n, bool)
        with np.errstate(invalid="ignore"):
            for nm in ("P", "S1", "S2", "R1", "R2", "PDH", "PDL"):
                lv = pv[nm]
                hit_l |= (lv >= zb - tol) & (lv <= zt + tol)
                hit_s |= (lv >= bb - tol) & (lv <= bt + tol)
        return hit_l, hit_s, {"Pivot": (pv["P"], 1)}, {}
    return _fib_core(X, p, conf)


def st_fib_fvg(X, p):
    def conf(X, p, zb, zt, bb, bt, a):
        fb, ft, sb, stt = _active_fvg(X, int(p["age"]))
        with np.errstate(invalid="ignore"):
            return (ft >= zb) & (fb <= zt), (stt >= bb) & (sb <= bt), {}, {}
    return _fib_core(X, p, conf)


def st_fib_pa(X, p):
    def conf(X, p, zb, zt, bb, bt, a):
        bu, be = _pa_flags(X)
        return bu, be, {}, {}
    return _fib_core(X, p, conf)


# ---- Trend-line break with retest and EMA filter ------------------------------------------------
def st_tl_retest(X, p):
    n = X.n
    H, L = _pivot_lists(X, int(p["k"]))
    a, e = X.atr(14), X.ema(p["ema"])
    lg, sh, sl = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
    hs, ls, ph, pl = [], [], 0, 0
    pend_u = pend_d = None                      # (line value at anchor, slope, anchor idx, break bar)
    for i in range(n):
        while ph < len(H) and H[ph][2] <= i:
            hs.append(H[ph][:2])
            ph += 1
        while pl < len(L) and L[pl][2] <= i:
            ls.append(L[pl][:2])
            pl += 1
        if np.isnan(a[i]) or i == 0:
            continue
        if len(hs) >= 2 and hs[-1][1] < hs[-2][1]:                      # descending resistance line
            (i1, v1), (i2, v2) = hs[-2], hs[-1]
            sp = (v2 - v1) / (i2 - i1)
            if i > i2 and X.c[i] > v2 + sp * (i - i2) and X.c[i - 1] <= v2 + sp * (i - 1 - i2):
                pend_u = (v2, sp, i2, i)
        if len(ls) >= 2 and ls[-1][1] > ls[-2][1]:                      # ascending support line
            (i1, v1), (i2, v2) = ls[-2], ls[-1]
            sp = (v2 - v1) / (i2 - i1)
            if i > i2 and X.c[i] < v2 + sp * (i - i2) and X.c[i - 1] >= v2 + sp * (i - 1 - i2):
                pend_d = (v2, sp, i2, i)
        if pend_u and i > pend_u[3]:
            v2, sp, i2, bi = pend_u
            line = v2 + sp * (i - i2)
            if i - bi > p["wait"] or X.c[i] < line - 0.25 * a[i]:
                pend_u = None
            elif X.l[i] <= line + 0.25 * a[i] and X.c[i] > line and X.c[i] > e[i] and X.c[i] > X.o[i]:
                lg[i], sl[i], pend_u = True, min(X.l[i], line) - p["buf"] * a[i], None
        if pend_d and i > pend_d[3]:
            v2, sp, i2, bi = pend_d
            line = v2 + sp * (i - i2)
            if i - bi > p["wait"] or X.c[i] > line + 0.25 * a[i]:
                pend_d = None
            elif X.h[i] >= line - 0.25 * a[i] and X.c[i] < line and X.c[i] < e[i] and X.c[i] < X.o[i]:
                sh[i], sl[i], pend_d = True, max(X.h[i], line) + p["buf"] * a[i], None
    return _pack(X, lg, sh, sl, {f"EMA {p['ema']}": (e, 1)})


# ---- EMA stack with pull-back + rejection candle ----------------------------------------------
def st_ema_pb(X, p):
    f, m, s_ = X.ema(p["fast"]), X.ema(p["mid"]), X.ema(p["slow"])
    a = X.atr(14)
    with np.errstate(invalid="ignore"):
        slow_up, slow_dn = np.where(np.isnan(s_), True, m > s_), np.where(np.isnan(s_), True, m < s_)
        bu, be = _pa_flags(X)
        lg = first((f > m) & slow_up & (X.l <= f + p["tol"] * a) & (X.c > f) & (X.c > X.o) & (bu | (X.c > prv(X.h))))
        sh = first((f < m) & slow_dn & (X.h >= f - p["tol"] * a) & (X.c < f) & (X.c < X.o) & (be | (X.c < prv(X.l))))
    sl = np.where(lg, np.minimum(X.l, m) - p["buf"] * a, np.where(sh, np.maximum(X.h, m) + p["buf"] * a, np.nan))
    return _pack(X, lg, sh, sl, {f"EMA {p['fast']}": (f, 1), f"EMA {p['mid']}": (m, 1), f"EMA {p['slow']}": (s_, 1)})


# ---- Fixed-range volume profile (POC / value area) --------------------------------------------
def _vp_block(h, l, v, nb, va):
    lo, hi = float(l.min()), float(h.max())
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, nb + 1)
    bl, bh = edges[:-1], edges[1:]
    hh = np.maximum(h, l + (hi - lo) * 1e-6)
    ov = np.clip(np.minimum(bh[None, :], hh[:, None]) - np.maximum(bl[None, :], l[:, None]), 0, None)
    prof = (ov / np.maximum(hh - l, 1e-12)[:, None] * v[:, None]).sum(0)
    tot = prof.sum()
    if tot <= 0:
        return None
    poc = int(prof.argmax())
    a_ = b_ = poc
    acc = prof[poc]
    while acc < va / 100.0 * tot and (a_ > 0 or b_ < nb - 1):
        up = prof[b_ + 1] if b_ < nb - 1 else -1
        dn = prof[a_ - 1] if a_ > 0 else -1
        if up >= dn:
            b_ += 1
            acc += prof[b_]
        else:
            a_ -= 1
            acc += prof[a_]
    return (bl[poc] + bh[poc]) / 2, bh[b_], bl[a_]


def _vp_levels(X, n, nb, va, by_day):
    def f():
        N = X.n
        poc, vah, val = (np.full(N, np.nan) for _ in range(3))
        vol = X.v if np.nansum(X.v) > 0 else np.ones(N)
        if by_day and TF_MIN.get(X.tf, 1) < 1440:
            days = pd.Series(range(N)).groupby(X.dates).agg(["min", "max"]).sort_values("min").to_numpy()
            blocks = [(int(a), int(b) + 1) for a, b in days]
        else:
            blocks = [(s_, min(s_ + n, N)) for s_ in range(0, N, n)]
        for bi in range(1, len(blocks)):
            a0, b0 = blocks[bi - 1]
            r = _vp_block(X.h[a0:b0], X.l[a0:b0], vol[a0:b0], nb, va)
            if r:
                s1, e1 = blocks[bi]
                poc[s1:e1], vah[s1:e1], val[s1:e1] = r
        return poc, vah, val
    return X._memo(("vp", int(n), int(nb), float(va), bool(by_day)), f)


def st_vprofile(X, p):
    poc, vah, val = _vp_levels(X, int(p["n"]), int(p["bins"]), float(p["va"]), bool(p["by_day"]))
    a = X.atr(14)
    if p["mode"].startswith("Breakout"):
        lg, sh = xup(X.c, vah), xdn(X.c, val)
        sl = np.where(lg, vah - p["buf"] * a, np.where(sh, val + p["buf"] * a, np.nan))
    else:
        lg, sh = xup(X.c, val), xdn(X.c, vah)
        sl = np.where(lg, X.l - p["buf"] * a, np.where(sh, X.h + p["buf"] * a, np.nan))
    if np.nansum(X.v) == 0:
        X.warn.append("No volume data: the profile uses time-at-price (TPO) instead of volume")
    return _pack(X, lg, sh, sl, {"POC": (poc, 1), "VAH": (vah, 1), "VAL": (val, 1)}, {"Close − VAH": X.c - vah, "Close − VAL": X.c - val})


# ---- Accumulation → manipulation → distribution -------------------------------------------------
def st_amd(X, p):
    hh, ll = prv(X.hh(p["n"])), prv(X.ll(p["n"]))
    a = X.atr(14)
    with np.errstate(invalid="ignore"):
        tight = (hh - ll) <= p["tight"] * a                                   # accumulation: compressed range
        lg = first(tight & (X.l < ll) & (X.c > ll) & (X.c > X.o))             # manipulation sweep of the lows, close back inside
        sh = first(tight & (X.h > hh) & (X.c < hh) & (X.c < X.o))
    sl = np.where(lg, X.l - p["buf"] * a, np.where(sh, X.h + p["buf"] * a, np.nan))
    return _pack(X, lg, sh, sl, {"Range high": (hh, 1), "Range low": (ll, 1)})


# ---- Range breakout family ------------------------------------------------------------------------
def _rb_base(X, p):
    hh, ll = prv(X.hh(p["n"])), prv(X.ll(p["n"]))
    a = X.atr(14)
    with np.errstate(invalid="ignore"):
        tight = np.ones(X.n, bool) if p["tight"] <= 0 else (hh - ll) <= p["tight"] * a
        lg, sh = first((X.c > hh) & tight), first((X.c < ll) & tight)
    return hh, ll, a, lg, sh


def _rb_pack(X, p, hh, ll, a, lg, sh, extra=None):
    w = hh - ll
    sl = np.where(lg, ll + p["slf"] * w - p["buf"] * a, np.where(sh, hh - p["slf"] * w + p["buf"] * a, np.nan))
    return _pack(X, lg, sh, sl, {"Range high": (hh, 1), "Range low": (ll, 1), **(extra or {})})


def st_rb(X, p):
    hh, ll, a, lg, sh = _rb_base(X, p)
    return _rb_pack(X, p, hh, ll, a, lg, sh)


def st_rb_rsi(X, p):
    hh, ll, a, lg, sh = _rb_base(X, p)
    r = X.rsi(14)
    with np.errstate(invalid="ignore"):
        lg, sh = lg & (r > p["rsi"]), sh & (r < 100 - p["rsi"])
    return _rb_pack(X, p, hh, ll, a, lg, sh, {"RSI": (r, 0)})


def st_rb_ema(X, p):
    hh, ll, a, lg, sh = _rb_base(X, p)
    e = X.ema(p["ema"])
    with np.errstate(invalid="ignore"):
        lg, sh = lg & (X.c > e) & (e > prv(e)), sh & (X.c < e) & (e < prv(e))
    return _rb_pack(X, p, hh, ll, a, lg, sh, {f"EMA {p['ema']}": (e, 1)})


def st_rb_fvg(X, p):
    hh, ll, a, lg, sh = _rb_base(X, p)
    with np.errstate(invalid="ignore"):
        fb = (X.l > prv(X.h, 2)) & (X.c > X.o)
        fs = (X.h < prv(X.l, 2)) & (X.c < X.o)
        lg, sh = lg & (fb | prv(fb)), sh & (fs | prv(fs))
    return _rb_pack(X, p, hh, ll, a, lg, sh)


def st_rb_fib(X, p):
    """Breakout → wait for a pull-back into the Fibonacci zone of the breakout leg → enter on the rejection candle."""
    hh, ll, a, b_l, b_s = _rb_base(X, p)
    n = X.n
    lg, sh = np.zeros(n, bool), np.zeros(n, bool)
    pend = None                                   # [side, breakout bar, level, leg origin, extreme]
    for i in range(n):
        if b_l[i]:
            pend = [1, i, hh[i], ll[i], X.h[i]]
        elif b_s[i]:
            pend = [-1, i, ll[i], hh[i], X.l[i]]
        elif pend and i > pend[1]:
            sd, bi, lvl, org, ext = pend
            if i - bi > p["wait"] or (sd == 1 and X.c[i] < lvl) or (sd == -1 and X.c[i] > lvl):
                pend = None
                continue
            ext = max(ext, X.h[i]) if sd == 1 else min(ext, X.l[i])
            pend[4] = ext
            leg = abs(ext - org)
            z_top = ext - sd * p["flo"] * leg
            z_bot = ext - sd * p["fhi"] * leg
            if sd == 1 and X.l[i] <= z_top and X.c[i] > z_bot and X.c[i] > X.o[i]:
                lg[i], pend = True, None
            elif sd == -1 and X.h[i] >= z_top and X.c[i] < z_bot and X.c[i] < X.o[i]:
                sh[i], pend = True, None
    return _rb_pack(X, p, hh, ll, a, lg, sh)


MA_KINDS = ["EMA", "SMA", "RMA"]
STRATS = {
    "EMA/SMA Crossover": (st_cross, [("ma", "MA type", MA_KINDS), ("fast", "Fast length", 9), ("slow", "Slow length", 21)]),
    "Triple EMA Crossover": (st_triple, [("fast", "Fast EMA", 9), ("mid", "Mid EMA", 21), ("slow", "Slow EMA", 50)]),
    "RSI 60/40": (st_rsi, [("len", "RSI length", 14), ("hi", "Long above", 60.0), ("lo", "Short below", 40.0)]),
    "EMA Pullback": (st_pullback, [("pull", "Pullback EMA", 21), ("trend", "Trend EMA", 50)]),
    "Support Breakdown (short)": (st_support_break, [("n", "Lookback", 20)]),
    "Resistance Breakout (long)": (st_resist_break, [("n", "Lookback", 20)]),
    "SMC (BOS + FVG)": (st_smc, [("win", "FVG window (bars)", 5)]),
    "Elliott Wave-3 (heuristic)": (st_elliott, [("k", "Pivot strength", 3), ("rmin", "Wave-2 min retrace", 0.382), ("rmax", "Wave-2 max retrace", 0.786)]),
    "Supertrend Flip": (st_supertrend, [("factor", "Factor", 3.0), ("atr", "ATR length", 10)]),
    "MACD Signal Cross": (st_macd, [("fast", "Fast", 12), ("slow", "Slow", 26), ("sig", "Signal", 9)]),
    "Bollinger Breakout": (st_bb_break, [("len", "Length", 20), ("mult", "Mult", 2.0)]),
    "Bollinger Mean Reversion": (st_bb_revert, [("len", "Length", 20), ("mult", "Mult", 2.0)]),
    "Donchian Breakout": (st_donchian, [("n", "Lookback", 20)]),
    "ADX + DI Cross": (st_adx_di, [("len", "Length", 14), ("min", "Min ADX", 20.0)]),
    "Stochastic Cross (zones)": (st_stoch, [("k", "%K", 14), ("sk", "Smooth K", 3), ("d", "%D", 3), ("os", "Oversold", 20.0), ("ob", "Overbought", 80.0)]),
    "VWAP Cross": (st_vwap, []),
    "Heikin-Ashi Flip": (st_ha, []),
    "Inside Bar Breakout": (st_inside, []),
    "Engulfing Pattern": (st_engulf, []),
    "Opening Range Breakout": (st_orb, [("min", "Range minutes", 15)]),
    "Keltner Breakout": (st_keltner, [("len", "EMA length", 20), ("atr", "ATR length", 10), ("mult", "Mult", 2.0)]),
    "Ichimoku TK Cross + Cloud": (st_ichimoku, [("t", "Tenkan", 9), ("k", "Kijun", 26), ("b", "Span B", 52)]),
    "Parabolic SAR Flip": (st_psar, [("af", "Step", 0.02), ("maxaf", "Max step", 0.2)]),
    "CCI Level Cross": (st_cci, [("len", "Length", 20), ("lvl", "Level", 100.0)]),
    "ROC Zero Cross": (st_roc, [("n", "Length", 12)]),
    "Squeeze Release": (st_squeeze, [("len", "Length", 20)]),
    "Prev Day High/Low Breakout": (st_pdhl, []),
    DRB_NAME: (st_drb, DRB_SCHEMA),
    "FVG Retest": (st_fvg_retest, [("max", "Max active zones", 20)]),
    "Liquidity Sweep Reversal": (st_liqsweep, []),
    "Volume Breakout": (st_volbreak, [("len", "Volume avg length", 20), ("mult", "Volume × avg", 2.0)]),
    "RSI Reversion 30/70": (st_rsi_rev, [("len", "RSI length", 14), ("os", "Oversold", 30.0), ("ob", "Overbought", 70.0)]),
    "Pin Bar / Hammer": (st_pin, [("ratio", "Wick : body", 2.0)]),
    "Hull MA Cross": (st_hma, [("fast", "Fast HMA", 9), ("slow", "Slow HMA", 21)]),
    "KAMA Cross (adaptive MA)": (st_kama, [("n", "Efficiency length", 10), ("fast", "Fast constant", 2), ("slow", "Slow constant", 30)]),
    "EMA Ribbon Alignment": (st_ribbon, [("scale", "Length scale (1 = 8/13/21/34/55)", 1.0)]),
    "Triple Supertrend Agreement": (st_tri_st, [("f1", "Factor 1", 1.0), ("f2", "Factor 2", 2.0), ("f3", "Factor 3", 3.0)]),
    "Supertrend + EMA Trend Filter": (st_st_ema, [("factor", "Factor", 3.0), ("atr", "ATR length", 10), ("trend", "Trend EMA", 200)]),
    "Z-Score Mean Reversion": (st_zscore, [("n", "Lookback", 20), ("z", "Z threshold", 2.0)]),
    "Connors RSI-2 Pullback": (st_connors, [("len", "RSI length", 2), ("os", "Oversold", 10.0), ("ob", "Overbought", 90.0), ("trend", "Trend SMA", 200)]),
    "Aroon Cross": (st_aroon, [("n", "Length", 25)]),
    "Vortex Cross": (st_vortex, [("n", "Length", 14)]),
    "Awesome Oscillator Zero Cross": (st_ao, [("fast", "Fast", 5), ("slow", "Slow", 34)]),
    "TRIX Signal Cross": (st_trix, [("n", "EMA length", 15), ("sig", "Signal", 9)]),
    "Williams %R Reversal": (st_willr, [("n", "Length", 14), ("os", "Oversold (positive number)", 80.0), ("ob", "Overbought (positive number)", 20.0)]),
    "MFI Reversion (volume)": (st_mfi, [("n", "Length", 14), ("os", "Oversold", 20.0), ("ob", "Overbought", 80.0)]),
    "Keltner Mean Reversion": (st_kc_revert, [("len", "EMA length", 20), ("atr", "ATR length", 10), ("mult", "Mult", 2.0)]),
    "Turtle Breakout + Trend Filter": (st_turtle, [("n", "Breakout lookback", 20), ("trend", "Trend EMA", 100)]),
    "Ichimoku Cloud Breakout": (st_ichi_cloud, [("t", "Tenkan", 9), ("k", "Kijun", 26), ("b", "Span B", 52)]),
    "Heikin-Ashi Trend (no-wick + EMA)": (st_ha_trend, [("len", "EMA length", 20)]),
    "Elder Impulse": (st_elder, [("ema", "EMA length", 13)]),
    "Linear Regression Cross": (st_linreg, [("n", "Length", 50)]),
    "Bollinger + RSI Reversal": (st_bb_rsi, [("len", "BB length", 20), ("mult", "Mult", 2.0), ("os", "RSI oversold", 30.0), ("ob", "RSI overbought", 70.0)]),
    "CPR Breakout (Central Pivot Range)": (st_cpr, [("maxw", "Max CPR width % (0 = any)", 0.0)]),
    "EMA + Pivot S/R Break (confirmed, auto 1:R)": (st_ema_pivot, [("ema", "EMA length", 50), ("confirm", "Confirmation candles holding beyond the level", 1),
                                                                    ("auto", "Use strategy SL + auto target (off = sidebar SL / target)", True),
                                                                    ("rr", "Auto target reward : risk", 2.0), ("buf", "SL buffer (× ATR)", 0.25)]),
    "Price Action Composite": (st_pa_comp, [("trend", "Trend EMA", 50), ("need", "Min confluence score (of 7)", 4)] + _AUTO),
    "Macro Trend EMA Scalper": (st_macro_scalper, [("macro", "Macro trend EMA", 200), ("fast", "Fast EMA", 9), ("slow", "Slow EMA", 21)] + _AUTO),
    "ICT Kill Zone Judas Swing": (st_judas, [("zs", "Kill-zone start (IST, HHMM)", 915), ("ze", "Kill-zone end (IST, HHMM)", 1030),
                                              ("k", "False-move size (× ATR)", 0.5)] + _AUTO),
    "ICT Fair Value Gap Entry": (st_ict_fvg, [("trend", "Trend EMA", 50), ("disp", "Displacement body (× ATR)", 1.0), ("age", "Max gap age (bars)", 30),
                                               ("use_trend", "Trade only with the EMA trend", True)] + _AUTO),
    "Fibonacci + EMA": (st_fib_ema, _FIB_P + [("ema", "EMA length", 50)] + _AUTO),
    "Fibonacci + RSI": (st_fib_rsi, _FIB_P + [("os", "RSI oversold (longs)", 40.0), ("ob", "RSI overbought (shorts)", 60.0)] + _AUTO),
    "Fibonacci + Pivot Points": (st_fib_pivot, _FIB_P + [("tol", "Pivot tolerance (× ATR)", 0.25)] + _AUTO),
    "Fibonacci + Fair Value Gap": (st_fib_fvg, _FIB_P + [("age", "Max gap age (bars)", 40)] + _AUTO),
    "Fibonacci + Price Action": (st_fib_pa, _FIB_P + _AUTO),
    "Trendline Break + Retest + EMA": (st_tl_retest, [("k", "Swing strength (bars each side)", 5), ("ema", "EMA length", 50), ("wait", "Max bars to wait for the retest", 10)] + _AUTO),
    "EMA Pullback + Rejection Candle": (st_ema_pb, [("fast", "Fast EMA", 20), ("mid", "Mid EMA", 50), ("slow", "Slow EMA", 200), ("tol", "Touch tolerance (× ATR)", 0.3)] + _AUTO),
    "Fixed Range Volume Profile": (st_vprofile, [("n", "Bars per fixed range", 100), ("bins", "Price bins", 24), ("va", "Value area %", 70.0),
                                                  ("by_day", "Use each trading day as the range (intraday)", True),
                                                  ("mode", "Mode", ["Reversion to POC (re-entry into value area)", "Breakout of value area"])] + _AUTO),
    "Accumulation-Manipulation-Distribution (AMD)": (st_amd, [("n", "Accumulation range (bars)", 20), ("tight", "Max range width (× ATR)", 6.0)] + _AUTO),
    "Range Breakout": (st_rb, [("n", "Range length (bars)", 20), ("tight", "Max range width (× ATR, 0 = any)", 6.0), ("slf", "SL position in range (0 = far side, 0.5 = middle)", 0.5)] + _AUTO),
    "Range Breakout + RSI": (st_rb_rsi, [("n", "Range length (bars)", 20), ("tight", "Max range width (× ATR, 0 = any)", 6.0), ("slf", "SL position in range", 0.5),
                                          ("rsi", "RSI above (longs) / below 100−x (shorts)", 55.0)] + _AUTO),
    "Range Breakout + EMA": (st_rb_ema, [("n", "Range length (bars)", 20), ("tight", "Max range width (× ATR, 0 = any)", 6.0), ("slf", "SL position in range", 0.5),
                                          ("ema", "EMA length", 50)] + _AUTO),
    "Range Breakout + Fibonacci Retest": (st_rb_fib, [("n", "Range length (bars)", 20), ("tight", "Max range width (× ATR, 0 = any)", 6.0), ("slf", "SL position in range", 0.5),
                                                       ("wait", "Max bars to wait for the pull-back", 10), ("flo", "Fib zone start", 0.382), ("fhi", "Fib zone end", 0.618)] + _AUTO),
    "Range Breakout + FVG": (st_rb_fvg, [("n", "Range length (bars)", 20), ("tight", "Max range width (× ATR, 0 = any)", 6.0), ("slf", "SL position in range", 0.5)] + _AUTO),
}
# ----------------------------------------------------------------------------
# Footprint / order-flow strategy: delta, stacked imbalances, previous-day volume profile (HVN / LVN), delta flip at an LVN
# NOTE: free data sources (Yahoo / Dhan history) have no tick data, so bid / ask volume per price is ESTIMATED from each candle's OHLCV:
# the candle is walked O→L→H→C (up candle) or O→H→L→C (down candle), the volume of each leg is spread over the price levels it crosses, and
# up-legs count as buying (ask lifted), down-legs as selling (bid hit). Treat it as an approximation of real footprint data.
# ----------------------------------------------------------------------------
FP_NAME = "Footprint LVN Delta Flip"
FP_FLIP_MODES = ["N × average |delta|", "Absolute delta", "Either (absolute OR N×)", "Both (absolute AND N×)"]
FP_MEASURES = ["Flip candle's delta", "Swing in delta (this − previous candle)"]
FP_TRIG = ["Price crosses flip candle high / low (enter at that level)", "Candle closes beyond flip candle high / low (enter next open)"]
FP_DIR = ["Either side the flip candle is broken", "Only in the direction of the flip candle's delta"]
FP_SLB = ["Flip candle", "Previous candle (before the flip candle)", "Wider of the two"]
FP_SCHEMA = [
    ("flip_mode", "Delta flip size by", FP_FLIP_MODES), ("nx", "N × average |delta|", 2.0), ("dabs", "Absolute delta (volume units)", 20000.0),
    ("avg_len", "Average |delta| over N candles", 20), ("measure", "Flip size measured as", FP_MEASURES),
    ("bins", "Volume-profile price bins", 60), ("sess", "Profile session start (IST)", ["09:15", "09:30", "10:00", "00:00"]),
    ("hvn_pct", "HVN: node volume ≥ % of POC", 60.0), ("lvn_pct", "LVN: node volume ≤ % of POC", 45.0),
    ("tol", "Price 'near' LVN: distance (× ATR)", 0.25), ("wait", "Look for the flip within N candles of the LVN touch", 1),
    ("valid", "Entry valid for N candles after the flip candle", 5), ("trig", "Entry trigger", FP_TRIG), ("dirrule", "Direction", FP_DIR),
    ("buf", "Entry buffer beyond the flip candle (points)", 0.0), ("imb", "Imbalance ratio (ask vs bid one level below)", 3.0),
    ("minfrac", "Min volume at a level (fraction of candle volume)", 0.02), ("stack", "Stacked imbalance: consecutive levels", 3),
    ("need_stack", "Require a stacked imbalance in the trade direction on the flip candle", False), ("step", "Footprint price step (0 = auto)", 0.0),
    ("slbase", "Stop-loss basis", FP_SLB), ("slbuf", "SL buffer (× ATR)", 0.1),
    ("auto", "Use the footprint candle SL (off = sidebar / tab SL)", True), ("rr_on", "Target = reward : risk of that SL (off = sidebar / tab target)", True),
    ("rr", "Reward : risk", 2.0),
]


def fp_nice(x):
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    return float(min((1, 2, 2.5, 5, 10), key=lambda m_: abs(m_ * e - x)) * e)


def fp_vol(X):
    """Volume array; indices have none on Yahoo -> proxy = candle range scaled to ~100k for an average candle."""
    v = np.nan_to_num(X.v.copy(), nan=0.0)
    if v.sum() <= 0:
        rg = X.h - X.l
        m = float(np.mean(rg[rg > 0])) if (rg > 0).any() else 1.0
        return rg / m * 100000.0, True
    return v, False


def fp_cells(X, step):
    cache = X.__dict__.setdefault("_fp", {})
    key = ("cells", round(float(step), 10))
    if key in cache:
        return cache[key]
    vol, proxy = fp_vol(X)
    n = X.n
    kL = np.floor(X.l / step + 1e-9).astype(np.int64)
    kH = np.maximum(np.floor(X.h / step - 1e-9).astype(np.int64), kL)
    buys, sells = [None] * n, [None] * n
    btot, stot = np.zeros(n), np.zeros(n)
    for i in range(n):
        v = float(vol[i])
        nl = int(kH[i] - kL[i] + 1)
        o, h, l, c = X.o[i], X.h[i], X.l[i], X.c[i]
        if v <= 0 or not np.isfinite(v):
            buys[i], sells[i] = np.zeros(nl), np.zeros(nl)
            continue
        if h - l <= 0 or nl > 800:
            frac = 0.5 if h - l <= 0 else float(np.clip((c - l) / (h - l), 0, 1))
            b = np.zeros(max(nl, 1)); s = np.zeros(max(nl, 1))
            b[:] = v * frac / len(b); s[:] = v * (1 - frac) / len(s)
            buys[i], sells[i] = b, s
            btot[i], stot[i] = b.sum(), s.sum()
            continue
        pts = (o, l, h, c) if c >= o else (o, h, l, c)
        ln = np.array([abs(pts[1] - pts[0]), abs(pts[2] - pts[1]), abs(pts[3] - pts[2])])
        w = ln / ln.sum() if ln.sum() > 0 else np.full(3, 1 / 3)
        lo_e = (kL[i] + np.arange(nl)) * step
        hi_e = lo_e + step
        b, s = np.zeros(nl), np.zeros(nl)
        for q in range(3):
            a_, b_ = min(pts[q], pts[q + 1]), max(pts[q], pts[q + 1])
            if b_ - a_ <= 0:
                continue
            ov = np.clip(np.minimum(hi_e, b_) - np.maximum(lo_e, a_), 0, None) / (b_ - a_)
            if pts[q + 1] > pts[q]:
                b += v * w[q] * ov
            else:
                s += v * w[q] * ov
        buys[i], sells[i] = b, s
        btot[i], stot[i] = b.sum(), s.sum()
    out = dict(kL=kL, kH=kH, step=float(step), buys=buys, sells=sells, btot=btot, stot=stot, delta=btot - stot, vol=vol, proxy=proxy)
    cache[key] = out
    return out


def fp_imbalances(cells, ratio, minfrac, stack):
    n = len(cells["buys"])
    step, kL = cells["step"], cells["kL"]
    nb, ns = np.zeros(n, np.int16), np.zeros(n, np.int16)
    stacks, pts = [[] for _ in range(n)], [([], []) for _ in range(n)]
    for i in range(n):
        b, s = cells["buys"][i], cells["sells"][i]
        nl = len(b)
        if nl < 2:
            continue
        minv = minfrac * cells["vol"][i]
        ask, bid = np.zeros(nl, bool), np.zeros(nl, bool)
        ask[1:] = (b[1:] >= ratio * np.maximum(s[:-1], 1e-9)) & (b[1:] >= minv)
        bid[:-1] = (s[:-1] >= ratio * np.maximum(b[1:], 1e-9)) & (s[:-1] >= minv)
        pts[i] = (list((kL[i] + np.flatnonzero(ask) + 0.5) * step), list((kL[i] + np.flatnonzero(bid) + 0.5) * step))
        for flag, side in ((ask, "buy"), (bid, "sell")):
            j = 0
            while j < nl:
                if flag[j]:
                    k = j
                    while k + 1 < nl and flag[k + 1]:
                        k += 1
                    if k - j + 1 >= stack:
                        stacks[i].append((side, (kL[i] + j) * step, (kL[i] + k + 1) * step))
                        if side == "buy":
                            nb[i] += 1
                        else:
                            ns[i] += 1
                    j = k + 1
                else:
                    j += 1
    return dict(nbuy=nb, nsell=ns, stacks=stacks, pts=pts)


def fp_profiles(X, bins, hvn_pct, lvn_pct, sess="09:15", va=70.0):
    """One profile per trading day: fixed range = previous trading day <sess> → this day <sess> (no look-ahead)."""
    cache = X.__dict__.setdefault("_fp", {})
    key = ("prof", int(bins), float(hvn_pct), float(lvn_pct), sess)
    if key in cache:
        return cache[key]
    vol, _ = fp_vol(X)
    out = {}
    if X.n < 3 or TF_MIN.get(X.tf, 1) >= 1440:
        cache[key] = out
        return out
    tz = X.t.tz
    days = list(dict.fromkeys(X.dates))
    hh, mm = (int(x) for x in sess.split(":"))

    def at(d):
        t = pd.Timestamp(d)
        return t.tz_localize(tz) + pd.Timedelta(hours=hh, minutes=mm) if tz is not None else t + pd.Timedelta(hours=hh, minutes=mm)
    for di in range(1, len(days)):
        t0, t1 = at(days[di - 1]), at(days[di])
        m = (X.t >= t0) & (X.t < t1)
        if m.sum() < 3:
            continue
        lo_, hi_ = float(X.l[m].min()), float(X.h[m].max())
        if hi_ <= lo_:
            continue
        edges = np.linspace(lo_, hi_, int(bins) + 1)
        L_, H_, V_ = X.l[m], X.h[m], vol[m]
        rg = np.maximum(H_ - L_, 1e-12)
        ov = np.clip(np.minimum(H_[:, None], edges[None, 1:]) - np.maximum(L_[:, None], edges[None, :-1]), 0, None) / rg[:, None]
        prof = (ov * V_[:, None]).sum(0)
        if prof.sum() <= 0:
            continue
        mid = (edges[:-1] + edges[1:]) / 2
        sm = np.convolve(np.pad(prof, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        poc_i = int(np.argmax(prof))
        pmax = float(sm.max())
        hv, lv = [], []
        for j in range(1, len(sm) - 1):
            if sm[j] >= sm[j - 1] and sm[j] > sm[j + 1] and sm[j] >= hvn_pct / 100 * pmax:
                hv.append(float(mid[j]))
            if sm[j] <= sm[j - 1] and sm[j] < sm[j + 1] and sm[j] <= lvn_pct / 100 * pmax:
                lv.append(float(mid[j]))
        order, tot, acc, lo_i, hi_i = prof.sum(), prof[poc_i], poc_i, poc_i, poc_i
        while tot < va / 100 * order and (lo_i > 0 or hi_i < len(prof) - 1):
            up = prof[hi_i + 1] if hi_i + 1 < len(prof) else -1
            dn = prof[lo_i - 1] if lo_i - 1 >= 0 else -1
            if up >= dn:
                hi_i += 1
                tot += prof[hi_i]
            else:
                lo_i -= 1
                tot += prof[lo_i]
        out[days[di]] = dict(edges=edges, prof=prof, mid=mid, poc=float(mid[poc_i]), vah=float(edges[hi_i + 1]), val=float(edges[lo_i]), hvn=hv, lvn=lv,
                             t0=t0, t1=t1)
    cache[key] = out
    return out


def fp_prepare(X, p):
    """Everything the strategy / chart needs for one parameter set. Memoised on X (cells by step, profiles by their parameters)."""
    n = X.n
    atr = X.atr(14)
    if p.get("step", 0) and p["step"] > 0:
        step = float(p["step"])
    else:
        rg = X.h - X.l
        step = fp_nice(float(np.nanmedian(rg[rg > 0])) / 6 if (rg > 0).any() else 1.0)
    cells = fp_cells(X, step)
    imb = fp_imbalances(cells, float(p["imb"]), float(p["minfrac"]), int(p["stack"]))
    prof = fp_profiles(X, int(p["bins"]), float(p["hvn_pct"]), float(p["lvn_pct"]), p["sess"])
    d = cells["delta"]
    ad = np.abs(d)
    avg = pd.Series(ad).rolling(int(p["avg_len"]), min_periods=3).mean().shift(1).to_numpy()
    prevd = np.r_[np.nan, d[:-1]]
    size = np.abs(d) if p["measure"] == FP_MEASURES[0] else np.abs(d - prevd)
    with np.errstate(invalid="ignore"):
        ok_nx = size >= p["nx"] * avg
        ok_abs = size >= p["dabs"]
    mode = p["flip_mode"]
    ok = ok_nx if mode == FP_FLIP_MODES[0] else ok_abs if mode == FP_FLIP_MODES[1] else (ok_nx | ok_abs) if mode == FP_FLIP_MODES[2] else (ok_nx & ok_abs)
    flip = (np.sign(d) * np.sign(prevd) < 0) & ok
    # near an LVN of that day's profile
    near, near_lvl = np.zeros(n, bool), np.full(n, np.nan)
    for i in range(n):
        pr = prof.get(X.dates[i])
        if not pr or not pr["lvn"]:
            continue
        tol = p["tol"] * atr[i] if np.isfinite(atr[i]) else X.c[i] * 0.001
        lv = np.asarray(pr["lvn"])
        hit = (lv - tol <= X.h[i]) & (lv + tol >= X.l[i])
        if hit.any():
            near[i] = True
            cand = lv[hit]
            near_lvl[i] = cand[np.argmin(np.abs(cand - (X.h[i] + X.l[i]) / 2))]
    sig, px, sl = np.zeros(n, np.int8), np.full(n, np.nan), np.full(n, np.nan)
    ev = []
    i, wait, valid = 1, int(p["wait"]), int(p["valid"])
    touch = p["trig"] == FP_TRIG[0]
    buf = float(p["buf"])
    while i < n - 1:
        if not near[i]:
            i += 1
            continue
        F = next((i + w for w in range(1, wait + 1) if i + w < n and flip[i + w]), None)
        if F is None:
            i += 1
            continue
        sg = 1 if d[F] > 0 else -1
        HF, LF = X.h[F], X.l[F]
        found = None
        for k in range(F + 1, min(n, F + 1 + valid)):
            either = p["dirrule"] == FP_DIR[0]
            al, as_ = either or sg > 0, either or sg < 0
            if p["need_stack"]:
                al = al and imb["nbuy"][F] > 0
                as_ = as_ and imb["nsell"][F] > 0
            if touch:
                lh, sh_ = (X.h[k] >= HF + buf) and al, (X.l[k] <= LF - buf) and as_
            else:
                lh, sh_ = (X.c[k] > HF + buf) and al, (X.c[k] < LF - buf) and as_
            if lh and sh_:
                lh, sh_ = sg > 0, sg < 0
            if lh or sh_:
                side = 1 if lh else -1
                ep = (max(X.o[k], HF + buf) if side == 1 else min(X.o[k], LF - buf)) if touch else X.c[k]
                found = (k, side, ep)
                break
        if found is None:
            i = F
            continue
        k, side, ep = found
        a = atr[F] if np.isfinite(atr[F]) else 0.0
        pv = max(F - 1, 0)
        if side == 1:
            base = LF if p["slbase"] == FP_SLB[0] else X.l[pv] if p["slbase"] == FP_SLB[1] else min(LF, X.l[pv])
            s_ = base - p["slbuf"] * a
        else:
            base = HF if p["slbase"] == FP_SLB[0] else X.h[pv] if p["slbase"] == FP_SLB[1] else max(HF, X.h[pv])
            s_ = base + p["slbuf"] * a
        if side * (ep - s_) <= 0:
            s_ = np.nan
        sig[k] = side
        if touch:
            px[k] = ep
        sl[k] = s_
        ev.append(dict(near=i, flip=F, entry=k, side=side, lvn=float(near_lvl[i]), flip_delta=float(d[F]), hi=float(HF), lo=float(LF), px=float(ep), sl=float(s_),
                       touch=bool(touch)))
        i = k + 1
    # state of the latest candles (for the live view)
    status = "Waiting - price is not near an LVN"
    last = n - 1
    if near[last]:
        status = f"Price is near LVN {near_lvl[last]:g} - waiting for a delta flip candle"
    elif last >= 1 and near[last - 1] and not flip[last]:
        status = f"Near an LVN one candle ago - no delta flip yet"
    for e in ev[-1:]:
        if e["entry"] >= n - 1 - valid:
            status = f"Last setup: {'LONG' if e['side'] == 1 else 'SHORT'} triggered at {e['px']:g}"
    pocs = np.full(n, np.nan)
    for i in range(n):
        pr = prof.get(X.dates[i])
        if pr:
            pocs[i] = pr["poc"]
    return dict(step=step, cells=cells, imb=imb, prof=prof, delta=d, flip=flip, near=near, near_lvl=near_lvl, sig=sig, px=px, sl=sl, events=ev,
                status=status, poc=pocs, proxy=cells["proxy"])


def st_footprint(X, p):
    fp = fp_prepare(X, p)
    info = {"POC (previous day profile)": (fp["poc"], 1), "_sl": (fp["sl"], 0), "_px": (fp["px"], 0)}
    return fp["sig"], info, {"Delta": fp["delta"]}


STRATS[FP_NAME] = (st_footprint, FP_SCHEMA)


ACT = ["Buy", "Sell", "None"]
STRADDLE = "Straddle / Strangle (CE + PE)"
VIX_NAME = "VIX Range (Rule of 16)"
VIX_EMODES = ["Either: % of range OR points (whichever is reached first)", "% of range only", "Points only", "Both: % of range AND points"]
VIX_XMODES = ["Near the range end (minus buffer)", "Before the nearest round number"]
VIX_AUTO_PTS = {"^NSEI": 120.0, "^BSESN": 375.0}              # default absolute trigger (points) for Nifty / Sensex; others use VIX_AUTO_PCT of the reference
VIX_AUTO_PCT = 0.47
AVG_SL_MODES = ["Fixed points", "Fixed percentage", "Trailing SL (points behind the peak)", "Trailing SL stepwise (jumps)", "Trailing SL smooth after activation"]
AVG_TG_MODES = ["Fixed points", "Fixed percentage", "Trailing target (display only)"]
IMMEDIATE = {
    "Simple Buy": [("repeat", "Re-enter after exit (live)", False)],
    "Simple Sell": [("repeat", "Re-enter after exit (live)", False)],
    "Price Threshold": [("above_act", "When price ≥ above-level", ["Buy", "Sell", "None"]), ("above_px", "Above price", 0.0),
                        ("below_act", "When price ≤ below-level", ["Sell", "Buy", "None"]), ("below_px", "Below price", 0.0)],
    "Price % Threshold": [("ref", "Reference", ["Previous close", "Session open", "Custom price"]), ("ref_px", "Custom reference", 0.0),
                          ("up_pct", "Up %", 1.0), ("up_act", "On up move", ["Buy", "Sell", "None"]),
                          ("dn_pct", "Down %", 1.0), ("dn_act", "On down move", ["Sell", "Buy", "None"])],
    VIX_NAME: [("ref", "Reference price (centre of the range)", ["Previous close", "Session open", "Custom price"]), ("ref_px", "Custom reference price", 0.0),
               ("ivsrc", "Volatility (VIX) source", ["Auto: India VIX previous close of each day", "Manual value"]),
               ("vix", "Manual VIX % (also the fallback when the auto data is missing)", 16.0),
               ("div", "Rule-of-16 divisor: daily range % = VIX ÷ this", 16.0), ("rmult", "Range multiple (1 = ±1 range)", 1.0),
               ("emode", "Enter when the move in favour is", VIX_EMODES), ("epct", "Minimum move in favour (% of the range)", 60.0),
               ("epts", "Minimum move in favour (points; 0 = auto: Nifty 120, Sensex 375, others 0.47% of the reference)", 0.0),
               ("up_act", "On up move", ["Buy", "Sell", "None"]), ("dn_act", "On down move", ["Sell", "Buy", "None"]),
               ("tgt_on", "Exit with the VIX target (ignores the Target dropdown; the SL still comes from the SL dropdown. If price is already past that level, the Target dropdown is used for that trade)", True),
               ("xmode", "VIX target", VIX_XMODES), ("xbuf", "Buffer before the level (points)", 20.0), ("rstep", "Round number step (points)", 100.0)],
    STRADDLE: [("kind", "Mode", ["Straddle (ATM CE + ATM PE)", "Strangle (OTM CE + OTM PE)"]),
               ("otm", "Strangle: strikes OTM on each side", 2), ("repeat", "Re-enter after both legs exit", False),
               ("cycle", "Expiry cycle", ["Weekly", "Monthly"]),
               ("exp_next", "Use the NEXT expiry instead of the current one", False),
               ("iv", "IV % for the premium model (0 = auto, from realised volatility)", 0.0),
               ("rate", "Risk-free rate % (premium model)", 6.5)],
}
STRAT_NAMES = list(IMMEDIATE.keys()) + list(STRATS.keys()) + ["Hybrid"]
_ACT = {"Buy": 1, "Sell": -1, "None": 0}


@st.cache_data(ttl=900, show_spinner=False)
def vix_daily_closes():
    """India VIX daily closes {date: close}, or {} when Yahoo has nothing (the strategy then uses the manual VIX value)."""
    df, _ = _yf_history(R16_VIX, "1d", period="10y")
    if df is None or "Close" not in df:
        return {}
    c = df["Close"].dropna()
    idx = c.index.tz_convert(IST) if getattr(c.index, "tz", None) is not None else c.index
    return {t.date(): float(v) for t, v in zip(idx, c)}


def vix_for_bars(X, p):
    """VIX (%) per bar = the previous trading day's India VIX close (what the Rule of 16 uses), or the manual value."""
    man = float(p.get("vix", 16.0))
    if str(p.get("ivsrc", "")).startswith("Manual"):
        return np.full(X.n, man)
    h = vix_daily_closes()
    if not h:
        X.warn.append("India VIX history could not be fetched - the manual VIX value is used for the VIX strategy")
        return np.full(X.n, man)
    ds = sorted(h)
    arr = np.array([h[d] for d in ds])
    keys = np.array(ds, dtype="datetime64[D]")
    pos = np.searchsorted(keys, np.array(X.dates, dtype="datetime64[D]"), side="left") - 1      # last VIX date strictly before the bar's day
    return np.where(pos >= 0, arr[np.clip(pos, 0, len(arr) - 1)], man)


def vix_plan(X, p):
    """Per bar: reference, range (points), trigger distance, up / down trigger levels.  Memoised per parameter set."""
    def f():
        n = X.n
        if p["ref"] == "Previous close":
            ref = pd.Series(X.c).groupby(X.dates).last().shift(1).reindex(X.dates).to_numpy()
        elif p["ref"] == "Session open":
            ref = pd.Series(X.o).groupby(X.dates).first().reindex(X.dates).to_numpy()
        else:
            ref = np.full(n, p["ref_px"] if p["ref_px"] > 0 else np.nan)
        vix = vix_for_bars(X, p)
        rng = ref * (vix / max(float(p["div"]), 1e-9) / 100.0) * float(p["rmult"])
        pts = float(p["epts"])
        sym = str(getattr(X, "sym", "") or "")
        auto = np.full(n, VIX_AUTO_PTS.get(sym, np.nan))
        auto = np.where(np.isnan(auto), np.round(ref * VIX_AUTO_PCT / 100.0 / 5.0) * 5.0, auto)
        a_pts = np.full(n, pts) if pts > 0 else auto
        pc = rng * float(p["epct"]) / 100.0
        m = p["emode"]
        trig = np.minimum(pc, a_pts) if m.startswith("Either") else pc if m.startswith("%") else a_pts if m.startswith("Points") else np.maximum(pc, a_pts)
        return dict(ref=ref, vix=vix, rng=rng, trig=trig, up=ref + trig, dn=ref - trig)
    return X._memo(("vix", tuple(sorted((k, str(v)) for k, v in p.items()))), f)


def vix_target_fn(X, p):
    """-> f(side, entry, i) giving the VIX target price for a trade opened at bar i (None when it is not usable)."""
    pl = vix_plan(X, p)
    buf, step = float(p["xbuf"]), max(float(p["rstep"]), 1e-9)

    def f(side, entry, i):
        if not np.isfinite(pl["ref"][i]) or not np.isfinite(pl["rng"][i]):
            return None
        if p["xmode"].startswith("Near"):
            t = pl["ref"][i] + side * pl["rng"][i] - side * buf
        else:
            t = (math.floor(entry / step) + 1) * step if side == 1 else (math.ceil(entry / step) - 1) * step
            if side * (t - side * buf - entry) <= 0:                      # too close to the round number: use the next one
                t += side * step
            t = t - side * buf
        return float(t) if side * (t - entry) > 0 else None
    return f


def thr_levels(X, name, p):
    """Immediate-strategy trigger levels: (up_level, up_side, dn_level, dn_side) as arrays (NaN = inactive)."""
    n = X.n
    nan = np.full(n, np.nan)
    if name == "Price Threshold":
        up = np.full(n, p["above_px"] if p["above_px"] > 0 else np.nan)
        dn = np.full(n, p["below_px"] if p["below_px"] > 0 else np.nan)
        return up, _ACT[p["above_act"]], dn, _ACT[p["below_act"]]
    if name == "Price % Threshold":
        if p["ref"] == "Previous close":
            ref = pd.Series(X.c).groupby(X.dates).last().shift(1).reindex(X.dates).to_numpy()
        elif p["ref"] == "Session open":
            ref = pd.Series(X.o).groupby(X.dates).first().reindex(X.dates).to_numpy()
        else:
            ref = np.full(n, p["ref_px"] if p["ref_px"] > 0 else np.nan)
        return ref * (1 + p["up_pct"] / 100), _ACT[p["up_act"]], ref * (1 - p["dn_pct"] / 100), _ACT[p["dn_act"]]
    if name == VIX_NAME:
        pl = vix_plan(X, p)
        return pl["up"], _ACT[p["up_act"]], pl["dn"], _ACT[p["dn_act"]]
    return nan, 0, nan, 0


def immediate_signals(X, name, p, start):
    n = X.n
    sig, px = np.zeros(n, np.int8), np.full(n, np.nan)
    if name == STRADDLE:            # entered by straddle_backtest / the live engine, not by a signal array
        return sig, px
    if name in ("Simple Buy", "Simple Sell"):
        sig[start] = 1 if name == "Simple Buy" else -1
        px[start] = X.o[start]
        return sig, px
    up, us, dn, ds = thr_levels(X, name, p)
    with np.errstate(invalid="ignore"):
        if us:
            c = (X.h >= up)
            c[:start] = False
            ev = first(c)
            sig[ev], px[ev] = us, np.where(X.o >= up, X.o, up)[ev]
        if ds:
            c = (X.l <= dn)
            c[:start] = False
            ev = first(c) & (sig == 0)
            sig[ev], px[ev] = ds, np.where(X.o <= dn, X.o, dn)[ev]
    return sig, px


# ----------------------------------------------------------------------------
# Entry filters (all optional, off by default)
# ----------------------------------------------------------------------------
def apply_filters(X, sig, info, F):
    n, c = X.n, X.c
    lo, sh = np.ones(n, bool), np.ones(n, bool)

    def both(m):
        nonlocal lo, sh
        lo, sh = lo & m, sh & m

    def dirs(l_, s_):
        nonlocal lo, sh
        lo, sh = lo & l_, sh & s_

    if F["adx"]["on"]:
        a = X.adx(F["adx"]["len"], F["adx"]["len"])[2]
        both((a >= F["adx"]["min"]) & (a <= F["adx"]["max"]))
    swh, swhp, swl, swlp = X.sw()
    bos_up, bos_dn = xup(c, prv(swh)), xdn(c, prv(swl))
    if F["bos"]["on"]:
        dirs(recent(bos_up, F["bos"]["win"]), recent(bos_dn, F["bos"]["win"]))
    if F["choch"]["on"]:
        cu = bos_up & (prv(swh) < prv(swhp))
        cd = bos_dn & (prv(swl) > prv(swlp))
        dirs(recent(cu, F["choch"]["win"]), recent(cd, F["choch"]["win"]))
    if F["vol"]["on"]:
        if np.nansum(X.v) == 0:
            X.warn.append("Volume filter ignored (no volume data)")
        else:
            both(X.v >= F["vol"]["nx"] * X.sma(F["vol"]["len"], "v"))
    for key, nm in (("oi", "Absolute OI"), ("doi", "Change in OI")):
        if F[key]["on"]:
            if X.oi is None:
                X.warn.append(f"{nm} filter ignored (OI data only comes from Dhan for F&O instruments)")
            else:
                d = X.oi if key == "oi" else np.abs(X.oi - prv(X.oi))
                if F[key]["mode"] == "Nx average":
                    d = d / pd.Series(d).rolling(20, min_periods=1).mean().to_numpy()
                both(d >= F[key]["val"])
    if F["regime"]["on"]:
        a = X.adx(14, 14)[2]
        trending = a >= F["regime"]["thr"]
        both(recent(first(trending), F["regime"]["win"]))
    if F["st"]["on"]:
        tr = X.st(F["st"]["factor"], F["st"]["len"])[1]
        dirs(tr == 1, tr == -1)
    if F["vwap"]["on"]:
        v = X.vwap()
        dirs(c > v, c < v)
    if F["macd"]["on"]:
        m, sg, hist = X.macd()
        dirs((m > sg) & (hist > 0), (m < sg) & (hist < 0))
    if F["bb"]["on"]:
        b, u, d = X.bb(F["bb"]["len"], F["bb"]["mult"])
        dirs((c > b) & (c < u), (c < b) & (c > d))
    if F["rsi"]["on"]:
        r = X.rsi(F["rsi"]["len"])
        dirs((r >= F["rsi"]["lmin"]) & (r <= F["rsi"]["lmax"]), (r >= F["rsi"]["smin"]) & (r <= F["rsi"]["smax"]))
    if F["fvg"]["on"]:
        bf, sf = np.zeros(n, bool), np.zeros(n, bool)
        bf[2:], sf[2:] = X.l[2:] > X.h[:-2], X.h[2:] < X.l[:-2]
        dirs(recent(bf, F["fvg"]["win"]), recent(sf, F["fvg"]["win"]))
    if F["liq"]["on"]:
        sl_ = (X.l < prv(swl)) & (c > prv(swl))
        sh_ = (X.h > prv(swh)) & (c < prv(swh))
        dirs(recent(sl_, F["liq"]["win"]), recent(sh_, F["liq"]["win"]))
    if F["demand"]["on"]:
        mn = pd.Series(X.l).rolling(F["demand"]["win"], min_periods=1).min().to_numpy()
        lo &= (c > swl) & (mn >= swl)
    if F["supply"]["on"]:
        mx = pd.Series(X.h).rolling(F["supply"]["win"], min_periods=1).max().to_numpy()
        sh &= (c < swh) & (mx <= swh)
    xt = F["xtype"]
    body = np.abs(c - X.o)
    if xt["mode"] == "ATR based candle":
        both(body >= xt["atr_mult"] * X.atr(14))
    elif xt["mode"] == "Candle with custom size":
        both(body >= xt["pts"])
    if F["angle"]["on"]:
        if "_fast" in info:
            f, s_ = info["_fast"][0], info["_slow"][0]
            with np.errstate(divide="ignore", invalid="ignore"):
                ang = np.abs(np.degrees(np.arctan(((f - prv(f)) - (s_ - prv(s_))) / X.atr(14))))
            both((ang >= F["angle"]["min"]) & (ang <= F["angle"]["max"]))
        else:
            X.warn.append("Crossover-angle filter needs a two-line crossover strategy - ignored")
    for key, arr in (("ema20", X.ema(20)), ("sma20", X.sma(20)), ("ema63", X.ema(63)),
                     ("sma50d", X.daily_sma(50)), ("sma100d", X.daily_sma(100)), ("sma200d", X.daily_sma(200))):
        if F["ma"][key]:
            if np.isnan(arr[-1]) if n else True:
                X.warn.append(f"{key} filter ignored (not enough history on this timeframe)")
                continue
            dirs(c > arr, c < arr)
    out = sig.copy()
    out[(out == 1) & ~lo] = 0
    out[(out == -1) & ~sh] = 0
    return out


def build_signals(X, cfg, start):
    """-> sig, info, gap, px_override"""
    name, P = cfg["strategy"], cfg["sp"]
    px = None
    info, gap = {}, {}
    X.strat_sl, X.strat_rr, X.strat_tgt = None, None, None
    X.sym = cfg.get("sym", "")
    if name in IMMEDIATE:
        sig, px = immediate_signals(X, name, P[name], start)
        if name == VIX_NAME and P[name].get("tgt_on") and not cfg.get("flip"):
            X.strat_tgt = vix_target_fn(X, P[name])
    elif name == "Hybrid":
        sel = cfg["hy"]["sel"] or []
        if not sel:
            return np.zeros(X.n, np.int8), {}, {}, None
        votes = []
        for nm in sel:
            s, i_, g_ = STRATS[nm][0](X, P[nm])
            votes.append(hold(s, cfg["hy"]["win"]))
            if not info:
                info = {k: v for k, v in i_.items()}
            gap.update({f"{nm}: {k}": v for k, v in g_.items()})
        V = np.array(votes)
        L, Sh, m = (V == 1).sum(0), (V == -1).sum(0), len(sel)
        mode = cfg["hy"]["mode"]
        if mode == "All selected agree":
            lg, sg = L == m, Sh == m
        elif mode == "Majority agree":
            lg, sg = (L > m / 2) & (Sh == 0), (Sh > m / 2) & (L == 0)
        elif mode == "At least N agree":
            lg, sg = (L >= cfg["hy"]["n"]) & (Sh == 0), (Sh >= cfg["hy"]["n"]) & (L == 0)
        else:
            lg, sg = (L >= 1) & (Sh == 0), (Sh >= 1) & (L == 0)
        sig = S(X.n, first(lg), first(sg))
    else:
        sig, info, gap = STRATS[name][0](X, P[name])
        if "_sl" in info and P[name].get("auto"):
            X.strat_sl, X.strat_rr = np.asarray(info["_sl"][0], float), float(P[name].get("rr", 2.0))
        if name == FP_NAME:
            if P[name].get("auto") and not P[name].get("rr_on", True):
                X.strat_rr = None                       # target comes from the sidebar / tab target settings instead of a fixed reward : risk
            pxa = np.asarray(info["_px"][0], float) if "_px" in info else None
            px = pxa if pxa is not None and np.isfinite(pxa).any() else None
    sig = apply_filters(X, sig, info, cfg["flt"])
    if cfg["flip"]:
        sig = -sig
    if not cfg["allow_short"]:
        sig = np.where(sig < 0, 0, sig).astype(np.int8)
    if name not in IMMEDIATE:
        sig[:start] = 0
    return sig.astype(np.int8), info, gap, px


# ----------------------------------------------------------------------------
# SL / Target engine (shared by backtest [bar mode] and live [tick mode])
# ----------------------------------------------------------------------------
SL_MODES = ["Custom points", "Fixed percentage", "Trailing SL (points)", "Current candle low/high",
            "Previous candle low/high", "Trailing current candle low/high", "Trailing previous candle low/high",
            "Trailing current swing low/high", "Trailing previous swing low/high", "ATR based SL",
            "Risk reward (SL = points)", "Strategy based exit (opposite signal)", "Reverse EMA crossover",
            "Step trail (n / l / k)", "Trailing profit stepwise (₹)", "Activated SL (after n points in favour)",
            "Chandelier exit (ATR trail from extreme)", "Supertrend trailing SL", "Parabolic SAR trailing SL",
            "Breakeven + R-multiple ladder", "EMA trailing SL", "Structure SL (pivot ± ATR buffer)", "ATR SL + time stop",
            "Custom money SL (₹ loss on the position)", "Trailing money SL (₹ behind best price)"]
TG_MODES = ["Custom points", "Fixed percentage", "Trailing target (display only)", "Current candle low/high",
            "Previous candle low/high", "Trailing current candle low/high", "Trailing previous candle low/high",
            "Trailing current swing low/high", "Trailing previous swing low/high", "ATR based target",
            "Risk reward", "Strategy based exit (opposite signal)", "Reverse EMA crossover",
            "Structure target (next pivot level)", "Fibonacci extension target", "Pivot point target (prev-day R1/S1)",
            "Previous day high/low target", "Adaptive ATR target (ADX scaled)", "Bollinger opposite-band target",
            "Profit give-back (peak retrace %)", "Trailing profit target stepwise (₹, display only)", "No target",
            "Custom money target (₹ profit on the position)", "Trailing money target (₹ ahead of best price, display only)"]
MONEY_SL_C, MONEY_SL_T = SL_MODES[-2], SL_MODES[-1]
MONEY_TG_C, MONEY_TG_T = TG_MODES[-2], TG_MODES[-1]
MONEY_SL, MONEY_TG = {MONEY_SL_C, MONEY_SL_T}, {MONEY_TG_C, MONEY_TG_T}
ACT_SL = "Activated SL (after n points in favour)"
ASL_KINDS = ["Custom SL (fixed distance)", "Stepwise SL", "Trailing SL"]
TP_SL, TP_TG = "Trailing profit stepwise (₹)", "Trailing profit target stepwise (₹, display only)"
EXIT_MODES = ("Strategy based exit (opposite signal)", "Reverse EMA crossover")
POINT_SL_MODES = {"Custom points", "Trailing SL (points)", "Risk reward (SL = points)", TP_SL, ACT_SL}
POINT_TG_MODES = {"Custom points", "Trailing target (display only)"}
SL_ATR_MODES = {"ATR based SL", "Breakeven + R-multiple ladder", "ATR SL + time stop", "Supertrend trailing SL",
                "Parabolic SAR trailing SL", "EMA trailing SL", "Structure SL (pivot ± ATR buffer)",
                "Chandelier exit (ATR trail from extreme)"}
TG_ATR_MODES = {"ATR based target", "Adaptive ATR target (ADX scaled)", "Profit give-back (peak retrace %)",
                "Structure target (next pivot level)", "Pivot point target (prev-day R1/S1)",
                "Previous day high/low target", "Bollinger opposite-band target"}


def needs_swing(m):
    ml = m.lower()
    return "swing" in ml or "structure" in ml or "fibonacci" in ml


def _atr_at(cfg, X, i):
    a = X.atr(cfg["atr_len"])[i] if 0 <= i < X.n else np.nan
    return float(a) if np.isfinite(a) and a > 0 else None


def _psar(X, af, mx):
    return X._memo(("psar", af, mx), lambda: st_psar(X, {"af": af, "maxaf": mx})[1]["PSAR"][0])


def _pivots_prev(X):
    """Classic pivot levels from the previous day (previous bar on daily+ charts), aligned to every bar."""
    def f():
        if TF_MIN.get(X.tf, 1) >= 1440:
            H, L_, C = prv(X.h), prv(X.l), prv(X.c)
        else:
            g = pd.DataFrame({"h": X.h, "l": X.l, "c": X.c, "d": X.dates})
            agg = g.groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last")).shift(1)
            H, L_, C = (agg[k].reindex(X.dates).to_numpy() for k in ("h", "l", "c"))
        P = (H + L_ + C) / 3
        return {"P": P, "R1": 2 * P - L_, "S1": 2 * P - H, "R2": P + (H - L_), "S2": P - (H - L_), "PDH": H, "PDL": L_}
    return X._memo("pivprev", f)


def ref_level(mode, side, X, i):
    m = mode.lower()
    if i < 1:
        return np.nan
    swh, swhp, swl, swlp = X.sw()
    if "current candle" in m:
        return X.l[i] if side == 1 else X.h[i]
    if "previous candle" in m:
        return X.l[i - 1] if side == 1 else X.h[i - 1]
    if "current swing" in m:
        return swl[i] if side == 1 else swh[i]
    if "previous swing" in m:
        return swlp[i] if side == 1 else swhp[i]
    return np.nan


def _is_ref(mode):
    m = mode.lower()
    return "candle" in m or "swing" in m


def money_pts(money, qty):
    """₹ on the whole position -> price points (points = ₹ ÷ quantity)."""
    return float(money) / max(float(qty or 1.0), 1e-9)


def init_sl(cfg, side, entry, X, i, qty=None):
    """-> (sl, ok).  ok=False: the chosen SL type cannot be computed and the SL-points fallback is disabled."""
    m = cfg["sl_mode"]
    if m in EXIT_MODES:
        return None, True
    a = _atr_at(cfg, X, i)
    d = None
    if m in POINT_SL_MODES:
        d = cfg["sl_pts"]
    elif m in MONEY_SL:
        d = money_pts(cfg["sl_money"], cfg["qty"] if qty is None else qty)
    elif m == "Fixed percentage":
        d = entry * cfg["sl_pct"] / 100
    elif m in ("ATR based SL", "Breakeven + R-multiple ladder", "ATR SL + time stop"):
        d = a * cfg["sl_atr_mult"] if a else None
    elif m == "Chandelier exit (ATR trail from extreme)":
        d = a * cfg["sl_ch_mult"] if a else None
    elif m == "Step trail (n / l / k)":
        d = cfg["st_n"]
    elif m in ("Supertrend trailing SL", "Parabolic SAR trailing SL", "EMA trailing SL"):
        if m == "Supertrend trailing SL":
            lvl = X.st(cfg["sl_st_factor"], cfg["sl_st_len"])[0][i]
        elif m == "Parabolic SAR trailing SL":
            lvl = _psar(X, cfg["sl_psar_af"], cfg["sl_psar_max"])[i]
        else:
            lvl = X.ema(cfg["sl_ema_len"])[i]
        if np.isfinite(lvl) and side * (entry - lvl) > 0:
            return float(lvl), True
        d = a * cfg["sl_atr_mult"] if a else None
    elif m.startswith("Structure SL"):
        swh, _, swl, _ = X.sw()
        lvl = swl[i] if side == 1 else swh[i]
        if np.isfinite(lvl) and a:
            lvl = lvl - side * cfg["sl_buf"] * a
            if side * (entry - lvl) > 0:
                return float(lvl), True
        d = a * cfg["sl_atr_mult"] if a else None
    elif _is_ref(m):
        lvl = ref_level(m, side, X, i)
        if np.isfinite(lvl) and side * (entry - lvl) > 0:
            return float(lvl), True
        d = a
    if d is None or not np.isfinite(d) or d <= 0:
        if cfg["sl_fb"]:
            d = cfg["sl_pts"]
        else:
            return None, False
    return entry - side * d, True


def init_tgt(cfg, side, entry, sl, X, i, qty=None):
    """-> (target, display_only).  Types that cannot be computed use the target-points fallback only if enabled."""
    m = cfg["tg_mode"]
    if m in EXIT_MODES or m in ("No target", "Profit give-back (peak retrace %)"):
        return None, False
    risk = abs(entry - sl) if sl is not None else (cfg["sl_pts"] if cfg["sl_fb"] else None)
    a = _atr_at(cfg, X, i)
    margin = 0.25 * (a or 0.0)
    fb = (entry + side * cfg["tg_pts"], False) if cfg["tg_fb"] else (None, False)
    if m == "Custom points":
        return entry + side * cfg["tg_pts"], False
    if m == "Fixed percentage":
        return entry * (1 + side * cfg["tg_pct"] / 100), False
    if m == "Trailing target (display only)":
        return entry + side * cfg["tg_pts"], True
    if m in MONEY_TG:                   # ₹ profit on the whole position -> points = ₹ ÷ quantity
        return entry + side * money_pts(cfg["tg_money"], cfg["qty"] if qty is None else qty), (m == MONEY_TG_T)
    if m == TP_TG:                      # first profit target = one step (in ₹ on the position quantity); it shifts, never exits
        return entry + side * cfg["tp_step"] / max(float(cfg["qty"]), 1.0), True
    if m == "ATR based target":
        return ((entry + side * a * cfg["tg_atr_mult"], False) if a else fb)
    if m == "Risk reward":
        return ((entry + side * risk * cfg["tg_rr"], False) if risk else fb)
    if m.startswith("Structure target"):
        swh, swhp, swl, swlp = X.sw()
        cand = [v for v in ((swh[i], swhp[i]) if side == 1 else (swl[i], swlp[i])) if np.isfinite(v) and side * (v - entry) > margin]
        return ((min(cand) if side == 1 else max(cand)), False) if cand else fb
    if m == "Fibonacci extension target":
        swh, _, swl, _ = X.sw()
        leg = swh[i] - swl[i]
        return ((entry + side * cfg["tg_fib"] * leg, False) if np.isfinite(leg) and leg > 0 else fb)
    if m.startswith("Pivot point target") or m.startswith("Previous day"):
        pv = _pivots_prev(X)
        if m.startswith("Pivot"):
            c_ = [pv["R1"][i], pv["R2"][i]] if side == 1 else [pv["S1"][i], pv["S2"][i]]
        else:
            c_ = [pv["PDH"][i]] if side == 1 else [pv["PDL"][i]]
        c_ = [v for v in c_ if np.isfinite(v) and side * (v - entry) > margin]
        return ((min(c_) if side == 1 else max(c_)), False) if c_ else fb
    if m == "Adaptive ATR target (ADX scaled)":
        adx = X.adx(14, 14)[2][i]
        mult = 2.0 if not np.isfinite(adx) else (1.5 if adx < 20 else 2.5 if adx < 30 else 4.0)
        return ((entry + side * mult * a, False) if a else fb)
    if m == "Bollinger opposite-band target":
        _, u, lo = X.bb(20, 2.0)
        v = u[i] if side == 1 else lo[i]
        return ((float(v), False) if np.isfinite(v) and side * (v - entry) > margin else fb)
    if _is_ref(m):   # mirror the distance between entry and the reference level
        lvl = ref_level(m, side, X, i)
        dist = abs(entry - lvl) if np.isfinite(lvl) else risk
        return ((entry + side * dist, m.startswith("Trailing")) if dist else fb)
    return fb


def open_pos(cfg, side, entry, X, i_sig, t_entry, qty=None):
    """Returns None when the selected SL type cannot be computed (and the points fallback is off) -> trade skipped."""
    q = cfg["qty"] if qty is None else qty
    sl, ok = init_sl(cfg, side, entry, X, i_sig, q)
    ss = getattr(X, "strat_sl", None)
    own = ss is not None and i_sig < len(ss) and np.isfinite(ss[i_sig]) and (entry - ss[i_sig]) * side > 0
    if own:                                    # strategy-defined SL with an automatic 1:R target
        sl, ok = float(ss[i_sig]), True
    if not ok:
        return None
    if cfg.get("prem_native") and sl is not None and sl <= 0.05 and side == 1:     # option premium can't go below zero: SL wider than the premium
        sl = 0.05
    tg, disp = init_tgt(cfg, side, entry, sl, X, i_sig, q)
    if own and X.strat_rr is not None:
        tg, disp = entry + side * float(X.strat_rr) * abs(entry - sl), False
    stg = getattr(X, "strat_tgt", None)
    if stg is not None:                        # strategy-defined target (VIX range end / round number): replaces the Target dropdown
        v = stg(int(side), float(entry), min(i_sig, X.n - 1))
        if v is not None:
            tg, disp = v, False
    i = i_sig
    a = _atr_at(cfg, X, i)
    R = abs(entry - sl) if sl is not None else (a or cfg["sl_pts"])
    gb = (cfg["gb_act"] * a, cfg["gb_pct"]) if (cfg["tg_mode"] == "Profit give-back (peak retrace %)" and a) else None
    return {"side": int(side), "entry": float(entry), "sl": sl, "tgt": tg, "init_sl": sl, "init_tgt": tg,
            "tgt_disp": disp, "hi": float(entry), "lo": float(entry), "t_entry": t_entry,
            "qty": q, "qty0": q, "adds": [], "sc_fav": 0, "sc_adv": 0, "R": float(R), "atr": a, "gb": gb, "bars": 0,
            "sig_ohlc": (float(X.o[i]), float(X.h[i]), float(X.l[i]), float(X.c[i])), "last_bar": None}


def pos_legs(p):
    return [(p["entry"], p.get("qty0", p["qty"]))] + list(p.get("adds", []))


def pos_pnl(p, price):
    legs = pos_legs(p)
    q = sum(x[1] for x in legs)
    g = sum(p["side"] * (price - px) * qq for px, qq in legs)
    return g, (g / q if q else 0.0)


def _sl_lab(p, sl):
    m = p.get("man")
    if m and m.get("sl") == sl:
        return "Manual SL hit"
    return "Trailing SL hit" if sl != p["init_sl"] else "SL hit"


def pos_avg(p):
    legs = pos_legs(p)
    q = sum(x[1] for x in legs)
    return sum(x[0] * x[1] for x in legs) / q if q else float(p["entry"])


def apply_manual(p):
    """Levels the user set by hand (drag / buttons / order panel) stay where they were put: the automatic trailing logic must not move them."""
    m = p.get("man")
    if m:
        if "sl" in m:
            p["sl"] = m["sl"]
        if "tgt" in m:
            p["tgt"], p["tgt_disp"] = m["tgt"], bool(m.get("tgt_disp"))


def apply_trail(p):
    """Dynamic trail set from the live panel: SL follows the best price at a fixed distance (never loosens);
    the target (display only, never exits) follows the best price at a fixed distance."""
    tr = p.get("trail")
    if not tr:
        return
    s = p["side"]
    ext = p["hi"] if s == 1 else p["lo"]
    if tr.get("sl"):
        cand = ext - s * float(tr["sl"])
        if p["sl"] is None or s * (cand - p["sl"]) > 0:
            p["sl"] = float(cand)
            p["man"] = dict(p.get("man") or {}, sl=p["sl"])
    if tr.get("tgt"):
        p["tgt"], p["tgt_disp"] = float(ext + s * float(tr["tgt"])), True
        p["man"] = dict(p.get("man") or {}, tgt=p["tgt"], tgt_disp=True)


def check_exit(p, hi, lo, o=None):
    s, sl, tg = p["side"], p["sl"], p["tgt"]
    if s == 1:
        if sl is not None and lo <= sl:
            return (sl if (o is None or o > sl) else o), _sl_lab(p, sl)
        if tg is not None and not p["tgt_disp"] and hi >= tg:
            return tg, "Target hit"
    else:
        if sl is not None and hi >= sl:
            return (sl if (o is None or o < sl) else o), _sl_lab(p, sl)
        if tg is not None and not p["tgt_disp"] and lo <= tg:
            return tg, "Target hit"
    gb = p.get("gb")
    if gb and tg is None:       # profit give-back: peak is taken from PREVIOUS bars/ticks (conservative)
        peak = p["hi"] if s == 1 else p["lo"]
        gain = s * (peak - p["entry"])
        if gain >= gb[0]:
            lvl = peak - s * gain * gb[1] / 100
            if (s == 1 and lo <= lvl) or (s == -1 and hi >= lvl):
                px = lvl if o is None else (min(lvl, o) if s == 1 else max(lvl, o))
                return px, "Profit give-back"
    return None


def _raise(p, cand):
    s = p["side"]
    if cand is None or np.isnan(cand):
        return
    if p["sl"] is None or (s == 1 and cand > p["sl"]) or (s == -1 and cand < p["sl"]):
        p["sl"] = float(cand)


def profit_trails(p, ext, cfg):
    """Rupee-profit stepwise trail on one position (profit = side × (price − avg entry) × qty at the BEST price so far).
    With step S and m = floor(best profit / S):  SL = (m−1)·S  once m ≥ 1,  target = (m+1)·S  (display only - it shifts, never exits).
    Optional (straddle): once best profit ≥ n, switch to a normal trailing SL (l points behind the best price) and a
    normal trailing target (k points ahead of the best price, display only)."""
    s = p["side"]
    legs = pos_legs(p)
    q = float(sum(x[1] for x in legs)) or 1.0
    avg = sum(x[0] * x[1] for x in legs) / q
    step = float(cfg["tp_step"])
    if step <= 0:
        return
    best = s * (ext - avg) * q
    use_sl, use_tg = cfg["sl_mode"] == TP_SL, cfg["tg_mode"] == TP_TG
    if cfg.get("tp_conv") and best >= float(cfg["tp_n"]):
        p["tp_conv"] = True
    if p.get("tp_conv"):
        if use_sl:
            _raise(p, ext - s * float(cfg["tp_l"]))
        if use_tg:
            new = ext + s * float(cfg["tp_k"])
            if p["tgt"] is None or s * (new - p["tgt"]) > 0:
                p["tgt"], p["tgt_disp"] = new, True
        return
    m = int(max(best, 0.0) // step)
    if use_sl and m >= 1:
        _raise(p, avg + s * (m - 1) * step / q)
    if use_tg:
        p["tgt"], p["tgt_disp"] = avg + s * (m + 1) * step / q, True


def price_trails(p, hi, lo, cfg):
    s = p["side"]
    p["hi"], p["lo"] = max(p["hi"], hi), min(p["lo"], lo)
    ext = p["hi"] if s == 1 else p["lo"]
    m = cfg["sl_mode"]
    if m == "Trailing SL (points)":
        _raise(p, ext - s * cfg["sl_pts"])
    elif m == "Step trail (n / l / k)":
        n_, l_, k_ = cfg["st_n"], cfg["st_l"], cfg["st_k"]
        fav = s * (ext - p["entry"])
        if fav >= n_:
            _raise(p, p["entry"] + s * (l_ + (fav - n_)))
        elif fav >= k_:
            _raise(p, p["entry"] + s * l_)
    elif m == "Chandelier exit (ATR trail from extreme)":
        if p.get("atr"):
            _raise(p, ext - s * cfg["sl_ch_mult"] * p["atr"])
    elif m == "Breakeven + R-multiple ladder":
        R, fav = p["R"], s * (ext - p["entry"])
        if R > 0:
            if fav >= 2 * R:
                _raise(p, ext - s * R)          # lock profit: trail one R behind the extreme
            elif fav >= R:
                _raise(p, p["entry"])           # break-even after +1R
    if cfg["tg_mode"] == "Trailing target (display only)":
        p["tgt"] = ext + s * cfg["tg_pts"]
    if m == MONEY_SL_T or cfg["tg_mode"] == MONEY_TG_T:
        q_ = float(sum(x[1] for x in pos_legs(p))) or 1.0          # current total quantity (includes scale-in adds)
        if m == MONEY_SL_T:
            _raise(p, ext - s * money_pts(cfg["sl_money"], q_))
        if cfg["tg_mode"] == MONEY_TG_T:
            p["tgt"], p["tgt_disp"] = ext + s * money_pts(cfg["tg_money"], q_), True
    if m == TP_SL or cfg["tg_mode"] == TP_TG:
        profit_trails(p, ext, cfg)
    if m == ACT_SL:
        # Initial SL = SL points. Once price has moved asl_n points in favour the chosen SL becomes active (and only ever tightens):
        #   Custom SL    -> activation price - asl_pts
        #   Stepwise SL  -> for every asl_step points beyond activation the SL rises one step: activation + steps*asl_step - asl_step_sl
        #   Trailing SL  -> asl_pts behind the best price
        if not p.get("asl_px") and s * (ext - p["entry"]) >= cfg["asl_n"]:
            p["asl_px"] = p["entry"] + s * cfg["asl_n"]
        if p.get("asl_px"):
            ap, kind = p["asl_px"], cfg["asl_kind"]
            if kind.startswith("Trailing"):
                _raise(p, ext - s * cfg["asl_pts"])
            elif kind.startswith("Custom"):
                _raise(p, ap - s * cfg["asl_pts"])
            elif cfg["asl_step"] > 0:
                steps = int(max(0.0, s * (ext - ap)) // cfg["asl_step"])
                _raise(p, ap + s * steps * cfg["asl_step"] - s * cfg["asl_step_sl"])
    A = cfg.get("act")
    if A and A["on"]:
        if not p.get("act_px") and s * (ext - p["entry"]) >= A["pts"]:
            p["act_px"] = p["entry"] + s * A["pts"]            # activation level (entry ± activation points)
            if A["tg_mode"].startswith("Custom target"):
                p["tgt"], p["tgt_disp"] = p["act_px"] + s * A["tg_pts"], False
            elif A["tg_mode"].startswith("Trailing target"):
                p["tgt"], p["tgt_disp"] = ext + s * A["tg_pts"], True   # shifts with price, never hits
        if p.get("act_px"):
            m_, ap = A["sl_mode"], p["act_px"]
            if m_.startswith("Trailing SL"):
                _raise(p, ext - s * A["sl_pts"])
            elif m_.startswith("Custom SL"):
                _raise(p, ap - s * A["sl_pts"])
            elif m_.startswith("Stepwise") and A["step"] > 0:
                steps = int(max(0.0, s * (ext - ap)) // A["step"])
                _raise(p, ap + s * steps * A["step"] - s * A["step_sl"])
            if A["tg_mode"].startswith("Trailing target"):
                new = ext + s * A["tg_pts"]
                if p["tgt"] is None or s * (new - p["tgt"]) > 0:
                    p["tgt"] = new


def bar_trails(p, X, k, cfg):
    """Called once per CLOSED candle k."""
    s, c = p["side"], X.c[k]
    m = cfg["sl_mode"]
    p["bars"] = p.get("bars", 0) + 1
    a = _atr_at(cfg, X, k)
    if a:
        p["atr"] = a
    if m.startswith("Trailing") and _is_ref(m):
        lvl = ref_level(m, s, X, k)
        if not np.isnan(lvl) and s * (c - lvl) > 0:
            _raise(p, lvl)
    elif m in ("Supertrend trailing SL", "Parabolic SAR trailing SL", "EMA trailing SL"):
        if m == "Supertrend trailing SL":
            v = X.st(cfg["sl_st_factor"], cfg["sl_st_len"])[0][k]
        elif m == "Parabolic SAR trailing SL":
            v = _psar(X, cfg["sl_psar_af"], cfg["sl_psar_max"])[k]
        else:
            v = X.ema(cfg["sl_ema_len"])[k]
        if np.isfinite(v) and s * (c - v) > 0:
            _raise(p, v)
    tm = cfg["tg_mode"]
    if tm.startswith("Trailing") and _is_ref(tm) and p["sl"] is not None:
        p["tgt"] = c + s * abs(c - p["sl"])


def signal_exit(p, X, k, cfg, sig):
    s = p["side"]
    if EXIT_MODES[0] in (cfg["sl_mode"], cfg["tg_mode"]) and sig[k] == -s:
        return "Strategy exit (opposite signal)"
    if EXIT_MODES[1] in (cfg["sl_mode"], cfg["tg_mode"]):
        f, sl_ = X.ma(cfg["xma"], cfg["xfast"]), X.ma(cfg["xma"], cfg["xslow"])
        if (s == 1 and xdn(f, sl_)[k]) or (s == -1 and xup(f, sl_)[k]):
            return "Reverse EMA crossover"
    if cfg["sl_mode"] == "ATR SL + time stop" and p.get("bars", 0) >= cfg["sl_time_n"] and s * (X.c[k] - p["entry"]) <= 0:
        return "Time stop"
    return None


def scale_adds(p, cfg, hi, lo, o=None, fill=None):
    """Quantity scaling: every k points (measured from the FIRST entry) add n×l (or n×l×step) up to m steps."""
    sc = cfg["scale"]
    if not sc["on"] or sc["m"] <= 0 or sc["k"] <= 0:
        return []
    s, e0, k_, m_ = p["side"], p["entry"], float(sc["k"]), int(sc["m"])
    inc = str(sc["prog"]).startswith("Increasing")

    def qty(step):
        q = sc["n"] * sc["l"] * (step if inc else 1)
        return int(round(q))

    favx = s * ((hi if s == 1 else lo) - e0)
    advx = s * (e0 - (lo if s == 1 else hi))
    out = []
    if sc["dir"] in ("In favour", "Both"):
        while p["sc_fav"] < m_ and favx >= (p["sc_fav"] + 1) * k_:
            st_ = p["sc_fav"] + 1
            t = e0 + s * st_ * k_
            px = fill if fill is not None else ((max(t, o) if s == 1 else min(t, o)) if o is not None else t)
            q = qty(st_)
            p["sc_fav"] = st_
            if q > 0:
                out.append((px, q))
            if fill is not None:
                break
    if sc["dir"] in ("Against", "Both"):
        while p["sc_adv"] < m_ and advx >= (p["sc_adv"] + 1) * k_:
            st_ = p["sc_adv"] + 1
            t = e0 - s * st_ * k_
            px = fill if fill is not None else ((min(t, o) if s == 1 else max(t, o)) if o is not None else t)
            q = qty(st_)
            p["sc_adv"] = st_
            if q > 0:
                out.append((px, q))
            if fill is not None:
                break
    return out


def apply_adds(p, adds):
    for px, q in adds:
        p["adds"].append((float(px), int(q)))
        p["qty"] += int(q)


def dur_cfg(cfg):
    """(on, min_seconds, max_seconds) of the trade-duration rule; max is never below min."""
    d = (cfg or {}).get("dur") or {}
    if not d.get("on"):
        return False, 0.0, float("inf")
    lo = max(float(d.get("min", 0)), 0.0)
    return True, lo, max(float(d.get("max", 300)), lo)


def session_rule(cfg, tf, sym=None):
    """True when positions must be squared off at the session close (Indian cash / F&O hours, intraday candles) -
    i.e. unless 'Continue yesterday's trade' is ticked."""
    sym = sym or (cfg or {}).get("sym") or ""
    return (not (cfg or {}).get("carry")) and not (cfg or {}).get("prem_native") and TF_MIN.get(tf, 1440) < 1440 and is_indian(sym)


def mkt_seconds(t0, t1, sym=None):
    """In-market seconds between two timestamps: for Indian symbols the hours outside 09:15-15:30 and weekends are not counted
    (a trade carried overnight keeps the clock where it stopped); for other symbols it is the plain difference."""
    a, b = pd.Timestamp(t0), pd.Timestamp(t1)
    a = a.tz_localize(IST) if a.tzinfo is None else a.tz_convert(IST)
    b = b.tz_localize(IST) if b.tzinfo is None else b.tz_convert(IST)
    if b <= a:
        return 0.0
    if not (sym and is_indian(sym)):
        return float((b - a).total_seconds())
    tot, d = 0.0, a.normalize()
    while d <= b:
        if d.weekday() < 5:
            lo, hi = d + pd.Timedelta(hours=9, minutes=15), d + pd.Timedelta(hours=15, minutes=30)
            tot += max((min(hi, b) - max(lo, a)).total_seconds(), 0.0)
        d += pd.Timedelta(days=1)
    return tot


def simulate(X, sig, start, cfg, px=None, kxs=None):
    """Bar-level backtest.  Signal on candle N -> entry at N+1 open; SL checked before target (conservative).
    Optional duration rule (cfg["dur"]): no exit before `min` in-market seconds, forced exit once `max` seconds have elapsed.
    Optional session rule: unless cfg["carry"], open positions are squared off at the last candle of the Indian trading day."""
    n, o, h, l, c, T = X.n, X.o, X.h, X.l, X.c, X.t
    trades = []
    don, dmin, dmax = dur_cfg(cfg)
    sec = TF_MIN.get(X.tf, 1) * 60.0
    dl = None
    if session_rule(cfg, X.tf):
        try:
            dd = pd.DatetimeIndex(T).tz_convert(IST).normalize().asi8
            dl = np.r_[dd[1:] != dd[:-1], True]
        except Exception:
            dl = None
    j = start
    while j < n:
        s = sig[j]
        if s == 0:
            j += 1
            continue
        if px is not None and not np.isnan(px[j]):
            eb, ep, chk = j, px[j], j
        else:
            if j + 1 >= n:
                break
            eb, ep, chk = j + 1, o[j + 1], j + 1
        pos = open_pos(cfg, int(s), ep, X, j, T[eb])
        if pos is None:                      # SL could not be computed and the points fallback is off
            j += 1
            continue
        pending, res, k, via_open = None, None, chk, False
        while k < n:
            if pending:
                res, via_open = (o[k], pending, k), True
                break
            held = (k - eb + 1) * sec           # in-market seconds at the end of this candle
            hold = don and held <= dmin         # inside the minimum holding time: no exit yet
            r = None if hold else check_exit(pos, h[k], l[k], o[k])
            if r:
                res = (r[0], r[1], k)
                break
            apply_adds(pos, scale_adds(pos, cfg, h[k], l[k], o[k]))
            price_trails(pos, h[k], l[k], cfg)
            bar_trails(pos, X, k, cfg)
            if don and held >= dmax:
                res = (c[k], "Max duration exit", k)
                break
            if dl is not None and dl[k]:
                res = (c[k], "Session close square-off", k)
                break
            if not hold:
                pending = signal_exit(pos, X, k, cfg, sig)
            k += 1
        if res is None:
            res = (c[n - 1], pending or "End of data", n - 1)
        xp, why, kx = res
        nb = (kx - eb) if via_open else (kx - eb + 1)       # exits at a candle open have not used that candle
        trades.append(make_record(cfg, pos, xp, T[kx], why, eb_time=T[eb], dur=max(nb, 1) * sec,
                                  ext=None if via_open else (float(h[kx]), float(l[kx]))))
        if kxs is not None:
            kxs.append(int(kx))
        j = kx - 1 if why.startswith(("Strategy exit", "Reverse EMA")) and kx > chk else kx
        j = max(j, eb) if px is None else kx + 1     # immediate entries: never re-test the exit bar
        if why == "End of data":
            break
    return trades


# ----------------------------------------------------------------------------
# Costs (editable constants - verify against current SEBI/exchange circulars)
# ----------------------------------------------------------------------------
RATES = {
    "intraday": dict(stt_sell=0.00025, stt_buy=0.0, txn=0.0000297, stamp=0.00003),
    "delivery": dict(stt_sell=0.001, stt_buy=0.001, txn=0.0000297, stamp=0.00015),
    "options": dict(stt_sell=0.001, stt_buy=0.0, txn=0.0003503, stamp=0.00003),
    "futures": dict(stt_sell=0.0002, stt_buy=0.0, txn=0.0000183, stamp=0.00002),
}
SEG_COST = {"Stocks intraday": "intraday", "Stocks delivery": "delivery", "Index options": "options",
            "Stocks options": "options", "Index futures": "futures", "Stocks futures": "futures"}
SEBI_FEE, GST = 0.000001, 0.18


def charges(cfg, side, entry, exit_, qty):
    key = SEG_COST.get(cfg["segment"])
    if not cfg["costs_on"] or key is None:
        return 0.0
    if key == "options" and cfg.get("prem_native"):          # entry / exit are already option premiums (straddle legs)
        buy, sell = entry * qty, exit_ * qty
    elif key == "options":
        p0 = cfg["opt_prem"]
        p1 = max(p0 + (exit_ - entry) * side * cfg["opt_delta"], 0.05)
        buy, sell = p0 * qty, p1 * qty
    elif side == 1:
        buy, sell = entry * qty, exit_ * qty
    else:
        sell, buy = entry * qty, exit_ * qty
    r = RATES[key]
    stt = r["stt_sell"] * sell + r["stt_buy"] * buy
    txn = r["txn"] * (buy + sell)
    sebi = SEBI_FEE * (buy + sell)
    stamp = r["stamp"] * buy

    def brk(v):
        if key == "delivery":
            return cfg["brk_delivery"]
        return min(cfg["brk_flat"], 0.0003 * v) if v > 0 else 0.0
    brokerage = brk(buy) + brk(sell)
    gst = GST * (brokerage + txn + sebi)
    return brokerage + stt + txn + sebi + stamp + gst


def fmt_ts(ts):
    if ts is None:
        return ""
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


BARS_PER_YEAR = {"1d": 252.0, "3d": 84.0, "1wk": 52.0, "1mon": 12.0}


def st_strikes(sym, spot, P):
    """(CE strike, PE strike): ATM for a straddle, ± n steps for a strangle."""
    step = float(strike_step(sym, spot))
    atm = round(spot / step) * step
    k = int(P["otm"]) if str(P["kind"]).startswith("Strangle") else 0
    return atm + k * step, atm - k * step


def st_expiry_dt(sym, ts, P):
    """Current expiry = the first expiry on or after the entry day (today counts until 15:30 on expiry day), or the next one."""
    t = pd.Timestamp(ts)
    d = t.tz_convert(IST).date() if t.tzinfo else t.date()
    e = expiry_on_or_after(d, sym, P["cycle"])
    if t.tzinfo is not None and e == d and t.tz_convert(IST).strftime("%H:%M") >= "15:30":
        e = expiry_on_or_after(d + timedelta(days=1), sym, P["cycle"])
    if P.get("exp_next"):
        e = expiry_on_or_after(e + timedelta(days=1), sym, P["cycle"])
    return pd.Timestamp(e).tz_localize(IST) + pd.Timedelta(hours=15, minutes=30)


@st.cache_data(ttl=3600, show_spinner=False)
def vix_history():
    df, _m = _yf_history("^INDIAVIX", "1d", period="5y")
    if df is None or "Close" not in df:
        return None
    c = df["Close"].dropna()
    c.index = pd.DatetimeIndex([pd.Timestamp(x).tz_localize(None).normalize() if pd.Timestamp(x).tzinfo is None else pd.Timestamp(x).tz_convert(IST).tz_localize(None).normalize() for x in c.index])
    return c[~c.index.duplicated(keep="last")]


def st_iv(X, P, upto, sym=None, ts=None):
    """IV used by the premium model: your value; else India VIX (previous session's close) for Indian indices; else annualised
    realised volatility of the last ≤400 bars (clamped 8-80 %)."""
    if float(P["iv"]) > 0:
        return float(P["iv"]) / 100.0
    if sym and index_name(sym) and is_indian(sym):
        try:
            v = vix_history()
            day = (pd.Timestamp(ts).tz_convert(IST).tz_localize(None) if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts)).normalize()
            if v is not None and (v.index < day).any():
                return float(np.clip(v[v.index < day].iloc[-1] / 100.0, 0.05, 1.0))
        except Exception:
            pass
    c = X.c[max(0, upto - 400): upto + 1]
    if len(c) < 12:
        return 0.2
    r = np.diff(np.log(c[c > 0]))
    m = TF_MIN.get(X.tf, 1440)
    per_year = 252.0 * 375.0 / m if m < 1440 else BARS_PER_YEAR.get(X.tf, 252.0)
    return float(np.clip(np.nanstd(r, ddof=1) * math.sqrt(per_year), 0.08, 0.80))


def st_prem_df(idx, o, h, l, c, K, leg, exp_dt, iv, rate, tf):
    """Premium OHLC of one option leg from the underlying's OHLC (Black-Scholes; premium is monotonic in spot, so the leg's
    high / low come from the extreme spot of each bar). Time decay uses the bar's own timestamp; expired → intrinsic value."""
    t = pd.DatetimeIndex(idx)
    yr = 365.0 * 86400.0
    T_o = np.asarray((exp_dt - t).total_seconds(), float) / yr
    T_c = T_o - TF_MIN.get(tf, 1) * 60.0 / yr
    f = (lambda S, T: bs_straddle(S, K, T, iv, rate)[0]) if leg == "CE" else (lambda S, T: bs_straddle(S, K, T, iv, rate)[1])
    po, ph, pl, pc = f(o, T_o), f(h, T_o), f(l, T_o), f(c, T_c)
    allp = np.vstack([po, ph, pl, pc])
    return pd.DataFrame({"open": po, "high": allp.max(axis=0), "low": allp.min(axis=0), "close": pc, "volume": 1.0}, index=t)


def st_leg_ctx(X, cfg, leg, K, exp_dt, iv, a=0, b=None):
    b = X.n if b is None else b
    d = st_prem_df(X.t[a:b], X.o[a:b], X.h[a:b], X.l[a:b], X.c[a:b], K, leg, exp_dt, iv, cfg["sp"][STRADDLE]["rate"] / 100.0, X.tf)
    return Ctx(d, X.tf, cfg["swing_k"])


def straddle_backtest(X, cfg, start):
    """BUY CE + BUY PE together (both LONG premium) at the open of the next candle. Premiums come from a Black-Scholes model driven by the
    underlying (strike = ATM / n steps OTM, nearest weekly or monthly expiry, IV = your value or realised volatility, time decay included).
    Each leg is managed in PREMIUM points / ₹ with the configured SL / target / trailing / activation / scaling; both legs are squared off at
    expiry. The combined P&L of a straddle is therefore the sum of its two legs."""
    P = cfg["sp"][STRADDLE]
    n, rep_ = X.n, bool(P.get("repeat"))
    cfgp = {**cfg, "prem_native": True}
    out, j = [], start
    while j < n - 1:
        eb = j + 1
        kc, kp = st_strikes(cfg["sym"], X.o[eb], P)
        exp_dt = st_expiry_dt(cfg["sym"], X.t[eb], P)
        iv = st_iv(X, P, j, cfg["sym"], X.t[eb])
        end = int(min(n, max(X.t.searchsorted(exp_dt, side="right"), eb + 2)))
        s0 = max(j - 250, 0)
        kxs, got = [], 0
        for leg, K in (("CE", kc), ("PE", kp)):
            Xp = st_leg_ctx(X, cfg, leg, K, exp_dt, iv, s0, end)
            sg = np.zeros(Xp.n, np.int8)
            sg[j - s0] = 1
            for t in simulate(Xp, sg, j - s0, cfgp, None, kxs):
                t.update({"Leg": leg, "Strike": K, "Recommendation": f"BUY {leg}", "IV %": round(iv * 100, 2),
                          "Spot at entry": round(float(X.o[eb]), 2), "Expiry": str(exp_dt.date())})
                if t["Exit Reason"] == "End of data" and end < n:
                    t["Exit Reason"] = "Expiry square-off"
                out.append(t)
                got += 1
        if not got or not rep_:
            break
        j = max(max(kxs) + s0, j + 1)
        if j >= n - 1:
            break
    out.sort(key=lambda t: (t["Entry Time (IST)"], t.get("Leg", "")))
    return out


def make_record(cfg, pos, exit_px, t_exit, why, eb_time=None, dur=None, ext=None):
    s = pos["side"]
    legs = pos_legs(pos)
    qty = sum(q for _, q in legs)
    gross = sum(s * (exit_px - p_) * q for p_, q in legs)
    avg = sum(p_ * q for p_, q in legs) / qty
    pts = gross / qty
    ch = charges(cfg, s, avg, exit_px, qty)
    so = pos["sig_ohlc"]
    hi_, lo_ = (max(pos["hi"], ext[0]), min(pos["lo"], ext[1])) if ext else (pos["hi"], pos["lo"])   # ext = the exit candle's range
    return {"Entry Time (IST)": fmt_ts(eb_time or pos["t_entry"]), "Exit Time (IST)": fmt_ts(t_exit),
            "Side": "LONG" if s == 1 else "SHORT", "Recommendation": reco(s, cfg["segment"]),
            "Entry Price": round(avg, 4), "Exit Price": round(float(exit_px), 4),
            "SL Price": None if pos["init_sl"] is None else round(pos["init_sl"], 4),
            "Target Price": None if pos["init_tgt"] is None else round(pos["init_tgt"], 4),
            "Signal Candle Open": round(so[0], 4), "Signal Candle High": round(so[1], 4),
            "Signal Candle Low": round(so[2], 4), "Signal Candle Close": round(so[3], 4),
            "Highest Price": round(pos["hi"], 4), "Lowest Price": round(pos["lo"], 4),
            "Points": round(pts, 4), "Return %": round(pts / avg * 100, 4) if avg else 0.0,
            "Net Return %": round((gross - ch) / (avg * qty) * 100, 4) if avg and qty else 0.0, "Qty": qty,
            "Adds": "; ".join(f"{p_:.2f}×{q}" for p_, q in pos.get("adds", [])),
            "PnL": round(gross, 2), "Charges": round(ch, 2),
            "Net PnL": round(gross - ch, 2), "Exit Reason": why,
            "Max Profit (pts)": round(max(s * ((hi_ if s == 1 else lo_) - pos["entry"]), 0.0) + 0.0, 4),
            "Max Loss (pts)": round(max(s * (pos["entry"] - (lo_ if s == 1 else hi_)), 0.0) + 0.0, 4),
            "Duration (s)": None if dur is None else round(float(dur), 1)}



def compute_metrics(tr: pd.DataFrame):
    keys = ["Total trades", "Winning trades", "Losing trades", "Points won", "Points lost", "Net points",
            "Accuracy %", "Sharpe ratio", "Profit factor", "Risk reward", "Max drawdown", "Total charges",
            "PnL before charges", "PnL after charges", "Expectancy",
            "Total return %", "Compounded return %", "Avg return / trade %", "Best trade %", "Worst trade %"]
    if tr is None or len(tr) == 0:
        return {k: 0 for k in keys}
    net, pts = tr["Net PnL"].to_numpy(float), tr["Points"].to_numpy(float)
    win, loss = net > 0, net <= 0
    gp, gl = net[win].sum(), -net[loss].sum()
    aw = pts[pts > 0].mean() if (pts > 0).any() else 0
    al = -pts[pts < 0].mean() if (pts < 0).any() else 0
    cum = np.cumsum(net)
    dd = float((np.maximum.accumulate(np.r_[0, cum])[1:] - cum).max()) if len(cum) else 0
    days = pd.Series(net).groupby(pd.to_datetime(tr["Exit Time (IST)"]).dt.date.to_numpy()).sum()
    sharpe = float(days.mean() / days.std(ddof=1) * math.sqrt(252)) if len(days) > 2 and days.std(ddof=1) > 0 else 0.0
    return {"Total trades": len(tr), "Winning trades": int(win.sum()), "Losing trades": int(loss.sum()),
            "Points won": round(pts[pts > 0].sum(), 2), "Points lost": round(-pts[pts < 0].sum(), 2),
            "Net points": round(pts.sum(), 2), "Accuracy %": round(100 * win.mean(), 2),
            "Sharpe ratio": round(sharpe, 2), "Profit factor": round(gp / gl, 2) if gl > 0 else (float("inf") if gp > 0 else 0),
            "Risk reward": round(aw / al, 2) if al > 0 else 0, "Max drawdown": round(dd, 2),
            "Total charges": round(float(tr["Charges"].sum()), 2), "PnL before charges": round(float(tr["PnL"].sum()), 2),
            "PnL after charges": round(float(net.sum()), 2), "Expectancy": round(float(net.mean()), 2),
            **_ret_metrics(tr)}


def _ret_metrics(tr):
    """Return metrics use 'Net Return %' = net PnL / (average entry × quantity) × 100 (return on the traded notional, after charges)."""
    if "Net Return %" not in tr:
        return {"Total return %": 0.0, "Compounded return %": 0.0, "Avg return / trade %": 0.0, "Best trade %": 0.0, "Worst trade %": 0.0}
    r = tr["Net Return %"].to_numpy(float)
    comp = float(np.prod(1 + r / 100) - 1) * 100
    return {"Total return %": round(float(r.sum()), 3), "Compounded return %": round(comp, 3),
            "Avg return / trade %": round(float(r.mean()), 4), "Best trade %": round(float(r.max()), 3), "Worst trade %": round(float(r.min()), 3)}


def returns_table(tr, freq):
    d = pd.to_datetime(tr["Exit Time (IST)"])
    key = {"Daily": d.dt.strftime("%Y-%m-%d"), "Weekly": d.dt.strftime("%G-W%V"), "Monthly": d.dt.strftime("%Y-%m"),
           "Yearly": d.dt.strftime("%Y")}[freq]
    t = tr.assign(_p=key.to_numpy())
    g = t.groupby("_p")
    out = pd.DataFrame({"Trades": g.size(), "Wins": g["Net PnL"].apply(lambda x: int((x > 0).sum())),
                        "Return %": g["Net Return %"].sum().round(4), "Points": g["Points"].sum().round(2),
                        "Net PnL": g["Net PnL"].sum().round(2)})
    out["Win %"] = (out["Wins"] / out["Trades"] * 100).round(1)
    out["Cumulative return %"] = out["Return %"].cumsum().round(4)
    out["Compounded return %"] = ((1 + out["Return %"] / 100).cumprod() - 1).mul(100).round(4)
    out.index.name = freq.replace("ly", "").replace("Dai", "Day")
    return out.reset_index()


def returns_section(tr, key, title="📈 Returns"):
    if tr is None or len(tr) == 0 or "Net Return %" not in tr:
        return
    st.markdown(f"#### {title}")
    m = compute_metrics(tr)
    c = st.columns(5)
    c[0].metric("Total return %", fmtv(m["Total return %"]))
    c[1].metric("Compounded return %", fmtv(m["Compounded return %"]))
    c[2].metric("Avg return / trade %", fmtv(m["Avg return / trade %"]))
    c[3].metric("Best trade %", fmtv(m["Best trade %"]))
    c[4].metric("Worst trade %", fmtv(m["Worst trade %"]))
    st.caption("Return % = net PnL ÷ (average entry price × quantity) × 100 - the return on the traded notional after charges "
               "(for index options this is on the underlying level, not on the option premium).")
    f = st.radio("Group returns by", ["Daily", "Weekly", "Monthly", "Yearly"], horizontal=True, key=f"{key}_rf")
    t = returns_table(tr, f)
    from plotly.subplots import make_subplots
    fg = make_subplots(specs=[[{"secondary_y": True}]])
    fg.add_trace(go.Bar(x=t.iloc[:, 0], y=t["Return %"], name="Return %",
                        marker_color=["#00c853" if v >= 0 else "#ff5252" for v in t["Return %"]]), secondary_y=False)
    fg.add_trace(go.Scatter(x=t.iloc[:, 0], y=t["Compounded return %"], name="Compounded %", line=dict(color="#4fc3f7", width=2)), secondary_y=True)
    fg.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                     xaxis=dict(type="category"))
    plot(brighten(fg), f"{key}_retfig")
    st.dataframe(t, hide_index=True, **STRETCH)
    downloads(t, f"returns_{f.lower()}", f"{key}_ret")


# ----------------------------------------------------------------------------
# Dhan: security master, option/futures resolution, data, orders
# ----------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def dhan_master():
    r = requests.get(DHAN_MASTER_URL, timeout=90)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), low_memory=False)


def _hdr(creds):
    return {"access-token": creds["token"], "client-id": creds["client_id"], "Content-Type": "application/json",
            "Accept": "application/json"}


def dhan_equity(sym):
    base = sym.upper().replace(".NS", "").replace(".BO", "")
    m = dhan_master()
    sub = m[(m["EXCH_ID"] == "NSE") & (m["INSTRUMENT"] == "EQUITY")]
    for col in ("UNDERLYING_SYMBOL", "SYMBOL_NAME", "DISPLAY_NAME"):
        if col in sub.columns:
            hit = sub[sub[col].astype(str).str.upper().str.strip() == base]
            if "SERIES" in hit.columns and (hit["SERIES"] == "EQ").any():
                hit = hit[hit["SERIES"] == "EQ"]
            if len(hit):
                r = hit.iloc[0]
                return {"secid": str(int(r["SECURITY_ID"])), "seg": "NSE_EQ", "symbol": base}
    return None


def dhan_resolve_underlying(sym):
    nm = index_name(sym)
    if nm and nm in DHAN_INDEX:
        sid, seg = DHAN_INDEX[nm]
        return sid, seg, "INDEX"
    if ticker_class(sym) == "stock":
        e = dhan_equity(sym)
        if e:
            return e["secid"], "NSE_EQ", "EQUITY"
    return None


def dhan_fetch(sym, tf, span_days, creds):
    try:
        base = BASE_TF[tf]
        if base in ("1wk", "1mo"):
            return None, "Dhan weekly/monthly not supported"
        res = dhan_resolve_underlying(sym)
        if not res:
            return None, f"Dhan cannot resolve {sym}"
        sid, seg, instr = res
        th, now = get_throttle(), datetime.now()
        frames = []
        if base == "1d":
            th.wait()
            body = {"securityId": sid, "exchangeSegment": seg, "instrument": instr, "expiryCode": 0, "oi": False,
                    "fromDate": (now - timedelta(days=int(span_days) + 900)).strftime("%Y-%m-%d"),
                    "toDate": (now + timedelta(days=1)).strftime("%Y-%m-%d")}
            r = requests.post(f"{DHAN_API}/charts/historical", json=body, headers=_hdr(creds), timeout=30)
            frames.append(r.json())
        else:
            iv = {"1m": "1", "5m": "5", "15m": "15", "60m": "60"}[base]
            total = {"1m": 7, "5m": 60, "15m": 60, "60m": 725}[base]
            end = now
            while total > 0:
                chunk = min(85, total)
                start = end - timedelta(days=chunk)
                th.wait()
                body = {"securityId": sid, "exchangeSegment": seg, "instrument": instr, "interval": iv, "oi": False,
                        "fromDate": start.strftime("%Y-%m-%d %H:%M:%S"), "toDate": end.strftime("%Y-%m-%d %H:%M:%S")}
                r = requests.post(f"{DHAN_API}/charts/intraday", json=body, headers=_hdr(creds), timeout=30)
                frames.append(r.json())
                end, total = start, total - chunk
        dfs = []
        for js in frames:
            if isinstance(js, dict) and js.get("timestamp"):
                d = pd.DataFrame({k: js[k] for k in ("open", "high", "low", "close", "volume")})
                d.index = pd.to_datetime(js["timestamp"], unit="s", utc=True)
                dfs.append(d)
        if not dfs:
            return None, f"Dhan returned no candles: {str(frames[0])[:120]}"
        return pd.concat(dfs).sort_index(), None
    except Exception as e:  # noqa
        return None, f"Dhan data error: {str(e)[:120]}"


def dhan_find_derivative(kind, name, is_index, strike=None, opt_type=None):
    """kind 'OPT'|'FUT'.  Returns dict(secid, symbol, expiry, lot, seg, strikes) for the nearest expiry."""
    m = dhan_master()
    instr = ("OPTIDX" if is_index else "OPTSTK") if kind == "OPT" else ("FUTIDX" if is_index else "FUTSTK")
    exch = "BSE" if name == "SENSEX" else "NSE"
    sub = m[(m["EXCH_ID"] == exch) & (m["INSTRUMENT"] == instr) &
            (m["UNDERLYING_SYMBOL"].astype(str).str.upper() == name.upper())].copy()
    if sub.empty:
        return None
    ecol = "SM_EXPIRY_DATE" if "SM_EXPIRY_DATE" in sub.columns else "EXPIRY_DATE"
    sub["_exp"] = pd.to_datetime(sub[ecol], errors="coerce")
    sub = sub[sub["_exp"] >= pd.Timestamp(datetime.now().date())]
    if sub.empty:
        return None
    sub = sub[sub["_exp"] == sub["_exp"].min()]
    strikes = sorted(sub["STRIKE_PRICE"].dropna().unique().tolist()) if kind == "OPT" else []
    if kind == "OPT":
        sub = sub[sub["OPTION_TYPE"] == opt_type]
        if strike is not None:
            sub = sub.iloc[(sub["STRIKE_PRICE"] - strike).abs().argsort()[:1]]
    if sub.empty:
        return None
    r = sub.iloc[0]
    return {"secid": str(int(r["SECURITY_ID"])), "symbol": str(r.get("DISPLAY_NAME", r.get("SYMBOL_NAME", ""))),
            "expiry": str(r["_exp"].date()), "lot": int(r.get("LOT_SIZE", 0) or 0),
            "seg": "BSE_FNO" if exch == "BSE" else "NSE_FNO", "strike": float(r["STRIKE_PRICE"]) if kind == "OPT" else None,
            "strikes": strikes}


def dhan_name(sym):
    return index_name(sym) or sym.upper().replace(".NS", "").replace(".BO", "")


def dhan_resolve_all(cfg, spot):
    """Resolve security IDs for the selected segment (shown to the user for manual verification)."""
    d, seg, sym = cfg["dhan"], cfg["segment"], cfg["sym"]
    name, is_idx = dhan_name(sym), ticker_class(sym) == "index"
    out = {"segment": seg}
    try:
        if seg in ("Stocks intraday", "Stocks delivery"):
            out["equity"] = dhan_equity(sym)
        elif seg in ("Index options", "Stocks options"):
            probe = dhan_find_derivative("OPT", name, is_idx, None, "CE")
            strikes = (probe or {}).get("strikes", [])
            atm = min(strikes, key=lambda x: abs(x - spot)) if strikes and spot else None
            steps = 0
            if cfg["strategy"] == STRADDLE and str(cfg["sp"][STRADDLE]["kind"]).startswith("Strangle"):
                steps = int(cfg["sp"][STRADDLE]["otm"])
            tgt = {"ce": atm, "pe": atm}
            if steps and strikes and atm is not None:
                i = strikes.index(atm)
                tgt["ce"], tgt["pe"] = strikes[min(i + steps, len(strikes) - 1)], strikes[max(i - steps, 0)]
            for t, key in (("CE", "ce"), ("PE", "pe")):
                stk = tgt[key] if (steps or d[f"{key}_mode"] == "ATM") else d[f"{key}_strike"]
                out[key] = dhan_find_derivative("OPT", name, is_idx, stk, t)
        else:
            out["future"] = dhan_find_derivative("FUT", name, is_idx)
    except Exception as e:  # noqa
        out["error"] = str(e)[:160]
    return out



def dhan_ltp(creds, seg, secid):
    try:
        r = requests.post(f"{DHAN_API}/marketfeed/ltp", json={seg: [int(secid)]}, headers=_hdr(creds), timeout=10)
        return float(r.json()["data"][seg][str(secid)]["last_price"])
    except Exception:
        return None


def dhan_place(cfg, secid, seg, txn, qty, otype, product, price=0.0):
    c = cfg["creds"]
    body = {"dhanClientId": c["client_id"], "transactionType": txn, "exchangeSegment": seg, "productType": product,
            "orderType": otype, "validity": "DAY", "securityId": str(secid), "quantity": int(qty),
            "disclosedQuantity": 0, "price": round(float(price) / 0.05) * 0.05 if otype == "LIMIT" else 0,
            "afterMarketOrder": False}
    try:
        r = requests.post(f"{DHAN_API}/orders", json=body, headers=_hdr(c), timeout=15)
        return {"ok": r.status_code < 300, "resp": r.text[:300], "req": body}
    except Exception as e:  # noqa
        return {"ok": False, "resp": str(e)[:200], "req": body}


def dhan_order_leg(cfg, side, spot, entry=True, info=None, qty=None):
    """Build + send the entry order (entry=True) or the reversing exit order using info stored on the position."""
    d, seg = cfg["dhan"], cfg["segment"]
    if info is None:
        ids = dhan_resolve_all(cfg, spot)
        if seg in ("Stocks intraday", "Stocks delivery"):
            ins = ids.get("equity")
            tgt = (ins["secid"], "NSE_EQ") if ins else None
            txn = "BUY" if side == 1 else "SELL"
            prod = "INTRADAY" if seg == "Stocks intraday" else "CNC"
        elif seg in ("Index options", "Stocks options"):
            ins = ids.get("ce" if side == 1 else "pe")
            tgt = (ins["secid"], ins["seg"]) if ins else None
            txn, prod = "BUY", d["product"]
        else:
            ins = ids.get("future")
            tgt = (ins["secid"], ins["seg"]) if ins else None
            txn, prod = ("BUY" if side == 1 else "SELL"), d["product"]
        if not tgt:
            return {"ok": False, "resp": "security id not resolved"}
        info = {"secid": tgt[0], "seg": tgt[1], "txn": txn, "product": prod}
    else:
        info = {**info, "txn": "SELL" if info["txn"] == "BUY" else "BUY"}
    otype = d["entry_type"] if entry else d["exit_type"]
    price = 0.0
    if otype == "LIMIT":
        lt = dhan_ltp(cfg["creds"], info["seg"], info["secid"])
        price = (lt or spot) + (d["limit_offset"] if info["txn"] == "BUY" else -d["limit_offset"])
    res = dhan_place(cfg, info["secid"], info["seg"], info["txn"], qty if qty else d["qty"], otype, info["product"], price)
    res["info"] = info
    return res


def dhan_add_order(cfg, info, qty, spot):
    """Extra order in the SAME direction as the entry (quantity scaling)."""
    d = cfg["dhan"]
    price = 0.0
    if d["entry_type"] == "LIMIT":
        lt = dhan_ltp(cfg["creds"], info["seg"], info["secid"])
        price = (lt or spot) + (d["limit_offset"] if info["txn"] == "BUY" else -d["limit_offset"])
    return dhan_place(cfg, info["secid"], info["seg"], info["txn"], qty, d["entry_type"], info["product"], price)



# ----------------------------------------------------------------------------
# Sound alerts (checkbox in the sidebar, OFF by default)
# ----------------------------------------------------------------------------
ALERT_SEQ = {   # (frequency Hz, start s, duration s) per alert kind
    "entry": [(660, 0.0, 0.16), (880, 0.2, 0.28)],
    "target": [(880, 0.0, 0.14), (1100, 0.18, 0.14), (1320, 0.36, 0.32)],
    "sl": [(330, 0.0, 0.3), (247, 0.36, 0.45)],
    "scan": [(784, 0.0, 0.12), (988, 0.15, 0.12), (784, 0.30, 0.12), (988, 0.45, 0.22)],
    "level": [(900, 0.0, 0.2), (900, 0.3, 0.2), (1200, 0.6, 0.25)],
}


def alert_push(kind, msg, force=False):
    """Queue a beep + toast. Does nothing unless the sidebar '🔔 Sound alerts' box is ticked (or force=True)."""
    if not (force or st.session_state.get("sb_sound")):
        return
    st.session_state.setdefault("_alerts", []).append((kind if kind in ALERT_SEQ else "level", str(msg)))


def alert_flush():
    """Play everything queued (one combined sequence) and show toasts. Call at the end of any block that can raise alerts."""
    q = st.session_state.pop("_alerts", None)
    if not q:
        return
    import json
    seq, off = [], 0.0
    for kind, _ in q[:4]:
        seq += [(f, round(t + off, 3), d) for f, t, d in ALERT_SEQ[kind]]
        off += max(t + d for _, t, d in ALERT_SEQ[kind]) + 0.25
    for kind, msg in q[:6]:
        try:
            st.toast(msg, icon={"entry": "🟢", "target": "🎯", "sl": "🛑", "scan": "🔁"}.get(kind, "🔔"))
        except Exception:
            pass
    js = ("(function(){try{var A=window.__algoAudio||(window.__algoAudio=new (window.AudioContext||window.webkitAudioContext)());"
          "if(A.state==='suspended'){A.resume();}var s=" + json.dumps(seq) + ";var t0=A.currentTime+0.05;"
          "s.forEach(function(x){var o=A.createOscillator(),g=A.createGain();o.type='sine';o.frequency.value=x[0];"
          "g.gain.setValueAtTime(0.0001,t0+x[1]);g.gain.exponentialRampToValueAtTime(0.4,t0+x[1]+0.02);"
          "g.gain.exponentialRampToValueAtTime(0.0001,t0+x[1]+x[2]);o.connect(g);g.connect(A.destination);o.start(t0+x[1]);o.stop(t0+x[1]+x[2]+0.05);});}catch(e){}})();")
    st.session_state["_alert_n"] = st.session_state.get("_alert_n", 0) + 1
    st.html(f"<span style='display:none'>alert {st.session_state['_alert_n']} {time.time()}</span><script>{js}</script>", unsafe_allow_javascript=True)


# ----------------------------------------------------------------------------
# Notifications
# ----------------------------------------------------------------------------
def notify(cfg, subject, body):
    msgs = []
    n = cfg["notif"]
    if n["email_on"]:
        try:
            m = MIMEText(f"{n['email_body']}\n\n{body}")
            m["Subject"], m["From"], m["To"] = subject, n["email_from"], n["email_to"]
            with smtplib.SMTP_SSL(n["smtp_host"], int(n["smtp_port"]), context=ssl.create_default_context(), timeout=15) as s:
                s.login(n["email_from"], n["email_pass"])
                s.sendmail(n["email_from"], [x.strip() for x in n["email_to"].split(",")], m.as_string())
            msgs.append("email sent")
        except Exception as e:  # noqa
            msgs.append(f"email failed: {str(e)[:80]}")
    if n["wa_on"]:
        try:
            text = f"{subject}\n{n['wa_body']}\n{body}"
            if n["wa_provider"] == "CallMeBot":
                requests.get("https://api.callmebot.com/whatsapp.php",
                             params={"phone": n["wa_to"], "text": text, "apikey": n["wa_key"]}, timeout=15)
            else:
                requests.post(f"https://graph.facebook.com/v19.0/{n['wa_phone_id']}/messages",
                              headers={"Authorization": f"Bearer {n['wa_key']}"},
                              json={"messaging_product": "whatsapp", "to": n["wa_to"], "type": "text",
                                    "text": {"body": text}}, timeout=15)
            msgs.append("whatsapp sent")
        except Exception as e:  # noqa
            msgs.append(f"whatsapp failed: {str(e)[:80]}")
    return msgs


# ----------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------
import copy

_V = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
STRETCH = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def w_num(label, key, default, box=st, **kw):
    isint = isinstance(default, int) and not isinstance(default, bool)
    st.session_state.setdefault(key, default)
    try:
        st.session_state[key] = int(st.session_state[key]) if isint else float(st.session_state[key])
    except Exception:
        st.session_state[key] = default
    if isint:
        kw.setdefault("step", 1)
    else:
        kw.setdefault("step", 0.1)
        for k in ("min_value", "max_value"):
            if k in kw:
                kw[k] = float(kw[k])
        kw["step"] = float(kw["step"])
    return box.number_input(label, key=key, **kw)


def w_sel(label, key, options, default=None, box=st):
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]
    return box.selectbox(label, options, key=key)


def w_chk(label, key, default=False, box=st):
    st.session_state.setdefault(key, default)
    return box.checkbox(label, key=key)


def cb_run_flag(key, val):
    st.session_state[key] = val


def run_toggle(label, key, box=st):
    """Explicit Start / Stop buttons for an auto-refresh loop (state lives in session_state[key])."""
    ss = st.session_state
    ss.setdefault(key, False)
    box.button(f"▶ Start {label}", key=key + "_go", on_click=cb_run_flag, args=(key, True), disabled=bool(ss[key]), type="primary")
    box.button(f"⏹ Stop {label}", key=key + "_stop", on_click=cb_run_flag, args=(key, False), disabled=not ss[key])
    box.caption("🟢 running" if ss[key] else "⏹ stopped")
    return bool(ss[key])


def w_txt(label, key, default="", box=st, **kw):
    st.session_state.setdefault(key, default)
    return box.text_input(label, key=key, **kw)


# ----------------------------------------------------------------------------
# Ticker pickers shared by every tab (presets, custom ticker, custom ratio, aliases, saved ratios)
# ----------------------------------------------------------------------------
def resolve_leg(t):
    t = str(t).strip()
    if not t:
        return ""
    key = _norm(t)
    user = st.session_state.get("aliases", {})
    if key in user:
        return user[key]
    if key in ALIAS_BASE:
        return ALIAS_BASE[key]
    if key in UNMAPPED_NAMES:
        st.session_state.setdefault("_unmapped", set()).add(t)
    return t.upper()


def resolve_sym(text):
    text = str(text).strip()
    if "/" in text:
        a, b = text.split("/", 1)
        a, b = resolve_leg(a), resolve_leg(b)
        return f"{a}/{b}" if a and b else ""
    if DIFF_SEP in f" {text} " and re.search(r"\s-\s", text):
        a, b = re.split(r"\s-\s", text, maxsplit=1)
        a, b = resolve_leg(a), resolve_leg(b)
        return f"{a}{DIFF_SEP}{b}" if a and b else ""
    return resolve_leg(text)


def parse_aliases(txt):
    out = {}
    for line in str(txt).splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if _norm(k) and v.strip():
                out[_norm(k)] = v.strip().upper()
    return out


def ticker_map():
    m = dict(TICK_FLAT)
    m.update(st.session_state.get("my_ratios", {}))
    return m


def _leg_state(prefix):
    lab = st.session_state.get(f"{prefix}_sel")
    if lab in TICK_FLAT:
        return TICK_FLAT[lab], lab.split(" · ", 1)[-1]
    txt = str(st.session_state.get(f"{prefix}_txt", "")).strip()
    return resolve_leg(txt), txt


def ratio_state(prefix, op="/"):
    s1, n1 = _leg_state(prefix + "_a")
    s2, n2 = _leg_state(prefix + "_b")
    if not (s1 and s2):
        return "", ""
    return (f"{s1}/{s2}", f"My ratios · {n1} / {n2}") if op == "/" else (f"{s1}{DIFF_SEP}{s2}", f"My differences · {n1} − {n2}")


def cb_save_ratio(prefix, op="/"):
    sym, lab = ratio_state(prefix, op)
    if sym:
        st.session_state.setdefault("my_ratios", {})[lab] = sym


def cb_clear_ratios():
    st.session_state["my_ratios"] = {}


def _leg_widgets(prefix, title, default_label, box):
    opts = [k for k, v in TICK_FLAT.items() if not is_pair(v)] + [CUSTOM_LABEL]
    lab = w_sel(title, f"{prefix}_sel", opts, default_label, box=box)
    if lab == CUSTOM_LABEL:
        w_txt(f"{title} - symbol or alias (e.g. usbonds)", f"{prefix}_txt", "", box=box)


def ratio_ui(prefix, op="/"):
    c1, c2 = st.columns(2)
    _leg_widgets(prefix + "_a", "Ticker 1", "Indices · NIFTY 50", c1)
    _leg_widgets(prefix + "_b", "Ticker 2", "Indices · BANK NIFTY" if op != "/" and "Indices · BANK NIFTY" in TICK_FLAT else "Forex · USDINR", c2)
    return ratio_state(prefix, op)


SB_BTN_SKIP = ("sb", "ca", "fx")      # these already have their own sidebar link / are the sidebar


def cb_use_sb_ticker(prefix, multi=False):
    """Copy the sidebar ticker into a tab's own ticker selector (same mapping as set_sidebar_ticker)."""
    ss = st.session_state
    sym = ss.get("_sb_sym")
    if not sym:
        return
    m = ticker_map()
    lab = next((k for k, v in m.items() if v == sym), None)
    if multi:
        if lab:
            ss[f"{prefix}_tk"], ss[f"{prefix}_custom"] = [lab], ""
        else:
            ss[f"{prefix}_tk"], ss[f"{prefix}_custom"] = [], sym
        return
    if lab:
        ss[f"{prefix}_tk"] = lab
    elif is_pair(sym):
        a, op_, b = split_pair(sym)
        ss[f"{prefix}_tk"] = RATIO_LABEL if op_ == "/" else DIFF_LABEL
        sub = "r" if op_ == "/" else "d"
        for leg_k, leg in (("a", a), ("b", b)):
            pre = f"{prefix}_{sub}_{leg_k}"
            l2 = next((k for k, v in TICK_FLAT.items() if v == leg and not is_pair(v)), None)
            if l2:
                ss[f"{pre}_sel"] = l2
            else:
                ss[f"{pre}_sel"], ss[f"{pre}_txt"] = CUSTOM_LABEL, leg
    else:
        ss[f"{prefix}_tk"], ss[f"{prefix}_custom"] = CUSTOM_LABEL, sym


def use_sb_button(prefix, multi=False, box=None):
    if prefix in SB_BTN_SKIP:
        return
    (box or st).button("⬅ Use sidebar ticker", on_click=cb_use_sb_ticker, args=(prefix, multi), key=f"{prefix}_use_sb",
                       help="Copy the ticker chosen in the left sidebar into this tab's selector")


def ticker_single(prefix="sb", default_label="Indices · NIFTY 50"):
    m = ticker_map()
    sel = w_sel("Ticker", f"{prefix}_tk", list(m.keys()) + [CUSTOM_LABEL, RATIO_LABEL, DIFF_LABEL], default_label)
    if sel == CUSTOM_LABEL:
        txt = w_txt("Custom ticker - symbol or alias (A/B = ratio, A - B = difference)", f"{prefix}_custom", "KAYNES.NS")
        sym = resolve_sym(txt) or "KAYNES.NS"
    elif sel == RATIO_LABEL:
        sym, lab = ratio_ui(f"{prefix}_r")
        st.button("💾 Save ratio to all ticker lists", on_click=cb_save_ratio, args=(f"{prefix}_r",), disabled=not sym,
                  key=f"{prefix}_r_save")
        sym = sym or "^NSEI/USDINR=X"
        st.caption(f"Ratio ticker: `{sym}`")
    elif sel == DIFF_LABEL:
        sym, lab = ratio_ui(f"{prefix}_d", DIFF_SEP)
        st.button("💾 Save difference to all ticker lists", on_click=cb_save_ratio, args=(f"{prefix}_d", DIFF_SEP), disabled=not sym,
                  key=f"{prefix}_d_save")
        sym = sym or f"^NSEI{DIFF_SEP}^NSEBANK"
        st.caption(f"Difference ticker (ticker 1 − ticker 2, in price points): `{sym}`")
    else:
        sym = m[sel]
    use_sb_button(prefix)
    return sym, sel


def ticker_multi(prefix, default=None, custom_default="", title="Tickers"):
    m = ticker_map()
    key = f"{prefix}_tk"
    cur = st.session_state.get(key, [d for d in (default or [])])
    st.session_state[key] = [x for x in cur if x in m]
    c1, c2 = st.columns([3, 2])
    names = c1.multiselect(title, list(m.keys()), key=key)
    with c2:
        custom = w_txt("Custom tickers (comma separated; symbol or alias; A/B = ratio, A - B = difference)", f"{prefix}_custom", custom_default)
    use_sb_button(prefix, True)
    with st.expander("➕ Build a custom ratio (ticker 1 / ticker 2)"):
        sym, lab = ratio_ui(f"{prefix}_r")
        b1, b2 = st.columns(2)
        b1.button("💾 Save ratio to all ticker lists", on_click=cb_save_ratio, args=(f"{prefix}_r",), disabled=not sym, key=f"{prefix}_r_save")
        if st.session_state.get("my_ratios"):
            b2.button("Clear saved ratios", on_click=cb_clear_ratios, key=f"{prefix}_r_clear")
        st.caption(f"Current ratio: `{sym or '-'}`. Saved ratios appear in every ticker dropdown as “My ratios · …”.")
    with st.expander("➕ Build a custom difference (ticker 1 − ticker 2)"):
        dsym, dlab = ratio_ui(f"{prefix}_d", DIFF_SEP)
        d1_, d2_ = st.columns(2)
        d1_.button("💾 Save difference to all ticker lists", on_click=cb_save_ratio, args=(f"{prefix}_d", DIFF_SEP), disabled=not dsym, key=f"{prefix}_d_save")
        st.caption(f"Current difference: `{dsym or '-'}` (price of ticker 1 minus price of ticker 2). Saved ones appear as “My differences · …”.")
    syms = [m[n] for n in names] + [resolve_sym(x) for x in custom.split(",") if x.strip()]
    return list(dict.fromkeys(s for s in syms if s))


def set_sidebar_ticker(sym):
    ss = st.session_state
    m = ticker_map()
    lab = next((k for k, v in m.items() if v == sym), None)
    if lab:
        ss["sb_tk"] = lab
    elif is_pair(sym):
        a, op_, b = split_pair(sym)
        ss["sb_tk"] = RATIO_LABEL if op_ == "/" else DIFF_LABEL
        for pre, leg in ((("sb_r_a", a), ("sb_r_b", b)) if op_ == "/" else (("sb_d_a", a), ("sb_d_b", b))):
            l2 = next((k for k, v in TICK_FLAT.items() if v == leg and not is_pair(v)), None)
            if l2:
                ss[f"{pre}_sel"] = l2
            else:
                ss[f"{pre}_sel"], ss[f"{pre}_txt"] = CUSTOM_LABEL, leg
    else:
        ss["sb_tk"], ss["sb_custom"] = CUSTOM_LABEL, sym


def apply_to_sidebar(sym, tf=None, period=None, extra=None, msg=None):
    """Callback helper: push a ticker (and optionally timeframe / period / any sidebar key) into the sidebar."""
    ss = st.session_state
    set_sidebar_ticker(sym)
    if tf in TF_PERIODS:
        ss["sb_tf"] = tf
        ss["sb_period"] = period if period in TF_PERIODS[tf] else TF_DEFAULT_PERIOD[tf]
    for k, v in (extra or {}).items():
        ss[k] = v
    ss["_applied_msg"] = msg or f"Sidebar updated: {sym}" + (f" · {tf}/{ss.get('sb_period')}" if tf in TF_PERIODS else "")


def cb_apply(sym, tf=None, period=None):
    apply_to_sidebar(sym, tf, period)


def snapshot_state():
    return {k: v for k, v in st.session_state.items() if k.startswith(("sb_", "sp_"))}


def render_params(name, schema, box=st):
    out = {}
    for item in schema:
        key, label, default = item[0], item[1], item[2]
        k = f"sp_{slug(name)}_{key}"
        if isinstance(default, list):
            out[key] = w_sel(label, k, default, default[0], box=box)
        elif isinstance(default, bool):
            out[key] = w_chk(label, k, default, box=box)
        elif isinstance(default, int):
            out[key] = w_num(label, k, default, box=box, min_value=1 if default > 0 else None)
        else:
            out[key] = w_num(label, k, float(default), box=box, step=0.05 if default < 1 else 0.5, format="%.4f")
    return out


def default_params(schema):
    return {i[0]: (i[2][0] if isinstance(i[2], list) else i[2]) for i in schema}


def render_filters():
    F = {
        "adx": {"on": False, "len": 14, "min": 20.0, "max": 60.0}, "bos": {"on": False, "win": 5},
        "choch": {"on": False, "win": 5}, "vol": {"on": False, "nx": 1.5, "len": 20},
        "oi": {"on": False, "mode": "Absolute", "val": 100000.0}, "doi": {"on": False, "mode": "Absolute", "val": 10000.0},
        "regime": {"on": False, "thr": 25.0, "win": 5}, "st": {"on": False, "factor": 3.0, "len": 10},
        "vwap": {"on": False}, "macd": {"on": False}, "bb": {"on": False, "len": 20, "mult": 2.0},
        "rsi": {"on": False, "len": 14, "lmin": 50.0, "lmax": 100.0, "smin": 0.0, "smax": 50.0},
        "fvg": {"on": False, "win": 5}, "liq": {"on": False, "win": 5}, "demand": {"on": False, "win": 5},
        "supply": {"on": False, "win": 5}, "xtype": {"mode": "Simple", "atr_mult": 1.0, "pts": 5.0},
        "angle": {"on": False, "min": 0.0, "max": 100.0},
        "ma": {"ema20": False, "sma20": False, "ema63": False, "sma50d": False, "sma100d": False, "sma200d": False},
    }
    with st.expander("🎛 Entry filters (all OFF by default)"):
        F["adx"]["on"] = w_chk("ADX", "sb_f_adx")
        if F["adx"]["on"]:
            c1, c2, c3 = st.columns(3)
            F["adx"]["len"] = w_num("Len", "sb_f_adx_len", 14, box=c1, min_value=2)
            F["adx"]["min"] = w_num("Min", "sb_f_adx_min", 20.0, box=c2, min_value=0.0)
            F["adx"]["max"] = w_num("Max", "sb_f_adx_max", 60.0, box=c3, min_value=0.0)
        for key, label in (("bos", "Break of structure (BOS)"), ("choch", "Change of character (CHoCH)"),
                           ("fvg", "Fair value gap"), ("liq", "Liquidity sweep"),
                           ("demand", "Demand zone sustain"), ("supply", "Supply zone sustain")):
            F[key]["on"] = w_chk(label, f"sb_f_{key}")
            if F[key]["on"]:
                F[key]["win"] = w_num("Look-back bars", f"sb_f_{key}_win", 5, min_value=1)
        F["vol"]["on"] = w_chk("Volume Nx average", "sb_f_vol")
        if F["vol"]["on"]:
            c1, c2 = st.columns(2)
            F["vol"]["nx"] = w_num("N ×", "sb_f_vol_nx", 1.5, box=c1, min_value=0.1)
            F["vol"]["len"] = w_num("Avg len", "sb_f_vol_len", 20, box=c2, min_value=2)
        for key, label in (("oi", "Absolute OI"), ("doi", "Change in OI")):
            F[key]["on"] = w_chk(label, f"sb_f_{key}")
            if F[key]["on"]:
                F[key]["mode"] = w_sel("Mode", f"sb_f_{key}_mode", ["Absolute", "Nx average"], "Absolute")
                F[key]["val"] = w_num("Minimum", f"sb_f_{key}_val", F[key]["val"], min_value=0.0)
        F["regime"]["on"] = w_chk("Change in regime (range → trend)", "sb_f_regime")
        if F["regime"]["on"]:
            F["regime"]["thr"] = w_num("ADX trend threshold", "sb_f_regime_thr", 25.0, min_value=1.0)
            F["regime"]["win"] = w_num("Within bars", "sb_f_regime_win", 5, min_value=1)
        F["st"]["on"] = w_chk("Supertrend", "sb_f_st")
        if F["st"]["on"]:
            c1, c2 = st.columns(2)
            F["st"]["factor"] = w_num("Factor", "sb_f_st_factor", 3.0, box=c1, min_value=0.1)
            F["st"]["len"] = w_num("ATR len", "sb_f_st_len", 10, box=c2, min_value=1)
        F["vwap"]["on"] = w_chk("VWAP (above for long / below for short)", "sb_f_vwap")
        F["macd"]["on"] = w_chk("MACD (12,26,9)", "sb_f_macd")
        F["bb"]["on"] = w_chk("Bollinger bands (side of basis)", "sb_f_bb")
        if F["bb"]["on"]:
            c1, c2 = st.columns(2)
            F["bb"]["len"] = w_num("Len", "sb_f_bb_len", 20, box=c1, min_value=2)
            F["bb"]["mult"] = w_num("Mult", "sb_f_bb_mult", 2.0, box=c2, min_value=0.1)
        F["rsi"]["on"] = w_chk("RSI range", "sb_f_rsi")
        if F["rsi"]["on"]:
            F["rsi"]["len"] = w_num("RSI len", "sb_f_rsi_len", 14, min_value=2)
            c1, c2 = st.columns(2)
            F["rsi"]["lmin"] = w_num("Long min", "sb_f_rsi_lmin", 50.0, box=c1)
            F["rsi"]["lmax"] = w_num("Long max", "sb_f_rsi_lmax", 100.0, box=c2)
            F["rsi"]["smin"] = w_num("Short min", "sb_f_rsi_smin", 0.0, box=c1)
            F["rsi"]["smax"] = w_num("Short max", "sb_f_rsi_smax", 50.0, box=c2)
        F["xtype"]["mode"] = w_sel("Crossover candle type", "sb_f_xtype", ["Simple", "ATR based candle", "Candle with custom size"], "Simple")
        if F["xtype"]["mode"] == "ATR based candle":
            F["xtype"]["atr_mult"] = w_num("Min body ≥ ATR ×", "sb_f_xtype_atr", 1.0, min_value=0.1)
        if F["xtype"]["mode"] == "Candle with custom size":
            F["xtype"]["pts"] = w_num("Min candle body (points)", "sb_f_xtype_pts", 5.0, min_value=0.0)
        F["angle"]["on"] = w_chk("Crossover angle (absolute, ATR-normalised, degrees)", "sb_f_angle")
        if F["angle"]["on"]:
            c1, c2 = st.columns(2)
            F["angle"]["min"] = w_num("Min", "sb_f_angle_min", 0.0, box=c1, min_value=0.0)
            F["angle"]["max"] = w_num("Max", "sb_f_angle_max", 100.0, box=c2, min_value=0.0)
        for key, label in (("ema20", "Price vs EMA 20"), ("sma20", "Price vs SMA 20"), ("ema63", "Price vs EMA 63"),
                           ("sma50d", "Price vs 50-day SMA"), ("sma100d", "Price vs 100-day SMA"),
                           ("sma200d", "Price vs 200-day SMA")):
            F["ma"][key] = w_chk(label, f"sb_f_{key}")
    return F


def render_sidebar():
    cfg = {}
    with st.sidebar:
        st.header("⚙️ Configuration")
        use_dhan = w_chk("Use Dhan data (unchecked = yfinance)", "sb_dhan_data", False)
        with st.expander("🔖 Ticker aliases (name = symbol)"):
            st.session_state.setdefault("sb_alias", "")
            st.text_area("One per line, e.g.  giftnifty = ^NSEI", key="sb_alias", height=90)
            st.caption("Built in: usbonds = ^TNX (US 10Y yield), us30y, us5y, nifty, banknifty, gold, silver, btc, eth, usdinr … "
                       "Use any alias or Yahoo symbol in the Custom ticker / ratio boxes on every tab.")
        st.session_state["aliases"] = parse_aliases(st.session_state["sb_alias"])
        sym, sel = ticker_single("sb")
        st.session_state["_sb_sym"] = sym
        c1, c2 = st.columns(2)
        tf = w_sel("Timeframe", "sb_tf", TF_LIST, "1m", box=c1)
        periods = TF_PERIODS[tf]
        period = w_sel("Period", "sb_period", periods, TF_DEFAULT_PERIOD[tf], box=c2)
        seg_pick = w_sel("Trade segment", "sb_seg", SEGMENTS, "Auto")
        segment = auto_segment(sym) if seg_pick == "Auto" else seg_pick
        st.caption(f"Resolved segment: **{segment}**  ·  " + ("long = BUY CE, short = BUY PE" if "options" in segment
                                                                else "long = BUY" + ("" if segment == "Stocks delivery" else ", short = SELL")))
        k = (sym, segment)
        if st.session_state.get("_qty_for") != k:
            st.session_state["sb_qty"] = default_qty(sym, segment)
            st.session_state["_qty_for"] = k
        qty = w_num("Quantity", "sb_qty", 1, min_value=1)
        flip = w_chk("Flip trades (buy for short / sell for long; CE↔PE)", "sb_flip", False)

        st.subheader("Strategy")
        strategy = w_sel("Strategy", "sb_strategy", STRAT_NAMES, "EMA/SMA Crossover")
        P = {n: default_params(s) for n, s in IMMEDIATE.items()}
        P.update({n: default_params(v[1]) for n, v in STRATS.items()})
        hy = {"sel": [], "mode": "All selected agree", "win": 3, "n": 2}
        if strategy in IMMEDIATE:
            P[strategy] = render_params(strategy, IMMEDIATE[strategy])
            if strategy in ("Simple Buy", "Simple Sell"):
                st.caption("Enters immediately on start; exits only via SL / target.")
            if strategy == STRADDLE:
                st.info("Buys a CE **and** a PE together (both LONG premium; works on any ticker). Premiums come from a Black-Scholes model driven by the "
                        "underlying (strike ATM / n steps OTM, nearest weekly or monthly expiry, IV = your value or realised volatility, time decay "
                        "included); with Dhan orders + an options segment live trading sends real CE/PE orders and uses the real option LTP. "
                        "SL / target / trailing / activation / scaling below apply to each leg in **premium points / ₹**; the straddle's P&L is the sum "
                        "of both legs. Both legs are squared off at expiry.")
                Ps_ = P[STRADDLE]
                Ps_["pnl_on"] = w_chk("Exit the straddle / strangle on combined PnL limits", "sb_st_pnl_on", False)
                Ps_.update(loss_on=True, loss_amt=1000.0, prof_on=True, prof_amt=2000.0)
                if Ps_["pnl_on"]:
                    q1, q2 = st.columns(2)
                    Ps_["loss_on"] = w_chk("Exit when combined PnL is at or below the loss (₹)", "sb_st_loss_on", True, box=q1)
                    Ps_["loss_amt"] = w_num("Loss limit ₹", "sb_st_loss_amt", 1000.0, box=q1, min_value=0.0, step=100.0, format="%.2f")
                    Ps_["prof_on"] = w_chk("Exit when combined PnL is at or above the profit (₹)", "sb_st_prof_on", True, box=q2)
                    Ps_["prof_amt"] = w_num("Profit target ₹", "sb_st_prof_amt", 2000.0, box=q2, min_value=0.0, step=100.0, format="%.2f")
                    st.caption("Combined PnL = both legs added together (gross, before charges), including any leg that already exited in this cycle. "
                               "Checked on every live tick; when hit, all open legs are squared off.")
                Ps_.update(avg_on=False, avg_sl_mode=AVG_SL_MODES[0], avg_sl_pts=10.0, avg_sl_pct=20.0, avg_step_l=10.0, avg_step_k=5.0,
                           avg_tg_mode=AVG_TG_MODES[0], avg_tg_pts=20.0, avg_tg_pct=40.0, avg_tg_trail=10.0)
                Ps_["avg_on"] = w_chk("Manage SL / target on the AVERAGE straddle price (ignores the normal SL / target settings)", "sb_st_avg_on", False)
                if Ps_["avg_on"]:
                    st.caption("Average price = quantity-weighted average of the CE and PE premiums. Its entry value is fixed when both legs are bought. "
                               "The usual per-leg SL / target / trailing / scaling settings are NOT applied; both legs exit together when the average price hits the SL or target below.")
                    Ps_["avg_sl_mode"] = w_sel("Stop-loss on average price", "sb_st_avg_slm", AVG_SL_MODES, AVG_SL_MODES[0])
                    sc_ = st.columns(3)
                    if Ps_["avg_sl_mode"] == "Fixed percentage":
                        Ps_["avg_sl_pct"] = w_num("SL % below entry average", "sb_st_avg_slp", 20.0, box=sc_[0], min_value=0.1, step=1.0, format="%.2f")
                    else:
                        Ps_["avg_sl_pts"] = w_num("SL points" + (" (initial)" if ("stepwise" in Ps_["avg_sl_mode"] or "smooth" in Ps_["avg_sl_mode"]) else ""), "sb_st_avg_sln", 10.0, box=sc_[0], min_value=0.05, step=1.0, format="%.2f")
                    if "smooth" in Ps_["avg_sl_mode"]:
                        Ps_["avg_step_l"] = w_num("Start trailing after L points of gain", "sb_st_avg_stl", 10.0, box=sc_[1], min_value=0.05, step=1.0, format="%.2f")
                        Ps_["avg_step_k"] = w_num("SL sits K points below the peak", "sb_st_avg_stk", 5.0, box=sc_[2], min_value=0.0, step=1.0, format="%.2f")
                        st.caption("Example: entry average 50, SL 10 -> 40. When the average reaches 60 (50 + L) the SL becomes 55 (60 - K); at 61 it is 56, at 62 it is 57 ... "
                                   "it follows the peak smoothly, point for point, and never moves down.")
                    elif "stepwise" in Ps_["avg_sl_mode"]:
                        Ps_["avg_step_l"] = w_num("Every L points of gain", "sb_st_avg_stl", 10.0, box=sc_[1], min_value=0.05, step=1.0, format="%.2f")
                        Ps_["avg_step_k"] = w_num("SL sits K points below that level", "sb_st_avg_stk", 5.0, box=sc_[2], min_value=0.0, step=1.0, format="%.2f")
                        st.caption("Example: entry average 50, SL 10 -> 40. When the average reaches 60 (50 + L) the SL jumps to 60 - K = 55; at 70 it jumps to 65, and so on. The SL never moves down.")
                    Ps_["avg_tg_mode"] = w_sel("Target on average price", "sb_st_avg_tgm", AVG_TG_MODES, AVG_TG_MODES[0])
                    tc_ = st.columns(2)
                    if Ps_["avg_tg_mode"] == "Fixed percentage":
                        Ps_["avg_tg_pct"] = w_num("Target % above entry average", "sb_st_avg_tgp", 40.0, box=tc_[0], min_value=0.1, step=1.0, format="%.2f")
                    elif Ps_["avg_tg_mode"] == "Fixed points":
                        Ps_["avg_tg_pts"] = w_num("Target points above entry average", "sb_st_avg_tgn", 20.0, box=tc_[0], min_value=0.05, step=1.0, format="%.2f")
                    else:
                        Ps_["avg_tg_trail"] = w_num("Target kept this many points above the peak average", "sb_st_avg_tgt", 10.0, box=tc_[0], min_value=0.05, step=1.0, format="%.2f")
                        st.caption("Trailing target is display only - it is shown on the live panel but never exits the trade.")
        elif strategy == "Hybrid":
            st.session_state.setdefault("sb_hy_sel", ["EMA/SMA Crossover", "RSI 60/40"])
            st.session_state["sb_hy_sel"] = [x for x in st.session_state["sb_hy_sel"] if x in STRATS]
            hy["sel"] = st.multiselect("Combine strategies", list(STRATS.keys()), key="sb_hy_sel")
            hy["mode"] = w_sel("Agreement rule", "sb_hy_mode", ["All selected agree", "Majority agree", "At least N agree", "Any one fires"], "All selected agree")
            hy["win"] = w_num("Agreement window (bars a signal stays valid)", "sb_hy_win", 3, min_value=1)
            if hy["mode"] == "At least N agree":
                hy["n"] = w_num("N", "sb_hy_n", 2, min_value=1)
            for nm in hy["sel"]:
                with st.expander(f"{nm} parameters"):
                    P[nm] = render_params(nm, STRATS[nm][1])
        else:
            P[strategy] = render_params(strategy, STRATS[strategy][1])

        F = render_filters()

        st.subheader("Stop-loss")
        sl_mode = w_sel("SL type", "sb_sl_mode", SL_MODES, "Custom points")
        sl_need = sl_mode in POINT_SL_MODES
        sl_fb = False if sl_need else w_chk("Use SL points as fallback (when this SL type cannot be computed)", "sb_sl_fb", False)
        sl_pts = 20.0
        if sl_need or sl_fb:
            sl_pts = w_num("SL points" + ("" if sl_need else " (fallback)"), "sb_sl_pts", 20.0, min_value=0.0001, format="%.4f")
        sl_pct, sl_atr, sl_ch, sl_stf, sl_stl, sl_paf, sl_pam, sl_ema, sl_buf, sl_time = 1.0, 1.5, 3.0, 3.0, 10, 0.02, 0.2, 21, 0.5, 20
        if sl_mode == "Fixed percentage":
            sl_pct = w_num("SL %", "sb_sl_pct", 1.0, min_value=0.01)
        if sl_mode in SL_ATR_MODES - {"Chandelier exit (ATR trail from extreme)"}:
            sl_atr = w_num("Initial SL = ATR ×", "sb_sl_atr", 1.5, min_value=0.1)
        if sl_mode == "Chandelier exit (ATR trail from extreme)":
            sl_ch = w_num("Chandelier: SL = extreme ∓ ATR ×", "sb_sl_ch", 3.0, min_value=0.1)
        if sl_mode == "Supertrend trailing SL":
            c1, c2 = st.columns(2)
            sl_stf = w_num("Factor", "sb_sl_stf", 3.0, box=c1, min_value=0.1)
            sl_stl = w_num("ATR len", "sb_sl_stl", 10, box=c2, min_value=1)
        if sl_mode == "Parabolic SAR trailing SL":
            c1, c2 = st.columns(2)
            sl_paf = w_num("Step", "sb_sl_paf", 0.02, box=c1, min_value=0.001, step=0.01, format="%.3f")
            sl_pam = w_num("Max step", "sb_sl_pam", 0.2, box=c2, min_value=0.01, step=0.05, format="%.3f")
        if sl_mode == "EMA trailing SL":
            sl_ema = w_num("EMA length", "sb_sl_ema", 21, min_value=1)
        if sl_mode.startswith("Structure SL"):
            sl_buf = w_num("Buffer beyond the swing (ATR ×)", "sb_sl_buf", 0.5, min_value=0.0)
        if sl_mode == "ATR SL + time stop":
            sl_time = w_num("Exit if not in profit after N candles", "sb_sl_time", 20, min_value=1)
        st_n, st_l, st_k = 10.0, 0.0, 5.0
        if sl_mode == "Step trail (n / l / k)":
            st.caption("Initial SL = entry−n. Once price moves +k, SL = entry+l. Beyond entry+n, SL follows 1:1.")
            c1, c2, c3 = st.columns(3)
            st_n = w_num("n", "sb_st_n", 10.0, box=c1, min_value=0.0001)
            st_l = w_num("l", "sb_st_l", 0.0, box=c2)
            st_k = w_num("k", "sb_st_k", 5.0, box=c3, min_value=0.0)
        asl_n, asl_kind, asl_pts, asl_step, asl_step_sl = 50.0, ASL_KINDS[0], 20.0, 50.0, 25.0
        if sl_mode == ACT_SL:
            st.caption("The SL points above are the initial stop. When price has moved **n points in favour** the chosen SL switches on directly "
                       "(it only ever tightens): custom = activation price − SL points; stepwise = for every *step* points beyond the activation the SL "
                       "rises by one step, kept *SL points* behind that level; trailing = SL points behind the best price.")
            c1, c2 = st.columns(2)
            asl_n = w_num("Activate after price moves n points in favour", "sb_asl_n", 50.0, box=c1, min_value=0.0001)
            asl_kind = w_sel("Then use", "sb_asl_kind", ASL_KINDS, ASL_KINDS[0], box=c2)
            c3, c4 = st.columns(2)
            if asl_kind.startswith("Stepwise"):
                asl_step = w_num("Step: every … points in favour", "sb_asl_step", 50.0, box=c3, min_value=0.0001)
                asl_step_sl = w_num("SL points behind each step", "sb_asl_stepsl", 25.0, box=c4, min_value=0.0)
            else:
                asl_pts = w_num("SL / trailing distance (points)", "sb_asl_pts", 20.0, box=c3, min_value=0.0001)
        sl_money = 1000.0
        if sl_mode in MONEY_SL:
            sl_money = w_num("SL amount (₹ on the whole position)", "sb_sl_money", 1000.0, min_value=0.01, format="%.2f")
            st.caption(f"≈ **{sl_money / max(qty, 1):,.4g} points** at quantity {qty} (points = ₹ ÷ quantity; with scale-in the SL follows the total quantity). "
                       + ("The loss is capped at this amount." if sl_mode == MONEY_SL_C else
                          "Initial SL = this ₹ below entry; it then trails this ₹ behind the best price (candle high / low in back-tests, ticks live)."))
        if sl_mode == "Breakeven + R-multiple ladder":
            st.caption("Initial SL = ATR × mult (= 1R). At +1R → break-even; from +2R the SL trails 1R behind the best price.")

        st.subheader("Target")
        tg_mode = w_sel("Target type", "sb_tg_mode", TG_MODES, "Custom points")
        tg_need = tg_mode in POINT_TG_MODES
        tg_fb = False if tg_need else w_chk("Use target points as fallback (when this target type cannot be computed)", "sb_tg_fb", False)
        tg_pts = 40.0
        if tg_need or tg_fb:
            tg_pts = w_num("Target points" + ("" if tg_need else " (fallback)"), "sb_tg_pts", 40.0, min_value=0.0001, format="%.4f")
        tg_pct, tg_atr, tg_rr, tg_fib, gb_act, gb_pct = 2.0, 3.0, 2.0, 1.272, 1.5, 40.0
        tg_money = 2000.0
        if tg_mode in MONEY_TG:
            tg_money = w_num("Target amount (₹ profit on the whole position)", "sb_tg_money", 2000.0, min_value=0.01, format="%.2f")
            st.caption(f"≈ **{tg_money / max(qty, 1):,.4g} points** at quantity {qty}. "
                       + ("Exits when the profit reaches this amount." if tg_mode == MONEY_TG_C else
                          "Display only: the target keeps this ₹ ahead of the best price and never exits by itself - pair it with a trailing SL."))
        if tg_mode == "Fixed percentage":
            tg_pct = w_num("Target %", "sb_tg_pct", 2.0, min_value=0.01)
        if tg_mode == "ATR based target":
            tg_atr = w_num("Target = ATR ×", "sb_tg_atr", 3.0, min_value=0.1)
        if tg_mode == "Risk reward":
            tg_rr = w_num("Reward : 1 risk  (1:2 → 2)", "sb_tg_rr", 2.0, min_value=0.1)
        if tg_mode == "Fibonacci extension target":
            tg_fib = w_num("Target = entry ± (last swing range ×)", "sb_tg_fib", 1.272, min_value=0.1, step=0.1, format="%.3f")
        if tg_mode == "Profit give-back (peak retrace %)":
            c1, c2 = st.columns(2)
            gb_act = w_num("Arm after profit ≥ ATR ×", "sb_gb_act", 1.5, box=c1, min_value=0.1)
            gb_pct = w_num("Exit when profit gives back %", "sb_gb_pct", 40.0, box=c2, min_value=1.0)
        tp_step, tp_conv, tp_n, tp_l, tp_k = 50.0, False, 250.0, 10.0, 20.0
        if sl_mode == TP_SL or tg_mode == TP_TG:
            st.caption("Profit-based trail, measured per position in ₹ (price move × quantity) at the best price reached. With step S: when profit first reaches S the "
                       "SL moves to ₹0 (break-even) and the target to 2S; at 2S the SL is S and the target 3S, and so on. The target only shifts - exits happen via the SL. "
                       "The SL points above are the initial stop until the first step is reached. Candle data only sees highs / lows, so the live tab "
                       "(tick based) is the exact version.")
            tp_step = w_num("Profit step ₹", "sb_tp_step", 50.0, min_value=0.01, format="%.2f")
            if strategy == STRADDLE:
                tp_conv = w_chk("Switch to normal trailing SL / target after a profit of ₹n (straddle)", "sb_tp_conv", False)
                if tp_conv:
                    c1, c2, c3 = st.columns(3)
                    tp_n = w_num("n (profit ₹)", "sb_tp_n", 250.0, box=c1, min_value=0.01, format="%.2f")
                    tp_l = w_num("Trailing SL l (points)", "sb_tp_l", 10.0, box=c2, min_value=0.0001, format="%.4f")
                    tp_k = w_num("Trailing target k (points)", "sb_tp_k", 20.0, box=c3, min_value=0.0001, format="%.4f")
                    st.caption("After the switch: SL trails l points behind the best price, the target trails k points ahead of it (display only).")
        atr_len = 14
        if sl_mode in SL_ATR_MODES or tg_mode in TG_ATR_MODES:
            atr_len = w_num("ATR length", "sb_atr_len", 14, min_value=1)
        swing_k = 3
        if needs_swing(sl_mode) or needs_swing(tg_mode):
            swing_k = w_num("Swing pivot strength", "sb_swing_k", 3, min_value=1)
        xma, xfast, xslow = "EMA", 9, 21
        if "Reverse EMA crossover" in (sl_mode, tg_mode):
            c1, c2, c3 = st.columns(3)
            xma = w_sel("MA", "sb_xma", ["EMA", "SMA"], "EMA", box=c1)
            xfast = w_num("Fast", "sb_xfast", 9, box=c2, min_value=1)
            xslow = w_num("Slow", "sb_xslow", 21, box=c3, min_value=2)
        if sl_mode in EXIT_MODES or tg_mode in EXIT_MODES:
            st.caption("⚠ Exit-by-signal modes have no hard stop-loss.")

        st.subheader("Profit activation (trail / custom / step)")
        ACTV = {"on": False, "pts": 100.0, "sl_mode": "Trailing SL (points)", "sl_pts": 10.0, "step": 50.0, "step_sl": 20.0,
                "tg_mode": "No change", "tg_pts": 200.0}
        ACTV["on"] = w_chk("Activate special SL / target once price moves in favour (disabled by default)", "sb_act_on", False)
        if ACTV["on"]:
            ACTV["pts"] = w_num("Activate after price moves in favour by (points)", "sb_act_pts", 100.0, min_value=0.0001, format="%.4f")
            ACTV["sl_mode"] = w_sel("After activation, stop-loss becomes", "sb_act_sl",
                                    ["Trailing SL (points)", "Custom SL (points from activation price)",
                                     "Stepwise SL (every S points, SL = level − D)", "Keep original SL"], "Trailing SL (points)")
            c1, c2 = st.columns(2)
            if ACTV["sl_mode"].startswith(("Trailing", "Custom")):
                ACTV["sl_pts"] = w_num("SL distance (points)", "sb_act_slp", 10.0, box=c1, min_value=0.0001, format="%.4f")
            if ACTV["sl_mode"].startswith("Stepwise"):
                ACTV["step"] = w_num("Step S (points)", "sb_act_step", 50.0, box=c1, min_value=0.0001, format="%.4f")
                ACTV["step_sl"] = w_num("SL distance D below each level (points)", "sb_act_stepsl", 20.0, box=c2, format="%.4f")
            ACTV["tg_mode"] = w_sel("After activation, target becomes", "sb_act_tg",
                                    ["No change", "Trailing target (shifts with price, never hits)",
                                     "Custom target (activation price + T points)"], "No change")
            if ACTV["tg_mode"] != "No change":
                ACTV["tg_pts"] = w_num("Target distance T (points)" , "sb_act_tgp", 200.0, min_value=0.0001, format="%.4f")
            st.caption("Activation level = entry ± activation points. Example: activation 100, stepwise S=50 / D=20 → at +150 SL = 150 − 20; "
                       "trailing target keeps the target T points ahead of the best price; custom target = activation level + T. "
                       "Checked after each candle / tick (SL first, conservative).")

        st.subheader("Position scaling")
        SC = {"on": False, "dir": "In favour", "n": 1, "l": 1.0, "prog": "Fixed: n × l each step", "k": 5.0, "m": 10}
        SC["on"] = w_chk("Add quantity as price moves (disabled by default)", "sb_sc_on", False)
        if SC["on"]:
            SC["dir"] = w_sel("Add when price moves", "sb_sc_dir", ["In favour", "Against", "Both"], "In favour")
            c1, c2 = st.columns(2)
            SC["n"] = w_num("Add quantity n (e.g. lot size)", "sb_sc_n", 1, box=c1, min_value=1)
            SC["l"] = w_num("Multiplier l (1 = same, 2 = 2×, 3 = 3× …)", "sb_sc_l", 1.0, box=c2, min_value=0.1)
            SC["prog"] = w_sel("Quantity progression", "sb_sc_prog", ["Fixed: n × l each step", "Increasing: n × l × step (1×, 2×, 3× …)"],
                               "Fixed: n × l each step")
            SC["k"] = w_num("Every k points", "sb_sc_k", 5.0, box=c1, min_value=0.0001)
            SC["m"] = w_num("Max steps m", "sb_sc_m", 10, box=c2, min_value=1)
            st.caption("Steps are measured from the FIRST entry; SL / target stay anchored to it. "
                       "With Dhan orders every add sends an extra order (quantity should be a lot multiple).")

        st.subheader("Costs")
        costs_on = w_chk("Include SEBI/exchange costs in PnL", "sb_costs", False)
        brk_flat, brk_del, opt_prem, opt_delta = 20.0, 0.0, 150.0, 0.5
        if costs_on:
            brk_flat = w_num("Brokerage per order (₹, capped 0.03%)", "sb_brk", 20.0, min_value=0.0)
            brk_del = w_num("Delivery brokerage per order (₹)", "sb_brk_del", 0.0, min_value=0.0)
            if "options" in segment:
                opt_prem = w_num("Assumed option premium (₹) for charges", "sb_prem", 150.0, min_value=0.05)
                opt_delta = w_num("Assumed option delta", "sb_delta", 0.5, min_value=0.05, max_value=1.0)
            st.caption("Brokerage, STT, exchange txn, SEBI fee, stamp duty, 18% GST. Rates are constants in `RATES` - verify.")

        st.subheader("Trade duration & overnight")
        DUR = {"on": False, "min": 69, "max": 300}
        DUR["on"] = w_chk("⏱ Limit how long a trade stays open (disabled by default)", "sb_dur", False)
        if DUR["on"]:
            c1, c2 = st.columns(2)
            DUR["min"] = int(w_num("Min seconds", "sb_dur_min", 69, box=c1, min_value=0, max_value=100000, step=1))
            DUR["max"] = int(w_num("Max seconds", "sb_dur_max", 300, box=c2, min_value=0, max_value=100000, step=1))
            st.caption("**Min**: no stop-loss / target / signal exit before the trade has been open this long. **Max**: the trade is closed at the "
                       "market once it has been open this long. Time is counted only while the market is open (an overnight break does not count). "
                       "Back-tests work candle by candle, so the rule is applied at candle ends; live trading checks it every tick.")
            if DUR["max"] < DUR["min"]:
                st.warning("Max is below Min - Max will be treated as equal to Min.")
        carry = w_chk("🌙 Continue yesterday's leftover trade next day (disabled by default)", "sb_carry", False)
        st.caption("Off: Indian intraday trades are squared off at the 15:30 close. On: an open trade is kept overnight and resumes next morning from where it "
                   "stopped (same SL / target / trailing state; a gap through the SL exits at the open). With Dhan orders use product MARGIN, "
                   "otherwise the broker squares an INTRADAY position off itself.")

        st.subheader("Dhan")
        dhan_orders = w_chk("Place orders on Dhan (live trading)", "sb_dhan_orders", False)
        creds = {"client_id": "", "token": ""}
        D = {"qty": qty, "ce_mode": "ATM", "pe_mode": "ATM", "ce_strike": 0.0, "pe_strike": 0.0,
             "entry_type": "MARKET", "exit_type": "MARKET", "product": "INTRADAY", "limit_offset": 0.0}
        if use_dhan or dhan_orders:
            creds["client_id"] = w_txt("Dhan client id", "sb_dh_cid", DEFAULT_DHAN_CLIENT_ID).strip()
            creds["token"] = w_txt("Dhan access token", "sb_dh_tok", "", type="password").strip()
        if dhan_orders:
            st.warning("Real orders will be sent when live trading enters/exits.")
            dseg = segment if segment != "Spot / no segment" else "Stocks intraday"
            st.caption(f"Instrument type: **{dseg}** (change via *Trade segment*)")
            nm = index_name(sym)
            if dseg in ("Index options", "Stocks options"):
                c1, c2 = st.columns(2)
                D["ce_mode"] = w_sel("CE strike", "sb_ce_mode", ["ATM", "Custom"], "ATM", box=c1)
                D["pe_mode"] = w_sel("PE strike", "sb_pe_mode", ["ATM", "Custom"], "ATM", box=c2)
                if D["ce_mode"] == "Custom":
                    D["ce_strike"] = w_num("CE strike price", "sb_ce_strike", 0.0, box=c1, min_value=0.0)
                if D["pe_mode"] == "Custom":
                    D["pe_strike"] = w_num("PE strike price", "sb_pe_strike", 0.0, box=c2, min_value=0.0)
            if dseg != "Stocks intraday" and dseg != "Stocks delivery":
                D["product"] = w_sel("Product", "sb_prod", ["INTRADAY", "MARGIN"], "INTRADAY")
            if st.session_state.get("_dhqty_for") != (sym, dseg):
                st.session_state["sb_dh_qty"] = default_qty(sym, dseg)
                st.session_state["_dhqty_for"] = (sym, dseg)
            D["qty"] = w_num("Order quantity (lot size - editable, SEBI changes it)", "sb_dh_qty", default_qty(sym, dseg), min_value=1)
            c1, c2 = st.columns(2)
            D["entry_type"] = w_sel("Entry order", "sb_dh_entry", ["MARKET", "LIMIT"], "MARKET", box=c1)
            D["exit_type"] = w_sel("Square-off order", "sb_dh_exit", ["MARKET", "LIMIT"], "MARKET", box=c2)
            if "LIMIT" in (D["entry_type"], D["exit_type"]):
                D["limit_offset"] = w_num("Limit offset from LTP (points)", "sb_dh_off", 0.0)
            st.session_state["_dhan_cfg_preview"] = {"segment": dseg, "sym": sym}

        st.subheader("Sound alerts")
        w_chk("✏️ Drawing tools on all charts (lines, zones, Fibonacci, text …)", "sb_draw_all", False)
        w_chk("📈 Line chart instead of candlesticks (close price)", "sb_line", False)
        w_chk("🔔 Play a sound when a trigger / level is reached", "sb_sound", False)
        if st.session_state.get("sb_sound"):
            st.caption("Beeps + a pop-up for: live entry / SL / target / exit, Zero Hero entries & exits, new short-covering hits and the price levels you "
                       "watch in the Similar-setups tab. Browsers only allow sound after you have clicked on the page once - this checkbox click counts.")
            if st.button("🔊 Test sound", key="sb_sound_test"):
                alert_push("entry", "Test: entry", force=True)
                alert_push("target", "Test: target", force=True)
                alert_push("sl", "Test: stop-loss", force=True)
        st.subheader("Notifications")
        N = {"email_on": False, "email_from": "", "email_to": "", "email_pass": "", "email_body": "Algo trade alert",
             "smtp_host": "smtp.gmail.com", "smtp_port": 465, "wa_on": False, "wa_provider": "CallMeBot", "wa_to": "",
             "wa_key": "", "wa_phone_id": "", "wa_body": "Algo trade alert"}
        N["email_on"] = w_chk("Email notifications", "sb_em_on", False)
        if N["email_on"]:
            N["email_from"] = w_txt("From", "sb_em_from", "")
            N["email_to"] = w_txt("To (comma separated)", "sb_em_to", "")
            N["email_pass"] = w_txt("App password", "sb_em_pass", "", type="password")
            N["email_body"] = w_txt("Body prefix", "sb_em_body", "Algo trade alert")
            c1, c2 = st.columns(2)
            N["smtp_host"] = w_txt("SMTP host", "sb_em_host", "smtp.gmail.com", box=c1)
            N["smtp_port"] = w_num("Port", "sb_em_port", 465, box=c2)
        N["wa_on"] = w_chk("WhatsApp notifications", "sb_wa_on", False)
        if N["wa_on"]:
            N["wa_provider"] = w_sel("Provider", "sb_wa_prov", ["CallMeBot", "WhatsApp Cloud API"], "CallMeBot")
            N["wa_to"] = w_txt("To (phone, intl. format)", "sb_wa_to", "")
            N["wa_key"] = w_txt("API key / access token", "sb_wa_key", "", type="password")
            if N["wa_provider"] != "CallMeBot":
                N["wa_phone_id"] = w_txt("Phone number id", "sb_wa_pid", "")
            N["wa_body"] = w_txt("Body prefix", "sb_wa_body", "Algo trade alert")

    cfg.update(
        sym=sym, ticker_label=sel, tf=tf, period=period, source="dhan" if use_dhan else "yfinance", creds=creds,
        segment=segment, qty=qty, flip=flip, allow_short=(segment != "Stocks delivery"), strategy=strategy, sp=P, hy=hy,
        flt=F, sl_mode=sl_mode, sl_pts=float(sl_pts), sl_pct=float(sl_pct), atr_len=int(atr_len),
        sl_atr_mult=float(sl_atr), st_n=float(st_n), st_l=float(st_l), st_k=float(st_k), swing_k=int(swing_k),
        tg_mode=tg_mode, tg_pts=float(tg_pts), tg_pct=float(tg_pct), tg_atr_mult=float(tg_atr), tg_rr=float(tg_rr),
        sl_fb=bool(sl_fb), tg_fb=bool(tg_fb), sl_ch_mult=float(sl_ch), sl_st_factor=float(sl_stf), sl_st_len=int(sl_stl),
        sl_psar_af=float(sl_paf), sl_psar_max=float(sl_pam), sl_ema_len=int(sl_ema), sl_buf=float(sl_buf),
        sl_time_n=int(sl_time), tg_fib=float(tg_fib), gb_act=float(gb_act), gb_pct=float(gb_pct), scale=SC, act=ACTV,
        xma=xma, xfast=int(xfast), xslow=int(xslow), costs_on=costs_on, brk_flat=float(brk_flat),
        brk_delivery=float(brk_del), opt_prem=float(opt_prem), opt_delta=float(opt_delta),
        sl_money=float(sl_money), tg_money=float(tg_money),
        asl_n=float(asl_n), asl_kind=asl_kind, asl_pts=float(asl_pts), asl_step=float(asl_step), asl_step_sl=float(asl_step_sl),
        dur=DUR, carry=bool(carry),
        tp_step=float(tp_step), tp_conv=bool(tp_conv), tp_n=float(tp_n), tp_l=float(tp_l), tp_k=float(tp_k),
        dhan_orders=dhan_orders, dhan=D, notif=N)
    if dhan_orders and segment == "Spot / no segment":
        cfg["segment"] = "Stocks intraday"
    return cfg


# ----------------------------------------------------------------------------
# Charts & exports
# ----------------------------------------------------------------------------
def rbreaks(sym, tf):
    if is_pair(sym) or ticker_class(sym) == "crypto":
        return []
    if TF_MIN[tf] >= 10080:      # weekly / monthly bars can start on any weekday
        return []
    rb = []
    if is_indian(sym):
        rb.append(dict(bounds=["sat", "mon"]))
        if TF_MIN[tf] < 1440:
            rb.append(dict(bounds=[15.5, 9.25], pattern="hour"))
    elif ticker_class(sym) in ("forex", "commodity"):
        rb.append(dict(bounds=["sat", "mon"]))
    return rb


WHITE = "#ffffff"


def brighten(fig):
    """Pure-white chart text (axis values, titles, legend, level labels) - the dark template's default grey is hard to read."""
    fig.update_layout(font=dict(color=WHITE), title_font=dict(color=WHITE), legend=dict(font=dict(color=WHITE)))
    fig.update_xaxes(tickfont=dict(color=WHITE), title_font=dict(color=WHITE))
    fig.update_yaxes(tickfont=dict(color=WHITE), title_font=dict(color=WHITE))
    for a_ in fig.layout.annotations:
        if not (a_.font and a_.font.color):
            a_.font = dict(color=WHITE, size=(a_.font.size if a_.font and a_.font.size else 11))
    return fig


def candle_fig(df, overlays, title, sym, tf, trades=None, pos=None, height=520, max_bars=1500, uirev="x", live=False, click=False, view=None):
    d = df.iloc[-max_bars:]
    off = len(df) - len(d)
    x = d.index.tz_localize(None)
    fig = go.Figure(go.Candlestick(x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price",
                                   increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    pal = ["#f5a623", "#4aa3ff", "#b57bff", "#ffd400", "#00e5ff", "#ff7ab6", "#9be15d"]
    for i, (nm, arr) in enumerate(overlays.items()):
        a = np.asarray(arr, float)[off:]
        if len(a) == len(x):
            fig.add_trace(go.Scatter(x=x, y=a, mode="lines", name=nm, line=dict(width=1.5, color=pal[i % len(pal)])))
    if trades is not None and len(trades):
        t = trades.tail(300)
        ex = pd.to_datetime(t["Entry Time (IST)"])
        xx = pd.to_datetime(t["Exit Time (IST)"])
        up = t["Side"] == "LONG"
        fig.add_trace(go.Scatter(x=ex[up], y=t["Entry Price"][up], mode="markers", name="Long entry",
                                 marker=dict(symbol="triangle-up", size=11, color="#00e676")))
        fig.add_trace(go.Scatter(x=ex[~up], y=t["Entry Price"][~up], mode="markers", name="Short entry",
                                 marker=dict(symbol="triangle-down", size=11, color="#ff5252")))
        fig.add_trace(go.Scatter(x=xx, y=t["Exit Price"], mode="markers", name="Exit",
                                 marker=dict(symbol="x", size=9, color="#ffffff")))
    nm_ = (lambda n: n) if live else (lambda n: None)          # live chart: named shapes so the browser can move them
    if pos:
        fig.add_hline(y=pos["entry"], line=dict(color="#4aa3ff", dash="solid" if live else "dot", width=2 if live else 1),
                      annotation_text="Entry", annotation_position="top left", name=nm_("lv_entry"))
        for j_, t_ in enumerate(pos.get("tps") or []):
            fig.add_hline(y=t_["px"], line=dict(color="#7be3a1", dash="dashdot", width=1.5), annotation_text=f"T{j_ + 1} ×{t_['qty']}",
                          annotation_position="top left", name=nm_(f"lv_tp{j_}"))
        if pos["sl"] is not None:
            fig.add_hline(y=pos["sl"], line=dict(color="#ff5252", dash="dash", width=3 if live else 2), annotation_text="SL", name=nm_("lv_sl"), editable=bool(live))
        if pos["tgt"] is not None:
            fig.add_hline(y=pos["tgt"], line=dict(color="#00e676", dash="dash", width=3 if live else 2), annotation_text="Target", name=nm_("lv_tgt"), editable=bool(live))
    if live:
        fig.add_hline(y=float(d["close"].iloc[-1]), line=dict(color="#bdbdbd", dash="dot", width=1), annotation_text="LTP",
                      annotation_position="bottom right", name="lv_ltp")
    if click and len(d) > 5:                                   # invisible click grid: click anywhere on the chart to pick a price level
        w_ = d.iloc[-120:]
        lo_, hi_ = float(w_["low"].min()), float(w_["high"].max())
        pad_ = (hi_ - lo_) * 0.06 or 1.0
        ys_ = np.linspace(lo_ - pad_, hi_ + pad_, 90)
        xs_ = x[-len(w_):][::2]
        gx_ = np.repeat(np.asarray(xs_), len(ys_))
        gy_ = np.tile(ys_, len(xs_))
        fig.add_trace(go.Scatter(x=gx_, y=gy_, mode="markers", name="click grid", showlegend=False, hovertemplate="%{y:,.2f}<extra>click to pick</extra>",
                                 marker=dict(size=13, color="rgba(0,0,0,0)"),
                                 selected=dict(marker=dict(color="#ffd400", size=9, opacity=1)),
                                 unselected=dict(marker=dict(opacity=0))))
    fig.update_layout(title=title, template="plotly_dark", height=height, margin=dict(l=10, r=(84 if live else 10), t=40, b=10),
                      xaxis_rangeslider_visible=False, uirevision=uirev, legend=dict(orientation="h", y=1.02, x=0),
                      xaxis=dict(rangebreaks=rbreaks(sym, tf)))
    if live and view and len(d) > 3:                          # zoom to the latest candles so the forming candle is big and readable
        nb = int(min(max(view, 10), len(d)))
        w_ = d.iloc[-nb:]
        lo_, hi_ = float(w_["low"].min()), float(w_["high"].max())
        rg_ = (hi_ - lo_) or max(abs(hi_) * 0.001, 1.0)
        lv_ = [pos["entry"], pos["sl"], pos["tgt"]] + [t_["px"] for t_ in (pos.get("tps") or [])] if pos else []
        for v_ in lv_:
            if v_ is not None and lo_ - rg_ <= v_ <= hi_ + rg_:
                lo_, hi_ = min(lo_, v_), max(hi_, v_)
        pad_ = (hi_ - lo_) * 0.08
        step_ = pd.Series(x).diff().median()
        fig.update_xaxes(range=[str(x[-nb]), str(x[-1] + step_ * 6)])
        fig.update_yaxes(range=[lo_ - pad_, hi_ + pad_])
    return brighten(fig)


def to_excel(df):
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as w:
        df.to_excel(w, index=False)
    return bio.getvalue()


def downloads(df, name, key):
    c1, c2, _ = st.columns([1, 1, 4])
    c1.download_button("⬇ CSV", df.to_csv(index=False).encode(), f"{name}.csv", "text/csv", key=f"{key}_csv")
    try:
        c2.download_button("⬇ Excel", to_excel(df), f"{name}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{key}_xls")
    except Exception:
        c2.caption("openpyxl missing")


def fmtv(v):
    if isinstance(v, float) and math.isinf(v):
        return "∞"
    return f"{v:,.2f}" if isinstance(v, float) else f"{v}"


def show_metrics(m, cols=5):
    keys = list(m.keys())
    for i in range(0, len(keys), cols):
        cs = st.columns(cols)
        for c, k in zip(cs, keys[i:i + cols]):
            c.metric(k, fmtv(m[k]))


def build_overlays(X, info):
    ov = {"EMA 9": X.ema(9), "EMA 21": X.ema(21)}
    for k, (arr, flag) in info.items():
        if flag and not k.startswith("_"):
            ov[k] = arr
    return ov


def cfg_summary(cfg):
    sl = cfg["sl_mode"] + (f" (initial {cfg['sl_pts']:g} pts)" if cfg["sl_mode"] == TP_SL else f" ({cfg['sl_pts']:g} pts)" if cfg["sl_mode"] in ("Custom points", "Trailing SL (points)", "Risk reward (SL = points)") else "")
    tg = cfg["tg_mode"] + (f" ({cfg['tg_pts']:g} pts)" if cfg["tg_mode"] == "Custom points" else
                           f" (1:{cfg['tg_rr']:g})" if cfg["tg_mode"] == "Risk reward" else "")
    if cfg["sl_mode"] in MONEY_SL:
        sl += f" (₹{cfg['sl_money']:g} ≈ {money_pts(cfg['sl_money'], cfg['qty']):.4g} pts)"
    if cfg["tg_mode"] in MONEY_TG:
        tg += f" (₹{cfg['tg_money']:g} ≈ {money_pts(cfg['tg_money'], cfg['qty']):.4g} pts)"
    if cfg["sl_mode"] == ACT_SL:
        sl += f" (n={cfg['asl_n']:g} → {cfg['asl_kind'].split(' (')[0]})"
    if TP_SL in (cfg["sl_mode"], cfg["tg_mode"]):
        tpx = f" (step ₹{cfg['tp_step']:g}" + (f", switch at ₹{cfg['tp_n']:g} → trail SL {cfg['tp_l']:g} / target {cfg['tp_k']:g} pts" if cfg.get("tp_conv") else "") + ")"
        sl += tpx if cfg["sl_mode"] == TP_SL else ""
        tg += tpx if cfg["tg_mode"] == TP_TG else ""
    on = [k.upper() for k, v in cfg["flt"].items() if k not in ("ma", "xtype") and v.get("on")]
    on += [k for k, v in cfg["flt"]["ma"].items() if v]
    return {"Ticker": cfg["sym"], "Timeframe / Period": f"{cfg['tf']} / {cfg['period']}", "Source": cfg["source"],
            "Strategy": cfg["strategy"], "Segment": cfg["segment"], "Qty": cfg["qty"], "Stop-loss": sl, "Target": tg,
            "Filters": ", ".join(on) or "none", "Flip": cfg["flip"], "Costs": cfg["costs_on"], "Scale-in": cfg["scale"]["on"], "Profit activation": (f"+{cfg['act']['pts']:g} pts → {cfg['act']['sl_mode'].split(' (')[0]} / {cfg['act']['tg_mode'].split(' (')[0]}" if cfg["act"]["on"] else "off"),
            "Duration": (f"{cfg['dur']['min']}-{max(cfg['dur']['max'], cfg['dur']['min'])} s" if (cfg.get("dur") or {}).get("on") else "off"),
            "Carry overnight": bool(cfg.get("carry")), "Dhan orders": cfg["dhan_orders"]}


def load_for(cfg, sym=None, tf=None, period=None):
    sym, tf, period = sym or cfg["sym"], tf or cfg["tf"], period or cfg["period"]
    c = cfg["creds"]
    df, extras, msg = cached_series(sym, tf, cfg["source"], c["client_id"], c["token"], period_days(period))
    if df is None or len(df) < 30:
        return None, None, 0, msg or "not enough data"
    return df, extras, trim_start_index(df, period), msg


# ----------------------------------------------------------------------------
# Backtest tab
# ----------------------------------------------------------------------------
def run_backtest(cfg):
    df, extras, start, msg = load_for(cfg)
    if df is None:
        return {"error": msg}
    X = Ctx(df, cfg["tf"], cfg["swing_k"])
    sig, info, gap, px = build_signals(X, cfg, start)
    tr = pd.DataFrame(straddle_backtest(X, cfg, start) if cfg["strategy"] == STRADDLE else simulate(X, sig, start, cfg, px))
    ov = {k: v[start:] for k, v in build_overlays(X, info).items()}
    ex = None
    if extras:
        ex = {}
        t0 = df.index[start]
        for key, (nm, d) in extras.items():
            Xe = Ctx(d, cfg["tf"])
            m = d.index >= t0
            ex[key] = (nm, d[m], {"EMA 9": Xe.ema(9)[m], "EMA 21": Xe.ema(21)[m]})
    return {"df": df.iloc[start:], "ov": ov, "tr": tr, "m": compute_metrics(tr), "warn": X.warn, "msg": msg,
            "extras": ex, "cfg": cfg, "bars": len(df) - start, "warm": start, "full": (df, start)}


# ----------------------------------------------------------------------------
# Backtesting tab: "Optimize SL & targets" for the current strategy
# ----------------------------------------------------------------------------
BT_OBJ = ["Net PnL", "Profit factor", "Expectancy per trade", "Return ÷ max drawdown", "Accuracy %", "Sharpe ratio"]
BT_SL_DEFAULT = ["Custom points", "ATR based SL", "Fixed percentage", "Chandelier exit (ATR trail from extreme)", "Trailing previous swing low/high",
                 "Trailing previous candle low/high", "Breakeven + R-multiple ladder", MONEY_SL_C]
BT_TG_DEFAULT = ["Custom points", "ATR based target", "Risk reward", "Fixed percentage", "Structure target (next pivot level)", MONEY_TG_C, "No target"]


def bt_score(m, obj):
    if m["Total trades"] == 0:
        return -1e18
    if obj == "Net PnL":
        return m["PnL after charges"]
    if obj == "Profit factor":
        return min(float(m["Profit factor"]), 10.0) + 1e-9 * m["PnL after charges"]
    if obj == "Expectancy per trade":
        return m["Expectancy"]
    if obj.startswith("Return"):
        return m["PnL after charges"] / m["Max drawdown"] if m["Max drawdown"] > 0 else m["PnL after charges"]
    if obj.startswith("Accuracy"):
        return m["Accuracy %"] + 1e-6 * m["Net points"]
    return m["Sharpe ratio"]


def bt_excursions(X, sig, start, hold=40):
    """Per signal, from the candles: (max favourable, max adverse before that peak) excursion in points.
    Entry = next candle open; horizon = next signal or `hold` candles."""
    n = X.n
    idx = np.flatnonzero(sig[:n - 1])
    idx = idx[idx >= start]
    out = []
    for j, i in enumerate(idx):
        side, e = int(sig[i]), X.o[i + 1]
        end = min(n, i + 1 + hold)
        if j + 1 < len(idx):
            end = min(end, int(idx[j + 1]) + 1)
        if end <= i + 1:
            continue
        h, l = X.h[i + 1:end], X.l[i + 1:end]
        if side == 1:
            k = int(np.argmax(h))
            out.append((max(h[k] - e, 0.0), max(e - l[:k + 1].min(), 0.0)))
        else:
            k = int(np.argmin(l))
            out.append((max(e - l[k], 0.0), max(h[:k + 1].max() - e, 0.0)))
    return np.array(out, float).reshape(-1, 2)


def bt_optimize(cfg, P, prog, pre=None):
    import itertools
    df, _ex, start, msg = (pre[0], None, pre[1], "") if pre else load_for(cfg)
    if df is None:
        return {"error": msg}
    X = Ctx(df, cfg["tf"], cfg["swing_k"])
    sig, info, gap, px = build_signals(X, cfg, start)
    n = X.n
    if int((sig[start:] != 0).sum()) < 3:
        return {"error": "the strategy produced fewer than 3 signals in this period - nothing to optimise"}
    a = X.atr(14)[start:]
    atr = float(np.nanmedian(a)) if np.isfinite(a).any() else float(np.nanmedian(X.h - X.l))
    exc = bt_excursions(X, sig, start, int(P["hold"]))
    q = max(float(cfg["qty"]), 1.0)
    split_i = start + int((n - start) * (1 - P["oos"] / 100.0)) if P["oos"] > 0 else n
    t_split = fmt_ts(X.t[min(split_i, n - 1)]) if P["oos"] > 0 else None
    # ---- candle-derived grids (points) ----------------------------------------------------------------
    note = ""
    if len(exc) >= 5:
        mfe, mae = exc[:, 0], exc[:, 1]
        sl_seed = np.percentile(mae, [35, 50, 65, 80, 90])
        tg_seed = np.percentile(mfe, [25, 40, 55, 70, 85])
        note = (f"From {len(exc)} signals on these candles: median adverse move before the peak {np.median(mae):.4g} pts, median favourable move "
                f"{np.median(mfe):.4g} pts (ATR {atr:.4g}) → SL / target grids are seeded from these percentiles plus ATR multiples.")
    else:
        sl_seed, tg_seed = np.array([]), np.array([])
    sl_pts_grid = sorted({sig4(v) for v in list(sl_seed) + [atr * m for m in (0.5, 1, 1.5, 2, 3)] if v > 0})
    tg_pts_grid = sorted({sig4(v) for v in list(tg_seed) + [atr * m for m in (1, 2, 3, 4, 6)] if v > 0})
    sl_tab, tg_tab = dict(OPT_SL), dict(OPT_TG)
    sl_tab["Custom points"] = ("sl_pts", "sb_sl_pts", sl_pts_grid)
    tg_tab["Custom points"] = ("tg_pts", "sb_tg_pts", tg_pts_grid)
    sl_tab[MONEY_SL_C] = ("sl_money", "sb_sl_money", [sig4(v * q) for v in sl_pts_grid])
    tg_tab[MONEY_TG_C] = ("tg_money", "sb_tg_money", [sig4(v * q) for v in tg_pts_grid])
    pairs = []
    for sm in P["sl_types"]:
        for tm in P["tg_types"]:
            gs, gt = opt_grid(sl_tab, sm, atr, q), opt_grid(tg_tab, tm, atr, q)
            combos = [(a_, b_) for a_ in gs for b_ in gt]
            pairs.append([(sm, tm, a_, b_) for a_, b_ in opt_sample(combos, int(P["pair_cap"]))])
    order = [c for grp in itertools.zip_longest(*pairs) for c in grp if c is not None][: int(P["max_combos"])]

    def run(c2):
        tr = pd.DataFrame(simulate(X, sig, start, c2, px))
        if not len(tr):
            return tr, compute_metrics(tr), compute_metrics(tr), compute_metrics(tr)
        if t_split:
            a_, b_ = tr[tr["Entry Time (IST)"] < t_split], tr[tr["Entry Time (IST)"] >= t_split]
        else:
            a_, b_ = tr, tr.iloc[0:0]
        return tr, compute_metrics(a_), compute_metrics(b_), compute_metrics(tr)
    _, b_tr, b_te, b_all = run(cfg)
    base = {"train": b_tr, "test": b_te, "all": b_all}
    rows, t0, done, stopped = [], time.time(), 0, False
    for sm, tm, (cs, ws, ds), (ct, wt, dt) in order:
        if time.time() - t0 > P["budget"]:
            stopped = True
            break
        done += 1
        if done % 5 == 0:
            prog.progress(min(done / max(len(order), 1), 1.0), text=f"{done}/{len(order)} combinations · best so far…")
        try:
            tr, m_tr, m_te, m_all = run({**cfg, "sl_mode": sm, "tg_mode": tm, **cs, **ct})
        except Exception:
            continue
        if m_all["Total trades"] < P["min_tr"]:
            continue
        sc = bt_score(m_tr if t_split else m_all, P["obj"])
        rows.append({"Score": sc, "SL type": sm, "SL param": ds, "Target type": tm, "Target param": dt,
                     "Trades": m_all["Total trades"], "Accuracy %": m_all["Accuracy %"], "Net PnL": m_all["PnL after charges"],
                     "Profit factor": m_all["Profit factor"], "Max DD": m_all["Max drawdown"], "Expectancy": m_all["Expectancy"],
                     "Train Net PnL": m_tr["PnL after charges"], "Train PF": m_tr["Profit factor"], "Train trades": m_tr["Total trades"],
                     "Test Net PnL": m_te["PnL after charges"] if t_split else None, "Test PF": m_te["Profit factor"] if t_split else None,
                     "Test trades": m_te["Total trades"] if t_split else None, "Test accuracy %": m_te["Accuracy %"] if t_split else None,
                     "_ov": {"sb_sl_mode": sm, "sb_tg_mode": tm, **ws, **wt}, "_m": m_all, "_mte": m_te})
    rows.sort(key=lambda r_: -r_["Score"])
    top = rows[: int(P["top"])]
    for i_, r_ in enumerate(top, 1):
        r_["Rank"] = i_
        if t_split:
            ok = r_["Train Net PnL"] > 0 and r_["Test trades"] >= 3 and r_["Test Net PnL"] > 0 and (r_["Test PF"] or 0) >= 1.0
            r_["Out-of-sample"] = "✅ profitable on unseen candles" if ok else ("⚠ weak / too few unseen trades")
    return {"rows": top, "tested": done, "planned": len(order), "stopped": stopped, "base": base, "note": note, "t_split": t_split, "obj": P["obj"],
            "own_sl": getattr(X, "strat_sl", None) is not None, "bars": n - start, "atr": atr, "sym": cfg["sym"], "qty": q,
            "ts": datetime.now().strftime("%H:%M:%S")}


def apply_bt_opt(i):
    R = st.session_state.get("bt_opt") or {}
    rows = R.get("rows") or []
    if i >= len(rows):
        return
    r = rows[i]
    for k, v in r["_ov"].items():
        st.session_state[k] = v
    st.session_state["_applied_msg"] = (f"Applied to sidebar: SL {r['SL type']} {r['SL param']} / Target {r['Target type']} {r['Target param']} "
                                        f"(optimised on {R['sym']}). Run the backtest again to confirm.")


def bt_optimizer_ui(cfg):
    with st.expander("🎯 Optimize SL & target for this strategy (looks at the candles' OHLC, then applies the best to the sidebar)"):
        if cfg["strategy"] == STRADDLE:
            st.info("Not available for the straddle / strangle (premium model) - use its SL / target types in the sidebar directly.")
            return
        st.caption("Keeps your strategy, entry filters, costs and quantity. For every signal it measures from the candles how far price ran in favour and against "
                   "you (OHLC), seeds SL / target grids from those distances (plus ATR multiples) and back-tests many SL × target types - points, %, ATR, "
                   "candle / swing trails, ₹ amounts, pivots… with the same engine (next-open entry, SL before target). Turn on the hold-out to see whether the "
                   "winner also works on candles it was **not** optimised on.")
        a = st.columns(4)
        obj = a[0].selectbox("Optimise for", BT_OBJ, key="bo_obj")
        min_tr = int(a[1].number_input("Min trades", min_value=1, value=20, step=5, key="bo_mintr"))
        oos = int(a[2].number_input("Hold-out: last % of candles (0 = off)", min_value=0, max_value=60, value=30, step=5, key="bo_oos"))
        hold = int(a[3].number_input("Max candles a trade is measured for", min_value=3, value=40, step=5, key="bo_hold"))
        b = st.columns(4)
        sl_types = b[0].multiselect("SL types to try", [m_ for m_ in OPT_SL if m_ not in EXIT_MODES], default=BT_SL_DEFAULT, key="bo_sl")
        tg_types = b[1].multiselect("Target types to try", [m_ for m_ in OPT_TG if m_ not in EXIT_MODES], default=BT_TG_DEFAULT, key="bo_tg")
        pair_cap = int(b[2].number_input("Max combos per SL × target pair", min_value=1, value=20, step=2, key="bo_pc"))
        max_combos = int(b[3].number_input("Max combinations in total", min_value=10, value=500, step=50, key="bo_mc"))
        c = st.columns(3)
        budget = int(c[0].number_input("Time budget (s)", min_value=10, value=120, step=10, key="bo_budget"))
        top = int(c[1].number_input("Rows to show", min_value=3, value=15, step=1, key="bo_top"))
        if st.button("🚀 Find better SL & targets", type="primary", key="bo_run", disabled=not (sl_types and tg_types)):
            P = dict(obj=obj, min_tr=min_tr, oos=oos, hold=hold, sl_types=sl_types, tg_types=tg_types, pair_cap=pair_cap, max_combos=max_combos,
                     budget=budget, top=top)
            prog = st.progress(0.0, text="Loading candles and measuring excursions…")
            st.session_state["bt_opt"] = bt_optimize(copy.deepcopy(cfg), P, prog)
            prog.empty()
        R = st.session_state.get("bt_opt")
        if not R:
            return
        if "error" in R:
            st.error(R["error"])
            return
        st.markdown(f"**{R['sym']}** · {R['bars']} candles · {R['tested']} of {R['planned']} combinations tested" + (" (time budget reached)" if R["stopped"] else "")
                    + f" · ranked by **{R['obj']}**" + (f" on candles before {R['t_split'][:16]} (rest held out)" if R["t_split"] else "") + f" · {R['ts']}")
        if R["note"]:
            st.caption(R["note"])
        if R["own_sl"]:
            st.warning("This strategy supplies its own SL (and an automatic target), which overrides the SL / target type - the results will look alike.")
        if not R["rows"]:
            st.info("No combination reached the minimum number of trades - lower 'Min trades' or widen the period.")
            return
        bm, bt_ = R["base"]["all"], R["base"]["test"]
        best = R["rows"][0]
        cmp = pd.DataFrame([
            {"": "Current sidebar SL / target", "Trades": bm["Total trades"], "Accuracy %": bm["Accuracy %"], "Net PnL": bm["PnL after charges"],
             "Profit factor": bm["Profit factor"], "Max DD": bm["Max drawdown"], "Expectancy": bm["Expectancy"],
             "Test Net PnL": bt_["PnL after charges"] if R["t_split"] else None},
            {"": f"Best found ({best['SL type']} {best['SL param']} / {best['Target type']} {best['Target param']})", "Trades": best["Trades"],
             "Accuracy %": best["Accuracy %"], "Net PnL": best["Net PnL"], "Profit factor": best["Profit factor"], "Max DD": best["Max DD"],
             "Expectancy": best["Expectancy"], "Test Net PnL": best["Test Net PnL"]}])
        st.dataframe(style_pnl(cmp, ["Net PnL", "Expectancy", "Test Net PnL"]), hide_index=True, **STRETCH)
        cols = ["Rank", "SL type", "SL param", "Target type", "Target param", "Trades", "Accuracy %", "Net PnL", "Profit factor", "Max DD", "Expectancy"]
        if R["t_split"]:
            cols += ["Train Net PnL", "Test Net PnL", "Test PF", "Test trades", "Test accuracy %", "Out-of-sample"]
        tbl = pd.DataFrame([{k_: r_.get(k_) for k_ in cols} for r_ in R["rows"]])
        st.dataframe(style_pnl(tbl, ["Net PnL", "Expectancy", "Train Net PnL", "Test Net PnL"]), hide_index=True, **STRETCH)
        downloads(tbl, "sl_target_optimisation", "bo_dl")
        labels = {i_: f"#{r_['Rank']}  SL {r_['SL type']} {r_['SL param']} / Target {r_['Target type']} {r_['Target param']}" for i_, r_ in enumerate(R["rows"])}
        p1, p2 = st.columns([3, 1])
        pick = p1.selectbox("Apply to sidebar", list(labels), format_func=lambda i_: labels[i_], key="bo_pick")
        p2.button("⬅ Apply to sidebar", on_click=apply_bt_opt, args=(int(pick),), key="bo_apply")
        st.caption("Past results are not a promise: prefer a combination that is also profitable in the hold-out (✅) and has enough trades. "
                   "Costs, quantity and filters from the sidebar are included; slippage is not.")



# ----------------------------------------------------------------------------
# Backtesting tab: inspect the finished back-test, find the SL / target flaws, recommend and apply better ones
# ----------------------------------------------------------------------------
def bt_diagnose(r, W=20):
    import bisect
    cfg = copy.deepcopy(r["cfg"])
    df, start = r["full"]
    X = Ctx(df, cfg["tf"], cfg["swing_k"])
    n = X.n
    labs = [fmt_ts(t) for t in X.t]
    tr = r["tr"].reset_index(drop=True)
    i0s = [min(bisect.bisect_left(labs, str(t)), n - 1) for t in tr["Entry Time (IST)"]]
    rows = []
    for j, t in tr.iterrows():
        sg = 1 if str(t["Side"]).upper().startswith("L") else -1
        e, x = float(t["Entry Price"]), float(t["Exit Price"])
        i0 = i0s[j]
        i1 = min(max(bisect.bisect_left(labs, str(t["Exit Time (IST)"])), i0), n - 1)
        hh, ll = X.h[i0:i1 + 1], X.l[i0:i1 + 1]
        fav = (hh.max() - e) if sg == 1 else (e - ll.min())
        adv = (e - ll.min()) if sg == 1 else (hh.max() - e)
        mfe, mae = max(float(fav), 0.0), max(float(adv), 0.0)
        nxt = next((i0s[q] for q in range(j + 1, len(i0s)) if i0s[q] > i1), n)
        j1 = min(n, i1 + 1 + W, nxt)
        if j1 > i1 + 1:
            ph, pl = X.h[i1 + 1:j1], X.l[i1 + 1:j1]
            pfav = float((ph.max() - e) if sg == 1 else (e - pl.min()))      # best price after the exit, measured from the entry
            padv_x = float((x - pl.min()) if sg == 1 else (ph.max() - x))      # further adverse move after the exit
        else:
            pfav, padv_x = 0.0, 0.0
        sl_p, tg_p = t.get("SL Price"), t.get("Target Price")
        sl_d = abs(e - float(sl_p)) if pd.notna(sl_p) else np.nan
        tg_d = abs(float(tg_p) - e) if pd.notna(tg_p) else np.nan
        pts = float(t["Points"])
        rows.append({"#": j + 1, "Entry": str(t["Entry Time (IST)"])[:16], "Side": "LONG" if sg == 1 else "SHORT", "Entry price": e, "Exit price": x,
                     "Exit reason": t["Exit Reason"], "Points": pts, "Net PnL": float(t["Net PnL"]), "SL distance": sl_d, "Target distance": tg_d,
                     "Max adverse (MAE)": mae, "Max favourable (MFE)": mfe, "Best after exit (from entry)": max(pfav, 0.0),
                     "Bars held": i1 - i0 + 1, "_sg": sg, "_pfav": pfav, "_padv": padv_x})
    d = pd.DataFrame(rows)
    out = {"trades": d, "W": W, "findings": [], "recs": [], "sym": cfg["sym"], "tf": cfg["tf"], "qty": float(cfg["qty"])}
    if d.empty:
        return out
    sl_med = float(np.nanmedian(d["SL distance"])) if d["SL distance"].notna().any() else np.nan
    tg_med = float(np.nanmedian(d["Target distance"])) if d["Target distance"].notna().any() else np.nan
    a_ = X.atr(14)[start:]
    atr = float(np.nanmedian(a_)) if np.isfinite(a_).any() else float(np.nanmedian(X.h - X.l))
    ref_t = tg_med if np.isfinite(tg_med) else (2 * sl_med if np.isfinite(sl_med) else 2 * atr)
    rs = d["Exit reason"].astype(str).str.lower()
    is_sl, is_tg = rs.str.contains("sl|stop"), rs.str.contains("target")
    win, loss = d["Points"] > 0, d["Points"] <= 0
    N = len(d)
    F = out["findings"]
    out["stats"] = {"Trades": N, "Winners": int(win.sum()), "Losers": int(loss.sum()), "SL exits": int(is_sl.sum()), "Target exits": int(is_tg.sum()),
                    "Median SL distance": sl_med, "Median target distance": tg_med, "ATR(14) median": atr}
    # 1 stop-outs that later reached the target distance
    sl_rows = d[is_sl]
    if len(sl_rows):
        rec = sl_rows[sl_rows["Best after exit (from entry)"] >= ref_t]
        pc = 100 * len(rec) / len(sl_rows)
        if pc >= 20:
            F.append(("warn", f"**{len(rec)} of {len(sl_rows)} stop-outs ({pc:.0f}%)** were followed, within {W} candles, by a move to the target distance "
                              f"({ref_t:.4g} pts) from the entry - the stop is probably **too tight / inside the noise** for these trades."))
        else:
            F.append(("ok", f"Only {len(rec)} of {len(sl_rows)} stop-outs ({pc:.0f}%) recovered to the target distance afterwards - the stops are mostly doing their job."))
    # 2 winners' heat vs SL
    if win.any():
        w_mae = d.loc[win, "Max adverse (MAE)"]
        p80 = float(np.percentile(w_mae, 80))
        out["win_mae80"] = p80
        if np.isfinite(sl_med):
            if p80 < 0.6 * sl_med:
                F.append(("warn", f"80% of the winning trades never went more than **{p80:.4g} pts** against you, but the median SL is **{sl_med:.4g} pts** - "
                                  f"the stop is **wider than the winners need**; every loser costs more than necessary."))
            elif p80 > sl_med:
                F.append(("warn", f"80% of winners dipped up to **{p80:.4g} pts** against you, beyond the median SL ({sl_med:.4g}) - some eventual winners are stopped on the way."))
            else:
                F.append(("ok", f"80% of winners dipped no more than {p80:.4g} pts, inside the median SL ({sl_med:.4g}) - the SL width is consistent with the winners."))
    # 3 losers that were in profit first
    if loss.any():
        l = d[loss]
        half = 0.5 * ref_t
        gb = l[l["Max favourable (MFE)"] >= half]
        pc = 100 * len(gb) / len(l)
        out["gave_back"] = pc
        if pc >= 25:
            F.append(("warn", f"**{len(gb)} of {len(l)} losing trades ({pc:.0f}%)** had run at least half-way to the target ({half:.4g} pts) before reversing into a loss - "
                              f"a **break-even / trailing stop (or a nearer target)** would have saved them."))
        else:
            F.append(("ok", f"Only {pc:.0f}% of losers had been half-way to the target first - not much profit is given back."))
    # 4 targets hit but price kept running
    tg_rows = d[is_tg]
    if len(tg_rows):
        ran = tg_rows[tg_rows["Best after exit (from entry)"] - tg_rows["Points"] >= 0.5 * tg_rows["Points"].clip(lower=1e-9)]
        pc = 100 * len(ran) / len(tg_rows)
        extra = float(np.median(tg_rows["Best after exit (from entry)"] - tg_rows["Points"]))
        out["tg_extra"] = extra
        if pc >= 35:
            F.append(("warn", f"After **{len(ran)} of {len(tg_rows)} target exits ({pc:.0f}%)** price went at least another 50% of the gain further (median extra run "
                              f"{extra:.4g} pts) - the target may be **too close**, or a trailing target would capture more."))
        else:
            F.append(("ok", f"Targets were mostly well placed: only {pc:.0f}% of target exits were followed by a big further run."))
    # 5 targets never reached
    if win.any() or loss.any():
        mf = d["Max favourable (MFE)"]
        reach = float((mf >= ref_t).mean()) * 100
        out["reach"] = reach
        if reach < 35 and np.isfinite(tg_med):
            F.append(("warn", f"Only **{reach:.0f}%** of trades ever reached the target distance ({ref_t:.4g} pts) - a **nearer target** would be hit more often."))
    ex = d["Exit reason"].value_counts()
    F.append(("info", "Exit reasons: " + ", ".join(f"{k} {v}" for k, v in ex.items())))
    # ---- recommendations --------------------------------------------------------------------------------
    sig, info, gap, px = build_signals(X, cfg, start)
    base_m = compute_metrics(pd.DataFrame(simulate(X, sig, start, cfg, px)))
    out["base"] = base_m
    mae_all, mfe_all = d["Max adverse (MAE)"].to_numpy(), d["Max favourable (MFE)"].to_numpy()

    def trial(sl, tg, name, why):
        c2 = {**cfg, "sl_mode": "Custom points", "sl_pts": sig4(sl), "tg_mode": "Custom points", "tg_pts": sig4(tg)}
        m = compute_metrics(pd.DataFrame(simulate(X, sig, start, c2, px)))
        return {"Name": name, "SL type": "Custom points", "SL param": f"{sig4(sl):g}", "Target type": "Custom points", "Target param": f"{sig4(tg):g}",
                "Trades": m["Total trades"], "Accuracy %": m["Accuracy %"], "Net PnL": m["PnL after charges"], "Profit factor": m["Profit factor"],
                "Max DD": m["Max drawdown"], "Expectancy": m["Expectancy"], "Why": why,
                "_ov": {"sb_sl_mode": "Custom points", "sb_sl_pts": float(sig4(sl)), "sb_tg_mode": "Custom points", "sb_tg_pts": float(sig4(tg))}}
    cands = []
    if win.any():
        w_mae = d.loc[win, "Max adverse (MAE)"].to_numpy()
        sl_a = max(float(np.percentile(w_mae, 80)) * 1.1, 0.25 * atr)
    else:
        sl_a = max(float(np.percentile(mae_all, 60)), 0.5 * atr)
    tg_a = max(float(np.percentile(mfe_all, 50)), 0.5 * atr)
    cands.append(("Data-driven: SL covers 80% of winners' dips, target = median favourable run", sl_a, tg_a,
                  "SL = 80th percentile of the winners' adverse excursion × 1.1; target = median MFE of all trades."))
    cands.append(("Tighter risk, 1:2", sl_a, 2 * sl_a, "Same SL, target fixed at twice the risk."))
    for mu in (0.75, 1.0, 1.5):
        for rr in (1.0, 1.5, 2.0, 3.0):
            cands.append((f"ATR {mu:g}× SL, 1:{rr:g}", mu * atr, mu * atr * rr, "ATR multiples."))
    for pc_ in (60, 75, 90):
        for tp_ in (30, 50, 70):
            cands.append((f"MAE p{pc_} / MFE p{tp_}", float(np.percentile(mae_all, pc_)) or 0.5 * atr, float(np.percentile(mfe_all, tp_)) or atr,
                          "Percentiles of the trades' own adverse / favourable excursions."))
    seen, trials = set(), []
    for nm, sl_, tg_, why in cands:
        if sl_ <= 0 or tg_ <= 0 or (sig4(sl_), sig4(tg_)) in seen:
            continue
        seen.add((sig4(sl_), sig4(tg_)))
        try:
            trials.append(trial(sl_, tg_, nm, why))
        except Exception:  # noqa
            continue
    trials = [t for t in trials if t["Trades"] >= max(3, int(0.5 * base_m["Total trades"]))]
    trials.sort(key=lambda t: -t["Net PnL"])
    out["recs"] = trials[:6]
    out["atr"] = atr
    return out


def apply_bt_rec(i):
    D = st.session_state.get("bt_diag") or {}
    rows = D.get("recs") or []
    if i >= len(rows):
        return
    r = rows[i]
    for k, v in r["_ov"].items():
        st.session_state[k] = v
    st.session_state["_applied_msg"] = (f"Applied to sidebar: SL {r['SL type']} {r['SL param']} / Target {r['Target type']} {r['Target param']} "
                                        f"({r['Name']}). Run the backtest again to confirm.")


def apply_bt_diag_opt():
    D = st.session_state.get("bt_diag") or {}
    b = D.get("opt_best")
    if not b:
        return
    for k, v in b["_ov"].items():
        st.session_state[k] = v
    st.session_state["_applied_msg"] = (f"Applied to sidebar: SL {b['SL type']} {b['SL param']} / Target {b['Target type']} {b['Target param']} "
                                        f"(optimiser best). Run the backtest again to confirm.")


def bt_diagnosis_ui(r):
    c = r["cfg"]
    if c["strategy"] == STRADDLE or "full" not in r:
        return
    with st.expander("🩺 Inspect this back-test: SL / target flaws and what would have made it better"):
        st.caption("Replays every trade on the candles (OHLC): how far price went against you (MAE) and for you (MFE) while the position was open, and what it did "
                   f"in the next candles after the exit. From that it lists the flaws of the current SL / target, tests better settings on the same signals and lets "
                   "you apply them to the sidebar.")
        a = st.columns(3)
        W = int(a[0].number_input("Look at this many candles after each exit", min_value=3, value=20, step=1, key="bd_w"))
        with_opt = a[1].checkbox("Also run the full SL × target search (slower)", value=False, key="bd_opt")
        if st.button("🔍 Diagnose", type="primary", key="bd_run"):
            with st.spinner("Replaying trades on the candles…"):
                D = bt_diagnose(r, W)
                if with_opt:
                    prog = st.progress(0.0, text="Searching SL × target combinations…")
                    P = dict(obj="Net PnL", min_tr=max(5, int(0.5 * len(r["tr"]))), oos=30, hold=40, sl_types=BT_SL_DEFAULT, tg_types=BT_TG_DEFAULT,
                             pair_cap=12, max_combos=300, budget=60, top=5)
                    o = bt_optimize(copy.deepcopy(c), P, prog, pre=r["full"])
                    prog.empty()
                    if o.get("rows"):
                        ok = [x for x in o["rows"] if str(x.get("Out-of-sample", "")).startswith("✅")]
                        D["opt_best"] = (ok or o["rows"])[0]
                        D["opt_oos"] = bool(ok)
                st.session_state["bt_diag"] = D
        D = st.session_state.get("bt_diag")
        if not D:
            return
        if D["trades"].empty:
            st.info("No trades to inspect.")
            return
        S = D["stats"]
        m = st.columns(6)
        for cc_, (k_, v_) in zip(m, [("Trades", S["Trades"]), ("Winners", S["Winners"]), ("Losers", S["Losers"]), ("SL exits", S["SL exits"]),
                                     ("Target exits", S["Target exits"]), ("ATR(14)", f"{S['ATR(14) median']:.4g}")]):
            cc_.metric(k_, v_)
        st.markdown("##### What is wrong / right with the current SL and target")
        icon = {"warn": "⚠️", "ok": "✅", "info": "ℹ️"}
        for kind, txt in D["findings"]:
            st.markdown(f"- {icon[kind]} {txt}")
        st.markdown("##### Recommended SL / target (tested on the same signals)")
        b = D["base"]
        base_row = {"Name": "Current sidebar setting", "SL type": c["sl_mode"], "SL param": "", "Target type": c["tg_mode"], "Target param": "",
                    "Trades": b["Total trades"], "Accuracy %": b["Accuracy %"], "Net PnL": b["PnL after charges"], "Profit factor": b["Profit factor"],
                    "Max DD": b["Max drawdown"], "Expectancy": b["Expectancy"], "Why": "baseline"}
        tbl = pd.DataFrame([base_row] + [{k_: v_ for k_, v_ in x.items() if k_ != "_ov"} for x in D["recs"]])
        st.dataframe(style_pnl(tbl, ["Net PnL", "Expectancy"]), hide_index=True, **STRETCH)
        if D["recs"]:
            best = D["recs"][0]
            gain = best["Net PnL"] - b["PnL after charges"]
            st.markdown(f"**Best simple setting: SL {best['SL param']} pts / target {best['Target param']} pts** ({best['Name']}) → net P&L "
                        f"**{best['Net PnL']:,.0f}** vs **{b['PnL after charges']:,.0f}** now ({gain:+,.0f}); accuracy **{best['Accuracy %']:.1f}%** vs {b['Accuracy %']:.1f}%.")
            st.caption("Optimised on the same candles it is shown on (in-sample). Use the hold-out search below, or re-run on another period, before trusting it.")
            lab = {i_: f"{x['Name']} - SL {x['SL param']} / T {x['Target param']} (net {x['Net PnL']:,.0f})" for i_, x in enumerate(D["recs"])}
            p1, p2 = st.columns([3, 1])
            pk = p1.selectbox("Apply to sidebar", list(lab), format_func=lambda i_: lab[i_], key="bd_pick")
            p2.button("⬅ Apply to sidebar", on_click=apply_bt_rec, args=(int(pk),), key="bd_apply")
        else:
            st.info("No simple setting beat the minimum-trades rule - widen the period.")
        ob = D.get("opt_best")
        if ob:
            st.markdown(f"**Full search best{' (also profitable on held-out candles ✅)' if D.get('opt_oos') else ' (⚠ not confirmed on held-out candles)'}:** "
                        f"SL {ob['SL type']} {ob['SL param']} / Target {ob['Target type']} {ob['Target param']} → net P&L **{ob['Net PnL']:,.0f}**, "
                        f"accuracy **{ob['Accuracy %']:.1f}%**, profit factor {ob['Profit factor']}")
            st.button("⬅ Apply full-search best to sidebar", on_click=apply_bt_diag_opt, key="bd_apply_opt")
        d = D["trades"]
        from plotly.subplots import make_subplots  # noqa: F401
        fg = go.Figure()
        for nm, mk, colr in (("Winners", d["Points"] > 0, "#00e676"), ("Losers", d["Points"] <= 0, "#ff5252")):
            q = d[mk]
            fg.add_trace(go.Scatter(x=q["Max adverse (MAE)"], y=q["Max favourable (MFE)"], mode="markers", name=nm, marker=dict(color=colr, size=8, opacity=0.8),
                                    text=q["Entry"], hovertemplate="%{text}<br>MAE %{x:.4g}<br>MFE %{y:.4g}<extra></extra>"))
        if np.isfinite(S["Median SL distance"]):
            fg.add_vline(x=S["Median SL distance"], line=dict(color="#ff5252", dash="dash"), annotation_text="median SL")
        if np.isfinite(S["Median target distance"]):
            fg.add_hline(y=S["Median target distance"], line=dict(color="#00e676", dash="dash"), annotation_text="median target")
        fg.update_layout(template="plotly_dark", height=380, title="Each trade: worst move against (MAE) vs best move for (MFE) while open",
                         xaxis_title="Max adverse excursion (pts)", yaxis_title="Max favourable excursion (pts)", margin=dict(l=10, r=10, t=40, b=10))
        plot(brighten(fg), "bd_scatter")
        show = d.drop(columns=[c_ for c_ in d.columns if c_.startswith("_")])
        st.dataframe(show, hide_index=True, **STRETCH)
        downloads(show, "sl_target_diagnosis_trades", "bd_dl")


def fmt_dur(sec):
    try:
        sec = float(sec)
    except Exception:
        return "-"
    if not np.isfinite(sec):
        return "-"
    if sec < 120:
        return f"{sec:,.0f} s"
    if sec < 7200:
        return f"{sec / 60:,.1f} min"
    return f"{sec / 3600:,.2f} h"


def bt_trade_stats(r, budget=45.0):
    """Per trade: highest / lowest profit reached, average profit / loss while open, time spent in profit / in loss and total time; overall
    averages; then re-tests the SL / target / holding-time window on the same signals and recommends the best."""
    import bisect
    import time as _t
    cfg = copy.deepcopy(r["cfg"])
    df, start = r["full"]
    X = Ctx(df, cfg["tf"], cfg["swing_k"])
    n = X.n
    sec = TF_MIN.get(cfg["tf"], 1) * 60.0
    labs = [fmt_ts(t) for t in X.t]
    tr = r["tr"].reset_index(drop=True)
    rows = []
    for j, t in tr.iterrows():
        sg = 1 if str(t["Side"]).upper().startswith("L") else -1
        e = float(t["Entry Price"])
        i0 = min(bisect.bisect_left(labs, str(t["Entry Time (IST)"])), n - 1)
        d_ = t.get("Duration (s)")
        if d_ is not None and pd.notna(d_):
            nb = max(int(round(float(d_) / sec)), 1)
        else:
            nb = max(min(max(bisect.bisect_left(labs, str(t["Exit Time (IST)"])), i0), n - 1) - i0 + 1, 1)
        i1 = min(i0 + nb - 1, n - 1)
        hh, ll, cc = X.h[i0:i1 + 1], X.l[i0:i1 + 1], X.c[i0:i1 + 1]
        mfe = max(float((hh.max() - e) if sg == 1 else (e - ll.min())), 0.0)
        mae = max(float((e - ll.min()) if sg == 1 else (hh.max() - e)), 0.0)
        u = sg * (cc - e)
        pb, lb = int((u > 0).sum()), int((u < 0).sum())
        rows.append({"#": j + 1, "Entry": str(t["Entry Time (IST)"])[:16], "Side": "LONG" if sg == 1 else "SHORT", "Result (pts)": float(t["Points"]),
                     "Net PnL": float(t["Net PnL"]), "Highest profit (pts)": mfe, "Lowest profit (pts)": -mae,
                     "Avg profit while in profit (pts)": float(u[u > 0].mean()) if pb else 0.0,
                     "Avg loss while in loss (pts)": float(u[u < 0].mean()) if lb else 0.0,
                     "Profit duration (s)": pb * sec, "Loss duration (s)": lb * sec, "Duration (s)": nb * sec, "Exit reason": t["Exit Reason"]})
    d = pd.DataFrame(rows)
    out = {"trades": d, "sec": sec, "recs": [], "findings": [], "key": (len(tr), str(tr["Entry Time (IST)"].iloc[0]) if len(tr) else "",
                                                                       round(float(tr["Net PnL"].sum()), 2) if len(tr) else 0.0)}
    if d.empty:
        return out
    W, Lz = d["Result (pts)"] > 0, d["Result (pts)"] <= 0

    def mean_(s_):
        return float(s_.mean()) if len(s_) else float("nan")
    out["avg"] = {"Average profit (pts / winning trade)": mean_(d.loc[W, "Result (pts)"]), "Average loss (pts / losing trade)": mean_(d.loc[Lz, "Result (pts)"]),
                  "Average net profit (₹ / winner)": mean_(d.loc[W, "Net PnL"]), "Average net loss (₹ / loser)": mean_(d.loc[Lz, "Net PnL"]),
                  "Average profit duration (winners)": mean_(d.loc[W, "Duration (s)"]), "Average loss duration (losers)": mean_(d.loc[Lz, "Duration (s)"]),
                  "Avg time in profit / trade": mean_(d["Profit duration (s)"]), "Avg time in loss / trade": mean_(d["Loss duration (s)"]),
                  "Highest profit reached": float(d["Highest profit (pts)"].max()), "Deepest loss reached": float(d["Lowest profit (pts)"].min())}
    F = out["findings"]
    wd, ld = mean_(d.loc[W, "Duration (s)"]), mean_(d.loc[Lz, "Duration (s)"])
    if np.isfinite(wd) and np.isfinite(ld):
        if ld > 1.3 * wd:
            F.append(("warn", f"Losers stay open **{fmt_dur(ld)}** on average vs **{fmt_dur(wd)}** for winners - slow losers are dragging; a **maximum holding time** around the winners' typical duration would cut them."))
        elif ld < 0.7 * wd:
            F.append(("warn", f"Losers are closed after **{fmt_dur(ld)}** on average but winners need **{fmt_dur(wd)}** - stops fire early; a **minimum holding time** / wider stop may let more trades mature."))
        else:
            F.append(("ok", f"Winners ({fmt_dur(wd)}) and losers ({fmt_dur(ld)}) are open for similar times - duration is not the main flaw."))
    tp, tl = mean_(d["Profit duration (s)"]), mean_(d["Loss duration (s)"])
    F.append(("info", f"On average a trade is in profit for **{fmt_dur(tp)}** and in loss for **{fmt_dur(tl)}** (candle closes vs entry)."))
    a_ = X.atr(14)[start:]
    atr = float(np.nanmedian(a_)) if np.isfinite(a_).any() else float(np.nanmedian(X.h - X.l))
    mae_w = (-d.loc[W, "Lowest profit (pts)"]).to_numpy()
    mfe_all = d["Highest profit (pts)"].to_numpy()
    sl_a = max(float(np.percentile(mae_w, 80)) * 1.1, 0.25 * atr) if len(mae_w) else max(float(np.percentile(-d["Lowest profit (pts)"], 60)), 0.5 * atr)
    tg_a = max(float(np.percentile(mfe_all, 50)), 0.5 * atr)
    out["sl_a"], out["tg_a"], out["atr"] = sl_a, tg_a, atr
    F.append(("info", f"Data-driven SL **{sig4(sl_a):g} pts** (covers 80% of the winners' dips ×1.1) and target **{sig4(tg_a):g} pts** (median best run of all trades)."))
    sig, info, gap, px = build_signals(X, cfg, start)
    base = r["m"]
    base_n = max(3, int(0.5 * base["Total trades"]))
    dsec = d["Duration (s)"].to_numpy()
    mins = [0.0, sec, 2 * sec]
    maxs = sorted({float(np.ceil(np.percentile(dsec, q) / sec) * sec) for q in (50, 75, 90, 100)} | {float(np.ceil(np.percentile(d.loc[W, "Duration (s)"], 75) / sec) * sec) if W.any() else 0.0})
    maxs = [m for m in maxs if 0 < m <= 100000]
    can_dur = sec <= 100000 and bool(maxs)
    if not can_dur:
        F.append(("info", "Candles are longer than 100 000 s, so a seconds-based holding window cannot be applied on this timeframe."))
    pairs = [("Current SL / target", None, None), ("Data-driven SL + target", sl_a, tg_a), ("Data-driven SL, 1:2", sl_a, 2 * sl_a)]
    t0, res, seen = _t.time(), [], set()
    for nm, sl_, tg_ in pairs:
        opts = [(False, 0.0, 0.0)] + ([(True, lo, hi) for lo in mins for hi in maxs if hi > lo] if can_dur else [])
        for on, lo, hi in opts:
            if _t.time() - t0 > budget:
                break
            key = (nm, on, lo, hi)
            if key in seen or (sl_ is None and not on):
                continue
            seen.add(key)
            c2 = dict(cfg)
            ov = {}
            if sl_ is not None:
                c2.update(sl_mode="Custom points", sl_pts=sig4(sl_), tg_mode="Custom points", tg_pts=sig4(tg_))
                ov.update({"sb_sl_mode": "Custom points", "sb_sl_pts": float(sig4(sl_)), "sb_tg_mode": "Custom points", "sb_tg_pts": float(sig4(tg_))})
            if on:
                c2["dur"] = {"on": True, "min": int(lo), "max": int(hi)}
                ov.update({"sb_dur": True, "sb_dur_min": int(lo), "sb_dur_max": int(hi)})
            else:
                c2["dur"] = {"on": False, "min": 0, "max": 0}
            try:
                m = compute_metrics(pd.DataFrame(simulate(X, sig, start, c2, px)))
            except Exception:  # noqa
                continue
            if m["Total trades"] < base_n:
                continue
            res.append({"Name": nm, "SL (pts)": (f"{sig4(sl_):g}" if sl_ is not None else "current"), "Target (pts)": (f"{sig4(tg_):g}" if sl_ is not None else "current"),
                        "Min s": int(lo) if on else None, "Max s": int(hi) if on else None, "Trades": m["Total trades"], "Accuracy %": m["Accuracy %"],
                        "Net PnL": m["PnL after charges"], "Profit factor": m["Profit factor"], "Max DD": m["Max drawdown"], "Expectancy": m["Expectancy"], "_ov": ov})
    res.sort(key=lambda x: -x["Net PnL"])
    out["recs"] = res[:8]
    out["base"] = base
    out["partial"] = _t.time() - t0 > budget
    return out


def apply_bt_dur(i):
    D = st.session_state.get("bt_ts") or {}
    rows = D.get("recs") or []
    if i >= len(rows):
        return
    x = rows[i]
    for k, v in x["_ov"].items():
        st.session_state[k] = v
    bits = []
    if "sb_sl_pts" in x["_ov"]:
        bits.append(f"SL {x['SL (pts)']} / target {x['Target (pts)']} pts")
    if x["_ov"].get("sb_dur"):
        bits.append(f"duration enabled: min {x['Min s']} s, max {x['Max s']} s")
    st.session_state["_applied_msg"] = "Applied to sidebar: " + "; ".join(bits) + ". Run the backtest again to confirm."


def bt_trade_ui(r):
    c = r["cfg"]
    if c["strategy"] == STRADDLE or "full" not in r or r["tr"] is None or len(r["tr"]) == 0:
        return
    with st.expander("📈 Trade profit / loss & duration analysis - recommend SL, target and time in trade"):
        st.caption("For every trade: the highest and lowest profit it reached, how long it was in profit and in loss, and its average profit / loss while open "
                   "(candle closes vs entry). Then SL, target and a minimum / maximum holding time are re-tested on the same signals.")
        if st.button("📊 Analyse trades", type="primary", key="bts_run"):
            with st.spinner("Measuring trades and testing SL / target / duration windows…"):
                st.session_state["bt_ts"] = bt_trade_stats(r)
        D = st.session_state.get("bt_ts")
        if not D or D.get("key") != (len(r["tr"]), str(r["tr"]["Entry Time (IST)"].iloc[0]), round(float(r["tr"]["Net PnL"].sum()), 2)):
            st.info("Press **Analyse trades** for this back-test.")
            return
        d = D["trades"]
        if d.empty:
            return
        A = D["avg"]
        st.markdown("##### Overall averages")
        m1 = st.columns(4)
        m1[0].metric("Avg profit / winner (pts)", f"{A['Average profit (pts / winning trade)']:,.2f}")
        m1[1].metric("Avg loss / loser (pts)", f"{A['Average loss (pts / losing trade)']:,.2f}")
        m1[2].metric("Avg profit duration", fmt_dur(A["Average profit duration (winners)"]))
        m1[3].metric("Avg loss duration", fmt_dur(A["Average loss duration (losers)"]))
        m2 = st.columns(4)
        m2[0].metric("Avg net ₹ / winner", f"{A['Average net profit (₹ / winner)']:,.0f}")
        m2[1].metric("Avg net ₹ / loser", f"{A['Average net loss (₹ / loser)']:,.0f}")
        m2[2].metric("Avg time in profit / trade", fmt_dur(A["Avg time in profit / trade"]))
        m2[3].metric("Avg time in loss / trade", fmt_dur(A["Avg time in loss / trade"]))
        icon = {"warn": "⚠️", "ok": "✅", "info": "ℹ️"}
        for kind, txt in D["findings"]:
            st.markdown(f"- {icon[kind]} {txt}")
        x = d["#"]
        f1 = go.Figure()
        f1.add_trace(go.Scatter(x=x, y=d["Highest profit (pts)"], mode="lines+markers", name="Highest profit", line=dict(color="#00e676", width=2)))
        f1.add_trace(go.Scatter(x=x, y=d["Lowest profit (pts)"], mode="lines+markers", name="Lowest profit (deepest loss)", line=dict(color="#ff5252", width=2)))
        f1.add_trace(go.Scatter(x=x, y=d["Result (pts)"], mode="lines", name="Final result", line=dict(color="#ffffff", width=1, dash="dot")))
        f1.add_hline(y=0, line=dict(color="#888", width=1))
        f1.update_layout(template="plotly_dark", height=360, title="Each trade: highest profit and lowest profit reached (points)", xaxis_title="Trade #",
                         yaxis_title="Points vs entry", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.1, x=0))
        plot(brighten(f1), "bts_f1")
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=x, y=d["Profit duration (s)"], mode="lines+markers", name="Time in profit (s)", line=dict(color="#00e676", width=2)))
        f2.add_trace(go.Scatter(x=x, y=d["Loss duration (s)"], mode="lines+markers", name="Time in loss (s)", line=dict(color="#ff5252", width=2)))
        f2.add_trace(go.Scatter(x=x, y=d["Duration (s)"], mode="lines", name="Total duration (s)", line=dict(color="#4aa3ff", width=1, dash="dot")))
        f2.update_layout(template="plotly_dark", height=360, title="Each trade: profit duration and loss duration (seconds in market)", xaxis_title="Trade #",
                         yaxis_title="Seconds", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.1, x=0))
        plot(brighten(f2), "bts_f2")
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=x, y=d["Avg profit while in profit (pts)"], mode="lines+markers", name="Avg profit while in profit", line=dict(color="#00e676", width=2)))
        f3.add_trace(go.Scatter(x=x, y=d["Avg loss while in loss (pts)"], mode="lines+markers", name="Avg loss while in loss", line=dict(color="#ff5252", width=2)))
        f3.add_hline(y=0, line=dict(color="#888", width=1))
        f3.update_layout(template="plotly_dark", height=340, title="Each trade: average profit / average loss while the trade was open (points)", xaxis_title="Trade #",
                         yaxis_title="Points vs entry", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.1, x=0))
        plot(brighten(f3), "bts_f3")
        st.markdown("##### Recommended SL / target / time in trade (tested on the same signals)")
        b = D["base"]
        base_row = {"Name": "Current sidebar setting", "SL (pts)": "current", "Target (pts)": "current", "Min s": None, "Max s": None, "Trades": b["Total trades"],
                    "Accuracy %": b["Accuracy %"], "Net PnL": b["PnL after charges"], "Profit factor": b["Profit factor"], "Max DD": b["Max drawdown"], "Expectancy": b["Expectancy"]}
        if D["recs"]:
            tbl = pd.DataFrame([base_row] + [{k_: v_ for k_, v_ in z.items() if k_ != "_ov"} for z in D["recs"]])
            st.dataframe(style_pnl(tbl, ["Net PnL", "Expectancy"]), hide_index=True, **STRETCH)
            best = D["recs"][0]
            txt = f"**Best: SL {best['SL (pts)']} / target {best['Target (pts)']} pts"
            if best["Min s"] is not None:
                txt += f", stay in the trade at least {best['Min s']} s and at most {best['Max s']} s"
            st.markdown(txt + f"** → net P&L **{best['Net PnL']:,.0f}** vs **{b['PnL after charges']:,.0f}** now; accuracy **{best['Accuracy %']:.1f}%** vs {b['Accuracy %']:.1f}%.")
            st.caption("Tested on the same candles it is shown on (in-sample) and at candle resolution - confirm on another period before trusting it."
                       + (" The search stopped early (time budget)." if D.get("partial") else ""))
            lab = {i_: f"{z['Name']} - SL {z['SL (pts)']} / T {z['Target (pts)']}" + (f" / {z['Min s']}-{z['Max s']} s" if z["Min s"] is not None else "") + f" (net {z['Net PnL']:,.0f})"
                   for i_, z in enumerate(D["recs"])}
            p1, p2 = st.columns([3, 1])
            pk = p1.selectbox("Apply to sidebar", list(lab), format_func=lambda i_: lab[i_], key="bts_pick")
            p2.button("⬅ Apply to sidebar", on_click=apply_bt_dur, args=(int(pk),), key="bts_apply")
            st.caption("Applying also ticks the duration checkbox if it was off.")
        else:
            st.info("No tested setting kept enough trades - widen the period.")
        show = d.copy()
        st.dataframe(show, hide_index=True, **STRETCH)
        downloads(show, "trade_profit_loss_duration", "bts_dl")


def tab_backtest(cfg):
    st.subheader("🧪 Backtesting")
    st.dataframe(pd.DataFrame([cfg_summary(cfg)]), hide_index=True, **STRETCH)
    if cfg["strategy"] == STRADDLE:
        st.info("Straddle / Strangle back-test: **BUY CE + BUY PE** at the next candle's open, priced with a **Black-Scholes premium model** driven by "
                "the underlying (time decay included, constant IV = your value or realised volatility, no skew, no bid-ask). SL / target are in "
                "premium points; both legs are squared off at expiry. Real option prices will differ - treat it as a model study, not a P&L record.")
    st.caption("Rules: signal on candle N → entry at N+1 open · long: low vs SL first, then high vs target · "
               "short: high vs SL first, then low vs target (conservative, no tick data).")
    if st.button("▶ Run backtest", type="primary", key="bt_run"):
        with st.spinner("Fetching data (0.3 s throttled) and testing…"):
            st.session_state["bt"] = run_backtest(copy.deepcopy(cfg))
    bt_optimizer_ui(cfg)
    r = st.session_state.get("bt")
    if not r:
        return
    if "error" in r:
        st.error(f"Could not run backtest: {r['error']}")
        return
    c = r["cfg"]
    if r["msg"]:
        st.info(r["msg"])
    for w in dict.fromkeys(r["warn"]):
        st.warning(w)
    st.success(f"{c['sym']} · {c['tf']} · {c['period']} · {c['strategy']} — {r['bars']} candles tested "
               f"({r['warm']} warm-up candles used for indicators)")
    if c["sl_mode"] in ("Custom points",) and "/" in c["sym"]:
        st.warning("Ratio tickers trade in tiny numbers - use percentage / ATR based SL & targets.")
    st.markdown("#### Summary")
    if r["m"]["Total trades"]:
        st.markdown(f"**Probability of profit (historical win rate of this strategy): {r['m']['Accuracy %']:.1f}%** "
                    f"· {r['m']['Winning trades']} winners of {r['m']['Total trades']} trades")
    show_metrics(r["m"])
    st.markdown("#### Trades")
    if len(r["tr"]):
        show_cols = ["Entry Time (IST)", "Exit Time (IST)", "Recommendation", "Entry Price", "Exit Price", "SL Price",
                     "Target Price", "Signal Candle Open", "Signal Candle High", "Signal Candle Low",
                     "Signal Candle Close", "Points", "Return %", "Net Return %", "Qty", "Adds", "Leg", "Strike", "Spot at entry", "PnL", "Charges", "Net PnL", "Exit Reason"]
        if not c["scale"]["on"]:
            show_cols = [x for x in show_cols if x not in ("Qty", "Adds")]
        show_cols = [x for x in show_cols if x in r["tr"].columns]
        st.dataframe(style_pnl(r["tr"][show_cols], ["Points", "Return %", "Net Return %", "PnL", "Net PnL"]), hide_index=True, **STRETCH)
        downloads(r["tr"], f"backtest_{slug(c['sym'])}_{c['tf']}", "bt")
        returns_section(r["tr"], "bt", "📈 Returns")
    else:
        st.info("No trades were generated for this configuration.")
    st.markdown("#### Chart")
    ex = r["extras"]
    names = ["Ratio"] + ([ex["t1"][0], ex["t2"][0]] if ex else [])
    figs = [(candle_fig(r["df"], r["ov"], f"{c['sym']} ({c['tf']})", c["sym"], c["tf"], trades=None if c["strategy"] == STRADDLE else r["tr"], uirev="bt"),
             c["sym"], r["df"])]
    if ex:
        for k in ("t1", "t2"):
            nm, d, ov = ex[k]
            figs.append((candle_fig(d, ov, f"{nm} ({c['tf']})", nm, c["tf"], height=380, uirev=f"bt{k}"), nm, d))
    for i, (f, nm_, d_) in enumerate(figs):
        plot(f, f"bt_chart_{i}", ns="bt_", sym=nm_, df=d_, tf=c["tf"], k=c.get("swing_k"),
             info={**{k_: str(v_) for k_, v_ in cfg_summary(c).items()}, **{k_: fmtv(v_) for k_, v_ in list(r["m"].items())[:14]}} if i == 0 else None,
             table=r["tr"][["Entry Time (IST)", "Side", "Entry Price", "Exit Price", "Points", "Net PnL", "Exit Reason"]].tail(25) if i == 0 and len(r["tr"]) else None)
    bt_diagnosis_ui(r)
    bt_trade_ui(r)


# ----------------------------------------------------------------------------
# Live trading
# ----------------------------------------------------------------------------
def live_state():
    if "live" not in st.session_state:
        st.session_state["live"] = dict(running=False, pos=None, pos2=None, trades=[], log=[], last_sig_ts=None, ltp=None, err=None,
                                        cfg=None, armed={}, fired=False, last_tick=None, view=None, warn=[], stale=False,
                                        ids=None, order_log=[], started=None, first=True, gap={}, info={}, sig_age=None)
    L = st.session_state["live"]
    L.setdefault("pos2", None)
    return L


def live_positions(L):
    return [p for p in (L["pos"], L.get("pos2")) if p]


def logmsg(L, txt):
    L["log"].append(f"{pd.Timestamp.now(tz=IST).strftime('%H:%M:%S')}  {txt}")
    L["log"] = L["log"][-60:]


def straddle_ready(cfg):
    if cfg["strategy"] != STRADDLE:
        return None
    return None            # works on any ticker: real Dhan option orders only when Dhan orders + an options segment are on, else paper legs


def cb_start(cfg):
    L = live_state()
    if L["running"]:
        return
    bad = straddle_ready(cfg)
    if bad:
        L["err"] = bad
        logmsg(L, bad)
        return
    L.update(running=True, skip_left=0, skip_n=0, skip_refire=None, cfg=copy.deepcopy(cfg), last_sig_ts=None, armed={}, fired=False, err=None, first=True,
             started=pd.Timestamp.now(tz=IST), pos=None, pos2=None, st=None)
    if cfg["strategy"] == STRADDLE:
        L["cfg"]["prem_native"] = True
    logmsg(L, f"Live started: {cfg['sym']} {cfg['tf']} {cfg['strategy']}")
    if cfg["strategy"] == STRADDLE and (not cfg["dhan_orders"] or "options" not in cfg["segment"]):
        L["cfg"]["dhan_orders"] = False
        logmsg(L, "Straddle runs as PAPER legs: BUY CE + BUY PE, both priced with a Black-Scholes premium model driven by the live underlying "
                  "(P&L = sum of both legs); no Dhan orders are sent. Enable Dhan orders + an options segment for real option orders "
                  "(then the real option LTP is used).")


def st_cycle_total(L):
    """Combined gross PnL of the current straddle / strangle cycle: legs already closed + open legs at their last premium."""
    cy = L.setdefault("cyc", {"closed": 0.0, "hi": 0.0, "lo": 0.0, "recs": []})
    tot = cy["closed"]
    for sl_ in ("pos", "pos2"):
        p = L.get(sl_)
        if p and p.get("leg"):
            tot += pos_pnl(p, float(p.get("px", L["ltp"])))[0]
    cy["hi"], cy["lo"] = max(cy["hi"], tot), min(cy["lo"], tot)
    return tot


SKIP_MODES = ["Option 1 - skip X trades after a profit, Y trades after a loss", "Option 2 - skip N trades after every profit trade"]


GL_BASIS = ["PnL (₹)", "Points"]


def gl_rule():
    """Settings of the profit / loss give-back exit from the Live tab, or None when it is off."""
    ss = st.session_state
    if not ss.get("lv_gl_on"):
        return None
    return dict(basis=ss.get("lv_gl_basis", GL_BASIS[0]), pp_on=bool(ss.get("lv_gl_pp_on", True)), pp=float(ss.get("lv_gl_pp", 50.0)),
                pa_on=bool(ss.get("lv_gl_pa_on", True)), pa=float(ss.get("lv_gl_pa", 500.0)),
                lp_on=bool(ss.get("lv_gl_lp_on", True)), lp=float(ss.get("lv_gl_lp", 50.0)),
                la_on=bool(ss.get("lv_gl_la_on", True)), la=float(ss.get("lv_gl_la", 500.0)),
                arm_p=float(ss.get("lv_gl_arm_p", 0.0)), arm_l=float(ss.get("lv_gl_arm_l", 0.0)))


def _gl_upd(d, v):
    d["hi"] = v if d.get("hi") is None else max(d["hi"], v)                      # highest value (best profit)
    d["lo"] = v if d.get("lo") is None else min(d["lo"], v)                      # lowest value (worst loss)
    if v > 0:
        d["pmin"] = v if d.get("pmin") is None else min(d["pmin"], v)            # lowest profit seen
        d["lmin"] = None                                                         # a new loss episode starts at the next loss
    elif v < 0:
        d["nmax"] = v if d.get("nmax") is None else max(d["nmax"], v)            # lowest loss seen (closest to zero)
        d["lmin"] = -v if d.get("lmin") is None else min(d["lmin"], -v)          # smallest loss of the CURRENT loss episode
    else:
        d["lmin"] = None


def gl_update(E, g, pts, q):
    """Track highest / lowest profit and loss (₹ and points) of an open position; restarts when the quantity changes (add / partial exit)."""
    if E.get("q") != q:
        E.clear()
        E["q"] = q
    _gl_upd(E.setdefault("g", {}), g)
    _gl_upd(E.setdefault("p", {}), pts)


def gl_reason(E, g, pts, R):
    """Why the give-back rules say 'exit now' (text), or None."""
    k, v, unit = ("g", g, "₹") if R["basis"] == GL_BASIS[0] else ("p", pts, "pts")
    d = E.get(k) or {}
    hi, lm = d.get("hi"), d.get("lmin")
    if hi is not None and hi > 0 and hi >= R["arm_p"] and v < hi:
        drop = hi - v
        if R["pp_on"] and drop / hi * 100 >= R["pp"]:
            return f"Profit fell {drop / hi * 100:.1f}% from its peak ({unit} {hi:,.2f} -> {v:,.2f})"
        if R["pa_on"] and drop >= R["pa"]:
            return f"Profit fell {unit} {drop:,.2f} from its peak ({hi:,.2f} -> {v:,.2f})"
    if v < 0 and lm is not None and lm > 0 and lm >= R["arm_l"]:
        wid = -v - lm
        if wid > 0 and R["lp_on"] and wid / lm * 100 >= R["lp"]:
            return f"Loss grew {wid / lm * 100:.1f}% from its lowest ({unit} {lm:,.2f} -> {-v:,.2f})"
        if wid > 0 and R["la_on"] and wid >= R["la"]:
            return f"Loss grew {unit} {wid:,.2f} from its lowest ({lm:,.2f} -> {-v:,.2f})"
    return None


def gl_fields(E):
    """History columns from a position's tracked extremes."""
    g, p = E.get("g") or {}, E.get("p") or {}
    r = lambda x: None if x is None else round(float(x), 2)  # noqa
    return {"Highest Profit": r(max(g["hi"], 0.0) if g.get("hi") is not None else None), "Lowest Profit": r(g.get("pmin")),
            "Highest Loss": r(min(g["lo"], 0.0) if g.get("lo") is not None else None), "Lowest Loss": r(g.get("nmax")),
            "Highest Points": r(p.get("hi")), "Lowest Points": r(p.get("lo"))}


def skip_rule():
    """(skip after a profit, skip after a loss) from the Live tab's 'skip trades' settings, or None when the filter is off."""
    ss = st.session_state
    if not ss.get("lv_skip_on"):
        return None
    if str(ss.get("lv_skip_mode", SKIP_MODES[0])).startswith("Option 2"):
        return int(ss.get("lv_skip_n", 1)), 0
    return int(ss.get("lv_skip_a", 1)), int(ss.get("lv_skip_b", 0))


def skip_active(cfg):
    """Live trading with real Dhan orders (paper mode only when the extra tick-box is on)."""
    return skip_rule() is not None and (bool(cfg.get("dhan_orders")) or bool(st.session_state.get("lv_skip_paper")))


def skip_outcome(L, net):
    """A trade just finished (net PnL): decide how many of the next trades are skipped."""
    r = skip_rule()
    L["skip_left"] = 0
    if r is not None:
        L["skip_left"] = r[0] if net > 0 else r[1]
        if L["skip_left"] > 0:
            logmsg(L, f"Skip filter: last trade {'profit' if net > 0 else 'loss'} ({net:+,.2f}) -> the next {L['skip_left']} trade(s) will be skipped")


def skip_gate(L, cfg, X, i):
    """True = do not take this strategy signal (counts as one skipped trade)."""
    if not skip_active(cfg) or L.get("skip_left", 0) <= 0:
        return False
    L["skip_left"] -= 1
    L["skip_n"] = L.get("skip_n", 0) + 1
    L["skip_refire"] = X.t[i] if cfg["sp"].get(cfg["strategy"], {}).get("repeat") else None
    logmsg(L, f"Trade SKIPPED by the skip filter ({L['skip_left']} more to skip)")
    alert_push("level", f"{cfg['sym']}: trade skipped by the skip filter ({L['skip_left']} left)")
    return True


def st_avg_now(L):
    ps = [L[x] for x in ("pos", "pos2") if L.get(x) and L[x].get("leg")]
    q = sum(p["qty"] for p in ps)
    return (sum(float(p.get("px", p["entry"])) * p["qty"] for p in ps) / q) if q else None


def st_avg_init(L, cfg):
    """Fix the entry average of the straddle / strangle and, in average mode, take the per-leg SL / target away from the legs."""
    ps = [L[x] for x in ("pos", "pos2") if L.get(x) and L[x].get("leg")]
    L["cyc"] = {"closed": 0.0, "hi": 0.0, "lo": 0.0, "recs": []}
    L["avg"] = None
    if not ps:
        return
    q = sum(p["qty"] for p in ps)
    cost = sum(p["entry"] * p["qty"] for p in ps)
    L["cyc"]["cost"] = cost
    P = cfg["sp"][STRADDLE]
    L["avg"] = {"entry": cost / q, "peak": cost / q, "sl": None, "tgt": None, "tgt_disp": False, "on": bool(P.get("avg_on"))}
    if P.get("avg_on"):
        for p in ps:
            p.update(sl=None, tgt=None, init_sl=None, init_tgt=None, tgt_disp=False, avgmode=True)
        st_avg_levels(L, cfg, cost / q)


def st_avg_levels(L, cfg, a):
    """Recompute the average-price SL / target for the current average premium a."""
    A, P = L["avg"], cfg["sp"][STRADDLE]
    e = A["entry"]
    A["peak"] = max(A["peak"], a)
    m = P["avg_sl_mode"]
    if m == "Fixed points":
        sl = e - P["avg_sl_pts"]
    elif m == "Fixed percentage":
        sl = e * (1 - P["avg_sl_pct"] / 100.0)
    elif m.startswith("Trailing SL (points"):
        sl = A["peak"] - P["avg_sl_pts"]
    elif "smooth" in m:
        sl = e - P["avg_sl_pts"]
        if A["peak"] >= e + P["avg_step_l"] - 1e-9:                # activated once the average gains L points; then SL = peak - K, point for point
            sl = max(sl, A["peak"] - P["avg_step_k"])
    else:
        sl = e - P["avg_sl_pts"]
        n_ = math.floor((A["peak"] - e) / P["avg_step_l"] + 1e-9) if A["peak"] > e else 0
        if n_ >= 1:
            sl = max(sl, e + n_ * P["avg_step_l"] - P["avg_step_k"])
    A["sl"] = sl if A["sl"] is None else max(A["sl"], sl)          # an SL never loosens
    t = P["avg_tg_mode"]
    A["tgt_disp"] = t.startswith("Trailing")
    A["tgt"] = (e + P["avg_tg_pts"]) if t == "Fixed points" else e * (1 + P["avg_tg_pct"] / 100.0) if t == "Fixed percentage" else A["peak"] + P["avg_tg_trail"]


def st_cycle_check(L, cfg):
    """Track the highest / lowest combined PnL and apply the optional combined profit / loss exit."""
    if not live_positions(L):
        return
    tot = st_cycle_total(L)
    P = cfg["sp"][STRADDLE]
    A, why = L.get("avg"), None
    if A and A.get("on") and P.get("avg_on"):
        ps_ = [L[x] for x in ("pos", "pos2") if L.get(x) and L[x].get("leg")]
        a = st_avg_now(L)
        if len(ps_) == 2 and a is not None:
            st_avg_levels(L, cfg, a)
            if a <= A["sl"]:
                why = f"Straddle average SL hit (avg {a:,.2f} <= {A['sl']:,.2f})"
            elif A["tgt"] is not None and not A["tgt_disp"] and a >= A["tgt"]:
                why = f"Straddle average target hit (avg {a:,.2f} >= {A['tgt']:,.2f})"
    R_ = gl_rule()
    gl_update(L["cyc"].setdefault("ext", {}), tot, tot, sum(x["qty"] for x in (L.get("pos"), L.get("pos2")) if x))
    if why is None and R_:
        why = gl_reason(L["cyc"]["ext"], tot, tot, R_)
        why = ("Give-back exit (combined): " + why) if why else None
    if why is None and P.get("pnl_on"):
        if P.get("loss_on", True) and tot <= -abs(float(P.get("loss_amt", 1000.0))):
            why = f"Straddle PnL loss limit (-{abs(float(P.get('loss_amt', 1000.0))):,.0f})"
        elif P.get("prof_on", True) and tot >= float(P.get("prof_amt", 2000.0)):
            why = f"Straddle PnL profit target (+{float(P.get('prof_amt', 2000.0)):,.0f})"
    if why:
        for sl_ in ("pos", "pos2"):
            p = L.get(sl_)
            if p:
                close_position(L, float(p.get("px", L["ltp"])), why, sl_)


def close_position(L, price, reason, slot="pos"):
    cfg, p = L["cfg"], L.get(slot)
    if not p or cfg is None:
        return
    if cfg["dhan_orders"] and p.get("order"):
        res = dhan_order_leg(cfg, p.get("oside", p["side"]), price, False, info=p["order"], qty=p["qty"])
        L["order_log"].append({"when": fmt_ts(pd.Timestamp.now(tz=IST)), "leg": "EXIT", **{k: res.get(k) for k in ("ok", "resp")}})
    now = pd.Timestamp.now(tz=IST)
    rec = make_record(cfg, p, price, now, reason)
    rec.update({"Ticker": cfg["sym"], "Timeframe": cfg["tf"], "Strategy": cfg["strategy"],
                "Leg": (p.get("leg") or ("CE" if p["side"] == 1 else "PE")) if cfg["strategy"] == STRADDLE else "",
                "Duration": str(now - pd.Timestamp(p["t_entry"])).split(".")[0]})
    rec["Entry Time (IST)"] = fmt_ts(p["t_entry"])
    rec["Duration (s)"] = round(mkt_seconds(p["t_entry"], now, cfg["sym"]), 1)
    if p.get("leg"):
        rec["Recommendation"] = f"BUY {p['leg']}"
        rec["Strike"] = (L.get("st") or {}).get("K", {}).get(p["leg"])
        _g0 = pos_pnl(p, price)[0]
        rec["Highest PnL"] = round(max(p.get("pk", _g0), _g0), 2)
        rec["Lowest PnL"] = round(min(p.get("tr", _g0), _g0), 2)
        cy = L.setdefault("cyc", {"closed": 0.0, "hi": 0.0, "lo": 0.0, "recs": []})
        cy["closed"] += float(rec["PnL"])
        _keep = L[slot]
        L[slot] = None
        st_cycle_total(L)
        L[slot] = _keep
        cy["recs"].append(rec)
        for r_ in cy["recs"]:
            r_["Combined Highest PnL"], r_["Combined Lowest PnL"] = round(cy["hi"], 2), round(cy["lo"], 2)
    rec.update(gl_fields(p.get("ext") or {}))
    L["trades"].append(rec)
    L[slot] = None
    if not p.get("leg"):
        skip_outcome(L, float(rec["Net PnL"]))
    elif not live_positions(L):
        skip_outcome(L, sum(float(r_["Net PnL"]) for r_ in L["cyc"]["recs"]))
    if p.get("leg") and not live_positions(L):
        L["cyc"] = {"closed": 0.0, "hi": 0.0, "lo": 0.0, "recs": []}
        L["avg"] = None
    if not live_positions(L) and cfg["sp"].get(cfg["strategy"], {}).get("repeat"):
        L["fired"] = False
    logmsg(L, f"EXIT {rec['Recommendation']} @ {rec['Exit Price']} ({reason}) pts={rec['Points']} net={rec['Net PnL']}")
    _rs = str(reason).lower()
    alert_push("sl" if ("sl" in _rs or "stop" in _rs) else "target" if "target" in _rs or "tgt" in _rs else "level",
               f"EXIT {cfg['sym']} - {reason} @ {rec['Exit Price']} (net {rec['Net PnL']})")
    for m in notify(cfg, f"EXIT {cfg['sym']} - {reason}", f"{rec['Recommendation']} entry {rec['Entry Price']} exit {rec['Exit Price']} "
                                                          f"points {rec['Points']} net PnL {rec['Net PnL']}"):
        logmsg(L, m)


def cb_stop():
    L = live_state()
    for slot in ("pos", "pos2"):
        if L[slot] and L["ltp"] is not None:
            close_position(L, L[slot].get("px", L["ltp"]) if L[slot].get("leg") else L["ltp"], "Stopped by user", slot)
    L["running"] = False
    logmsg(L, "Live stopped")


def cb_square():
    L = live_state()
    for slot in ("pos", "pos2"):
        if L[slot] and L["ltp"] is not None:
            close_position(L, L[slot].get("px", L["ltp"]) if L[slot].get("leg") else L["ltp"], "Manual square-off", slot)


def st_prem_now(L, leg, spot, now):
    """Model premium of one straddle leg at this instant."""
    s_ = L["st"]
    T = (s_["exp"] - now).total_seconds() / (365.0 * 86400.0)
    c, p = bs_straddle(spot, s_["K"][leg], T, s_["iv"], s_["r"])
    return float(c if leg == "CE" else p)


def st_chain_price(L, leg):
    s_ = L.get("st") or {}
    ch = s_.get("chain")
    if ch is None or not len(ch):
        return None
    r = ch[(ch["strike"] == s_["K"][leg]) & (ch["side"] == leg)]
    return float(r["ltp"].iloc[0]) if len(r) and float(r["ltp"].iloc[0]) > 0 else None


def st_refresh_chain(L, cfg):
    """Real option prices from the Dhan option chain (≥3 s apart) - used for paper AND live trading whenever Dhan credentials are present."""
    s_ = L.get("st") or {}
    dh = s_.get("dh")
    now = pd.Timestamp.now(tz=IST)
    if not dh or (s_.get("chain_ts") is not None and (now - s_["chain_ts"]).total_seconds() < 3.0):
        return
    spot, df, err = zh_chain(cfg["creds"], dh[0], dh[1], dh[2])
    s_["chain_ts"] = now
    if df is not None:
        s_["chain"], s_["msg"] = df, ""
    else:
        s_["msg"] = f"option chain unavailable ({err}) - using the model premium"


def st_px(L, cfg, pos, spot, now):
    """Price of a straddle leg: real option LTP (Dhan order LTP, else Dhan chain), else the Black-Scholes model premium."""
    if cfg["dhan_orders"] and pos.get("order"):
        v = dhan_ltp(cfg["creds"], pos["order"]["seg"], pos["order"]["secid"])
        if v:
            pos["src"] = "Dhan LTP"
            return float(v)
    v = st_chain_price(L, pos["leg"])
    if v:
        pos["src"] = "Dhan chain"
        return v
    pos["src"] = "model"
    return st_prem_now(L, pos["leg"], spot, now)


def st_open(L, cfg, X, spot, now):
    P = cfg["sp"][STRADDLE]
    kc, kp = st_strikes(cfg["sym"], spot, P)
    exp_dt = st_expiry_dt(cfg["sym"], now, P)
    iv = st_iv(X, P, X.n - 1, cfg["sym"], now)
    s_ = {"K": {"CE": kc, "PE": kp}, "exp": exp_dt, "iv": iv, "r": P["rate"] / 100.0, "src": "model (Black-Scholes)", "chain": None, "msg": ""}
    c_ = cfg["creds"]
    if c_.get("client_id") and c_.get("token"):
        res = dhan_resolve_underlying(cfg["sym"])
        if res:
            sid, seg, _ = res
            exps, err = zh_expiries(c_, sid, seg)
            today = now.strftime("%Y-%m-%d")
            fut = sorted(e for e in exps if str(e) >= today)
            if fut:
                pick = str(fut[1] if (P.get("exp_next") and len(fut) > 1) else fut[0])
                sp_, ch, err2 = zh_chain(c_, sid, seg, pick)
                if ch is not None and len(ch):
                    stk = sorted(ch["strike"].unique())
                    ia = int(np.argmin([abs(k - spot) for k in stk]))
                    k_ = int(P["otm"]) if str(P["kind"]).startswith("Strangle") else 0
                    kc, kp = stk[min(ia + k_, len(stk) - 1)], stk[max(ia - k_, 0)]
                    ivs = [float(ch[(ch["strike"] == kc) & (ch["side"] == "CE")]["iv"].iloc[0]), float(ch[(ch["strike"] == kp) & (ch["side"] == "PE")]["iv"].iloc[0])]
                    ivs = [v for v in ivs if v > 0]
                    s_.update(K={"CE": kc, "PE": kp}, exp=pd.Timestamp(pick).tz_localize(IST) + pd.Timedelta(hours=15, minutes=30),
                              iv=(float(np.mean(ivs)) / 100.0 if ivs else iv), dh=(sid, seg, pick), chain=ch, chain_ts=now,
                              src=f"Dhan option chain (expiry {pick})")
                else:
                    s_["msg"] = f"option chain unavailable ({err2}) - using the model premium"
            else:
                s_["msg"] = f"no Dhan expiry found ({err or 'empty list'}) - using the model premium"
    L["st"] = s_


def live_enter(L, cfg, X, side, ltp, i_sig, slot="pos", leg=None):
    now = pd.Timestamp.now(tz=IST)
    qty = cfg["dhan"]["qty"] if cfg["dhan_orders"] else cfg["qty"]
    spot, Xe, side_px = ltp, X, ltp
    if leg:                                            # straddle leg: LONG premium of the CE / PE
        s_ = L["st"]
        Xe = st_leg_ctx(X, cfg, leg, s_["K"][leg], s_["exp"], s_["iv"])
        side_px, side = (st_chain_price(L, leg) or st_prem_now(L, leg, spot, now)), 1
    pos = open_pos(cfg, side, side_px, Xe, max(i_sig, 0), now, qty=qty)
    if pos is not None and leg:
        pos.update(leg=leg, oside=1 if leg == "CE" else -1, px=side_px)
    if pos is None:
        logmsg(L, "Entry skipped: the selected SL type could not be computed (enable the SL-points fallback to always trade)")
        return
    pos["last_bar"] = X.t[-2] if X.n >= 2 else None
    pos["order"] = None
    if cfg["dhan_orders"]:
        res = dhan_order_leg(cfg, pos.get("oside", side), spot, True)
        pos["order"] = res.get("info")
        if leg and pos["order"]:                       # re-base the leg on the REAL option price
            real = dhan_ltp(cfg["creds"], pos["order"]["seg"], pos["order"]["secid"])
            if real:
                p2 = open_pos(cfg, 1, float(real), Xe, max(i_sig, 0), now, qty=qty)
                if p2 is not None:
                    p2.update(leg=leg, oside=pos["oside"], px=float(real), last_bar=pos["last_bar"], order=pos["order"])
                    pos = p2
        L["order_log"].append({"when": fmt_ts(now), "leg": "ENTRY", **{k: res.get(k) for k in ("ok", "resp")}})
        logmsg(L, f"Dhan entry order ok={res.get('ok')} {str(res.get('resp'))[:80]}")
    L[slot] = pos
    lab = f"BUY {leg} {L['st']['K'][leg]:g}" if leg else reco(side, cfg["segment"])
    logmsg(L, f"ENTRY {lab} @ {pos['entry']:.4f} SL={pos['sl']} TGT={pos['tgt']}" + (f"  (spot {spot:.2f})" if leg else ""))
    alert_push("entry", f"ENTRY {cfg['sym']} {lab} @ {pos['entry']} (SL {pos['sl']}, target {pos['tgt']})")
    for m in notify(cfg, f"ENTRY {cfg['sym']} {lab}", f"price {pos['entry']} SL {pos['sl']} target {pos['tgt']}"):
        logmsg(L, m)


def partial_close(L, slot, qty, price, reason):
    """Exit part of the open quantity (partial target / manual reduce). The rest stays open at the average entry."""
    cfg, p = L["cfg"], L.get(slot)
    if not p or cfg is None:
        return
    qty = int(qty)
    if qty >= p["qty"]:
        close_position(L, price, reason, slot)
        return
    if qty <= 0:
        return
    avg = pos_avg(p)
    cp = copy.deepcopy(p)
    cp.update(entry=avg, qty=qty, qty0=qty, adds=[])
    if cfg["dhan_orders"] and p.get("order"):
        res = dhan_order_leg(cfg, p.get("oside", p["side"]), price, False, info=p["order"], qty=qty)
        L["order_log"].append({"when": fmt_ts(pd.Timestamp.now(tz=IST)), "leg": "PARTIAL EXIT", **{k: res.get(k) for k in ("ok", "resp")}})
    now = pd.Timestamp.now(tz=IST)
    rec = make_record(cfg, cp, price, now, reason)
    rec.update({"Ticker": cfg["sym"], "Timeframe": cfg["tf"], "Strategy": cfg["strategy"], "Leg": "",
                "Duration": str(now - pd.Timestamp(p["t_entry"])).split(".")[0]})
    rec["Entry Time (IST)"] = fmt_ts(p["t_entry"])
    rec["Duration (s)"] = round(mkt_seconds(p["t_entry"], now, cfg["sym"]), 1)
    L["trades"].append(rec)
    rem = p["qty"] - qty
    p.update(entry=avg, qty=rem, qty0=rem, adds=[])
    logmsg(L, f"PARTIAL EXIT {qty} @ {price:.4f} ({reason}) net={rec['Net PnL']}  | {rem} still open")
    alert_push("target", f"{cfg['sym']} {reason}: {qty} exited @ {rec['Exit Price']} (net {rec['Net PnL']}), {rem} open")
    for m in notify(cfg, f"PARTIAL EXIT {cfg['sym']} - {reason}", f"qty {qty} exit {rec['Exit Price']} net PnL {rec['Net PnL']} remaining {rem}"):
        logmsg(L, m)


def live_tps(L, cfg, slot, pos, px):
    tps = pos.get("tps") or []
    if not tps or pos.get("leg"):
        return
    hit = sorted([t for t in tps if pos["side"] * (px - t["px"]) >= 0], key=lambda t: pos["side"] * t["px"])
    for t in hit:
        if L.get(slot) is None:
            break
        tps.remove(t)
        partial_close(L, slot, min(int(t["qty"]), L[slot]["qty"]), t["px"], f"Target {t.get('n', '')} hit".replace("  ", " "))
        q = L.get(slot)
        if q and pos.get("be_after_tp") and q["side"] * (q["entry"] - (q["sl"] if q["sl"] is not None else -1e18 * q["side"])) > 0:
            q["sl"] = float(q["entry"])
            q["man"] = dict(q.get("man") or {}, sl=q["sl"])
            logmsg(L, f"SL moved to entry {q['entry']:.4f} after target")


def live_adds(L, cfg, pos, adds, ltp):
    apply_adds(pos, adds)
    for px, q in adds:
        if cfg["dhan_orders"] and pos.get("order"):
            res = dhan_add_order(cfg, pos["order"], q, ltp)
            L["order_log"].append({"when": fmt_ts(pd.Timestamp.now(tz=IST)), "leg": "ADD", **{k: res.get(k) for k in ("ok", "resp")}})
        logmsg(L, f"SCALE-IN +{q} @ {px:.4f}  (total qty {pos['qty']})")


def immediate_live(L, cfg, X, ltp):
    name, p = cfg["strategy"], cfg["sp"][cfg["strategy"]]
    res = 0
    if name in ("Simple Buy", "Simple Sell"):
        if not L["fired"]:
            L["fired"] = True
            res = 1 if name == "Simple Buy" else -1
    else:
        up, us, dn, ds = thr_levels(X, name, p)
        u, d, arm = up[-1], dn[-1], L["armed"]
        if us and not np.isnan(u):
            cond = ltp >= u
            if cond and arm.get("up", True):
                res, arm["up"] = us, False
            elif not cond:
                arm["up"] = True
        if res == 0 and ds and not np.isnan(d):
            cond = ltp <= d
            if cond and arm.get("dn", True):
                res, arm["dn"] = ds, False
            elif not cond:
                arm["dn"] = True
    if cfg["flip"]:
        res = -res
    if res < 0 and not cfg["allow_short"]:
        res = 0
    return res


def live_tick(L):
    cfg = L["cfg"]
    tf = cfg["tf"]
    df, extras, msg = fetch_series(cfg["sym"], tf, cfg["source"], cfg["creds"], LIVE_SPAN_DAYS.get(tf, 0))
    if df is None or len(df) < 5:
        L["err"] = msg or "no data"
        return
    L["err"] = None
    X = Ctx(df, tf, cfg["swing_k"])
    sig, info, gap, _ = build_signals(X, cfg, 0)
    n = X.n
    ltp = float(X.c[-1])
    L["ltp"], L["last_tick"], L["warn"] = ltp, pd.Timestamp.now(tz=IST), list(dict.fromkeys(X.warn))
    L["stale"] = (pd.Timestamp.now(tz=IST) - X.t[-1]) > pd.Timedelta(minutes=max(5, 3 * TF_MIN[tf] if TF_MIN[tf] < 1440 else 3 * 1440))
    i = n - 2
    L["info"] = {k: (float(v[0][-1]), float(v[0][i]) if i >= 0 else np.nan) for k, v in info.items() if not k.startswith("_")}
    L["gap"] = {k: float(v[-1]) for k, v in gap.items() if not np.isnan(v[-1])}
    nz = np.flatnonzero(sig[: n])
    L["sig_age"] = (int(sig[nz[-1]]), (n - 1) - int(nz[-1])) if len(nz) else None
    k = min(300, n)
    ov = {kk: np.asarray(vv, float)[-k:] for kk, vv in build_overlays(X, info).items()}
    ex = None
    if extras:
        ex = {}
        for key, (nm, d) in extras.items():
            Xe = Ctx(d, tf)
            kk = min(300, len(d))
            ex[key] = (nm, d.iloc[-kk:], {"EMA 9": Xe.ema(9)[-kk:], "EMA 21": Xe.ema(21)[-kk:]})
    vdf = df.iloc[-k:].copy()
    try:                                                          # the feed often sends the forming candle as one flat tick: build its high / low from every price seen
        fb = L.setdefault("_fb", {})
        for j in range(max(len(vdf) - 6, 0), len(vdf)):
            key_ = int(pd.Timestamp(vdf.index[j]).value)
            o_, h_, l_, c_ = (float(vdf[c].iloc[j]) for c in ("open", "high", "low", "close"))
            if j == len(vdf) - 1:
                o_ = fb[key_][0] if key_ in fb else o_
                h_, l_ = max(h_, ltp, o_), min(l_, ltp, o_)
            if key_ in fb:
                h_, l_ = max(h_, fb[key_][1]), min(l_, fb[key_][2])
            fb[key_] = (o_, h_, l_)
            vdf.iloc[j, vdf.columns.get_loc("high")] = h_
            vdf.iloc[j, vdf.columns.get_loc("low")] = l_
            vdf.iloc[j, vdf.columns.get_loc("open")] = o_
        for old in sorted(fb)[:-40]:
            fb.pop(old, None)
    except Exception:
        vdf = df.iloc[-k:]
    L["view"] = {"df": vdf, "ov": ov, "extras": ex}
    if L["first"]:
        L["first"] = False
        if i >= 0:
            L["last_sig_ts"] = X.t[i]       # ignore signals that already fired before Start
    now_ = pd.Timestamp.now(tz=IST)
    if L.get("st") and live_positions(L):
        st_refresh_chain(L, cfg)
    for slot in ("pos", "pos2"):
        pos = L[slot]
        if not pos:
            continue
        Xl, px = X, ltp
        if pos.get("leg") and L.get("st"):                    # straddle leg: everything runs on the option premium
            s_ = L["st"]
            px = st_px(L, cfg, pos, ltp, now_)
            pos["px"] = px
            if now_ >= s_["exp"]:
                close_position(L, px, "Expiry square-off", slot)
                continue
            Xl = st_leg_ctx(X, cfg, pos["leg"], s_["K"][pos["leg"]], s_["exp"], s_["iv"])
        _g, _pt = pos_pnl(pos, px)
        gl_update(pos.setdefault("ext", {}), _g, _pt, sum(x[1] for x in pos_legs(pos)))
        if pos.get("leg"):
            pos["pk"], pos["tr"] = max(pos.get("pk", _g), _g), min(pos.get("tr", _g), _g)
        else:
            _R = gl_rule()
            _why = gl_reason(pos["ext"], _g, _pt, _R) if _R else None
            if _why:
                close_position(L, px, "Give-back exit: " + _why, slot)
                continue
        don, dmin, dmax = dur_cfg(cfg)
        el = mkt_seconds(pos["t_entry"], now_, cfg["sym"]) if don else 0.0
        hold = don and el < dmin                              # inside the minimum holding time: no exit yet
        r = None if hold else check_exit(pos, px, px, None)   # tick mode: SL/target vs LTP
        if r:
            close_position(L, r[0], r[1], slot)
            continue
        if don and el >= dmax:
            close_position(L, px, "Max duration exit", slot)
            continue
        if (not pos.get("leg")) and session_rule(cfg, tf) and now_.weekday() < 5 and now_.strftime("%H:%M") >= "15:29":
            close_position(L, px, "Session close square-off", slot)
            continue
        if pos.get("avgmode"):                                # average-price mode: no per-leg SL / target / trailing / scaling
            continue
        live_tps(L, cfg, slot, pos, px)                       # partial targets (T1, T2 ...)
        if L[slot] is None:
            continue
        adds = scale_adds(pos, cfg, px, px, None, fill=px)
        if adds:
            live_adds(L, cfg, pos, adds, px)
        price_trails(pos, px, px, cfg)
        apply_manual(pos)
        apply_trail(pos)
        if i >= 1 and X.t[i] != pos["last_bar"]:
            pos["last_bar"] = X.t[i]
            bar_trails(pos, Xl, i, cfg)
            apply_manual(pos)
            apply_trail(pos)
            why = None if hold else signal_exit(pos, Xl, i, cfg, sig)
            if why:
                close_position(L, px, why, slot)
    if not L["running"]:
        return
    if cfg["strategy"] == STRADDLE:
        st_cycle_check(L, cfg)
    if not L["running"]:
        return
    if cfg["strategy"] == STRADDLE:                          # BUY CE + BUY PE (both long premium) opened together, immediately
        if L.get("skip_refire") is not None and X.t[i] > L["skip_refire"]:
            L["fired"], L["skip_refire"] = False, None
        if not live_positions(L) and not L["fired"]:
            L["fired"] = True
            if skip_gate(L, cfg, X, i):
                return
            st_open(L, cfg, X, ltp, pd.Timestamp.now(tz=IST))
            live_enter(L, cfg, X, 1, ltp, i, "pos", leg="CE")
            live_enter(L, cfg, X, 1, ltp, i, "pos2", leg="PE")
            st_avg_init(L, cfg)
    elif L["pos"] is None and not st.session_state.get("lv_manual_only"):
        if L.get("skip_refire") is not None and X.t[i] > L["skip_refire"]:
            L["fired"], L["skip_refire"] = False, None
        if cfg["strategy"] in IMMEDIATE:
            side = immediate_live(L, cfg, X, ltp)
            if side and not skip_gate(L, cfg, X, i):
                live_enter(L, cfg, X, side, ltp, i)
        elif i >= 1 and sig[i] != 0 and (L["last_sig_ts"] is None or X.t[i] > L["last_sig_ts"]):
            L["last_sig_ts"] = X.t[i]                        # signal on candle N → enter now (start of N+1)
            if not skip_gate(L, cfg, X, i):
                live_enter(L, cfg, X, int(sig[i]), ltp, i)


def _nz(v):
    return f"{v:,.4f}".rstrip("0").rstrip(".")


def pnl_md(label, v, cur="₹"):
    """Big coloured P&L read-out (green profit / red loss)."""
    col = "green" if v > 0 else "red" if v < 0 else "gray"
    return f"{label}  \n### :{col}[{cur}{v:,.2f}]"


def style_pnl(df, cols):
    """Green / red text for profit / loss columns (display only - downloads keep the raw numbers)."""
    cols = [c for c in cols if c in df.columns]
    fn = lambda v: ("color:#26a69a;font-weight:700" if v > 0 else "color:#ef5350;font-weight:700" if v < 0 else "") if isinstance(v, (int, float, np.number)) and v == v else ""   # noqa: E731
    sty = df.style
    return (sty.map if hasattr(sty, "map") else sty.applymap)(fn, subset=cols) if cols else sty


# ----------------------------------------------------------------------------
# Live chart: draw once, then the browser only moves the forming candle + SL / target / LTP lines
# ----------------------------------------------------------------------------
PLOTLY_JS_URL = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"


def live_sig(L):
    """Structure of the live chart. While it is unchanged only the forming candle and the level lines are patched in the browser;
    when it changes (new candle, position opened / closed, SL or target added / removed, quantity added) the chart is redrawn once."""
    v = L.get("view")
    tf_s = max(TF_MIN.get((L.get("cfg") or {}).get("tf"), 1), 1) * 60
    t = str(int(pd.Timestamp(v["df"].index[-1]).timestamp() // (tf_s * 60))) if v else ""   # new candles are appended in the browser; full resync every 60 candles
    ps = tuple((s_, p["qty"], len(p["adds"]), p["sl"] is None, p["tgt"] is None, round(float(p["entry"]), 6), tuple(round(t["px"], 6) for t in p.get("tps", [])))
               for s_, p in (("pos", L["pos"]), ("pos2", L.get("pos2"))) if p)
    return (t, ps)


def live_patch_js(L, cfg):
    """Emit a tiny script that updates the last candle (open / high / low / close) and the entry / SL / target / LTP lines of the
    already drawn live chart - like TradingView's forming candle. Nothing is re-sent for the chart itself."""
    v = L.get("view")
    if not v or L.get("ltp") is None:
        return
    import json
    d = v["df"]
    t = pd.Timestamp(d.index[-1])
    t = t.tz_localize(None) if t.tzinfo else t
    r = d.iloc[-1]
    pos = None if (cfg and cfg["strategy"] == STRADDLE) else (L["pos"] or L.get("pos2"))
    tfs = TF_MIN.get(cfg["tf"], 1) * 60 if cfg else 0
    off = d.index[-1].utcoffset().total_seconds() if getattr(d.index[-1], "tzinfo", None) else 19800
    end_ms = (int((t - pd.Timestamp("1970-01-01")).total_seconds()) + tfs) * 1000 if 0 < tfs < 86400 else None
    g_ = pos_pnl(pos, float(L["ltp"]))[0] if pos else 0.0
    P = {"end": end_ms, "off": off, "t": t.strftime("%Y-%m-%dT%H:%M:%S"), "o": float(r["open"]), "h": float(r["high"]), "l": float(r["low"]), "c": float(r["close"]),
         "ltp": float(L["ltp"]), "entry": (float(pos_avg(pos)) if pos else None), "sl": (float(pos["sl"]) if pos and pos["sl"] is not None else None),
         "tgt": (float(pos["tgt"]) if pos and pos["tgt"] is not None else None),
         "tfs": tfs, "nb": int(st.session_state.get("lv_nbars", 80)), "follow": bool(st.session_state.get("lv_follow", True))}
    ov_ = {}
    nmax_ = min(len(d), 1500)
    for nm_, arr_ in (v.get("ov") or {}).items():
        a_ = np.asarray(arr_, float)
        if len(a_) == len(d):                                   # same rule as candle_fig: only full-length overlays are drawn
            ov_[nm_] = None if not np.isfinite(a_[-1]) else float(a_[-1])
    P["ov"] = ov_
    nb_ = min(6, len(d))                                         # the few bars before the forming one: their final values replace what was patched while they were forming
    P["pb"] = [[(lambda q: (q.tz_localize(None) if q.tzinfo else q).strftime("%Y-%m-%dT%H:%M:%S"))(pd.Timestamp(d.index[j])),
                float(d["open"].iloc[j]), float(d["high"].iloc[j]), float(d["low"].iloc[j]), float(d["close"].iloc[j])] for j in range(len(d) - nb_, len(d) - 1)]
    P["pov"] = {nm_: [(float(x_) if np.isfinite(x_) else None) for x_ in np.asarray(arr_, float)[len(d) - nb_:len(d) - 1]]
                for nm_, arr_ in (v.get("ov") or {}).items() if len(np.asarray(arr_, float)) == len(d)}
    js = ("(function(){var P=" + json.dumps(P) + ";var U=" + json.dumps(PLOTLY_JS_URL) + ";"
          "function norm(x){return String(x instanceof Date?x.toISOString():x).replace(' ','T').slice(0,19);}"
          "function apply(Pl,gd){var tr=gd.data&&gd.data[0];var LN=!!tr&&tr.type!=='candlestick';if(!tr||(tr.type!=='candlestick'&&tr.meta!=='price-line')||!tr.x||!tr.x.length)return;"
          "if(window.__lvDown||Date.now()-(window.__lvDrag||0) < 2500)return;var n=tr.x.length-1;var lt=norm(tr.x[n]);"
          "function dec(a){if(a&&a.bdata){var b=atob(a.bdata),u=new Uint8Array(b.length);for(var i=0;i < b.length;i++)u[i]=b.charCodeAt(i);"
          "var T={f8:Float64Array,f4:Float32Array,i4:Int32Array,i2:Int16Array,i1:Int8Array,u1:Uint8Array,u2:Uint16Array,u4:Uint32Array}[a.dtype]||Float64Array;"
          "return Array.from(new T(u.buffer));}return a;}"
          "(LN?['y']:['open','high','low','close']).forEach(function(k){tr[k]=dec(tr[k]);});"
          "function pushC(o,h,l,c){if(LN){tr.y.push(c);}else{tr.open.push(o);tr.high.push(h);tr.low.push(l);tr.close.push(c);}}"
          "function setC(i,o,h,l,c){if(LN){tr.y[i]=c;}else{tr.open[i]=o;tr.high[i]=h;tr.low[i]=l;tr.close[i]=c;}}"
          "function lowAt(q){return LN?tr.y[q]:tr.low[q];}function highAt(q){return LN?tr.y[q]:tr.high[q];}"
          "var ovt=[];gd.data.forEach(function(t,j){if(j > 0&&t.type!=='candlestick'&&t.mode==='lines'&&P.ov&&P.ov[t.name]!==undefined&&t.x&&t.x.length===tr.x.length){t.y=dec(t.y);ovt.push(t);}});"
          "(P.pb||[]).forEach(function(b,bi){var ix=-1;for(var q=tr.x.length-1;q >= Math.max(0,tr.x.length-14);q--){if(norm(tr.x[q])===b[0]){ix=q;break;}}"
          "if(ix < 0){if(b[0] > norm(tr.x[tr.x.length-1])){tr.x=Array.prototype.slice.call(tr.x);tr.x.push(b[0]);pushC(b[1],b[2],b[3],b[4]);"
          "ovt.forEach(function(t){t.x=Array.prototype.slice.call(t.x);t.y=Array.prototype.slice.call(t.y);t.x.push(b[0]);var z=P.pov[t.name];t.y.push(z?z[bi]:null);});}return;}"
          "setC(ix,b[1],b[2],b[3],b[4]);"
          "ovt.forEach(function(t){var z=P.pov[t.name];if(z&&z[bi]!=null)t.y[ix]=z[bi];});});"
          "n=tr.x.length-1;lt=norm(tr.x[n]);"
          "var rel={};"
          "if(P.t > lt){tr.x=Array.prototype.slice.call(tr.x);tr.x.push(P.t);pushC(P.o,P.h,P.l,P.c);"
          "ovt.forEach(function(t){t.x=Array.prototype.slice.call(t.x);t.y=Array.prototype.slice.call(t.y);t.x.push(P.t);t.y.push(P.ov[t.name]);});"
          "n=tr.x.length-1;"
          "if(P.follow){var nb=Math.min(P.nb,tr.x.length);var en=new Date(Date.parse(P.t+'Z')+6*P.tfs*1000).toISOString().slice(0,19);"
          "rel['xaxis.range']=[tr.x[tr.x.length-nb],en];"
          "var lo=1e18,hi=-1e18;for(var q=tr.x.length-nb;q < tr.x.length;q++){lo=Math.min(lo,lowAt(q));hi=Math.max(hi,highAt(q));}"
          "var rg=(hi-lo)||1;[P.entry,P.sl,P.tgt].forEach(function(v){if(v!=null&&v >= lo-rg&&v <= hi+rg){lo=Math.min(lo,v);hi=Math.max(hi,v);}});"
          "rel['yaxis.range']=[lo-(hi-lo)*0.08,hi+(hi-lo)*0.08];}}"
          "else if(P.t!==lt){return;}"
          "setC(n,P.o,Math.max(P.h,P.o,P.c),Math.min(P.l,P.o,P.c),P.c);"
          "ovt.forEach(function(t){if(P.ov[t.name]!=null)t.y[n]=P.ov[t.name];});"
          "var yr=gd._fullLayout&&gd._fullLayout.yaxis&&gd._fullLayout.yaxis.range;"
          "if(!rel['yaxis.range']&&yr&&gd._fullLayout.yaxis.autorange===false){var lo2=Math.min(P.l,P.c,P.o),hi2=Math.max(P.h,P.c,P.o),pd=(yr[1]-yr[0])*0.06;"
          "if(hi2 > yr[1]||lo2 < yr[0])rel['yaxis.range']=[Math.min(yr[0],lo2-pd),Math.max(yr[1],hi2+pd)];}"
          "var sh=gd.layout.shapes||[],an=gd.layout.annotations||[],lab={lv_entry:'Entry',lv_sl:'SL',lv_tgt:'Target',lv_ltp:'LTP'};"
          "var val={lv_entry:P.entry,lv_sl:P.sl,lv_tgt:P.tgt,lv_ltp:P.ltp};"
          "var pnd=window.__lvPend||{};[['sl','lv_sl'],['tgt','lv_tgt']].forEach(function(z){var q=pnd[z[0]];if(!q)return;"
          "if(Date.now()-q.t > 8000||(P[z[0]]!=null&&Math.abs(P[z[0]]-q.y) < 0.01)){delete pnd[z[0]];return;}val[z[1]]=q.y;});"
          "sh.forEach(function(s,i){if(s&&s.name&&val[s.name]!=null){rel['shapes['+i+'].y0']=val[s.name];rel['shapes['+i+'].y1']=val[s.name];"
          "}});"
          "an.forEach(function(a,j){if(!a||!a.text)return;var k=null;for(var nm in lab){if(a.text===lab[nm]||a.text.indexOf(lab[nm]+' ')===0)k=nm;}"
          "if(k&&val[k]!=null){rel['annotations['+j+'].y']=val[k];rel['annotations['+j+'].text']=lab[k]+' '+Number(val[k]).toFixed(2);}});"
          "var p=Pl.redraw(gd);var q=function(){return Object.keys(rel).length?Pl.relayout(gd,rel):null;};"
          "if(p&&p.then){p.then(q);}else{q();}}"
          "function go(n){var gd=document.querySelector('.st-key-live_chart .js-plotly-plot');"
          "var Pl=window.Plotly||window.__algoPlotly;"
          "if(!gd||!gd.data){if(n < 40)setTimeout(function(){go(n+1)},150);return;}"
          "if(!Pl){if(!window.__algoPlotlyLoading){window.__algoPlotlyLoading=true;var sc=document.createElement('script');sc.src=U;"
          "sc.onload=function(){window.__algoPlotly=window.Plotly;};document.head.appendChild(sc);}"
          "if(n < 200)setTimeout(function(){go(n+1)},150);return;}"
          "try{apply(Pl,gd);}catch(e){}}"
          "go(0);})();")
    js += ("(function(){var P=" + json.dumps({"end": end_ms, "off": off, "ltp": float(L["ltp"]), "up": bool(P["c"] >= P["o"]),
                                              "entry": P["entry"], "pnl": (f"{'+' if g_ >= 0 else '-'}\u20b9{abs(g_):,.2f}" if pos else None),
                                              "win": bool(g_ >= 0), "pts": (f"{pos_pnl(pos, float(L['ltp']))[1]:+,.2f}" if pos else None), "qty": (int(pos["qty"]) if pos else None)}) + ";"
           "window.__lvCD={pts:P.pts,end:P.end,off:P.off,y:P.ltp,up:P.up,entry:P.entry,pnl:P.pnl,win:P.win,qty:P.qty,stamp:Date.now()};"
           "if(window.__lvCDT)clearInterval(window.__lvCDT);"
           "window.__lvCDT=setInterval(function(){var c=window.__lvCD;"
           "var gd=document.querySelector('.st-key-live_chart .js-plotly-plot');if(!gd||!gd._fullLayout||!c)return;"
           "var tg=gd.querySelector('.lv-tag'),pb=gd.querySelector('.lv-pnl');var stale=Date.now()-c.stamp > 9000;"
           "if(stale){if(tg)tg.style.display='none';if(pb)pb.style.display='none';return;}"
           "var ya=gd._fullLayout.yaxis,xa=gd._fullLayout.xaxis;"
           "if(!tg){tg=document.createElement('div');tg.className='lv-tag';"
           "tg.style.cssText='position:absolute;pointer-events:none;z-index:6;color:#fff;font:700 13px monospace;padding:3px 7px;border-radius:3px;text-align:center;min-width:68px;line-height:1.3;white-space:pre;transform:translateY(-50%);';gd.appendChild(tg);}"
           "var tx='';if(c.end){var rem=Math.max(0,Math.floor((c.end-(Date.now()+c.off*1000))/1000));"
           "var h=Math.floor(rem/3600),m=Math.floor((rem%3600)/60),s=rem%60;"
           "tx=(h>0?h+':':'')+('0'+m).slice(-2)+':'+('0'+s).slice(-2);}"
           "var y=ya._offset+ya.l2p(c.y);y=Math.min(Math.max(y,ya._offset+16),ya._offset+ya._length-16);"
           "tg.textContent=Number(c.y).toFixed(2)+(tx?String.fromCharCode(10)+tx:'');"
           "tg.style.background=c.up?'#26a69a':'#ef5350';tg.style.display='block';tg.style.top=y+'px';tg.style.left=(xa._offset+xa._length+3)+'px';"
           "if(c.entry!=null&&c.pnl){if(!pb){pb=document.createElement('div');pb.className='lv-pnl';"
           "pb.style.cssText='position:absolute;pointer-events:none;z-index:6;color:#fff;font:700 14px monospace;padding:3px 12px;border-radius:5px;transform:translate(-50%,-50%);box-shadow:0 1px 6px rgba(0,0,0,.5);white-space:nowrap;';gd.appendChild(pb);}"
           "var ey=ya._offset+ya.l2p(c.entry);ey=Math.min(Math.max(ey,ya._offset+12),ya._offset+ya._length-12);"
           "if(!pb.__r){pb.__r=[];for(var q=0;q < 2;q++){var dv=document.createElement('div');pb.appendChild(dv);pb.__r.push(dv);}"
           "pb.__r[0].style.cssText='font-size:12px;font-weight:700;opacity:.95;';pb.__r[1].style.cssText='font-size:16px;font-weight:800;';"
           "pb.style.textAlign='center';pb.style.lineHeight='1.3';pb.style.padding='4px 14px';pb.style.borderRadius='7px';}"
           "pb.__r[0].textContent='ENTRY   '+Number(c.entry).toLocaleString('en-IN',{minimumFractionDigits:2,maximumFractionDigits:2});"
           "pb.__r[1].textContent=c.pnl+(c.pts?'   ('+c.pts+' pts)':'');"
           "pb.style.background=c.win?'#16a34a':'#dc2626';pb.style.display='block';pb.style.top=ey+'px';pb.style.left=(xa._offset+xa._length*0.12)+'px';}"
           "else if(pb){pb.style.display='none';}},1000);"
           "window.__lvTQ=" + json.dumps([int(t["qty"]) for t in ((pos.get("tps") or []) if pos else [])]) + ";"
           "if(window.__lvLV)clearInterval(window.__lvLV);"
           "window.__lvLV=setInterval(function(){var c=window.__lvCD;var gd=document.querySelector('.st-key-live_chart .js-plotly-plot');"
           "if(!gd||!gd._fullLayout||!c||!gd.layout)return;var ya=gd._fullLayout.yaxis,xa=gd._fullLayout.xaxis;"
           "var stale=Date.now()-c.stamp > 9000;var sh=gd.layout.shapes||[];var seen={};"
           "sh.forEach(function(s){if(!s||!s.name)return;var m=s.name.match(/^lv_(sl|tgt|tp\\d+)$/);if(!m)return;var k=m[1];seen[k]=1;"
           "var el=gd.querySelector('.lv-lv-'+k);"
           "if(!el){el=document.createElement('div');el.className='lv-lv-'+k;"
           "el.style.cssText='position:absolute;pointer-events:none;z-index:6;color:#fff;font:700 13px monospace;padding:2px 10px;border-radius:4px;transform:translate(-50%,-50%);box-shadow:0 1px 5px rgba(0,0,0,.5);white-space:nowrap;';gd.appendChild(el);}"
           "var y=ya._offset+ya.l2p(s.y0);if(stale||y < ya._offset-2||y > ya._offset+ya._length+2){el.style.display='none';return;}"
           "var ix=k==='sl'||k==='tgt'?-1:parseInt(k.slice(2));var tq=ix >= 0&&window.__lvTQ?window.__lvTQ[ix]:null;"
           "var lab=k==='sl'?'SL':k==='tgt'?'TARGET':'T'+(ix+1)+(tq?' x'+tq:'');"
           "var fm=function(v,d){return Number(v).toLocaleString('en-IN',{minimumFractionDigits:d,maximumFractionDigits:d});};"
           "if(!el.__r){el.__r=[];for(var q=0;q < 3;q++){var dv=document.createElement('div');el.appendChild(dv);el.__r.push(dv);}"
           "el.__r[0].style.cssText='font-size:15px;font-weight:800;letter-spacing:.3px;';el.__r[1].style.cssText='font-size:12px;font-weight:600;opacity:.97;';"
           "el.__r[2].style.cssText='font-size:12px;font-weight:600;opacity:.9;';el.style.textAlign='center';el.style.lineHeight='1.35';el.style.padding='5px 14px';el.style.borderRadius='7px';}"
           "var e0=c.entry;var dpt=e0!=null?s.y0-e0:null;"
           "var risk=null,rew=null;var slS=sh.find(function(z){return z&&z.name==='lv_sl';}),tgS=sh.find(function(z){return z&&z.name==='lv_tgt';});"
           "if(e0!=null&&slS)risk=Math.abs(slS.y0-e0);if(e0!=null&&tgS)rew=Math.abs(tgS.y0-e0);"
           "var rr=(risk&&rew)?'  |  R:R 1:'+String(Math.round(rew/risk*10)/10):'';"
           "el.__r[0].textContent=lab+'   '+fm(s.y0,2);"
           "if(dpt!=null){var sg=dpt >= 0?'+':'-';var ad=Math.abs(dpt);"
           "el.__r[1].textContent=sg+fm(ad,2)+' pts   '+sg+fm(ad/Math.abs(e0)*100,2)+'%';"
           "var amt=(c.qty?' '+sg+'\u20b9'+fm(ad*(tq||c.qty),0):'');"
           "el.__r[2].textContent=(k==='sl'?'Risk':'Reward')+amt+(ix >= 0?'':rr);"
           "el.__r[2].style.display=(c.qty||rr)?'block':'none';}"
           "el.style.background=k==='sl'?'#c62828':k==='tgt'?'#15803d':'#2e9e6b';el.style.display='block';"
           "el.style.top=y+'px';el.style.left=(xa._offset+xa._length*(k==='sl'?0.45:k==='tgt'?0.45:0.73))+'px';});"
           "gd.querySelectorAll('[class^=lv-lv-]').forEach(function(e){var k=e.className.replace('lv-lv-','');if(!seen[k])e.style.display='none';});},500);"
           "function bind(){var gd=document.querySelector('.st-key-live_chart .js-plotly-plot');"
           "if(!gd||!gd.on||gd.__lvBound||!window.Plotly)return;gd.__lvBound=true;"
           "var dn=function(){window.__lvDown=true;window.__lvMouse=Date.now();};"
           "['mousedown','pointerdown','touchstart'].forEach(function(t){gd.addEventListener(t,dn,{passive:true});});"
           "var upf=function(){window.__lvMouse=Date.now();if(window.__lvDown){window.__lvDown=false;window.__lvDrag=Date.now();}};"
           "['mouseup','pointerup','touchend','touchcancel','pointercancel'].forEach(function(t){document.addEventListener(t,upf,{passive:true});});"
           "if('ontouchstart' in window||navigator.maxTouchPoints > 0){var tw={};(gd.layout.shapes||[]).forEach(function(z,i){if(z&&(z.name==='lv_sl'||z.name==='lv_tgt'))tw['shapes['+i+'].line.width']=9;});"
           "if(Object.keys(tw).length)window.Plotly.relayout(gd,tw);}"
           "gd.on('plotly_relayout',function(ev){if(Date.now()-(window.__lvMouse||0) > 2500)return;var sh=gd.layout.shapes||[];var fix={},send=null;"
           "for(var k in ev){var m=k.match(/^shapes\\[(\\d+)\\]\\.y0$/);if(!m)continue;var i=+m[1],nm=sh[i]&&sh[i].name;"
           "if((nm==='lv_sl'||nm==='lv_tgt')&&!(window.__lvFix&&window.__lvFix[nm]===ev[k])){var y=ev[k];window.__lvFix=window.__lvFix||{};window.__lvFix[nm]=y;fix['shapes['+i+'].x0']=0;fix['shapes['+i+'].x1']=1;fix['shapes['+i+'].y0']=y;fix['shapes['+i+'].y1']=y;"
           "send=[nm==='lv_sl'?'sl':'tgt',y];}}"
           "if(send){window.__lvDrag=Date.now();window.Plotly.relayout(gd,fix);"
           "window.__lvPend=window.__lvPend||{};window.__lvPend[send[0]]={y:Number(send[1]),t:Date.now()};"
           "var inp=document.querySelector('.st-key-lv_drag input');if(inp){var st=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;"
           "try{inp.setAttribute('inputmode','none');inp.focus({preventScroll:true});}catch(e){}"
           "st.call(inp,send[0]+'|'+Number(send[1]).toFixed(4)+'|'+Date.now());inp.dispatchEvent(new Event('input',{bubbles:true}));"
           "['keydown','keypress','keyup'].forEach(function(t){inp.dispatchEvent(new KeyboardEvent(t,{key:'Enter',code:'Enter',keyCode:13,which:13,bubbles:true}));});"
           "inp.blur();}}});}"
           "var n=0;var iv=setInterval(function(){n++;bind();if(n > 30)clearInterval(iv);},300);"
           "})();")
    if re.search(r"<[/\w!]", js):                       # the HTML sanitiser drops scripts containing '<x' (mXSS guard)
        return
    L["_patch_n"] = L.get("_patch_n", 0) + 1
    st.html(f"<span style='display:none'>lv {L['_patch_n']} {time.time()}</span><script>{js}</script>", unsafe_allow_javascript=True)


def cb_live_set(slot, what, val):
    """Move the stop-loss or target of an open live position (validated against the current price)."""
    ss = st.session_state
    L = live_state()
    pos = L.get(slot)
    if not pos or L.get("ltp") is None:
        ss["_lv_msg"] = (time.time(), "warn", "No open position to adjust.")
        return
    px = float(pos.get("px", L["ltp"])) if pos.get("leg") else float(L["ltp"])
    sd = pos["side"]
    try:
        val = float(val)
    except Exception:  # noqa
        ss["_lv_msg"] = (time.time(), "warn", "Enter a number.")
        return
    if what == "sl":
        if not sd * (px - val) > 0:
            ss["_lv_msg"] = (time.time(), "warn", f"Stop-loss must be {'below' if sd > 0 else 'above'} the current price {px:,.2f} for this {'long' if sd > 0 else 'short'}.")
            return
        old, pos["sl"] = pos["sl"], val
        pos["man"] = dict(pos.get("man") or {}, sl=val)
        if (pos.get("trail") or {}).get("sl"):
            pos["trail"]["sl"] = None
            ss[f"lv_adj_{slot}_tsl_on"] = False
        logmsg(L, f"SL moved {'-' if old is None else f'{old:,.2f}'} → {val:,.2f}" + (f" ({pos['leg']})" if pos.get("leg") else ""))
    elif what == "tgt":
        if not sd * (val - px) > 0:
            ss["_lv_msg"] = (time.time(), "warn", f"Target must be {'above' if sd > 0 else 'below'} the current price {px:,.2f} for this {'long' if sd > 0 else 'short'}.")
            return
        old, pos["tgt"], pos["tgt_disp"] = pos["tgt"], val, False
        pos["man"] = dict(pos.get("man") or {}, tgt=val, tgt_disp=False)
        if (pos.get("trail") or {}).get("tgt"):
            pos["trail"]["tgt"] = None
            ss[f"lv_adj_{slot}_ttg_on"] = False
        logmsg(L, f"Target moved {'-' if old is None else f'{old:,.2f}'} → {val:,.2f}" + (f" ({pos['leg']})" if pos.get("leg") else ""))
    elif what == "tgt_off":
        pos["tgt"] = None
        pos["man"] = dict(pos.get("man") or {}, tgt=None, tgt_disp=False)
        if (pos.get("trail") or {}).get("tgt"):
            pos["trail"]["tgt"] = None
            ss[f"lv_adj_{slot}_ttg_on"] = False
        logmsg(L, "Target removed")
    elif what == "auto":
        pos.pop("man", None)
        pos.pop("trail", None)
        ss[f"lv_adj_{slot}_tsl_on"] = ss[f"lv_adj_{slot}_ttg_on"] = False
        logmsg(L, "SL / target released to the automatic trailing logic")
        ss["_lv_msg"] = (time.time(), "ok", "Automatic SL / target logic resumed.")
        return
    ss["_lv_msg"] = (time.time(), "ok", "Updated: " + ("stop-loss" if what == "sl" else "target") + (f" = {val:,.2f}" if what != "tgt_off" else " removed"))
    L["_click"] = None


def cb_live_tp(slot, op, a=0.0, b=0):
    """Partial targets: op 'add' (price a, qty b) or 'del' (index a)."""
    ss = st.session_state
    L = live_state()
    pos = L.get(slot)
    if not pos or L.get("ltp") is None:
        return
    if op == "add":
        px, q = float(a), int(b)
        if not pos["side"] * (px - L["ltp"]) > 0:
            ss["_lv_msg"] = (time.time(), "warn", f"A target must be {'above' if pos['side'] > 0 else 'below'} the current price {L['ltp']:,.2f}.")
            return
        used = sum(t["qty"] for t in pos.get("tps", []))
        if q <= 0 or used + q > pos["qty"]:
            ss["_lv_msg"] = (time.time(), "warn", f"Target quantity must be 1 to {pos['qty'] - used} (open quantity {pos['qty']}, already placed on targets {used}).")
            return
        tps = pos.setdefault("tps", [])
        tps.append({"px": px, "qty": q})
        tps.sort(key=lambda t: pos["side"] * t["px"])
        for k, t in enumerate(tps):
            t["n"] = k + 1
        logmsg(L, f"Target T{len(tps)} added @ {px:,.2f} for qty {q}")
        ss["_lv_msg"] = (time.time(), "ok", f"Target added: {px:,.2f} × {q}")
    elif op == "del":
        tps = pos.get("tps", [])
        if 0 <= int(a) < len(tps):
            t = tps.pop(int(a))
            for k, t2 in enumerate(tps):
                t2["n"] = k + 1
            logmsg(L, f"Target removed @ {t['px']:,.2f}")
    L["_click"] = None


def cb_live_qty(slot, op, q):
    """Add quantity at market (scale in) or exit part of the quantity at market."""
    ss = st.session_state
    L = live_state()
    cfg, pos = L.get("cfg"), L.get(slot)
    q = int(q)
    if not pos or cfg is None or L.get("ltp") is None or q <= 0:
        return
    ltp = float(L["ltp"])
    if op == "add":
        live_adds(L, cfg, pos, [(ltp, q)], ltp)
        ss["_lv_msg"] = (time.time(), "ok", f"Added {q} at {ltp:,.2f}. Total quantity {pos['qty']}, average entry {pos_avg(pos):,.2f}.")
    else:
        if q >= pos["qty"]:
            ss["_lv_msg"] = (time.time(), "warn", f"Open quantity is {pos['qty']}: use Square off to exit everything.")
            return
        partial_close(L, slot, q, ltp, "Manual partial exit")
        ss["_lv_msg"] = (time.time(), "ok", f"Exited {q} at {ltp:,.2f}.")


def cb_live_manual(side):
    """Place a buy / sell right now with the stop-loss, target(s) and quantity typed in the order panel."""
    ss = st.session_state
    L = live_state()
    cfg = L.get("cfg")
    if not L["running"] or cfg is None or L.get("view") is None or L.get("ltp") is None:
        ss["_lv_msg"] = (time.time(), "warn", "Start the live engine first (it provides the live price).")
        return
    if L["pos"]:
        ss["_lv_msg"] = (time.time(), "warn", "A position is already open.")
        return
    q = int(ss.get("lv_m_qty", cfg["qty"]))
    ltp = float(L["ltp"])
    sl_p, tg_p = float(ss.get("lv_m_sl", 0)), float(ss.get("lv_m_tg", 0))
    tps = []
    for k in (1, 2, 3):
        pt, qq = float(ss.get(f"lv_m_tp{k}", 0)), int(ss.get(f"lv_m_tq{k}", 0))
        if pt > 0 and qq > 0:
            tps.append({"px": ltp + side * pt, "qty": qq})
    if q <= 0 or sum(t["qty"] for t in tps) > q:
        ss["_lv_msg"] = (time.time(), "warn", "Check the quantities: the partial-target quantities cannot exceed the order quantity.")
        return
    X = Ctx(L["view"]["df"], cfg["tf"], cfg["swing_k"])
    c2 = copy.deepcopy(cfg)
    c2["qty"] = q
    if c2.get("dhan_orders"):
        c2["dhan"]["qty"] = q
    live_enter(L, c2, X, side, ltp, max(X.n - 2, 0))
    pos = L["pos"]
    if not pos:
        ss["_lv_msg"] = (time.time(), "warn", "Order could not be placed (see the activity log).")
        return
    pos["entry"] = ltp
    sl = ltp - side * sl_p if sl_p > 0 else None
    tg = ltp + side * tg_p if tg_p > 0 else None
    pos.update(sl=sl, init_sl=sl, tgt=tg, init_tgt=tg, tgt_disp=False, man={"sl": sl, "tgt": tg}, qty=q, qty0=q, tps=[], be_after_tp=bool(ss.get("lv_m_be")))
    for k, t in enumerate(sorted(tps, key=lambda t: side * t["px"])):
        t["n"] = k + 1
        pos["tps"].append(t)
    ss["_lv_msg"] = (time.time(), "ok", f"{'BUY' if side > 0 else 'SELL'} {q} at {ltp:,.2f} placed.")


def cb_live_trail(slot, kind):
    """Switch the dynamic trailing of SL ('sl') or target ('tgt', display only) on / off with the typed distance."""
    ss = st.session_state
    L = live_state()
    p = L.get(slot)
    if not p:
        return
    k = f"lv_adj_{slot}"
    on, dist = bool(ss.get(f"{k}_t{kind}_on")), float(ss.get(f"{k}_t{kind}_d", 0) or 0)
    tr = p.setdefault("trail", {})
    tr[kind] = dist if (on and dist > 0) else None
    if tr[kind]:
        logmsg(L, f"Dynamic {'SL' if kind == 'sl' else 'target (display only)'} trail ON: {dist:,.2f} points behind / ahead of the best price")
    else:
        logmsg(L, f"Dynamic {'SL' if kind == 'sl' else 'target'} trail OFF")


def cb_live_drag():
    """A stop-loss / target line was dragged on the chart: the browser wrote 'sl|price|nonce' into the hidden box."""
    ss = st.session_state
    raw = ss.get("lv_drag") or ""
    if raw == ss.get("_lv_drag_last"):                       # the browser can commit the same text more than once
        return
    ss["_lv_drag_last"] = raw
    ss["lv_drag"] = ""
    try:
        what, val, _ = raw.split("|")
        L = live_state()
        slot = "pos" if L["pos"] else "pos2"
        cb_live_set(slot, what, float(val))
    except Exception:  # noqa
        pass


def live_click_level():
    """Price level of the latest (unused) click on the live chart, remembered between the 2-second refreshes."""
    return live_state().get("_click")


def live_skip_ui():
    ss = st.session_state
    st.checkbox("⏭ Skip trades after a profit / loss (live trading with Dhan orders)", key="lv_skip_on", value=False,
                help="Off by default. Only strategy entries are skipped - manual orders from the ticket are never skipped. Backtests are not affected.")
    if not ss.get("lv_skip_on"):
        return
    L = ss.get("live") or {}
    c = st.columns([3, 1, 1])
    c[0].selectbox("Skip rule", SKIP_MODES, key="lv_skip_mode")
    if str(ss.get("lv_skip_mode", SKIP_MODES[0])).startswith("Option 2"):
        c[1].number_input("N trades skipped after each profit", min_value=0, max_value=50, value=1, step=1, key="lv_skip_n")
        st.caption("After every profitable trade the next N signals are skipped. After a loss the very next signal is taken immediately. "
                   "N=1 -> take, skip, take, skip ... while trades are profitable; N=2 -> after a profit skip two trades.")
    else:
        c[1].number_input("X skipped after a profit", min_value=0, max_value=50, value=1, step=1, key="lv_skip_a")
        c[2].number_input("Y skipped after a loss", min_value=0, max_value=50, value=0, step=1, key="lv_skip_b")
        st.caption("Defaults: profit -> skip the next 1 trade then take the following one; loss -> take the next trade immediately (Y=0). "
                   "Set Y above 0 to also cool off after losses.")
    st.checkbox("Also apply in paper mode (no Dhan orders) - for testing the rule", key="lv_skip_paper", value=False)
    if not (L.get("cfg") or {}).get("dhan_orders") and not ss.get("lv_skip_paper"):
        st.info("Dhan orders are off, so this is paper mode and nothing is skipped. Tick the box above to test the rule on paper trades.")
    st.caption(f"Skip status: **{L.get('skip_left', 0)}** trade(s) still to skip · **{L.get('skip_n', 0)}** skipped so far. "
               "A 'trade' is a finished position (a straddle / strangle counts as one trade: both legs together). Profit = net PnL above zero.")


def live_giveback_ui():
    ss = st.session_state
    st.checkbox("📉 Exit when profit falls back from its peak / loss grows from its lowest", key="lv_gl_on", value=False,
                help="Off by default. Applies to the open position (a straddle / strangle is judged on its combined PnL; its leg-wise points are not used - rupees are). "
                     "Manual and strategy trades are both covered. The exit happens at the live price, whichever rule fires first.")
    if not ss.get("lv_gl_on"):
        return
    st.selectbox("Measure in", GL_BASIS, key="lv_gl_basis", help="PnL = rupees (gross, before charges); Points = price points per unit.")
    u = "₹" if ss.get("lv_gl_basis", GL_BASIS[0]) == GL_BASIS[0] else "points"
    a = st.columns(4)
    a[0].checkbox("Profit fell by % from the highest", key="lv_gl_pp_on", value=True)
    a[0].number_input("% of the highest profit", min_value=0.1, max_value=100.0, value=50.0, step=5.0, key="lv_gl_pp")
    a[1].checkbox(f"Profit fell by {u} from the highest", key="lv_gl_pa_on", value=True)
    a[1].number_input(f"{u} below the highest profit", min_value=0.0, value=500.0, step=50.0, key="lv_gl_pa")
    a[2].checkbox("Loss grew by % from the lowest loss", key="lv_gl_lp_on", value=True)
    a[2].number_input("% above the lowest loss", min_value=0.1, value=50.0, step=5.0, key="lv_gl_lp")
    a[3].checkbox(f"Loss grew by {u} from the lowest loss", key="lv_gl_la_on", value=True)
    a[3].number_input(f"{u} above the lowest loss", min_value=0.0, value=500.0, step=50.0, key="lv_gl_la")
    b = st.columns(2)
    b[0].number_input(f"Profit rules start once the highest profit has reached ({u})", min_value=0.0, value=0.0, step=10.0, key="lv_gl_arm_p")
    b[1].number_input(f"Loss rules start once the lowest loss has reached ({u})", min_value=0.0, value=0.0, step=10.0, key="lv_gl_arm_l")
    st.caption("Highest profit = best PnL reached. Lowest loss = the smallest loss seen in the current loss spell (it restarts after the trade turns profitable). "
               "Example: lowest loss ₹100 and the loss now ₹150 -> loss grew 50%. Quantity changes (add / partial exit) restart the tracking.")


def live_ext_ui(E, title="Trade extremes (since entry)"):
    g, p = E.get("g") or {}, E.get("p") or {}
    if not g:
        return
    f = lambda d, k: "-" if d.get(k) is None else f"{d[k]:+,.2f}"  # noqa
    st.caption(f"📊 {title}")
    m = st.columns(6)
    m[0].metric("Highest profit", f"₹{max(g['hi'], 0):,.2f}", f"{max(p['hi'], 0):,.2f} pts")
    m[1].metric("Lowest profit", "-" if g.get("pmin") is None else f"₹{g['pmin']:,.2f}", "-" if p.get("pmin") is None else f"{p['pmin']:,.2f} pts")
    m[2].metric("Highest loss", f"₹{min(g['lo'], 0):,.2f}", f"{min(p['lo'], 0):,.2f} pts")
    m[3].metric("Lowest loss", "-" if g.get("nmax") is None else f"₹{g['nmax']:,.2f}", "-" if p.get("nmax") is None else f"{p['nmax']:,.2f} pts")
    m[4].metric("Highest points", f"{p['hi']:+,.2f}")
    m[5].metric("Lowest points", f"{p['lo']:+,.2f}")


def live_order_ui(L, cfg, ltp):
    """Buy / sell right now with stop-loss, target(s) and quantity set BEFORE entering (like a broker order ticket)."""
    ss = st.session_state
    with st.expander("🛒 Place order now (set SL / targets before entering)", expanded=True):
        msg = ss.get("_lv_msg")
        if msg and time.time() - msg[0] < 10:
            (st.success if msg[1] == "ok" else st.warning)(msg[2])
        if not L["running"]:
            st.info("Press **Start** first: the live engine provides the live price. Tick *Manual mode* below if you do not want the strategy to enter by itself.")
            return
        st.caption("Distances are in price points from the live price. 0 = none. Entry is at the current live price. "
                   + ("⚠️ Dhan orders are ON: this sends a real order." if cfg and cfg.get("dhan_orders") else "Paper mode: no broker order is sent."))
        for k_, v_ in (("lv_m_qty", int(cfg["qty"])), ("lv_m_sl", float(cfg.get("sl_pts", 0) or 0)), ("lv_m_tg", 0.0)):
            ss.setdefault(k_, v_)
        a, b, c = st.columns(3)
        a.number_input("Quantity", min_value=1, step=1, key="lv_m_qty")
        b.number_input("Stop-loss distance (points)", min_value=0.0, format="%.4f", key="lv_m_sl")
        c.number_input("Final target distance (points)", min_value=0.0, format="%.4f", key="lv_m_tg")
        st.caption("Optional partial targets: a part of the quantity exits at each target; the final target / SL handle what is left.")
        for k in (1, 2, 3):
            ss.setdefault(f"lv_m_tp{k}", 0.0)
            ss.setdefault(f"lv_m_tq{k}", 0)
            x, y, _ = st.columns([1, 1, 1])
            x.number_input(f"Target {k} distance (points)", min_value=0.0, format="%.4f", key=f"lv_m_tp{k}")
            y.number_input(f"Target {k} quantity", min_value=0, step=1, key=f"lv_m_tq{k}")
        st.checkbox("Move SL to entry once a partial target is hit", key="lv_m_be")
        r = st.columns(2)
        r[0].button("🟢 BUY / LONG", key="lv_m_buy", on_click=cb_live_manual, args=(1,), type="primary", **STRETCH)
        r[1].button("🔴 SELL / SHORT", key="lv_m_sell", on_click=cb_live_manual, args=(-1,), **STRETCH)


def live_scale_ui(L, slot, p, k, ltp, clicked):
    """Multiple targets + add / reduce quantity while the trade is open."""
    ss = st.session_state
    st.markdown("**🎯 Targets (partial exits)**")
    tps = p.get("tps") or []
    if not tps:
        st.caption("No partial targets. Add as many as you like; each exits its quantity when the price touches it.")
    for j, t in enumerate(tps):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"T{j + 1} · `{t['px']:,.2f}` · exit `{t['qty']}`")
        c2.button("✖", key=f"{k}_tpd{j}_{t['px']:.2f}", on_click=cb_live_tp, args=(slot, "del", j))
    ss.setdefault(k + "_tpx", float(round(ltp + p["side"] * max(ltp * 0.003, 0.05), 2)))
    ss.setdefault(k + "_tpq", max(1, int(p["qty"]) // 2))
    a, b, c = st.columns([2, 2, 2])
    a.number_input("Target price", key=k + "_tpx", format="%.4f")
    b.number_input("Quantity to exit", key=k + "_tpq", min_value=1, step=1)
    c.button("➕ Add target", key=k + "_tpa", on_click=cb_live_tp, args=(slot, "add", ss[k + "_tpx"], ss[k + "_tpq"]), **STRETCH)
    if clicked is not None:
        c.button(f"➕ Target at {clicked:,.2f}", key=k + "_tpc", on_click=cb_live_tp, args=(slot, "add", clicked, ss[k + "_tpq"]), **STRETCH)
    p["be_after_tp"] = st.checkbox("Move SL to entry after a target is hit", value=bool(p.get("be_after_tp")), key=k + "_be_tp")
    st.markdown("**📐 Dynamic trail**")
    t1, t2 = st.columns(2)
    for col, kind, nm in ((t1, "sl", "Trail stop-loss"), (t2, "tgt", "Trail target (display only)")):
        cur = p.get(kind if kind == "sl" else "tgt")
        dflt = abs(p["entry"] - cur) if cur is not None else max(ltp * 0.005, 0.05)
        ss.setdefault(f"{k}_t{kind}_d", float(round(dflt, 2)))
        ss.setdefault(f"{k}_t{kind}_on", bool((p.get("trail") or {}).get(kind)))
        col.checkbox(nm, key=f"{k}_t{kind}_on", on_change=cb_live_trail, args=(slot, kind))
        col.number_input("Distance (points)", key=f"{k}_t{kind}_d", min_value=0.0, format="%.4f", on_change=cb_live_trail, args=(slot, kind),
                         label_visibility="collapsed")
    st.caption("SL trail: the stop follows the best price at that distance and never moves back. Target trail is display only - it follows the best "
               "price but never exits the trade. Dragging or setting that level by hand turns its trail off.")
    st.markdown("**➕ Quantity**")
    ss.setdefault(k + "_q", max(1, int(p.get("qty0", p["qty"]))))
    d, e, f = st.columns([2, 2, 2])
    d.number_input("Quantity", key=k + "_q", min_value=1, step=1)
    e.button("➕ Add at market", key=k + "_qa", on_click=cb_live_qty, args=(slot, "add", ss[k + "_q"]), **STRETCH)
    f.button("➖ Exit part at market", key=k + "_qr", on_click=cb_live_qty, args=(slot, "red", ss[k + "_q"]), **STRETCH)
    st.caption(f"Open quantity {p['qty']} · average entry {pos_avg(p):,.2f}")
    if p.get("man"):
        st.button("🔓 Resume automatic SL / target logic", key=k + "_auto", on_click=cb_live_set, args=(slot, "auto", 0))


def live_adjust_ui(L, poss, ltp):
    """Move stop-loss / target of the open position(s) while live: number boxes, nudge buttons, breakeven, or click a level on the chart."""
    ss = st.session_state
    clicked = live_click_level()
    with st.expander("🎯 Adjust SL / target (live)", expanded=True):
        st.caption("Changes apply immediately to the running position (stop-loss and target are monitored by this app on every tick, "
                   "no broker order is modified) and the lines on the chart move at once. Drag the red SL or green target line on the chart to move it, or (tick *Pick a price level by clicking the chart*) click anywhere to pick a price "
                   "level, then press *Set SL here* / *Set target here*.")
        msg = ss.get("_lv_msg")
        if msg and time.time() - msg[0] < 10:
            (st.success if msg[1] == "ok" else st.warning)(msg[2])
        for slot, p in (("pos", L["pos"]), ("pos2", L.get("pos2"))):
            if not p:
                continue
            px = float(p.get("px", ltp)) if p.get("leg") else float(ltp)
            tag = f"BUY {p['leg']}" if p.get("leg") else ("LONG" if p["side"] > 0 else "SHORT")
            st.markdown(f"**{tag}** · entry `{_nz(p['entry'])}` · price `{_nz(px)}` · SL `{'—' if p['sl'] is None else _nz(p['sl'])}` · "
                        f"target `{'—' if p['tgt'] is None else _nz(p['tgt'])}`" + (" (display only)" if p.get("tgt_disp") else ""))
            k = f"lv_adj_{slot}"
            stamp = str(p["t_entry"])
            if ss.get(k + "_stamp") != stamp:                   # new position: prefill the boxes once
                ss[k + "_stamp"] = stamp
                ss[k + "_sl"] = float(p["sl"] if p["sl"] is not None else px - p["side"] * max(px * 0.005, 1e-4))
                ss[k + "_tg"] = float(p["tgt"] if p["tgt"] is not None else px + p["side"] * max(px * 0.005, 1e-4))
                ss[k + "_step"] = float(round(max(px * 0.001, 0.05), 2))
            a, b, c3 = st.columns(3)
            a.number_input("New stop-loss", key=k + "_sl", format="%.4f", step=float(ss[k + "_step"]))
            b.number_input("New target", key=k + "_tg", format="%.4f", step=float(ss[k + "_step"]))
            c3.number_input("Nudge step (points)", key=k + "_step", min_value=0.0001, format="%.4f")
            stp = float(ss[k + "_step"])
            r = st.columns(4)
            r[0].button("Set SL", key=k + "_bsl", on_click=cb_live_set, args=(slot, "sl", ss[k + "_sl"]), **STRETCH)
            r[1].button("Set target", key=k + "_btg", on_click=cb_live_set, args=(slot, "tgt", ss[k + "_tg"]), **STRETCH)
            r[2].button("SL → breakeven", key=k + "_be", on_click=cb_live_set, args=(slot, "sl", p["entry"]),
                        disabled=not (p["side"] * (px - p["entry"]) > 0), help="Only possible while the trade is in profit",
                        **STRETCH)
            r[3].button("Remove target", key=k + "_off", on_click=cb_live_set, args=(slot, "tgt_off", 0), disabled=p["tgt"] is None,
                        **STRETCH)
            n_ = st.columns(4)
            if p["sl"] is not None:
                n_[0].button("SL +step", key=k + "_slu", on_click=cb_live_set, args=(slot, "sl", p["sl"] + stp), **STRETCH)
                n_[1].button("SL −step", key=k + "_sld", on_click=cb_live_set, args=(slot, "sl", p["sl"] - stp), **STRETCH)
            if p["tgt"] is not None:
                n_[2].button("Target +step", key=k + "_tgu", on_click=cb_live_set, args=(slot, "tgt", p["tgt"] + stp), **STRETCH)
                n_[3].button("Target −step", key=k + "_tgd", on_click=cb_live_set, args=(slot, "tgt", p["tgt"] - stp), **STRETCH)
            if clicked is not None and not p.get("leg"):
                st.markdown(f"📍 Clicked level on chart: **{clicked:,.2f}**")
                q = st.columns(2)
                q[0].button(f"Set SL here ({clicked:,.2f})", key=k + "_csl", on_click=cb_live_set, args=(slot, "sl", clicked), **STRETCH)
                q[1].button(f"Set target here ({clicked:,.2f})", key=k + "_ctg", on_click=cb_live_set, args=(slot, "tgt", clicked), **STRETCH)
            if not p.get("leg"):
                live_scale_ui(L, slot, p, k, ltp, clicked)


def live_chart_block(L, cfg):
    """The live candle chart. Drawn on full script runs only (new candle / position change / your clicks); in between the browser
    patches the forming candle and the lines (see live_patch_js)."""
    v = L["view"]
    if not v or not cfg:
        return
    is_st = cfg["strategy"] == STRADDLE
    pos = None if is_st else (L["pos"] or L.get("pos2"))
    c_ = st.columns([2, 2, 3])
    nbars = c_[0].slider("Candles shown", 20, 300, 80, key="lv_nbars")
    follow = c_[1].checkbox("Follow latest candle", value=True, key="lv_follow", help="Each new candle re-centres the chart on the latest candles. "
                            "Untick to keep your own zoom / pan.")
    pick = c_[2].checkbox("Pick a price level by clicking the chart", value=False, key="lv_pick",
                          help="Off = smooth dragging of the SL / target lines (recommended). On = every click on the chart is read as a level to pick, "
                               "which reloads the chart and can interrupt a drag.")
    pv = dict(pos, entry=pos_avg(pos)) if pos else None
    ev = plot(candle_fig(v["df"], v["ov"], f"{cfg['sym']} ({cfg['tf']})", cfg["sym"], cfg["tf"], pos=pv, height=560,
                         uirev=(f"live-{v['df'].index[-1]}-{nbars}" if follow else "live-fixed"),
                         live=True, click=bool(pos) and pick, view=nbars),
              "live_chart", ns="lv_", sym=cfg["sym"], df=v["df"], tf=cfg["tf"], k=cfg.get("swing_k"), on_select=bool(pos) and pick, drag_lines=bool(pos))
    try:
        pts = ev.selection.points if ev is not None else []
        y_ = float(pts[-1]["y"]) if pts else None
    except Exception:  # noqa
        y_ = None
    if y_ is not None and y_ != L.get("_click_seen"):
        L["_click_seen"], L["_click"] = y_, y_            # a new click on the chart: offer it in the adjust panel
    if not pos:
        L["_click"] = None
    if v["extras"]:
        for k in ("t1", "t2"):
            nm, d, ov = v["extras"][k]
            plot(candle_fig(d, ov, f"{nm} ({cfg['tf']})", nm, cfg["tf"], height=340, uirev=f"live{k}"),
                 f"live_{k}", ns="lv_", sym=nm, df=d, tf=cfg["tf"], k=cfg.get("swing_k"))
    L["chart_sig"] = live_sig(L)


def live_tail():
    """Returns + activity log (own fragment so they keep updating below the chart)."""
    L = live_state()
    if L["trades"]:
        with st.expander("📈 Returns (closed live trades)", expanded=False):
            returns_section(pd.DataFrame(L["trades"]), "lv_ret", "Live returns")
    with st.expander("Activity log"):
        st.code("\n".join(reversed(L["log"][-25:])) or "—")


def live_panel():
    st.session_state["_grp"] = "Live"
    """Fragment body - only this block re-runs every few seconds."""
    L = live_state()
    cfg = L["cfg"] or st.session_state.get("_cfg_now")
    if L["running"]:
        try:
            live_tick(L)
        except Exception as e:  # noqa
            L["err"] = f"{type(e).__name__}: {e}"
    if (L["running"] and not st.session_state.get("_lv_full") and L.get("chart_sig") is not None and L.get("view")
            and live_sig(L) != L["chart_sig"]):
        st.rerun()                                           # new candle / position change: redraw the chart once
    alert_flush()
    poss, ltp, pos = live_positions(L), L["ltp"], L["pos"]
    is_st = bool(cfg and cfg["strategy"] == STRADDLE)
    if L["running"] and poss:
        lab = " + ".join((f"BUY {p['leg']}" if p.get("leg") else reco(p["side"], cfg["segment"])) for p in poss)
        st.success(f"🟢 **POSITION ACTIVE — {lab}**  ·  entered {fmt_ts(poss[0]['t_entry'])} IST")
    elif L["running"]:
        st.info("🔵 **Running — no open position, waiting for a signal**")
    else:
        st.warning("⏹ **Stopped** — press Start to begin live trading" + ("  ·  position closed" if not poss else ""))
    if L["err"]:
        st.error(("Data error (will retry automatically): " if L["running"] else "") + L["err"])
    if L["stale"] and L["running"]:
        st.caption("⚠ Latest candle is old - market may be closed; values are not changing.")
    for w in L["warn"]:
        st.caption(f"⚠ {w}")
    if ltp is None:
        st.caption("No live data yet.")
        return
    c = st.columns(5)
    c[0].metric("LTP", _nz(ltp))
    if is_st:
        legs, tot = [], 0.0
        S_ = L.get("st") or {}
        for slot, nm in (("pos", "CE"), ("pos2", "PE")):
            p = L[slot]
            if p:
                px = p.get("px", p["entry"])
                g, pts = pos_pnl(p, px)
                tot += g
                legs.append({"Leg": f"BUY {nm} {S_.get('K', {}).get(nm, 0):g}", "Status": "OPEN", "Qty": p["qty"], "Entry": round(p["entry"], 4),
                             "Premium now": round(px, 4), "Source": p.get("src", "model"),
                             "SL": None if p["sl"] is None else round(p["sl"], 4),
                             "Target": None if p["tgt"] is None else round(p["tgt"], 4),
                             "Dist to SL": None if p["sl"] is None else round(px - p["sl"], 4),
                             "Dist to target": None if p["tgt"] is None else round(p["tgt"] - px, 4),
                             "Adds": len(p["adds"]), "PnL": round(g, 2), "Points": round(pts, 4),
                             "Return %": round(pts / p["entry"] * 100, 3)})
            else:
                legs.append({"Leg": f"{nm} leg", "Status": "closed"})
        closed = [t for t in L["trades"] if t.get("Strategy") == STRADDLE and t.get("Entry Time (IST)", "") >= fmt_ts(L.get("started"))]
        c[1].metric("Open legs", len(poss))
        c[2].markdown(pnl_md("Closed legs PnL (this run)", float(sum(t["Net PnL"] for t in closed))))
        c[3].metric("Strikes (CE / PE)", (f"{S_['K']['CE']:g} / {S_['K']['PE']:g}" if S_ else "-"))
        c[4].markdown(pnl_md("Combined live PnL (open legs)", float(tot)))
        if S_:
            st.markdown(f"**Expiry: {S_['exp'].strftime('%a %d %b %Y')}** (15:30 IST) · IV {S_['iv'] * 100:.1f}% · price source: {S_['src']}"
                        + (f"  \n⚠ {S_['msg']}" if S_.get("msg") else ""))
        cy_, A_ = L.get("cyc"), L.get("avg")
        if A_ and poss:
            a_now = st_avg_now(L)
            tot_ = st_cycle_total(L)
            pct_ = tot_ / cy_["cost"] * 100 if cy_ and cy_.get("cost") else 0.0
            col_ = "green" if tot_ > 0 else "red" if tot_ < 0 else "gray"
            m_ = st.columns(5)
            m_[0].metric("Average entry price", f"{A_['entry']:,.2f}")
            m_[1].metric("Average price now", f"{a_now:,.2f}" if a_now is not None else "-", None if a_now is None else f"{a_now - A_['entry']:+,.2f}")
            m_[2].metric("Average SL", "-" if A_["sl"] is None else f"{A_['sl']:,.2f}")
            m_[3].metric("Average target" + (" (display)" if A_["tgt_disp"] else ""), "-" if A_["tgt"] is None else f"{A_['tgt']:,.2f}")
            m_[4].markdown(f"Combined PnL %  \n### :{col_}[{pct_:+.2f}%]  \n:{col_}[₹{tot_:+,.2f}]")
        if cy_ and cy_.get("ext") and poss:
            live_ext_ui(cy_["ext"], "Combined straddle extremes (₹ = points here)")
        if cy_ and poss:
            st.markdown(f"**This cycle - combined PnL:** now {st_cycle_total(L):+,.2f} · highest {cy_['hi']:+,.2f} · lowest {cy_['lo']:+,.2f} (₹, before charges)")
        ldf = pd.DataFrame(legs)
        st.dataframe(style_pnl(ldf, ["PnL", "Points", "Return %"]), hide_index=True, **STRETCH)
        downloads(ldf, "live_open_legs", "lv_legs")
    elif pos:
        g, pts = pos_pnl(pos, ltp)
        c[1].metric("Avg entry", _nz(sum(px * q for px, q in pos_legs(pos)) / pos["qty"]))
        c[2].metric("Stop-loss", "—" if pos["sl"] is None else _nz(pos["sl"]))
        c[3].metric("Target" + (" (display)" if pos["tgt_disp"] else ""), "—" if pos["tgt"] is None else _nz(pos["tgt"]))
        avg_e = sum(px * q for px, q in pos_legs(pos)) / pos["qty"]
        c[4].markdown(pnl_md("Live PnL", float(g)) + f"  \n{pts:+,.2f} pts · {pts / avg_e * 100:+.2f}%")
        d = st.columns(5)
        d[0].metric("Highest in trade", _nz(pos["hi"]))
        d[1].metric("Lowest in trade", _nz(pos["lo"]))
        d[2].metric("Distance to SL", "—" if pos["sl"] is None else _nz(pos["side"] * (ltp - pos["sl"])))
        d[3].metric("Distance to target", "—" if pos["tgt"] is None else _nz(pos["side"] * (pos["tgt"] - ltp)))
        d[4].metric("Duration", str(pd.Timestamp.now(tz=IST) - pd.Timestamp(pos["t_entry"])).split(".")[0])
        live_ext_ui(pos.get("ext") or {})
        _v = L.get("view")
        if _v and pos["sl"] is not None and pos["tgt"] is not None and not pos.get("tgt_disp"):
            _pp = pop_trade(_v["df"], cfg["tf"], pos["side"], avg_e, pos["sl"], pos["tgt"])
            st.markdown(pop_md(_pp, "Probability of profit (this position: target before stop)"), unsafe_allow_html=True)
        if cfg and (cfg["scale"]["on"] or pos["adds"]):
            e = st.columns(5)
            e[0].metric("Quantity", pos["qty"], f"+{pos['qty'] - pos['qty0']} added" if pos["adds"] else None)
            e[1].metric("Scale-in steps (fav / against)", f"{pos['sc_fav']} / {pos['sc_adv']}")
            e[2].metric("Entry (first)", _nz(pos["entry"]))
    else:
        for x, lab in zip(c[1:], ("Entry", "Stop-loss", "Target", "Live PnL")):
            x.metric(lab, "—")
    st.markdown("**Strategy board**")
    b1, b2 = st.columns(2)
    rows = [{"Parameter": k, "Live (forming)": round(v[0], 4), "Last closed": round(v[1], 4)} for k, v in L["info"].items()]
    if rows:
        b1.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    lines = []
    for k, v in L["gap"].items():
        lines.append(f"- **{k}** = `{v:,.4f}` → " + ("needs +" if v < 0 else "needs −") + f"`{abs(v):,.4f}` to cross zero (signal)")
    for p in poss:
        tag = (f"{p['leg']} " if p.get("leg") else "")
        pl_ = p.get("px", ltp) if p.get("leg") else ltp
        if p["sl"] is not None:
            lines.append(f"- **{tag}Exit:** SL in `{p['side'] * (pl_ - p['sl']):,.4f}`")
        if p["tgt"] is not None and not p["tgt_disp"]:
            lines.append(f"- **{tag}Exit:** target in `{p['side'] * (p['tgt'] - pl_):,.4f}`")
    if poss and cfg and (cfg["sl_mode"] in EXIT_MODES or cfg["tg_mode"] in EXIT_MODES):
        lines.append("- **Exit:** waiting for opposite signal / reverse crossover on candle close")
    if L["sig_age"] and not is_st:
        s, a = L["sig_age"]
        lines.append(f"- Last strategy signal: **{reco(s, cfg['segment'])}**, {a} candle(s) ago")
    b2.markdown("\n".join(lines) if lines else "_No gap metrics for this strategy._")
    if L["last_tick"] is not None:
        st.caption(f"Last update {L['last_tick'].strftime('%H:%M:%S')} IST · refresh every {LIVE_REFRESH_SEC}s · "
                   f"≥{REQUEST_DELAY}s between data requests")
    if poss:
        live_adjust_ui(L, poss, ltp)
    elif not is_st:
        live_order_ui(L, cfg, ltp)
    if poss and not is_st:
        st.html("<style>.st-key-lv_drag{position:absolute;left:-9999px;height:0;overflow:hidden;}</style>")
        st.text_input("lv_drag", key="lv_drag", on_change=cb_live_drag, label_visibility="collapsed")
    live_patch_js(L, cfg)


def tab_live(cfg):
    st.subheader("📡 Live trading")
    L = live_state()
    shown = L["cfg"] if L["running"] and L["cfg"] else cfg
    st.dataframe(pd.DataFrame([cfg_summary(shown)]), hide_index=True, **STRETCH)
    if L["running"] and shown is not cfg:
        st.caption("Running with the configuration above (sidebar edits apply after Stop → Start).")
    bad = straddle_ready(cfg)
    if bad:
        st.warning(bad)
    c1, c2, c3 = st.columns(3)
    c1.button("▶ Start", type="primary", on_click=cb_start, args=(cfg,), disabled=L["running"] or bool(bad), key="lv_start")
    c2.button("⏹ Stop (square off & stop)", on_click=cb_stop, disabled=not L["running"], key="lv_stop")
    c3.button("✖ Manual square-off", on_click=cb_square, disabled=not (L["running"] and live_positions(L)), key="lv_sq")
    st.checkbox("🖐 Manual mode: the strategy will not open trades by itself (use the order ticket below the chart summary)", key="lv_manual_only")
    live_skip_ui()
    live_giveback_ui()
    if cfg["dhan_orders"]:
        with st.expander("Dhan security ids (verify before trading)", expanded=True):
            if st.button("Resolve security ids now", key="lv_resolve"):
                df, _, _, _ = load_for(cfg)
                spot = float(df["close"].iloc[-1]) if df is not None else 0.0
                with st.spinner("Reading Dhan security master…"):
                    st.session_state["_ids"] = dhan_resolve_all(cfg, spot)
            ids = st.session_state.get("_ids")
            if ids:
                rows = [{"leg": k, **{kk: vv for kk, vv in v.items() if kk != "strikes"}} for k, v in ids.items()
                        if isinstance(v, dict) and k != "segment"]
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
                    downloads(pd.DataFrame(rows), "dhan_security_ids", "lv_ids")
                else:
                    st.warning(str(ids))
            if L["order_log"]:
                st.dataframe(pd.DataFrame(L["order_log"]), hide_index=True, **STRETCH)
                downloads(pd.DataFrame(L["order_log"]), "dhan_order_log", "lv_ord")
    st.session_state["_lv_full"] = True
    frag = st.fragment(run_every=LIVE_REFRESH_SEC if L["running"] else None)(live_panel)
    frag()
    live_chart_block(L, L["cfg"] or st.session_state.get("_cfg_now"))
    st.session_state["_lv_full"] = False
    st.fragment(run_every=LIVE_REFRESH_SEC if L["running"] else None)(live_tail)()


# ----------------------------------------------------------------------------
# Trade history (live trades only)
# ----------------------------------------------------------------------------
def hist_hilo_plot(tr):
    """Per trade: the best open profit and worst open loss reached while the trade was live, against what it finally made."""
    d = tr.copy()
    qty = d["Qty"].to_numpy(float) if "Qty" in d else np.ones(len(d))
    hi = d["Highest PnL"] if "Highest PnL" in d else pd.Series(np.nan, index=d.index)
    lo = d["Lowest PnL"] if "Lowest PnL" in d else pd.Series(np.nan, index=d.index)
    if "Max Profit (pts)" in d:
        hi = hi.fillna(pd.Series(d["Max Profit (pts)"].to_numpy(float) * qty, index=d.index))
    if "Max Loss (pts)" in d:
        lo = lo.fillna(pd.Series(-d["Max Loss (pts)"].to_numpy(float) * qty, index=d.index))
    d["_hi"], d["_lo"], d["_fin"] = hi.astype(float), lo.astype(float), d["PnL"].astype(float)
    d["_lab"] = [f"{str(a)[5:16]} {l_}".strip() for a, l_ in zip(d["Entry Time (IST)"], d["Leg"] if "Leg" in d else [""] * len(d))]
    basis = "Each trade (leg)"
    if "Combined Highest PnL" in d and d["Combined Highest PnL"].notna().any():
        basis = st.radio("Straddle / strangle view", ["Each trade (leg)", "Whole straddle (CE + PE combined)"], horizontal=True, key="hist_hl_basis")
    if basis.startswith("Whole"):
        g = d[d["Combined Highest PnL"].notna()].groupby("Entry Time (IST)", sort=False)
        d = pd.DataFrame({"_hi": g["Combined Highest PnL"].first(), "_lo": g["Combined Lowest PnL"].first(), "_fin": g["PnL"].sum()}).reset_index()
        d["_lab"] = d["Entry Time (IST)"].astype(str).str[5:16] + " straddle"
    d = d.reset_index(drop=True)
    fg = go.Figure()
    fg.add_trace(go.Bar(x=d.index + 1, y=d["_hi"], name="Highest profit reached", marker_color="#26a69a", customdata=d["_lab"], hovertemplate="%{customdata}<br>Highest: ₹%{y:,.2f}<extra></extra>"))
    fg.add_trace(go.Bar(x=d.index + 1, y=d["_lo"], name="Lowest loss reached", marker_color="#ef5350", customdata=d["_lab"], hovertemplate="%{customdata}<br>Lowest: ₹%{y:,.2f}<extra></extra>"))
    fg.add_trace(go.Scatter(x=d.index + 1, y=d["_fin"], mode="markers+lines", name="Final PnL (booked)", line=dict(color="#ffd400", width=1, dash="dot"),
                            marker=dict(symbol="diamond", size=10, color="#ffd400", line=dict(color="#000", width=1)), customdata=d["_lab"],
                            hovertemplate="%{customdata}<br>Final: ₹%{y:,.2f}<extra></extra>"))
    fg.update_layout(template="plotly_dark", height=420, barmode="relative", title="Highest profit and lowest loss reached inside each trade vs the final PnL (₹, before charges)",
                     xaxis_title="Trade # (oldest first)", yaxis_title="₹", legend=dict(orientation="h", y=1.1), margin=dict(t=70))
    st.plotly_chart(fg, key="hist_hl_fig", **STRETCH)
    ok = d.dropna(subset=["_hi", "_lo"])
    if len(ok):
        gave = (ok["_hi"] - ok["_fin"]).clip(lower=0)
        st.caption(f"Average best open profit **₹{ok['_hi'].mean():,.2f}** · average worst open loss **₹{ok['_lo'].mean():,.2f}** · average final **₹{ok['_fin'].mean():,.2f}** · "
                   f"average profit given back before exit **₹{gave.mean():,.2f}**. Bars up = the most the trade was ever in profit; bars down = the deepest it ever went into loss; "
                   "the diamond = what it finally booked. Values come from prices seen while the trade was live.")


def history_panel():
    L = live_state()
    tr = pd.DataFrame(L["trades"])
    if tr.empty:
        st.info("No live trades yet. Trades appear here automatically as soon as they are squared off or exited.")
        return
    m = compute_metrics(tr)
    show_metrics({k: m[k] for k in ["Total trades", "Winning trades", "Losing trades", "Accuracy %", "Points won",
                                    "Points lost", "Net points", "PnL before charges", "Total charges", "PnL after charges"]})
    cols = ["Entry Time (IST)", "Exit Time (IST)", "Ticker", "Timeframe", "Strategy", "Leg", "Recommendation", "Entry Price",
            "Exit Price", "Highest Price", "Lowest Price", "Highest PnL", "Lowest PnL", "Highest Profit", "Lowest Profit", "Highest Loss", "Lowest Loss", "Highest Points", "Lowest Points",
            "Combined Highest PnL", "Combined Lowest PnL", "Points", "Return %", "Net Return %", "Qty", "Adds", "PnL", "Charges", "Net PnL", "Duration", "Exit Reason"]
    st.dataframe(style_pnl(tr[[c for c in cols if c in tr.columns]].iloc[::-1], ["Points", "Return %", "Net Return %", "PnL", "Net PnL", "Highest PnL", "Lowest PnL",
                                                                                   "Combined Highest PnL", "Combined Lowest PnL"]), hide_index=True, **STRETCH)
    downloads(tr, "live_trades", "hist")
    if st.checkbox("📊 Plot highest profit / lowest loss of each trade", value=False, key="hist_hl"):
        hist_hilo_plot(tr)
    returns_section(tr, "hist", "📈 Returns (live trades)")


def tab_history():
    st.subheader("📜 Trade history (live trades)")
    L = live_state()
    frag = st.fragment(run_every=LIVE_REFRESH_SEC if L["running"] else None)(history_panel)
    frag()
    if L["trades"] and st.button("Clear history", key="hist_clear"):
        L["trades"] = []
        st.rerun()


# ----------------------------------------------------------------------------
# Optimization
# ----------------------------------------------------------------------------
OBJECTIVES = ["Risk reward (target = RR × SL)", "Accuracy", "Net PnL", "Sharpe ratio", "Expectancy",
              "Lowest max drawdown", "Highest profit"]


def obj_score(m, obj):
    if obj.startswith("Risk"):
        return m["Net points"]
    return {"Accuracy": m["Accuracy %"] + 1e-6 * m["Net points"], "Net PnL": m["PnL after charges"],
            "Sharpe ratio": m["Sharpe ratio"], "Expectancy": m["Expectancy"],
            "Lowest max drawdown": -m["Max drawdown"], "Highest profit": m["Points won"]}[obj]


def sig4(x):
    return float(f"{x:.4g}")


def apply_opt(idx):
    rows, snap = st.session_state.get("opt_rows", []), st.session_state.get("opt_snap", {})
    if idx >= len(rows):
        return
    r = rows[idx]
    for k, v in snap.items():
        st.session_state[k] = v
    sp = r.get("_sp") or {}
    extra = dict(r.get("_ov") or {"sb_sl_mode": "Custom points", "sb_sl_pts": float(r["SL pts"]), "sb_tg_mode": "Custom points",
                                    "sb_tg_pts": float(r["Target pts"])})
    if "hy" in sp:
        h = sp["hy"]
        extra.update(sb_strategy="Hybrid", sb_hy_sel=list(h["sel"]), sb_hy_mode=h["mode"], sb_hy_win=int(h["win"]), sb_hy_n=int(h["n"]))
        for nm, p in sp.get("sp", {}).items():
            for pk, pv in p.items():
                extra[f"sp_{slug(nm)}_{pk}"] = pv
    else:
        extra["sb_strategy"] = r["Strategy"]
        for pk, pv in sp.get("p", {}).items():
            extra[f"sp_{slug(r['Strategy'])}_{pk}"] = pv
    apply_to_sidebar(r["Symbol"], r["TF"], r["Period"], extra=extra,
                     msg=f"Applied rank {r['Rank']}: {r['Symbol']} · {r['TF']}/{r['Period']} · {r['Strategy']} · SL {r['SL type']} {r['SL param']} / Target {r['Target type']} {r['Target param']}")


# SL / target families searched by the optimiser: mode -> None (no parameter) or (cfg key, sidebar widget key, grid | f(atr) -> grid).
# "Trailing SL (points)", "Step trail" and "Trailing target (display only)" are deliberately absent: tick-style trailing in points is not
# reproducible on candle data (it is optimistic / misleading); candle- and swing-based trails are.
OPT_SL = {
    "Custom points": ("sl_pts", "sb_sl_pts", lambda a: [a * m for m in (0.5, 1, 1.5, 2, 3, 4)]),
    "Fixed percentage": ("sl_pct", "sb_sl_pct", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]),
    "ATR based SL": ("sl_atr_mult", "sb_sl_atr", [1.0, 1.5, 2.0, 2.5, 3.0]),
    "Current candle low/high": None, "Previous candle low/high": None,
    "Trailing current candle low/high": None, "Trailing previous candle low/high": None,
    "Trailing current swing low/high": None, "Trailing previous swing low/high": None,
    "Strategy based exit (opposite signal)": None, "Reverse EMA crossover": None,
    "Chandelier exit (ATR trail from extreme)": ("sl_ch_mult", "sb_sl_ch", [2.0, 3.0, 4.0]),
    "Supertrend trailing SL": ("sl_st_factor", "sb_sl_stf", [2.0, 3.0, 4.0]),
    "Parabolic SAR trailing SL": ("sl_psar_af", "sb_sl_paf", [0.01, 0.02, 0.03]),
    "Breakeven + R-multiple ladder": ("sl_atr_mult", "sb_sl_atr", [1.0, 1.5, 2.0]),
    "EMA trailing SL": ("sl_ema_len", "sb_sl_ema", [9, 21, 50]),
    "Structure SL (pivot ± ATR buffer)": ("sl_buf", "sb_sl_buf", [0.25, 0.5, 1.0]),
    "ATR SL + time stop": ("sl_atr_mult", "sb_sl_atr", [1.5, 2.0, 3.0]),
    MONEY_SL_C: ("sl_money", "sb_sl_money", lambda a, q: [a * q * m for m in (0.5, 1, 1.5, 2, 3)]),
}
OPT_TG = {
    "Custom points": ("tg_pts", "sb_tg_pts", lambda a: [a * m for m in (1, 2, 3, 4, 6)]),
    "Fixed percentage": ("tg_pct", "sb_tg_pct", [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]),
    "ATR based target": ("tg_atr_mult", "sb_tg_atr", [1.5, 2.0, 3.0, 4.0]),
    "Risk reward": ("tg_rr", "sb_tg_rr", [1.0, 1.5, 2.0, 3.0]),
    "Current candle low/high": None, "Previous candle low/high": None,
    "Trailing current candle low/high": None, "Trailing previous candle low/high": None,
    "Trailing current swing low/high": None, "Trailing previous swing low/high": None,
    "Strategy based exit (opposite signal)": None, "Reverse EMA crossover": None,
    "Structure target (next pivot level)": None, "Fibonacci extension target": ("tg_fib", "sb_tg_fib", [1.0, 1.272, 1.618]),
    "Pivot point target (prev-day R1/S1)": None, "Previous day high/low target": None,
    "Adaptive ATR target (ADX scaled)": None, "Bollinger opposite-band target": None,
    "Profit give-back (peak retrace %)": ("gb_pct", "sb_gb_pct", [25.0, 40.0, 60.0]), "No target": None,
    MONEY_TG_C: ("tg_money", "sb_tg_money", lambda a, q: [a * q * m for m in (1, 2, 3, 4, 6)]),
}


def opt_grid(table, mode, atr, qty=1.0):
    spec = table[mode]
    if spec is None:
        return [({}, {}, "")]
    ck, wk, vals = spec
    if callable(vals):
        try:
            vals = vals(atr, qty)
        except TypeError:
            vals = vals(atr)
    out, seen = [], set()
    for v in vals:
        v = sig4(v)
        if v in seen or v <= 0:
            continue
        seen.add(v)
        v = int(v) if ck == "sl_ema_len" else float(v)
        out.append(({ck: v}, {wk: v}, f"{v:g}"))
    return out


def opt_sample(items, cap):
    if len(items) <= cap:
        return items
    ix = np.unique(np.linspace(0, len(items) - 1, int(cap)).round().astype(int))
    return [items[i] for i in ix]


OPT_FILTERS = {
    "adx": "ADX", "bos": "Break of structure (BOS)", "choch": "Change of character (CHoCH)", "fvg": "Fair value gap",
    "liq": "Liquidity sweep", "demand": "Demand zone sustain", "supply": "Supply zone sustain", "vol": "Volume Nx average",
    "oi": "Absolute OI", "doi": "Change in OI", "regime": "Change in regime", "st": "Supertrend", "vwap": "VWAP",
    "macd": "MACD", "bb": "Bollinger bands", "rsi": "RSI range", "angle": "Crossover angle",
    "ema20": "Price vs EMA 20", "sma20": "Price vs SMA 20", "ema63": "Price vs EMA 63",
    "sma50d": "Price vs 50-day SMA", "sma100d": "Price vs 100-day SMA", "sma200d": "Price vs 200-day SMA",
}


def flt_active(F):
    return [k for k in OPT_FILTERS if (F["ma"].get(k) if k in F["ma"] else F.get(k, {}).get("on"))]


def flt_with(F, keys):
    """Copy of the filter dict where exactly `keys` are ON (parameters from the sidebar / defaults), all others OFF."""
    import copy
    G = copy.deepcopy(F)
    ks = set(keys)
    for k in OPT_FILTERS:
        if k in G["ma"]:
            G["ma"][k] = k in ks
        elif k in G:
            G[k]["on"] = k in ks
    return G


def flt_ov(keys):
    ks = set(keys)
    return {f"sb_f_{k}": (k in ks) for k in OPT_FILTERS}


def tab_optimize(cfg):
    st.subheader("🎯 Optimization")
    st.caption("Each combination is back-tested with the same engine as the Backtesting tab (entry on next candle open, SL checked before target). "
               "Entry filters, flip, costs and quantity come from the sidebar. SL / target are searched; the strategy is chosen below.")
    syms = ticker_multi("op", default=["Indices · NIFTY 50"])
    c1, c2 = st.columns(2)
    tfs = c1.multiselect("Timeframes", TF_LIST, default=["1m"], key="op_tf")
    allp = sorted({p for v in TF_PERIODS.values() for p in v}, key=period_days)
    pers = c2.multiselect("Periods", allp, default=["7d"], key="op_per")
    s1, s2 = st.columns([1, 4])
    all_on = s1.checkbox("All strategies", value=False, key="op_all")
    opts = list(STRATS.keys()) + ["Hybrid (sidebar selection)"]
    dflt = cfg["strategy"] if cfg["strategy"] in STRATS else ("Hybrid (sidebar selection)" if cfg["strategy"] == "Hybrid" else "EMA/SMA Crossover")
    st.session_state.setdefault("op_strats", [dflt])
    st.session_state["op_strats"] = [x for x in st.session_state["op_strats"] if x in opts]
    if all_on:
        strats = opts
        s2.caption(f"All {len(opts)} strategies selected (Hybrid uses the strategies ticked in the sidebar).")
    else:
        strats = s2.multiselect("Strategies to optimize", opts, key="op_strats")
    st.caption("Strategy parameters: sidebar values for the active strategy, defaults for the others. "
               "Simple Buy / Sell and price-threshold strategies are not listed (they do not produce repeated signals).")
    methods = st.multiselect("SL / target search (combine freely)", ["Auto grid", "Greedy search", "Manual lists"],
                             default=["Auto grid"], key="op_methods")
    man_sl, man_tg = "", ""
    if "Manual lists" in methods:
        m1, m2 = st.columns(2)
        man_sl = m1.text_input("Manual SL points (comma separated)", "10,20,30", key="op_msl")
        man_tg = m2.text_input("Manual target points (comma separated)", "20,40,60", key="op_mtg")
    st.markdown("**SL / target types to search**")
    st.caption("Points are only one option: also search percentage, ATR, candle / swing based trails, strategy exits, pivots, Fibonacci, Bollinger and more. "
               "Every type gets its own small parameter grid. 'Custom points' × 'Custom points' uses the search methods above. Tick-style trailing (points) is "
               "left out on purpose - candle data cannot replay it faithfully; the candle / swing trails are exact on candles.")
    x1, x2, x3 = st.columns([2, 2, 1])
    sl_sel = x1.multiselect("SL types", list(OPT_SL), default=["Custom points"], key="op_sl_types")
    tg_sel = x2.multiselect("Target types", list(OPT_TG), default=["Custom points"], key="op_tg_types")
    pair_cap = x3.number_input("Max combos per SL × target pair", min_value=1, value=36, step=4, key="op_pair_cap")
    c1, c2, c3, c4 = st.columns(4)
    obj = c1.selectbox("Optimize by", OBJECTIVES, key="op_obj")
    rr_t = c2.number_input("RR (1:x)", min_value=0.01, value=2.0, step=0.5, key="op_rr")
    min_acc = c2.number_input("Target accuracy %", min_value=0.0, max_value=100.0, value=90.0, step=1.0, key="op_acc")
    min_tr = c3.number_input("Min trades", min_value=0, value=30, step=1, key="op_mintr")
    min_comb = c4.number_input("Min combinations per series & strategy", min_value=1, value=150, step=10, key="op_mincomb")
    top_n = c4.number_input("Rows to show", min_value=1, value=50, step=10, key="op_top")
    st.markdown("**Entry filters**")
    fa, fb = st.columns([1, 4])
    f_all = fa.checkbox("Select all", value=False, key="op_f_all")
    st.session_state.setdefault("op_f_sel", flt_active(cfg["flt"]))
    if f_all:
        f_sel = list(OPT_FILTERS)
        fb.caption("All entry filters selected (parameters from the sidebar when a filter is ON there, defaults otherwise).")
    else:
        f_sel = fb.multiselect("Entry filters to apply", list(OPT_FILTERS), format_func=lambda k: OPT_FILTERS[k], key="op_f_sel",
                               help="Default = the filters switched ON in the sidebar. Empty = no entry filter.")
    f_mode = st.radio("How to use the selected filters", ["All together (AND)", "Compare: none / each alone / all together", "Compare: none vs all together"],
                      horizontal=True, key="op_f_mode", disabled=not f_sel)
    if not f_sel:
        fsets = [("none", [])]
    elif f_mode.startswith("All"):
        fsets = [(" + ".join(f_sel) if len(f_sel) <= 4 else f"{len(f_sel)} filters", list(f_sel))]
    elif "each alone" in f_mode:
        fsets = [("none", [])] + [(k, [k]) for k in f_sel] + ([("ALL: " + str(len(f_sel)), list(f_sel))] if len(f_sel) > 1 else [])
    else:
        fsets = [("none", []), ("ALL: " + str(len(f_sel)), list(f_sel))]
    pairs = [(t, p) for t in tfs for p in pers if p in TF_PERIODS[t]]
    rr_only_ui = obj.startswith("Risk")
    pts_pair = "Custom points" in sl_sel and ("Custom points" in tg_sel or rr_only_ui)
    gen_pairs = [(a_, b_) for a_ in sl_sel for b_ in (["Risk reward"] if rr_only_ui else tg_sel)
                 if not (a_ == "Custom points" and (b_ == "Custom points" or rr_only_ui))]
    runs = len(syms) * len(pairs) * len(strats) * len(fsets)
    st.caption(f"{len(syms)} tickers × {len(pairs)} timeframe/period pairs × {len(strats)} strategies × {len(fsets)} filter set(s) = {runs} optimisation runs · "
               f"≥{REQUEST_DELAY}s between data requests (each series is fetched once and reused for every strategy) · "
               f"{len(gen_pairs)} extra SL × target type pair(s)" + (" + the points search" if pts_pair and methods else ""))
    if st.button("🚀 Run optimization", type="primary", key="op_run", disabled=not (syms and pairs and strats and ((methods and pts_pair) or gen_pairs))):
        rows, skipped = [], []
        prog = st.progress(0.0, text="Starting…")
        live_box = st.empty()
        total, done = max(runs, 1), 0
        rr_only = obj.startswith("Risk")

        def show_partial():
            """Best results found so far, refreshed after every strategy / filter run while the search is still going."""
            if not rows:
                return
            d_ = pd.DataFrame(rows)
            ok_ = d_[d_["Trades"] >= min_tr]
            if obj == "Accuracy":
                ok_ = ok_[ok_["Accuracy %"] >= min_acc]
            if not len(ok_):
                ok_ = d_
            d_ = ok_.sort_values("Score", ascending=False).head(min(int(top_n), 15)).reset_index(drop=True)
            d_.insert(0, "Rank", d_.index + 1)
            with live_box.container():
                st.markdown(f"**⏳ Results so far** - {len(rows)} combinations tested, {done}/{total} runs done (best {len(d_)} shown; the table is final when the run ends)")
                st.dataframe(bold_cols(d_.drop(columns=["Score", "_sp", "_ov"], errors="ignore"), ["Probability of profit %"]), hide_index=True, **STRETCH)
        for sym in syms:
            for tf, per in pairs:
                cc0 = {**cfg, "sym": sym, "tf": tf, "period": per}
                df, ex, start, msg = load_for(cc0, sym, tf, per)
                if df is None:
                    skipped.append(f"{sym} {tf}/{per}: {msg}")
                    done += len(strats) * len(fsets)
                    continue
                X = Ctx(df, tf, cfg["swing_k"])
                for sname, (fname, fkeys) in [(a_, b_) for a_ in strats for b_ in fsets]:
                    done += 1
                    prog.progress(min(done / total, 1.0), text=f"{sym} {tf}/{per} · {sname} · filters: {fname} ({done}/{total})")
                    cc = {**cc0, "flt": flt_with(cfg["flt"], fkeys)}
                    if sname.startswith("Hybrid"):
                        if not cfg["hy"]["sel"]:
                            skipped.append("Hybrid: tick strategies in the sidebar first")
                            continue
                        cc["strategy"] = "Hybrid"
                        label = "Hybrid: " + " + ".join(cfg["hy"]["sel"])
                        spj = {"hy": cfg["hy"], "sp": {nm: cfg["sp"][nm] for nm in cfg["hy"]["sel"]}}
                        ptxt = f"{cfg['hy']['mode']}, window {cfg['hy']['win']}"
                    else:
                        cc["strategy"], label = sname, sname
                        spj = {"p": dict(cfg["sp"][sname])}
                        ptxt = ", ".join(f"{k}={v}" for k, v in cfg["sp"][sname].items())
                    try:
                        sig, info, gap, px = build_signals(X, cc, start)
                    except Exception as e:  # noqa
                        skipped.append(f"{sym} {tf}/{per} {sname}: {type(e).__name__}")
                        continue
                    a = X.atr(14)[start:]
                    atr = float(np.nanmedian(a)) if np.isfinite(a).any() else float(np.nanmedian(X.h - X.l))
                    seen, local = set(), []

                    def ev(sl, tg):
                        key = (sig4(sl), sig4(tg))
                        if key in seen or sl <= 0 or tg <= 0:
                            return None
                        seen.add(key)
                        c2_ = {**cc, "sl_mode": "Custom points", "sl_pts": key[0], "tg_mode": "Custom points", "tg_pts": key[1]}
                        m = compute_metrics(pd.DataFrame(simulate(X, sig, start, c2_, px)))
                        sc = obj_score(m, obj)
                        local.append((sc, key, m))
                        return sc
                    eff = methods if pts_pair else []
                    if "Auto grid" in eff:
                        n_sl = max(6, math.ceil(math.sqrt(min_comb * 1.5)))
                        if rr_only:
                            n_sl = int(min_comb)
                        rrs = [rr_t] if rr_only else list(np.linspace(0.5, 5.0, max(5, math.ceil(min_comb / n_sl))))
                        for mlt in np.linspace(0.2 if rr_only else 0.3, 6.0 if rr_only else 3.5, n_sl):
                            for rr in rrs:
                                ev(mlt * atr, mlt * atr * rr)
                    if "Greedy search" in eff:
                        best = (sig4(atr), sig4(atr * (rr_t if rr_only else 2)))
                        bs = ev(*best)
                        for _ in range(4):
                            improved = False
                            for which in (0, 1):
                                for f in (0.6, 0.8, 0.9, 1.1, 1.25, 1.5):
                                    cand = list(best)
                                    cand[which] = cand[which] * f
                                    if rr_only:
                                        cand[1] = cand[0] * rr_t
                                    s_ = ev(*cand)
                                    if s_ is not None and (bs is None or s_ > bs):
                                        best, bs, improved = (sig4(cand[0]), sig4(cand[1])), s_, True
                            if not improved:
                                break
                    if "Manual lists" in eff:
                        try:
                            for s_ in [float(x) for x in man_sl.split(",") if x.strip()]:
                                for t_ in ([s_ * rr_t] if rr_only else [float(x) for x in man_tg.split(",") if x.strip()]):
                                    ev(s_, t_)
                        except ValueError:
                            pass
                    gen = []
                    for sm, tm in gen_pairs:
                        gs = opt_grid(OPT_SL, sm, atr, cfg["qty"])
                        gt = [({"tg_rr": float(rr_t)}, {"sb_tg_rr": float(rr_t)}, f"{rr_t:g}")] if rr_only else opt_grid(OPT_TG, tm, atr, cfg["qty"])
                        combos = opt_sample([(a_, b_) for a_ in gs for b_ in gt], int(pair_cap))
                        for (cs, ws, ds), (ct, wt, dt) in combos:
                            c2_ = {**cc, "sl_mode": sm, "tg_mode": tm, **cs, **ct}
                            try:
                                m = compute_metrics(pd.DataFrame(simulate(X, sig, start, c2_, px)))
                            except Exception:
                                continue
                            gen.append((obj_score(m, obj), m, sm, ds, tm, dt, {"sb_sl_mode": sm, "sb_tg_mode": tm, **ws, **wt}))
                    nz = np.flatnonzero(sig[-3:])
                    now_sig = "—"
                    if len(nz):
                        j = len(sig) - 3 + nz[-1]
                        now_sig = f"{reco(int(sig[j]), cc['segment'])} ({len(sig) - 1 - j} bars ago)"
                    def mk(sc, m, slt, slp, tgt, tgp, pts, ov):
                        return {"Symbol": sym, "TF": tf, "Period": per, "Strategy": label, "Params": ptxt,
                                "SL type": slt, "SL param": slp, "Target type": tgt, "Target param": tgp,
                                "SL pts": pts[0], "Target pts": pts[1], "Trades": m["Total trades"], "Accuracy %": m["Accuracy %"],
                                "Probability of profit %": m["Accuracy %"], "Net points": m["Net points"], "Net PnL": m["PnL after charges"],
                                "Profit factor": m["Profit factor"], "RR": m["Risk reward"], "Sharpe": m["Sharpe ratio"],
                                "Expectancy": m["Expectancy"], "Max DD": m["Max drawdown"], "Score": sc,
                                "Filters": fname, "Signal now": now_sig, "_sp": spj, "_ov": {**ov, **flt_ov(fkeys)}}
                    for sc, (sl, tg), m in local:
                        rows.append(mk(sc, m, "Custom points", f"{sl:g}", "Custom points", f"{tg:g}", (sl, tg),
                                       {"sb_sl_mode": "Custom points", "sb_sl_pts": float(sl), "sb_tg_mode": "Custom points", "sb_tg_pts": float(tg)}))
                    for sc, m, sm, ds, tm, dt, ov in gen:
                        rows.append(mk(sc, m, sm, ds, tm, dt, (float(ds) if sm == "Custom points" else None, float(dt) if tm == "Custom points" else None), ov))
                    show_partial()
        prog.empty()
        live_box.empty()
        df = pd.DataFrame(rows)
        note = ""
        if len(df):
            ok = df[df["Trades"] >= min_tr]
            if obj == "Accuracy":
                ok2 = ok[ok["Accuracy %"] >= min_acc]
                note = "" if len(ok2) else f"No result reached {min_acc:.0f}% accuracy with ≥{min_tr} trades - showing best available."
                ok = ok2 if len(ok2) else ok
            if len(ok) == 0:
                note = f"No combination produced ≥{min_tr} trades - showing best of all."
                ok = df
            df = ok.sort_values("Score", ascending=False).head(int(top_n)).reset_index(drop=True)
            df.insert(0, "Rank", df.index + 1)
        st.session_state["opt_rows"] = df.to_dict("records")
        st.session_state["opt_snap"] = snapshot_state()
        st.session_state["opt_note"] = (note, skipped, int(len(rows)))
    rows = st.session_state.get("opt_rows")
    if rows is None:
        return
    note, skipped, tested = st.session_state.get("opt_note", ("", [], 0))
    if note:
        st.warning(note)
    for s in list(dict.fromkeys(skipped))[:10]:
        st.caption(f"skipped {s}")
    if not rows:
        st.info("No results.")
        return
    df = pd.DataFrame(rows)
    show = df.drop(columns=["Score", "_sp", "_ov"], errors="ignore")
    st.caption(f"{tested} combinations tested · ranked by **{obj}** · {df['Strategy'].nunique()} strateg{'y' if df['Strategy'].nunique() == 1 else 'ies'} in the table")
    b0 = rows[0]
    st.markdown(f"**Best row: probability of profit {b0['Accuracy %']:.1f}%** ({b0['Symbol']} · {b0['TF']}/{b0['Period']} · {b0['Strategy']} · "
                f"{b0['Trades']} trades · SL {b0['SL type']} {b0['SL param']} / target {b0['Target type']} {b0['Target param']}) - historical win rate on this data.")
    st.dataframe(bold_cols(show, ["Probability of profit %"]), hide_index=True, **STRETCH)
    downloads(show, "optimization", "opt")
    labels = {int(r["Rank"]): f"#{int(r['Rank'])}  {r['Symbol']}  {r['TF']}/{r['Period']}  {r['Strategy']}  SL {r['SL type']} {r['SL param']} / T {r['Target type']} {r['Target param']}"
              for r in rows}
    a1, a2 = st.columns([3, 1])
    pick = a1.selectbox("Apply result to sidebar (ticker, timeframe, period, strategy + parameters, SL, target, filters)",
                        list(labels.keys()), format_func=lambda r: labels[r], key="op_pick")
    a2.button("Apply to sidebar", on_click=apply_opt, args=(int(pick) - 1,), key="op_apply")


# ----------------------------------------------------------------------------
# Screener
# ----------------------------------------------------------------------------
CRYPTO_MAJORS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK", "LTC", "BCH", "NEAR", "ATOM",
                 "TRX", "XLM", "ETC", "FIL"]


def cb_apply_sc():
    res = st.session_state.get("sc_res")
    if not res or len(res[0]) == 0:
        return
    row = res[0].iloc[int(st.session_state.get("sc_pick", 0))]
    apply_to_sidebar(row["Ticker"], res[2], res[3])


def tab_screener(cfg):
    st.subheader("🔎 Screener")
    st.caption("Scans a universe with the sidebar strategy / filters / SL / target. Every data request is spaced ≥0.3 s.")
    c1, c2, c3, c4 = st.columns(4)
    uni = c1.selectbox("Universe", ["Nifty 50 stocks", "Crypto majors", "Ticker list (dropdown / custom / ratios)"], key="sc_uni")
    tf = c2.selectbox("Timeframe", TF_LIST, index=TF_LIST.index(cfg["tf"]), key="sc_tf")
    per_opts = TF_PERIODS[tf]
    per = c3.selectbox("History period", per_opts, index=per_opts.index(TF_DEFAULT_PERIOD[tf]) if TF_DEFAULT_PERIOD[tf] in per_opts else 0, key="sc_per")
    win = c4.number_input("Recent window (candles)", min_value=1, value=10, step=1, key="sc_win")
    if uni == "Nifty 50 stocks":
        syms = [f"{s}.NS" for s in NIFTY50_STOCKS]
    elif uni == "Crypto majors":
        syms = [f"{s}-USD" for s in CRYPTO_MAJORS]
    else:
        syms = ticker_multi("sc", default=["Indices · NIFTY 50"], custom_default="RELIANCE.NS, TCS.NS")
    st.caption(f"{len(syms)} symbols → about {len(syms) * REQUEST_DELAY:.0f}s minimum")
    if st.button("🔎 Scan", type="primary", key="sc_run", disabled=not syms):
        rows, errs = [], []
        prog = st.progress(0.0, text="Scanning…")
        cc0 = {**cfg, "tf": tf, "period": per}
        for k, sym in enumerate(syms):
            prog.progress((k + 1) / len(syms), text=f"{sym} ({k + 1}/{len(syms)})")
            try:
                cc = {**cc0, "sym": sym}
                df, _, start, msg = load_for(cc, sym, tf, per)
                if df is None:
                    errs.append(f"{sym}: {msg}")
                    continue
                r = scan_row(cc, df, int(win))
                if r:
                    rows.append(r)
            except Exception as e:  # noqa
                errs.append(f"{sym}: {type(e).__name__}")
        prog.empty()
        st.session_state["sc_res"] = (pd.DataFrame(rows), errs, tf, per)
    res = st.session_state.get("sc_res")
    if res:
        df, errs = res[0], res[1]
        if len(df):
            st.dataframe(df, hide_index=True, **STRETCH)
            downloads(df, "screener", "sc")
            labels = [f"{r['Ticker']} · {r['Signal']} · {r['When']}" for _, r in df.iterrows()]
            a1, a2 = st.columns([3, 1])
            a1.selectbox("Apply a screened ticker to the sidebar (with this timeframe / period)", list(range(len(df))),
                         format_func=lambda i: labels[i], key="sc_pick")
            a2.button("Apply to sidebar", on_click=cb_apply_sc, key="sc_apply")
        else:
            st.info("No signals found in the selected universe.")
        if errs:
            with st.expander(f"{len(errs)} symbols skipped"):
                st.write("\n".join(errs))


DRB_SHOW = ["Forming candle (breakout happening now)", "Just now (last closed candle)", "Just before (1 candle ago)", "Earlier (2 .. N candles ago)"]


def drb_state():
    return st.session_state.setdefault("drb_run", {"state": "idle", "queue": [], "i": 0, "rows": [], "errs": [], "cc": None, "auto": 0.0,
                                                    "next_at": None, "started": None, "finished": None})


def cb_drb_start(syms, cc, auto):
    R = drb_state()
    R.update(state="running", queue=list(syms), i=0, rows=[], errs=[], cc=cc, auto=float(auto), next_at=None, started=time.time(), finished=None)


def cb_drb_pause():
    R = drb_state()
    if R["state"] == "running":
        R["state"] = "paused"


def cb_drb_resume():
    R = drb_state()
    if R["state"] == "paused":
        R["state"] = "running"


def cb_drb_stop():
    R = drb_state()
    R.update(state="stopped", next_at=None, finished=time.time())


def cb_drb_apply():
    R = drb_state()
    ss = st.session_state
    rows = [r for r in R["rows"] if r.get("Ticker") == ss.get("drb_pick")]
    if rows and R["cc"]:
        apply_to_sidebar(rows[0]["Ticker"], R["cc"]["tf"], R["cc"]["period"])


def drb_step(R):
    """Scan ONE ticker (so Pause / Stop take effect between tickers); restarts after the interval when auto-rescan is on."""
    cc0 = R["cc"]
    if R["i"] >= len(R["queue"]):
        R["finished"] = time.time()
        if R["auto"] > 0:
            R["state"], R["next_at"] = "waiting", time.time() + R["auto"] * 60
        else:
            R["state"] = "done"
        return
    sym = R["queue"][R["i"]]
    R["i"] += 1
    try:
        cc = {**cc0, "sym": sym}
        df, _, start, msg = load_for(cc, sym, cc0["tf"], cc0["period"])
        if df is None:
            R["errs"].append(f"{sym}: {msg}")
            return
        r = scan_row(cc, df, int(cc0["_win"]))
        if r:
            X = Ctx(df, cc0["tf"], cc0["swing_k"])
            hi, lo = drb_levels(X, cc0["sp"][DRB_NAME])
            b = float(cc0["sp"][DRB_NAME].get("buf", 0.0))
            r = {"Ticker": r["Ticker"], "Signal": r["Signal"], "When": r["When"], "Bars Ago": r["Bars Ago"],
                 "Range High (DRB)": None if not np.isfinite(hi[-1]) else round(float(hi[-1]) + b, 4),
                 "Range Low (DRB)": None if not np.isfinite(lo[-1]) else round(float(lo[-1]) - b, 4),
                 "Range Pts": None if not (np.isfinite(hi[-1]) and np.isfinite(lo[-1])) else round(float(hi[-1] - lo[-1]), 4), **{k: v for k, v in r.items() if k not in ("Ticker", "Signal", "When", "Bars Ago")}}
            R["rows"].append(r)
    except Exception as e:  # noqa
        R["errs"].append(f"{sym}: {type(e).__name__} {str(e)[:60]}")


def drb_panel():
    R = drb_state()
    ss = st.session_state
    if R["state"] == "waiting" and R["next_at"] and time.time() >= R["next_at"]:
        R.update(state="running", i=0, rows=[], errs=[], next_at=None)
    if R["state"] == "running":
        drb_step(R)
    n = len(R["queue"])
    label = {"idle": "⚪ idle - press Start", "running": "🟢 scanning", "paused": "⏸ paused", "stopped": "⏹ stopped", "done": "✅ finished",
             "waiting": "⏳ waiting for the next automatic scan"}[R["state"]]
    st.progress(min(R["i"] / n, 1.0) if n else 0.0, text=f"{label} · {R['i']}/{n} tickers" + (f" · next scan in {max(int(R['next_at'] - time.time()), 0)} s" if R["state"] == "waiting" and R["next_at"] else ""))
    rows = R["rows"]
    if not rows:
        if R["state"] in ("done", "stopped", "waiting"):
            st.info("No breakouts found in the scanned tickers.")
        if R["errs"]:
            with st.expander(f"{len(R['errs'])} tickers skipped"):
                st.write("\n".join(R["errs"]))
        return
    df = pd.DataFrame(rows)
    show = ss.get("drb_show", DRB_SHOW)
    N = int((R["cc"] or {}).get("_win", 5))

    def keep(r):
        a = r["Bars Ago"]
        if a is None or (isinstance(a, float) and np.isnan(a)):
            return DRB_SHOW[0] in show
        a = int(a)
        return (DRB_SHOW[1] in show and a == 0) or (DRB_SHOW[2] in show and a == 1) or (DRB_SHOW[3] in show and 2 <= a <= N)
    df = df[[keep(r) for _, r in df.iterrows()]].reset_index(drop=True)
    st.markdown(f"**{len(df)} shortlisted** of {len(rows)} breakouts found · last update {fmt_ts(pd.Timestamp.now(tz=IST))}")
    if len(df):
        st.dataframe(df, hide_index=True, **STRETCH)
        downloads(df, "drb_screener", "drb")
        a1, a2 = st.columns([3, 1])
        a1.selectbox("Apply a shortlisted ticker to the sidebar (with this timeframe / period)", list(df["Ticker"]), key="drb_pick")
        a2.button("Apply to sidebar", on_click=cb_drb_apply, key="drb_apply")
    else:
        st.info("Breakouts exist but none match the 'Show' selection / window.")
    if R["errs"]:
        with st.expander(f"{len(R['errs'])} tickers skipped"):
            st.write("\n".join(R["errs"]))


def tab_drb(cfg):
    st.subheader("📏 Daily Range Breakout (DRB) screener")
    st.caption("Finds tickers whose price has broken above the high / below the low of the last N completed days. The same logic is available as the strategy "
               f"**{DRB_NAME}** in the sidebar dropdown (backtest / live). Suggested stop and target use the sidebar SL / target settings. Requests are spaced ≥0.3 s.")
    R = drb_state()
    busy = R["state"] in ("running", "paused", "waiting")
    c1, c2, c3, c4 = st.columns(4)
    uni = c1.selectbox("Universe", ["Nifty 50 stocks", "Crypto majors", "Ticker list (dropdown / custom / ratios)"], key="drb_uni", disabled=busy)
    tf = c2.selectbox("Timeframe", TF_LIST, index=TF_LIST.index(cfg["tf"]), key="drb_tf", disabled=busy)
    per_opts = TF_PERIODS[tf]
    per = c3.selectbox("History period", per_opts, index=per_opts.index(TF_DEFAULT_PERIOD[tf]) if TF_DEFAULT_PERIOD[tf] in per_opts else 0, key="drb_per", disabled=busy)
    win = c4.number_input("Look back N candles for the breakout", min_value=1, value=5, step=1, key="drb_win", disabled=busy)
    if uni == "Nifty 50 stocks":
        syms = [f"{s}.NS" for s in NIFTY50_STOCKS]
    elif uni == "Crypto majors":
        syms = [f"{s}-USD" for s in CRYPTO_MAJORS]
    else:
        syms = ticker_multi("drb", default=["Indices · NIFTY 50"], custom_default="RELIANCE.NS, TCS.NS")
    d1, d2, d3, d4 = st.columns(4)
    days = d1.number_input("Range = last N completed days", min_value=1, value=1, step=1, key="drb_days", disabled=busy)
    buf = d2.number_input("Buffer beyond the range (points)", min_value=0.0, value=0.0, step=0.5, key="drb_buf", disabled=busy)
    conf = d3.selectbox("Breakout confirmed by", DRB_SCHEMA[2][2], key="drb_conf", disabled=busy)
    once = d4.checkbox("Only the first breakout per side per day", value=True, key="drb_once", disabled=busy)
    st.multiselect("Show breakouts that happened", DRB_SHOW, default=DRB_SHOW[:3], key="drb_show",
                   help="Forming = the candle still in progress; just now = the last closed candle; just before = one candle earlier; earlier = 2 .. N candles ago.")
    auto = st.number_input("Auto-rescan every (minutes, 0 = scan once)", min_value=0.0, value=0.0, step=1.0, key="drb_auto", disabled=busy)
    st.caption(f"{len(syms)} symbols → about {len(syms) * REQUEST_DELAY:.0f} s minimum per scan")
    b1, b2, b3, b4 = st.columns(4)
    sp = copy.deepcopy(cfg["sp"])
    sp[DRB_NAME] = {"days": int(days), "buf": float(buf), "confirm": conf, "once": bool(once)}
    cc = {**cfg, "strategy": DRB_NAME, "sp": sp, "tf": tf, "period": per, "_win": int(win)}
    b1.button("▶ Start scan", type="primary", key="drb_start", on_click=cb_drb_start, args=(syms, cc, auto), disabled=busy or not syms, **STRETCH)
    b2.button("⏸ Pause", key="drb_pause", on_click=cb_drb_pause, disabled=R["state"] != "running", **STRETCH)
    b3.button("⏯ Resume", key="drb_resume", on_click=cb_drb_resume, disabled=R["state"] != "paused", **STRETCH)
    b4.button("⏹ Stop", key="drb_stop", on_click=cb_drb_stop, disabled=not busy, **STRETCH)
    frag = st.fragment(run_every=1.0 if R["state"] in ("running", "waiting") else None)(drb_panel)
    frag()


def scan_row(cfg, df, win):
    X = Ctx(df, cfg["tf"], cfg["swing_k"])
    sig, info, gap, px = build_signals(X, cfg, 0)
    n = X.n
    nz = np.flatnonzero(sig)
    if not len(nz):
        return None
    j, side = int(nz[-1]), int(sig[nz[-1]])
    now = pd.Timestamp.now(tz=IST)
    tfd = pd.Timedelta(minutes=TF_MIN[cfg["tf"]])
    forming = (now - X.t[-1]) < tfd
    closed = n - 2 if forming else n - 1
    if forming and j == n - 1:
        when, ago = "Forming candle (unconfirmed)", None
    else:
        ago = closed - j
        when = ("Just now (last closed candle)" if ago == 0 else f"Just before ({ago} candles ago)" if ago == 1
                else f"Recent ({ago} candles ago)" if ago <= win else f"Older than the window ({ago} candles ago)")
    fill = float(X.o[j + 1]) if j + 1 < n else np.nan
    now_px = float(X.c[-1])
    base = fill if not np.isnan(fill) else float(X.c[j])
    pos = open_pos(cfg, side, base, X, j, X.t[j]) or {"sl": None, "tgt": None}
    risk = abs(base - pos["sl"]) if pos["sl"] is not None else (cfg["sl_pts"] if cfg["sl_fb"] else 0)
    fav = side * (now_px - fill) if not np.isnan(fill) else np.nan
    best = worst = np.nan
    if j + 1 < n and not np.isnan(fill):
        hi, lo = X.h[j + 1:], X.l[j + 1:]
        best = float(np.max(side * ((hi if side == 1 else lo) - fill)))
        worst = float(np.min(side * ((lo if side == 1 else hi) - fill)))
    f_arr = info.get("_fast", (X.ema(9), 0))[0]
    s_arr = info.get("_slow", (X.ema(21), 0))[0]
    vavg = X.sma(20, "v")[-1]
    _a = float(X.atr(14)[-1]) if np.isfinite(X.atr(14)[-1]) else 0.0
    _sl = pos["sl"] if pos["sl"] is not None else base - side * max(_a, 1e-9)
    _tg = pos["tgt"] if pos["tgt"] is not None else base + side * 2 * max(_a, 1e-9)
    _pp = pop_trade(df, cfg["tf"], side, base, _sl, _tg)
    age = now - X.t[-1]
    return {"Ticker": cfg["sym"], "Timeframe": cfg["tf"], "Signal": reco(side, cfg["segment"]) if "options" in cfg["segment"] else ("LONG" if side == 1 else "SHORT"),
            "When": when, "Bars Ago": ago, "Signal Time": fmt_ts(X.t[j]), "Interval": cfg["tf"],
            "Price at Signal": round(float(X.c[j]), 4), "Fill Price (next open)": None if np.isnan(fill) else round(fill, 4),
            "Price Now": round(now_px, 4), "Move Abs": round(abs(now_px - X.c[j]), 4),
            "Move %": round(abs(now_px - X.c[j]) / X.c[j] * 100, 3),
            "Move in Favour": None if np.isnan(fav) else round(fav, 4),
            "Favour %": None if np.isnan(fav) else round(fav / fill * 100, 3),
            "R Multiple Now": None if np.isnan(fav) or not risk else round(fav / risk, 2),
            "Best Since": None if np.isnan(best) else round(best, 4), "Worst Since": None if np.isnan(worst) else round(worst, 4),
            "Suggested Stop": None if pos["sl"] is None else round(pos["sl"], 4),
            "Suggested Target": None if pos["tgt"] is None else round(pos["tgt"], 4), "Risk Points": int(round(risk)),
            "Distance to Stop": None if pos["sl"] is None else round(side * (now_px - pos["sl"]), 4),
            "Distance to Target": None if pos["tgt"] is None else round(side * (pos["tgt"] - now_px), 4),
            "ATR": round(float(X.atr(14)[-1]), 4), "ATR %": round(float(X.atr(14)[-1]) / now_px * 100, 3),
            "Volume x Avg": None if not vavg or np.isnan(vavg) else round(float(X.v[-1] / vavg), 2),
            "Fast EMA": round(float(f_arr[-1]), 4), "Slow EMA": round(float(s_arr[-1]), 4),
            "Last Candle": fmt_ts(X.t[-1]), "Candle Age": f"{int(age.total_seconds())}s" if age.total_seconds() < 120 else f"{int(age.total_seconds() // 60)}m",
            "Scanned At": fmt_ts(now), "Strategy": cfg["strategy"],
            "Probability of profit %": None if _pp["pop"] is None else round(_pp["pop"], 1)}


# ----------------------------------------------------------------------------
# Chart analysis tab: indicators on chart + levels / liquidity / SMC / ICT read-out
# ----------------------------------------------------------------------------
def parse_lens(s, default=20):
    out = []
    for t in re.split(r"[,\s;/]+", str(s)):
        if t.isdigit() and 1 <= int(t) <= 1000 and int(t) not in out:
            out.append(int(t))
    return (out or [default])[:8]


def fp(v):
    if v is None or not np.isfinite(v):
        return "—"
    a = abs(v)
    return f"{v:,.2f}" if a >= 100 else f"{v:,.3f}" if a >= 1 else f"{v:.5f}"


def T(label, arr, style="line", color=None):
    return (label, np.asarray(arr, float) if not isinstance(arr, list) else arr, style, color)


def _wma(x, n):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        w = np.arange(1, n + 1, dtype=float)
        out[n - 1:] = (swv(x, n) * w).sum(1) / w.sum()
    return out


def _mfi(X, n):
    tp = X.hlc3
    mf = tp * X.v
    up = np.where(tp > prv(tp), mf, 0.0)
    dn = np.where(tp < prv(tp), mf, 0.0)
    su = pd.Series(up).rolling(n, min_periods=n).sum().to_numpy()
    sd = pd.Series(dn).rolling(n, min_periods=n).sum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(sd == 0, 100.0, 100 - 100 / (1 + su / sd))
    r[np.isnan(su)] = np.nan
    return r


def _ci_bb(X, p):
    b, u, lo = X.bb(p["len"], p["mult"])
    return [T("BB upper", u, "line", "#8ab4f8"), T("BB basis", b, "line", "#f5a623"), T("BB lower", lo, "line", "#8ab4f8")], []


def _ci_st(X, p):
    line, tr = X.st(p["factor"], p["atr"])
    return [T("Supertrend ↑", np.where(tr == 1, line, np.nan), "line", "#26a69a"),
            T("Supertrend ↓", np.where(tr == -1, line, np.nan), "line", "#ef5350")], []


def _ci_kc(X, p):
    m, a = X.ema(p["len"]), X.atr(p["atr"])
    return [T("KC upper", m + p["mult"] * a, "line", "#b57bff"), T("KC mid", m, "line", "#ffd400"),
            T("KC lower", m - p["mult"] * a, "line", "#b57bff")], []


def _ci_don(X, p):
    u, lo = X.hh(p["n"]), X.ll(p["n"])
    return [T("Donchian high", u, "line", "#4aa3ff"), T("Donchian mid", (u + lo) / 2, "line", "#888888"),
            T("Donchian low", lo, "line", "#4aa3ff")], []


def _ci_ichi(X, p):
    k = p["k"]

    def mid(n):
        return (X.hh(n) + X.ll(n)) / 2

    def sh(a):
        return np.r_[np.full(k, np.nan), a[:-k]] if X.n > k else np.full(X.n, np.nan)
    ten, kij = mid(p["t"]), mid(k)
    return [T("Tenkan", ten, "line", "#00e5ff"), T("Kijun", kij, "line", "#ff7ab6"),
            T("Span A", sh((ten + kij) / 2), "line", "#26a69a"), T("Span B", sh(mid(p["b"])), "line", "#ef5350")], []


def _ci_psar(X, p):
    return [T("PSAR", st_psar(X, {"af": p["af"], "maxaf": p["maxaf"]})[1]["PSAR"][0], "dot", "#ffd400")], []


def _ci_macd(X, p):
    m, s_, h = X.macd(p["fast"], p["slow"], p["sig"])
    return [T("Histogram", h, "bar"), T("MACD", m, "line", "#4aa3ff"), T("Signal", s_, "line", "#f5a623")], [0]


def _ci_stoch(X, p):
    k, d = X.stoch(p["k"], p["sk"], p["d"])
    return [T("%K", k, "line", "#4aa3ff"), T("%D", d, "line", "#f5a623")], [20, 80]


def _ci_adx(X, p):
    pdi, mdi, adx = X.adx(p["len"], p["len"])
    return [T("+DI", pdi, "line", "#26a69a"), T("-DI", mdi, "line", "#ef5350"), T("ADX", adx, "line", "#ffffff")], [20, 25]


def _ci_vol(X, p):
    col = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(X.o, X.c)]
    return [T("Volume", X.v, "bar", col), T(f"Vol SMA {p['len']}", X.sma(p["len"], "v"), "line", "#f5a623")], []


CA_IND = {
    # name: (kind, params schema, function(X, p) -> (traces, hlines))
    "EMA": ("price", [("lens", "Lengths (comma separated)", "20")],
            lambda X, p: ([T(f"EMA {n}", X.ema(n)) for n in parse_lens(p["lens"])], [])),
    "SMA": ("price", [("lens", "Lengths (comma separated)", "50")],
            lambda X, p: ([T(f"SMA {n}", X.sma(n)) for n in parse_lens(p["lens"], 50)], [])),
    "WMA": ("price", [("lens", "Lengths (comma separated)", "20")],
            lambda X, p: ([T(f"WMA {n}", _wma(X.c, n)) for n in parse_lens(p["lens"])], [])),
    "VWAP (session)": ("price", [], lambda X, p: ([T("VWAP", X.vwap(), "line", "#00e5ff")], [])),
    "Bollinger Bands": ("price", [("len", "Length", 20), ("mult", "Mult", 2.0)], _ci_bb),
    "Supertrend": ("price", [("factor", "Factor", 3.0), ("atr", "ATR length", 10)], _ci_st),
    "Keltner Channel": ("price", [("len", "EMA length", 20), ("atr", "ATR length", 10), ("mult", "Mult", 2.0)], _ci_kc),
    "Donchian Channel": ("price", [("n", "Length", 20)], _ci_don),
    "Ichimoku Cloud": ("price", [("t", "Tenkan", 9), ("k", "Kijun", 26), ("b", "Span B", 52)], _ci_ichi),
    "Parabolic SAR": ("price", [("af", "Step", 0.02), ("maxaf", "Max step", 0.2)], _ci_psar),
    "RSI": ("panel", [("lens", "Lengths (comma separated)", "14")],
            lambda X, p: ([T(f"RSI {n}", X.rsi(n)) for n in parse_lens(p["lens"], 14)], [30, 50, 70])),
    "MACD": ("panel", [("fast", "Fast", 12), ("slow", "Slow", 26), ("sig", "Signal", 9)], _ci_macd),
    "Stochastic": ("panel", [("k", "%K", 14), ("sk", "Smooth K", 3), ("d", "%D", 3)], _ci_stoch),
    "CCI": ("panel", [("len", "Length", 20)], lambda X, p: ([T(f"CCI {p['len']}", X.cci(p["len"]))], [-100, 0, 100])),
    "ADX / DI": ("panel", [("len", "Length", 14)], _ci_adx),
    "ATR": ("panel", [("len", "Length", 14)], lambda X, p: ([T(f"ATR {p['len']}", X.atr(p["len"]))], [])),
    "ROC": ("panel", [("n", "Length", 12)],
            lambda X, p: ([T(f"ROC {p['n']}", 100 * (X.c / prv(X.c, p["n"]) - 1))], [0])),
    "OBV": ("panel", [], lambda X, p: ([T("OBV", np.cumsum(np.sign(np.r_[0, np.diff(X.c)]) * X.v))], [])),
    "MFI": ("panel", [("len", "Length", 14)], lambda X, p: ([T(f"MFI {p['len']}", _mfi(X, p["len"]))], [20, 80])),
    "Williams %R": ("panel", [("len", "Length", 14)],
                    lambda X, p: ([T(f"%R {p['len']}", -100 * (X.hh(p["len"]) - X.c) / (X.hh(p["len"]) - X.ll(p["len"])))], [-20, -80])),
    "Volume": ("panel", [("len", "Volume SMA length", 20)], _ci_vol),
}


def ca_params(name, schema):
    out = {}
    for key, label, default in schema:
        k = f"ca_{slug(name)}_{key}"
        if isinstance(default, str):
            out[key] = w_txt(label, k, default)
        elif isinstance(default, int):
            out[key] = w_num(label, k, default, min_value=1)
        else:
            out[key] = w_num(label, k, float(default), min_value=0.001, step=0.01 if default < 1 else 0.5, format="%.3f")
    return out


LVL_COL = {"S/R": "#f5a623", "Liquidity": "#ff7ab6", "SMC": "#b57bff", "ICT": "#00e5ff", "Key": "#9aa0a6"}


# ----------------------------------------------------------------------------
# Drawing board (TradingView-style tools) and ratio / difference bins for the Chart-analysis tab
# ----------------------------------------------------------------------------
DRAW_TOOLS = ["Trendline (segment)", "Ray (to last candle)", "Horizontal line", "Vertical line", "Rectangle / zone", "Parallel channel",
              "Fibonacci retracement", "Fibonacci extension", "Measure (Δ price / % / bars)", "Text note"]
FIB_RET = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
FIB_EXT = [0.272, 0.618, 1.0, 1.272, 1.618, 2.0, 2.618]
FIB_COLORS = {0.0: "#9e9e9e", 0.236: "#ef5350", 0.382: "#ffa726", 0.5: "#ffee58", 0.618: "#66bb6a", 0.786: "#26c6da", 1.0: "#9e9e9e",
              0.272: "#ab47bc", 1.272: "#ffa726", 1.618: "#66bb6a", 2.0: "#26c6da", 2.618: "#ef5350"}


def _drawing_prices(it):
    out = [it["p1"]]
    if it.get("p2") is not None:
        out.append(it["p2"])
    if it["tool"] == "Parallel channel" and it.get("p3") is not None:
        out += [it["p3"], it["p3"] + (it["p2"] - it["p1"])]
    if it["tool"] == "Fibonacci extension":
        out += [it["p2"] + (it["p2"] - it["p1"]) * r for r in it.get("levels", FIB_EXT)]
    return out


def _add_drawing(fig, x_last, it):
    kind, col = it["tool"], it.get("color", "#ffd400")
    rc = dict(row=1, col=1) if getattr(fig, "_grid_ref", None) is not None else {}
    t1 = pd.Timestamp(it["t1"])
    t2 = pd.Timestamp(it["t2"]) if it.get("t2") else t1
    p1, p2 = float(it["p1"]), float(it["p2"]) if it.get("p2") is not None else float(it["p1"])

    def ln(xa, ya, xb, yb, color=col, dash=None, w=1.7):
        fig.add_shape(type="line", x0=xa, y0=ya, x1=xb, y1=yb, line=dict(color=color, width=w, dash=dash), **rc)

    def lab(xa, ya, text, color=col, anchor="left"):
        fig.add_annotation(x=xa, y=ya, text=text, showarrow=False, font=dict(color=color, size=11), xanchor=anchor, yanchor="bottom", **rc)

    def yat(t):
        return p1 if t2 == t1 else p1 + (p2 - p1) * (t - t1).total_seconds() / (t2 - t1).total_seconds()

    if kind.startswith("Trendline"):
        ln(t1, p1, t2, p2)
    elif kind.startswith("Ray"):
        ln(t1, p1, x_last, yat(x_last))
    elif kind == "Horizontal line":
        fig.add_hline(y=p1, **rc, line=dict(color=col, width=1.6), annotation_text=f"{p1:,.2f}", annotation_position="left")
    elif kind == "Vertical line":
        fig.add_vline(x=t1, **rc, line=dict(color=col, width=1.4, dash="dash"))
    elif kind.startswith("Rectangle"):
        fig.add_shape(type="rect", x0=t1, x1=t2, y0=p1, y1=p2, line=dict(color=col, width=1.4), fillcolor=col, opacity=0.14, **rc)
    elif kind == "Parallel channel":
        p3 = float(it.get("p3", p1))
        off = p3 - p1
        ln(t1, p1, t2, p2)
        ln(t1, p1 + off, t2, p2 + off)
        ln(t1, p1 + off / 2, t2, p2 + off / 2, dash="dot", w=1.0)
    elif kind == "Fibonacci retracement":
        lv = it.get("levels", FIB_RET)
        xa = min(t1, t2)
        for r in lv:
            y = p2 - (p2 - p1) * r
            ln(xa, y, x_last, y, FIB_COLORS.get(r, col), w=1.2)
            lab(xa, y, f"{r:g}  ({y:,.2f})", FIB_COLORS.get(r, col))
        if 0.5 in lv and 0.618 in lv:
            fig.add_shape(type="rect", x0=xa, x1=x_last, y0=p2 - (p2 - p1) * 0.5, y1=p2 - (p2 - p1) * 0.618,
                          line=dict(width=0), fillcolor="#66bb6a", opacity=0.12, **rc)
        ln(t1, p1, t2, p2, "#cfd3da", "dot", 1.0)
    elif kind == "Fibonacci extension":
        lv = it.get("levels", FIB_EXT)
        xa = min(t1, t2)
        for r in lv:
            y = p2 + (p2 - p1) * r
            ln(xa, y, x_last, y, FIB_COLORS.get(r, col), w=1.2)
            lab(xa, y, f"ext {r:g}  ({y:,.2f})", FIB_COLORS.get(r, col))
        ln(t1, p1, t2, p2, "#cfd3da", "dot", 1.0)
    elif kind.startswith("Measure"):
        ln(t1, p1, t2, p2, "#4fc3f7", "dash", 1.4)
        pct = (p2 / p1 - 1) * 100 if p1 else 0
        lab(t2, p2, f"Δ {p2 - p1:+,.2f} ({pct:+.2f}%) · {it.get('bars', 0)} bars", "#4fc3f7")
    elif kind == "Text note":
        lab(t1, p1, it.get("text", "note"), col)


def ca_draw_state(sym):
    return st.session_state.setdefault("ca_draw", {}).setdefault(sym, [])


def draw_all_on():
    return bool(st.session_state.get("sb_draw_all"))


def cb_draw_add(sym, s, df_times):
    ss = st.session_state
    g = lambda k, d=None: ss.get(f"cad_{s}_{k}", d)  # noqa: E731
    tool = g("tool")
    a1 = int(g("a1") if g("a1") is not None else 40)
    a2 = int(g("a2") if g("a2") is not None else 0)
    n = len(df_times)
    if g("p1") is None:
        return
    p2v = g("p2") if g("p2") is not None else g("p1")
    t1, t2 = df_times[max(n - 1 - a1, 0)], df_times[max(n - 1 - a2, 0)]
    it = {"tool": tool, "t1": str(t1), "t2": str(t2), "p1": float(g("p1")), "p2": float(p2v), "color": g("color", "#ffd400"),
          "bars": abs(a1 - a2)}
    if tool == "Parallel channel":
        it["p3"] = float(g("p3") if g("p3") is not None else g("p1"))
    if tool == "Fibonacci retracement":
        it["levels"] = [float(v) for v in (g("fibr") or FIB_RET)]
    if tool == "Fibonacci extension":
        it["levels"] = [float(v) for v in (g("fibe") or FIB_EXT)]
    if tool == "Text note":
        it["text"] = g("text", "note")
    ca_draw_state(sym).append(it)


def cb_draw_undo(sym):
    d = ca_draw_state(sym)
    if d:
        d.pop()


def cb_draw_clear(sym):
    st.session_state.setdefault("ca_draw", {})[sym] = []


def cb_draw_reset(s, a1, p1, a2, p2, p3):
    ss = st.session_state
    ss[f"cad_{s}_a1"], ss[f"cad_{s}_p1"], ss[f"cad_{s}_a2"], ss[f"cad_{s}_p2"], ss[f"cad_{s}_p3"] = a1, p1, a2, p2, p3


def ca_draw_ui(sym, df, X, k, ns="", expanded=True):
    """Drawing board for one ticker. Anchors default to the last two confirmed swing pivots.
    ns: prefix that keeps the widgets / saved drawings of another tab's chart of the same ticker separate."""
    s = ns + slug(sym)
    sym = ns + sym
    H, L = _pivot_lists(X, int(k))
    n = len(df)
    piv = sorted(([(j, v) for j, v, _ in H[-1:]] + [(j, v) for j, v, _ in L[-1:]]), key=lambda t: t[0])
    if len(piv) == 2:
        (j1, v1), (j2, v2) = piv
    else:
        j1, v1, j2, v2 = max(n - 40, 0), float(df["close"].iloc[max(n - 40, 0)]), n - 1, float(df["close"].iloc[-1])
    d1, d2 = n - 1 - j1, n - 1 - j2
    p3d = v1 - (v2 - v1) * 0.5
    for kk, vv in (("a1", d1), ("p1", float(v1)), ("a2", d2), ("p2", float(v2)), ("p3", float(p3d)), ("color", "#ffd400")):
        st.session_state.setdefault(f"cad_{s}_{kk}", vv)
    with st.expander(f"✏️ Drawing board - {sym}", expanded=expanded):
        st.caption("Pick a tool, set the two anchors (candles ago + price; they start at the last two swing pivots) and press Add. "
                   "Drawings are saved for this ticker while the app runs. You can also sketch freehand on the chart with the toolbar "
                   "(line / open path / shape / circle / eraser) - those stay while you remain on the page but are not stored.")
        tool = w_sel("Tool", f"cad_{s}_tool", DRAW_TOOLS, DRAW_TOOLS[0])
        c = st.columns(5)
        w_num("Anchor 1 - candles ago", f"cad_{s}_a1", d1, box=c[0], min_value=0)
        w_num("Anchor 1 - price", f"cad_{s}_p1", float(v1), box=c[1], format="%.4f")
        if tool not in ("Horizontal line", "Vertical line", "Text note"):
            w_num("Anchor 2 - candles ago", f"cad_{s}_a2", d2, box=c[2], min_value=0)
            w_num("Anchor 2 - price", f"cad_{s}_p2", float(v2), box=c[3], format="%.4f")
        if tool == "Parallel channel":
            w_num("Parallel line price (at anchor 1)", f"cad_{s}_p3", float(p3d), box=c[4], format="%.4f")
        if tool == "Text note":
            w_txt("Text", f"cad_{s}_text", "note", box=c[2])
        c[4 if tool != "Parallel channel" else 2].color_picker("Colour", key=f"cad_{s}_color")
        if tool == "Fibonacci retracement":
            st.multiselect("Retracement levels", [0.0, 0.236, 0.382, 0.5, 0.618, 0.65, 0.705, 0.786, 0.886, 1.0], default=FIB_RET, key=f"cad_{s}_fibr")
        if tool == "Fibonacci extension":
            st.multiselect("Extension levels (× swing, projected from anchor 2)", [0.272, 0.5, 0.618, 1.0, 1.272, 1.414, 1.618, 2.0, 2.618, 3.618],
                           default=FIB_EXT, key=f"cad_{s}_fibe")
        b = st.columns(4)
        times = [str(t.tz_localize(None)) for t in df.index]
        b[0].button("➕ Add drawing", on_click=cb_draw_add, args=(sym, s, times), key=f"cad_{s}_add", type="primary")
        b[1].button("↩ Undo last", on_click=cb_draw_undo, args=(sym,), key=f"cad_{s}_undo")
        b[2].button("🗑 Clear all", on_click=cb_draw_clear, args=(sym,), key=f"cad_{s}_clr")
        b[3].button("🎯 Reset anchors to last swing", on_click=cb_draw_reset, args=(s, d1, float(v1), d2, float(v2), float(p3d)), key=f"cad_{s}_rst")
        items = ca_draw_state(sym)
        if items:
            tb = pd.DataFrame([{"#": i + 1, "Tool": it["tool"], "From": it["t1"][:16], "To": (it.get("t2") or "")[:16],
                                "Price 1": round(it["p1"], 4), "Price 2": None if it.get("p2") is None else round(it["p2"], 4)}
                               for i, it in enumerate(items)])
            st.dataframe(tb, hide_index=True, **STRETCH)
            downloads(tb, f"drawings_{s}", f"cad_{s}_dl")


CA_DRAW_CFG = {"displaylogo": False, "scrollZoom": True,
               "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawclosedpath", "drawcircle", "drawrect", "eraseshape"]}



# ----------------------------------------------------------------------------
# Export a chart to Word (.docx): rendered with matplotlib from the plotly figure (no kaleido / browser needed)
# ----------------------------------------------------------------------------
def fig_png(fg, width=11.0, height=6.0):
    """PNG bytes of a plotly figure: candlesticks, lines / markers, bars, horizontal / vertical lines, boxes and text notes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"axes.facecolor": "#10141c", "figure.facecolor": "#10141c", "savefig.facecolor": "#10141c", "text.color": "#e8e8e8",
                         "axes.labelcolor": "#e8e8e8", "xtick.color": "#e8e8e8", "ytick.color": "#e8e8e8", "axes.edgecolor": "#444a58"})
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    tr = [t for t in fg.data if getattr(t, "yaxis", None) in (None, "y")]
    candles = [t for t in tr if t.type == "candlestick"]
    xs_ref = None
    if candles:
        c0 = candles[0]
        _cat = len(c0.x) > 0 and isinstance(c0.x[0], str)
        xs_ref = pd.Series(list(c0.x)) if _cat else pd.to_datetime(pd.Series(list(c0.x)))
        n = len(xs_ref)
        for i in range(n):
            o_, h_, l_, c_ = c0.open[i], c0.high[i], c0.low[i], c0.close[i]
            col = "#26a69a" if c_ >= o_ else "#ef5350"
            ax.vlines(i, l_, h_, color=col, linewidth=0.7)
            ax.add_patch(Rectangle((i - 0.35, min(o_, c_)), 0.7, max(abs(c_ - o_), 1e-12), color=col, linewidth=0))
        ax.set_xlim(-1, n + max(2, int(0.03 * n)))
        step = max(1, n // 8)
        ticks = list(range(0, n, step))
        fmt = "%d-%b-%y" if (not _cat and (xs_ref.iloc[-1] - xs_ref.iloc[0]).days > 5) else "%d-%b %H:%M"
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(xs_ref.iloc[i]) if _cat else xs_ref.iloc[i].strftime(fmt) for i in ticks], rotation=20, ha="right", fontsize=7)
        xv = xs_ref.values
        lab2i = {str(v): i for i, v in enumerate(c0.x)} if _cat else {}

        def px(v):
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                return float(v)
            if str(v) in lab2i:
                return float(lab2i[str(v)])
            try:
                return float(np.searchsorted(xv, np.datetime64(pd.Timestamp(v).tz_localize(None) if pd.Timestamp(v).tzinfo else pd.Timestamp(v))))
            except Exception:  # noqa
                return None
    else:
        def px(v):
            return v
    for t in tr:
        if t.type == "candlestick" or t.x is None or t.y is None or len(t.x) == 0:
            continue
        try:
            xx = [px(v) if candles else v for v in t.x]
        except Exception:  # noqa
            continue
        nm = t.name if (t.name and getattr(t, "showlegend", True) is not False) else None
        if t.type == "bar" and not candles:
            ax.bar(range(len(t.y)) if isinstance(t.x[0], str) else xx, t.y, color=(t.marker.color if t.marker and isinstance(t.marker.color, str) else "#4fc3f7"), label=nm)
            if isinstance(t.x[0], str):
                ax.set_xticks(range(len(t.x)))
                ax.set_xticklabels([str(v) for v in t.x], rotation=30, ha="right", fontsize=7)
        elif t.type == "scatter":
            mode = t.mode or "lines"
            colr = (t.line.color if t.line and t.line.color else (t.marker.color if t.marker and isinstance(t.marker.color, str) else None))
            if not candles and len(t.x) and isinstance(t.x[0], str):
                xx = list(range(len(t.x)))
            if "lines" in mode:
                ax.plot(xx, list(t.y), color=colr, linewidth=1.1, label=nm)
            if "markers" in mode:
                ax.scatter(xx, list(t.y), s=18, color=colr, label=None if "lines" in mode else nm, zorder=3)
    for sh in fg.layout.shapes or []:
        try:
            colr = sh.line.color if sh.line and sh.line.color else "#ffd400"
            if sh.type == "line":
                if sh.xref == "paper" or sh.x0 is None:
                    ax.axhline(sh.y0, color=colr, linewidth=1, linestyle="--")
                else:
                    ax.plot([px(sh.x0), px(sh.x1)], [sh.y0, sh.y1], color=colr, linewidth=1.2)
            elif sh.type == "rect" and sh.x0 is not None:
                x0, x1 = px(sh.x0), px(sh.x1)
                ax.add_patch(Rectangle((min(x0, x1), min(sh.y0, sh.y1)), abs(x1 - x0), abs(sh.y1 - sh.y0), facecolor=colr, alpha=0.15, edgecolor=colr))
        except Exception:  # noqa
            continue
    for an in fg.layout.annotations or []:
        try:
            if an.x is not None and an.y is not None and an.text and an.xref in (None, "x") and not isinstance(an.y, str):
                xv_ = px(an.x) if candles else an.x
                if xv_ is not None and not isinstance(xv_, str):
                    ax.text(xv_, an.y, str(an.text).replace("<br>", " ").replace("<b>", "").replace("</b>", "")[:40], fontsize=6.5, color="#ffd400", va="bottom")
        except Exception:  # noqa
            continue
    ttl = fg.layout.title.text if fg.layout.title and fg.layout.title.text else ""
    ax.set_title(str(ttl).replace("<br>", " ").replace("<b>", "").replace("</b>", ""), fontsize=11, color="#ffffff")
    ax.grid(color="#2a303c", linewidth=0.5)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, loc="upper left", facecolor="#10141c", edgecolor="#444a58", ncol=4)
    fig.tight_layout()
    bio = io.BytesIO()
    fig.savefig(bio, format="png")
    plt.close(fig)
    return bio.getvalue()


def fig_docx(fg, title, info=None, table=None):
    """Word document with the chart picture, a time stamp, optional key facts and an optional table."""
    from docx import Document
    from docx.shared import Inches
    doc = Document()
    doc.add_heading(str(title)[:120], level=1)
    doc.add_paragraph(f"Generated {datetime.now().strftime('%d-%b-%Y %H:%M')} IST · for study only, not investment advice.")
    doc.add_picture(io.BytesIO(fig_png(fg)), width=Inches(6.5))
    if info:
        doc.add_heading("Details", level=2)
        tb = doc.add_table(rows=0, cols=2)
        tb.style = "Light Grid Accent 1"
        for k_, v_ in info.items():
            r_ = tb.add_row().cells
            r_[0].text, r_[1].text = str(k_), str(v_)
    if table is not None and len(table):
        doc.add_heading("Table", level=2)
        t_ = table.head(40)
        tb = doc.add_table(rows=1, cols=len(t_.columns))
        tb.style = "Light Grid Accent 1"
        for i_, c_ in enumerate(t_.columns):
            tb.rows[0].cells[i_].text = str(c_)
        for _, row in t_.iterrows():
            cells = tb.add_row().cells
            for i_, v_ in enumerate(row):
                cells[i_].text = "" if pd.isna(v_) else (f"{v_:,.2f}" if isinstance(v_, float) else str(v_))
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()


def fig_register(fg, key, title=None):
    """Remember the candlestick charts drawn in the current tab so 'Export all charts' can put them in one Word file."""
    try:
        if not callable(fg) and not any(t.type == "candlestick" for t in fg.data):
            return
        ttl = title or (fg.layout.title.text if fg.layout.title and fg.layout.title.text else key)
        st.session_state.setdefault("_figreg", {}).setdefault(st.session_state.get("_grp", "misc"), {})[key] = (fg, str(ttl))
    except Exception:  # noqa
        pass


def figs_docx(items, group):
    from docx import Document
    from docx.shared import Inches
    doc = Document()
    doc.add_heading(f"{group} - candlestick charts", level=1)
    doc.add_paragraph(f"Generated {datetime.now().strftime('%d-%b-%Y %H:%M')} IST · {len(items)} chart(s) · for study only, not investment advice.")
    for i_, (fg, ttl) in enumerate(items, 1):
        doc.add_heading(f"{i_}. {ttl[:110]}", level=2)
        try:
            if callable(fg):          # chart that was not drawn on screen (display cap) - built now
                fg = fg()
            doc.add_picture(io.BytesIO(fig_png(fg)), width=Inches(6.5))
        except Exception as e:  # noqa
            doc.add_paragraph(f"(chart could not be rendered: {type(e).__name__})")
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()


def doc_all_btn(group):
    """One download for every candlestick chart shown in this tab (built only when pressed)."""
    items = list(st.session_state.get("_figreg", {}).get(group, {}).values())
    if len(items) < 1:
        return
    try:
        import docx  # noqa: F401
    except Exception:  # noqa
        return
    nm = re.sub(r"[^A-Za-z0-9]+", "_", group).strip("_") or "charts"
    st.download_button(f"📚 Export all {len(items)} candlestick chart(s) of this tab to one Word file", data=lambda: figs_docx(items, group),
                       file_name=f"{nm}_charts.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                       key=f"docall_{nm}", help="Builds the picture of every chart in this tab, including ones not drawn on screen (≈0.5 s each, so a long list takes a while).")


def lazy_tab(group, tab, fn, *a):
    """Tabs that download data as soon as they are drawn (Rule of 16, Option probability, Footprint) are built only once they are first opened -
    this keeps the app's start-up fast. After the first visit they behave exactly as before (always drawn, so their inputs are kept)."""
    flag = f"_lazy_{slug(group)}"
    if getattr(tab, "open", True) or st.session_state.get(flag):
        st.session_state[flag] = True
        tabrun(group, fn, *a)
    else:
        st.info(f"**{group}** loads when you open this tab (so the app starts faster).")


def tabrun(group, fn, *a):
    st.session_state["_grp"] = group
    fn(*a)
    doc_all_btn(group)


def doc_btn(fg, key, title=None, info=None, table=None):
    """Download button: 'Export chart to Word'. The file is only built when the button is pressed."""
    fig_register(fg, key, title)
    try:
        import docx  # noqa: F401
    except Exception:  # noqa
        st.caption("📄 Word export needs `python-docx` (pip install python-docx).")
        return
    ttl = title or (fg.layout.title.text if fg.layout.title and fg.layout.title.text else "Chart")
    nm = re.sub(r"[^A-Za-z0-9 ._-]+", "", str(ttl)).strip().replace(" ", "_")[:60] or "chart"
    st.download_button("📄 Export chart to Word (.docx)", data=lambda: fig_docx(fg, ttl, info, table), file_name=f"{nm}.docx",
                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"{key}_docx")


def line_on():
    return bool(st.session_state.get("sb_line"))


def to_line(fg):
    """Copy of the figure with every candlestick trace drawn as a close-price line (the original figure is left untouched)."""
    if not any(t.type == "candlestick" for t in fg.data):
        return fg
    out = go.Figure(layout=fg.layout)
    for t in fg.data:
        if t.type == "candlestick":
            out.add_trace(go.Scatter(x=t.x, y=t.close, mode="lines", name=t.name or "Price", showlegend=t.showlegend, legendgroup=t.legendgroup, xaxis=t.xaxis,
                                     yaxis=t.yaxis, line=dict(color="#d1d4dc", width=2), meta="price-line", hovertemplate="%{x}<br>Close %{y:,.2f}<extra></extra>"))
        else:
            out.add_trace(t)
    return out


def plot(fg, key, ns=None, sym=None, df=None, tf=None, k=None, info=None, table=None, export=True, on_select=None, drag_lines=False, force_draw=False):
    """st.plotly_chart with the manual drawing tools. When the sidebar switch '✏️ Drawing tools on all charts' is on, the chart gets the
    toolbar tools (line / path / shape / circle / eraser) and - for candle charts (ns, sym, df given) - the same drawing board as Chart
    analysis (trendline, ray, horizontal / vertical line, zone, channel, Fibonacci, measure, text) with drawings kept per ticker."""
    sel_kw = dict(on_select="rerun", selection_mode="points") if on_select else {}
    if drag_lines:                                  # live chart: SL / target lines can be dragged with the mouse
        sel_kw["config"] = {"displaylogo": False, "edits": {"shapePosition": True}}
    if not (draw_all_on() or force_draw):
        ev = st.plotly_chart(to_line(fg) if line_on() else fg, key=key, **sel_kw, **STRETCH)
        if export:
            doc_btn(fg, key, info=info, table=table)
        return ev
    if ns and sym and df is not None and len(df) > 5:
        try:
            kk = int(k or st.session_state.get("sb_swing_k", 5) or 5)
            X = Ctx(df, tf or "1d", kk)
            ca_draw_ui(sym, df, X, kk, ns=ns, expanded=False)
            xl = pd.Timestamp(df.index[-1]).tz_localize(None) if pd.Timestamp(df.index[-1]).tzinfo else pd.Timestamp(df.index[-1])
            for it in ca_draw_state(ns + sym):
                try:
                    _add_drawing(fg, xl, it)
                except Exception:  # noqa
                    pass
        except Exception as e:  # noqa
            st.caption(f"drawing board unavailable here ({type(e).__name__})")
    fg.update_layout(newshape=dict(line=dict(color="#ffd400", width=2)), dragmode="pan")
    cfg_ = dict(CA_DRAW_CFG)
    if drag_lines:
        cfg_["edits"] = {"shapePosition": True}
    sel_kw.pop("config", None)
    ev = st.plotly_chart(to_line(fg) if line_on() else fg, key=key, config=cfg_, **sel_kw, **STRETCH)
    if export:
        doc_btn(fg, key, info=info, table=table)
    return ev


# ---- bins (ratio / difference tickers) ------------------------------------------------------------
def nice_bin_edges(lo, hi, n):
    """n equal-width, non-overlapping bins on 'nice' boundaries (…10-20, 20-30…) covering [lo, hi]."""
    n = max(int(n), 1)
    if not (hi > lo):
        return [lo, lo + 1.0]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 500, 1000):
        w = mult * mag
        start = math.floor(lo / w) * w
        if start + n * w >= hi:
            break
    return [round(start + i * w, 10) for i in range(n + 1)]


def ca_bins(series, key, edges, fwd):
    """series: {name: Series aligned on the ratio timestamps}; key: the series that defines the bins."""
    r = series[key]
    b = np.clip(np.digitize(r.to_numpy(float), edges[1:-1], right=False), 0, len(edges) - 2)     # [lo, hi) bins, top bin closed
    rows = []
    cur = int(b[-1])
    for bi in range(len(edges) - 1):
        m = b == bi
        row = {"Bin": f"{edges[bi]:g} – {edges[bi + 1]:g}", "Bars": int(m.sum()), "Time %": round(m.mean() * 100, 1), "_cur": bi == cur}
        for nm, s in series.items():
            ret = s.pct_change().to_numpy(float)
            f = (s.shift(-fwd) / s - 1).to_numpy(float) if fwd > 0 else np.full(len(s), np.nan)
            fp = (s.shift(-fwd) - s).to_numpy(float) if fwd > 0 else np.full(len(s), np.nan)
            rm = ret[m & np.isfinite(ret)]
            fm = f[m & np.isfinite(f)]
            pm = fp[m & np.isfinite(fp)]
            row[f"{nm} | Cum %"] = round(float((np.prod(1 + rm) - 1) * 100), 3) if len(rm) else None
            row[f"{nm} | Avg bar %"] = round(float(rm.mean() * 100), 4) if len(rm) else None
            row[f"{nm} | Win %"] = round(float((rm > 0).mean() * 100), 1) if len(rm) else None
            row[f"{nm} | Next {fwd} bars %"] = round(float(fm.mean() * 100), 3) if len(fm) else None
            row[f"{nm} | Next {fwd} pts"] = round(float(pm.mean()), 2) if len(pm) else None
            row[f"{nm} | Next {fwd} up"] = round(float((pm > 0).mean() * 100), 1) if len(pm) else None
            row[f"{nm} | Next {fwd} dir"] = (None if not len(pm) else ("▲ UP" if pm.mean() > 0 else "▼ DOWN" if pm.mean() < 0 else "– FLAT"))
            row[f"{nm} | Next {fwd} n"] = int(len(pm))
        rows.append(row)
    return pd.DataFrame(rows), cur


def ca_bins_ui(sym, it, items, tf_):
    ex = it["ex"]
    (n1, d1), (n2, d2) = ex["t1"], ex["t2"]
    r = it["df"]["close"]
    kind = "Difference" if (DIFF_SEP in sym and "/" not in sym) else "Ratio"
    st.markdown(f"#### 📦 {kind} bins")
    st.caption(f"The {kind.lower()} value range is split into equal, non-overlapping bins. For every bin the table shows two things for each selected ticker: "
               f"(1) what it did on the candles where the {kind.lower()} closed inside that bin (optional PAST-record columns: total return of those candles stitched together, average candle return, share of up candles - these describe history, not the future) and "
               f"(2) the **NEXT N candles** columns - after the {kind.lower()} was in that bin, how many % and how many points the ticker moved on average over the "
               f"following N candles, how often it ended higher, and the expected direction (▲ up / ▼ down). The bin it is in right now is highlighted.")
    s = slug(sym)
    c = st.columns(4)
    nb = w_num("Number of bins", f"ca_bins_n_{s}", 5, box=c[0], min_value=1)
    fw = w_num("Forward candles (N)", f"ca_bins_f_{s}", 5, box=c[1], min_value=0)
    manual = w_chk("Set the range manually", f"ca_bins_m_{s}", False, box=c[2])
    lo, hi = float(r.min()), float(r.max())
    if manual:
        lo = w_num("Lowest value", f"ca_bins_lo_{s}", float(np.floor(lo)), box=c[2], format="%.4f")
        hi = w_num("Highest value", f"ca_bins_hi_{s}", float(np.ceil(hi)), box=c[3], format="%.4f")
    names = [x for x in [sym, n1, n2] + [k for k, v in items.items() if k != sym and v.get("df") is not None]]
    names = list(dict.fromkeys(names))
    pick = st.multiselect("Tickers to show returns for", names, default=names[:3], key=f"ca_bins_t_{s}")
    if not (hi > lo):
        st.info("Range is empty - widen it.")
        return
    edges = nice_bin_edges(lo, hi, int(nb)) if not manual else [lo + (hi - lo) * i / int(nb) for i in range(int(nb) + 1)]
    src = {sym: r, n1: d1["close"], n2: d2["close"]}
    for k, v in items.items():
        if v.get("df") is not None:
            src.setdefault(k, v["df"]["close"])
    ser = {}
    for nm in pick:
        sx = src[nm]
        ser[nm] = sx.reindex(r.index, method="ffill").dropna() if nm != sym else r
    ser = {k: v.reindex(r.index, method="ffill") for k, v in ser.items()}
    if sym not in ser:
        ser[sym] = r
    tb, cur = ca_bins(ser, sym, edges, int(fw))
    show = tb.drop(columns="_cur")
    N_ = int(fw)
    LBL = {"Cum %": "PAST total return of all candles inside this bin, stitched together (compounded %) - not a forecast", "Avg bar %": "Average per-candle return %", "Win %": "Candles that closed up %",
           f"Next {N_} bars %": f"NEXT {N_} candles: average move %", f"Next {N_} pts": f"NEXT {N_} candles: average move (points)",
           f"Next {N_} up": f"NEXT {N_} candles: times it ended higher %", f"Next {N_} dir": f"NEXT {N_} candles: expected direction",
           f"Next {N_} n": f"NEXT {N_} candles: cases counted"}
    inv = {v: k for k, v in LBL.items()}
    dflt = [LBL[f"Next {N_} bars %"], LBL[f"Next {N_} pts"], LBL[f"Next {N_} up"], LBL[f"Next {N_} dir"]]
    meas_l = st.multiselect("Measures", list(LBL.values()), default=dflt, key=f"ca_bins_ms3_{s}",
                            help=f"'NEXT {N_} candles' columns answer: when the {kind.lower()} was in this bin, what did each ticker do over the following "
                                 f"{N_} candles - on average how many % and how many points it moved, and how often it ended higher. "
                                 "The 'PAST total return' column is only a historical record: take every candle whose "+kind.lower()+" closed in this bin, "
                                 "multiply their individual candle returns together and show the result. It is NOT the next-N-candles return, "
                                 "and it is not a prediction - use the NEXT N columns for that.")
    meas = [inv[x] for x in meas_l]
    show = show.reset_index(drop=True)
    cols = [("", "Bin"), ("", "Bars"), ("", "Time %")]
    data = {("", "Bin"): show["Bin"].map(lambda v: ("▶ " if False else "") + v), ("", "Bars"): show["Bars"], ("", "Time %"): show["Time %"]}
    for nm in ser:
        for m_ in meas:
            c_ = f"{nm} | {m_}"
            if c_ in show.columns:
                data[(nm, LBL[m_])] = show[c_]
                cols.append((nm, LBL[m_]))
    tb2 = pd.DataFrame(data)[cols]
    tb2.columns = pd.MultiIndex.from_tuples(cols)
    tb2.loc[cur, ("", "Bin")] = f"{tb2.loc[cur, ('', 'Bin')]}  ◀ now"
    hl = lambda r_: ["font-weight:700;background-color:rgba(255,212,0,0.20)" if r_.name == cur else "" for _ in r_]   # noqa: E731
    num_ = [c_ for c_ in cols if c_[0] and not c_[1].endswith(("direction", "counted"))]
    fmt = {c_: "{:+,.2f}" for c_ in num_ if "move" in c_[1] or "PAST total" in c_[1]}
    fmt.update({c_: "{:,.2f}" for c_ in num_ if c_ not in fmt})
    fmt.update({c_: "{:,.4f}" for c_ in num_ if c_[1].startswith("Average per-candle")})
    fmt.update({c_: "{:,.0f}" for c_ in cols if c_[1].endswith("counted")})
    ud_ = [c_ for c_ in cols if c_[0] and ("move" in c_[1] or "PAST total" in c_[1] or c_[1].endswith("direction"))]
    colr = lambda v: ("color:#00c853;font-weight:700" if (isinstance(v, (int, float)) and v > 0) or (isinstance(v, str) and v.startswith("▲"))    # noqa: E731
                      else "color:#ff5252;font-weight:700" if (isinstance(v, (int, float)) and v < 0) or (isinstance(v, str) and v.startswith("▼")) else "")
    sty = tb2.style.apply(hl, axis=1).format(fmt, na_rep="-")
    sty = (sty.map if hasattr(sty, "map") else sty.applymap)(colr, subset=ud_) if ud_ else sty
    st.dataframe(sty, hide_index=True, **STRETCH)
    if N_ > 0:
        lines = []
        for nm in ser:
            a_, b_, c_u, n_ = (show.loc[cur, f"{nm} | Next {N_} bars %"], show.loc[cur, f"{nm} | Next {N_} pts"],
                               show.loc[cur, f"{nm} | Next {N_} up"], show.loc[cur, f"{nm} | Next {N_} n"])
            if a_ is None or pd.isna(a_):
                lines.append(f"- **{nm}**: no history in this bin to measure the next {N_} candles.")
                continue
            up_ = b_ > 0 if (b_ is not None and not pd.isna(b_) and b_ != 0) else a_ > 0      # direction follows the points moved
            lines.append(f"- **{nm}**: {'▲ UP' if up_ else '▼ DOWN'} - on average **{a_:+.2f}% ({b_:+,.2f} points)** over the next {N_} candles; "
                         f"it ended higher in **{c_u:.0f}%** of the {int(n_)} cases.")
        st.markdown(f"**What this bin has meant so far** - the {kind.lower()} is now in bin **{show.loc[cur, 'Bin']}**. "
                    f"Each time it closed in this bin in the past, over the NEXT {N_} candles:\n" + "\n".join(lines))
        if kind == "Difference":
            st.caption("For a difference (A − B) the % column is measured against a value that can be near zero or negative, so rely on the points moved.")
        st.caption("Past averages, not a forecast. Points are in each ticker's own price units. 'Cases counted' is how many past candles in the bin had "
                   f"{N_} candles of data after them - small counts are less reliable.")
    st.caption(f"Current {kind.lower()}: {float(r.iloc[-1]):,.4f} → bin {show.loc[cur, 'Bin']}. Data: {tf_}, {len(r)} candles.")
    downloads(show, f"bins_{s}_{tf_}", f"ca_bins_dl_{s}")


def ca_figure(df, X, start, sel, title, sym, tf, levels=None, show_bars=250, height=650, patterns=None, draw=None):
    from plotly.subplots import make_subplots
    n = len(df)
    s0 = max(0, n - int(show_bars))
    pm = pattern_min_index(patterns) if patterns else None
    if pm is not None:
        s0 = min(s0, max(0, pm - 3))          # make sure every drawn pattern is inside the view
    d = df.iloc[s0:]
    x = d.index.tz_localize(None)
    over, panels = [], []
    for name, p in sel.items():
        kind, _, fn = CA_IND[name]
        traces, hl = fn(X, p)
        if kind == "price":
            over += traces
        else:
            panels.append((name, traces, hl))
    rh = [1.0] if not panels else [0.62] + [0.38 / len(panels)] * len(panels)
    fig = make_subplots(rows=1 + len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=rh)
    fig.add_trace(go.Candlestick(
        x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price", whiskerwidth=0.6,
        increasing=dict(line=dict(color="#2ebd85", width=1), fillcolor="#2ebd85"),
        decreasing=dict(line=dict(color="#f6465d", width=1), fillcolor="#f6465d")), row=1, col=1)
    pal = ["#f5a623", "#4aa3ff", "#b57bff", "#ffd400", "#00e5ff", "#ff7ab6", "#9be15d", "#ff9f6e"]

    def add(lab, arr, sty, col, row, i):
        y = np.asarray(arr, float)[s0:]
        if sty == "bar":
            colors = np.asarray(col, object)[s0:].tolist() if isinstance(col, list) else \
                ["#2ebd85" if (v >= 0 or np.isnan(v)) else "#f6465d" for v in y]
            fig.add_trace(go.Bar(x=x, y=y, name=lab, marker_color=colors, opacity=0.85), row=row, col=1)
        else:
            fig.add_trace(go.Scatter(x=x, y=y, name=lab, mode="markers" if sty == "dot" else "lines", connectgaps=False,
                                     marker=dict(size=3, color=col or pal[i % 8]), line=dict(width=1.4, color=col or pal[i % 8])),
                          row=row, col=1)
    for i, (lab, arr, sty, col) in enumerate(over):
        add(lab, arr, sty, col, 1, i)
    for r, (name, traces, hl) in enumerate(panels, start=2):
        for j, (lab, arr, sty, col) in enumerate(traces):
            add(lab, arr, sty, col, r, j)
        for v in hl:
            fig.add_hline(y=v, row=r, col=1, line=dict(color="#777", width=1, dash="dot"))
        fig.update_yaxes(title_text=name, row=r, col=1, side="right")
    if patterns:
        draw_patterns(fig, patterns, x, s0)
    lo_, hi_ = float(d["low"].min()), float(d["high"].max())
    pad = max((hi_ - lo_) * 0.06, 1e-12)
    if levels:
        for lv in levels:
            if lo_ - 3 * pad <= lv["Price"] <= hi_ + 3 * pad:
                fig.add_hline(y=lv["Price"], row=1, col=1, line=dict(color=LVL_COL.get(lv["Group"], "#999"), width=1, dash="dash"),
                              annotation_text=lv["Level"], annotation_position="left", annotation_font_size=10)
    fig.add_hline(y=float(d["close"].iloc[-1]), row=1, col=1, line=dict(color="#cfd3da", width=1, dash="dot"),
                  annotation_text=fp(float(d["close"].iloc[-1])), annotation_position="right", annotation_font_size=11)
    # y-range from the candles only, so far-away overlays (VWAP, Ichimoku, SAR…) can never squash the candles
    fig.update_yaxes(range=[lo_ - pad, hi_ + pad], row=1, col=1, side="right", gridcolor="rgba(255,255,255,0.07)")
    for dw in (draw or []):
        try:
            _add_drawing(fig, x[-1], dw)
        except Exception:
            pass
    fig.update_layout(title=dict(text=title, x=0.01), template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                      height=int(height) + 150 * len(panels), margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_rangeslider_visible=False, uirevision=f"ca_{sym}_{tf}_{show_bars}", hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=0, font=dict(size=11)))
    fig.update_xaxes(rangebreaks=rbreaks(sym, tf), rangeslider_visible=False, gridcolor="rgba(255,255,255,0.05)",
                     showspikes=True, spikemode="across", spikethickness=1, spikecolor="#666")
    return brighten(fig)



# ---- analysis helpers -------------------------------------------------------
def cluster_levels(vals, tol):
    groups = []
    for v in sorted(vals):
        if groups and abs(v - float(np.mean(groups[-1]))) <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [(float(np.mean(g)), len(g)) for g in groups]


def structure_events(X, k):
    """BOS / CHoCH events from confirmed swing pivots (close-based breaks)."""
    ch = cl = np.nan
    trend, ev = 0, []
    for i in range(X.n):
        j = i - k
        if j >= k:
            if X.h[j] >= X.h[j - k: j + k + 1].max():
                ch = X.h[j]
            if X.l[j] <= X.l[j - k: j + k + 1].min():
                cl = X.l[j]
        if not np.isnan(ch) and X.c[i] > ch:
            ev.append((i, "CHoCH" if trend == -1 else "BOS", 1, float(ch)))
            trend, ch = 1, np.nan
        elif not np.isnan(cl) and X.c[i] < cl:
            ev.append((i, "CHoCH" if trend == 1 else "BOS", -1, float(cl)))
            trend, cl = -1, np.nan
    return ev, trend


def find_ob(X, i, d, back=15):
    for b in range(i - 1, max(i - back, 0) - 1, -1):
        if (d == 1 and X.c[b] < X.o[b]) or (d == -1 and X.c[b] > X.o[b]):
            return b
    return None


def ca_htf(df, tf):
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    out = {}
    if TF_MIN[tf] < 1440:
        out["day"] = df.resample("1D").agg(agg).dropna()
    elif TF_MIN[tf] == 1440:
        out["day"] = df[["open", "high", "low", "close"]]
    if "day" in out and TF_MIN[tf] < 10080:
        out["week"] = out["day"].resample("W-SUN").agg(agg).dropna()
    return out


def ca_analyze(df, X, tf, k=3, lookback=500):
    n, price = X.n, float(X.c[-1])
    atr = X.atr(14)
    a = float(atr[-1]) if n and np.isfinite(atr[-1]) else float(np.nanmean(X.h - X.l))
    a = a if a > 0 else price * 0.001
    tol = max(0.25 * a, price * 0.0005)
    notes = {s_: [] for s_ in ("Trend & structure", "Support & resistance", "Liquidity", "SMC (smart money)", "ICT", "Key technical levels")}
    levels = []

    def add(sec, txt):
        notes[sec].append(txt)

    def lvl(name, p, grp):
        if p is not None and np.isfinite(p):
            levels.append({"Level": name, "Price": float(p), "Group": grp})

    def ago(i):
        b = n - 1 - i
        return "on the current candle" if b == 0 else f"{b} candle{'s' if b != 1 else ''} ago"

    def pct(p):
        return f"{(p / price - 1) * 100:+.2f}%"

    hs, ls = [], []
    for j in range(max(k, n - lookback), n - k):
        if X.h[j] >= X.h[j - k: j + k + 1].max():
            hs.append((j, float(X.h[j])))
        if X.l[j] <= X.l[j - k: j + k + 1].min():
            ls.append((j, float(X.l[j])))

    # ---- trend & structure
    score, tot, parts = 0, 0, []
    for m in (20, 50, 200):
        v = float(X.ema(m)[-1])
        if np.isfinite(v):
            up = price > v
            parts.append(f"{'above' if up else 'below'} EMA{m} ({fp(v)})")
            lvl(f"EMA {m}", v, "Key")
            if m != 200:
                score, tot = score + (1 if up else -1), tot + 1
    if parts:
        add("Trend & structure", "Price is " + ", ".join(parts) + ".")
    ev, trend = structure_events(X, k)
    if len(hs) >= 2 and len(ls) >= 2:
        hh, hl_ = hs[-1][1] > hs[-2][1], ls[-1][1] > ls[-2][1]
        txt = ("Higher highs and higher lows → bullish structure." if hh and hl_ else
               "Lower highs and lower lows → bearish structure." if (not hh and not hl_) else
               "Higher low but lower high → contracting range (triangle / compression)." if hl_ else
               "Higher high but lower low → expanding / choppy range.")
        add("Trend & structure", txt)
        score, tot = score + (1 if hh and hl_ else -1 if (not hh and not hl_) else 0), tot + 1
    if ev:
        i, kind, d_, lv = ev[-1]
        add("Trend & structure", f"Last structure event: **{'Bullish' if d_ == 1 else 'Bearish'} {kind}** {ago(i)} (close beyond {fp(lv)})."
            + (" CHoCH = first sign of a trend change." if kind == "CHoCH" else " BOS = trend continuation."))
    ln, tr_ = X.st(3.0, 10)
    if tr_[-1] != 0:
        add("Trend & structure", f"Supertrend (3,10) is **{'bullish' if tr_[-1] == 1 else 'bearish'}** (line {fp(float(ln[-1]))}).")
        score, tot = score + int(tr_[-1]), tot + 1
        lvl("Supertrend", float(ln[-1]), "Key")
    rsi_ = float(X.rsi(14)[-1])
    adx_ = float(X.adx(14, 14)[2][-1])
    mh = float(X.macd()[2][-1])
    if np.isfinite(rsi_):
        add("Trend & structure", f"RSI(14) = {rsi_:.1f} → " + ("overbought" if rsi_ >= 70 else "oversold" if rsi_ <= 30 else
                                                              "bullish momentum" if rsi_ >= 55 else "bearish momentum" if rsi_ <= 45 else "neutral") + ".")
        score, tot = score + (1 if rsi_ > 50 else -1), tot + 1
    if np.isfinite(adx_):
        add("Trend & structure", f"ADX(14) = {adx_:.1f} → " + ("strong trend" if adx_ >= 25 else "weak trend" if adx_ >= 20 else "range-bound / no trend") + ".")
    if np.isfinite(mh):
        add("Trend & structure", f"MACD histogram {'positive' if mh > 0 else 'negative'} ({mh:.4g}).")
        score, tot = score + (1 if mh > 0 else -1), tot + 1
    bias = "BULLISH" if tot and score >= tot * 0.5 else "BEARISH" if tot and score <= -tot * 0.5 else "NEUTRAL / MIXED"
    notes["Trend & structure"].insert(0, f"**Overall bias: {bias}** ({score:+d} of ±{tot} signals).")
    bias_dir = 1 if bias == "BULLISH" else -1 if bias == "BEARISH" else (trend or 0)

    # ---- support & resistance
    res_c = sorted(cluster_levels([v for _, v in hs if v > price], tol))
    sup_c = sorted(cluster_levels([v for _, v in ls if v < price], tol), reverse=True)
    for i, (v, c_) in enumerate(res_c[:3], 1):
        lvl(f"Resistance {i} ({c_}x)", v, "S/R")
    for i, (v, c_) in enumerate(sup_c[:3], 1):
        lvl(f"Support {i} ({c_}x)", v, "S/R")

    def fmt_zone(lst):
        return "; ".join(f"**{fp(v)}** ({pct(v)}, {abs(v - price) / a:.1f} ATR, {c_} touch{'es' if c_ != 1 else ''})" for v, c_ in lst[:3])
    add("Support & resistance", "Resistance above: " + (fmt_zone(res_c) if res_c else "none in loaded data - price is at/near the highs (blue sky)") + ".")
    add("Support & resistance", "Support below: " + (fmt_zone(sup_c) if sup_c else "none in loaded data - price is at/near the lows") + ".")
    w = min(50, n)
    r_hi, r_lo = float(X.h[-w:].max()), float(X.l[-w:].min())
    lvl(f"{w}-candle high", r_hi, "S/R")
    lvl(f"{w}-candle low", r_lo, "S/R")
    if r_hi > r_lo:
        add("Support & resistance", f"Last {w} candles range {fp(r_lo)} – {fp(r_hi)}; price sits at {(price - r_lo) / (r_hi - r_lo) * 100:.0f}% of that range.")
    if res_c and sup_c:
        add("Support & resistance", f"Nearest room: {abs(res_c[0][0] - price) / a:.1f} ATR to resistance vs {abs(price - sup_c[0][0]) / a:.1f} ATR to support.")

    # ---- liquidity
    eh = [(v, c_) for v, c_ in cluster_levels([v for _, v in hs[-40:]], tol) if c_ >= 2 and v > price]
    el = [(v, c_) for v, c_ in cluster_levels([v for _, v in ls[-40:]], tol) if c_ >= 2 and v < price]
    if eh:
        v, c_ = min(eh)
        add("Liquidity", f"Equal highs near **{fp(v)}** ({c_} touches, {pct(v)}) → buy-side liquidity (stop orders) resting above.")
        lvl("Equal highs (BSL)", v, "Liquidity")
    if el:
        v, c_ = max(el)
        add("Liquidity", f"Equal lows near **{fp(v)}** ({c_} touches, {pct(v)}) → sell-side liquidity resting below.")
        lvl("Equal lows (SSL)", v, "Liquidity")
    ub = [v for j, v in hs if v > price and X.h[j + 1:].max(initial=-np.inf) < v]
    us = [v for j, v in ls if v < price and X.l[j + 1:].min(initial=np.inf) > v]
    if ub:
        add("Liquidity", f"Nearest un-swept swing high: **{fp(min(ub))}** ({pct(min(ub))}) - likely draw on liquidity for upside.")
        lvl("Un-swept swing high", min(ub), "Liquidity")
    if us:
        add("Liquidity", f"Nearest un-swept swing low: **{fp(max(us))}** ({pct(max(us))}) - likely draw on liquidity for downside.")
        lvl("Un-swept swing low", max(us), "Liquidity")
    sweeps = []
    for b in range(max(n - 10, 1), n):
        for j, v in hs:
            if j < b - k and X.h[j + 1:b].max(initial=-np.inf) < v and X.h[b] > v and X.c[b] < v:
                sweeps.append((b, "buy-side", v))
        for j, v in ls:
            if j < b - k and X.l[j + 1:b].min(initial=np.inf) > v and X.l[b] < v and X.c[b] > v:
                sweeps.append((b, "sell-side", v))
    if sweeps:
        b, side, v = max(sweeps, key=lambda t: t[0])
        add("Liquidity", f"✅ **Liquidity sweep:** {side} liquidity at {fp(v)} was taken {ago(b)} (wick through, close back "
                         f"{'below' if side == 'buy-side' else 'above'}) → {'bearish' if side == 'buy-side' else 'bullish'} reversal signal.")
    else:
        add("Liquidity", "No liquidity sweep in the last 10 candles.")

    # ---- SMC
    bos = [e for e in ev if e[1] == "BOS"]
    chs = [e for e in ev if e[1] == "CHoCH"]
    if chs:
        i, _, d_, lv = chs[-1]
        add("SMC (smart money)", f"Last CHoCH: {'bullish' if d_ == 1 else 'bearish'} at {fp(lv)}, {ago(i)}.")
    if bos:
        i, _, d_, lv = bos[-1]
        add("SMC (smart money)", f"Last BOS: {'bullish' if d_ == 1 else 'bearish'} at {fp(lv)}, {ago(i)}.")
    obb, obs = [], []
    for (i, kind, d_, lv) in ev[-8:]:
        b = find_ob(X, i, d_)
        if b is None:
            continue
        zl, zh = float(X.l[b]), float(X.h[b])
        later = X.c[b + 1:]
        if d_ == 1 and not (later < zl).any():
            obb.append((zl, zh, i))
        if d_ == -1 and not (later > zh).any():
            obs.append((zl, zh, i))
    cb = [z for z in obb if z[1] <= price * 1.001]
    cs = [z for z in obs if z[0] >= price * 0.999]
    if cb:
        zl, zh, i = max(cb, key=lambda z: z[1])
        add("SMC (smart money)", f"Bullish order block (demand) **{fp(zl)} – {fp(zh)}** ({pct(zh)}), formed {ago(i)}, still unmitigated.")
        lvl("Bullish OB top", zh, "SMC")
        lvl("Bullish OB bottom", zl, "SMC")
    if cs:
        zl, zh, i = min(cs, key=lambda z: z[0])
        add("SMC (smart money)", f"Bearish order block (supply) **{fp(zl)} – {fp(zh)}** ({pct(zl)}), formed {ago(i)}, still unmitigated.")
        lvl("Bearish OB bottom", zl, "SMC")
        lvl("Bearish OB top", zh, "SMC")
    if not cb and not cs:
        add("SMC (smart money)", "No fresh unmitigated order blocks near price.")
    fb, fs = [], []
    for i in range(max(2, n - 300), n):
        if X.l[i] > X.h[i - 2] and not (X.l[i + 1:] <= X.h[i - 2]).any():
            fb.append((float(X.h[i - 2]), float(X.l[i]), i))
        if X.h[i] < X.l[i - 2] and not (X.h[i + 1:] >= X.l[i - 2]).any():
            fs.append((float(X.h[i]), float(X.l[i - 2]), i))
    fbb = [z for z in fb if z[1] <= price or z[0] <= price <= z[1]]
    fss = [z for z in fs if z[0] >= price or z[0] <= price <= z[1]]
    if fbb:
        bt, tp_, i = max(fbb, key=lambda z: z[1])
        inside = bt <= price <= tp_
        add("SMC (smart money)", f"Bullish FVG **{fp(bt)} – {fp(tp_)}** formed {ago(i)}, unfilled" + (" - **price is inside it now**." if inside else f" ({pct(tp_)}) - possible support on a pullback."))
        lvl("Bullish FVG top", tp_, "SMC")
        lvl("Bullish FVG bottom", bt, "SMC")
    if fss:
        bt, tp_, i = min(fss, key=lambda z: z[0])
        inside = bt <= price <= tp_
        add("SMC (smart money)", f"Bearish FVG **{fp(bt)} – {fp(tp_)}** formed {ago(i)}, unfilled" + (" - **price is inside it now**." if inside else f" ({pct(bt)}) - possible resistance on a rally."))
        lvl("Bearish FVG bottom", bt, "SMC")
        lvl("Bearish FVG top", tp_, "SMC")
    if not fbb and not fss:
        add("SMC (smart money)", "No unfilled fair value gaps near price.")
    w2 = min(100, n)
    rh_, rl_ = float(X.h[-w2:].max()), float(X.l[-w2:].min())
    if rh_ > rl_:
        eq, R = (rh_ + rl_) / 2, rh_ - rl_
        pos_ = (price - rl_) / R
        add("SMC (smart money)", f"Dealing range ({w2} candles) {fp(rl_)} – {fp(rh_)}, equilibrium **{fp(eq)}**: price is in "
            f"**{'PREMIUM' if pos_ > 0.5 else 'DISCOUNT'}** ({pos_ * 100:.0f}% of range) → " + ("shorts / profit-taking favoured." if pos_ > 0.5 else "longs favoured."))
        lvl("Equilibrium (50%)", eq, "SMC")
        if bias_dir >= 0:
            lvl("OTE long 0.62", rh_ - 0.62 * R, "ICT")
            lvl("OTE long 0.79", rh_ - 0.79 * R, "ICT")
            add("ICT", f"Optimal trade entry (long): retrace of the range into **{fp(rh_ - 0.79 * R)} – {fp(rh_ - 0.62 * R)}** (62–79%).")
        if bias_dir <= 0:
            lvl("OTE short 0.62", rl_ + 0.62 * R, "ICT")
            lvl("OTE short 0.79", rl_ + 0.79 * R, "ICT")
            add("ICT", f"Optimal trade entry (short): rally into **{fp(rl_ + 0.62 * R)} – {fp(rl_ + 0.79 * R)}** (62–79%).")

    # ---- ICT / key levels from higher-timeframe bars
    htf = ca_htf(df, tf)
    day, week = htf.get("day"), htf.get("week")
    lab_d = "Day" if TF_MIN[tf] < 1440 else "Prev bar"
    if day is not None and len(day) >= 1:
        cur = day.iloc[-1]
        lvl("Day open", cur["open"], "ICT")
        add("ICT", f"Day open **{fp(float(cur['open']))}** - price is {'above (bullish intraday bias)' if price > cur['open'] else 'below (bearish intraday bias)'}.")
        if len(day) >= 2:
            pv = day.iloc[-2]
            pdh, pdl = float(pv["high"]), float(pv["low"])
            lvl("PDH", pdh, "ICT")
            lvl("PDL", pdl, "ICT")
            st_h = ("**taken** (" + fp(float(cur["high"])) + (")" + (", closed back below → false breakout / sweep" if price < pdh else ", holding above → acceptance")) if cur["high"] > pdh else "untouched")
            st_l = ("**taken** (" + fp(float(cur["low"])) + (")" + (", closed back above → false breakdown / sweep" if price > pdl else ", holding below → acceptance")) if cur["low"] < pdl else "untouched")
            add("ICT", f"Previous {'day' if TF_MIN[tf] < 1440 else 'bar'} high {fp(pdh)} is {st_h}; low {fp(pdl)} is {st_l}.")
            P = (pv["high"] + pv["low"] + pv["close"]) / 3
            R_ = pv["high"] - pv["low"]
            for nm, v in (("Pivot P", P), ("R1", 2 * P - pv["low"]), ("S1", 2 * P - pv["high"]),
                          ("R2", P + R_), ("S2", P - R_)):
                lvl(nm, v, "Key")
            add("Key technical levels", f"Classic pivots (from previous {'day' if TF_MIN[tf] < 1440 else 'bar'}): P {fp(float(P))}, R1 {fp(float(2 * P - pv['low']))}, "
                                        f"S1 {fp(float(2 * P - pv['high']))}, R2 {fp(float(P + R_))}, S2 {fp(float(P - R_))}.")
    if week is not None and len(week) >= 2:
        pw = week.iloc[-2]
        lvl("PWH", pw["high"], "ICT")
        lvl("PWL", pw["low"], "ICT")
        lvl("Week open", week.iloc[-1]["open"], "ICT")
        add("ICT", f"Previous week high **{fp(float(pw['high']))}** / low **{fp(float(pw['low']))}**; week open {fp(float(week.iloc[-1]['open']))} "
                   f"({'above' if price > week.iloc[-1]['open'] else 'below'}).")
    if TF_MIN[tf] < 1440 and np.nansum(X.v) > 0:
        vw = float(X.vwap()[-1])
        lvl("VWAP", vw, "Key")
        add("Key technical levels", f"Session VWAP {fp(vw)} - price is {'above' if price > vw else 'below'} ({pct(vw)}).")
    bb_ = X.bb(20, 2.0)
    if np.isfinite(bb_[1][-1]):
        lvl("BB upper", float(bb_[1][-1]), "Key")
        lvl("BB lower", float(bb_[2][-1]), "Key")
        add("Key technical levels", f"Bollinger(20,2): {fp(float(bb_[2][-1]))} – {fp(float(bb_[1][-1]))}; "
                                    f"price is {'near the upper band' if price >= bb_[1][-1] - 0.1 * (bb_[1][-1] - bb_[2][-1]) else 'near the lower band' if price <= bb_[2][-1] + 0.1 * (bb_[1][-1] - bb_[2][-1]) else 'inside the bands'}.")
    if TF_MIN[tf] == 1440 and n >= 252:
        h52, l52 = float(X.h[-252:].max()), float(X.l[-252:].min())
        lvl("52-week high", h52, "Key")
        lvl("52-week low", l52, "Key")
        add("Key technical levels", f"52-week range {fp(l52)} – {fp(h52)}: price is {abs(h52 / price - 1) * 100:.1f}% below the high and {abs(price / l52 - 1) * 100:.1f}% above the low.")
    else:
        lvl("Loaded-data high", float(X.h.max()), "Key")
        lvl("Loaded-data low", float(X.l.min()), "Key")
    add("Key technical levels", f"ATR(14) = {fp(a)} ({a / price * 100:.2f}% of price) → a 1×ATR move from here is {fp(price - a)} / {fp(price + a)}.")
    return {"notes": notes, "levels": levels, "price": price, "atr": a, "bias": bias}


def ca_level_table(an):
    price, a = an["price"], an["atr"]
    rows = [{"Level": "▶ CURRENT PRICE", "Group": "", "Price": price}] + an["levels"]
    df = pd.DataFrame(rows).sort_values("Price", ascending=False).reset_index(drop=True)
    df["Dist %"] = ((df["Price"] / price - 1) * 100).round(2)
    df["ATR away"] = ((df["Price"] - price).abs() / a).round(1)
    df["Price"] = df["Price"].round(5)
    return df


# ----------------------------------------------------------------------------
# Trade plan (entry / SL / targets) built from the analysis levels
# ----------------------------------------------------------------------------
_PULL = {1: ("Bullish OB top", "Bullish FVG top", "OTE long 0.62", "EMA 20", "VWAP", "Supertrend", "Equilibrium (50%)", "Day open"),
         -1: ("Bearish OB bottom", "Bearish FVG bottom", "OTE short 0.62", "EMA 20", "VWAP", "Supertrend", "Equilibrium (50%)", "Day open")}
_STOPL = {1: ("Bullish OB bottom", "Un-swept swing low", "Equal lows (SSL)", "PDL", "Bullish FVG bottom", "Supertrend", "EMA 50", "PWL"),
          -1: ("Bearish OB top", "Un-swept swing high", "Equal highs (BSL)", "PDH", "Bearish FVG top", "Supertrend", "EMA 50", "PWH")}


def ca_reco(an, X, pats=()):
    price, a, L = an["price"], an["atr"], an["levels"]
    score, why = 0, []
    b = an["bias"].split(" ")[0]
    if b in ("BULLISH", "BEARISH"):
        sg = 2 if b == "BULLISH" else -2
        score += sg
        why.append((sg, f"Overall bias is **{b.lower()}** (EMA 20/50 position, market structure and Supertrend agree)."))
    _, tr_ = X.st(3.0, 10)
    if tr_[-1] != 0:
        score += int(tr_[-1])
        why.append((int(tr_[-1]), f"Supertrend (3,10) is {'bullish' if tr_[-1] == 1 else 'bearish'}."))
    _, _, h_ = X.macd(12, 26, 9)
    if np.isfinite(h_[-1]):
        sg = 1 if h_[-1] > 0 else -1
        score += sg
        why.append((sg, f"MACD histogram is {'positive' if sg == 1 else 'negative'} (momentum {'up' if sg == 1 else 'down'})."))
    r = float(X.rsi(14)[-1])
    if np.isfinite(r) and (r >= 55 or r <= 45):
        sg = 1 if r >= 55 else -1
        score += sg
        why.append((sg, f"RSI(14) = {r:.0f} - {'buyers' if sg == 1 else 'sellers'} in control" + (" (but stretched, avoid chasing)." if r >= 75 or r <= 25 else ".")))
    e20, e50 = float(X.ema(20)[-1]), float(X.ema(50)[-1])
    if np.isfinite(e20) and np.isfinite(e50):
        sg = 1 if e20 > e50 else -1
        score += sg
        why.append((sg, f"EMA 20 is {'above' if sg == 1 else 'below'} EMA 50."))
    pb = [p for p in pats if p.get("bias") in ("bull", "bear") and not p.get("fib")]
    if pb:
        sg = max(-2, min(2, sum(1 if p["bias"] == "bull" else -1 for p in pb)))
        if sg:
            score += sg
            why.append((sg, "Chart patterns: " + ", ".join(p["name"] for p in pb[:3]) + "."))
    side = 1 if score >= 2 else -1 if score <= -2 else 0
    conf = "High" if abs(score) >= 5 else "Medium" if abs(score) >= 3 else "Low"

    def pick(names, below, lo_a, hi_a, ref):
        c = [l for l in L if l["Level"] in names and (l["Price"] < ref if below else l["Price"] > ref)
             and lo_a * a <= abs(ref - l["Price"]) <= hi_a * a]
        if not c:
            return None
        return max(c, key=lambda l: l["Price"]) if below else min(c, key=lambda l: l["Price"])

    def plan(sd):
        pl = {"side": sd, "name": "LONG" if sd == 1 else "SHORT"}
        z = pick(_PULL[sd], sd == 1, 0.15, 1.5, price)
        if z:
            entry, pl["entry_note"] = z["Price"], f"Pullback entry at **{z['Level']}** ({fp(z['Price'])}) - limit order; skip the trade if price runs away without filling."
        else:
            entry, pl["entry_note"] = price, "No nearby demand/supply zone: enter at market / next candle open (≈ last price)."
        sl_l = pick(_STOPL[sd], sd == 1, 0.5, 3.0, entry)
        if sl_l:
            sl, pl["sl_note"] = sl_l["Price"] - sd * 0.2 * a, f"Just beyond **{sl_l['Level']}** ({fp(sl_l['Price'])}) with a 0.2×ATR buffer - if it breaks the idea is invalid."
        else:
            lo_ = float(X.l[-10:].min()) if sd == 1 else float(X.h[-10:].max())
            if 0.5 * a <= abs(entry - lo_) <= 3 * a:
                sl, pl["sl_note"] = lo_ - sd * 0.2 * a, f"Beyond the last 10-candle {'low' if sd == 1 else 'high'} ({fp(lo_)}) + 0.2×ATR buffer."
            else:
                sl, pl["sl_note"] = entry - sd * 1.5 * a, "No clean structure level nearby: 1.5×ATR stop."
        risk = abs(entry - sl)
        pl.update(entry=float(entry), sl=float(sl), risk=float(risk))
        cands = sorted([l for l in L if (l["Price"] - entry) * sd >= 0.8 * risk], key=lambda l: sd * l["Price"])
        tg, last = [], entry
        for l in cands:
            if len(tg) == 3:
                break
            if abs(l["Price"] - last) >= 0.3 * a and (l["Price"] - entry) * sd > 0:
                tg.append((float(l["Price"]), f"Next {'resistance' if sd == 1 else 'support'}: **{l['Level']}**"))
                last = l["Price"]
        for m_ in (1.5, 2.5, 4.0):
            if len(tg) >= 3:
                break
            px = entry + sd * m_ * risk
            if all(abs(px - t[0]) >= 0.3 * a for t in tg):
                tg.append((float(px), f"{m_:g}R projection (no level in the way)"))
        tg = sorted(tg, key=lambda t: sd * t[0])[:3]
        pl["targets"] = [{"Target": f"T{i + 1}", "Price": px, "Reward : Risk": round(abs(px - entry) / risk, 2) if risk else None,
                          "Distance %": round((px / entry - 1) * 100, 2), "Why": why_} for i, (px, why_) in enumerate(tg)]
        return pl

    plans = [plan(side)] if side else [plan(1), plan(-1)]
    ru = [t for s_, t in why if side == 0 or s_ == side]
    rc = [t for s_, t in why if side != 0 and s_ == -side]
    return {"side": side, "score": score, "conf": conf, "plans": plans, "reasons": ru, "against": rc, "atr": a, "price": price}



# ----------------------------------------------------------------------------
# Probability of profit (PoP): replay the same SL / target distances on past candles that looked like now
# ----------------------------------------------------------------------------
def pop_trade(df, tf, side, entry, sl, tgs, H=None, top_frac=0.3):
    """P(target is reached before the stop within H candles), from history.
    Every past candle is a trial: enter at its close with the same SL / target distance (as % of price), walk the next H candles
    (SL checked before target inside one candle). Trials are weighted to the `top_frac` most similar set-ups to now
    (RSI, trend, momentum, volatility, range position, volume, MACD); with too few similar trials all bars are used.
    tgs: one target or a list. Returns a list of dicts (one per target): pop (%), n (resolved trials), basis, pop_all, open_pct."""
    single = not isinstance(tgs, (list, tuple))
    tgs = [tgs] if single else list(tgs)
    out = []
    try:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        X = Ctx(df, tf, 3)
        n = X.n
        if H is None:
            H = 20 if TF_MIN.get(tf, 1) >= 1440 else 40
        H = int(max(5, min(H, n // 4)))
        if n < H + 60 or not (entry and sl and np.isfinite(entry) and np.isfinite(sl)):
            raise ValueError("not enough history")
        m = n - H
        hi = swv(X.h[1:], H)[:m]
        lo = swv(X.l[1:], H)[:m]
        c = X.c[:m]
        w = np.ones(m)
        basis = "all past candles"
        try:
            F = ss_features(X)
            M = np.column_stack([F[k] for k in F if not (k.startswith("Volume") and not np.isfinite(F[k]).any())])
            ok = np.isfinite(M).all(axis=1)
            if ok[-1] and ok.sum() > 100:
                mu, sd = M[ok].mean(0), M[ok].std(0)
                sd[sd == 0] = 1.0
                Z = np.clip((M - mu) / sd, -4, 4)
                with np.errstate(invalid="ignore"):
                    rms = np.sqrt(np.nanmean((Z - Z[-1]) ** 2, axis=1))
                rm = rms[:m].copy()
                rm[~ok[:m]] = np.inf
                k_ = max(40, int(top_frac * m))
                if np.isfinite(rm).sum() >= k_:
                    thr = np.partition(rm, k_ - 1)[k_ - 1]
                    w = (rm <= thr).astype(float)
                    basis = f"the {int(w.sum())} most similar past candles"
        except Exception:  # noqa
            pass
        slf = abs(entry - sl) / entry
        for tg in tgs:
            tgf = abs(tg - entry) / entry
            if side == 1:
                t_hit = hi >= (c * (1 + tgf))[:, None]
                s_hit = lo <= (c * (1 - slf))[:, None]
            else:
                t_hit = lo <= (c * (1 - tgf))[:, None]
                s_hit = hi >= (c * (1 + slf))[:, None]
            ft = np.where(t_hit.any(1), t_hit.argmax(1), H + 1)
            fs = np.where(s_hit.any(1), s_hit.argmax(1), H + 1)
            win, loss = ft < fs, (fs <= ft) & (fs <= H)
            res = (win | loss)
            def share(wt):
                den = float((wt * res).sum())
                return (100.0 * float((wt * win).sum()) / den, int(((wt > 0) & res).sum())) if den > 0 else (None, 0)
            pa, _ = share(np.ones(m))
            pw, nw = share(w)
            out.append({"pop": pw, "n": nw, "basis": basis, "pop_all": pa, "H": H,
                        "open_pct": 100.0 * float(((w > 0) & ~res).sum() / max((w > 0).sum(), 1))})
    except Exception as e:  # noqa
        out = [{"pop": None, "n": 0, "basis": f"n/a ({e})", "pop_all": None, "H": H or 0, "open_pct": None} for _ in tgs]
    return out[0] if single else out


def pop_md(p, label="Probability of profit"):
    """Bold one-line statement for a pop_trade() result."""
    if not p or p.get("pop") is None:
        return f"**{label}: n/a** ({(p or {}).get('basis', 'no data')})"
    return (f"**{label}: {p['pop']:.1f}%**  <span style='opacity:.7'>(target before stop within {p['H']} candles · {p['n']} past trials · "
            f"{p['basis']}; all-bars base rate {p['pop_all']:.1f}%)</span>")


def bold_cols(df, cols):
    cols = [c_ for c_ in cols if c_ in df.columns]
    if not cols:
        return df

    def fmt(v):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "" if v is None or (isinstance(v, float) and np.isnan(v)) else ("∞" if v > 0 else "-∞")
        if isinstance(v, (float, np.floating)):
            return f"{v:,.2f}" if abs(v) >= 1 or v == 0 else f"{v:.4g}"
        return v
    try:
        fm = {c_: fmt for c_ in df.columns if pd.api.types.is_float_dtype(df[c_])}
        return df.style.format(fm).map(lambda v: "font-weight: bold", subset=cols)
    except Exception:  # noqa
        return df


def ca_reco_ui(rc, sym, tf, df=None):
    hist = df
    st.markdown("#### 🎯 Trade plan (idea generated by rules - not advice)")
    d = {1: "🟢 LONG (buy)", -1: "🔴 SHORT (sell)", 0: "🟡 NO CLEAR EDGE - wait for a trigger"}[rc["side"]]
    c = st.columns(3)
    c[0].metric("Direction", d.split(" (")[0])
    c[1].metric("Confluence score", f"{rc['score']:+d}")
    c[2].metric("Confidence", rc["conf"] if rc["side"] else "—")
    if rc["side"] == 0:
        st.info("Signals conflict (score between −1 and +1). Two conditional plans are shown: take one only after price breaks "
                "its trigger and holds. Otherwise stay flat.")
    rows = []
    for pl in rc["plans"]:
        st.markdown(f"**{pl['name']} plan** - {pl['entry_note']}")
        rr = [{"Level": "Entry", "Price": pl["entry"], "Reward : Risk": None, "Distance %": None, "Why": pl["entry_note"].replace("**", "")},
              {"Level": "Stop-loss", "Price": pl["sl"], "Reward : Risk": None,
               "Distance %": round((pl["sl"] / pl["entry"] - 1) * 100, 2), "Why": pl["sl_note"].replace("**", "")}]
        rr += [{"Level": t["Target"], "Price": t["Price"], "Reward : Risk": t["Reward : Risk"], "Distance %": t["Distance %"],
                "Why": t["Why"].replace("**", "")} for t in pl["targets"]]
        tdf = pd.DataFrame(rr)
        tdf["Price"] = tdf["Price"].round(4)
        if hist is not None and pl["targets"] and pl["side"] in (1, -1):
            pps = pop_trade(hist, tf, pl["side"], pl["entry"], pl["sl"], [t["Price"] for t in pl["targets"]])
            tdf["Probability of profit %"] = [None, None] + [None if p_["pop"] is None else round(p_["pop"], 1) for p_ in pps]
            for r_, v_ in zip(rr, tdf["Probability of profit %"]):
                r_["Probability of profit %"] = v_
            st.markdown(f"**Probability of profit (target reached before the stop-loss): "
                        + " · ".join(f"{t['Target']} {('%.1f%%' % p_['pop']) if p_['pop'] is not None else 'n/a'}" for t, p_ in zip(pl["targets"], pps)) + "**")
            st.caption(f"Historical replay of this plan's SL / target distances: {pps[0]['basis']}, {pps[0]['n']} resolved trials within {pps[0]['H']} candles "
                       f"(all-bars base rate for T1: {pps[0]['pop_all']:.1f}%). A statistic of the past, not a guarantee." if pps[0]["pop"] is not None else
                       "Probability of profit could not be estimated (not enough history).")
        st.dataframe(bold_cols(tdf, ["Probability of profit %"]), hide_index=True, **STRETCH)
        for r_ in rr:
            r_["Plan"] = pl["name"]
        rows += rr
        if rc["side"] == 0:
            st.caption(f"Trigger: {'close above' if pl['side'] == 1 else 'close below'} {fp(pl['entry'])} with momentum; stop {fp(pl['sl'])}.")
        else:
            st.caption(f"Risk per unit {fp(pl['risk'])} ({pl['risk'] / rc['atr']:.1f}×ATR). Suggested management: book part at T1 and trail the stop to entry; "
                       f"exit the rest at T2/T3 or if the stop is hit. Position size = (capital × risk %) ÷ risk per unit.")
    if rc["reasons"]:
        st.markdown("**Why this plan**\n" + "\n".join(f"- {t}" for t in rc["reasons"]))
    if rc["against"]:
        st.markdown("**Against it / watch-outs**\n" + "\n".join(f"- {t}" for t in rc["against"]))
    downloads(pd.DataFrame(rows), f"trade_plan_{slug(sym)}_{tf}", f"ca_plan_{slug(sym)}")


def ca_use_sidebar(sym):
    st.session_state["ca_custom"] = sym
    st.session_state["ca_tk"] = []


def tab_analysis(cfg):
    st.subheader("📊 Chart analysis")
    st.caption("Pick tickers (presets, custom, ratios), timeframe, period and any indicators. Indicators / patterns only draw when selected; "
               "the level read-out always appears below the chart.")
    syms = ticker_multi("ca", default=[], custom_default=cfg["sym"])
    st.button("Use sidebar ticker", on_click=ca_use_sidebar, args=(cfg["sym"],), key="ca_use_sb")
    c1, c2, c3, c4, c5 = st.columns(5)
    tf = w_sel("Timeframe", "ca_tf", TF_LIST, cfg["tf"], box=c1)
    per = w_sel("Period", "ca_period", TF_PERIODS[tf], cfg["period"] if cfg["period"] in TF_PERIODS[tf] else TF_DEFAULT_PERIOD[tf], box=c2)
    k = w_num("Swing strength (bars each side)", "ca_k", 3, box=c3, min_value=1)
    show_bars = w_num("Candles to display", "ca_bars", 250, box=c4, min_value=20, step=10)
    height = w_num("Chart height (px)", "ca_h", 650, box=c5, min_value=250, step=50)
    mark = w_chk("Mark key levels on chart", "ca_mark", False)
    draw_on = w_chk("✏️ Enable drawing tools (trendlines, Fibonacci, channels, zones, freehand…)", "ca_draw_on", False)
    inds = st.multiselect("Indicators (none selected = clean candles)", list(CA_IND.keys()), key="ca_inds")
    sel = {}
    if inds:
        with st.expander("Indicator settings", expanded=True):
            cols = st.columns(min(4, len(inds)))
            for i, nm in enumerate(inds):
                with cols[i % len(cols)]:
                    st.markdown(f"**{nm}**")
                    sel[nm] = ca_params(nm, CA_IND[nm][1]) if CA_IND[nm][1] else {}
    pat_on = w_chk("Show chart patterns on the candlestick chart", "ca_pat_on", False)
    pat_sel, pat_lb, pat_tol, pat_fext = [], 150, 0.5, True
    if pat_on:
        with st.expander("Chart pattern settings", expanded=True):
            p1, p2, p3 = st.columns(3)
            pat_lb = w_num("Pattern look-back (candles)", "ca_pat_lb", 150, box=p1, min_value=20, step=10)
            pat_tol = w_num("Line-fit tolerance (× ATR)", "ca_pat_tol", 0.5, box=p2, min_value=0.05, step=0.05)
            pat_fext = w_chk("Fibonacci: include extension targets", "ca_pat_fext", True, box=p3)
            st.session_state.setdefault("ca_pat_sel", list(PATTERN_LIST))
            st.session_state["ca_pat_sel"] = [x for x in st.session_state["ca_pat_sel"] if x in PATTERN_LIST]
            pat_sel = st.multiselect("Patterns to detect", PATTERN_LIST, key="ca_pat_sel")
            st.caption("Patterns are detected from confirmed swing pivots inside the look-back window and refer to the current market state. "
                       "Raise the tolerance for looser lines, lower it for stricter ones.")
    syms = list(dict.fromkeys(syms))
    if len(syms) > 8:
        st.caption(f"{len(syms)} tickers selected - loading takes ≥{len(syms) * REQUEST_DELAY * 2:.0f}s because of the 0.3 s request spacing.")
    if st.button("📊 Load & analyze", type="primary", key="ca_run", disabled=not syms):
        items = {}
        with st.spinner("Fetching data (0.3 s throttled)…"):
            for sym in syms:
                df, ex, start, msg = load_for(cfg, sym, tf, per)
                items[sym] = {"df": df, "ex": ex, "start": start, "msg": msg}
        st.session_state["ca_data"] = {"tf": tf, "per": per, "items": items}
    data = st.session_state.get("ca_data")
    if not data:
        return
    tf_, per_ = data["tf"], data["per"]
    st.caption(f"Showing {tf_} / {per_}. Change tickers / timeframe and press the button again to reload; indicator, pattern and display changes apply instantly.")
    tabs = st.tabs(list(data["items"].keys())) if len(data["items"]) > 1 else [st.container()]
    for tb, (sym, it) in zip(tabs, data["items"].items()):
        with tb:
            if it["df"] is None:
                st.error(f"{sym}: {it['msg']}")
                continue
            if it["msg"]:
                st.info(it["msg"])
            df, start = it["df"], it["start"]
            X = Ctx(df, tf_, int(k))
            memo = it.setdefault("an", {})
            if int(k) not in memo:
                memo[int(k)] = ca_analyze(df, X, tf_, int(k))
            an = memo[int(k)]
            pats = []
            if pat_on and pat_sel:
                pk = ("pat", int(k), int(pat_lb), float(pat_tol), tuple(pat_sel), bool(pat_fext))
                if pk not in memo:
                    memo[pk] = detect_patterns(X, int(k), int(pat_lb), float(pat_tol), pat_sel, bool(pat_fext))
                pats = memo[pk]
            last, prev = float(df["close"].iloc[-1]), float(df["close"].iloc[-2])
            m = st.columns(5)
            m[0].metric(sym, fp(last), f"{(last / prev - 1) * 100:+.2f}%")
            m[1].metric("Bias", an["bias"].split(" ")[0])
            m[2].metric("ATR(14)", fp(an["atr"]))
            m[3].metric("Last candle (IST)", fmt_ts(df.index[-1])[5:16])
            m[4].button("⬅ Apply to sidebar", on_click=cb_apply, args=(sym, tf_, per_), key=f"ca_apply_{slug(sym)}")
            if draw_on:
                ca_draw_ui(sym, df, X, int(k))
            fg = ca_figure(df, X, start, sel, f"{sym} ({tf_})", sym, tf_, an["levels"] if mark else None,
                           show_bars=int(show_bars), height=int(height), patterns=pats, draw=ca_draw_state(sym) if draw_on else None)
            if draw_on:
                fg.update_layout(newshape=dict(line=dict(color="#ffd400", width=2)), dragmode="pan")
            st.plotly_chart(to_line(fg) if line_on() else fg, key=f"ca_chart_{slug(sym)}", config=CA_DRAW_CFG if (draw_on or draw_all_on()) else None, **STRETCH)
            doc_btn(fg, f"ca_chart_{slug(sym)}", info={"Ticker": sym, "Timeframe": tf_, "Period": per_, "Bias": an["bias"], "Last close": fp(last), "ATR(14)": fp(an["atr"])})
            if pat_on:
                st.markdown("#### 📐 Chart patterns")
                if not pat_sel:
                    st.info("Select at least one pattern above.")
                elif pats:
                    st.markdown("\n".join(f"- {PAT_ICON.get(p['bias'], '🟣')} **{p['name']}** - {p['text']}" for p in pats))
                else:
                    st.info(f"None of the selected patterns is active in the last {int(pat_lb)} candles.")
            if it["ex"]:
                with st.expander("Ratio legs", expanded=True):
                    for key in ("t1", "t2"):
                        nm, d = it["ex"][key]
                        Xe = Ctx(d, tf_, int(k))
                        plot(ca_figure(d, Xe, 0, sel, f"{nm} ({tf_})", nm, tf_, show_bars=int(show_bars), height=int(height) * 0.7),
                             f"ca_leg_{slug(sym)}_{key}")
            if it["ex"]:
                ca_bins_ui(sym, it, {a: b for a, b in data["items"].items() if b.get("df") is not None}, tf_)
            ca_reco_ui(ca_reco(an, X, pats), sym, tf_, df=df)
            st.markdown("#### Levels & market read-out")
            lc, rc = st.columns([3, 2])
            with lc:
                for sec, items_ in an["notes"].items():
                    if items_:
                        st.markdown(f"**{sec}**\n" + "\n".join(f"- {t}" for t in items_))
            with rc:
                lt = ca_level_table(an)
                st.dataframe(lt, hide_index=True, height=560, **STRETCH)
                downloads(lt, f"levels_{slug(sym)}_{tf_}", f"ca_lv_{slug(sym)}")
            st.caption("Educational read-out generated from price data by fixed rules - not investment advice. "
                       "OB / FVG / sweep / pattern detection follows common SMC/ICT and classical definitions; discretionary traders may mark them differently.")



# ----------------------------------------------------------------------------
# Chart patterns (rule based, drawn on the Chart-analysis candlestick plot)
# ----------------------------------------------------------------------------
PATTERN_LIST = [
    "Trendlines", "Parallel channel", "Symmetrical (converging) triangle", "Ascending triangle", "Descending triangle",
    "Rising wedge", "Falling wedge", "Flag & pole (bull / bear)", "V-shape / inverted V", "Rounding bottom / top",
    "Cup & handle", "Double top / bottom", "Head & shoulders (and inverse)", "Fibonacci retracement / extension",
]
PAT_COL = {"bull": "#00e676", "bear": "#ff5252", "neutral": "#ffd400", "fib": "#b57bff"}
PAT_ICON = {"bull": "🟢", "bear": "🔴", "neutral": "🟡"}


class _PC:
    """Detection context shared by the pattern detectors."""

    def __init__(s, X, k, lookback, tol_atr, fib_ext):
        s.X, s.k, s.n, s.last, s.fib_ext = X, k, X.n, X.n - 1, fib_ext
        atr = X.atr(14)
        s.price = float(X.c[-1])
        a = float(atr[-1]) if np.isfinite(atr[-1]) else float(np.nanmean(X.h - X.l))
        s.a = a if a > 0 else s.price * 0.001
        s.tol = tol_atr * s.a
        s.lookback = int(lookback)
        s.w0 = max(0, s.n - s.lookback)
        hs, ls = [], []
        for j in range(max(k, s.w0), s.n - k):
            if X.h[j] >= X.h[j - k: j + k + 1].max():
                hs.append((j, float(X.h[j])))
            if X.l[j] <= X.l[j - k: j + k + 1].min():
                ls.append((j, float(X.l[j])))
        s.hs, s.ls = _dedupe(hs, "H", k), _dedupe(ls, "L", k)
        s.alt = _alt(s.hs, s.ls)

    def pc(s, v):
        return f"{(v / s.price - 1) * 100:+.2f}%"


def _dedupe(piv, kind, k):
    out = []
    for i, v in piv:
        if out and i - out[-1][0] <= k:
            if (kind == "H" and v > out[-1][1]) or (kind == "L" and v < out[-1][1]):
                out[-1] = (i, v)
        else:
            out.append((i, v))
    return out


def _alt(hs, ls):
    allp = sorted([(i, v, "H") for i, v in hs] + [(i, v, "L") for i, v in ls], key=lambda t: (t[0], t[2]))
    out = []
    for p in allp:
        if out and out[-1][2] == p[2]:
            if (p[2] == "H" and p[1] > out[-1][1]) or (p[2] == "L" and p[1] < out[-1][1]):
                out[-1] = p
        else:
            out.append(p)
    return out


def _fit(pts):
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts], float)
    s, b = np.polyfit(x, y, 1)
    return float(s), float(b), float(np.abs(y - (s * x + b)).max())


def _best_line(piv, tol, min_pts=2):
    for m in range(min(6, len(piv)), max(min_pts, 2) - 1, -1):
        pts = piv[-m:]
        s, b, res = _fit(pts)
        if res <= tol:
            return s, b, pts
    return None


def _quad(y, i0):
    x = np.arange(i0, i0 + len(y), dtype=float)
    xc = x - x.mean()
    co = np.polyfit(xc, y, 2)
    fit = np.polyval(co, xc)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(((y - fit) ** 2).sum()) / ss_tot if ss_tot > 0 else 0.0
    vx = (-co[1] / (2 * co[0]) + x.mean()) if co[0] != 0 else np.nan
    return co, x, fit, r2, vx


def _ln(i0, y0, i1, y1, dash="solid", col=None, w=2):
    return {"i": [int(i0), int(i1)], "y": [float(y0), float(y1)], "dash": dash, "col": col, "w": w}


def _pat(name, bias, text, lines=(), curves=(), labels=(), fib=False):
    return {"name": name, "bias": bias, "text": text, "lines": list(lines), "curves": list(curves),
            "labels": list(labels), "fib": fib}


def _p_trend(c, sel):
    out = []
    for piv, name, sign in ((c.ls, "Uptrend line (support)", 1), (c.hs, "Downtrend line (resistance)", -1)):
        bl = _best_line(piv, c.tol)
        if not bl:
            continue
        s, b, pts = bl
        span = pts[-1][0] - pts[0][0]
        if span < 5 or sign * s * span < 0.75 * c.a:
            continue
        yl = s * c.last + b
        broken = (c.price < yl - 0.2 * c.a) if sign == 1 else (c.price > yl + 0.2 * c.a)
        bias = ("bear" if sign == 1 else "bull") if broken else ("bull" if sign == 1 else "bear")
        txt = (f"{name} through {len(pts)} swing {'lows' if sign == 1 else 'highs'}: now {fp(yl)} ({c.pc(yl)}), "
               + ("**broken** by the latest close → " + ("bearish" if sign == 1 else "bullish") + " signal."
                  if broken else "still respected → trend intact."))
        out.append(_pat(name, bias, txt, [_ln(pts[0][0], s * pts[0][0] + b, c.last, yl)], labels=[(c.last, yl, name.split(" (")[0])]))
    return out


def _p_pair(c, sel):
    out = []
    if len(c.hs) < 2 or len(c.ls) < 2:
        return out
    bh, bl = _best_line(c.hs, c.tol), _best_line(c.ls, c.tol)
    if not bh or not bl:
        return out
    sh, bh_, hp = bh
    sl, bl_, lp = bl
    i0, last, a = min(hp[0][0], lp[0][0]), c.last, c.a
    span = last - i0
    if span < 12:
        return out

    def hv(i):
        return sh * i + bh_

    def lv(i):
        return sl * i + bl_
    w0, w1 = hv(i0) - lv(i0), hv(last) - lv(last)
    npiv = len(hp) + len(lp)
    mh, ml = sh * span / a, sl * span / a
    FLAT = 1.0
    lines = [_ln(i0, hv(i0), last, hv(last)), _ln(i0, lv(i0), last, lv(last))]
    u, lo = hv(last), lv(last)
    pos = (c.price - lo) / (u - lo) if u > lo else np.nan

    def mk(name, bias, txt):
        return _pat(name, bias, txt, lines, labels=[(last, u, name)])
    if "Parallel channel" in sel and npiv >= 4 and w0 >= 1.5 * a and w1 >= 1.5 * a \
            and abs(w1 - w0) <= max(0.8 * a, 0.25 * max(w0, w1)):
        drift = (sh + sl) / 2 * span
        kind, bias = (("Ascending channel", "bull") if drift >= 1.5 * a else ("Descending channel", "bear") if drift <= -1.5 * a
                      else ("Horizontal channel (rectangle)", "neutral"))
        where = "near the upper rail" if pos > 0.8 else "near the lower rail" if pos < 0.2 else "mid-channel"
        out.append(mk(kind, bias, f"{kind}: rails {fp(lo)} – {fp(u)} (width {(u - lo) / a:.1f} ATR, {npiv} touches); price is {where} ({pos * 100:.0f}% of the channel)."))
        return out
    if npiv >= 5 and w0 >= 1.5 * a and 0.05 * w0 < w1 < 0.75 * w0:
        if "Ascending triangle" in sel and abs(mh) <= FLAT and ml >= 1.5:
            out.append(mk("Ascending triangle", "bull", f"Ascending triangle: flat resistance ≈ {fp(u)} with rising lows (support {fp(lo)}). Breakout above {fp(u)} is the bullish trigger."))
        elif "Descending triangle" in sel and abs(ml) <= FLAT and mh <= -1.5:
            out.append(mk("Descending triangle", "bear", f"Descending triangle: flat support ≈ {fp(lo)} with falling highs (resistance {fp(u)}). Break below {fp(lo)} is the bearish trigger."))
        elif "Symmetrical (converging) triangle" in sel and mh <= -FLAT and ml >= FLAT:
            out.append(mk("Symmetrical triangle", "neutral", f"Symmetrical / converging triangle between {fp(lo)} and {fp(u)} (squeezing to {w1 / w0 * 100:.0f}% of its start width). Trade the break of either side."))
        elif "Rising wedge" in sel and mh >= FLAT and ml >= FLAT and ml > mh:
            out.append(mk("Rising wedge", "bear", f"Rising wedge: both lines rise but converge ({fp(lo)} – {fp(u)}). Usually resolves down; a close below {fp(lo)} confirms."))
        elif "Falling wedge" in sel and mh <= -FLAT and ml <= -FLAT and mh < ml:
            out.append(mk("Falling wedge", "bull", f"Falling wedge: both lines fall but converge ({fp(lo)} – {fp(u)}). Usually resolves up; a close above {fp(u)} confirms."))
    return out


def _p_flag(c, sel):
    X, a, n = c.X, c.a, c.n
    best = None
    for L in range(5, 26):
        f0 = n - L
        if f0 < 8:
            break
        fh, fl, fc = X.h[f0:], X.l[f0:], X.c[f0:]
        rng = float(fh.max() - fl.min())
        slope = float(np.polyfit(np.arange(L, dtype=float), fc, 1)[0])
        for P in (4, 6, 8, 10, 13, 16, 20):
            p0 = f0 - P
            if p0 < 0 or n - p0 > c.lookback + 5:
                continue
            move = float(X.c[f0 - 1] - X.c[p0])
            mv = abs(move)
            if mv < 3.5 * a or mv / P < 0.3 * a:
                continue
            sg = 1 if move > 0 else -1
            retr = (X.c[f0 - 1] - fl.min()) / mv if sg == 1 else (fh.max() - X.c[f0 - 1]) / mv
            drift = slope * L * sg
            if retr <= 0.5 and rng <= 0.7 * mv and -0.55 * mv <= drift <= 0.15 * mv:
                sc = mv / a
                if best is None or sc > best[0]:
                    best = (sc, sg, L, P, f0, p0, mv, slope, float(retr))
    if not best:
        return []
    _, sg, L, P, f0, p0, mv, slope, retr = best
    xs = np.arange(f0, n, dtype=float)
    up_b = float(np.max(X.h[f0:] - slope * xs))
    lo_b = float(np.min(X.l[f0:] - slope * xs))
    uy, ly = slope * (n - 1) + up_b, slope * (n - 1) + lo_b
    name = "Bull flag & pole" if sg == 1 else "Bear flag & pole"
    trig = uy if sg == 1 else ly
    tgt = trig + sg * mv
    status = ("breakout above the flag" if c.price > uy + 0.25 * c.a else "breakdown below the flag" if c.price < ly - 0.25 * c.a else "still inside the flag")
    lines = [_ln(p0, X.c[p0], f0 - 1, X.c[f0 - 1], w=3), _ln(f0, slope * f0 + up_b, n - 1, uy), _ln(f0, slope * f0 + lo_b, n - 1, ly)]
    txt = (f"{name}: pole {'+' if sg == 1 else '−'}{mv / a:.1f} ATR in {P} candles, flag of {L} candles retracing {retr * 100:.0f}% of the pole ({status}). "
           f"Trigger {fp(trig)}; measured-move target ≈ {fp(tgt)}.")
    return [_pat(name, "bull" if sg == 1 else "bear", txt, lines, labels=[(n - 1, uy if sg == 1 else ly, name.split(" &")[0])])]


def _p_v(c, sel):
    X, a, n, last, price = c.X, c.a, c.n, c.last, c.price
    out = []
    for kind in ("V", "IV"):
        piv = c.ls if kind == "V" else c.hs
        for j, v in reversed(piv[-3:]):
            i0 = max(0, j - 30)
            if j - i0 < 3:
                continue
            if kind == "V":
                seg = X.h[i0:j]
                iH = i0 + int(np.argmax(seg))
                ext = float(seg.max())
                move, rec = ext - v, price - v
            else:
                seg = X.l[i0:j]
                iH = i0 + int(np.argmin(seg))
                ext = float(seg.min())
                move, rec = v - ext, v - price
            dn, up = j - iH, last - j
            if move >= 4 * a and 3 <= dn <= 30 and up >= 2 and move / dn >= 0.35 * a and rec >= 0.6 * move \
                    and 0.4 * dn <= up <= 2.5 * dn + 3:
                nm = "V-shape (V bottom)" if kind == "V" else "Inverted V (reverse V top)"
                txt = (f"{nm}: {'drop' if kind == 'V' else 'rally'} of {move / a:.1f} ATR over {dn} candles, then {rec / move * 100:.0f}% retraced in {up} candles. "
                       f"Pivot {fp(v)}; the origin level {fp(ext)} is the key {'resistance' if kind == 'V' else 'support'}.")
                out.append(_pat(nm, "bull" if kind == "V" else "bear", txt,
                                [_ln(iH, ext, j, v), _ln(j, v, last, price)], labels=[(j, v, "V" if kind == "V" else "Λ")]))
                break
    return out


def _p_round(c, sel):
    X, a, n = c.X, c.a, c.n
    best = None
    for W in [w for w in (30, 40, 50, 60, 80, 100, 120, 150, 200, 300) if w <= min(n, c.lookback)]:
        i0 = n - W
        co, x, fit, r2, vx = _quad(X.c[i0:], i0)
        if co[0] == 0 or r2 < 0.75 or not (0.25 <= (vx - i0) / W <= 0.75):
            continue
        bottom = co[0] > 0
        ext = fit.min() if bottom else fit.max()
        dl, dr = abs(fit[0] - ext), abs(fit[-1] - ext)
        depth = min(dl, dr)
        if depth < 3 * a or max(dl, dr) > 2.5 * depth:
            continue
        if best is None or r2 + 1e-4 * W > best[0]:
            best = (r2 + 1e-4 * W, W, bottom, x, fit, r2, depth, float(fit[0]), float(fit[-1]), i0)
    if not best:
        return []
    _, W, bottom, x, fit, r2, depth, rl, rr, i0 = best
    nm = "Rounding bottom (saucer)" if bottom else "Rounding top"
    txt = (f"{nm} over {W} candles: curve depth {depth / a:.1f} ATR, fit R² {r2:.2f}. "
           + (f"Left rim ≈ {fp(rl)} is the breakout level." if bottom else f"Left rim ≈ {fp(rl)} marks the top; a close under the curve's right side confirms weakness."))
    return [_pat(nm, "bull" if bottom else "bear", txt, curves=[{"i": x.astype(int), "y": fit}],
                 labels=[(int(x[len(x) // 2]), float(fit[len(fit) // 2]), nm.split(" (")[0])])]


def _p_cup(c, sel):
    X, a, n = c.X, c.a, c.n
    best = None
    for Hn in (3, 5, 8, 12, 16, 20, 25):
        e = n - 1 - Hn
        for W in [w for w in (30, 40, 50, 60, 80, 100, 120, 150, 200) if w + Hn <= min(n, c.lookback) and Hn <= w // 3]:
            s = e - W + 1
            if s < 0:
                continue
            co, x, fit, r2, vx = _quad(X.c[s:e + 1], s)
            if co[0] <= 0 or r2 < 0.7 or not (0.3 <= (vx - s) / W <= 0.7):
                continue
            m = max(3, W // 12)
            rimL, rimR = float(X.h[s:s + m].max()), float(X.h[e - m + 1:e + 1].max())
            depth = min(rimL, rimR) - float(X.l[s:e + 1].min())
            if depth < 3 * a or abs(rimL - rimR) > 0.3 * depth:
                continue
            hh, hl = float(X.h[e + 1:].max()), float(X.l[e + 1:].min())
            pull = rimR - hl
            if not (0.08 * depth <= pull <= 0.5 * depth) or hh > rimR + 0.5 * depth or c.price < hl:
                continue
            if best is None or r2 + 1e-4 * W > best[0]:
                best = (r2 + 1e-4 * W, W, Hn, s, e, x, fit, r2, rimL, rimR, depth, hl, e + 1 + int(np.argmin(X.l[e + 1:])))
    if not best:
        return []
    _, W, Hn, s, e, x, fit, r2, rimL, rimR, depth, hl, ih = best
    status = "price is above the rim → breakout" if c.price > rimR else "waiting for a close above the rim"
    txt = (f"Cup & handle: cup of {W} candles (depth {depth / a:.1f} ATR, R² {r2:.2f}) + {Hn}-candle handle pulling back {(rimR - hl) / depth * 100:.0f}% of the cup. "
           f"Rim / breakout level **{fp(rimR)}** - {status}; measured target ≈ {fp(rimR + depth)}.")
    return [_pat("Cup & handle", "bull", txt,
                 lines=[_ln(s, rimL, c.last, rimR, dash="dash"), _ln(e, X.h[e], ih, hl), _ln(ih, hl, c.last, c.price)],
                 curves=[{"i": x.astype(int), "y": fit}], labels=[(s + W // 2, float(fit[len(fit) // 2]), "Cup & handle")])]


def _p_double(c, sel):
    X, a = c.X, c.a
    out = []
    for kind in ("top", "bottom"):
        piv = c.hs if kind == "top" else c.ls
        if len(piv) < 2:
            continue
        (i1, v1), (i2, v2) = piv[-2:]
        if not (5 <= i2 - i1) or abs(v1 - v2) > max(0.75 * a, 0.0015 * c.price):
            continue
        if kind == "top":
            neck = float(X.l[i1:i2 + 1].min())
            depth = min(v1, v2) - neck
            if depth < 1.5 * a or X.h[i2 + 1:].max(initial=-np.inf) > max(v1, v2) + 0.5 * a:
                continue
            conf = c.price < neck
            nm, bias = "Double top", "bear"
            tgt = neck - depth
        else:
            neck = float(X.h[i1:i2 + 1].max())
            depth = neck - max(v1, v2)
            if depth < 1.5 * a or X.l[i2 + 1:].min(initial=np.inf) < min(v1, v2) - 0.5 * a:
                continue
            conf = c.price > neck
            nm, bias = "Double bottom", "bull"
            tgt = neck + depth
        txt = (f"{nm}: two {'peaks' if kind == 'top' else 'troughs'} at {fp(v1)} / {fp(v2)} ({i2 - i1} candles apart), neckline {fp(neck)}. "
               + (f"**Neckline broken** → measured target ≈ {fp(tgt)}." if conf else f"Not confirmed until a close {'below' if kind == 'top' else 'above'} {fp(neck)} (target ≈ {fp(tgt)})."))
        out.append(_pat(nm, bias if conf else "neutral", txt,
                        [_ln(i1, v1, i2, v2, w=3), _ln(i1, neck, c.last, neck, dash="dash")], labels=[(i2, v2, nm)]))
    return out


def _p_hs(c, sel):
    out, alt, a = [], c.alt, c.a
    for off in (0, 1):
        seg = alt[len(alt) - 5 - off: len(alt) - off] if len(alt) - off >= 5 else []
        if len(seg) != 5:
            continue
        kinds = "".join(p[2] for p in seg)
        if kinds not in ("HLHLH", "LHLHL"):
            continue
        top = kinds == "HLHLH"
        (i0, v0, _), (i1, v1, _), (i2, v2, _), (i3, v3, _), (i4, v4, _) = seg
        if top:
            neck_ref = max(v1, v3)
            ok = v2 > max(v0, v4) + 0.5 * a and abs(v0 - v4) <= 0.5 * (v2 - neck_ref) and v2 - neck_ref >= 2 * a
        else:
            neck_ref = min(v1, v3)
            ok = v2 < min(v0, v4) - 0.5 * a and abs(v0 - v4) <= 0.5 * (neck_ref - v2) and neck_ref - v2 >= 2 * a
        if not ok:
            continue
        sl = (v3 - v1) / (i3 - i1)
        neck_now = v1 + sl * (c.last - i1)
        conf = c.price < neck_now if top else c.price > neck_now
        height = abs(v2 - (v1 + sl * (i2 - i1)))
        tgt = neck_now - height if top else neck_now + height
        nm = "Head & shoulders" if top else "Inverse head & shoulders"
        txt = (f"{nm}: shoulders {fp(v0)} / {fp(v4)}, head {fp(v2)}, neckline now {fp(neck_now)}. "
               + (f"**Neckline broken** → measured target ≈ {fp(tgt)}." if conf else f"Awaiting a close {'below' if top else 'above'} the neckline (target ≈ {fp(tgt)})."))
        out.append(_pat(nm, ("bear" if top else "bull") if conf else "neutral", txt,
                        [_ln(i0, v0, i1, v1), _ln(i1, v1, i2, v2), _ln(i2, v2, i3, v3), _ln(i3, v3, i4, v4),
                         _ln(i1, v1, c.last, neck_now, dash="dash")], labels=[(i2, v2, "H" if top else "IH")]))
        break
    return out


def _p_fib(c, sel):
    X, a, n = c.X, c.a, c.n
    pts = list(c.alt)
    if pts:
        li, lv, lk = pts[-1]
        if li < c.last:
            if lk == "L":
                j = li + 1 + int(np.argmax(X.h[li + 1:]))
                pts.append((j, float(X.h[j]), "H"))
            else:
                j = li + 1 + int(np.argmin(X.l[li + 1:]))
                pts.append((j, float(X.l[j]), "L"))
    leg = None
    for t in range(len(pts) - 1, 0, -1):
        (i0, v0, _), (i1, v1, _) = pts[t - 1], pts[t]
        if abs(v1 - v0) >= 3 * a:
            leg = (i0, v0, i1, v1)
            break
    if not leg:
        return []
    i0, v0, i1, v1 = leg
    d, amp = (1 if v1 > v0 else -1), abs(v1 - v0)
    ratios = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    lv = [(r, v1 - d * r * amp) for r in ratios]
    exts = [(e, v1 + d * (e - 1) * amp) for e in (1.272, 1.618, 2.0)] if c.fib_ext else []
    xs = max(i1, c.w0)
    lines, labels = [_ln(i0, v0, i1, v1, w=2, col=PAT_COL["fib"])], []
    for r, y in lv:
        lines.append(_ln(xs, y, c.last, y, dash="dot", w=1))
        labels.append((c.last, y, f"{r:g}"))
    for e, y in exts:
        lines.append(_ln(xs, y, c.last, y, dash="dash", w=1))
        labels.append((c.last, y, f"ext {e:g}"))
    retr = (v1 - c.price) * d / amp
    below = [(r, y) for r, y in lv if r <= retr]
    above = [(r, y) for r, y in lv if r > retr]
    zone = (f"between **{below[-1][0]:g}** ({fp(below[-1][1])}) and **{above[0][0]:g}** ({fp(above[0][1])})" if below and above
            else "beyond the 0 / 1 levels")
    gp = f"{fp(v1 - d * 0.618 * amp)} – {fp(v1 - d * 0.65 * amp)}"
    txt = (f"Fibonacci on the {'up' if d == 1 else 'down'}-leg {fp(v0)} → {fp(v1)} ({amp / a:.1f} ATR): price has retraced {retr * 100:.1f}% and sits {zone}. "
           f"Golden pocket (0.618–0.65) {gp}."
           + (f" Extension targets: " + ", ".join(f"{e:g} → {fp(y)}" for e, y in exts) + "." if exts else ""))
    return [_pat("Fibonacci", "bull" if (d == 1 and retr <= 0.786) or (d == -1 and retr > 0.786) else "bear" if d == -1 else "neutral",
                 txt, lines, labels=labels, fib=True)]


def detect_patterns(X, k=3, lookback=150, tol_atr=0.5, selected=(), fib_ext=True, strict=False):
    sel = set(selected)
    if X.n < 30 or not sel:
        return []
    c = _PC(X, k, lookback, tol_atr, fib_ext)
    jobs = [({"Trendlines"}, _p_trend),
            ({"Parallel channel", "Symmetrical (converging) triangle", "Ascending triangle", "Descending triangle",
              "Rising wedge", "Falling wedge"}, _p_pair),
            ({"Flag & pole (bull / bear)"}, _p_flag), ({"V-shape / inverted V"}, _p_v),
            ({"Rounding bottom / top"}, _p_round), ({"Cup & handle"}, _p_cup), ({"Double top / bottom"}, _p_double),
            ({"Head & shoulders (and inverse)"}, _p_hs), ({"Fibonacci retracement / extension"}, _p_fib)]
    out = []
    for names, fn in jobs:
        if sel & names:
            try:
                out += fn(c, sel)
            except Exception:
                if strict:
                    raise
    return out


def draw_patterns(fig, pats, xs, s0):
    def X_(i):
        return xs[min(max(int(i) - s0, 0), len(xs) - 1)]
    for pi, p in enumerate(pats):
        col = PAT_COL["fib"] if p["fib"] else PAT_COL.get(p["bias"], "#ffd400")
        first = True
        for ln in p["lines"]:
            fig.add_trace(go.Scatter(x=[X_(ln["i"][0]), X_(ln["i"][1])], y=ln["y"], mode="lines", hoverinfo="skip",
                                     line=dict(color=ln.get("col") or col, width=ln.get("w", 2), dash=ln.get("dash", "solid")),
                                     name=p["name"], legendgroup=f"pat{pi}", showlegend=first), row=1, col=1)
            first = False
        for cv in p["curves"]:
            idx = np.asarray(cv["i"])
            m = idx >= s0
            fig.add_trace(go.Scatter(x=[X_(i) for i in idx[m]], y=np.asarray(cv["y"])[m], mode="lines", hoverinfo="skip",
                                     line=dict(color=col, width=2.5, dash="dot"), name=p["name"], legendgroup=f"pat{pi}",
                                     showlegend=first), row=1, col=1)
            first = False
        for (i, y, txt) in p["labels"]:
            fig.add_annotation(x=X_(i), y=y, text=txt, showarrow=False, font=dict(size=10, color=col),
                               bgcolor="rgba(14,17,23,0.75)", xanchor="left" if p["fib"] else "center", yanchor="middle",
                               row=1, col=1)


def pattern_min_index(pats):
    ix = [i for p in pats for ln in p["lines"] for i in ln["i"]] + [int(cv["i"][0]) for p in pats for cv in p["curves"]]
    return min(ix) if ix else None


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Straddle analysis tab
# ----------------------------------------------------------------------------
_erf = np.vectorize(math.erf)


def _ncdf(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, float) / math.sqrt(2.0)))


def bs_straddle(S, K, T, sig, r=0.0):
    """Black-Scholes European call, put (no dividends). T in years; expired options -> intrinsic value."""
    S, K, T, sig = (np.asarray(v, float) for v in np.broadcast_arrays(S, K, T, sig))
    Tc, sg = np.maximum(T, 1e-9), np.maximum(sig, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r + 0.5 * sg ** 2) * Tc) / (sg * np.sqrt(Tc))
    d2 = d1 - sg * np.sqrt(Tc)
    disc = np.exp(-r * Tc)
    call = S * _ncdf(d1) - K * disc * _ncdf(d2)
    put = K * disc * _ncdf(-d2) - S * _ncdf(-d1)
    dead = T <= 0
    return np.where(dead, np.maximum(S - K, 0), call), np.where(dead, np.maximum(K - S, 0), put)


def nice_step(price):
    for s_ in (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 25, 50, 100, 200, 500, 1000):
        if s_ >= price * 0.004:
            return s_
    return 1000


def strike_step(sym, price):
    nm = index_name(sym)
    return STRIKE_STEP.get(nm) or nice_step(price)


def _last_weekday_of_month(y, m, wd):
    d = datetime(y + (m == 12), m % 12 + 1, 1).date() - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - wd) % 7)


def _third_weekday(y, m, wd):
    d = datetime(y, m, 1).date()
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(days=14)


def expiry_rule(sym, kind):
    """(weekday, monthly-day-function). NSE: Nifty weekly + all monthlies on Tuesday; BSE: Sensex Thursday; others: Friday / 3rd Friday.
    These are the current exchange conventions - override the date in the tab if your contract differs (holidays shift expiries)."""
    nm = index_name(sym)
    if nm == "SENSEX":
        wd = 3
    elif is_indian(sym):
        wd = 1
    else:
        wd = 4
    monthly = (lambda y, m: _last_weekday_of_month(y, m, wd)) if is_indian(sym) else (lambda y, m: _third_weekday(y, m, wd))
    return wd, monthly


def expiry_on_or_after(d, sym, kind):
    wd, mon = expiry_rule(sym, kind)
    if kind == "Weekly":
        return d + timedelta(days=(wd - d.weekday()) % 7)
    e = mon(d.year, d.month)
    return e if e >= d else mon(d.year + (d.month == 12), d.month % 12 + 1)


def prev_expiry(e, sym, kind):
    wd, mon = expiry_rule(sym, kind)
    if kind == "Weekly":
        return e - timedelta(days=7)
    return mon(e.year - (e.month == 1), (e.month - 2) % 12 + 1)


def expiry_cycle(sym, kind, back, today):
    e = expiry_on_or_after(today, sym, kind)
    for _ in range(int(back)):
        e = prev_expiry(e, sym, kind)
    return prev_expiry(e, sym, kind) + timedelta(days=1), e


def pick_period(tf, days):
    for p in TF_PERIODS[tf]:
        if period_days(p) >= days:
            return p
    return TF_PERIODS[tf][-1]


def hist_vol(daily_close, window):
    r = np.log(daily_close / daily_close.shift(1))
    return (r.rolling(window, min_periods=max(5, window // 2)).std() * math.sqrt(252)).shift(1)


def straddle_model(df, vol, start, expiry, rate, iv_mult, fixed_iv, step, K0=None):
    """Theoretical straddle value over the cycle from the underlying path (Black-Scholes, calendar-time decay)."""
    exp_dt = pd.Timestamp(expiry).tz_localize(IST) + pd.Timedelta(hours=15, minutes=30)
    d = df[(df.index >= pd.Timestamp(start).tz_localize(IST)) & (df.index <= exp_dt)].copy()
    if d.empty:
        return None
    last_t = d.index[-1]
    if last_t < exp_dt - pd.Timedelta(hours=2):                       # project to expiry with spot held at the last price
        fut = pd.date_range(last_t.normalize() + pd.Timedelta(days=1, hours=15, minutes=30), exp_dt, freq="D")
        fut = fut[fut.dayofweek < 5]
        if len(fut) == 0 or fut[-1] != exp_dt:
            fut = fut.append(pd.DatetimeIndex([exp_dt]))
        proj = pd.DataFrame({"close": float(d["close"].iloc[-1])}, index=fut.unique())
        d["projected"] = False
        proj["projected"] = True
        d = pd.concat([d[["close", "projected"]], proj])
    else:
        d = d[["close"]].assign(projected=False)
    vd = vol.copy()
    vd.index = pd.Index([pd.Timestamp(x).date() for x in vd.index])
    vd = vd[~vd.index.duplicated(keep="last")]
    sig = pd.Series([vd.get(x.date(), np.nan) for x in d.index], index=d.index).ffill().bfill()
    sig = sig * iv_mult if not fixed_iv else pd.Series(fixed_iv / 100.0, index=d.index)
    sig = sig.fillna(float(np.nanmean(sig)) if sig.notna().any() else 0.2)
    T = ((exp_dt - d.index).total_seconds() / (365.0 * 86400)).to_numpy()
    S_ = d["close"].to_numpy()
    K0 = K0 or round(S_[0] / step) * step
    c0, p0 = bs_straddle(S_, K0, T, sig.to_numpy(), rate)
    Kr = np.round(S_ / step) * step
    cr, pr = bs_straddle(S_, Kr, T, sig.to_numpy(), rate)
    out = pd.DataFrame({"Spot": S_, "IV %": sig.to_numpy() * 100, "Days to expiry": T * 365,
                        "CE": c0, "PE": p0, "Straddle": c0 + p0,
                        "Rolling ATM strike": Kr, "Rolling ATM straddle": cr + pr, "Projected": d["projected"].to_numpy()}, index=d.index)
    return out, K0


def dhan_rolling(sym, creds, start, end, interval, expiry_flag, expiry_code, strike="ATM"):
    """Dhan 'expired options data' (rolling ATM). Max ~31 days per request; CALL and PUT fetched separately.
    Returns (DataFrame | None, message)."""
    res = dhan_resolve_underlying(sym)
    if not res:
        return None, f"Dhan cannot resolve {sym}"
    sid, seg, instr = res
    is_idx = instr == "INDEX"
    nm = dhan_name(sym)
    body0 = {"exchangeSegment": "BSE_FNO" if nm == "SENSEX" else "NSE_FNO", "interval": str(interval), "securityId": int(sid),
             "instrument": "OPTIDX" if is_idx else "OPTSTK", "expiryFlag": expiry_flag, "expiryCode": int(expiry_code),
             "strike": strike, "requiredData": ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"]}
    th = get_throttle()
    parts, err = {"CALL": [], "PUT": []}, None
    t0 = pd.Timestamp(start).date()
    t1 = pd.Timestamp(end).date()
    while t0 <= t1:
        t_end = min(t0 + timedelta(days=30), t1)
        for typ in ("CALL", "PUT"):
            th.wait()
            try:
                r = requests.post(f"{DHAN_API}/charts/rollingoption", json={**body0, "drvOptionType": typ, "fromDate": str(t0),
                                                                           "toDate": str(t_end + timedelta(days=1))},
                                  headers=_hdr(creds), timeout=40)
                js = r.json()
            except Exception as e:  # noqa
                err = f"Dhan request failed: {str(e)[:100]}"
                continue
            d = js.get("data", js) if isinstance(js, dict) else {}
            side = None
            for key in ("ce", "pe"):
                if isinstance(d, dict) and isinstance(d.get(key), dict) and d[key].get("timestamp"):
                    side = d[key]
            if side:
                df = pd.DataFrame({k: v for k, v in side.items() if isinstance(v, list) and len(v) == len(side["timestamp"])})
                df.index = pd.to_datetime(side["timestamp"], unit="s", utc=True).tz_convert(IST)
                parts[typ].append(df)
            else:
                err = f"Dhan: {str(js)[:160]}"
        t0 = t_end + timedelta(days=1)
    if not parts["CALL"] or not parts["PUT"]:
        return None, err or "Dhan returned no option candles for this window (check the expiry code / plan / date range)."
    ce = pd.concat(parts["CALL"]).sort_index()
    pe = pd.concat(parts["PUT"]).sort_index()
    ce, pe = ce[~ce.index.duplicated()], pe[~pe.index.duplicated()]
    j = ce[["close", "strike", "iv", "spot", "oi"]].add_prefix("ce_").join(pe[["close", "iv", "oi"]].add_prefix("pe_"), how="inner")
    out = pd.DataFrame({"Spot": j.get("ce_spot"), "Strike (rolling ATM)": j.get("ce_strike"), "CE": j["ce_close"], "PE": j["pe_close"],
                        "Straddle": j["ce_close"] + j["pe_close"], "CE IV %": j.get("ce_iv"), "PE IV %": j.get("pe_iv"),
                        "CE OI": j.get("ce_oi"), "PE OI": j.get("pe_oi")})
    return out, err


def yf_chain_snapshot(sym, max_exp=8):
    try:
        return _yf_chain_snapshot(sym, max_exp)
    except Exception as e:  # noqa
        return None, f"Could not read the option chain: {str(e)[:140]}"


def _yf_chain_snapshot(sym, max_exp=8):
    if yf is None:
        return None, "yfinance is not installed"
    th = get_throttle()
    t = yf.Ticker(sym)
    th.wait()
    exps = list(t.options or [])
    if not exps:
        return None, f"yfinance has no listed options for {sym} (it covers mainly US tickers; Indian index/stock options need Dhan)."
    th.wait()
    h = t.history(period="5d")
    spot = float(h["Close"].iloc[-1])
    rows = []
    for e in exps[:max_exp]:
        th.wait()
        try:
            ch = t.option_chain(e)
        except Exception:
            continue
        k = float(ch.calls.iloc[(ch.calls["strike"] - spot).abs().argsort().iloc[0]]["strike"])
        c = ch.calls[ch.calls["strike"] == k].iloc[0]
        p = ch.puts[ch.puts["strike"] == k]
        if p.empty:
            continue
        p = p.iloc[0]

        def px(o):
            return float((o["bid"] + o["ask"]) / 2) if o["bid"] > 0 and o["ask"] > 0 else float(o["lastPrice"])
        dte = (pd.Timestamp(e) - pd.Timestamp.now().normalize()).days
        tot = px(c) + px(p)
        rows.append({"Expiry": e, "Days": dte, "ATM strike": k, "Call": round(px(c), 2), "Put": round(px(p), 2), "Straddle": round(tot, 2),
                     "% of spot": round(tot / spot * 100, 2), "Lower breakeven": round(k - tot, 2), "Upper breakeven": round(k + tot, 2),
                     "Call IV %": round(float(c.get("impliedVolatility", np.nan)) * 100, 1),
                     "Put IV %": round(float(p.get("impliedVolatility", np.nan)) * 100, 1)})
    return (pd.DataFrame(rows), spot) if rows else (None, "No option chain could be read")


def straddle_fig(d, K0, title, actual, qty):
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.34, 0.38, 0.28], vertical_spacing=0.04,
                        subplot_titles=("Underlying", "Straddle premium (CE + PE)", f"Short-straddle P&L (sold at first value) × qty {qty:g}"))
    x = d.index
    proj = d["Projected"].to_numpy() if "Projected" in d else np.zeros(len(d), bool)
    first_p = int(np.argmax(proj)) if proj.any() else len(d)
    fig.add_trace(go.Scatter(x=x, y=d["Spot"], name="Spot", line=dict(color="#e0e0e0", width=1.6)), row=1, col=1)
    prem0 = float(d["Straddle"].iloc[0])
    if K0:
        fig.add_hline(y=K0, row=1, col=1, line=dict(color="#ffd400", dash="dot", width=1), annotation_text=f"Strike {K0:g}")
        fig.add_hline(y=K0 + prem0, row=1, col=1, line=dict(color="#ff5252", dash="dash", width=1), annotation_text="Upper BE")
        fig.add_hline(y=K0 - prem0, row=1, col=1, line=dict(color="#00e676", dash="dash", width=1), annotation_text="Lower BE")

    def line(col, name, color, row, w=1.4, dash=None):
        y = d[col]
        fig.add_trace(go.Scatter(x=x[:first_p + 1], y=y.iloc[:first_p + 1], name=name, line=dict(color=color, width=w, dash=dash)), row=row, col=1)
        if first_p < len(d):
            fig.add_trace(go.Scatter(x=x[first_p - 1 if first_p else 0:], y=y.iloc[first_p - 1 if first_p else 0:], name=f"{name} (projected, spot flat)",
                                     line=dict(color=color, width=w, dash="dot"), opacity=0.7), row=row, col=1)
    line("CE", "CE", "#00e676", 2)
    line("PE", "PE", "#ff5252", 2)
    line("Straddle", "Straddle", "#4fc3f7", 2, 2.4)
    if "Rolling ATM straddle" in d:
        line("Rolling ATM straddle", "Rolling-ATM straddle (model)", "#b0b0b0", 2, 1.2, "dash")
    pnl = (prem0 - d["Straddle"]) * qty
    fig.add_trace(go.Scatter(x=x, y=pnl, name="Short-straddle P&L", fill="tozeroy", line=dict(color="#ffb300", width=1.5)), row=3, col=1)
    fig.add_hline(y=0, row=3, col=1, line=dict(color="#777", width=1))
    fig.update_layout(title=dict(text=title, x=0.01), template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                      height=820, margin=dict(l=10, r=10, t=70, b=10), legend=dict(orientation="h", y=1.07), hovermode="x unified")
    return fig


# ----------------------------------------------------------------------------
# Rule of 16 / sigma levels tab
# ----------------------------------------------------------------------------
R16_HORIZONS = {"Annual (1σ = spot × IV/100)": 1.0, "Monthly (÷√12)": math.sqrt(1 / 12), "Weekly (÷√52)": math.sqrt(1 / 52),
                "Daily (÷√252)": math.sqrt(1 / 252), "Daily - Rule of 16 (IV ÷ 16)": 1 / 16}
R16_PROB = {1: 68.27, 2: 95.45, 3: 99.73}
R16_VIX = "^INDIAVIX"


R16_REF_MODES = ["Last completed session close (today's close once the market has closed)", "Latest live price (today's session in progress)"]


def session_done(sym, now=None):
    """True when TODAY's regular session of an Indian symbol has ended (after 15:30 IST + 10 min grace, weekday).
    Other markets / crypto / FX: never 'done' (their last completed day is yesterday's)."""
    now = now or pd.Timestamp.now(tz=IST)
    return bool(is_indian(sym) and now.weekday() < 5 and (now.hour, now.minute) >= (15, 40))


def _intraday_today(sym):
    """Today's session built from 5-minute bars -> (open, high, low, close, last_bar_time) or None.  Yahoo's DAILY bar for the current day is often
    missing, partial or a day late, while its intraday bars are current - so the day's close is taken from them."""
    df, _ = _yf_history(sym, "5m", period="5d")
    if df is None or len(df) == 0:
        return None
    idx = df.index.tz_convert(IST) if getattr(df.index, "tz", None) is not None else df.index
    today = pd.Timestamp.now(tz=IST).date()
    keep = np.array([t.date() == today for t in idx])
    if not keep.any():
        return None
    d = df[keep]
    return float(d["Open"].iloc[0]), float(d["High"].max()), float(d["Low"].min()), float(d["Close"].dropna().iloc[-1]), idx[keep][-1]


def _prev_session_close(sym, live=False):
    """Reference price -> (price, date_str, hist_vol_%, msg, as_of).
    live=False: the last COMPLETED session - for Indian symbols that is TODAY once the market has closed (built from today's intraday bars, because the
    daily bar from Yahoo arrives late), otherwise the previous session.  live=True: the latest traded price now.  Pairs are built from their legs."""
    if is_pair(sym):
        a, b = split_pair(sym)
        pa, da, ha, ma, ta = _prev_session_close(a, live)
        pb, db, hb, mb, tb = _prev_session_close(b, live)
        if pa is None or pb is None:
            return None, None, None, ma or mb, None
        op = "/" if "/" in sym else "-"
        return (pa / pb if op == "/" else pa - pb), da, None, None, (ta if ta is not None else tb)
    df, msg = _yf_history(sym, "1d", period="3mo")
    if df is None:
        return None, None, None, msg, None
    c = df["Close"].dropna()
    idx = c.index.tz_convert(IST) if getattr(c.index, "tz", None) is not None else c.index
    today = pd.Timestamp.now(tz=IST).date()
    keep = np.array([t.date() < today for t in idx])
    h = c[keep]
    if len(h) < 2:
        return None, None, None, f"{sym}: not enough daily history", None
    hv = float(np.log(h / h.shift(1)).dropna().tail(30).std() * math.sqrt(252) * 100)
    price, dstr, asof = float(h.iloc[-1]), str(idx[keep][-1].date()), idx[keep][-1]
    if live or session_done(sym):
        it = _intraday_today(sym)
        if it is not None:
            price, dstr, asof = it[3], str(today), it[4]
        elif (~keep).any():                                       # no intraday: today's daily bar (may be partial / stale)
            price, dstr, asof = float(c[~keep].iloc[-1]), str(today), idx[~keep][-1]
            msg = "today's daily bar from Yahoo (intraday bars unavailable) - verify it"
    return price, dstr, hv, msg, asof


def r16_levels(spot, iv, mult, n=3):
    sig = spot * (iv / 100.0) * mult
    return sig, {k: (spot - k * sig, spot + k * sig) for k in range(1, n + 1)}


def cb_r16_refresh():
    st.session_state.pop("r16_data", None)
    for k in [k for k in st.session_state if k.startswith(("r16_spot_", "r16_iv_", "r16_vix"))]:
        del st.session_state[k]


def tab_rule16(cfg):
    st.subheader("📐 Rule of 16 / σ levels")
    st.caption("1σ = spot × (IV ÷ 100); expected range = spot ± 1σ / 2σ / 3σ. Spot and India VIX default to the **last completed session's close** "
               "(today's close once the Indian market has closed - built from today's intraday bars - otherwise yesterday's) and stay editable; pick 'Latest live price' to use the current price. Indices use India VIX; stocks and other tickers use their own IV - the default is their "
               "30-day realised volatility (annualised), so overwrite it with the implied volatility from your option chain.")
    m = ticker_map()
    defaults = [k for k, v in m.items() if v in ("^NSEI", "^NSEBANK", "^BSESN") and k.startswith("Indices")]
    syms = ticker_multi("r16", default=defaults, custom_default="")
    syms = list(dict.fromkeys(syms))
    c1, c2 = st.columns([2, 3])
    c1.button("🔄 Re-fetch prices", on_click=cb_r16_refresh, key="r16_refresh")
    hz = c2.multiselect("Horizons", list(R16_HORIZONS), default=list(R16_HORIZONS)[:1] + list(R16_HORIZONS)[3:4], key="r16_hz")
    custom_days = w_num("Extra horizon: trading days (0 = off)", "r16_days", 0, box=c1, min_value=0)
    ref_mode = c2.selectbox("Reference price", R16_REF_MODES, key="r16_refmode",
                            help="Yahoo's daily bar for the current day often arrives hours late (or the next morning). After the Indian close the app therefore builds "
                                 "today's close from today's 5-minute bars instead, and shows the time of the last bar used.")
    live_ref = ref_mode == R16_REF_MODES[1]
    ctx_key = (str(pd.Timestamp.now(tz=IST).date()), session_done("^NSEI"), live_ref)
    if st.session_state.get("r16_ctx") != ctx_key:             # new day / market just closed / mode changed -> old prices are stale
        cb_r16_refresh()
        st.session_state["r16_ctx"] = ctx_key
    data = st.session_state.setdefault("r16_data", {})
    need = [x for x in ([R16_VIX] + syms) if x not in data]
    if need:
        with st.spinner("Fetching yesterday's closes (0.3 s throttled)…"):
            for x in need:
                p, d, hv, ms, ao = _prev_session_close(x, live=live_ref)
                data[x] = {"p": p, "d": d, "hv": hv, "msg": ms, "asof": ao}
    v = data.get(R16_VIX, {})
    sv = "r16_vix"
    if v.get("p") is not None:
        st.session_state.setdefault(sv, round(v["p"], 2))
    vix = w_num(f"India VIX (close of {v.get('d') or '-'}" + (f", last bar {fmt_ts(v['asof'])}" if v.get("asof") is not None else "") + ")", sv, round(v.get("p") or 16.0, 2), box=c1, min_value=0.0, format="%.2f")
    if v.get("p") is None:
        st.warning(f"India VIX could not be fetched ({v.get('msg')}); enter it manually.")
    if not syms:
        st.info("Select at least one ticker.")
        return
    rows, out = [], []
    for sym in syms:
        d = data.get(sym, {})
        s = slug(sym)
        idx = sym in ("^NSEI", "^NSEBANK", "^BSESN", "NIFTY_FIN_SERVICE.NS", "^NSMIDCP", "^CNX100", "^CNX200", "^CRSLDX")
        if d.get("p") is not None:
            st.session_state.setdefault(f"r16_spot_{s}", round(d["p"], 4))
        ivdef = vix if idx else (round(d["hv"], 2) if d.get("hv") else vix)
        st.session_state.setdefault(f"r16_iv_{s}", float(ivdef))
        with st.container(border=True):
            a, b, c = st.columns([2, 1, 1])
            a.markdown(f"**{sym}**  ·  price of {d.get('d') or '-'}" + (f"  ·  as of {fmt_ts(d['asof'])}" if d.get("asof") is not None else ""))
            spot = w_num("Spot / ticker price", f"r16_spot_{s}", float(d.get("p") or 0.0), box=b, min_value=0.0, format="%.4f")
            lbl = "IV % (India VIX)" if idx else ("IV % (default: 30d realised vol)" if not is_pair(sym) else "IV %")
            iv = w_num(lbl, f"r16_iv_{s}", float(ivdef), box=c, min_value=0.0, format="%.2f")
            if d.get("p") is None:
                st.warning(f"{sym}: {d.get('msg') or 'no data'} - enter the spot manually.")
            hzs = list(hz) + ([f"{int(custom_days)} trading day(s) (÷√252 × √N)"] if custom_days else [])
            tb = []
            for h in hzs:
                mult = R16_HORIZONS.get(h, math.sqrt(int(custom_days) / 252))
                sig, lv = r16_levels(spot, iv, mult)
                row = {"Horizon": h, "1σ (pts)": round(sig, 2), "1σ (%)": round(sig / spot * 100, 3) if spot else None}
                for k in (3, 2, 1):
                    row[f"−{k}σ"] = round(lv[k][0], 2)
                row["Spot"] = round(spot, 2)
                for k in (1, 2, 3):
                    row[f"+{k}σ"] = round(lv[k][1], 2)
                tb.append(row)
                rows.append({"Ticker": sym, "IV %": iv, **row})
            if tb:
                st.dataframe(pd.DataFrame(tb), hide_index=True, **STRETCH)
    if rows:
        st.markdown("**Probability of the close staying inside the band (normal assumption): ±1σ ≈ 68.3% · ±2σ ≈ 95.4% · ±3σ ≈ 99.7%** "
                    "(so ≈ 15.9% / 2.3% / 0.13% for a move beyond +1σ / +2σ / +3σ on one side).")
        st.caption("Probability the close stays inside the band (normal assumption): 1σ ≈ 68.3 %, 2σ ≈ 95.4 %, 3σ ≈ 99.7 %. "
                   "Markets have fat tails, so treat 3σ as a guide, not a ceiling. Educational - not investment advice.")
        downloads(pd.DataFrame(rows), "rule_of_16_levels", "r16_dl")


# ----------------------------------------------------------------------------
# Option-premium probability tab (VIX -> σ -> Z-score -> probability)
# ----------------------------------------------------------------------------
OP_BANDS = [(0.5, "Relatively close to the expected range"), (1.0, "Moderate distance"), (1.5, "Relatively far OTM"),
            (2.0, "Low-probability target"), (1e9, "Very low-probability target")]


def op_sigma(iv, days, basis):
    """Fraction-of-spot 1σ for `days` calendar days (basis 365) or trading days (basis 252)."""
    return iv / 100.0 * math.sqrt(max(days, 1e-9) / (365.0 if basis.startswith("Calendar") else 252.0))


def op_prob_above(S, X, sig, model, drift=0.0):
    """P(S_T > X). normal: percentage move ~ N(drift, sig); lognormal: ln(S_T/S) ~ N(drift - sig²/2, sig)."""
    if X <= 0:
        return 1.0
    if model.startswith("Normal"):
        z = ((X / S - 1.0) - drift) / sig
    else:
        z = (math.log(X / S) - (drift - 0.5 * sig * sig)) / sig
    return float(1.0 - _ncdf(z))


def op_expected_payoff(S, K, sig, model, is_call, drift=0.0):
    """Model expectation of the expiry payoff (undiscounted)."""
    if model.startswith("Normal"):
        mu, s_ = S * (1 + drift), S * sig
        d = (mu - K) / s_ if is_call else (K - mu) / s_
        pdf = math.exp(-0.5 * d * d) / math.sqrt(2 * math.pi)
        return float(s_ * (pdf + d * _ncdf(d)))
    fwd = S * math.exp(drift)
    if K <= 0:
        return float(fwd) if is_call else 0.0
    d1 = (math.log(fwd / K) + 0.5 * sig * sig) / sig
    d2 = d1 - sig
    return float(fwd * _ncdf(d1) - K * _ncdf(d2)) if is_call else float(K * _ncdf(-d2) - fwd * _ncdf(-d1))


def op_row(label, S, X, sig, model, is_call, drift):
    """Probability that expiry closes beyond X (above for CE, below for PE) and probability of touching X before expiry."""
    pa = op_prob_above(S, X, sig, model, drift)
    p = pa if is_call else 1.0 - pa
    z = (X / S - 1.0) / sig if is_call else (1.0 - X / S) / sig
    touch = min(1.0, 2.0 * p)                    # reflection principle, zero drift (approximation)
    return {"Level": label, "Underlying needed": round(X, 2), "Move (pts)": round(X - S, 2), "Move (%)": round((X / S - 1) * 100, 3),
            "Z (σ away)": round(z, 2), "P(expiry beyond) %": round(p * 100, 2), "≈ 1 in": round(1 / p, 1) if p > 0 else None,
            "P(touch before expiry) %": round(touch * 100, 2)}


def cb_op_reset():
    for k in [k for k in st.session_state if k.startswith("pp_") and k not in ("pp_tk", "pp_custom")]:
        del st.session_state[k]


OP_SF_MEAS = ["Expires worthless / OTM (seller's win)", "Seller profits (stays beyond break-even)", "Finishes in the money",
              "Buyer reaches break-even at expiry", "Buyer reaches the target multiple at expiry"]


def _op_sf_scan(spot, stp, atm, sig, iv, days, model, drift, tgt_mult):
    """Scan every CE / PE strike of the chosen expiry, keep those whose MODEL premium lies in your range and whose chosen probability is at least your threshold."""
    st.markdown("##### 🔎 Scan: strikes in a premium range with a high probability")
    st.caption("Set a premium range (for example 10-15, or 20-30) and a probability threshold. Every CE / PE strike of the expiry above is priced with the model; "
               "the ones whose premium falls in the range and whose probability is at least your threshold are listed. Premiums are MODEL values - real market "
               "premiums differ (skew, supply / demand), so check them on your broker screen.")
    a = st.columns([1, 1, 1.4, 1, 1])
    pmin = w_num("Premium from (₹)", "pp_sf_pmin", 10.0, box=a[0], min_value=0.0, step=1.0, format="%.2f")
    pmax = w_num("Premium to (₹)", "pp_sf_pmax", 15.0, box=a[1], min_value=0.0, step=1.0, format="%.2f")
    meas = w_sel("Probability of", "pp_sf_meas", OP_SF_MEAS, OP_SF_MEAS[0], box=a[2])
    thr = w_num("At least (%)", "pp_sf_thr", 90.0, box=a[3], min_value=0.0, max_value=100.0, step=1.0, format="%.1f")
    mult = tgt_mult
    if meas.startswith("Buyer reaches the target"):
        mult = w_num("Target multiple (×)", "pp_sf_mult", float(tgt_mult), box=a[4], min_value=1.0, step=1.0)
    b = st.columns(3)
    use_ce = w_chk("Include CE", "pp_sf_ce", True, box=b[0])
    use_pe = w_chk("Include PE", "pp_sf_pe", True, box=b[1])
    if pmax < pmin:
        st.warning("'Premium to' is below 'Premium from' - the two are swapped for the scan.")
        pmin, pmax = pmax, pmin
    J = int(min(max(4.5 * sig * spot / stp, 6) + 2, 600))
    rows = []
    for is_call, nm in ((True, "CE"), (False, "PE")):
        if (is_call and not use_ce) or ((not is_call) and not use_pe):
            continue
        sg = 1 if is_call else -1
        for j in range(-J, J + 1):
            K = atm + j * stp
            if K <= 0:
                continue
            pr = op_expected_payoff(spot, K, max(sig, 1e-9), "Lognormal", is_call, 0.0)
            if not (pmin <= pr <= pmax):
                continue
            f = (lambda v: v) if is_call else (lambda v: 1 - v)
            p_itm = f(op_prob_above(spot, K, sig, model, drift))
            p_be = f(op_prob_above(spot, K + sg * max(pr, 0.05), sig, model, drift))
            p_tg = f(op_prob_above(spot, K + sg * pr * mult, sig, model, drift))
            P = {OP_SF_MEAS[0]: 1 - p_itm, OP_SF_MEAS[1]: 1 - p_be, OP_SF_MEAS[2]: p_itm, OP_SF_MEAS[3]: p_be, OP_SF_MEAS[4]: p_tg}[meas]
            rows.append({"Type": nm, "Strike": round(K, 2), "Model premium (₹)": round(pr, 2), "Dist from spot (σ)": round(abs(K - spot) / spot / sig, 2),
                         "Dist (pts)": round(K - spot, 2), "Probability %": round(P * 100, 2), "≈ 1 in": round(1 / (1 - P), 1) if P < 1 else None,
                         "P(finish ITM) %": round(p_itm * 100, 2), "P(touch strike before expiry) %": round(min(1.0, 2 * p_itm) * 100, 2)})
    d = pd.DataFrame(rows)
    if d.empty:
        st.info(f"No strike of this expiry has a model premium between ₹{pmin:g} and ₹{pmax:g}. Widen the range (days left: {days:g}, IV {iv:.2f}%).")
        return
    hit = d[d["Probability %"] >= thr].sort_values(["Probability %", "Model premium (₹)"], ascending=False)
    m = st.columns(4)
    m[0].metric("Strikes in the premium range", len(d))
    m[1].metric(f"…with probability ≥ {thr:g}%", len(hit))
    m[2].metric("CE matches", int((hit["Type"] == "CE").sum()))
    m[3].metric("PE matches", int((hit["Type"] == "PE").sum()))
    if len(hit):
        b_ = hit.iloc[0]
        st.markdown(f"**Best match: {b_['Type']} {b_['Strike']:g} @ ≈ ₹{b_['Model premium (₹)']:.2f} → probability ({meas.split(' (')[0]}) {b_['Probability %']:.2f}%** "
                    f"({b_['Dist from spot (σ)']:.2f}σ from spot, ≈ 1 in {b_['≈ 1 in']} fails)")
        st.dataframe(bold_cols(hit.reset_index(drop=True), ["Probability %"]), hide_index=True, **STRETCH)
        downloads(hit, "option_setup_finder", "pp_sf_dl")
    else:
        best = d.sort_values("Probability %", ascending=False).iloc[0]
        st.info(f"No strike in ₹{pmin:g}-{pmax:g} reaches {thr:g}%. Highest in range: {best['Type']} {best['Strike']:g} at {best['Probability %']:.2f}%. "
                "Lower the threshold or change the range / expiry.")
    with st.expander(f"All {len(d)} strikes in the premium range"):
        st.dataframe(bold_cols(d.sort_values(["Type", "Strike"]).reset_index(drop=True), ["Probability %"]), hide_index=True, **STRETCH)


def op_market(sym):
    """(spot-series dict, VIX dict) with last / prev close and 30-day realised vol; shares the tab's cache."""
    cache = st.session_state.setdefault("pp_cache", {})
    if sym not in cache or R16_VIX not in cache:
        with st.spinner("Fetching spot / VIX (0.3 s throttled)…"):
            for x in dict.fromkeys([sym, R16_VIX]):
                if x in cache:
                    continue
                df, ms = _yf_history(x, "1d", period="3mo")
                if df is None:
                    cache[x] = {"last": None, "prev": None, "hv": None, "msg": ms}
                    continue
                c = df["Close"].dropna()
                hv = float(np.log(c / c.shift(1)).dropna().tail(30).std() * math.sqrt(252) * 100) if len(c) > 5 else None
                cache[x] = {"last": float(c.iloc[-1]), "prev": float(c.iloc[-2]) if len(c) > 1 else float(c.iloc[-1]), "hv": hv, "msg": None}
    return cache.get(sym, {}), cache.get(R16_VIX, {})


def op_level_p(S, p_above, sig, model, drift):
    """Underlying level X with P(S_T > X) = p_above (bisection; the probability falls as X rises)."""
    lo, hi = S * 0.02, S * 6.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if op_prob_above(S, mid, sig, model, drift) > p_above:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def op_bs(S, K, T, ivd, is_call):
    c_, p_ = bs_straddle(S, K, T, ivd, 0.0)
    return float(c_ if is_call else p_)


def op_level_for(target, K, is_call, T, ivd, S0):
    """Underlying level at which the model premium equals `target` (None if it can't be reached between 0.2× and 3× spot)."""
    lo, hi = S0 * 0.2, S0 * 3.0
    flo, fhi = op_bs(lo, K, T, ivd, is_call), op_bs(hi, K, T, ivd, is_call)
    inc = is_call
    if not (min(flo, fhi) <= target <= max(flo, fhi)):
        return None
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        v = op_bs(mid, K, T, ivd, is_call)
        if (v < target) == inc:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def n_in_10(p):
    return f"{p * 10:.1f} in 10"


def op_inputs_panel(basis, up):
    """Own inputs for the Setup finder: ticker, spot, VIX, IV, expiry, CE / PE strike and premium. -> dict or None."""
    same = w_chk("Use the ticker / spot / VIX / IV / expiry from the top of this tab (untick to enter your own below)", "pp_sf_same", False)
    if same:
        return up
    sym, _lab = ticker_single("pp_sf")
    if is_pair(sym):
        st.info("Pick a single (non-ratio) ticker for option work.")
        return None
    cs, cv = op_market(sym)
    idx = index_name(sym) is not None
    s = slug(sym)
    key = lambda n: f"pp_sf_{n}_{s}"  # noqa: E731
    spot_def, vix_def = cs.get("last") or 0.0, cv.get("last") or 14.0
    iv_def = vix_def if idx else (cs.get("hv") or vix_def)
    a = st.columns(4)
    spot = w_num("Underlying spot", key("spot"), round(spot_def, 2), box=a[0], min_value=0.0, format="%.2f")
    vix = w_num("India VIX", "pp_sf_vix", round(vix_def, 2), box=a[1], min_value=0.0, format="%.2f")
    iv = w_num("IV % used" + (" (index: default = India VIX)" if idx else " (default: 30d realised vol)"), key("iv"), round(float(iv_def), 2), box=a[2], min_value=0.0, format="%.2f")
    kind = a[3].selectbox("Expiry cycle", ["Weekly", "Monthly"], key="pp_sf_kind")
    if not spot:
        st.warning(f"No spot could be fetched ({cs.get('msg')}). Enter it manually.")
        return None
    today = pd.Timestamp.now(tz=IST).date()
    st.session_state.setdefault(key("exp" + kind), expiry_on_or_after(today, sym, kind))
    b = st.columns(3)
    expiry = b[0].date_input("Expiry date (edit if a holiday shifts it)", key=key("exp" + kind))
    cal_days = max((expiry - today).days, 0)
    trd = int(np.busday_count(today, expiry)) if expiry > today else 0
    days = w_num("Days remaining", key("days" + basis[:3] + str(expiry)), float(cal_days if basis.startswith("Calendar") else trd), box=b[1], min_value=0.0, step=0.25, format="%.2f")
    step = STRIKE_STEP.get(index_name(sym) or "", None)
    if step is None:
        step = max(round(10 ** math.floor(math.log10(spot)) / 20, 2), 0.05) if spot >= 20 else 0.5
    stp = w_num("Strike step", key("step"), float(step), box=b[2], min_value=0.01, format="%.2f")
    sig = op_sigma(iv, days if days > 0 else 1e-6, basis)
    atm = round(spot / stp) * stp
    strikes = {}
    d = st.columns(4)
    for j, (nm, is_call) in enumerate((("CE", True), ("PE", False))):
        far = round(spot * (1 + (1 if is_call else -1) * 1.0 * sig) / stp) * stp
        K = w_num(f"{nm} strike", key("k" + nm), float(far), box=d[2 * j], min_value=0.0, step=float(stp), format="%.2f")
        mp = round(max(op_expected_payoff(spot, K, max(sig, 1e-9), "Lognormal", is_call, 0.0), 0.05), 2)
        pr = w_num(f"{nm} premium ₹ (default = model; type the market price)", key(f"p{nm}{K:g}"), mp, box=d[2 * j + 1], min_value=0.05, step=0.5, format="%.2f")
        strikes[nm] = (float(K), float(pr))
    return {"sym": sym, "spot": float(spot), "vix": float(vix), "iv": float(iv), "days": float(days), "stp": float(stp), "atm": atm, "sig": sig, "strikes": strikes,
            "expiry": expiry}


def op_move_block(ctx, model, drift, basis):
    st.markdown("##### 🎚 Premium-move probability - how often does the premium move that much?")
    st.caption("Pick a move for the premium (absolute ₹ points or % of the premium) and how many times out of 10 you need it. The premium's move is converted into the "
               "underlying level that would cause it (Black-Scholes at your IV, today's time value), then the model gives the chance the underlying gets there: "
               "**touch** = at any time before expiry (≈ 2 × the expiry probability), **at expiry** = the premium would then be pure intrinsic value.")
    a = st.columns(4)
    mode = a[0].selectbox("Move defined as", ["Absolute points (₹)", "Percent of premium (%)"], key="pp_mv_mode")
    dirn = a[1].selectbox("Premium should", ["rise by", "fall by"], key="pp_mv_dir")
    pct = mode.startswith("Percent")
    amt = w_num("Amount (% )" if pct else "Amount (₹ points)", "pp_mv_amt_" + ("p" if pct else "a"), 50.0 if pct else 5.0, box=a[2], min_value=0.01, step=5.0 if pct else 1.0, format="%.2f")
    nin = int(w_num("Needed in N of 10 times", "pp_mv_n", 9, box=a[3], min_value=1, max_value=10, step=1))
    conf = nin / 10.0
    T = ctx["days"] / (365.0 if basis.startswith("Calendar") else 252.0)
    S, sig, ivd = ctx["spot"], ctx["sig"], ctx["iv"] / 100.0
    rise = dirn.startswith("rise")
    rows, sums = [], []
    for nm, is_call in (("CE", True), ("PE", False)):
        K, prem = ctx["strikes"][nm]
        base = op_bs(S, K, T, ivd, is_call)
        for fct in (0.5, 1.0, 1.5, 2.0, 3.0):
            mv = (prem * amt / 100.0 if pct else amt) * fct
            tp = prem + mv if rise else max(prem - mv, 0.05)
            L = op_level_for(base + (tp - prem), K, is_call, T, ivd, S)          # level at which the model premium moves by the same amount
            need_up = (is_call and rise) or ((not is_call) and not rise)
            if L is None:
                pt = pe = None
            else:
                pa = op_prob_above(S, L, sig, model, drift)
                pend = pa if need_up else 1 - pa
                pt = 1.0 if ((need_up and L <= S) or ((not need_up) and L >= S)) else min(1.0, 2 * pend)
            X_e = (K + tp) if is_call else (K - tp)
            up_e = (is_call and rise) or ((not is_call) and not rise)
            pa_e = op_prob_above(S, X_e, sig, model, drift)
            pe = pa_e if up_e else 1 - pa_e
            if (not rise) and tp <= 0.05:
                pe = 1 - op_prob_above(S, K, sig, model, drift) if is_call else op_prob_above(S, K, sig, model, drift)   # worthless at expiry
            r = {"Option": f"{nm} {K:g}", "Premium now ₹": round(prem, 2), "Move ₹": round(mv if rise else -mv, 2), "Move %": round((mv if rise else -mv) / prem * 100, 1),
                 "Target premium ₹": round(tp, 2), "Underlying level needed": None if L is None else round(L, 2),
                 "Underlying move (pts)": None if L is None else round(L - S, 2), "σ away": None if L is None else round(abs(L - S) / S / sig, 2),
                 "P(touch before expiry) %": None if pt is None else round(pt * 100, 2), "Touch: times in 10": None if pt is None else round(pt * 10, 1),
                 "P(at expiry) %": round(pe * 100, 2), "Expiry: times in 10": round(pe * 10, 1),
                 f"≥ {nin} in 10 (touch)?": ("✅" if (pt is not None and pt >= conf) else "❌")}
            rows.append(r)
            if fct == 1.0:
                sums.append(f"**{nm} {K:g}** (₹{prem:.2f}) {dirn} {'₹' + format(mv, ',.2f') if not pct else format(amt, 'g') + '%'}"
                            f"{' = ₹' + format(mv, ',.2f') if pct else ''} → touch before expiry: **{'n/a' if pt is None else n_in_10(pt)}** ({'-' if pt is None else format(pt * 100, '.1f')}%), "
                            f"at expiry: **{n_in_10(pe)}** ({pe * 100:.1f}%)")
    for sline in sums:
        st.markdown("- " + sline)
    dd = pd.DataFrame(rows)
    st.dataframe(bold_cols(dd, ["P(touch before expiry) %", "P(at expiry) %"]), hide_index=True, **STRETCH)
    st.caption("The five rows per option are 0.5×, 1×, 1.5×, 2× and 3× of your amount, so you can see how the odds fall as the move gets bigger. "
               "Touch uses today's time value (no decay), so it is optimistic for moves that take days.")
    # ---- what is achievable N in 10 times ------------------------------------------------------------------------------
    st.markdown(f"##### How big a premium move happens **{nin} in 10** times?")
    q = []
    for nm, is_call in (("CE", True), ("PE", False)):
        K, prem = ctx["strikes"][nm]
        base = op_bs(S, K, T, ivd, is_call)
        up_lvl = op_level_p(S, conf / 2.0, sig, model, drift)             # underlying touches this level on the upside in `conf` of cases
        dn_lvl = op_level_p(S, 1 - conf / 2.0, sig, model, drift)         # ... on the downside
        fav, adv = (up_lvl, dn_lvl) if is_call else (dn_lvl, up_lvl)
        p_fav = max(prem + op_bs(fav, K, T, ivd, is_call) - base, 0.05)
        p_adv = max(prem + op_bs(adv, K, T, ivd, is_call) - base, 0.05)
        hi_q = op_level_p(S, 1 - conf, sig, model, drift)                  # S_T is below this in `conf` of cases
        lo_q = op_level_p(S, conf, sig, model, drift)                      # S_T is above this in `conf` of cases
        e_hi = max(hi_q - K, 0.0) if is_call else max(K - lo_q, 0.0)
        e_lo = max(lo_q - K, 0.0) if is_call else max(K - hi_q, 0.0)
        q.append({"Option": f"{nm} {K:g}", "Premium now ₹": round(prem, 2),
                  f"Premium reaches at least ₹ ({nin} in 10, before expiry)": round(p_fav, 2), "Gain ₹": round(p_fav - prem, 2), "Gain %": round((p_fav / prem - 1) * 100, 1),
                  f"Premium falls to ₹ or lower ({nin} in 10, before expiry)": round(p_adv, 2), "Loss ₹": round(p_adv - prem, 2), "Loss %": round((p_adv / prem - 1) * 100, 1),
                  f"Premium at expiry ≤ ₹ ({nin} in 10)": round(e_hi, 2), f"Premium at expiry ≥ ₹ ({nin} in 10)": round(e_lo, 2)})
    st.dataframe(pd.DataFrame(q), hide_index=True, **STRETCH)
    st.caption(f"Read it as: in {nin} of 10 comparable situations the underlying at least touches the favourable level, so the premium is at least that much higher at some point "
               "before expiry - and likewise for the adverse side. For far-OTM options the premium usually ends at 0 at expiry (the ≥ column), which is why selling them wins "
               "most of the time but loses big in the rare other cases. Model values (constant IV, no skew) - not a forecast.")


def op_setup_finder(model, drift, basis, up, tgt_mult):
    st.markdown("---")
    st.markdown("#### 🎯 Setup finder")
    st.caption("Enter / select your own market inputs here (ticker or index, spot, India VIX, IV, expiry, CE and PE strike and premium), then scan for strikes by premium "
               "range and check how often a premium move of a given size (absolute ₹ or %) happens - for example 9 times in 10.")
    ctx = op_inputs_panel(basis, up)
    if not ctx:
        return
    st.caption(f"Using **{ctx['sym']}** · spot {ctx['spot']:,.2f} · IV {ctx['iv']:.2f}% · {ctx['days']:g} days to expiry ({basis.split(' (')[0].lower()}) · σ to expiry {ctx['sig'] * 100:.2f}%. "
               "Distribution and drift come from the settings above.")
    _op_sf_scan(ctx["spot"], ctx["stp"], ctx["atm"], ctx["sig"], ctx["iv"], ctx["days"], model, drift, tgt_mult)
    st.markdown("---")
    op_move_block(ctx, model, drift, basis)


OP_SC_IDX = {"NIFTY (index)": "^NSEI", "BANKNIFTY (index)": "^NSEBANK", "SENSEX (index)": "^BSESN", "FINNIFTY (index)": "NIFTY_FIN_SERVICE.NS"}
OP_SC_UNI = list(OP_SC_IDX) + ["Nifty 50 stocks (F&O)", "Nifty 100 stocks (F&O)", "Nifty 200 stocks (F&O)"]


def op_move_probs(S, K, prem, tp, is_call, T, ivk, sig, model, drift, rise):
    """(underlying level at which the premium reaches `tp`, P(touch before expiry), P(premium at expiry is at/beyond tp))."""
    T = max(T, 1.0 / (365.0 * 24.0))
    base = op_bs(S, K, T, ivk, is_call)
    L = op_level_for(base + (tp - prem), K, is_call, T, ivk, S)
    need_up = (is_call and rise) or ((not is_call) and not rise)
    pt = None
    if L is not None:
        pa = op_prob_above(S, L, sig, model, drift)
        pend = pa if need_up else 1 - pa
        pt = 1.0 if ((need_up and L <= S) or ((not need_up) and L >= S)) else min(1.0, 2 * pend)
    pa_e = op_prob_above(S, (K + tp) if is_call else (K - tp), sig, model, drift)
    return L, pt, (pa_e if need_up else 1 - pa_e)


def op_scan_wait():
    import time as _t
    d = 3.1 - (_t.time() - st.session_state.get("_pp_scan_t", 0.0))     # Dhan: one option-chain request per 3 seconds
    if d > 0:
        _t.sleep(d)
    st.session_state["_pp_scan_t"] = _t.time()


def op_scan_run(creds, syms, exp_date, S):
    """Fetch each underlying's chain from Dhan and evaluate the premium-move probability of the chosen strikes. -> (rows, errs, info)."""
    rows, errs, info = [], [], []
    prog = st.progress(0.0)
    now = pd.Timestamp.now(tz=IST)
    for i, sym in enumerate(syms):
        prog.progress((i + 1) / len(syms), text=f"{sym} ({i + 1}/{len(syms)}) - Dhan allows one option-chain request every 3 s")
        res = dhan_resolve_underlying(sym)
        if not res:
            errs.append(f"{sym}: Dhan has no option chain for it")
            continue
        sid, seg = res[0], res[1]
        exps, e1 = zh_expiries(creds, sid, seg)
        exps = sorted(str(e) for e in exps)
        if not exps:
            errs.append(f"{sym}: no expiries ({e1 or 'empty list'})")
            continue
        ex = next((e for e in exps if e >= str(exp_date)), None)
        if ex is None:
            errs.append(f"{sym}: no expiry on / after {exp_date}")
            continue
        op_scan_wait()
        spot, cur, err = zh_chain(creds, sid, seg, ex)
        if cur is None or not spot:
            errs.append(f"{sym}: {err or 'no spot in the chain'}")
            continue
        S_ = S["spot"] if (S["spot"] and len(syms) == 1) else float(spot)
        exp_ts = pd.Timestamp(ex).tz_localize(IST) + pd.Timedelta(hours=15, minutes=30)
        cal = max((exp_ts - now).total_seconds() / 86400.0, 0.02)
        days = cal * (252.0 / 365.0) if not S["basis"].startswith("Calendar") else cal
        ks = sorted(cur["strike"].unique())
        if not ks:
            continue
        ai = int(np.argmin(np.abs(np.asarray(ks) - S_)))
        atm = ks[ai]
        if S["one"]:
            sel = [ks[int(np.argmin(np.abs(np.asarray(ks) - S["strike"])))]]
        else:
            sel = ks[max(0, ai - S["n"]): ai + S["n"] + 1]
        iv_atm = cur[(cur["strike"] == atm) & (cur["iv"] > 0)]["iv"].mean()
        iv_d = {"atm": iv_atm, "vix": S["vix"], "own": S["iv"]}[S["ivsrc"]]
        if not (iv_d and np.isfinite(iv_d) and iv_d > 0):
            iv_d = S["iv"] if S["iv"] > 0 else 15.0
            info.append(f"{sym}: no usable IV from the chosen source - used {iv_d:g}%")
        sig = op_sigma(iv_d, days, S["basis"])
        T = days / (365.0 if S["basis"].startswith("Calendar") else 252.0)
        for r in cur[cur["strike"].isin(sel)].itertuples():
            is_call = r.side == "CE"
            if (is_call and not S["ce"]) or ((not is_call) and not S["pe"]) or not r.ltp or r.ltp < 0.05:
                continue
            prem = float(r.ltp)
            ivk = (r.iv / 100.0) if r.iv and r.iv > 0 else iv_d / 100.0
            m_ = S["amt"]
            if S["mode"] == "abs":
                mv = m_
                tp = prem + mv if S["rise"] else max(prem - mv, 0.05)
            elif S["mode"] == "pct":
                mv = prem * m_ / 100.0
                tp = prem + mv if S["rise"] else max(prem - mv, 0.05)
            else:
                tp = prem * m_ if S["rise"] else max(prem / m_, 0.05)
            L, pt, pe = op_move_probs(S_, float(r.strike), prem, tp, is_call, T, ivk, sig, S["model"], S["drift"], S["rise"])
            P = pt if S["measure"] == "touch" else pe
            rows.append({"Symbol": sym, "Type": r.side, "Strike": float(r.strike), "Expiry": ex, "Spot": round(S_, 2), "Premium (LTP) ₹": round(prem, 2),
                         "IV %": round(ivk * 100, 2), "Target premium ₹": round(tp, 2), "Move ₹": round(tp - prem, 2), "Move %": round((tp / prem - 1) * 100, 1),
                         "Target ×": round(tp / prem, 2), "Underlying level needed": None if L is None else round(L, 2),
                         "Underlying move (pts)": None if L is None else round(L - S_, 2), "σ away": None if L is None else round(abs(L - S_) / S_ / sig, 2),
                         "P(touch before expiry) %": None if pt is None else round(pt * 100, 2), "P(at expiry) %": round(pe * 100, 2),
                         "Probability %": None if P is None else round(P * 100, 2), "Times in 10": None if P is None else round(P * 10, 1),
                         "OI": r.oi, "Volume": r.vol, "Delta": r.delta})
    prog.empty()
    return rows, errs, info


def op_scan_ui(cfg, model, drift, basis):
    st.markdown("---")
    st.markdown("#### 📡 Live strike scanner (Dhan)")
    st.caption("Reads the real option chain from Dhan (live premiums, IV, OI, volume) and lists every CE / PE strike whose premium can make the move you want "
               "(absolute ₹ points, % of premium, or N× premium) with at least your minimum probability before / at the chosen expiry - no manual strike hunting. "
               "Needs your Dhan client id and access token in the sidebar (tick 'Use Dhan data').")
    creds = cfg["creds"]
    ready = bool(creds.get("client_id") and creds.get("token"))
    if not ready:
        st.warning("Dhan token missing: enter the client id and access token in the sidebar (tick 'Use Dhan data'). The scan button stays disabled until then.")
    a = st.columns([3, 2])
    sel = a[0].multiselect("Scan", OP_SC_UNI, default=["NIFTY (index)"], key="pp_sc_uni")
    custom = a[1].text_input("…plus custom ticker(s), comma separated", "", key="pp_sc_cus", placeholder="RELIANCE.NS, TCS.NS")
    cap = int(w_num("Max underlyings to scan (stock universes need 1 Dhan request per 3 s each)", "pp_sc_cap", 20, min_value=1, max_value=250))
    b = st.columns(4)
    today = pd.Timestamp.now(tz=IST).date()
    exp_def = expiry_on_or_after(today, "NIFTY", "Weekly")
    st.session_state.setdefault("pp_sc_exp", exp_def)
    exp_date = b[0].date_input("Expiry date (nearest listed expiry on / after it is used)", key="pp_sc_exp")
    minp = w_num("Min probability (%)", "pp_sc_minp", 90.0, box=b[1], min_value=1.0, max_value=100.0, step=1.0, format="%.1f")
    measure = b[2].selectbox("Probability of", ["Touching the premium target before expiry", "Premium at the target at expiry"], key="pp_sc_meas")
    rise = b[3].selectbox("Premium should", ["rise (blast)", "fall"], key="pp_sc_dir").startswith("rise")
    c = st.columns(4)
    mode = c[0].selectbox("Movement expected as", ["Absolute points (₹)", "Percent of premium (%)", "N × premium"], key="pp_sc_mode")
    mk = {"Absolute points (₹)": "abs", "Percent of premium (%)": "pct", "N × premium": "mult"}[mode]
    dflt = {"abs": 5.0, "pct": 50.0, "mult": 2.0}[mk]
    amt = w_num({"abs": "Amount (₹ points)", "pct": "Amount (%)", "mult": "N (×)"}[mk], f"pp_sc_amt_{mk}", dflt, box=c[1], min_value=0.01, step=1.0, format="%.2f")
    n = int(w_num("Strikes above AND below spot", "pp_sc_n", 10, box=c[2], min_value=1, max_value=60))
    sides = c[3].multiselect("Option type", ["CE", "PE"], default=["CE", "PE"], key="pp_sc_sides")
    d = st.columns(4)
    one = d[0].checkbox("Scan one strike only", value=False, key="pp_sc_one")
    strike = w_num("Strike price", "pp_sc_strike", 0.0, box=d[1], min_value=0.0, step=50.0, format="%.2f", disabled=not one)
    own_spot = d[2].checkbox("Use my own spot (single underlying only)", value=False, key="pp_sc_ospot")
    spot_in = w_num("Spot price", "pp_sc_spot", 0.0, box=d[3], min_value=0.0, format="%.2f", disabled=not own_spot)
    e = st.columns(3)
    ivsrc = e[0].selectbox("IV used for the underlying's move", ["ATM IV from the Dhan chain", "India VIX", "My IV %"], key="pp_sc_ivsrc")
    vix_def = (op_market("^NSEI")[1].get("last") or 14.0)
    vix = w_num("India VIX", "pp_sc_vix", round(float(vix_def), 2), box=e[1], min_value=0.0, format="%.2f", disabled=not ivsrc.startswith("India"))
    ivm = w_num("My IV %", "pp_sc_iv", round(float(vix_def), 2), box=e[2], min_value=0.0, format="%.2f", disabled=not ivsrc.startswith("My"))
    syms, notes = [], []
    for u in sel:
        if u in OP_SC_IDX:
            syms.append(OP_SC_IDX[u])
        else:
            lst, nt = scv_universe(u.split(" stocks")[0], [], True)
            syms += lst
            notes += nt
    for t_ in [x.strip() for x in custom.split(",") if x.strip()]:
        r_ = resolve_sym(t_)
        if r_:
            syms.append(r_)
    syms = list(dict.fromkeys(syms))
    total = len(syms)
    syms = syms[:cap]
    for nt in notes:
        st.caption(f"ℹ️ {nt}")
    st.caption(f"{len(syms)} of {total} underlyings will be scanned · about {len(syms) * 3.1:.0f} s (one chain request every 3 s). "
               "Probabilities use the model settings above (distribution, drift, time convention); premiums / IV are the live Dhan values.")
    if one and not strike:
        st.info("Enter the strike price (or untick 'Scan one strike only' to scan the strikes around spot).")
    go_ = st.button("🔍 Scan strikes", type="primary", key="pp_sc_go", disabled=not (ready and syms and sides and not (one and not strike)))
    if go_:
        S = dict(spot=float(spot_in) if own_spot else 0.0, basis=basis, one=bool(one), strike=float(strike), n=n, ivsrc={"ATM": "atm", "Ind": "vix", "My ": "own"}[ivsrc[:3]],
                 vix=float(vix), iv=float(ivm), ce="CE" in sides, pe="PE" in sides, mode=mk, amt=float(amt), rise=rise, model=model, drift=drift,
                 measure="touch" if measure.startswith("Touching") else "expiry")
        rows, errs, info = op_scan_run(creds, syms, exp_date, S)
        st.session_state["pp_scan"] = {"rows": rows, "errs": errs, "info": info, "minp": float(minp), "ts": datetime.now().strftime("%H:%M:%S"), "n": len(syms),
                                       "desc": f"{'rise' if rise else 'fall'} {amt:g}{' ₹' if mk == 'abs' else ' %' if mk == 'pct' else '×'}", "measure": measure}
    R = st.session_state.get("pp_scan")
    if not R:
        return
    df = pd.DataFrame(R["rows"])
    for t_ in R["errs"]:
        st.caption(f"⚠ {t_}")
    for t_ in R["info"]:
        st.caption(f"ℹ️ {t_}")
    if df.empty:
        st.info("No priced strikes came back (zero premiums, filtered type, or errors above).")
        return
    hit = df[df["Probability %"].fillna(-1) >= minp].sort_values(["Probability %", "Premium (LTP) ₹"], ascending=False)
    m = st.columns(4)
    m[0].metric("Underlyings scanned", R["n"])
    m[1].metric("Strikes evaluated", len(df))
    m[2].metric(f"Probability ≥ {minp:g}%", len(hit))
    m[3].metric("CE / PE matches", f"{int((hit['Type'] == 'CE').sum())} / {int((hit['Type'] == 'PE').sum())}")
    st.markdown(f"**Premium to {R['desc']} - {R['measure'].lower()} - at least {minp:g}%** · scanned {R['ts']} IST")
    cols = ["Symbol", "Type", "Strike", "Expiry", "Spot", "Premium (LTP) ₹", "IV %", "Target premium ₹", "Move ₹", "Move %", "Target ×", "Underlying level needed",
            "Underlying move (pts)", "σ away", "P(touch before expiry) %", "P(at expiry) %", "Probability %", "Times in 10", "OI", "Volume", "Delta"]
    if len(hit):
        st.dataframe(bold_cols(hit[cols].reset_index(drop=True), ["Probability %"]), hide_index=True, **STRETCH)
        downloads(hit[cols], "option_strike_scanner", "pp_sc_dl")
    else:
        b_ = df.sort_values("Probability %", ascending=False).iloc[0]
        st.info(f"No strike reaches {minp:g}%. Highest: {b_['Symbol']} {b_['Type']} {b_['Strike']:g} at {b_['Probability %']}%. Lower the minimum probability or the expected move.")
    with st.expander(f"All {len(df)} strikes evaluated"):
        st.dataframe(bold_cols(df[cols].sort_values("Probability %", ascending=False).reset_index(drop=True), ["Probability %"]), hide_index=True, **STRETCH)
    st.caption("Touch probability ≈ 2 × the chance the underlying finishes beyond the level the premium needs (zero drift, constant IV, today's time value) - optimistic for "
               "moves that take days. Live premiums can be illiquid or stale; a high probability for a tiny move is not a trade by itself. Not investment advice.")


def tab_optprob(cfg):
    st.subheader("🎲 Option premium probability")
    st.caption("How likely is an option to reach the premium you are aiming for? Method: India VIX (annualised) → σ for the days left → "
               "required underlying level → Z-score → probability. Everything is pre-filled (spot, VIX, expiry, a model premium) and every field is editable.")
    sym, _lab = ticker_single("pp")
    if is_pair(sym):
        st.info("Pick a single (non-ratio) ticker for option work.")
        return
    s = slug(sym)
    idx = index_name(sym) is not None
    key = lambda n: f"pp_{n}_{s}"  # noqa: E731
    cache = st.session_state.setdefault("pp_cache", {})
    if sym not in cache or R16_VIX not in cache:
        with st.spinner("Fetching spot / VIX (0.3 s throttled)…"):
            for x in dict.fromkeys([sym, R16_VIX]):
                df, ms = _yf_history(x, "1d", period="3mo")
                if df is None:
                    cache[x] = {"last": None, "prev": None, "hv": None, "msg": ms}
                    continue
                c = df["Close"].dropna()
                hv = float(np.log(c / c.shift(1)).dropna().tail(30).std() * math.sqrt(252) * 100) if len(c) > 5 else None
                cache[x] = {"last": float(c.iloc[-1]), "prev": float(c.iloc[-2]) if len(c) > 1 else float(c.iloc[-1]), "hv": hv, "msg": None}
    cs, cv = cache.get(sym, {}), cache.get(R16_VIX, {})
    a = st.columns([1.2, 1.2, 1, 1, 1])
    basis_spot = a[0].selectbox("Default spot / VIX basis", ["Last price", "Yesterday's close"], key="pp_spotbasis")
    pk = "last" if basis_spot == "Last price" else "prev"
    spot_def = cs.get(pk) or 0.0
    vix_def = cv.get(pk) or 14.0
    iv_def = vix_def if idx else (cs.get("hv") or vix_def)
    st.session_state.setdefault(key("spot"), round(spot_def, 2))
    st.session_state.setdefault("pp_vix", round(vix_def, 2))
    spot = w_num("Underlying spot", key("spot"), round(spot_def, 2), box=a[1], min_value=0.0, format="%.2f")
    vix = w_num("India VIX", "pp_vix", round(vix_def, 2), box=a[2], min_value=0.0, format="%.2f")
    st.session_state.setdefault(key("iv"), round(float(iv_def), 2))
    iv = w_num("IV % used" + (" (= India VIX)" if idx else " (default: 30d realised vol)"), key("iv"), round(float(iv_def), 2), box=a[3], min_value=0.0, format="%.2f")
    a[4].button("🔄 Reset to defaults", on_click=cb_op_reset, key="pp_reset")
    if not spot:
        st.warning(f"No spot could be fetched ({cs.get('msg')}). Enter it manually.")
        return
    if idx and abs(iv - vix) > 1e-9:
        st.caption("IV differs from India VIX - the VIX box is only the default for index IV.")
    b = st.columns(5)
    otype = b[0].selectbox("Option type", ["CE (call)", "PE (put)"], key="pp_type")
    is_call = otype.startswith("CE")
    kind = b[1].selectbox("Expiry cycle", ["Weekly", "Monthly"], key="pp_kind")
    today = pd.Timestamp.now(tz=IST).date()
    exp_def = expiry_on_or_after(today, sym, kind)
    st.session_state.setdefault(key("exp"), exp_def)
    expiry = b[2].date_input("Expiry date (holiday shifts - edit if needed)", key=key("exp"))
    basis = b[3].selectbox("Time convention", ["Calendar days (÷365, as in the guide)", "Trading days (÷252)"], key="pp_basis")
    model = b[4].selectbox("Distribution", ["Normal on % move (as in the guide)", "Lognormal (price can't go below 0)"], key="pp_model")
    cal_days = max((expiry - today).days, 0)
    trd = int(np.busday_count(today, expiry)) if expiry > today else 0
    c = st.columns(5)
    days = w_num("Days remaining (calendar days or trading days per convention)", key("days") + basis[:3], float(cal_days if basis.startswith("Calendar") else trd),
                 box=c[0], min_value=0.0, step=0.25, format="%.2f")
    drift = w_num("Expected drift to expiry (%)", "pp_drift", 0.0, box=c[1], step=0.1, format="%.2f") / 100.0
    step = STRIKE_STEP.get(index_name(sym) or "", None)
    if step is None:
        step = max(round(10 ** math.floor(math.log10(spot)) / 20, 2), 0.05) if spot >= 20 else 0.5
    stp = w_num("Strike step", key("step"), float(step), box=c[2], min_value=0.01, format="%.2f")
    sig = op_sigma(iv, days if days > 0 else 1e-6, basis)
    atm = round(spot / stp) * stp
    far = round(spot * (1 + (1 if is_call else -1) * 1.6 * sig) / stp) * stp
    st.session_state.setdefault(key("strike" + otype[:2]), float(far))
    strike = w_num("Strike", key("strike" + otype[:2]), float(far), box=c[3], min_value=0.0, step=float(stp), format="%.2f")
    T_b = (days / (365.0 if basis.startswith("Calendar") else 252.0))
    mp = op_expected_payoff(spot, strike, max(sig, 1e-9), "Lognormal", is_call, 0.0)
    prem_def = round(max(mp, 0.05), 2)
    st.session_state.setdefault(key("prem" + otype[:2]), prem_def)
    prem = w_num("Premium paid (₹) - default: model value at this IV", key("prem" + otype[:2]), prem_def, box=c[4], min_value=0.0, step=0.5, format="%.2f")
    d = st.columns(3)
    mode = d[0].selectbox("Target defined as", ["Multiple of premium", "Option value (₹)"], key="pp_tmode")
    if mode == "Multiple of premium":
        mult = w_num("Target multiple (×)", "pp_mult", 10.0, box=d[1], min_value=1.0, step=1.0)
        tgt = prem * mult
        d[2].metric("Target option value", f"₹{tgt:,.2f}")
    else:
        tgt = w_num("Target option value (₹)", key("tgt"), round(prem * 10, 2), box=d[1], min_value=0.0, step=1.0, format="%.2f")
        d[2].metric("Multiple of premium", f"{tgt / prem:,.1f}×" if prem else "-")
    sgn = 1 if is_call else -1
    lv = [("At-the-money", spot), ("Strike (ITM begins)", strike), (f"Break-even (strike {'+' if is_call else '−'} premium)", strike + sgn * prem),
          (f"Target (strike {'+' if is_call else '−'} ₹{tgt:,.2f})", strike + sgn * tgt)]
    rows = [op_row(n, spot, X, sig, model, is_call, drift) for n, X in lv]
    z_t = rows[-1]["Z (σ away)"]
    band = next(t for lim, t in OP_BANDS if abs(z_t) < lim)
    m = st.columns(5)
    m[0].metric("1σ move to expiry", f"{sig * 100:.2f}%", f"{spot * sig:,.1f} pts")
    m[1].metric("Target Z-score", f"{z_t:.2f}σ")
    m[2].metric("P(reach target at expiry)", f"{rows[-1]['P(expiry beyond) %']:.2f}%")
    m[3].metric("≈ 1 chance in", f"{rows[-1]['≈ 1 in']}" if rows[-1]["≈ 1 in"] else "-")
    m[4].metric("P(touch target before expiry)", f"{rows[-1]['P(touch before expiry) %']:.2f}%")
    st.markdown(f"**Distance band:** {band}.  \nσ = IV × √(T) = {iv:.2f}% × √({days:g}/{365 if basis.startswith('Calendar') else 252}) = **{sig * 100:.3f}%** "
                f"→ ±{spot * sig:,.1f} pts. Required {'rise' if is_call else 'fall'} of **{abs(rows[-1]['Move (pts)']):,.0f} pts** "
                f"({abs(rows[-1]['Move (%)']):.2f}%) = **{abs(z_t):.2f}σ**.")
    st.markdown(f"**Probability of profit: {rows[-1]['P(expiry beyond) %']:.2f}% to reach the target level at expiry · "
                f"{rows[-1]['P(touch before expiry) %']:.2f}% to touch it before expiry · {rows[1]['P(expiry beyond) %']:.2f}% to finish in the money "
                f"(model: lognormal / VIX-based σ)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    st.caption("“P(expiry beyond)” is the chance the underlying closes beyond the level at expiry (above for CE, below for PE). "
               "“P(touch)” ≈ 2 × that probability (reflection principle, zero drift) - the chance the underlying trades through the level at any time "
               "before expiry; the option premium usually reaches its target earlier than at expiry, so it is the better yardstick for intraday-exit plans.")
    # expected value: is the premium fair under this model?
    ev = op_expected_payoff(spot, strike, max(sig, 1e-9), model, is_call, drift)
    pt = rows[-1]["P(expiry beyond) %"] / 100
    e = st.columns(4)
    e[0].metric("Model expected expiry payoff", f"₹{ev:,.2f}")
    e[1].metric("Premium paid", f"₹{prem:,.2f}")
    e[2].metric("Expected return at expiry", f"{(ev / prem - 1) * 100:+.1f}%" if prem else "-")
    e[3].metric("Win-rate needed for target-only strategy", f"{100 / (tgt / prem):.1f}%" if tgt > prem else "-")
    st.caption("A low probability is not automatically a bad trade - what matters is probability × payoff versus the premium. "
               "“Win-rate needed” = 1 ÷ target multiple (the break-even hit-rate if every winner pays exactly the target and every loser loses the whole premium); "
               f"compare it with the {pt * 100:.1f}% model probability. Costs and slippage are ignored.")
    # ladder of strikes / outcomes
    st.markdown("#### Strike ladder")
    n = int(w_num("Strikes each side", "pp_ladder_n", 6, box=st, min_value=1))
    lad = []
    for j in range(-n, n + 1):
        K = atm + j * stp
        pr = op_expected_payoff(spot, K, max(sig, 1e-9), "Lognormal", is_call, 0.0)
        be = K + sgn * max(pr, 0.05)
        pa = op_prob_above(spot, K, sig, model, drift)
        pbe = op_prob_above(spot, be, sig, model, drift)
        pT = op_prob_above(spot, K + sgn * tgt, sig, model, drift)
        f = (lambda v: v) if is_call else (lambda v: 1 - v)
        lad.append({"Strike": round(K, 2), "Dist (σ)": round(abs(K - spot) / spot / sig, 2), "Model premium": round(pr, 2),
                    "P(finish ITM) %": round(f(pa) * 100, 2), "P(≥ break-even) %": round(f(pbe) * 100, 2),
                    f"P(value ≥ ₹{tgt:,.0f}) %": round(f(pT) * 100, 2), "Is selected": abs(K - strike) < stp / 2})
    ld = pd.DataFrame(lad)
    st.dataframe(ld.drop(columns="Is selected").style.apply(lambda r: ["font-weight:700;background:rgba(255,212,0,.15)" if ld.loc[r.name, "Is selected"] else "" for _ in r], axis=1),
                 hide_index=True, **STRETCH)
    st.markdown("#### Expiry payoff vs underlying")
    xs = np.linspace(spot * (1 - 3.2 * sig), spot * (1 + 3.2 * sig), 121)
    pay = np.maximum(sgn * (xs - strike), 0) - prem
    from plotly.subplots import make_subplots
    fg = make_subplots(specs=[[{"secondary_y": True}]])
    fg.add_trace(go.Scatter(x=xs, y=pay, name="P&L per unit at expiry", line=dict(color="#26a69a")))
    dens = np.array([float((_ncdf((x_ - spot * (1 + drift)) / (spot * sig) + 0.02) - _ncdf((x_ - spot * (1 + drift)) / (spot * sig) - 0.02))) for x_ in xs])
    fg.add_trace(go.Scatter(x=xs, y=dens / dens.max(), name="Probability density (relative)", fill="tozeroy", line=dict(color="#7e57c2", width=1), opacity=0.35),
                 secondary_y=True)
    for k_ in (-3, -2, -1, 1, 2, 3):
        fg.add_vline(x=spot * (1 + k_ * sig), line=dict(color="#888", width=1, dash="dot"), annotation_text=f"{k_:+d}σ", annotation_position="top")
    fg.add_vline(x=spot, line=dict(color="#cfd3da", width=1.4))
    fg.add_vline(x=strike + sgn * tgt, line=dict(color="#ffd400", width=1.6), annotation_text="target", annotation_position="bottom")
    fg.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", height=380, margin=dict(l=10, r=10, t=30, b=10),
                     legend=dict(orientation="h", y=1.1, x=0))
    fg.update_yaxes(showgrid=False, secondary_y=True, visible=False)
    plot(brighten(fg), f"pp_chart_{s}")
    downloads(pd.DataFrame(rows), f"option_probability_{s}", "pp_dl")
    up_ = {"sym": sym, "spot": float(spot), "vix": float(vix), "iv": float(iv), "days": float(days), "stp": float(stp), "atm": atm, "sig": sig, "expiry": expiry,
           "strikes": {otype[:2]: (float(strike), float(prem))}}
    for nm_, is_c_ in (("CE", True), ("PE", False)):          # the option type not selected above gets a 1σ strike with its model premium
        if nm_ not in up_["strikes"]:
            k_ = round(spot * (1 + (1 if is_c_ else -1) * sig) / stp) * stp
            up_["strikes"][nm_] = (float(k_), round(max(op_expected_payoff(spot, k_, max(sig, 1e-9), "Lognormal", is_c_, 0.0), 0.05), 2))
    op_setup_finder(model, drift, basis, up_, mult if mode == "Multiple of premium" else (tgt / prem if prem else 10.0))
    op_scan_ui(cfg, model, drift, basis)
    st.caption("Zero-drift, constant-volatility approximation with no transaction costs - an educational estimate, not a market forecast. "
               "VIX is implied (not guaranteed) volatility, real returns have fat tails, and the premium at a given strike also depends on skew, rates and "
               "supply / demand. Not investment advice.")


# ----------------------------------------------------------------------------
# Short-covering screener (price ↑, OI ↓, change-in-OI ↓, volume ↑)  - futures OI from Dhan
# ----------------------------------------------------------------------------
SCV_TFS = ["1m", "5m", "15m", "1h", "1d"]


def dhan_fut_series(sym, tf, days, creds):
    """Near-month futures candles with open interest -> (df[open..volume, oi], msg)."""
    try:
        name, is_idx = dhan_name(sym), ticker_class(sym) == "index"
        fut = dhan_find_derivative("FUT", name, is_idx)
        if not fut:
            return None, f"{sym}: no futures contract found in the Dhan master"
        base = BASE_TF.get(tf, tf)
        th, now = get_throttle(), datetime.now()
        common = {"securityId": fut["secid"], "exchangeSegment": fut["seg"], "instrument": "FUTIDX" if is_idx else "FUTSTK", "oi": True}
        frames = []
        if base == "1d":
            th.wait()
            r = requests.post(f"{DHAN_API}/charts/historical", json={**common, "expiryCode": 0,
                              "fromDate": (now - timedelta(days=int(days) + 5)).strftime("%Y-%m-%d"),
                              "toDate": (now + timedelta(days=1)).strftime("%Y-%m-%d")}, headers=_hdr(creds), timeout=30)
            frames.append(r.json())
        else:
            iv = {"1m": "1", "5m": "5", "15m": "15", "60m": "60"}[base]
            end, total = now, min(int(days), 80)
            while total > 0:
                chunk = min(30, total)
                th.wait()
                r = requests.post(f"{DHAN_API}/charts/intraday", json={**common, "interval": iv,
                                  "fromDate": (end - timedelta(days=chunk)).strftime("%Y-%m-%d %H:%M:%S"), "toDate": end.strftime("%Y-%m-%d %H:%M:%S")},
                                  headers=_hdr(creds), timeout=30)
                frames.append(r.json())
                end, total = end - timedelta(days=chunk), total - chunk
        dfs = []
        for js in frames:
            if isinstance(js, dict) and js.get("timestamp"):
                d = pd.DataFrame({k: js[k] for k in ("open", "high", "low", "close", "volume")})
                d["oi"] = js.get("open_interest", [np.nan] * len(d))
                d.index = pd.to_datetime(js["timestamp"], unit="s", utc=True)
                dfs.append(d)
        if not dfs:
            return None, f"{sym}: Dhan returned no futures candles ({str(frames[0])[:100]})"
        out = pd.concat(dfs).sort_index()
        out = out[~out.index.duplicated()]
        return out, None
    except Exception as e:  # noqa
        return None, f"{sym}: Dhan futures error {str(e)[:100]}"


def scv_evaluate(df, n=3, vol_x=1.2, recent=1, strict=True, min_price_pct=0.0):
    """Returns the frame with indicator columns; 'hit' = all four flags seen within the last `recent` bars.
    strict  = the four conditions must have just STARTED (previous window was the opposite)
    relaxed = the four conditions hold over the last n bars."""
    d = df.copy()
    d["doi"] = d["oi"].diff()
    d["vavg"] = d["volume"].rolling(n + 1).mean().shift(1)
    c, oi, doi, v, va = d["close"], d["oi"], d["doi"], d["volume"], d["vavg"]
    if strict:
        p = (c > c.shift(1)) & (c.shift(1) <= c.shift(1 + n)) & ((c / c.shift(1) - 1) * 100 >= min_price_pct)
        o = (oi < oi.shift(1)) & (oi.shift(1) >= oi.shift(1 + n))
        do = (doi < doi.shift(1)) & (doi < 0)
        vv = (v > va * vol_x) & (v > v.shift(1))
    else:
        p = (c > c.shift(n)) & (c > c.shift(1)) & ((c / c.shift(n) - 1) * 100 >= min_price_pct)
        o = oi < oi.shift(n)
        do = (doi < 0) & (doi.rolling(n).mean() < 0)
        vv = (v > va * vol_x)
    d["c_price"], d["c_oi"], d["c_doi"], d["c_vol"] = p, o, do, vv
    r = max(int(recent), 1)
    win = lambda s_: s_.fillna(False).astype(float).rolling(r, min_periods=1).max() > 0     # noqa: E731  (flag seen within the last `recent` bars)
    d["w_price"], d["w_oi"], d["w_doi"], d["w_vol"] = win(p), win(o), win(do), win(vv)
    d["hit"] = d["w_price"] & d["w_oi"] & d["w_doi"] & d["w_vol"]
    return d


SCV_PHASES = [("Short covering", "#ffd400"), ("Long build-up", "#2ebd85"), ("Short build-up", "#f6465d"), ("Long unwinding", "#ff9f43")]


def scv_phase(d, n):
    """Classic price / open-interest read per bar over the last n bars:
    price up + OI down = Short covering | price up + OI up = Long build-up | price down + OI up = Short build-up | price down + OI down = Long unwinding."""
    dp, do = d["close"] - d["close"].shift(n), d["oi"] - d["oi"].shift(n)
    ph = np.where(dp > 0, np.where(do < 0, "Short covering", "Long build-up"),
                  np.where(dp < 0, np.where(do > 0, "Short build-up", "Long unwinding"), ""))
    ph = np.where(dp.isna() | do.isna() | (do == 0), "", ph)
    return pd.Series(ph, index=d.index)


def scv_breaks(x, sym, tf):
    """Hide non-trading time (nights, weekends AND exchange holidays) so candles are contiguous and fill the width."""
    rb = list(rbreaks(sym, tf)) if sym else [dict(bounds=["sat", "mon"])]
    if rb and (tf is None or TF_MIN.get(tf, 0) < 10080):
        try:
            days = pd.DatetimeIndex(x).normalize().unique()
            have = set(days)
            miss = [t_.strftime("%Y-%m-%d") for t_ in pd.date_range(days.min(), days.max(), freq="D") if t_.weekday() < 5 and t_ not in have]
            if miss:
                rb.append(dict(values=miss))
        except Exception:
            pass
    return rb


def scv_figure(d, title, n, height=900, sym=None, tf=None):
    from plotly.subplots import make_subplots
    x = d.index.tz_convert(IST).tz_localize(None) if d.index.tz is not None else d.index
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.44, 0.05, 0.17, 0.16, 0.18],
                        subplot_titles=("Price", "Phase", "Open interest", "Change in OI", "Volume (average overlay)"))
    fig.add_trace(go.Candlestick(x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price", whiskerwidth=0.6,
                                 increasing=dict(line=dict(color="#2ebd85", width=1), fillcolor="#2ebd85"),
                                 decreasing=dict(line=dict(color="#f6465d", width=1), fillcolor="#f6465d")), row=1, col=1)
    ph = d["phase"] if "phase" in d else scv_phase(d, n)
    for nm, col in SCV_PHASES:
        m_ = (ph == nm).to_numpy()
        if m_.any():
            fig.add_trace(go.Bar(x=x[m_], y=np.ones(int(m_.sum())), name=nm, marker_color=col, marker_line_width=0,
                                 hovertemplate=nm + "<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["oi"], name="OI", line=dict(color="#4fc3f7", width=1.6)), row=3, col=1)
    fig.add_trace(go.Bar(x=x, y=d["doi"], name="ΔOI", marker_color=np.where(d["doi"].fillna(0) >= 0, "#26a69a", "#ef5350")), row=4, col=1)
    fig.add_trace(go.Bar(x=x, y=d["volume"], name="Volume", marker_color="rgba(160,170,190,0.55)"), row=5, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["volume"].rolling(max(n + 1, 2)).mean(), name=f"Avg volume ({n + 1})", line=dict(color="#ffd400", width=1.6)), row=5, col=1)
    hits = d[d["hit"].fillna(False)]
    if len(hits):
        xh = hits.index.tz_convert(IST).tz_localize(None) if hits.index.tz is not None else hits.index
        fig.add_trace(go.Scatter(x=xh, y=hits["low"] * 0.998, mode="markers", name="Short-covering signal",
                                 marker=dict(symbol="triangle-up", size=11, color="#ffd400")), row=1, col=1)
        fig.add_annotation(x=xh[-1], y=float(hits["low"].iloc[-1]) * 0.996, text="<b>SHORT COVERING</b>", showarrow=True, arrowcolor="#ffd400",
                           ay=34, ax=0, font=dict(size=12, color="#ffd400"), bgcolor="rgba(14,17,23,0.85)", row=1, col=1)
    now = str(ph.iloc[-1]) or "no clear phase"
    fig.update_layout(title=dict(text=f"{title}  -  now: <b>{now}</b>", x=0.01), template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                      height=height, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=70, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.05, x=0), bargap=0.05, barmode="overlay")
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", rangebreaks=scv_breaks(x, sym, tf), rangeslider_visible=False)
    fig.update_yaxes(visible=False, range=[0, 1], row=2, col=1)
    fig.update_yaxes(side="right", row=1, col=1)
    return brighten(fig)


SCV_INDEX_FILES = {          # universe label -> niftyindices.com constituent file
    "Nifty 50": "ind_nifty50list", "Nifty Next 50": "ind_niftynext50list", "Nifty 100": "ind_nifty100list",
    "Nifty 200": "ind_nifty200list", "Nifty 500": "ind_nifty500list", "Nifty Midcap 100": "ind_niftymidcap100list",
    "Nifty Smallcap 100": "ind_niftysmallcap100list",
}
SCV_INDEX_SYMS = {"^NSEI": "Nifty 50", "^NSMIDCP": "Nifty Next 50", "^CNX100": "Nifty 100", "^CNX200": "Nifty 200",
                  "^CRSLDX": "Nifty 500", "NIFTY_MIDCAP_100.NS": "Nifty Midcap 100", "^CNXSC": "Nifty Smallcap 100"}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def index_constituents(label):
    """Constituent stock symbols (Yahoo style, '.NS') of an NSE index -> (list, error message or '')."""
    fn = SCV_INDEX_FILES[label]
    errs = []
    for url in (f"https://www.niftyindices.com/IndexConstituent/{fn}.csv", f"https://nsearchives.nseindia.com/content/indices/{fn}.csv"):
        try:
            r = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            d = pd.read_csv(io.StringIO(r.text))
            col = next((c_ for c_ in d.columns if c_.strip().lower() == "symbol"), None)
            if col is None:
                raise ValueError("no Symbol column")
            out = [f"{str(s_).strip()}.NS" for s_ in d[col].dropna() if str(s_).strip()]
            if out:
                return out, ""
        except Exception as e:  # noqa
            errs.append(f"{type(e).__name__}: {e}")
    if label == "Nifty 50":
        return [f"{s_}.NS" for s_ in NIFTY50_STOCKS], "live list unavailable - using the built-in Nifty 50 list"
    return [], f"Could not download the {label} list ({'; '.join(errs)[:200]})"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fno_stock_names():
    """Underlying symbols of all stock futures in the Dhan master (the only stocks that have open interest data)."""
    try:
        m = dhan_master()
        sub = m[(m["EXCH_ID"] == "NSE") & (m["INSTRUMENT"] == "FUTSTK")]
        return sorted(sub["UNDERLYING_SYMBOL"].astype(str).str.upper().str.strip().unique().tolist()), ""
    except Exception as e:  # noqa
        return [], f"{type(e).__name__}: {e}"


def scv_universe(uni, picked, fno_only):
    """-> (symbols, notes). Broad-index tickers are expanded to their constituent stocks."""
    notes, syms = [], []
    labels = [uni] if uni in SCV_INDEX_FILES else []
    if uni == "All F&O stocks":
        names, err = fno_stock_names()
        if err or not names:
            notes.append(f"F&O list unavailable ({err or 'Dhan master empty'}) - check your network / try again.")
        return [f"{n_}.NS" for n_ in names], notes
    if uni.startswith("Ticker list"):
        for s_ in picked:
            if s_ in SCV_INDEX_SYMS and s_ != "^NSEI":
                labels.append(SCV_INDEX_SYMS[s_])
                notes.append(f"{s_} is an index without futures - expanded to its {SCV_INDEX_SYMS[s_]} stocks.")
            else:
                syms.append(s_)
    for lb in labels:
        lst, err = index_constituents(lb)
        if err:
            notes.append(f"{lb}: {err}")
        syms += lst
    syms = list(dict.fromkeys(syms))
    if fno_only and syms:
        names, err = fno_stock_names()
        if names:
            ns = set(names)
            keep = [s_ for s_ in syms if is_pair(s_) or ticker_class(s_) != "stock" or dhan_name(s_) in ns]
            if len(keep) < len(syms):
                notes.append(f"{len(syms) - len(keep)} of {len(syms)} stocks have no futures (no open interest) and were skipped.")
            syms = keep
        elif err:
            notes.append(f"F&O filter skipped ({err}).")
    return syms, notes


def scv_load(cfg, sym, tf, days):
    c = cfg["creds"]
    if not (c.get("client_id") and c.get("token")):
        return None, "Open interest needs Dhan (tick 'Use Dhan data' in the sidebar and enter the client id / token)."
    return dhan_fut_series(sym, tf, days, c)


def scv_panel(cfg, syms, tf, days, n, vol_x, recent, strict, minp, show_all, bars):
    rows, store = [], {}
    prog = st.progress(0.0)
    for i, sym in enumerate(syms):
        prog.progress((i + 1) / len(syms), text=f"{sym} ({i + 1}/{len(syms)})")
        df, msg = scv_load(cfg, sym, tf, days)
        if df is None or len(df) < n + 6 or df["oi"].isna().all():
            rows.append({"Ticker": sym, "Match": False, "Phase now": "-", "Signal": "-", "Note": msg or "not enough candles / no OI"})
            continue
        d = scv_evaluate(df, n, vol_x, recent, strict, minp)
        d["phase"] = scv_phase(d, n)
        w = d.tail(int(recent))
        hit = bool(w["hit"].any())
        l = w[w["hit"]].iloc[-1] if hit else d.iloc[-1]
        pp_ = None
        if hit:
            try:
                at_ = float(Ctx(df, tf, 3).atr(14)[-1])
                pp_ = pop_trade(df, tf, 1, float(df["close"].iloc[-1]), float(df["close"].iloc[-1]) - at_, float(df["close"].iloc[-1]) + 2 * at_)["pop"]
            except Exception:  # noqa
                pp_ = None
        rows.append({"Ticker": sym, "Match": hit, "Probability of profit %": None if pp_ is None else round(pp_, 1), "Phase now": (d["phase"].iloc[-1] or "no clear phase"),
                     "Signal": "Short covering" if hit else "-", "Price": round(float(l["close"]), 2),
                     f"Price chg % ({n} bars)": round((l["close"] / d["close"].iloc[-1 - n] - 1) * 100, 2),
                     "OI": int(l["oi"]), f"OI chg % ({n} bars)": round((l["oi"] / d["oi"].iloc[-1 - n] - 1) * 100, 2), "ΔOI": int(l["doi"]) if np.isfinite(l["doi"]) else None,
                     "Volume": int(l["volume"]), "Vol ÷ avg": round(float(l["volume"] / l["vavg"]), 2) if l["vavg"] else None,
                     "Price ↑": bool(l["w_price"]), "OI ↓": bool(l["w_oi"]), "ΔOI ↓": bool(l["w_doi"]), "Volume ↑": bool(l["w_vol"]),
                     "Signal time (IST)": fmt_ts(w[w["hit"]].index[-1])[5:16] if hit else "", "Note": ""})
        store[sym] = d
    prog.empty()
    res = pd.DataFrame(rows)
    st.session_state["scv_res"] = {"tbl": res, "store": store, "tf": tf, "days": days, "n": n, "ts": datetime.now().strftime("%H:%M:%S")}


def tab_scv(cfg):
    st.subheader("🔁 Short-covering screener")
    st.caption("Keeps only tickers where **price starts rising, open interest starts falling, change-in-OI turns (more) negative and volume starts rising** "
               "- the footprint of short covering. Open interest comes from the near-month **futures** contract via Dhan (Yahoo has no OI), so tick "
               "'Use Dhan data' in the sidebar. Indian stocks / indices only.")
    u1, u2 = st.columns([2, 2])
    uni = u1.selectbox("Universe", ["Ticker list (dropdown / custom)", "All F&O stocks"] + list(SCV_INDEX_FILES),
                       key="scv_uni", help="Nifty 50 / Next 50 / 100 / 200 / 500 etc. are downloaded from niftyindices.com (cached 24 h).")
    fno_only = u2.checkbox("Only stocks with futures (open interest exists)", value=True, key="scv_fno",
                           help="Non-F&O stocks have no OI, so they can never match - skipping them saves time.")
    picked = []
    if uni.startswith("Ticker list"):
        picked = ticker_multi("scv", default=[], custom_default="RELIANCE.NS, SBIN.NS, TATASTEEL.NS", title="Stocks / tickers")
        picked = [s_ for s_ in dict.fromkeys(picked) if not is_pair(s_)]
    syms, unotes = scv_universe(uni, picked, fno_only)
    for nt in unotes:
        st.caption(f"ℹ️ {nt}")
    st.caption(f"{len(syms)} symbols → about {len(syms) * REQUEST_DELAY:.0f}s minimum (0.3 s between requests)")
    a = st.columns(6)
    tf = w_sel("Timeframe", "scv_tf", SCV_TFS, "15m", box=a[0])
    days = w_num("Period (days of history)", "scv_days", 10, box=a[1], min_value=1)
    n = w_num("Look-back bars (n)", "scv_n", 3, box=a[2], min_value=1)
    vx = w_num("Volume > average × ", "scv_vx", 1.2, box=a[3], min_value=0.0, step=0.1)
    rec = w_num("Signal within last N bars", "scv_rec", 2, box=a[4], min_value=1)
    minp = w_num("Min price rise %", "scv_minp", 0.0, box=a[5], min_value=0.0, step=0.05)
    b = st.columns(5)
    strict = w_chk("Strict 'just started' logic", "scv_strict", True, box=b[0])
    show_all = w_chk("Plot all tickers (not only matches)", "scv_all", False, box=b[1])
    bars = w_num("Candles to plot", "scv_bars", 150, box=b[2], min_value=30, step=10)
    auto = run_toggle("auto-refresh", "scv_auto", box=b[3])
    every = w_num("Refresh every (s)", "scv_every", 60, box=b[4], min_value=10)
    show_rows = st.checkbox("Show all scanned tickers in the table (incl. non-matches and other phases)", value=False, key="scv_rows")
    st.caption("Strict: the move has just turned - e.g. price rises after the previous n bars were flat/down, OI falls after rising/flat, ΔOI turns lower and negative, "
               "volume jumps above its recent average. Relaxed: all four simply hold over the last n bars.")
    run = st.button("🔍 Scan", type="primary", key="scv_run", disabled=not syms)
    if run:
        with st.spinner("Fetching futures candles with OI (0.3 s throttled)…"):
            scv_panel(cfg, syms, tf, int(days), int(n), vx, int(rec), strict, minp, show_all, int(bars))

    def show():
        st.session_state["_grp"] = "Short covering"
        if auto and st.session_state.get("scv_res") and syms:
            scv_panel(cfg, syms, tf, int(days), int(n), vx, int(rec), strict, minp, show_all, int(bars))
        R = st.session_state.get("scv_res")
        if not R:
            return
        tbl = R["tbl"]
        hits = tbl[tbl["Match"]] if "Match" in tbl else tbl
        _now = set(hits["Ticker"]) if len(hits) else set()
        _new = _now - st.session_state.get("_scv_seen", set()) if R.get("ts") != st.session_state.get("_scv_ts") else set()
        st.session_state["_scv_seen"], st.session_state["_scv_ts"] = _now, R.get("ts")
        if _new:
            alert_push("scan", "Short covering: " + ", ".join(sorted(_new)[:8]))
        alert_flush()
        st.markdown(f"**{len(hits)} of {len(tbl)} tickers show short covering** · {R['tf']} · updated {R['ts']}")
        shown = tbl if show_rows else hits
        if len(shown):
            st.dataframe(shown, hide_index=True, **STRETCH)
        bad = tbl[tbl.get("Note", pd.Series("", index=tbl.index)).fillna("") != ""] if "Note" in tbl else tbl.iloc[0:0]
        if len(bad) and not show_rows:
            with st.expander(f"{len(bad)} tickers could not be scanned (no futures / no data)"):
                st.dataframe(bad[["Ticker", "Note"]], hide_index=True, **STRETCH)
        downloads(tbl, "short_covering_scan", "scv_dl")
        if len(hits):
            pick = st.selectbox("Apply a matched ticker to the sidebar", list(hits["Ticker"]), key="scv_pick")
            st.button("⬅ Apply to sidebar", on_click=cb_apply, args=(pick, None, None), key="scv_apply")
        plot_syms = list(R["store"]) if show_all else list(hits["Ticker"]) if len(hits) else []
        for sym in plot_syms:
            d = R["store"][sym].tail(int(bars))
            plot(scv_figure(d, f"{sym} ({R['tf']}) - futures OI", R["n"], sym=sym, tf=R["tf"]), f"scv_ch_{slug(sym)}")
        if not plot_syms and len(tbl):
            st.info("No ticker shows short covering right now." + ("" if not len(bad) else " Some tickers had data problems - see the list above / tick 'Show all scanned tickers'."))
        st.caption("Phase legend (price vs open interest over the last n bars): **Short covering** = price ↑ & OI ↓ · Long build-up = price ↑ & OI ↑ · "
                   "Short build-up = price ↓ & OI ↑ · Long unwinding = price ↓ & OI ↓.")
    st.fragment(run_every=int(every) if auto else None)(show)()


# ----------------------------------------------------------------------------
# Zero Hero (options only): cheap OTM options that start to explode - confluence scanner + paper / Dhan trading
# (not part of the optimiser, screener or backtester: it needs live option-chain snapshots)
# ----------------------------------------------------------------------------
ZH_FLAGS = {
    "iv": "IV rising", "oi": "OI build-up (vs prev. close)", "oi_n": "N-minute OI change", "vol": "Volume surge (vs band average)",
    "vol_n": "N-second volume burst", "px": "N-second premium change", "sr": "Support / resistance break or bounce",
    "atr": "ATR expansion (underlying)", "gamma": "Gamma blast",
}
ZH_DEFAULT = {"iv_pct": 1.0, "oi_pct": 5.0, "oi_n_pct": 1.0, "vol_x": 2.0, "vol_n_x": 3.0, "px_pct": 4.0, "atr_x": 1.1, "gamma_q": 0.8, "gamma_dte": 3}


def zh_parse_chain(js):
    """Dhan /optionchain response -> (spot, DataFrame[strike, side, ltp, oi, prev_oi, vol, iv, gamma, delta, secid])."""
    d = (js or {}).get("data") or {}
    rows = []
    for k, v in (d.get("oc") or {}).items():
        for side, key in (("CE", "ce"), ("PE", "pe")):
            leg = v.get(key)
            if not leg:
                continue
            g = leg.get("greeks") or {}
            rows.append({"strike": float(k), "side": side, "ltp": float(leg.get("last_price") or 0), "oi": float(leg.get("oi") or 0),
                         "prev_oi": float(leg.get("previous_oi") or 0), "vol": float(leg.get("volume") or 0),
                         "iv": float(leg.get("implied_volatility") or 0), "gamma": float(g.get("gamma") or 0), "delta": float(g.get("delta") or 0),
                         "secid": str(leg.get("security_id") or "")})
    return float(d.get("last_price") or 0), pd.DataFrame(rows)


def zh_expiries(creds, sid, seg):
    try:
        get_throttle().wait()
        r = requests.post(f"{DHAN_API}/optionchain/expirylist", json={"UnderlyingScrip": int(sid), "UnderlyingSeg": seg}, headers=_hdr(creds), timeout=15)
        return list((r.json() or {}).get("data") or []), None
    except Exception as e:  # noqa
        return [], str(e)[:120]


def zh_chain(creds, sid, seg, expiry):
    try:
        get_throttle().wait()
        r = requests.post(f"{DHAN_API}/optionchain", json={"UnderlyingScrip": int(sid), "UnderlyingSeg": seg, "Expiry": str(expiry)}, headers=_hdr(creds), timeout=15)
        js = r.json()
        spot, df = zh_parse_chain(js)
        if df.empty:
            return None, None, f"Dhan returned an empty chain: {str(js)[:140]}"
        return spot, df, None
    except Exception as e:  # noqa
        return None, None, f"Dhan chain error: {str(e)[:120]}"


def _zh_before(hist, now, secs):
    """Latest snapshot at least `secs` old (or the oldest one we have)."""
    best = None
    for t, d in hist:
        if (now - t).total_seconds() >= secs:
            best = (t, d)
    return best or (hist[0] if hist else None)


def zh_features(cur, hist, now, P, und, dte, enabled):
    """cur: current chain frame; hist: [(ts, frame)] older snapshots. und: dict(spot, atr, atr_avg, R1, S1, PDH, PDL, bounce_up, bounce_dn).
    Returns the band frame with one boolean column per confluence plus 'score' and 'n_enabled'."""
    d = cur.copy()
    key = d["strike"].round(4).astype(str) + d["side"]
    d["_k"] = key
    def prev_map(secs):
        s = _zh_before(hist, now, secs)
        if not s:
            return None, 0.0
        o = s[1].assign(_k=s[1]["strike"].round(4).astype(str) + s[1]["side"]).set_index("_k")
        return o, (now - s[0]).total_seconds()
    pv, el_n = prev_map(P["n_sec"])
    pm, el_m = prev_map(P["n_min"] * 60)
    def col(o, name):
        return d["_k"].map(o[name]).to_numpy(float) if o is not None else np.full(len(d), np.nan)
    d["px_n"] = (d["ltp"] / col(pv, "ltp") - 1) * 100
    d["vol_dn"] = d["vol"] - col(pv, "vol")
    d["iv_dm"] = d["iv"] - col(pm, "iv")
    d["oi_dm_pct"] = (d["oi"] / col(pm, "oi") - 1) * 100
    d["oi_day_pct"] = np.where(d["prev_oi"] > 0, (d["oi"] / d["prev_oi"].replace(0, np.nan) - 1) * 100, np.nan)
    avgv = d.groupby("side")["vol"].transform("mean")
    rate = d["vol"] / max((now.hour * 3600 + now.minute * 60 + now.second) - (9 * 3600 + 15 * 60), 60)       # contracts / s since open
    d["f_iv"] = d["iv_dm"] >= P["iv_pct"]
    d["f_oi"] = d["oi_day_pct"] >= P["oi_pct"]
    d["f_oi_n"] = d["oi_dm_pct"].abs() >= P["oi_n_pct"]
    d["f_vol"] = d["vol"] >= P["vol_x"] * avgv
    d["f_vol_n"] = (d["vol_dn"] > 0) & (d["vol_dn"] >= P["vol_n_x"] * rate * max(el_n, 1.0))
    d["f_px"] = d["px_n"] >= P["px_pct"]
    ce = d["side"] == "CE"
    d["f_sr"] = np.where(ce, (und["spot"] >= und["R1"]) | und["bounce_up"], (und["spot"] <= und["S1"]) | und["bounce_dn"])
    d["f_atr"] = bool(und["atr"] >= P["atr_x"] * und["atr_avg"]) if und["atr_avg"] else False
    gq = d.groupby("side")["gamma"].transform(lambda s: s.quantile(P["gamma_q"]))
    d["f_gamma"] = (d["gamma"] >= gq) & (d["gamma"] > 0) & (dte <= P["gamma_dte"]) & (d["px_n"].fillna(0) > 0)
    fl = [f"f_{k}" for k in ZH_FLAGS if k in enabled]
    d["score"] = d[fl].fillna(False).astype(int).sum(axis=1) if fl else 0
    d["n_enabled"] = len(fl)
    d["which"] = d[fl].apply(lambda r: ", ".join(ZH_FLAGS[c[2:]] for c in fl if bool(r[c])), axis=1) if fl else ""
    return d.drop(columns="_k")


def zh_underlying(cfg, sym, spot):
    out = {"spot": spot, "atr": 0.0, "atr_avg": 0.0, "R1": np.inf, "S1": -np.inf, "PDH": np.nan, "PDL": np.nan, "bounce_up": False, "bounce_dn": False}
    try:
        df, _ex, _st, _m = load_for(cfg, sym, "5m", "5d")
        if df is None:
            return out
        X = Ctx(df, "5m", 3)
        pv = _pivots_prev(X)
        a = X.atr(14)
        out.update(atr=float(a[-1]), atr_avg=float(np.nanmean(a[-60:])), R1=float(pv["R1"][-1]), S1=float(pv["S1"][-1]),
                   PDH=float(pv["PDH"][-1]), PDL=float(pv["PDL"][-1]))
        out["bounce_up"] = bool(abs(X.l[-3:].min() - out["S1"]) <= 0.25 * out["atr"] and X.c[-1] > X.c[-2])
        out["bounce_dn"] = bool(abs(X.h[-3:].max() - out["R1"]) <= 0.25 * out["atr"] and X.c[-1] < X.c[-2])
        for k in ("R1", "S1"):
            if not np.isfinite(out[k]):
                out[k] = np.inf if k == "R1" else -np.inf
    except Exception:
        pass
    return out


def zh_state():
    return st.session_state.setdefault("zh", {"hist": [], "pos": [], "trades": [], "log": [], "running": False, "last": None, "cand": None, "und": None, "msg": ""})


def cb_zh_start():
    z = zh_state()
    z.update(running=True, hist=[], msg="started")


def cb_zh_stop():
    z = zh_state()
    z["running"] = False
    z["flatten"] = True


def zh_close(z, p, px, why, now, cfg=None, orders=False, creds=None):
    pnl = (px - p["entry"]) * p["qty"]
    z["trades"].append({"Time out": now.strftime("%H:%M:%S"), "Time in": p["t_in"], "Instrument": f"{p['strike']:g} {p['side']}", "Qty": p["qty"],
                        "Entry": round(p["entry"], 2), "Exit": round(px, 2), "P&L": round(pnl, 2), "Return %": round((px / p["entry"] - 1) * 100, 2),
                        "Reason": why, "Confluences": p["why"]})
    if orders and creds and p.get("secid"):
        res = dhan_place({"creds": creds}, p["secid"], p["seg"], "SELL", p["qty"], "MARKET", "INTRADAY")
        z["log"].append({"t": now.strftime("%H:%M:%S"), "action": f"SELL {p['strike']:g} {p['side']}", "ok": res["ok"], "resp": res["resp"][:140]})


def zh_step(cfg, sym, sid, seg, expiry, P, enabled, need, ordp):
    """One poll: fetch chain, update positions, look for new entries."""
    z = zh_state()
    now = datetime.now()
    if z["last"] and (now - z["last"]).total_seconds() < 2.5:
        return
    spot, cur, err = zh_chain(cfg["creds"], sid, seg, expiry)
    z["last"] = now
    if cur is None:
        z["msg"] = err
        return
    z["msg"] = ""
    und = zh_underlying(cfg, sym, spot)
    dte = max((pd.Timestamp(expiry).date() - now.date()).days, 0)
    ltp = {(r.strike, r.side): r.ltp for r in cur.itertuples()}
    # exits (tick based: SL before target)
    for p in list(z["pos"]):
        px = ltp.get((p["strike"], p["side"]))
        if px is None:
            continue
        p["ltp"], p["peak"] = px, max(p["peak"], px)
        if ordp["trail"] and p["peak"] >= p["entry"] * (1 + ordp["trail_after"] / 100):
            p["sl"] = max(p["sl"], p["peak"] * (1 - ordp["trail_pct"] / 100))
        why = "SL" if px <= p["sl"] else ("Target" if px >= p["tg"] else ("EOD square-off" if now.strftime("%H:%M") >= ordp["eod"] else None))
        if why or z.get("flatten"):
            zh_close(z, p, px, why or "Stopped", now, cfg, ordp["dhan"], cfg["creds"])
            z["pos"].remove(p)
            alert_push("sl" if why == "SL" else "target" if why == "Target" else "level", f"Zero Hero EXIT {p['strike']:g} {p['side']} - {why or 'Stopped'} @ {px:g}")
    z["flatten"] = False
    hist = z["hist"]
    stp_ = float(np.median(np.diff(np.sort(cur["strike"].unique())))) if cur["strike"].nunique() > 1 else 1.0
    band = cur[(cur["strike"] - spot).abs() <= P["band"] * stp_]
    band = band[(band["ltp"] >= P["pmin"]) & (band["ltp"] <= P["pmax"])]
    d = zh_features(cur, hist, now, P, und, dte, enabled) if len(hist) else None
    if d is not None:
        d = d[d["strike"].isin(band["strike"].unique()) & (d["ltp"] >= P["pmin"]) & (d["ltp"] <= P["pmax"])]
        d = d[((d["side"] == "CE") & (d["strike"] >= spot)) | ((d["side"] == "PE") & (d["strike"] <= spot))] if P["otm_only"] else d
        z["cand"] = d.sort_values(["score", "ltp"], ascending=[False, True]).head(40)
        if len(z["pos"]) < P["max_pos"] and now.strftime("%H:%M") < ordp["last_entry"] and not z.get("halt"):
            good = d[d["score"] >= need].sort_values(["score", "vol_dn"], ascending=False)
            for r in good.itertuples():
                if len(z["pos"]) >= P["max_pos"]:
                    break
                if any(p["strike"] == r.strike and p["side"] == r.side for p in z["pos"]):
                    continue
                if z.get("cool", {}).get((r.strike, r.side), now - timedelta(days=1)) > now - timedelta(seconds=ordp["cool"]):
                    continue
                e = float(r.ltp)
                pos = {"strike": r.strike, "side": r.side, "entry": e, "ltp": e, "peak": e, "qty": ordp["qty"], "sl": e * (1 - ordp["sl_pct"] / 100),
                       "tg": e * ordp["tg_x"], "t_in": now.strftime("%H:%M:%S"), "why": r.which, "secid": r.secid,
                       "seg": "BSE_FNO" if index_name(sym) == "SENSEX" else "NSE_FNO"}
                z["pos"].append(pos)
                alert_push("entry", f"Zero Hero ENTRY BUY {r.strike:g} {r.side} @ {e:g}")
                z.setdefault("cool", {})[(r.strike, r.side)] = now
                if ordp["dhan"] and r.secid:
                    res = dhan_place({"creds": cfg["creds"]}, r.secid, pos["seg"], "BUY", pos["qty"], "MARKET", "INTRADAY")
                    z["log"].append({"t": now.strftime("%H:%M:%S"), "action": f"BUY {r.strike:g} {r.side}", "ok": res["ok"], "resp": res["resp"][:140]})
    hist.append((now, cur))
    cutoff = now - timedelta(seconds=max(P["n_min"] * 60, P["n_sec"]) * 2 + 60)
    z["hist"] = [(t, f) for t, f in hist if t >= cutoff]
    z["und"] = {"spot": spot, "dte": dte, **{k: und[k] for k in ("atr", "atr_avg", "R1", "S1")}}


def tab_zerohero(cfg):
    st.subheader("💥 Zero Hero (options)")
    st.caption("Looks for cheap, out-of-the-money options that are starting to explode. Each strike is scored on a set of **confluences** - IV, OI, N-minute change in OI, "
               "volume, N-second volume burst, premium change, support / resistance, ATR and gamma - and a trade is taken only when at least the number of confluences you set "
               "agree. Needs live option-chain data from **Dhan** (Yahoo has no usable Indian option chain); it polls the chain (Dhan allows ≈ 1 request / 3 s) and keeps its own "
               "short history to compute the N-second / N-minute changes. Options only - this strategy is not part of optimisation, the screener or the backtester.")
    sym, _lab = ticker_single("zh")
    res = dhan_resolve_underlying(sym) if not is_pair(sym) else None
    creds = cfg["creds"]
    if not res:
        st.warning(f"{sym}: Dhan option chains are available for NIFTY / BANKNIFTY / SENSEX / FINNIFTY and NSE F&O stocks only.")
        return
    sid, seg, _ = res
    ready = bool(creds.get("client_id") and creds.get("token"))
    if not ready:
        st.warning("Enter your Dhan client id / token in the sidebar (tick 'Use Dhan data'). Nothing will be traded in paper mode without live chain data.")
    z = zh_state()
    exps = st.session_state.setdefault("zh_exps", {})
    if ready and sym not in exps:
        exps[sym], _e = zh_expiries(creds, sid, seg)
    elist = exps.get(sym) or [str(expiry_on_or_after(pd.Timestamp.now(tz=IST).date(), sym, "Weekly"))]
    a = st.columns(5)
    expiry = w_sel("Expiry", f"zh_exp_{slug(sym)}", [str(e) for e in elist], str(elist[0]), box=a[0])
    poll = w_num("Poll every (s)", "zh_poll", 3, box=a[1], min_value=3)
    n_sec = w_num("N seconds (volume / premium burst)", "zh_nsec", 30, box=a[2], min_value=3)
    n_min = w_num("N minutes (OI change)", "zh_nmin", 1, box=a[3], min_value=1)
    band = w_num("Strikes each side of spot", "zh_band", 12, box=a[4], min_value=1)
    en_all = list(ZH_FLAGS)
    en = st.multiselect("Confluences to use", en_all, default=en_all, format_func=lambda k: ZH_FLAGS[k], key="zh_en")
    need = w_num(f"Confluences required (of {len(en)} enabled)", "zh_need", min(5, max(len(en), 1)), min_value=1, max_value=max(len(en), 1))
    with st.expander("Confluence thresholds"):
        t = st.columns(5)
        P = dict(ZH_DEFAULT)
        P["iv_pct"] = w_num("IV rise over N min (vol points)", "zh_t_iv", 1.0, box=t[0], min_value=0.0, step=0.1)
        P["oi_pct"] = w_num("OI vs prev. close ≥ %", "zh_t_oi", 5.0, box=t[1], min_value=0.0, step=0.5)
        P["oi_n_pct"] = w_num("|OI change| in N min ≥ %", "zh_t_oin", 1.0, box=t[2], min_value=0.0, step=0.1)
        P["vol_x"] = w_num("Volume ≥ × band average", "zh_t_vol", 2.0, box=t[3], min_value=0.0, step=0.1)
        P["vol_n_x"] = w_num("N-sec volume ≥ × normal rate", "zh_t_voln", 3.0, box=t[4], min_value=0.0, step=0.5)
        t2 = st.columns(5)
        P["px_pct"] = w_num("Premium rise over N sec ≥ %", "zh_t_px", 4.0, box=t2[0], min_value=0.0, step=0.5)
        P["atr_x"] = w_num("ATR(14, 5m) ≥ × its 60-bar mean", "zh_t_atr", 1.1, box=t2[1], min_value=0.0, step=0.05)
        P["gamma_q"] = w_num("Gamma percentile (0-1) ≥", "zh_t_gq", 0.8, box=t2[2], min_value=0.0, max_value=1.0, step=0.05)
        P["gamma_dte"] = w_num("Gamma blast only if days to expiry ≤", "zh_t_gd", 3, box=t2[3], min_value=0)
        P["otm_only"] = w_chk("OTM strikes only", "zh_otm", True, box=t2[4])
    with st.expander("Entry filter, risk & orders (all editable)", expanded=True):
        r = st.columns(5)
        P["pmin"] = w_num("Premium min (₹)", "zh_pmin", 2.0, box=r[0], min_value=0.0, step=0.5)
        P["pmax"] = w_num("Premium max (₹)", "zh_pmax", 40.0, box=r[1], min_value=0.0, step=1.0)
        P["max_pos"] = w_num("Max open positions", "zh_maxpos", 1, box=r[2], min_value=1)
        lot = default_qty(sym, "Index options")
        qty = w_num("Quantity (units)", f"zh_qty_{slug(sym)}", int(lot), box=r[3], min_value=1)
        cool = w_num("Cool-down per strike (s)", "zh_cool", 300, box=r[4], min_value=0)
        r2 = st.columns(5)
        sl_pct = w_num("SL % of premium", "zh_sl", 40.0, box=r2[0], min_value=1.0, max_value=100.0, step=1.0)
        tg_x = w_num("Target (× entry premium)", "zh_tg", 2.0, box=r2[1], min_value=1.01, step=0.1)
        trail = w_chk("Trail SL after profit", "zh_trail", True, box=r2[2])
        trail_after = w_num("Start trailing at +% ", "zh_tra", 30.0, box=r2[3], min_value=0.0, step=5.0)
        trail_pct = w_num("Trail distance % of peak", "zh_trp", 25.0, box=r2[4], min_value=1.0, step=1.0)
        r3 = st.columns(4)
        eod = r3[0].text_input("Square off at (HH:MM, local)", "15:15", key="zh_eod")
        last_entry = r3[1].text_input("No new entries after", "15:00", key="zh_last")
        dhan_on = w_chk("Send real BUY / SELL orders to Dhan (otherwise paper)", "zh_dhan", False, box=r3[2])
        if dhan_on:
            st.warning("Real orders will be placed with MARKET / INTRADAY product at the quantity above. Check the security ids and your risk before enabling.")
    P.update(band=int(band), n_sec=int(n_sec), n_min=int(n_min))
    ordp = {"qty": int(qty), "sl_pct": sl_pct, "tg_x": tg_x, "trail": trail, "trail_after": trail_after, "trail_pct": trail_pct, "eod": eod, "last_entry": last_entry,
            "cool": cool, "dhan": bool(dhan_on and ready)}
    c = st.columns(4)
    c[0].button("▶ Start scanning", type="primary", on_click=cb_zh_start, disabled=z["running"] or not ready or not en, key="zh_start")
    c[1].button("⏹ Stop (square off)", on_click=cb_zh_stop, disabled=not z["running"], key="zh_stop")
    if c[2].button("🧹 Clear history", key="zh_clear", disabled=z["running"]):
        z.update(trades=[], log=[], cand=None, hist=[], pos=[])

    def panel():
        if z["running"]:
            zh_step(cfg, sym, sid, seg, expiry, P, en, int(need), ordp)
        elif z.get("flatten") and z["pos"]:
            zh_step(cfg, sym, sid, seg, expiry, P, en, int(need), ordp)
        alert_flush()
        if z["msg"] and z["msg"] != "started":
            st.error(z["msg"])
        u = z.get("und")
        if u:
            m = st.columns(5)
            m[0].metric("Spot", f"{u['spot']:,.2f}")
            m[1].metric("Days to expiry", u["dte"])
            m[2].metric("ATR(14, 5m)", f"{u['atr']:.1f}")
            m[3].metric("Snapshots held", len(z["hist"]))
            m[4].metric("Open P&L", f"₹{sum((p['ltp'] - p['entry']) * p['qty'] for p in z['pos']):,.0f}")
        if z["running"] and len(z["hist"]) < 2:
            st.info("Collecting the first snapshots - the N-second / N-minute changes need a little history.")
        if z["pos"]:
            st.markdown("**Open positions**")
            st.dataframe(pd.DataFrame([{"Instrument": f"{p['strike']:g} {p['side']}", "Qty": p["qty"], "Entry": round(p["entry"], 2), "LTP": round(p["ltp"], 2),
                                        "SL": round(p["sl"], 2), "Target": round(p["tg"], 2), "P&L": round((p["ltp"] - p["entry"]) * p["qty"], 2),
                                        "Since": p["t_in"], "Why": p["why"]} for p in z["pos"]]), hide_index=True, **STRETCH)
        cd = z.get("cand")
        if cd is not None and len(cd):
            st.markdown(f"**Candidates** (score = confluences met, need ≥ {int(need)})")
            show = cd[["strike", "side", "ltp", "score", "n_enabled", "px_n", "vol_dn", "oi_dm_pct", "oi_day_pct", "iv", "gamma", "which"]].rename(columns={
                "strike": "Strike", "side": "Side", "ltp": "LTP", "score": "Score", "n_enabled": "of", "px_n": f"Δprice % ({int(n_sec)}s)", "vol_dn": f"Δvolume ({int(n_sec)}s)",
                "oi_dm_pct": f"ΔOI % ({int(n_min)}m)", "oi_day_pct": "OI vs prev %", "iv": "IV", "gamma": "Gamma", "which": "Confluences met"})
            st.dataframe(show.round(3), hide_index=True, **STRETCH)
        if z["trades"]:
            tr = pd.DataFrame(z["trades"])
            st.markdown(f"**Closed trades** - total P&L ₹{tr['P&L'].sum():,.2f}")
            st.dataframe(tr, hide_index=True, **STRETCH)
            downloads(tr, "zero_hero_trades", "zh_dl")
        if z["log"]:
            st.markdown("**Dhan order log**")
            st.dataframe(pd.DataFrame(z["log"]), hide_index=True, **STRETCH)
    st.fragment(run_every=int(poll) if z["running"] else None)(panel)()
    st.caption("Educational tool, not investment advice. Far-OTM options lose their whole premium most of the time; paper-trade first. Thresholds are starting points, not "
               "optimised values - tune them to the instrument. The chain endpoint is rate limited; data quality (OI refresh, Greeks) is whatever Dhan returns.")


# ----------------------------------------------------------------------------
# Multi-currency returns tab
# ----------------------------------------------------------------------------
FX_CCYS = ["INR", "USD", "GBP", "EUR", "CAD", "AUD", "JPY", "CHF", "SGD", "AED", "CNY", "HKD", "NZD", "KRW", "ZAR", "SEK", "NOK", "BRL", "MXN"]
FX_USD_PER = {"EUR": "EURUSD=X", "GBP": "GBPUSD=X", "AUD": "AUDUSD=X", "NZD": "NZDUSD=X"}      # quoted as USD per 1 unit
CCY_SUFFIX = {".NS": "INR", ".BO": "INR", ".L": "GBp", ".TO": "CAD", ".V": "CAD", ".CN": "CAD", ".AX": "AUD", ".NZ": "NZD", ".DE": "EUR", ".F": "EUR",
              ".PA": "EUR", ".AS": "EUR", ".MI": "EUR", ".MC": "EUR", ".BR": "EUR", ".LS": "EUR", ".HE": "EUR", ".VI": "EUR", ".IR": "EUR",
              ".T": "JPY", ".HK": "HKD", ".SI": "SGD", ".SW": "CHF", ".SS": "CNY", ".SZ": "CNY", ".KS": "KRW", ".KQ": "KRW", ".SA": "BRL",
              ".MX": "MXN", ".JO": "ZAR", ".ST": "SEK", ".OL": "NOK"}
CCY_INDEX = {"^FTSE": "GBP", "^GDAXI": "EUR", "^FCHI": "EUR", "^STOXX50E": "EUR", "^N225": "JPY", "^HSI": "HKD", "^AXJO": "AUD", "^GSPTSE": "CAD",
             "^KS11": "KRW", "^STI": "SGD", "^SSMI": "CHF", "^BVSP": "BRL", "^MXX": "MXN", "^AEX": "EUR", "^IBEX": "EUR"}
FX_PERIOD_DEFAULTS = {"1d": ["1y", "3y", "5y", "10y"], "3d": ["1y", "3y", "5y", "10y"], "1wk": ["1y", "3y", "5y", "10y"], "1mon": ["1y", "3y", "5y", "10y"],
                      "1h": ["1mo", "3mo", "6mo", "1y"], "4h": ["1mo", "3mo", "6mo", "1y"], "5m": ["5d", "30d", "60d"], "15m": ["5d", "30d", "60d"],
                      "1m": ["1d", "5d", "7d"], "3m": ["1d", "5d", "7d"]}


def native_ccy(sym):
    """Best-effort native currency of a Yahoo ticker (override it in the tab if it is wrong)."""
    u = sym.upper()
    if u in CCY_INDEX:
        return CCY_INDEX[u]
    if u in ("^NSEI", "^NSEBANK", "^BSESN", "^INDIAVIX", "NIFTY_FIN_SERVICE.NS", "^CNXIT", "^CRSLDX") or is_indian(sym):
        return "INR"
    for suf, c in CCY_SUFFIX.items():
        if u.endswith(suf):
            return c
    m = re.fullmatch(r"[A-Z]{3}([A-Z]{3})=X", u)
    if m:
        return m.group(1)
    m = re.fullmatch(r"[A-Z0-9]+-([A-Z]{3})", u)
    if m:
        return m.group(1)
    return "USD"


def fx_to_usd_sym(c):
    """(yahoo ticker, inverse?) giving USD per 1 unit of currency c."""
    if c in FX_USD_PER:
        return FX_USD_PER[c], False
    return f"USD{c}=X", True


def align_close(idx, d2, tf):
    """Close of d2 aligned (period-matched for daily+, forward-filled for intraday) onto the timestamps idx."""
    if TF_MIN[tf] >= 1440:
        k1, k2 = _period_keys(idx, tf), _period_keys(d2.index, tf)
        s2 = pd.Series(d2["close"].to_numpy(float), index=k2)
        s2 = s2[~s2.index.duplicated(keep="last")].sort_index()
        return s2.reindex(k1.union(s2.index)).ffill().reindex(k1).to_numpy(float)
    s2 = d2["close"].astype(float)
    s2 = s2[~s2.index.duplicated(keep="last")]
    return s2.reindex(idx.union(s2.index)).ffill().reindex(idx).bfill().to_numpy(float)


def fx_usd_series(cfg, c, tf, period, idx, cache):
    """USD per 1 unit of currency c, aligned on idx (None if the FX data cannot be loaded)."""
    if c == "USD":
        return np.ones(len(idx)), None
    sym, inv = fx_to_usd_sym(c)
    if (sym, tf, period) not in cache:
        cache[(sym, tf, period)] = load_for(cfg, sym, tf, period)
    d, _ex, _st, msg = cache[(sym, tf, period)]
    if d is None:
        return None, f"{sym}: {msg}"
    a = align_close(idx, d, tf)
    return (1.0 / a if inv else a), None


def convert_df(cfg, df, native, target, tf, period, cache):
    """OHLC of df (in `native`) expressed in `target`: every O/H/L/C is multiplied by that candle's FX close. Returns (df2, msg)."""
    if native == target:
        return df, None
    scale = 0.01 if native == "GBp" else 1.0
    nat = "GBP" if native == "GBp" else native
    u_n, e1 = fx_usd_series(cfg, nat, tf, period, df.index, cache)
    u_t, e2 = fx_usd_series(cfg, target, tf, period, df.index, cache)
    if u_n is None or u_t is None:
        return None, e1 or e2
    f = scale * u_n / u_t
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = df[col].to_numpy(float) * f
    out = out[np.isfinite(out["close"])]
    return out, None


def period_return(df, per, last_ts=None):
    """% return over the last `per` (calendar window ending at the last candle): last close / close at the window start."""
    if df is None or len(df) < 2:
        return None, None, None
    last = df.index[-1]
    cut = last - pd.Timedelta(days=period_days(per))
    if df.index[0] > cut + pd.Timedelta(days=max(2, period_days(per) * 0.05)):
        return None, None, None                       # data does not reach back that far
    i = int(df.index.searchsorted(cut, side="right")) - 1
    i = max(i, 0)
    a, b = float(df["close"].iloc[i]), float(df["close"].iloc[-1])
    return (b / a - 1) * 100 if a else None, a, b


def period_return_full(df, per):
    """Like period_return but also gives start/end timestamps and the absolute point change (None if the data does not reach back that far)."""
    if df is None or len(df) < 2:
        return None
    last = df.index[-1]
    cut = last - pd.Timedelta(days=period_days(per))
    if df.index[0] > cut + pd.Timedelta(days=max(2, period_days(per) * 0.05)):
        return None
    i = max(int(df.index.searchsorted(cut, side="right")) - 1, 0)
    a_, b_ = float(df["close"].iloc[i]), float(df["close"].iloc[-1])
    return {"t0": df.index[i], "t1": last, "p0": a_, "p1": b_, "pts": b_ - a_, "pct": (b_ / a_ - 1) * 100 if a_ else None}


def fx_heat(z, xs, ys, title, h=None, width_px=950):
    """Return heat-map. Text size / format adapt to the cell width so the numbers never overlap; hover always shows the exact value."""
    arr = np.array([[np.nan if v is None else v for v in r] for r in z], float)
    lim = float(np.nanmax(np.abs(arr))) if np.isfinite(arr).any() else 1.0
    lim = lim or 1.0
    nc, nr = len(xs), len(ys)
    cell = width_px / max(nc, 1)
    size = 13 if cell >= 78 else 12 if cell >= 62 else 10 if cell >= 48 else 8 if cell >= 38 else 0
    dec = 2 if lim < 1 else 1
    fmt_ = ("{:+." + str(dec) + "f}%") if cell >= 62 else "{:+.0f}" if (cell < 44 and lim >= 10) else ("{:+." + str(dec) + "f}")
    txt = [[("" if (not np.isfinite(v) or size == 0) else fmt_.format(v)) for v in r] for r in arr]
    fig = go.Figure(go.Heatmap(z=arr, x=[str(x_) for x_ in xs], y=[str(y_) for y_ in ys], xgap=2, ygap=2,
                               colorscale=[[0, "#c62828"], [0.5, "#2b2f3a"], [1, "#1b8f4c"]], zmid=0, zmin=-lim, zmax=lim, text=txt,
                               texttemplate="%{text}", textfont=dict(color="#ffffff", size=max(size, 8)), hoverongaps=False,
                               hovertemplate="%{y} · %{x}<br><b>%{z:+.2f}%</b><extra></extra>", colorbar=dict(title="%")))
    fig.update_layout(title=dict(text=title, x=0.01), template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                      height=h or int(max(300, 34 * nr + 140)), margin=dict(l=10, r=10, t=50, b=10))
    fig.update_yaxes(autorange="reversed", type="category", automargin=True)
    fig.update_xaxes(type="category", side="top", automargin=True)
    return brighten(fig)


def fx_calendar(df, tf):
    """Year × month % returns (daily+ data) or weekday × hour average candle return (intraday)."""
    c = df["close"]
    if TF_MIN[tf] >= 1440:
        loc = c.copy()
        loc.index = loc.index.tz_localize(None) if loc.index.tz is not None else loc.index
        m = loc.resample("ME").last().pct_change().dropna() * 100
        if m.empty:
            return None
        t = pd.DataFrame({"y": m.index.year, "m": m.index.month, "v": m.values}).pivot_table(index="y", columns="m", values="v", aggfunc="last")
        t = t.reindex(columns=range(1, 13))
        return t.sort_index(), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], "Monthly returns (year × month)"
    r = c.pct_change() * 100
    idx = r.index.tz_convert(IST) if r.index.tz is not None else r.index
    t = pd.DataFrame({"d": idx.dayofweek, "h": idx.hour, "v": r.values}).dropna().pivot_table(index="d", columns="h", values="v", aggfunc="mean")
    t.index = [["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i] for i in t.index]
    return t, [f"{h:02d}h" for h in t.columns], "Average candle return by weekday × hour (IST)"


def tab_currency(cfg):
    st.subheader("💱 Multi-currency returns")
    st.caption("Look at any ticker in other currencies: charts with indicators, returns per timeframe / period, OHLC tables and heat-maps. "
               "Prices are converted candle by candle with that candle's FX close (Yahoo FX pairs, period-matched like TradingView ratios), so the "
               "result is what an investor holding that currency experienced. Ratio / difference tickers are shown unconverted.")
    syms = ticker_multi("fx", default=[], custom_default=cfg["sym"])
    st.button("Use sidebar ticker", on_click=lambda s_: st.session_state.update({"fx_custom": s_}), args=(cfg["sym"],), key="fx_use_sb")
    a = st.columns([3, 1])
    ccys = a[0].multiselect("Currencies to compare with INR (INR is always included)", FX_CCYS + ["Native"], default=["USD"], key="fx_ccys")
    tf = w_sel("Timeframe", "fx_tf", TF_LIST, "1d", box=a[1])
    pers = st.multiselect("Periods (returns table / heat-map)", TF_PERIODS[tf], default=[p_ for p_ in FX_PERIOD_DEFAULTS.get(tf, TF_PERIODS[tf][:3]) if p_ in TF_PERIODS[tf]],
                          key=f"fx_pers_{tf}")
    syms = [s_ for s_ in dict.fromkeys(syms)]
    nat_over = {}
    if syms:
        with st.expander("Native currency of each ticker (auto-detected - change if wrong)"):
            cc = st.columns(min(4, len(syms)))
            for i, s_ in enumerate(syms):
                d0 = "Native" if is_pair(s_) else native_ccy(s_)
                opts = FX_CCYS + ["GBp"]
                key = f"fx_nat_{slug(s_)}"
                if is_pair(s_):
                    cc[i % len(cc)].caption(f"{s_}: pair ticker (not converted)")
                    continue
                st.session_state.setdefault(key, d0 if d0 in opts else "USD")
                nat_over[s_] = cc[i % len(cc)].selectbox(s_, opts, key=key)
    c1, c2, c3 = st.columns(3)
    k = w_num("Swing strength (bars each side)", "fx_k", 3, box=c1, min_value=1)
    show_bars = w_num("Candles to display", "fx_bars", 250, box=c2, min_value=20, step=10)
    height = w_num("Chart height (px)", "fx_h", 600, box=c3, min_value=250, step=50)
    inds = st.multiselect("Indicators (none selected = clean candles)", list(CA_IND.keys()), key="fx_inds")
    sel = {}
    if inds:
        with st.expander("Indicator settings", expanded=False):
            cols = st.columns(min(4, len(inds)))
            for i, nm in enumerate(inds):
                with cols[i % len(cols)]:
                    st.markdown(f"**{nm}**")
                    sel[nm] = ca_params(nm, CA_IND[nm][1]) if CA_IND[nm][1] else {}
    if st.button("💱 Load & convert", type="primary", key="fx_run", disabled=not (syms and pers)):
        maxper = max(pers, key=period_days)
        cache, raw, conv, errs = {}, {}, {}, []
        with st.spinner("Fetching tickers and FX pairs (0.3 s throttled)…"):
            for s_ in syms:
                df, _ex, _start, msg = load_for(cfg, s_, tf, maxper)
                if df is None:
                    errs.append(f"{s_}: {msg}")
                    continue
                raw[s_] = df
                nat = None if is_pair(s_) else nat_over.get(s_, native_ccy(s_))
                if nat is None:
                    conv[(s_, "native")] = (df, "native", "native")
                    continue
                for c_ in list(dict.fromkeys(["INR"] + list(ccys))):         # INR is always loaded as the comparison base
                    if c_ == "Native":
                        conv[(s_, c_)] = (df, "native", nat)
                        continue
                    d2, e = convert_df(cfg, df, nat, c_, tf, maxper, cache)
                    if d2 is None:
                        errs.append(f"{s_} → {c_}: {e}")
                        continue
                    conv[(s_, c_)] = (d2, nat, c_)
        st.session_state["fx_data"] = {"tf": tf, "pers": list(pers), "raw": raw, "conv": conv, "errs": errs, "ccys": list(ccys), "syms": list(raw.keys())}
    D = st.session_state.get("fx_data")
    if not D:
        return
    for e in D["errs"]:
        st.warning(e)
    if not D["conv"]:
        return
    tf_, pers_ = D["tf"], D["pers"]
    st.caption(f"Showing {tf_} · periods {', '.join(pers_)}. INR is always loaded as the base for comparison. Change tickers / currencies / timeframe and press the "
               "button again to reload; indicators and display options apply instantly.")
    fmt_d = (lambda t_: fmt_ts(t_)[:10]) if TF_MIN[tf_] >= 1440 else (lambda t_: fmt_ts(t_)[:16])
    keys = list(D["conv"].keys())

    def get_conv(s_, c_):
        return D["conv"].get((s_, c_)) or D["conv"].get((s_, "native"))
    # ---- returns table ------------------------------------------------------------------------------
    rows = []
    for (s_, c_), (d2, nat, tgt) in D["conv"].items():
        d0 = D["raw"][s_]
        for p_ in pers_:
            f2, f0 = period_return_full(d2, p_), period_return_full(d0, p_)
            lab_c = tgt if nat != "native" else "native"
            if f2 is None:
                rows.append({"Ticker": s_, "Currency": lab_c, "Period": p_})
                continue
            rows.append({"Ticker": s_, "Currency": lab_c, "Period": p_, "Start date": fmt_d(f2["t0"]), "End date": fmt_d(f2["t1"]),
                         "Start price": round(f2["p0"], 4), "End price": round(f2["p1"], 4), "Return (pts)": round(f2["pts"], 4),
                         "Return %": None if f2["pct"] is None else round(f2["pct"], 2),
                         "Return % (native ccy)": None if f0 is None or f0["pct"] is None else round(f0["pct"], 2),
                         "Currency effect %": None if (f0 is None or f0["pct"] is None or f2["pct"] is None) else round(f2["pct"] - f0["pct"], 2)})
    rt = pd.DataFrame(rows).reindex(columns=["Ticker", "Currency", "Period", "Start date", "End date", "Start price", "End price", "Return (pts)", "Return %",
                                              "Return % (native ccy)", "Currency effect %"])
    st.markdown("#### Returns by currency and period")
    st.dataframe(style_pnl(rt, ["Return (pts)", "Return %", "Return % (native ccy)", "Currency effect %"]), hide_index=True, **STRETCH)
    st.caption("Return = end close − start close (in the shown currency's points) and ÷ start close for %. Start = the candle at the beginning of the period window, "
               "End = the latest candle. 'Currency effect' = return in that currency minus the return in the ticker's own currency. Blank = the loaded data does not reach back that far.")
    downloads(rt, f"currency_returns_{tf_}", "fx_rt_dl")
    big = max(pers_, key=period_days)
    # ---- INR vs selected currency comparison plots ----------------------------------------------------
    st.markdown("#### Returns plot - INR vs selected currencies")
    win = st.selectbox("Window for the cumulative-return lines", pers_, index=pers_.index(big), key="fx_win")
    PAL = ["#ffffff", "#4fc3f7", "#ffd400", "#ff9f43", "#b388ff", "#69f0ae", "#ff6e9c", "#80cbc4"]
    for s_ in D["syms"]:
        mine = [(c_, v) for (s2, c_), v in D["conv"].items() if s2 == s_]
        mine.sort(key=lambda kv: (kv[0] != "INR", kv[0]))
        line = go.Figure()
        cut = None
        for j, (c_, (dd, nn, tt)) in enumerate(mine):
            cut = dd.index[-1] - pd.Timedelta(days=period_days(win))
            z = dd["close"][dd.index >= cut]
            if len(z) < 2:
                continue
            xx = z.index.tz_convert(IST).tz_localize(None) if z.index.tz is not None else z.index
            lab_c = "native" if nn == "native" else (c_ if c_ != "Native" else f"{tt} (own)")
            line.add_trace(go.Scatter(x=xx, y=(z / z.iloc[0] - 1) * 100, name=lab_c, mode="lines",
                                      line=dict(color=PAL[j % len(PAL)], width=3 if c_ == "INR" else 1.8)))
        line.add_hline(y=0, line=dict(color="rgba(255,255,255,0.4)", width=1, dash="dot"))
        line.update_layout(title=f"{s_} - cumulative return % over {win} ({tf_})", template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                           height=400, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.1, x=0), hovermode="x unified", yaxis_ticksuffix="%")
        if TF_MIN[tf_] < 1440:
            line.update_xaxes(rangebreaks=scv_breaks(line.data[0].x if line.data else [], s_, tf_))
        bar = go.Figure()
        for j, (c_, (dd, nn, tt)) in enumerate(mine):
            sub = rt[(rt["Ticker"] == s_) & (rt["Currency"] == (tt if nn != "native" else "native")) & rt["Return %"].notna()]
            bar.add_trace(go.Bar(x=sub["Period"], y=sub["Return %"], name=c_ if nn != "native" else "native", marker_color=PAL[j % len(PAL)],
                                 text=[f"{v:+.1f}%" for v in sub["Return %"]], textposition="outside", textfont=dict(color="#ffffff", size=11)))
        bar.update_layout(title=f"{s_} - return % by period", template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", barmode="group",
                          height=380, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.1, x=0), yaxis_ticksuffix="%")
        bar.update_xaxes(categoryorder="array", categoryarray=sorted(pers_, key=period_days))
        cL, cR = st.columns(2)
        cL.plotly_chart(brighten(line), key=f"fx_cum_{slug(s_)}", **STRETCH)
        cR.plotly_chart(brighten(bar), key=f"fx_bar_{slug(s_)}", **STRETCH)
    # ---- charts + OHLC ------------------------------------------------------------------------------
    st.markdown("#### Chart and OHLC data")
    order = [c_ for c_ in D["ccys"] if any(k_[1] == c_ for k_ in keys)] + [c_ for c_ in ["INR"] if c_ not in D["ccys"]]
    shown = list(dict.fromkeys(order + [k_[1] for k_ in keys]))
    d1, d2_, d3 = st.columns([1, 1, 1])
    disp = d1.selectbox("Currency for the chart / OHLC table", shown, index=0, key="fx_disp")
    ohlc_per = d2_.selectbox("OHLC table period", pers_, index=pers_.index(big), key="fx_ohlc_per")
    show_n = int(d3.number_input("Max OHLC rows (0 = every candle in the period)", min_value=0, value=0, step=50, key="fx_rows_all"))
    items = [s_ for s_ in D["syms"] if get_conv(s_, disp)]
    tabs = st.tabs(items) if len(items) > 1 else [st.container()]
    for tb, s_ in zip(tabs, items):
        with tb:
            d2, nat, tgt = get_conv(s_, disp)
            X = Ctx(d2, tf_, int(k))
            lab = f"{s_} in {tgt}" if nat != "native" else s_
            last, prev = float(d2["close"].iloc[-1]), float(d2["close"].iloc[-2])
            m = st.columns(4)
            m[0].metric(lab, fp(last), f"{(last / prev - 1) * 100:+.2f}%")
            m[1].metric("Native currency", nat if nat != "native" else "-")
            m[2].metric("Last candle (IST)", fmt_ts(d2.index[-1])[5:16])
            m[3].button("⬅ Apply to sidebar", on_click=cb_apply, args=(s_, tf_, D["pers"][-1]), key=f"fx_apply_{slug(s_)}")
            plot(ca_figure(d2, X, 0, sel, f"{lab} ({tf_})", s_, tf_, show_bars=int(show_bars), height=int(height)),
                 f"fx_chart_{slug(s_)}", ns="fx_", sym=s_, df=d2, tf=tf_, k=int(k))
            t = d2[["open", "high", "low", "close"]].copy()
            t["Change (pts)"] = t["close"].diff()
            t["Change %"] = t["close"].pct_change() * 100
            t["Candle (pts)"] = t["close"] - t["open"]
            t["Candle %"] = (t["close"] / t["open"] - 1) * 100
            t = t[t.index >= t.index[-1] - pd.Timedelta(days=period_days(ohlc_per))]
            n_all = len(t)
            t.index = [fmt_d(i) for i in t.index]
            t.index.name = "Time (IST)" if TF_MIN[tf_] < 1440 else "Date"
            if show_n > 0:
                t = t.tail(show_n)
            t = t.iloc[::-1].reset_index()
            t = t.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})
            fmt = {c_: "{:,.4f}" for c_ in ("Open", "High", "Low", "Close", "Change (pts)", "Candle (pts)")}
            fmt.update({c_: "{:+.2f}%" for c_ in ("Change %", "Candle %")})
            st.markdown(f"**OHLC - {lab} ({tf_}, newest first)** · {len(t):,} of {n_all:,} candles in the last {ohlc_per} "
                        f"({t.iloc[-1, 0]} → {t.iloc[0, 0]})")
            st.dataframe(style_pnl(t, ["Change (pts)", "Change %", "Candle (pts)", "Candle %"]).format(fmt, na_rep="-"), hide_index=True, height=520, **STRETCH)
            downloads(t, f"ohlc_{slug(s_)}_{tgt}_{tf_}", f"fx_ohlc_{slug(s_)}")
            cal = fx_calendar(d2, tf_)
            if cal is not None:
                tt_, xs, ttl = cal
                st.plotly_chart(fx_heat(tt_.values.tolist(), xs, [str(i) for i in tt_.index], f"{lab} - {ttl}"), key=f"fx_cal_{slug(s_)}", **STRETCH)
    # ---- heat-map of period returns -------------------------------------------------------------------
    st.markdown("#### Heat-map: return % by ticker / currency and period")
    pp = sorted(pers_, key=period_days)
    ylab = [f"{s_} ({tgt if nat != 'native' else 'native'})" for (s_, c_), (d2, nat, tgt) in D["conv"].items()]
    z = [[period_return(d2, p_)[0] for p_ in pp] for (_k, (d2, _n, _t)) in D["conv"].items()]
    st.plotly_chart(fx_heat(z, pp, ylab, f"Returns % - {tf_} data"), key="fx_heat_main", **STRETCH)
    st.caption("Educational analysis from Yahoo data; FX conversion uses the candle's FX close, so intraday results depend on the quality of Yahoo's FX feed.")


def tab_straddle(cfg):
    st.subheader("🎭 Straddle analysis")
    st.caption("How much a straddle (ATM CE + ATM PE) costs on day 1 of an expiry cycle and how that premium decays until expiry. "
               "Day 1 = the day after the previous expiry. Choose the data source below.")
    sym, _lab = ticker_single("sa")
    c1, c2, c3 = st.columns(3)
    src = c1.selectbox("Premium source", ["Model estimate (Black-Scholes, any ticker)", "Dhan actual premiums (expired options data)",
                                          "Live option chain snapshot (yfinance)"], key="sa_src")
    if src.startswith("Live"):
        mx = c2.number_input("Expiries to read", min_value=1, value=8, step=1, key="sa_maxexp")
        if st.button("▶ Read option chain", type="primary", key="sa_chain"):
            with st.spinner("Reading the option chain (0.3 s throttled)…"):
                st.session_state["sa_snap"] = (sym,) + yf_chain_snapshot(sym, int(mx))
        snap = st.session_state.get("sa_snap")
        if snap:
            s_, df, spot = snap
            if df is None:
                st.warning(spot)
            else:
                st.success(f"{s_}: spot {spot:,.2f}. Each row = the ATM straddle of one listed expiry today (a snapshot - yfinance has no option history).")
                st.dataframe(df, hide_index=True, **STRETCH)
                downloads(df, f"straddle_chain_{slug(s_)}", "sa_snapdl")
                fg = go.Figure(go.Bar(x=df["Expiry"], y=df["% of spot"], marker_color="#4fc3f7", text=df["% of spot"], textposition="outside"))
                fg.update_layout(template="plotly_dark", height=340, title="ATM straddle cost as % of spot, by expiry",
                                 margin=dict(l=10, r=10, t=40, b=10))
                plot(brighten(fg), "sa_snapfig")
        return
    kind = c2.selectbox("Expiry type", ["Weekly", "Monthly"], index=1 if not is_indian(sym) else 0, key="sa_kind")
    back = c3.number_input("Cycles back (0 = upcoming expiry)", min_value=0, value=0, step=1, key="sa_back")
    today = pd.Timestamp.now(tz=IST).date()
    start, expiry = expiry_cycle(sym, kind, int(back), today)
    o1, o2 = st.columns([1, 3])
    ov = o1.checkbox("Override dates", value=False, key="sa_ovr")
    if ov:
        d1, d2 = o2.columns(2)
        start = d1.date_input("Day 1 (start)", value=start, key="sa_d1")
        expiry = d2.date_input("Expiry date", value=expiry, key="sa_d2")
    st.info(f"Cycle: **{start}** (day 1) → **{expiry}** (expiry, 15:30 IST) · {(expiry - start).days + 1} calendar days. "
            "Expiry weekdays follow current exchange conventions (NSE Tue, BSE Sensex Thu, others Fri); holidays shift them - use *Override dates* if needed.")
    qty0 = default_qty(sym, auto_segment(sym))
    q1, q2 = st.columns(2)
    qty = q1.number_input("Quantity for P&L (lot size × lots)", min_value=1, value=int(cfg["qty"] if cfg["qty"] else qty0), step=1, key="sa_qty")
    if src.startswith("Model"):
        m1, m2, m3, m4 = st.columns(4)
        tf = m1.selectbox("Resolution", ["1d", "1h", "15m"], index=1, key="sa_tf")
        win = m2.number_input("Realised-vol window (days)", min_value=2, value=20, step=1, key="sa_win")
        mult = m3.number_input("IV = realised vol ×", min_value=0.1, value=1.0, step=0.05, key="sa_mult")
        rate = m4.number_input("Risk-free rate %", min_value=0.0, value=6.5, step=0.25, key="sa_rate") / 100
        fx = st.checkbox("Use a fixed IV instead", value=False, key="sa_fxon")
        fixed = st.number_input("Fixed IV %", min_value=1.0, value=15.0, step=0.5, key="sa_fx") if fx else 0.0
        if st.button("▶ Analyse straddle", type="primary", key="sa_run"):
            with st.spinner("Loading prices and pricing the straddle…"):
                span = (today - start).days + int(win) * 2 + 15
                dfp, _, _, msg = load_for(cfg, sym, tf, pick_period(tf, span))
                dfd, _, _, msg2 = load_for(cfg, sym, "1d", pick_period("1d", span + 40))
                if dfp is None or dfd is None:
                    st.session_state["sa_res"] = {"error": msg or msg2 or "no data"}
                else:
                    vol = hist_vol(dfd["close"], int(win))
                    spot_first = dfp[dfp.index >= pd.Timestamp(start).tz_localize(IST)]
                    if spot_first.empty and pd.Timestamp(start) <= pd.Timestamp(today):
                        st.session_state["sa_res"] = {"error": f"No {tf} candles loaded since {start}: this timeframe's history is too short for that cycle - try 1d or fewer cycles back."}
                    else:
                        K0 = None
                        if not spot_first.empty:
                            K0 = round(float(spot_first["close"].iloc[0]) / strike_step(sym, float(spot_first["close"].iloc[0]))) * strike_step(sym, float(spot_first["close"].iloc[0]))
                        stp = strike_step(sym, float(dfp["close"].iloc[-1]))
                        r = straddle_model(dfp, vol, start, expiry, rate, float(mult), float(fixed), stp, K0)
                        st.session_state["sa_res"] = ({"error": "No data inside this cycle."} if r is None else
                                                      {"d": r[0], "K0": r[1], "sym": sym, "mode": "model", "start": start, "expiry": expiry, "qty": qty,
                                                       "tf": tf, "msg": msg})
    else:
        cr = st.columns(3)
        iv_ = cr[0].selectbox("Candle interval (min)", ["60", "15", "5", "1", "25"], key="sa_dtf")
        ef = cr[1].selectbox("Expiry flag", ["WEEK", "MONTH"], index=0 if kind == "Weekly" else 1, key="sa_flag")
        ec = cr[2].number_input("Expiry code (Dhan: 1 = nearest, 2 = next, 3 = far)", min_value=1, value=1, step=1, key="sa_code")
        cred = cfg["creds"]
        if not (cred["client_id"] and cred["token"]):
            st.warning("Enter your Dhan client id and access token in the sidebar (tick *Use Dhan data*) to fetch actual option premiums.")
        if st.button("▶ Fetch actual premiums from Dhan", type="primary", key="sa_run", disabled=not (cred["client_id"] and cred["token"])):
            with st.spinner("Fetching expired-options data from Dhan (CALL + PUT, 0.3 s throttled)…"):
                end = min(expiry, today)
                d, msg = dhan_rolling(sym, cred, start, end, iv_, ef, int(ec))
                if d is None:
                    st.session_state["sa_res"] = {"error": msg}
                else:
                    d = d.copy()
                    d["Projected"] = False
                    st.session_state["sa_res"] = {"d": d, "K0": None, "sym": sym, "mode": "dhan", "start": start, "expiry": expiry, "qty": qty,
                                                  "tf": f"{iv_}m", "msg": msg}
    r = st.session_state.get("sa_res")
    if not r:
        return
    if "error" in r:
        st.error(r["error"])
        return
    d, K0 = r["d"], r["K0"]
    if r.get("msg"):
        st.caption(str(r["msg"]))
    s0, sl_ = float(d["Straddle"].iloc[0]), float(d["Straddle"].iloc[-1])
    real = d[~d["Projected"]]
    now_v = float(real["Straddle"].iloc[-1])
    spot0 = float(d["Spot"].iloc[0])
    m = st.columns(5)
    m[0].metric("Day-1 straddle", f"{s0:,.2f}", f"{s0 / spot0 * 100:.2f}% of spot")
    m[1].metric("CE / PE on day 1", f"{d['CE'].iloc[0]:,.1f} / {d['PE'].iloc[0]:,.1f}")
    if K0:
        m[2].metric("Breakevens (expiry)", f"{K0 - s0:,.0f} – {K0 + s0:,.0f}")
    else:
        k_ = float(d["Strike (rolling ATM)"].iloc[0]) if "Strike (rolling ATM)" in d else spot0
        m[2].metric("Day-1 breakevens", f"{k_ - s0:,.0f} – {k_ + s0:,.0f}")
    m[3].metric("Latest actual / modelled", f"{now_v:,.2f}", f"{(now_v / s0 - 1) * 100:+.1f}% vs day 1")
    m[4].metric("Short-straddle P&L now", f"{(s0 - now_v) * r['qty']:,.0f}")
    lab = "Black-Scholes model" if r["mode"] == "model" else "Dhan actual premiums (rolling ATM)"
    fg = straddle_fig(d, K0, f"{r['sym']} · {lab} · {r['start']} → {r['expiry']}", r["mode"] == "dhan", r["qty"])
    plot(brighten(fg), "sa_fig")
    if r["mode"] == "model":
        st.caption("⚠ Model estimate: Black-Scholes with IV = realised volatility × multiplier (real option IV, skew, events and bid-ask are not captured). "
                   "Strike is fixed at the day-1 ATM; the grey dashed line re-centres the ATM strike every candle. Dotted = projection with spot held at the last price. "
                   "For real traded premiums choose the Dhan source.")
    show = d.copy()
    show.index = [fmt_ts(i) for i in show.index]
    show.index.name = "Time (IST)"
    show = show.reset_index()
    st.dataframe(show.round(4), hide_index=True, height=360, **STRETCH)
    downloads(show.round(4), f"straddle_{slug(r['sym'])}_{r['start']}_{r['expiry']}", "sa_dl")


# ----------------------------------------------------------------------------
# Chart-pattern screener tab
# ----------------------------------------------------------------------------
PS_EXISTING = {      # screener name -> name understood by detect_patterns()
    "Cup & handle": "Cup & handle", "Ascending triangle": "Ascending triangle", "Descending triangle": "Descending triangle",
    "Symmetrical triangle": "Symmetrical (converging) triangle", "Rising wedge": "Rising wedge", "Falling wedge": "Falling wedge",
    "Parallel channel": "Parallel channel", "Trendline (uptrend / downtrend line)": "Trendlines",
    "Head & shoulders / inverse": "Head & shoulders (and inverse)", "V-shape recovery / inverted V": "V-shape / inverted V",
    "Double top / bottom": "Double top / bottom", "Flag & pole (bull / bear)": "Flag & pole (bull / bear)",
    "Rounding bottom / top": "Rounding bottom / top",
}
PS_NEW = [
    "Triangle breakout / breakdown & retest", "Trendline breakout / breakdown & retest", "Equal highs", "Equal lows",
    "Equilibrium (50% of range)", "Inside bar", "Inside bar breakout / breakdown & retest",
    "AMD (accumulation → manipulation → distribution)", "Under consolidation", "Consolidation breakout / breakdown & retest",
    "Multi-year breakout / breakdown", "Multi-month breakout / breakdown", "Multi-week breakout / breakdown",
    "Volume breakout", "Volume spike (n× average volume)",
]
PS_ALL = list(PS_EXISTING) + PS_NEW
PS_DEFAULT = dict(k=3, lookback=150, tol=0.5, recent=10, cmin=10, cmax=40, crange=3.0, years=2, months=6, weeks=10,
                  vb_n=20, vb_x=1.5, vs_x=2.0, eq_lb=60, eq_band=0.10)


def _ps_pat(name, bias, text, status, level, ago, lines=(), labels=()):
    p = _pat(name, bias, text, lines, labels=labels)
    p.update(status=status, level=level, ago=ago)
    return p


def _ps_ui_name(pn):
    q = pn.lower()
    for key, ui in (("uptrend line", "Trendline (uptrend / downtrend line)"), ("downtrend line", "Trendline (uptrend / downtrend line)"),
                    ("channel", "Parallel channel"), ("ascending triangle", "Ascending triangle"),
                    ("descending triangle", "Descending triangle"), ("symmetrical", "Symmetrical triangle"),
                    ("rising wedge", "Rising wedge"), ("falling wedge", "Falling wedge"), ("flag", "Flag & pole (bull / bear)"),
                    ("v-shape", "V-shape recovery / inverted V"), ("inverted v", "V-shape recovery / inverted V"),
                    ("rounding", "Rounding bottom / top"), ("cup", "Cup & handle"), ("double", "Double top / bottom"),
                    ("head", "Head & shoulders / inverse")):
        if key in q:
            return ui
    return None


def _rt_scan(c, ly, side, i_from, max_age):
    """Break-and-retest of a line. ly(i) = line level at bar i. side +1: resistance broken UP, -1: support broken DOWN.
    First close beyond the line after i_from is the break; the retest is the first later bar that touches the line again.
    A close back through the line afterwards = failed break (None).  -> (break bar, retest bar | None, state) or None."""
    X, a = c.X, c.a
    buf, tol = 0.15 * a, 0.35 * a
    b = None
    for i in range(max(i_from, -1) + 1, c.n):
        y = ly(i)
        if (side == 1 and X.c[i] > y + buf) or (side == -1 and X.c[i] < y - buf):
            b = i
            break
    if b is None or c.last - b > max_age:
        return None
    r = None
    for i in range(b + 1, c.n):
        y = ly(i)
        if side == 1:
            if X.c[i] < y - buf:
                return None
            if r is None and X.l[i] <= y + tol:
                r = i
        else:
            if X.c[i] > y + buf:
                return None
            if r is None and X.h[i] >= y - tol:
                r = i
    state = "retest done - holding" if (r is not None and r < c.last) else "retesting now" if r == c.last else "awaiting retest"
    return b, r, state


def _valid_line(c, pts, s, b, kind):
    i0, i1 = pts[0][0], pts[-1][0]
    y = s * np.arange(i0, i1 + 1) + b
    cl = c.X.c[i0:i1 + 1]
    return float(np.max(cl - y)) <= 0.3 * c.a if kind == "R" else float(np.max(y - cl)) <= 0.3 * c.a


def _ps_trend_br(c):
    out = []
    for piv, sign in ((c.ls, 1), (c.hs, -1)):       # sign 1: rising support line (break = down) | -1: falling resistance line (break = up)
        for cut in (0, 1, 2):
            pv = piv[:len(piv) - cut]
            if len(pv) < 2:
                break
            bl = _best_line(pv, c.tol, 3)           # a break only means something on a line with ≥ 3 touches
            if not bl:
                continue
            s_, b_, pts = bl
            span = pts[-1][0] - pts[0][0]
            if span < 5 or sign * s_ * span < 0.75 * c.a or not _valid_line(c, pts, s_, b_, "S" if sign == 1 else "R"):
                continue
            side = -sign
            res = _rt_scan(c, lambda i, s_=s_, b_=b_: s_ * i + b_, side, pts[-1][0], c.recent)
            if res:
                bk, rt, st_ = res
                lvl = s_ * c.last + b_
                nm = "Trendline breakout & retest" if side == 1 else "Trendline breakdown & retest"
                txt = (f"{'Downtrend' if side == 1 else 'Uptrend'} line through {len(pts)} swing {'highs' if side == 1 else 'lows'} "
                       f"{'broken upward' if side == 1 else 'broken downward'} {c.last - bk} candles ago - {st_}. Line now {fp(lvl)}.")
                out.append(_ps_pat(nm, "bull" if side == 1 else "bear", txt, st_, lvl, c.last - bk,
                                   [_ln(pts[0][0], s_ * pts[0][0] + b_, c.last, lvl)], [(bk, c.X.c[bk], "break")] + ([(rt, c.X.l[rt] if side == 1 else c.X.h[rt], "retest")] if rt is not None else [])))
                break
    return out


def _ps_tri_br(c):
    a = c.a
    for ch in range(3):
        for cl in range(3):
            hs, ls = c.hs[:len(c.hs) - ch], c.ls[:len(c.ls) - cl]
            if len(hs) < 2 or len(ls) < 2:
                continue
            bh, bl = _best_line(hs, c.tol), _best_line(ls, c.tol)
            if not bh or not bl:
                continue
            sh, bh_, hp = bh
            sl, bl_, lp = bl
            i0, iend = min(hp[0][0], lp[0][0]), max(hp[-1][0], lp[-1][0])
            span = iend - i0
            if span < 12:
                continue

            def hv(i, sh=sh, bh_=bh_):
                return sh * i + bh_

            def lv(i, sl=sl, bl_=bl_):
                return sl * i + bl_
            w0, w1 = hv(i0) - lv(i0), hv(iend) - lv(iend)
            if not (len(hp) + len(lp) >= 5 and w0 >= 1.5 * a and 0.05 * w0 < w1 < 0.75 * w0):
                continue
            if not (_valid_line(c, hp, sh, bh_, "R") and _valid_line(c, lp, sl, bl_, "S")):
                continue
            mh, ml = sh * span / a, sl * span / a
            if abs(mh) <= 1 and ml >= 1.5:
                kind = "Ascending triangle"
            elif abs(ml) <= 1 and mh <= -1.5:
                kind = "Descending triangle"
            elif mh <= -1 and ml >= 1:
                kind = "Symmetrical triangle"
            else:
                continue
            cands = []
            ru, rd = _rt_scan(c, hv, 1, iend, c.recent), _rt_scan(c, lv, -1, iend, c.recent)
            if ru:
                cands.append((ru[0], 1, ru, hv))
            if rd:
                cands.append((rd[0], -1, rd, lv))
            if not cands:
                continue
            bk, side, (bk, rt, st_), fn = min(cands, key=lambda t: t[0])
            lvl = fn(c.last)
            nm = f"{kind} {'breakout' if side == 1 else 'breakdown'} & retest"
            txt = (f"{kind}: {'upper' if side == 1 else 'lower'} line broken {c.last - bk} candles ago - {st_}. "
                   f"Line now {fp(lvl)}; triangle {fp(lv(iend))} – {fp(hv(iend))} at its last touch.")
            return [_ps_pat(nm, "bull" if side == 1 else "bear", txt, st_, lvl, c.last - bk,
                            [_ln(i0, hv(i0), c.last, hv(c.last)), _ln(i0, lv(i0), c.last, lv(c.last))],
                            [(bk, c.X.c[bk], "break")] + ([(rt, c.X.l[rt] if side == 1 else c.X.h[rt], "retest")] if rt is not None else []))]
    return []


def _box_end(c, e, minW, maxW, rmax):
    """Longest window (minW..maxW bars) ending at bar e whose high-low range <= rmax x ATR(e) -> (start, high, low) | None."""
    X = c.X
    atr = X.atr(14)
    a = float(atr[e]) if e < len(atr) and np.isfinite(atr[e]) and atr[e] > 0 else c.a
    best, hmax, lmin = None, -np.inf, np.inf
    for W in range(1, int(maxW) + 1):
        s = e - W + 1
        if s < 0:
            break
        hmax, lmin = max(hmax, X.h[s]), min(lmin, X.l[s])
        if hmax - lmin > rmax * a:
            break
        if W >= minW:
            best = (s, float(hmax), float(lmin))
    return best


def _ps_consol(c):
    P = c.P
    bx = _box_end(c, c.last, P["cmin"], P["cmax"], P["crange"])
    if not bx:
        return []
    s, hi, lo = bx
    W = c.last - s + 1
    pos = (c.price - lo) / (hi - lo) if hi > lo else 0.5
    txt = (f"Price has been consolidating for {W} candles in a {fp(lo)} – {fp(hi)} box ({(hi - lo) / c.a:.1f} ATR, {(hi / lo - 1) * 100:.1f}% wide); "
           f"price sits at {pos * 100:.0f}% of the box. Breakout above {fp(hi)} / breakdown below {fp(lo)} is the trigger.")
    return [_ps_pat("Under consolidation", "neutral", txt, f"In range for {W} bars", hi, 0,
                    [_ln(s, hi, c.last, hi), _ln(s, lo, c.last, lo)], [(s, hi, f"box {W} bars")])]


def _ps_consol_br(c):
    P = c.P
    for b in range(max(int(P["cmin"]) + 1, c.n - 1 - c.recent), c.n):
        bx = _box_end(c, b - 1, P["cmin"], P["cmax"], P["crange"])
        if not bx:
            continue
        s, hi, lo = bx
        for side, lvl in ((1, hi), (-1, lo)):
            if (side == 1 and c.X.c[b] > hi + 0.15 * c.a) or (side == -1 and c.X.c[b] < lo - 0.15 * c.a):
                res = _rt_scan(c, lambda i, lvl=lvl: lvl, side, b - 1, c.recent)
                if res:
                    bk, rt, st_ = res
                    nm = "Consolidation breakout & retest" if side == 1 else "Consolidation breakdown & retest"
                    txt = (f"{b - s} candle box {fp(lo)} – {fp(hi)} {'broken upward' if side == 1 else 'broken downward'} {c.last - bk} candles ago - {st_}. "
                           f"Retest level {fp(lvl)}.")
                    return [_ps_pat(nm, "bull" if side == 1 else "bear", txt, st_, lvl, c.last - bk,
                                    [_ln(s, hi, c.last, hi), _ln(s, lo, c.last, lo)],
                                    [(bk, c.X.c[bk], "break")] + ([(rt, c.X.l[rt] if side == 1 else c.X.h[rt], "retest")] if rt is not None else []))]
    return []


def _is_inside(X, i):
    return i >= 1 and X.h[i] < X.h[i - 1] and X.l[i] > X.l[i - 1]


def _mother(X, i):
    m = i - 1
    while m >= 1 and _is_inside(X, m):
        m -= 1
    return m


def _ps_inside(c):
    X = c.X
    i = c.last
    if not _is_inside(X, i):
        return []
    m = _mother(X, i)
    cnt = i - m
    txt = (f"{'Inside bar' if cnt == 1 else f'{cnt} consecutive inside bars'} within the mother candle {fp(X.l[m])} – {fp(X.h[m])}. "
           f"Close above {fp(X.h[m])} = bullish trigger, below {fp(X.l[m])} = bearish trigger.")
    return [_ps_pat("Inside bar", "neutral", txt, "Inside bar on the latest candle", float(X.h[m]), 0,
                    [_ln(m, X.h[m], c.last, X.h[m]), _ln(m, X.l[m], c.last, X.l[m])], [(m, X.h[m], "mother")])]


def _ps_inside_br(c):
    X = c.X
    for i in range(c.n - 2, max(1, c.n - 3 - c.recent), -1):
        if not _is_inside(X, i) or _is_inside(X, i - 1):
            continue
        m = _mother(X, i)
        mh, ml = float(X.h[m]), float(X.l[m])
        bk, side = None, 0
        for j in range(i + 1, c.n):
            if X.c[j] > mh + 0.1 * c.a:
                bk, side = j, 1
                break
            if X.c[j] < ml - 0.1 * c.a:
                bk, side = j, -1
                break
        if bk is None:
            continue
        lvl = mh if side == 1 else ml
        res = _rt_scan(c, lambda k_, lvl=lvl: lvl, side, bk - 1, c.recent)
        if res:
            b2, rt, st_ = res
            nm = "Inside bar breakout & retest" if side == 1 else "Inside bar breakdown & retest"
            txt = (f"Inside bar inside the mother candle {fp(ml)} – {fp(mh)}, then {'broke above' if side == 1 else 'broke below'} it {c.last - b2} candles ago - {st_}. "
                   f"Retest level {fp(lvl)}.")
            return [_ps_pat(nm, "bull" if side == 1 else "bear", txt, st_, lvl, c.last - b2,
                            [_ln(m, mh, c.last, mh), _ln(m, ml, c.last, ml)],
                            [(i, X.h[i], "IB"), (b2, X.c[b2], "break")] + ([(rt, X.l[rt] if side == 1 else X.h[rt], "retest")] if rt is not None else []))]
    return []


def _ps_equal(c, kind):
    piv, a, X = (c.hs if kind == "H" else c.ls), c.a, c.X
    tol = min(0.25 * a, 0.003 * c.price)
    found = None
    for i2 in range(len(piv) - 1, 0, -1):
        for i1 in range(i2 - 1, -1, -1):
            if piv[i2][0] - piv[i1][0] >= 5 and abs(piv[i2][1] - piv[i1][1]) <= tol:
                found = (i1, i2)
                break
        if found:
            break
    if not found:
        return []
    i1, i2 = found
    lvl0 = (piv[i1][1] + piv[i2][1]) / 2
    cl = [p_ for p_ in piv if abs(p_[1] - lvl0) <= tol]
    lvl = float(np.mean([p_[1] for p_ in cl]))
    last_i = cl[-1][0]
    if abs(c.price - lvl) > 4 * a:
        return []
    sweep = None
    for j in range(last_i + 1, c.n):
        if kind == "H" and X.h[j] > lvl + 0.1 * a and X.c[j] < lvl:
            sweep = j
        if kind == "L" and X.l[j] < lvl - 0.1 * a and X.c[j] > lvl:
            sweep = j
    nm = "Equal highs" if kind == "H" else "Equal lows"
    broke = (c.price > lvl + 0.2 * a) if kind == "H" else (c.price < lvl - 0.2 * a)
    if sweep is not None and c.last - sweep <= c.recent:
        st_, bias, ago = ("Liquidity sweep: wick above, closed back below" if kind == "H" else "Liquidity sweep: wick below, closed back above"), \
                         ("bear" if kind == "H" else "bull"), c.last - sweep
    elif broke:
        st_, bias, ago = ("Broken: closed above" if kind == "H" else "Broken: closed below"), ("bull" if kind == "H" else "bear"), None
    else:
        st_, bias, ago = f"Intact - {abs(c.price - lvl) / a:.1f} ATR {'below' if kind == 'H' else 'above'}", "neutral", None
    txt = (f"{len(cl)} swing {'highs' if kind == 'H' else 'lows'} at ≈ {fp(lvl)} (within {tol / c.price * 100:.2f}%). "
           f"Resting {'buy' if kind == 'H' else 'sell'}-side liquidity sits {'above' if kind == 'H' else 'below'} - {st_}.")
    return [_ps_pat(nm, bias, txt, st_, lvl, ago, [_ln(cl[0][0], lvl, c.last, lvl, dash="dash")],
                    [(p_[0], p_[1], "=") for p_ in cl])]


def _ps_equil(c):
    P, X = c.P, c.X
    w0 = max(0, c.n - int(P["eq_lb"]))
    hi, lo = float(X.h[w0:].max()), float(X.l[w0:].min())
    rng = hi - lo
    if rng < 4 * c.a:
        return []
    eq = (hi + lo) / 2
    if abs(c.price - eq) > P["eq_band"] * rng:
        return []
    zone = "premium (just above 50%)" if c.price >= eq else "discount (just below 50%)"
    txt = (f"Dealing range {fp(lo)} – {fp(hi)} over the last {c.n - w0} candles; equilibrium (50%) = {fp(eq)}. Price {fp(c.price)} is at equilibrium, "
           f"{zone}. Above 50% = premium (sell zone), below = discount (buy zone); a reaction here decides the next leg.")
    return [_ps_pat("Equilibrium (50% of range)", "neutral", txt, "At 50% of range", eq, 0,
                    [_ln(w0, hi, c.last, hi), _ln(w0, lo, c.last, lo), _ln(w0, eq, c.last, eq, dash="dash")], [(c.last, eq, "EQ 50%")])]


def _ps_amd(c):
    P, X = c.P, c.X
    for m in range(c.n - 1, max(10, c.n - 2 - c.recent), -1):
        bx = _box_end(c, m - 1, 8, P["cmax"], P["crange"])
        if not bx:
            continue
        s, hi, lo = bx
        atr = X.atr(14)
        am = float(atr[m - 1]) if np.isfinite(atr[m - 1]) and atr[m - 1] > 0 else c.a
        down = X.l[m] < lo - 0.25 * am and X.c[m] > lo
        up = X.h[m] > hi + 0.25 * am and X.c[m] < hi
        if down == up:
            continue
        bull = down
        ext = float(X.l[m] if bull else X.h[m])
        after = X.c[m + 1:]
        if len(after) and ((bull and after.min() < ext) or ((not bull) and after.max() > ext)):
            continue
        mid, cl = (hi + lo) / 2, c.price
        if (bull and cl > hi + 0.15 * c.a) or ((not bull) and cl < lo - 0.15 * c.a):
            st_ = "Distribution: expansion " + ("above" if bull else "below") + " the range"
        elif (bull and cl >= mid) or ((not bull) and cl <= mid):
            st_ = "Distribution starting (past range mid)"
        else:
            st_ = "Manipulation done - awaiting distribution"
        txt = (f"Accumulation: {m - s}-candle range {fp(lo)} – {fp(hi)}. Manipulation: {c.last - m} candles ago price swept {'below' if bull else 'above'} the range "
               f"to {fp(ext)} and closed back inside (stop-run). {st_}.")
        return [_ps_pat("AMD (accumulation → manipulation → distribution)", "bull" if bull else "bear", txt, st_, hi if bull else lo, c.last - m,
                        [_ln(s, hi, c.last, hi), _ln(s, lo, c.last, lo)],
                        [(s + (m - s) // 2, mid, "A"), (m, ext, "M"), (c.last, cl, "D")])]
    return []


def _ps_multi(c, label, days, up_name):
    X = c.X
    tt = np.asarray((X.t - X.t[0]) / pd.Timedelta(seconds=1), float)        # seconds since the first candle (unit-safe)
    span = float(days) * 86400.0
    for b in range(max(5, c.n - 1 - c.recent), c.n):
        t0 = tt[b] - span
        if tt[0] > t0 + 0.06 * span:
            c.notes.append(f"{label}: needs {days / 365:.1f}y+ of history (only {(tt[b] - tt[0]) / 86400 / 365:.1f}y loaded)")
            return []
        s = int(np.searchsorted(tt, t0, side="left"))
        if b - s < 5:
            continue
        hi, lo = float(X.h[s:b].max()), float(X.l[s:b].min())
        for side, lvl in ((1, hi), (-1, lo)):
            fresh = (X.c[b - 1] <= lvl) if side == 1 else (X.c[b - 1] >= lvl)
            if fresh and ((side == 1 and X.c[b] > lvl) or (side == -1 and X.c[b] < lvl)):
                if (side == 1 and c.price < lvl - 0.2 * c.a) or (side == -1 and c.price > lvl + 0.2 * c.a):
                    continue        # failed: back through the level
                nm = up_name.replace("breakout / breakdown", "breakout" if side == 1 else "breakdown")
                txt = (f"Closed {'above the highest high' if side == 1 else 'below the lowest low'} of the previous {label} ({fp(lvl)}) "
                       f"{c.last - b} candles ago; price now {fp(c.price)} ({(c.price / lvl - 1) * 100:+.1f}% from the level).")
                return [_ps_pat(nm, "bull" if side == 1 else "bear", txt, f"{'Breakout' if side == 1 else 'Breakdown'} {c.last - b} bars ago", lvl, c.last - b,
                                [_ln(s, lvl, c.last, lvl, dash="dash")], [(b, X.c[b], "break")])]
    return []


def _ps_volume(c):
    X, P = c.X, c.P
    if not np.nansum(X.v) > 0:
        c.notes.append("no volume data (volume patterns skipped)")
        return []
    N = int(P["vb_n"])
    out = []
    if "Volume breakout" in c.sel:
        for b in range(c.n - 1, max(N, c.n - 1 - c.recent) - 1, -1):
            hi, lo, va = float(X.h[b - N:b].max()), float(X.l[b - N:b].min()), float(X.v[b - N:b].mean())
            if va <= 0:
                continue
            for side, lvl in ((1, hi), (-1, lo)):
                if ((side == 1 and X.c[b] > lvl) or (side == -1 and X.c[b] < lvl)) and X.v[b] >= P["vb_x"] * va:
                    txt = (f"Closed {'above the ' + str(N) + '-bar high' if side == 1 else 'below the ' + str(N) + '-bar low'} {fp(lvl)} on {X.v[b] / va:.1f}× average volume, "
                           f"{c.last - b} candles ago; price now {fp(c.price)}.")
                    out.append(_ps_pat("Volume breakout" if side == 1 else "Volume breakdown", "bull" if side == 1 else "bear", txt,
                                       f"{X.v[b] / va:.1f}× volume, {c.last - b} bars ago", lvl, c.last - b, [_ln(b - N, lvl, c.last, lvl, dash="dash")], [(b, X.c[b], f"{X.v[b] / va:.1f}×")]))
                    break
            if out:
                break
    if "Volume spike (n× average volume)" in c.sel:
        for b in range(c.n - 1, max(N, c.n - 1 - c.recent) - 1, -1):
            va = float(X.v[b - N:b].mean())
            if va > 0 and X.v[b] >= P["vs_x"] * va:
                bull = X.c[b] >= X.o[b]
                txt = f"Volume {X.v[b] / va:.1f}× the {N}-bar average on a {'green' if bull else 'red'} candle {c.last - b} candles ago."
                out.append(_ps_pat("Volume spike (n× average)", "bull" if bull else "bear", txt, f"{X.v[b] / va:.1f}× volume, {c.last - b} bars ago",
                                   None, c.last - b, [], [(b, X.h[b], f"{X.v[b] / va:.1f}×")]))
                break
    return out


def ps_scan(X, sel, P, notes=None):
    """All selected patterns for one instrument (current market state) -> list of pattern dicts."""
    sel = list(sel)
    out = []
    ex = {PS_EXISTING[s_] for s_ in sel if s_ in PS_EXISTING}
    if ex and X.n >= 30:
        for p in detect_patterns(X, int(P["k"]), int(P["lookback"]), float(P["tol"]), ex, False):
            ui = _ps_ui_name(p["name"])
            if ui in sel:
                tx = p["text"]
                trig = any(w_ in tx for w_ in ("**broken**", "**Neckline broken**", "price is above the rim", "breakout above", "breakdown below"))
                p.update(status="Triggered" if trig else "Forming", level=None, ago=None, ui=ui)
                out.append(p)
    if X.n >= 30:
        c = _PC(X, int(P["k"]), int(P["lookback"]), float(P["tol"]), True)
        c.recent, c.P, c.notes, c.sel = int(P["recent"]), P, [], set(sel)
        jobs = [("Triangle breakout / breakdown & retest", lambda: _ps_tri_br(c)),
                ("Trendline breakout / breakdown & retest", lambda: _ps_trend_br(c)),
                ("Equal highs", lambda: _ps_equal(c, "H")), ("Equal lows", lambda: _ps_equal(c, "L")),
                ("Equilibrium (50% of range)", lambda: _ps_equil(c)), ("Inside bar", lambda: _ps_inside(c)),
                ("Inside bar breakout / breakdown & retest", lambda: _ps_inside_br(c)),
                ("AMD (accumulation → manipulation → distribution)", lambda: _ps_amd(c)),
                ("Under consolidation", lambda: _ps_consol(c)),
                ("Consolidation breakout / breakdown & retest", lambda: _ps_consol_br(c)),
                ("Multi-year breakout / breakdown", lambda: _ps_multi(c, f"{P['years']}-year", P["years"] * 365, "Multi-year breakout / breakdown")),
                ("Multi-month breakout / breakdown", lambda: _ps_multi(c, f"{P['months']}-month", P["months"] * 30.4, "Multi-month breakout / breakdown")),
                ("Multi-week breakout / breakdown", lambda: _ps_multi(c, f"{P['weeks']}-week", P["weeks"] * 7, "Multi-week breakout / breakdown"))]
        for nm, fn in jobs:
            if nm in sel:
                try:
                    for p in fn():
                        p["ui"] = nm
                        out.append(p)
                except Exception as e:  # noqa
                    c.notes.append(f"{nm}: {type(e).__name__}")
        if {"Volume breakout", "Volume spike (n× average volume)"} & set(sel):
            try:
                for p in _ps_volume(c):
                    p["ui"] = "Volume breakout" if p["name"].startswith("Volume break") else "Volume spike (n× average volume)"
                    out.append(p)
            except Exception as e:  # noqa
                c.notes.append(f"volume: {type(e).__name__}")
        if notes is not None:
            notes += list(dict.fromkeys(c.notes))
    return out


def ps_rows(sym, df, tf, pats):
    rows = []
    last = float(df["close"].iloc[-1])
    _pc = {}
    try:
        _atr = float(X.atr(14)[-1])
    except Exception:  # noqa
        _atr = 0.0
    for p in pats:
        lvl, ago = p.get("level"), p.get("ago")
        sd_ = {"bull": 1, "bear": -1}.get(p["bias"], 0)
        if sd_ and _atr > 0 and sd_ not in _pc:
            _pc[sd_] = pop_trade(df, tf, sd_, last, last - sd_ * _atr, last + sd_ * 2 * _atr)
        when = ""
        if ago is not None:
            ts = fmt_ts(df.index[len(df) - 1 - int(ago)])
            when = ts[:10] if TF_MIN.get(tf, 0) >= 1440 else ts[5:16]
        rows.append({"Ticker": sym, "Pattern": p["name"], "Bias": {"bull": "Bullish", "bear": "Bearish"}.get(p["bias"], "Neutral"),
                     "Status": p.get("status", ""), "Key level": round(float(lvl), 2) if lvl is not None else None, "Close": round(last, 2),
                     "Close vs level %": round((last / lvl - 1) * 100, 2) if lvl else None,
                     "Bars ago": int(ago) if ago is not None else None, "Event date (IST)": when,
                     "Probability of profit %": (None if sd_ not in _pc or _pc[sd_]["pop"] is None else round(_pc[sd_]["pop"], 1)),
                     "Details": p["text"].replace("**", ""), "_p": p})
    return rows


def ps_scan_all(cfg, syms, tf, per, sel, P):
    rows, data, errs, notes = [], {}, [], []
    prog = st.progress(0.0)
    for i, sym in enumerate(syms):
        prog.progress((i + 1) / len(syms), text=f"{sym} ({i + 1}/{len(syms)})")
        try:
            df, _, _, msg = load_for(cfg, sym, tf, per)
        except Exception as e:  # noqa
            df, msg = None, f"{type(e).__name__}: {e}"
        if df is None:
            errs.append(f"{sym}: {msg}")
            continue
        nt = []
        try:
            X = Ctx(df, tf, int(P["k"]))
            pats = ps_scan(X, sel, P, nt)
        except Exception as e:  # noqa
            errs.append(f"{sym}: {type(e).__name__}: {e}")
            continue
        data[sym] = df
        notes += [f"{sym}: {t_}" for t_ in nt]
        rows += ps_rows(sym, df, tf, pats)
    prog.empty()
    return rows, data, errs, notes


# ----------------------------------------------------------------------------
# Ratio-chart pattern / breakout screener tab
# ----------------------------------------------------------------------------
RS_SR = "Support / resistance breakout / breakdown & retest"
RS_ALL = PS_ALL + [RS_SR]
RS_DEFAULT_SEL = [s_ for s_ in RS_ALL if s_ not in ("Equilibrium (50% of range)", "Inside bar", "Equal highs", "Equal lows", "Under consolidation",
                                                    "Volume spike (n× average volume)", "Volume breakout", "Rounding bottom / top", "V-shape recovery / inverted V")]


def _ps_sr_br(c):
    """Swing high / low (horizontal support & resistance) broken within the window, with retest state."""
    out = []
    for piv, side in ((c.hs, 1), (c.ls, -1)):
        for i, v in reversed(piv[-8:]):
            res = _rt_scan(c, lambda j, v=v: v, side, i, c.recent)
            if res:
                bk, rt, st_ = res
                nm = "Support / resistance breakout & retest" if side == 1 else "Support / resistance breakdown & retest"
                txt = (f"{'Resistance' if side == 1 else 'Support'} at {fp(v)} (swing {'high' if side == 1 else 'low'}, {c.last - i} candles old) "
                       f"{'broken upward' if side == 1 else 'broken downward'} {c.last - bk} candles ago - {st_}.")
                out.append(_ps_pat(nm, "bull" if side == 1 else "bear", txt, st_, v, c.last - bk, [_ln(i, v, c.last, v)],
                                   [(bk, c.X.c[bk], "break")] + ([(rt, c.X.l[rt] if side == 1 else c.X.h[rt], "retest")] if rt is not None else [])))
                break
    return out


def rs_label(num, den):
    return f"{num}/{den}" if not (is_pair(num) or is_pair(den)) else f"({num}) ÷ ({den})"


def rs_detect(df, tf, sel, P, win, forming):
    """Patterns / breakouts formed within the last `win` candles of a (ratio) series -> list of pattern dicts."""
    X = Ctx(df, tf, int(P["k"]))
    P = dict(P, recent=int(win))
    sel_ps = [s_ for s_ in sel if s_ != RS_SR]
    pats = ps_scan(X, sel_ps, P) if sel_ps else []
    if RS_SR in sel and X.n >= 30:
        c = _PC(X, int(P["k"]), int(P["lookback"]), float(P["tol"]), True)
        c.recent, c.P, c.notes, c.sel = int(win), P, [], set(sel)
        for p in _ps_sr_br(c):
            p["ui"] = RS_SR
            pats.append(p)
    out = []
    for p in pats:
        if p.get("ago") is None and p.get("status") == "Triggered" and p.get("ui") in PS_EXISTING:
            # classical pattern that is already broken: find how many candles ago it became triggered (re-run on shorter history)
            age = None
            for j in range(1, int(win) + 2):
                if len(df) - j < 40:
                    break
                Xj = Ctx(df.iloc[:-j], tf, int(P["k"]))
                still = [q for q in ps_scan(Xj, [p["ui"]], P) if q.get("status") == "Triggered" and q.get("ui") == p["ui"]]
                if not still:
                    age = j - 1
                    break
            if age is None:
                continue
            p["ago"] = age
        a = p.get("ago")
        if a is not None:
            if a > win:
                continue
        elif p.get("status") == "Forming" and not forming:
            continue
        out.append(p)
    return out


def rs_plan(df, tf, p, k=3):
    """Entry / stop / targets (in RATIO units) from a pattern hit. Long the ratio when bullish, short when bearish; neutral = no plan."""
    side = {"bull": 1, "bear": -1}.get(p.get("bias"), 0)
    if not side:
        return None
    X = Ctx(df, tf, k)
    a = float(X.atr(14)[-1]) if np.isfinite(X.atr(14)[-1]) else 0.0
    px = float(X.c[-1])
    if a <= 0:
        return None
    lvl, ago = p.get("level"), p.get("ago")
    st_ = p.get("status") or ""
    n = X.n
    i0 = max(0, n - 1 - (int(ago) if ago is not None else 4) - 1)
    if lvl is not None and st_ == "awaiting retest":
        entry, how = float(lvl), "Limit at the retest of the broken level"
    elif lvl is not None and st_ == "retesting now":
        entry, how = float(lvl), "Retest in progress - enter at the level, with a hold"
    else:
        entry, how = px, "At market (current close)" + (" - retest held" if "holding" in st_ else "")
    if lvl is not None:
        base = float(lvl)
    else:
        i1 = max(i0, n - 20)
        base = float(np.min(X.l[i1:])) if side == 1 else float(np.max(X.h[i1:]))
    sl = base - side * 0.25 * a
    if abs(entry - sl) < 0.5 * a:
        sl = entry - side * 0.5 * a
    if abs(entry - sl) > 3 * a:
        sl, how = entry - side * 3 * a, how + " (stop capped at 3 ATR)"
    R_ = abs(entry - sl)
    t1 = entry + side * 1.5 * R_
    ln = p.get("lines") or []
    mm = None
    if len(ln) >= 2:
        h = abs(ln[0]["y"][0] - ln[1]["y"][0])
        if h > 0.5 * a:
            mm = (float(lvl) if lvl is not None else entry) + side * h
    t2 = mm if (mm is not None and side * (mm - entry) > 1.5 * R_) else entry + side * 3 * R_
    return {"Side (ratio)": "LONG ratio" if side == 1 else "SHORT ratio", "Entry": round(entry, 4), "Entry type": how, "Stop loss": round(sl, 4),
            "Target 1 (1.5R)": round(t1, 4), "Target 2 (" + ("measured move" if mm is not None and t2 == mm else "3R") + ")": round(t2, 4),
            "Risk": round(R_, 4), "_t2name": "measured move" if mm is not None and t2 == mm else "3R", "_t2": round(t2, 4), "_side": side}


def rs_state():
    return st.session_state.setdefault("rs_run", {"state": "idle", "queue": [], "i": 0, "rows": [], "errs": [], "cc": None, "auto": 0.0, "next_at": None,
                                                   "den_df": None, "data": {}, "legs": {}, "finished": None})


def cb_rs_start(syms, cc, auto):
    R = rs_state()
    R.update(state="running", queue=list(syms), i=0, rows=[], errs=[], cc=cc, auto=float(auto), next_at=None, den_df=None, data={}, legs={}, finished=None)


def cb_rs_pause():
    R = rs_state()
    if R["state"] == "running":
        R["state"] = "paused"


def cb_rs_resume():
    R = rs_state()
    if R["state"] == "paused":
        R["state"] = "running"


def cb_rs_stop():
    R = rs_state()
    R.update(state="stopped", next_at=None, finished=time.time())


def cb_rs_apply():
    R = rs_state()
    pick = st.session_state.get("rs_pick")
    sym = (R.get("data_sym") or {}).get(pick)
    if sym and R["cc"]:
        apply_to_sidebar(sym, R["cc"]["tf"], R["cc"]["period"])


def rs_step(R):
    cc = R["cc"]
    if R["i"] >= len(R["queue"]):
        R["finished"] = time.time()
        if R["auto"] > 0:
            R["state"], R["next_at"] = "waiting", time.time() + R["auto"] * 60
        else:
            R["state"] = "done"
        return
    num = R["queue"][R["i"]]
    R["i"] += 1
    den = cc["den"]
    try:
        if num == den:
            return
        if R["den_df"] is None:
            dd, _, _, msg = load_for(cc["cfg"], den, cc["tf"], cc["period"])
            if dd is None:
                R["errs"].append(f"denominator {den}: {msg}")
                R["den_df"] = False
                return
            R["den_df"] = dd
        if R["den_df"] is False:
            return
        dn, _, _, msg = load_for(cc["cfg"], num, cc["tf"], cc["period"])
        if dn is None:
            R["errs"].append(f"{num}: {msg}")
            return
        rat, d1k, d2k = make_ratio(dn, R["den_df"], cc["tf"])
        if rat is None or len(rat) < 40:
            R["errs"].append(f"{num}: fewer than 40 overlapping candles with the denominator")
            return
        lab = rs_label(num, den)
        pats = rs_detect(rat, cc["tf"], cc["sel"], cc["P"], cc["win"], cc["forming"])
        if pats:
            rows = ps_rows(lab, rat, cc["tf"], pats)
            for r in rows:
                r["Numerator"] = num
                try:
                    pl = rs_plan(rat, cc["tf"], r["_p"], int(cc["P"]["k"]))
                except Exception:  # noqa
                    pl = None
                r["_plan"] = pl
                if pl:
                    r.update({k_: v_ for k_, v_ in pl.items() if not k_.startswith("_")})
            R["rows"] += rows
            R["data"][lab] = rat
            R.setdefault("legs", {})[lab] = (d1k, d2k)
    except Exception as e:  # noqa
        R["errs"].append(f"{num}: {type(e).__name__} {str(e)[:70]}")


def rs_panel():
    R = rs_state()
    prev = R["state"]
    if R["state"] == "waiting" and R["next_at"] and time.time() >= R["next_at"]:
        R.update(state="running", i=0, rows=[], errs=[], next_at=None, den_df=None, data={}, legs={})
        st.rerun()
    if R["state"] == "running":
        rs_step(R)
    n = len(R["queue"])
    label = {"idle": "⚪ idle - press Start", "running": "🟢 scanning", "paused": "⏸ paused", "stopped": "⏹ stopped", "done": "✅ finished",
             "waiting": "⏳ waiting for the next automatic scan"}[R["state"]]
    st.progress(min(R["i"] / n, 1.0) if n else 0.0, text=f"{label} · {R['i']}/{n} tickers · {len(R['rows'])} hits so far"
                + (f" · next scan in {max(int(R['next_at'] - time.time()), 0)} s" if R["state"] == "waiting" and R["next_at"] else ""))
    if prev == "running" and R["state"] != "running":
        st.rerun()


def rs_params(name, schema):
    out = {}
    for key, label, default in schema:
        k = f"rs_{slug(name)}_{key}"
        if isinstance(default, str):
            out[key] = w_txt(label, k, default)
        elif isinstance(default, int):
            out[key] = w_num(label, k, default, min_value=1)
        else:
            out[key] = w_num(label, k, float(default), min_value=0.001, step=0.01 if default < 1 else 0.5, format="%.3f")
    return out


def rs_results():
    R = rs_state()
    ss = st.session_state
    if R["state"] == "running" or not R["cc"]:
        if R["state"] == "running":
            st.caption("Results table and charts appear when the scan is finished, paused or stopped.")
        return
    rows = R["rows"]
    if not rows:
        if R["state"] in ("done", "stopped", "waiting", "paused"):
            st.info("No ratio patterns / breakouts found in the scanned tickers within the candle window.")
    else:
        stat_all = sorted({r["Status"] for r in rows if r["Status"]})
        f1, f2, f3 = st.columns(3)
        bias_f = f1.multiselect("Ratio direction", ["Bullish", "Bearish", "Neutral"], default=["Bullish", "Bearish", "Neutral"], key="rs_bias",
                                help="Bullish = the ratio is rising, i.e. the numerator is outperforming the denominator.")
        stat_f = f2.multiselect("Status", stat_all, default=stat_all, key="rs_statf",
                                help="awaiting retest = just broke out / down; retesting now; retest done - holding = retested and held.")
        pat_f = f3.multiselect("Pattern", sorted({r["Pattern"] for r in rows}), default=[], key="rs_patf", help="Empty = all.")
        view = [r for r in rows if r["Bias"] in bias_f and (not stat_f or r["Status"] in stat_f or not r["Status"]) and (not pat_f or r["Pattern"] in pat_f)]
        st.markdown(f"**{len(view)} shortlisted** ({len({r['Ticker'] for r in view})} ratios) of {len(rows)} hits · {R['cc']['tf']} / {R['cc']['period']} · "
                    f"window {R['cc']['win']} candles · {fmt_ts(pd.Timestamp.now(tz=IST))}")
        if view:
            tbl = pd.DataFrame([{k_: v_ for k_, v_ in r.items() if k_ not in ("_p", "_plan", "Probability of profit %")} for r in view])
            first = ["Ticker", "Pattern", "Bias", "Status", "Bars ago", "Event date (IST)", "Key level", "Close", "Close vs level %",
                     "Side (ratio)", "Entry", "Stop loss", "Target 1 (1.5R)"]
            first = [c_ for c_ in first if c_ in tbl.columns]
            tbl = tbl[first + [c_ for c_ in tbl.columns if c_ not in first]]
            st.dataframe(tbl, hide_index=True, **STRETCH)
            downloads(tbl, "ratio_pattern_screener", "rs_dl")
            labels = [f"{r['Ticker']} · {r['Pattern']}" + (f" · {r['Status']}" if r["Status"] else "") for r in view]
            labels = [f"{l_} ({i_})" if labels.count(l_) > 1 else l_ for i_, l_ in enumerate(labels)]
            tick = list(dict.fromkeys(r["Ticker"] for r in view))
            a1, a2 = st.columns([3, 1])
            a1.selectbox("Apply a shortlisted ticker to the sidebar (with this timeframe / period)", tick, key="rs_pick")
            num_of = {r["Ticker"]: r["Numerator"] for r in view}
            R["data_sym"] = {t_: rs_label(num_of[t_], R["cc"]["den"]) for t_ in tick if not (is_pair(num_of[t_]) or is_pair(R["cc"]["den"]))}
            pick = ss.get("rs_pick")
            a2.button("Apply to sidebar", on_click=cb_rs_apply, key="rs_apply", disabled=pick not in R["data_sym"], **STRETCH)
            if pick not in R["data_sym"]:
                st.caption("The sidebar can hold a ratio of two plain tickers; this one nests a ratio / difference, so it cannot be applied - it can still be plotted below.")
            g1, g2 = st.columns([3, 1])
            mode = g2.radio("Charts", ["Choose", "One per ratio", "All matches"], key="rs_mode")
            draw_on = g2.checkbox("✏️ Drawing tools (trendlines, channels, Fibonacci, zones…)", value=False, key="rs_draw_on",
                                  help="Adds the drawing board and the toolbar drawing tools to the charts below.")
            ind_on = g2.checkbox("📈 Indicators", value=False, key="rs_ind_on")
            rs_sel = {}
            if ind_on:
                inds = g1.multiselect("Indicators to plot (on the ratio chart and on the numerator / denominator charts)", list(CA_IND.keys()), key="rs_inds")
                if inds:
                    with st.expander("Indicator settings", expanded=True):
                        cols_ = st.columns(min(4, len(inds)))
                        for i_, nm_ in enumerate(inds):
                            with cols_[i_ % len(cols_)]:
                                st.markdown(f"**{nm_}**")
                                rs_sel[nm_] = rs_params(nm_, CA_IND[nm_][1]) if CA_IND[nm_][1] else {}
            indiv = g2.checkbox("Also show numerator & denominator charts", value=False, key="rs_indiv",
                                help="Draws the numerator and denominator candlesticks (same candles as the ratio) under each ratio chart. Uses data already fetched - no extra requests.")
            if mode == "Choose":
                ch = g1.multiselect("Rows to plot (ratio candlesticks with the pattern drawn)", labels, default=labels[:1], key="rs_choose")
                idxs = [labels.index(c_) for c_ in ch if c_ in labels]
            elif mode == "One per ratio":
                seen, idxs = set(), []
                for i_, r in enumerate(view):
                    if r["Ticker"] not in seen:
                        seen.add(r["Ticker"])
                        idxs.append(i_)
            else:
                idxs = list(range(len(view)))
            if len(idxs) > 30:
                st.warning(f"{len(idxs)} charts requested - drawing the first 30.")
                idxs = idxs[:30]
            cc = R["cc"]
            for n_ in idxs:
                r = view[n_]
                df = R["data"][r["Ticker"]]
                st.markdown(f"##### {PAT_ICON.get(r['_p']['bias'], '🟣')} {r['Ticker']} - {r['Pattern']} · {r['Status']}")
                st.caption(r["Details"])
                pl = r.get("_plan")
                if pl:
                    st.markdown(f"**Trade plan (ratio units)** - {pl['Side (ratio)']} · {pl['Entry type']} · entry **{pl['Entry']}** · stop **{pl['Stop loss']}** · "
                                f"target 1 **{pl['Target 1 (1.5R)']}** · target 2 ({pl['_t2name']}) **{pl['_t2']}** · risk {pl['Risk']}. "
                                "LONG ratio = buy the numerator / sell the denominator; SHORT = the reverse.")
                fg = ca_figure(df, Ctx(df, cc["tf"], int(cc["P"]["k"])), 0, rs_sel, f"{r['Ticker']} ({cc['tf']}) - {r['Pattern']}", r["Ticker"], cc["tf"],
                               show_bars=max(120, int(cc["P"]["lookback"])), height=520, patterns=[r["_p"]])
                if pl:
                    for yv, nm_, col_ in ((pl["Entry"], "Entry", "#4da3ff"), (pl["Stop loss"], "Stop", "#ff5252"), (pl["Target 1 (1.5R)"], "T1", "#00e676"),
                                          (pl["_t2"], "T2", "#00c853")):
                        fg.add_hline(y=yv, line_dash="dash", line_color=col_, line_width=1.2, annotation_text=f"{nm_} {yv}", annotation_position="right",
                                     row=1, col=1)
                plot(fg, f"rs_ch_{n_}_{slug(r['Ticker'])}", ns=f"rs{n_}_", sym=r["Ticker"], df=df, tf=cc["tf"], k=int(cc["P"]["k"]), force_draw=draw_on)
                if indiv and r["Ticker"] in (R.get("legs") or {}):
                    dn_, dd_ = R["legs"][r["Ticker"]]
                    g_a, g_b = st.columns(2)
                    for box_, dfx, nm_, tg_ in ((g_a, dn_, r["Numerator"], "n"), (g_b, dd_, cc["den"], "d")):
                        with box_:
                            fgx = ca_figure(dfx, Ctx(dfx, cc["tf"], int(cc["P"]["k"])), 0, rs_sel, f"{'Numerator' if tg_ == 'n' else 'Denominator'}: {nm_}", nm_, cc["tf"],
                                            show_bars=max(120, int(cc["P"]["lookback"])), height=380)
                            plot(fgx, f"rs_{tg_}_{n_}_{slug(r['Ticker'])}", ns=f"rs{tg_}{n_}_", sym=nm_, df=dfx, tf=cc["tf"], k=int(cc["P"]["k"]), force_draw=draw_on)
    if R["errs"]:
        with st.expander(f"{len(R['errs'])} tickers skipped"):
            st.write("\n".join(R["errs"][:80]))


def tab_ratio_scan(cfg):
    st.subheader("➗ Ratio-chart pattern & breakout screener")
    st.caption("Builds **numerator ÷ denominator** ratio candles for every numerator ticker and shows those whose ratio chart just broke out / broke down of support, "
               "resistance, a trendline, channel, triangle, box, cup & handle or another pattern - including breakouts that have **retested and are holding**. "
               "Bullish = the ratio is rising (the numerator is outperforming the denominator). Requests are spaced ≥0.3 s.")
    R = rs_state()
    busy = R["state"] in ("running", "paused", "waiting")
    st.markdown("**Ticker 2 - denominator**")
    den, _ = ticker_single("rs_den", "Indices · NIFTY 50")
    st.markdown("**Ticker 1 - numerators**")
    c1, c2, c3, c4 = st.columns(4)
    uni = c1.selectbox("Universe", ["Nifty 50 stocks", "Crypto majors", "Ticker list (dropdown / custom / ratios)"] + list(SCV_INDEX_FILES), key="rs_uni", disabled=busy)
    tf = c2.selectbox("Timeframe", TF_LIST, index=TF_LIST.index("1d") if "1d" in TF_LIST else 0, key="rs_tf", disabled=busy)
    per_opts = TF_PERIODS[tf]
    dflt = "2y" if "2y" in per_opts else TF_DEFAULT_PERIOD[tf]
    per = c3.selectbox("History period", per_opts, index=per_opts.index(dflt) if dflt in per_opts else 0, key=f"rs_per_{tf}", disabled=busy)
    win = c4.number_input("Candle window (pattern / breakout formed within the last N candles)", min_value=1, value=3, step=1, key="rs_win", disabled=busy)
    if uni == "Nifty 50 stocks":
        syms = [f"{s}.NS" for s in NIFTY50_STOCKS]
    elif uni == "Crypto majors":
        syms = [f"{s}-USD" for s in CRYPTO_MAJORS]
    elif uni.startswith("Ticker list"):
        syms = ticker_multi("rs_num", default=["Indices · NIFTY 50"], custom_default="RELIANCE.NS, TCS.NS")
    else:
        syms, un = scv_universe(uni, [], False)
        for nt in un:
            st.caption(f"ℹ️ {nt}")
    syms = [s_ for s_ in syms if s_ != den]
    sel = st.multiselect("Patterns / breakouts to look for", RS_ALL, default=RS_DEFAULT_SEL, key="rs_sel", disabled=busy)
    with st.expander("Detection settings"):
        d1, d2, d3, d4 = st.columns(4)
        k = d1.number_input("Swing strength (bars each side)", min_value=1, value=PS_DEFAULT["k"], key="rs_k", disabled=busy)
        lb = d2.number_input("Pattern look-back (candles)", min_value=30, value=PS_DEFAULT["lookback"], step=10, key="rs_lb", disabled=busy)
        tol = d3.number_input("Line-fit tolerance (× ATR)", min_value=0.05, value=PS_DEFAULT["tol"], step=0.05, key="rs_tol", disabled=busy)
        forming = d4.checkbox("Also list patterns still forming (not yet broken)", value=False, key="rs_forming", disabled=busy)
    auto = st.number_input("Auto-rescan every (minutes, 0 = scan once)", min_value=0.0, value=0.0, step=1.0, key="rs_auto", disabled=busy)
    st.caption(f"Ratio: `{rs_label('<numerator>', den)}` · {len(syms)} numerators → about {len(syms) * REQUEST_DELAY:.0f} s minimum per scan")
    P = dict(PS_DEFAULT, k=int(k), lookback=int(lb), tol=float(tol), recent=int(win))
    cc = {"cfg": cfg, "den": den, "tf": tf, "period": per, "win": int(win), "sel": list(sel), "P": P, "forming": bool(forming)}
    b1, b2, b3, b4 = st.columns(4)
    b1.button("▶ Start scan", type="primary", key="rs_start", on_click=cb_rs_start, args=(syms, cc, auto), disabled=busy or not syms or not sel, **STRETCH)
    b2.button("⏸ Pause", key="rs_pause", on_click=cb_rs_pause, disabled=R["state"] != "running", **STRETCH)
    b3.button("⏯ Resume", key="rs_resume", on_click=cb_rs_resume, disabled=R["state"] != "paused", **STRETCH)
    b4.button("⏹ Stop", key="rs_stop", on_click=cb_rs_stop, disabled=not busy, **STRETCH)
    frag = st.fragment(run_every=1.0 if R["state"] in ("running", "waiting") else None)(rs_panel)
    frag()
    rs_results()


def tab_patterns(cfg):
    st.subheader("📐 Chart-pattern screener")
    st.caption("Scans many tickers for classical, price-action and SMC patterns on the **current** market state and plots the matches. "
               "Defaults: 1d candles, 5 years. Patterns come from confirmed swing pivots (strength = bars each side), so a pattern appears a few candles after it forms.")
    u1, u2 = st.columns([2, 2])
    uni = u1.selectbox("Universe", ["Ticker list (dropdown / custom / ratios)", "All F&O stocks"] + list(SCV_INDEX_FILES), key="ps_uni",
                       help="Index universes are downloaded from niftyindices.com (cached 24 h).")
    fno = u2.checkbox("Only F&O stocks", value=False, key="ps_fno")
    picked = []
    if uni.startswith("Ticker list"):
        picked = ticker_multi("ps", default=[], custom_default="RELIANCE.NS, TCS.NS, HDFCBANK.NS", title="Stocks / tickers")
        syms, un = list(dict.fromkeys(picked)), []
    else:
        syms, un = scv_universe(uni, [], fno)
    for nt in un:
        st.caption(f"ℹ️ {nt}")
    a = st.columns(5)
    tf = w_sel("Timeframe", "ps_tf", TF_LIST, "1d", box=a[0])
    per = w_sel("Period", "ps_per", TF_PERIODS[tf], "5y" if "5y" in TF_PERIODS[tf] else TF_DEFAULT_PERIOD[tf], box=a[1])
    k = w_num("Swing strength (bars each side)", "ps_k", PS_DEFAULT["k"], box=a[2], min_value=1)
    lb = w_num("Pattern look-back (candles)", "ps_lb", PS_DEFAULT["lookback"], box=a[3], min_value=30, step=10)
    rec = w_num("Recent window for breakouts / retests (candles)", "ps_rec", PS_DEFAULT["recent"], box=a[4], min_value=1)
    pats_sel = st.multiselect("Patterns to screen", PS_ALL, default=PS_ALL, key="ps_sel")
    with st.expander("Pattern settings"):
        b = st.columns(4)
        tol = w_num("Line-fit tolerance (× ATR)", "ps_tol", PS_DEFAULT["tol"], box=b[0], min_value=0.05, step=0.05)
        cmin = w_num("Consolidation: min candles", "ps_cmin", PS_DEFAULT["cmin"], box=b[1], min_value=4)
        cmax = w_num("Consolidation: max candles", "ps_cmax", PS_DEFAULT["cmax"], box=b[2], min_value=6)
        crg = w_num("Consolidation: max box height (× ATR)", "ps_crg", PS_DEFAULT["crange"], box=b[3], min_value=0.5, step=0.25)
        c_ = st.columns(4)
        yrs = w_num("Multi-year: years of highs / lows", "ps_years", PS_DEFAULT["years"], box=c_[0], min_value=1)
        mos = w_num("Multi-month: months", "ps_months", PS_DEFAULT["months"], box=c_[1], min_value=1)
        wks = w_num("Multi-week: weeks", "ps_weeks", PS_DEFAULT["weeks"], box=c_[2], min_value=1)
        eqb = w_num("Equilibrium: band around 50% (fraction of range)", "ps_eqb", PS_DEFAULT["eq_band"], box=c_[3], min_value=0.01, step=0.01)
        d_ = st.columns(4)
        vbn = w_num("Volume: average / breakout look-back (candles)", "ps_vbn", PS_DEFAULT["vb_n"], box=d_[0], min_value=3)
        vbx = w_num("Volume breakout: volume ≥ n × average", "ps_vbx", PS_DEFAULT["vb_x"], box=d_[1], min_value=0.5, step=0.1)
        vsx = w_num("Volume spike: volume ≥ n × average", "ps_vsx", PS_DEFAULT["vs_x"], box=d_[2], min_value=0.5, step=0.1)
        eql = w_num("Equilibrium: dealing-range look-back (candles)", "ps_eql", PS_DEFAULT["eq_lb"], box=d_[3], min_value=10)
    P = dict(PS_DEFAULT, k=int(k), lookback=int(lb), tol=float(tol), recent=int(rec), cmin=int(cmin), cmax=int(cmax), crange=float(crg),
             years=int(yrs), months=int(mos), weeks=int(wks), vb_n=int(vbn), vb_x=float(vbx), vs_x=float(vsx), eq_lb=int(eql), eq_band=float(eqb))
    st.caption(f"{len(syms)} symbols → about {len(syms) * REQUEST_DELAY:.0f}s minimum (0.3 s between data requests).")
    if st.button("🔎 Scan patterns", type="primary", key="ps_run", disabled=not (syms and pats_sel)):
        with st.spinner("Fetching candles and detecting patterns…"):
            rows, data, errs, notes = ps_scan_all(cfg, syms, tf, per, pats_sel, P)
        st.session_state["ps_res"] = {"rows": rows, "data": data, "errs": errs, "notes": notes, "tf": tf, "per": per, "P": P,
                                      "n": len(syms), "ts": datetime.now().strftime("%H:%M:%S")}
    R = st.session_state.get("ps_res")
    if not R:
        return
    rows = R["rows"]
    st.markdown(f"**{len(rows)} pattern hits on {len({r_['Ticker'] for r_ in rows})} of {R['n']} tickers** · {R['tf']} / {R['per']} · {R['ts']}")
    f1, f2 = st.columns([2, 2])
    bias_f = f1.multiselect("Bias", ["Bullish", "Bearish", "Neutral"], default=["Bullish", "Bearish", "Neutral"], key="ps_bias")
    pat_f = f2.multiselect("Pattern", sorted({r_["Pattern"] for r_ in rows}), default=[], key="ps_patf", help="Empty = all patterns")
    view = [r_ for r_ in rows if r_["Bias"] in bias_f and (not pat_f or r_["Pattern"] in pat_f)]
    if view:
        tbl = pd.DataFrame([{k_: v_ for k_, v_ in r_.items() if k_ != "_p"} for r_ in view])
        st.markdown("**Probability of profit %** = share of the most similar past candles where a 2×ATR target in the pattern's direction was reached "
                    "before a 1×ATR stop within 20-40 candles (neutral patterns have no direction → blank).")
        st.dataframe(bold_cols(tbl, ["Probability of profit %"]), hide_index=True, **STRETCH)
        downloads(tbl, "chart_pattern_scan", "ps_dl")
        pick = st.selectbox("Apply a ticker to the sidebar", list(dict.fromkeys(tbl["Ticker"])), key="ps_pick")
        st.button("⬅ Apply to sidebar", on_click=cb_apply, args=(pick, R["tf"], R["per"]), key="ps_apply")
    else:
        st.info("No pattern matches the current filters." if rows else "None of the selected patterns is active right now.")
    labels = [f"{r_['Ticker']} · {r_['Pattern']}" + (f" · {r_['Status']}" if r_["Status"] else "") for r_ in view]
    labels = [f"{l_} ({i_})" if labels.count(l_) > 1 else l_ for i_, l_ in enumerate(labels)]
    if view:
        g1, g2 = st.columns([3, 1])
        mode = g2.radio("Charts", ["Choose", "One per ticker", "All matches"], key="ps_mode", horizontal=False,
                        help="Choose = pick any ticker / pattern rows below. One per ticker = first hit of every ticker. All = every filtered row (can be slow).")
        if mode == "Choose":
            chosen = g1.multiselect("Rows to plot (any ticker / pattern)", labels, default=labels[:1], key="ps_choose")
            idxs = [labels.index(c_) for c_ in chosen if c_ in labels]
        elif mode == "One per ticker":
            seen, idxs = set(), []
            for i_, r_ in enumerate(view):
                if r_["Ticker"] not in seen:
                    seen.add(r_["Ticker"])
                    idxs.append(i_)
        else:
            idxs = list(range(len(view)))
        if len(idxs) > 40:
            st.warning(f"{len(idxs)} charts requested - drawing the first 40 on screen only (the Word export button below still includes all of them).")
            idxs = idxs[:40]
    else:
        idxs = []
    def _ps_build(r_):
        df_ = R["data"][r_["Ticker"]]
        return ca_figure(df_, Ctx(df_, R["tf"], int(R["P"]["k"])), 0, {}, f"{r_['Ticker']} ({R['tf']}) - {r_['Pattern']}", r_["Ticker"], R["tf"],
                         show_bars=max(120, int(R["P"]["lookback"])), height=520, patterns=[r_["_p"]])
    # the Word export covers EVERY matching row, also the ones not drawn on screen (screen cap = 40)
    for n_, r_ in enumerate(view):
        fig_register(lambda r_=r_: _ps_build(r_), f"ps_ch_{n_}_{slug(r_['Ticker'])}", f"{r_['Ticker']} ({R['tf']}) - {r_['Pattern']} · {r_['Status']}")
    for n_, r_ in [(i_, view[i_]) for i_ in idxs]:
        df = R["data"][r_["Ticker"]]
        st.markdown(f"##### {PAT_ICON.get(r_['_p']['bias'], '🟣')} {r_['Ticker']} - {r_['Pattern']} · {r_['Status']}")
        st.caption(r_["Details"])
        fg = _ps_build(r_)
        plot(fg, f"ps_ch_{n_}_{slug(r_['Ticker'])}", ns="ps_", sym=r_["Ticker"], df=df, tf=R["tf"], k=int(R["P"]["k"]))
    if R["errs"]:
        with st.expander(f"{len(R['errs'])} tickers could not be loaded"):
            st.write("\n".join(R["errs"][:60]))
    if R["notes"]:
        with st.expander(f"{len(R['notes'])} notes"):
            st.write("\n".join(R["notes"][:60]))
    st.caption("Rule-based detection from swing pivots - an aid for finding charts to inspect, not a signal or investment advice. "
               "Breakout & retest = first close beyond the line, then a later touch of that line that does not close back through it.")


# ----------------------------------------------------------------------------
# Similar-setups tab: "a ≥ r% move happened before - is the same set-up forming now?"
# ----------------------------------------------------------------------------
SS_FEATS = ["RSI (14)", "5-bar move (ATR)", "20-bar move (ATR)", "Distance from EMA20 (ATR)", "Distance from EMA50 (ATR)",
            "Trend: EMA20 vs EMA50 (ATR)", "Volatility regime (ATR ÷ 50-bar avg)", "Range compression (10-bar range ÷ ATR)",
            "Position in 50-bar range", "Distance below 50-bar high (ATR)", "Volume ÷ 20-bar average", "MACD histogram (ATR)"]
SS_TGT = ["Conservative (25th percentile of past moves)", "Median of past moves", "Threshold move only"]


def ss_features(X):
    n, c = X.n, X.c
    a = np.asarray(X.atr(14), float).copy()
    a[~np.isfinite(a) | (a <= 0)] = np.nan

    def lag(x, k):
        o = np.full(n, np.nan)
        o[k:] = x[:-k]
        return o
    e20, e50 = X.ema(20), X.ema(50)
    hh50, ll50 = X.hh(50), X.ll(50)
    with np.errstate(divide="ignore", invalid="ignore"):
        atr_avg = pd.Series(a).rolling(50, min_periods=20).mean().to_numpy()
        vavg = pd.Series(X.v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        volr = np.where((vavg > 0) & (X.v > 0), np.log(X.v / vavg), np.nan)
        F = {"RSI (14)": np.asarray(X.rsi(14), float), "5-bar move (ATR)": (c - lag(c, 5)) / a, "20-bar move (ATR)": (c - lag(c, 20)) / a,
             "Distance from EMA20 (ATR)": (c - e20) / a, "Distance from EMA50 (ATR)": (c - e50) / a, "Trend: EMA20 vs EMA50 (ATR)": (e20 - e50) / a,
             "Volatility regime (ATR ÷ 50-bar avg)": a / atr_avg, "Range compression (10-bar range ÷ ATR)": (X.hh(10) - X.ll(10)) / a,
             "Position in 50-bar range": (c - ll50) / (hh50 - ll50), "Distance below 50-bar high (ATR)": (hh50 - c) / a,
             "Volume ÷ 20-bar average": volr, "MACD histogram (ATR)": np.asarray(X.macd()[2], float) / a}
    return F


def ss_pick(idx, sim, H):
    """One representative per cluster of nearby bars: bars less than H candles after the first bar of a cluster belong to the SAME move (their
    look-forward windows overlap), so only the most similar one is kept. Without this a single rally is counted two or three times
    (e.g. 4-5 days apart) and the 'number of similar past moves', their dates and the win-rate look better supported than they are."""
    out, grp = [], []
    for i in sorted(int(x) for x in idx):
        if grp and i - grp[0] >= H:
            out.append(max(grp, key=lambda q: (sim[q] if np.isfinite(sim[q]) else -1.0)))
            grp = []
        grp.append(i)
    if grp:
        out.append(max(grp, key=lambda q: (sim[q] if np.isfinite(sim[q]) else -1.0)))
    return out


def ss_analyse(df, tf, P):
    """-> (setup rows, episode rows, note)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    X = Ctx(df, tf, 3)
    n, H, r = X.n, int(P["H"]), P["r"] / 100.0
    if n < max(150, H + 80):
        return [], [], f"only {n} candles (need ≥ {max(150, H + 80)})"
    F = ss_features(X)
    names = [k for k in P["feats"] if k in F and not (k.startswith("Volume") and not np.isfinite(F[k]).any())]
    if len(names) < 2:
        return [], [], "fewer than 2 usable set-up features (volume missing?)"
    M = np.column_stack([F[k] for k in names])
    ok = np.isfinite(M).all(axis=1)
    if not ok[-1] or ok.sum() < 80:
        return [], [], "not enough indicator history for the current candle"
    mu, sd = M[ok].mean(0), M[ok].std(0)
    sd[sd == 0] = 1.0
    Z = np.clip((M - mu) / sd, -4, 4)
    with np.errstate(invalid="ignore"):
        rms = np.sqrt(np.nanmean((Z - Z[-1]) ** 2, axis=1))
    sim = 100.0 * np.exp(-0.5 * (rms / 0.8) ** 2)        # 100% = identical, ~60% = RMS gap of 0.8σ, ~20% = unrelated bars
    sim[~ok] = np.nan
    m = n - H
    Wh, Wl, c0 = swv(X.h[1:], H)[:m], swv(X.l[1:], H)[:m], X.c[:m]
    atrp = float(X.atr(14)[-1] / X.c[-1]) * 100
    rows, eprows = [], []
    for side in P["dirs"]:
        up = side == "Up"
        gain = (Wh.max(1) / c0 - 1) if up else (1 - Wl.min(1) / c0)
        hit = (Wh >= (c0 * (1 + r))[:, None]) if up else (Wl <= (c0 * (1 - r))[:, None])
        idx = np.flatnonzero((gain >= r) & ok[:m])
        eps = []
        if len(idx):
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                i = int(run[np.argmax(gain[run])])
                kr = int(np.argmax(hit[i]))
                if up:
                    mae, kpk = 1 - Wl[i, :kr + 1].min() / c0[i], int(np.argmax(Wh[i]))
                else:
                    mae, kpk = Wh[i, :kr + 1].max() / c0[i] - 1, int(np.argmin(Wl[i]))
                eps.append(dict(i=i, peak=i + 1 + kpk, bars=kpk + 1, move=float(gain[i] * 100), mae=float(max(mae, 0) * 100), sim=float(sim[i])))
            keep = set(ss_pick([e_["i"] for e_ in eps], sim, H))      # one episode per move (see ss_pick)
            eps = [e_ for e_ in eps if e_["i"] in keep]
        good = sorted([e for e in eps if e["sim"] >= P["thr"]], key=lambda e: -e["sim"])
        best = max((e["sim"] for e in eps), default=0.0)
        if len(good) < P["min_n"]:
            rows.append({"_skip": True, "Ticker": "", "Direction": "Long" if up else "Short", "n_past": len(eps), "best": best})
            continue
        use = good[:int(P["kmax"])]
        slp = float(np.clip(np.percentile([e["mae"] for e in use], 75), max(1.0 * atrp, 0.5), max(3.0 * atrp, 0.5)))
        moves = [e["move"] for e in use]
        tgt = {SS_TGT[0]: float(np.percentile(moves, 25)), SS_TGT[1]: float(np.median(moves))}.get(P["tgt_mode"], P["r"])
        tgt = max(tgt, P["r"])
        cand = np.flatnonzero((sim[:m] >= P["thr"]) & ok[:m])
        chosen = ss_pick(cand, sim, H)
        rets = []
        for i in chosen:
            e0 = X.c[i]
            sl_px, tg_px = (e0 * (1 - slp / 100), e0 * (1 + tgt / 100)) if up else (e0 * (1 + slp / 100), e0 * (1 - tgt / 100))
            ret = None
            for k in range(H):
                lo, hi = X.l[i + 1 + k], X.h[i + 1 + k]
                if (up and lo <= sl_px) or ((not up) and hi >= sl_px):
                    ret = -slp
                    break
                if (up and hi >= tg_px) or ((not up) and lo <= tg_px):
                    ret = tgt
                    break
            if ret is None:
                ret = ((X.c[i + H] / e0 - 1) if up else (1 - X.c[i + H] / e0)) * 100
            rets.append(ret)
        rets = np.asarray(rets, float)
        e_now = float(X.c[-1])
        sl_px, tg_px = (e_now * (1 - slp / 100), e_now * (1 + tgt / 100)) if up else (e_now * (1 + slp / 100), e_now * (1 - tgt / 100))

        def fv(k_, f="{:.0f}"):
            return f.format(F[k_][-1]) if k_ in names and np.isfinite(F[k_][-1]) else None
        bits = [f"RSI {fv('RSI (14)')}" if fv("RSI (14)") else None,
                f"{fv('Distance from EMA20 (ATR)', '{:+.1f}')} ATR vs EMA20" if fv("Distance from EMA20 (ATR)") else None,
                f"{fv('Position in 50-bar range') and F['Position in 50-bar range'][-1] * 100:.0f}% of 50-bar range" if fv("Position in 50-bar range") else None,
                f"10-bar range {fv('Range compression (10-bar range ÷ ATR)', '{:.1f}')} ATR" if fv("Range compression (10-bar range ÷ ATR)") else None]
        past = []
        for e in use[:3]:
            t0, t1 = df.index[e["i"]], df.index[min(e["peak"], n - 1)]
            fm = (lambda t_: fmt_ts(t_)[:10]) if TF_MIN.get(tf, 0) >= 1440 else (lambda t_: fmt_ts(t_)[5:16])
            past.append(f"{fm(t0)} → {fm(t1)}: {'+' if up else '-'}{e['move']:.1f}% in {e['bars']} bars (sim {e['sim']:.0f}%)")
        rows.append({"_skip": False, "_use": use, "_eps": eps, "_up": up, "_df": None,
                     "Direction": "Long" if up else "Short", "Similarity %": round(float(np.mean([e["sim"] for e in use])), 1),
                     "Past moves": len(eps), "Similar past moves": len(good), "Median past move %": round(float(np.median(moves)), 1),
                     "Median bars to move": int(np.median([e["bars"] for e in use])), "Past dates (IST)": " | ".join(past),
                     "Set-up now": " · ".join(b_ for b_ in bits if b_), "Entry": round(e_now, 2), "SL": round(sl_px, 2), "Target": round(tg_px, 2),
                     "Risk %": round(slp, 2), "Expected return %": round(tgt, 2), "R:R": round(tgt / slp, 2),
                     "Probability of profit %": round(float((rets > 0).mean() * 100), 1) if len(rets) else None,
                     "Expectancy % / trade": round(float(rets.mean()), 2) if len(rets) else None, "Similar bars tested": len(rets),
                     "Entry time (IST)": fmt_ts(df.index[-1])[:10 if TF_MIN.get(tf, 0) >= 1440 else 16]})
        for j, e in enumerate(good):
            eprows.append({"Direction": "Long" if up else "Short", "Rank": j + 1, "Set-up candle (IST)": fmt_ts(df.index[e["i"]])[:10 if TF_MIN.get(tf, 0) >= 1440 else 16],
                           "Peak candle (IST)": fmt_ts(df.index[min(e["peak"], n - 1)])[:10 if TF_MIN.get(tf, 0) >= 1440 else 16], "Move %": round(e["move"], 2),
                           "Bars to peak": e["bars"], "Max adverse %": round(e["mae"], 2), "Similarity %": round(e["sim"], 1),
                           "Used for levels": j < int(P["kmax"])})
    return rows, eprows, ""


def ss_candles(fig, d, tf, row=None, col=None):
    fm = (lambda t_: fmt_ts(t_)[:10]) if TF_MIN.get(tf, 0) >= 1440 else (lambda t_: fmt_ts(t_)[5:16])
    xs = [fm(t_) for t_ in d.index]
    kw = {} if row is None else dict(row=row, col=col)
    fig.add_trace(go.Candlestick(x=xs, open=d["open"], high=d["high"], low=d["low"], close=d["close"], showlegend=False, whiskerwidth=0.6,
                                 increasing=dict(line=dict(color="#2ebd85", width=1), fillcolor="#2ebd85"),
                                 decreasing=dict(line=dict(color="#f6465d", width=1), fillcolor="#f6465d")), **kw)
    return xs


def ss_now_fig(df, tf, r_, title, bars=120):
    d = df.tail(bars)
    fig = go.Figure()
    xs = ss_candles(fig, d, tf)
    e, sl, tg = r_["Entry"], r_["SL"], r_["Target"]
    fig.add_hrect(y0=min(e, tg), y1=max(e, tg), fillcolor="rgba(46,189,133,0.13)", line_width=0)
    fig.add_hrect(y0=min(e, sl), y1=max(e, sl), fillcolor="rgba(246,70,93,0.13)", line_width=0)
    for y, nm, col in ((e, f"Entry {e:g}", "#ffffff"), (sl, f"SL {sl:g}  (-{r_['Risk %']}%)", "#f6465d"), (tg, f"Target {tg:g}  (+{r_['Expected return %']}%)", "#2ebd85")):
        fig.add_hline(y=y, line=dict(color=col, width=1.4, dash="dash"), annotation_text=nm, annotation_position="top left", annotation_font_color=col)
    fig.update_layout(title=title, template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", height=470, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_rangeslider_visible=False)
    fig.update_xaxes(type="category", nticks=8, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(side="right", gridcolor="rgba(255,255,255,0.05)")
    return brighten(fig)


def ss_hist_fig(df, tf, r_, H, pre=30, post=5):
    from plotly.subplots import make_subplots
    use = r_["_use"]
    k = min(len(use), 3)
    ttl = []
    for e in use[:k]:
        ttl.append(f"{fmt_ts(df.index[e['i']])[:10]}  {'+' if r_['_up'] else '-'}{e['move']:.1f}% in {e['bars']} bars · sim {e['sim']:.0f}%")
    fig = make_subplots(rows=1, cols=k, subplot_titles=ttl, horizontal_spacing=0.04)
    for j, e in enumerate(use[:k], start=1):
        a, b = max(0, e["i"] - pre), min(len(df), e["i"] + H + post + 1)
        d = df.iloc[a:b]
        xs = ss_candles(fig, d, tf, 1, j)
        x_set, x_pk = xs[e["i"] - a], xs[min(e["peak"], b - 1) - a]
        fig.add_vline(x=x_set, line=dict(color="#ffd400", width=1.5, dash="dot"), row=1, col=j)
        fig.add_trace(go.Scatter(x=[x_set], y=[float(df["close"].iloc[e["i"]])], mode="markers+text", text=["set-up"], textposition="bottom center",
                                 marker=dict(color="#ffd400", size=9), showlegend=False), row=1, col=j)
        pk_y = float(df["high"].iloc[min(e["peak"], len(df) - 1)] if r_["_up"] else df["low"].iloc[min(e["peak"], len(df) - 1)])
        fig.add_trace(go.Scatter(x=[x_pk], y=[pk_y], mode="markers+text", text=[f"{'+' if r_['_up'] else '-'}{e['move']:.1f}%"],
                                 textposition="top center" if r_["_up"] else "bottom center", marker=dict(color="#4fc3f7", size=9), showlegend=False), row=1, col=j)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", height=380, margin=dict(l=10, r=10, t=60, b=10),
                      xaxis_rangeslider_visible=False)
    for j in range(1, k + 1):
        fig.update_layout(**{f"xaxis{j if j > 1 else ''}_rangeslider_visible": False})
    fig.update_xaxes(type="category", nticks=4, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    return brighten(fig)


def ss_watch_check(key, sym, side_long, e, sl, tg, price, prev):
    """Alerts when price touches / crosses entry, SL or target (each fires once per scan result)."""
    fired = st.session_state.setdefault("_ss_fired", set())
    out = []

    def crossed(lv):
        return abs(price - lv) / lv <= 0.0015 or (prev is not None and (prev - lv) * (price - lv) < 0)
    for nm, lv, kind in (("ENTRY", e, "entry"), ("TARGET", tg, "target"), ("STOP-LOSS", sl, "sl")):
        if (key, nm) not in fired and crossed(lv) and (nm != "TARGET" or (price >= lv if side_long else price <= lv)) \
                and (nm != "STOP-LOSS" or (price <= lv if side_long else price >= lv)):
            fired.add((key, nm))
            alert_push(kind, f"{sym} {'LONG' if side_long else 'SHORT'}: {nm} level {lv:g} reached (price {price:g})")
            out.append(nm)
    return out


def _tab_similar_body(cfg):
    st.subheader("🧬 Similar set-ups (past move → same set-up forming now)")
    st.caption("1) finds every past **≥ r % move** within N candles, 2) describes the technical set-up just before each (RSI, distance from EMAs, range compression, "
               "position in range, volume, MACD…), 3) checks whether **today's candle looks like those set-ups**, and 4) turns the best matches into an entry / SL / target. "
               "Win-rate and expectancy are measured on **every** past bar that looked like today (not only those that worked), so the numbers are not cherry-picked.")
    u1, u2 = st.columns([2, 2])
    uni = u1.selectbox("Universe", ["Ticker list (dropdown / custom / ratios)", "All F&O stocks"] + list(SCV_INDEX_FILES), key="ss_uni")
    fno = u2.checkbox("Only F&O stocks", value=False, key="ss_fno")
    if uni.startswith("Ticker list"):
        syms, un = list(dict.fromkeys(ticker_multi("ss", default=[], custom_default="RELIANCE.NS, TCS.NS, HDFCBANK.NS", title="Stocks / tickers"))), []
    else:
        syms, un = scv_universe(uni, [], fno)
    for nt in un:
        st.caption(f"ℹ️ {nt}")
    a = st.columns(5)
    tf = w_sel("Timeframe", "ss_tf", TF_LIST, "1d", box=a[0])
    per = w_sel("Period", "ss_per", TF_PERIODS[tf], "5y" if "5y" in TF_PERIODS[tf] else TF_DEFAULT_PERIOD[tf], box=a[1])
    r = w_num("Past move to look for (%)", "ss_r", 10.0, box=a[2], min_value=0.1, step=0.5)
    H = w_num("…reached within N candles", "ss_h", 20, box=a[3], min_value=3)
    dirs = a[4].multiselect("Direction", ["Up", "Down"], default=["Up", "Down"], key="ss_dirs", format_func=lambda x: "Up (long)" if x == "Up" else "Down (short)")
    b = st.columns(5)
    thr = w_num("Min similarity to today (%)", "ss_thr", 60.0, box=b[0], min_value=10.0, max_value=99.0, step=5.0)
    kmax = w_num("Best past analogs used for levels", "ss_k", 5, box=b[1], min_value=1)
    min_n = w_num("Min similar past moves needed", "ss_minn", 2, box=b[2], min_value=1)
    tgt_mode = b[3].selectbox("Target based on", SS_TGT, key="ss_tgt")
    pat_on = b[4].checkbox("List chart patterns active now", value=False, key="ss_pat")
    feats = st.multiselect("Set-up features used for the comparison", SS_FEATS, default=SS_FEATS, key="ss_feats")
    P = dict(r=float(r), H=int(H), dirs=list(dirs), thr=float(thr), kmax=int(kmax), min_n=int(min_n), tgt_mode=tgt_mode, feats=feats)
    st.caption(f"{len(syms)} symbols → about {len(syms) * REQUEST_DELAY:.0f}s minimum (0.3 s between data requests).")
    if st.button("🧬 Find similar set-ups", type="primary", key="ss_run", disabled=not (syms and dirs and len(feats) >= 2)):
        rows, eps, skips, errs, data = [], [], [], [], {}
        prog = st.progress(0.0)
        for i, sym in enumerate(syms):
            prog.progress((i + 1) / len(syms), text=f"{sym} ({i + 1}/{len(syms)})")
            try:
                df, _, _, msg = load_for(cfg, sym, tf, per)
                if df is None:
                    errs.append(f"{sym}: {msg}")
                    continue
                rs, es, note = ss_analyse(df, tf, P)
            except Exception as e:  # noqa
                errs.append(f"{sym}: {type(e).__name__}: {e}")
                continue
            if note:
                errs.append(f"{sym}: {note}")
                continue
            data[sym] = df
            for r_ in rs:
                if r_.get("_skip"):
                    skips.append(f"{sym} {r_['Direction']}: {r_['n_past']} past moves, best similarity {r_['best']:.0f}% (< {P['thr']:.0f}% or too few)")
                    continue
                r_.update(Ticker=sym, Timeframe=tf, Period=per)
                if pat_on:
                    try:
                        nt_ = []
                        want = "bull" if r_["_up"] else "bear"
                        pl = [p_["name"] for p_ in ps_scan(Ctx(df, tf, 3), PS_ALL, dict(PS_DEFAULT), nt_) if p_["bias"] in (want, "neutral")]
                        r_["Patterns now"] = ", ".join(pl[:4])
                    except Exception:
                        r_["Patterns now"] = ""
                rows.append(r_)
            for e_ in es:
                eps.append({"Ticker": sym, **e_})
        prog.empty()
        st.session_state["ss_res"] = {"rows": rows, "eps": eps, "skips": skips, "errs": errs, "data": data, "tf": tf, "per": per, "P": P,
                                      "ts": datetime.now().strftime("%H:%M:%S"), "n": len(syms)}
        st.session_state["_ss_fired"] = set()
    R = st.session_state.get("ss_res")
    if not R:
        return
    rows = sorted(R["rows"], key=lambda x: (-(x.get("Expectancy % / trade") or -99), -x["Similarity %"]))
    st.markdown(f"**{len(rows)} set-ups forming now on {len({x['Ticker'] for x in rows})} of {R['n']} tickers** · {R['tf']} / {R['per']} · "
                f"past move ≥ {R['P']['r']:g}% within {R['P']['H']} candles · {R['ts']}")
    cols = ["Ticker", "Timeframe", "Period", "Direction", "Similarity %", "Past moves", "Similar past moves", "Median past move %", "Median bars to move",
            "Past dates (IST)", "Set-up now"] + (["Patterns now"] if any("Patterns now" in x for x in rows) else []) + \
           ["Entry", "SL", "Target", "Risk %", "Expected return %", "R:R", "Probability of profit %", "Expectancy % / trade", "Similar bars tested", "Entry time (IST)"]
    if rows:
        tbl = pd.DataFrame([{k: x.get(k) for k in cols} for x in rows])
        st.dataframe(bold_cols(tbl, ["Probability of profit %"]), hide_index=True, **STRETCH)
        downloads(tbl, "similar_setups", "ss_dl")
        st.caption("Entry = last close. SL = 75th-percentile adverse move of the analogs (floored at 1×, capped at 3× ATR). Target per the setting above. "
                   "Win rate / expectancy replay this exact entry-SL-target on all past bars with similarity ≥ threshold (SL checked before target, no costs).")
    else:
        st.info("No ticker has a similar-enough set-up right now. Lower the minimum similarity, the % move, or the minimum number of past moves.")
    if R["eps"]:
        with st.expander(f"Past episodes behind these set-ups ({len(R['eps'])})"):
            et = pd.DataFrame(R["eps"])
            st.dataframe(et, hide_index=True, **STRETCH)
            downloads(et, "similar_setups_past_episodes", "ss_dl2")
    if R["skips"]:
        with st.expander(f"{len(R['skips'])} ticker / direction combinations without a similar-enough set-up"):
            st.write("\n".join(R["skips"][:80]))
    if R["errs"]:
        with st.expander(f"{len(R['errs'])} tickers skipped (data problems)"):
            st.write("\n".join(R["errs"][:60]))
    if not rows:
        return
    labels = [f"{x['Ticker']} · {x['Direction']} · sim {x['Similarity %']:.0f}%" for x in rows]
    g1, g2 = st.columns([3, 1])
    mode = g2.radio("Charts", ["Choose", "One per ticker", "All"], key="ss_mode")
    if mode == "Choose":
        chosen = g1.multiselect("Rows to plot", labels, default=labels[:1], key="ss_choose")
        idxs = [labels.index(c_) for c_ in chosen if c_ in labels]
    elif mode == "One per ticker":
        seen, idxs = set(), []
        for i_, x in enumerate(rows):
            if x["Ticker"] not in seen:
                seen.add(x["Ticker"])
                idxs.append(i_)
    else:
        idxs = list(range(len(rows)))
    for i_, x in enumerate(rows):   # Word export covers every row, also those beyond the 25 drawn on screen
        fig_register(lambda x=x: ss_now_fig(R["data"][x["Ticker"]], R["tf"], x, f"{x['Ticker']} ({R['tf']}) - current set-up with entry / SL / target"),
                     f"ss_now_{i_}_{slug(x['Ticker'])}", f"{x['Ticker']} - {x['Direction']} · sim {x['Similarity %']:.0f}% · entry {x['Entry']:g} / SL {x['SL']:g} / target {x['Target']:g}")
    if len(idxs) > 25:
        st.warning(f"{len(idxs)} charts requested - drawing the first 25 on screen only (the Word export button below still includes all of them).")
    idxs = idxs[:25]
    st.markdown("🔔 **Watch live prices for the plotted set-ups** - alert when entry / SL / target is reached (needs Sound alerts ticked in the sidebar for the beep)")
    _wc = st.columns(3)
    watch = run_toggle("level watch", "ss_watch", box=_wc[0])
    wev = int(st.number_input("Watch every (s)", min_value=10, value=30, step=5, key="ss_watch_s")) if watch else 0
    for i_ in idxs:
        x = rows[i_]
        df = R["data"][x["Ticker"]]
        long_ = x["Direction"] == "Long"
        st.markdown(f"##### {'🟢' if long_ else '🔴'} {x['Ticker']} - {x['Direction']} · entry {x['Entry']:g} · SL {x['SL']:g} · target {x['Target']:g} "
                    f"(R:R {x['R:R']}, expectancy {x['Expectancy % / trade']}%/trade over {x['Similar bars tested']} similar bars)")
        st.markdown(f"**Probability of profit: {x['Probability of profit %']}%**" if x.get("Probability of profit %") is not None else "**Probability of profit: n/a**")
        st.caption(f"Set-up now: {x['Set-up now']}.  Past: {x['Past dates (IST)']}")
        plot(ss_now_fig(df, R["tf"], x, f"{x['Ticker']} ({R['tf']}) - current set-up with entry / SL / target"),
             f"ss_now_{i_}_{slug(x['Ticker'])}")
        plot(ss_hist_fig(df, R["tf"], x, R["P"]["H"]), f"ss_hist_{i_}_{slug(x['Ticker'])}")

    if watch and idxs:
        def watch_panel():
            wr = []
            prevs = st.session_state.setdefault("_ss_prev", {})
            for i_ in idxs[:12]:
                x = rows[i_]
                key = (x["Ticker"], x["Direction"], R["ts"])
                try:
                    d_, _, msg = fetch_series(x["Ticker"], R["tf"], cfg["source"], cfg["creds"], LIVE_SPAN_DAYS.get(R["tf"], 0))
                    if d_ is None or not len(d_):
                        wr.append({"Ticker": x["Ticker"], "Status": msg or "no data"})
                        continue
                    px = float(d_["close"].iloc[-1])
                except Exception as e:  # noqa
                    wr.append({"Ticker": x["Ticker"], "Status": f"{type(e).__name__}"})
                    continue
                hit = ss_watch_check(key, x["Ticker"], x["Direction"] == "Long", x["Entry"], x["SL"], x["Target"], px, prevs.get(key))
                prevs[key] = px
                wr.append({"Ticker": x["Ticker"], "Direction": x["Direction"], "Price now": round(px, 2), "To entry %": round((px / x["Entry"] - 1) * 100, 2),
                           "To SL %": round((px / x["SL"] - 1) * 100, 2), "To target %": round((px / x["Target"] - 1) * 100, 2),
                           "Reached": ", ".join(hit) or ", ".join(nm for (k_, nm) in st.session_state.get("_ss_fired", set()) if k_ == key) or "-",
                           "Checked": datetime.now().strftime("%H:%M:%S")})
            st.markdown("**Live level watch**")
            st.dataframe(pd.DataFrame(wr), hide_index=True, **STRETCH)
            alert_flush()
            if not st.session_state.get("sb_sound"):
                st.caption("Sound is off - tick '🔔 Play a sound…' in the sidebar to hear the alerts.")
        st.fragment(run_every=wev)(watch_panel)()
    st.caption("Statistical look-alike search on past price action - similar set-ups raise the odds but never guarantee the outcome. Educational, not investment advice.")


# ----------------------------------------------------------------------------
# Similar set-ups: walk-forward back-test + SL / target optimiser
# ----------------------------------------------------------------------------
def ss_wf_signals(df, tf, P):
    """Walk-forward signals: on every candle t (after a warm-up) repeat the tab's search using ONLY moves that were already complete at t
    (their look-forward window ended at or before t) and scale the features with the warm-up data only. A signal exists when enough
    different past moves (one per cluster, see ss_pick) look like candle t. -> (Ctx, [(t, side, SL %, target %, similarity, n_similar)], note)."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    X = Ctx(df, tf, 3)
    n, H, r = X.n, int(P["H"]), P["r"] / 100.0
    if n < max(250, H + 150):
        return X, [], f"only {n} candles (need ≥ {max(250, H + 150)})"
    F = ss_features(X)
    names = [k for k in P["feats"] if k in F and not (k.startswith("Volume") and not np.isfinite(F[k]).any())]
    if len(names) < 2:
        return X, [], "fewer than 2 usable features"
    M = np.column_stack([F[k] for k in names])
    ok = np.isfinite(M).all(axis=1)
    warm = int(max(150, 0.35 * n))
    if ok[:warm].sum() < 80:
        return X, [], "not enough indicator history in the warm-up"
    mu, sd = M[:warm][ok[:warm]].mean(0), M[:warm][ok[:warm]].std(0)
    sd[sd == 0] = 1.0
    Z = np.clip((M - mu) / sd, -4, 4)
    m = n - H
    Wh, Wl, c0 = swv(X.h[1:], H)[:m], swv(X.l[1:], H)[:m], X.c[:m]
    ar = np.arange(m)
    atr = np.asarray(X.atr(14), float)
    raw, MOVE, MAE = {}, {}, {}
    for side in P["dirs"]:
        up = side == "Up"
        if up:
            gain = Wh.max(1) / c0 - 1
            kr = np.argmax(Wh >= (c0 * (1 + r))[:, None], axis=1)
            mae = 1 - np.minimum.accumulate(Wl, axis=1)[ar, kr] / c0
        else:
            gain = 1 - Wl.min(1) / c0
            kr = np.argmax(Wl <= (c0 * (1 - r))[:, None], axis=1)
            mae = np.maximum.accumulate(Wh, axis=1)[ar, kr] / c0 - 1
        raw[side] = np.flatnonzero((gain >= r) & ok[:m])
        MOVE[side], MAE[side] = gain * 100, np.maximum(mae, 0) * 100
    buf = np.full(n, np.nan)
    sigs = []
    for t in range(warm, n - 2):
        if not ok[t] or not np.isfinite(atr[t]) or atr[t] <= 0:
            continue
        best = None
        for side in P["dirs"]:
            rw = raw[side]
            el = rw[:int(np.searchsorted(rw, t - H, side="right"))]
            if len(el) < P["min_n"]:
                continue
            sims = 100.0 * np.exp(-0.5 * (np.sqrt(((Z[el] - Z[t]) ** 2).mean(1)) / 0.8) ** 2)
            if sims.max() < P["thr"]:
                continue
            buf[el] = sims
            reps = ss_pick(el, buf, H)
            good = sorted([i for i in reps if buf[i] >= P["thr"]], key=lambda i: -buf[i])
            if len(good) < P["min_n"]:
                continue
            use = good[:int(P["kmax"])]
            atrp = float(atr[t] / X.c[t]) * 100
            slp = float(np.clip(np.percentile([MAE[side][i] for i in use], 75), max(atrp, 0.5), max(3 * atrp, 0.5)))
            mv = [MOVE[side][i] for i in use]
            tgt = {SS_TGT[0]: float(np.percentile(mv, 25)), SS_TGT[1]: float(np.median(mv))}.get(P["tgt_mode"], P["r"])
            tgt = max(tgt, P["r"])
            sc = float(np.mean([buf[i] for i in use]))
            if best is None or sc > best[4]:
                best = (t, 1 if side == "Up" else -1, slp, tgt, sc, len(good))
        if best:
            sigs.append(best)
    return X, sigs, ""


def ss_bt_run(X, sigs, cfg, sym, tf, H, fixed=None, hold=None):
    """Replay the signals one trade at a time (no overlap): entry at the NEXT candle's open, SL checked before target, exit after `hold` candles."""
    n, o, h, l, c, T = X.n, X.o, X.h, X.l, X.c, X.t
    sec = TF_MIN.get(tf, 1) * 60.0
    hold = int(hold or H)
    out, free = [], 0
    for (t, side, slp, tgt, sc, ng) in sigs:
        if t < free or t + 1 >= n:
            continue
        eb = t + 1
        e = float(o[eb])
        sl_, tg_ = (fixed if fixed else (slp, tgt))
        c2 = {**cfg, "sym": sym, "tf": tf, "sl_mode": "Custom points", "sl_pts": e * sl_ / 100.0, "tg_mode": "Custom points", "tg_pts": e * tg_ / 100.0,
              "sl_fb": True, "tg_fb": True, "scale": {"on": False}, "act": {"on": False}, "dur": {"on": False}, "prem_native": False}
        pos = open_pos(c2, side, e, X, t, T[eb])
        if pos is None:
            continue
        res = None
        for k in range(eb, min(n, eb + hold)):
            r_ = check_exit(pos, h[k], l[k], o[k])
            if r_:
                res = (r_[0], r_[1], k)
                break
            price_trails(pos, h[k], l[k], c2)
        if res is None:
            kx = min(n, eb + hold) - 1
            res = (c[kx], f"Time exit ({hold} candles)", kx)
        xp, why, kx = res
        rec = make_record(c2, pos, xp, T[kx], why, eb_time=T[eb], dur=(kx - eb + 1) * sec, ext=(float(h[kx]), float(l[kx])))
        rec.update({"Ticker": sym, "Direction": "Long" if side == 1 else "Short", "SL %": round(sl_, 3), "Target %": round(tg_, 3), "Similarity %": round(sc, 1),
                    "Similar past moves": ng})
        out.append(rec)
        free = kx
    return out


def ss_extra_metrics(tr):
    if tr is None or not len(tr):
        return {}
    return {"Highest profit (best trade ₹)": float(tr["Net PnL"].max()), "Lowest profit (worst trade ₹)": float(tr["Net PnL"].min()),
            "Avg highest profit reached (pts)": float(tr["Max Profit (pts)"].mean()), "Avg lowest profit reached (pts)": -float(tr["Max Loss (pts)"].mean()),
            "Best run-up in any trade (pts)": float(tr["Max Profit (pts)"].max()), "Deepest dip in any trade (pts)": -float(tr["Max Loss (pts)"].max())}


def ss_bt_pack(res_by_sym, cfg, hold_fn):
    tr = pd.DataFrame([x for v in res_by_sym for x in v])
    if len(tr):
        tr = tr.sort_values("Entry Time (IST)").reset_index(drop=True)
    return tr


def cb_ss_bt_apply(i):
    D = st.session_state.get("ss_bt_opt") or []
    if i >= len(D):
        return
    x = D[i]
    st.session_state.update({"ss_bt_lev": "Fixed % SL / target", "ss_bt_sl": float(x["SL %"]), "ss_bt_tg": float(x["Target %"]), "ss_bt_hold": int(x["Hold (candles)"])})
    st.session_state["_applied_msg"] = f"Back-test levels set: SL {x['SL %']}% / target {x['Target %']}% / hold {x['Hold (candles)']} candles. Run the back-test again to confirm."


def ss_backtest_ui(cfg):
    R = st.session_state.get("ss_res")
    if not R or not R.get("data"):
        return
    P, tf = R["P"], R["tf"]
    st.markdown("---")
    st.markdown("### 🧪 Back-test this similar-set-up strategy")
    st.caption("Walk-forward, no hindsight: on every candle after a 35% warm-up the search above is repeated using only moves that were **already complete** at that "
               "candle (one per cluster); when enough past moves look like it (same similarity / number / feature settings as your last search) a trade is taken at the "
               "**next candle's open**, with SL / target from those analogs (or fixed %), SL checked before target, exit after N candles at the latest. One trade at a time per "
               "ticker. Quantity, segment and costs come from the sidebar.")
    syms = list(R["data"])
    a = st.columns([3, 1.3, 1.3, 1.3])
    pick = a[0].multiselect("Tickers to back-test", syms, default=syms[:5], key="ss_bt_syms")
    lev = w_sel("SL / target", "ss_bt_lev", ["From the analogs (as in the table above)", "Fixed % SL / target"], "From the analogs (as in the table above)", box=a[1])
    fixed = None
    if lev.startswith("Fixed"):
        sl_ = w_num("SL %", "ss_bt_sl", 2.0, box=a[2], min_value=0.05, step=0.25)
        tg_ = w_num("Target %", "ss_bt_tg", 4.0, box=a[3], min_value=0.05, step=0.25)
        fixed = (float(sl_), float(tg_))
    hold = int(w_num("Max holding (candles)", "ss_bt_hold", int(P["H"]), min_value=1, box=st))
    if len(pick) > 15:
        st.warning("Many tickers - the walk-forward search is slow (a minute or more).")
    if st.button("▶ Run similar-set-up back-test", type="primary", key="ss_bt_run", disabled=not pick):
        sg, res, errs = {}, [], []
        prog = st.progress(0.0)
        for i, sym in enumerate(pick):
            prog.progress((i + 1) / len(pick), text=f"{sym} ({i + 1}/{len(pick)})")
            try:
                X, sigs, note = ss_wf_signals(R["data"][sym], tf, P)
            except Exception as e:  # noqa
                errs.append(f"{sym}: {type(e).__name__}: {e}")
                continue
            if note:
                errs.append(f"{sym}: {note}")
                continue
            sg[sym] = (X, sigs)
            res.append(ss_bt_run(X, sigs, cfg, sym, tf, int(P["H"]), fixed, hold))
        prog.empty()
        tr = ss_bt_pack(res, cfg, None)
        st.session_state["ss_bt"] = {"tr": tr, "m": compute_metrics(tr), "x": ss_extra_metrics(tr), "sg": sg, "errs": errs, "tf": tf, "H": int(P["H"]),
                                     "n_sig": {k: len(v[1]) for k, v in sg.items()}, "lev": lev, "hold": hold}
        st.session_state.pop("ss_bt_opt", None)
    B = st.session_state.get("ss_bt")
    if not B:
        return
    for e_ in B["errs"]:
        st.caption(f"⚠ {e_}")
    tr = B["tr"]
    if not len(tr):
        st.info(f"No trades: signals per ticker {B['n_sig']}. Lower the minimum similarity, the % move or the minimum number of past moves.")
        return
    st.markdown(f"**{len(tr)} trades** from signals {B['n_sig']} · {B['lev']} · max hold {B['hold']} candles")
    show_metrics(B["m"])
    st.markdown("##### Highest / lowest profit")
    x = B["x"]
    cs = st.columns(len(x))
    for c_, (k_, v_) in zip(cs, x.items()):
        c_.metric(k_, f"{v_:,.2f}")
    cols = ["Ticker", "Direction", "Entry Time (IST)", "Exit Time (IST)", "Entry Price", "Exit Price", "SL Price", "Target Price", "SL %", "Target %", "Points", "Return %",
            "Net Return %", "Qty", "PnL", "Charges", "Net PnL", "Highest Price", "Lowest Price", "Max Profit (pts)", "Max Loss (pts)", "Duration (s)", "Exit Reason",
            "Similarity %", "Similar past moves"]
    tt = tr[[c_ for c_ in cols if c_ in tr.columns]]
    st.dataframe(style_pnl(tt, ["Points", "PnL", "Net PnL"]), hide_index=True, **STRETCH)
    downloads(tt, "similar_setups_backtest", "ss_bt_dl")
    fg = go.Figure(go.Scatter(x=list(range(1, len(tr) + 1)), y=tr["Net PnL"].cumsum(), mode="lines+markers", line=dict(color="#26a69a", width=2), name="Cumulative net P&L"))
    fg.add_hline(y=0, line=dict(color="#888", width=1))
    fg.update_layout(template="plotly_dark", height=320, title="Cumulative net P&L by trade (all tickers, in time order)", xaxis_title="Trade #", yaxis_title="₹",
                     margin=dict(l=10, r=10, t=50, b=10))
    plot(brighten(fg), "ss_bt_eq")
    # ---- optimiser -------------------------------------------------------------------------------------------------
    st.markdown("##### Optimise SL / target / holding time")
    st.caption("Re-plays the SAME signals with a grid of fixed SL %, reward:risk and holding times, ranked by net P&L. In-sample - confirm on another period / ticker set.")
    ob = st.columns([1, 1, 2])
    mintr = int(ob[0].number_input("Min trades", min_value=1, value=max(3, len(tr) // 3), step=1, key="ss_bt_mint"))
    if ob[1].button("⚙ Optimise SL / target", key="ss_bt_optb"):
        import time as _t
        allsl = [s_[2] for v in B["sg"].values() for s_ in v[1]]
        s0 = float(np.median(allsl)) if allsl else 2.0
        rows, t0 = [], _t.time()
        prog = st.progress(0.0, text="Testing combinations…")
        grid = [(round(s0 * ms, 3), rr, hd) for ms in (0.5, 0.75, 1.0, 1.5, 2.0) for rr in (1.0, 1.5, 2.0, 3.0, 4.0)
                for hd in sorted({max(3, B["hold"] // 2), B["hold"], 2 * B["hold"]})]
        for gi, (slp, rr, hd) in enumerate(grid):
            if _t.time() - t0 > 90:
                break
            prog.progress((gi + 1) / len(grid))
            tt_ = ss_bt_pack([ss_bt_run(X_, sg_, cfg, sy_, B["tf"], B["H"], (slp, round(slp * rr, 3)), hd) for sy_, (X_, sg_) in B["sg"].items()], cfg, None)
            if len(tt_) < mintr:
                continue
            m_ = compute_metrics(tt_)
            ex_ = ss_extra_metrics(tt_)
            rows.append({"SL %": slp, "Target %": round(slp * rr, 3), "R:R": rr, "Hold (candles)": hd, "Trades": m_["Total trades"], "Accuracy %": m_["Accuracy %"],
                         "Net PnL": m_["PnL after charges"], "Profit factor": m_["Profit factor"], "Max DD": m_["Max drawdown"], "Expectancy": m_["Expectancy"],
                         "Highest profit (best trade ₹)": ex_["Highest profit (best trade ₹)"], "Lowest profit (worst trade ₹)": ex_["Lowest profit (worst trade ₹)"],
                         "Avg highest profit (pts)": ex_["Avg highest profit reached (pts)"], "Avg lowest profit (pts)": ex_["Avg lowest profit reached (pts)"]})
        prog.empty()
        rows.sort(key=lambda z: -z["Net PnL"])
        st.session_state["ss_bt_opt"] = rows[:15]
    O = st.session_state.get("ss_bt_opt")
    if O is not None:
        if not O:
            st.info("No combination kept enough trades - lower 'Min trades'.")
        else:
            st.dataframe(style_pnl(pd.DataFrame(O), ["Net PnL", "Expectancy", "Highest profit (best trade ₹)", "Lowest profit (worst trade ₹)"]), hide_index=True, **STRETCH)
            lab = {i_: f"SL {z['SL %']}% / T {z['Target %']}% / hold {z['Hold (candles)']} (net {z['Net PnL']:,.0f})" for i_, z in enumerate(O)}
            p1, p2 = st.columns([3, 1])
            pk = p1.selectbox("Use in the back-test", list(lab), format_func=lambda i_: lab[i_], key="ss_bt_pick")
            p2.button("⬅ Use these levels", on_click=cb_ss_bt_apply, args=(int(pk),), key="ss_bt_use")
            downloads(pd.DataFrame(O), "similar_setups_optimisation", "ss_bt_dl2")


def tab_similar(cfg):
    _tab_similar_body(cfg)
    ss_backtest_ui(cfg)


# ----------------------------------------------------------------------------
# Footprint tab: chart (candles + delta + cumulative delta + stacked imbalances + previous-day volume profile / HVN / LVN) + backtest + live
# ----------------------------------------------------------------------------
def fp_k(v):
    v = float(v)
    return f"{v / 1000:.1f}k" if abs(v) >= 1000 else f"{v:.0f}"


def fp_figure(df, X, P, fp, tf, show_bars=150, cells_n=0, prof_days=3, reset_cd=True, trades=None, title="", height=980, win=None, show_events=True, focus=None):
    from plotly.subplots import make_subplots
    n = X.n
    n1 = min(n, win[1] + 1) if win else n
    i0 = max(0, win[0]) if win else max(0, n - int(show_bars))
    idx = np.arange(i0, n1)
    lab = [fmt_ts(t_)[5:16] for t_ in X.t[i0:n1]]
    pos = {int(i): j for j, i in enumerate(idx)}
    _shp = []

    def _ashape(**kw):                                       # collected and added in one go (add_shape per rectangle is very slow)
        kw.pop("row", None), kw.pop("col", None)
        _shp.append(dict(kw, xref="x", yref="y"))

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[0.62, 0.2, 0.18],
                        subplot_titles=("Price · volume profile (previous day 09:15 → today 09:15) · stacked imbalances", "Buyers vs sellers & delta (◆ = delta flip)", "Cumulative delta"))
    op = 0.55 if cells_n else 1.0
    fig.add_trace(go.Candlestick(x=lab, open=X.o[i0:n1], high=X.h[i0:n1], low=X.l[i0:n1], close=X.c[i0:n1], name="Price", showlegend=False, whiskerwidth=0.5, opacity=op,
                                 increasing=dict(line=dict(color="#2ebd85", width=1), fillcolor="#2ebd85"),
                                 decreasing=dict(line=dict(color="#f6465d", width=1), fillcolor="#f6465d")), row=1, col=1)
    # --- volume profiles (one per day, drawn from that day's first candle) -------------------------------------------------
    days = [d_ for d_ in dict.fromkeys(X.dates[i0:n1]) if d_ in fp["prof"]][-int(prof_days):]
    for d_ in days:
        ii = [i for i in idx if X.dates[i] == d_]
        if not ii:
            continue
        s_, e_ = pos[ii[0]], pos[ii[-1]]
        pr = fp["prof"][d_]
        wmax = max(5.0, 0.35 * (e_ - s_ + 1))
        pm = float(pr["prof"].max())
        hv, lv = np.asarray(pr["hvn"]), np.asarray(pr["lvn"])
        for j in range(len(pr["prof"])):
            lo_, hi_ = pr["edges"][j], pr["edges"][j + 1]
            mid = pr["mid"][j]
            col = "rgba(255,215,0,0.55)" if abs(mid - pr["poc"]) < 1e-9 else \
                  "rgba(255,152,0,0.55)" if len(lv) and np.min(np.abs(lv - mid)) <= (hi_ - lo_) / 1.5 else \
                  "rgba(66,165,245,0.45)" if len(hv) and np.min(np.abs(hv - mid)) <= (hi_ - lo_) / 1.5 else "rgba(150,160,180,0.22)"
            _ashape(type="rect", x0=s_ - 0.5, x1=s_ - 0.5 + wmax * float(pr["prof"][j]) / pm, y0=lo_, y1=hi_, fillcolor=col, line=dict(width=0), layer="below",
                          row=1, col=1)
        xl = [lab[s_], lab[e_]]
        for lvl, nm, colr, dash, w_ in [(pr["poc"], "POC", "#ffd700", "solid", 1.6), (pr["vah"], "VAH", "#ffd700", "dot", 1), (pr["val"], "VAL", "#ffd700", "dot", 1)] + \
                [(v_, "HVN", "#42a5f5", "solid", 1.2) for v_ in pr["hvn"]] + [(v_, "LVN", "#ff9800", "dash", 1.6) for v_ in pr["lvn"]]:
            fig.add_trace(go.Scatter(x=xl, y=[lvl, lvl], mode="lines+text", line=dict(color=colr, width=w_, dash=dash), text=["", f"{nm} {lvl:,.1f}"], textposition="middle left",
                                     textfont=dict(color=colr, size=11), showlegend=False, hovertemplate=f"{nm} {lvl:,.2f}<extra></extra>"), row=1, col=1)
    # --- stacked imbalances (and single ones when cell view is on) ---------------------------------------------------------
    bx, by, sx, sy = [], [], [], []
    for i in idx:
        for side, plo, phi in fp["imb"]["stacks"][i]:
            (bx if side == "buy" else sx).extend([lab[pos[i]]] * 2)
            (by if side == "buy" else sy).extend([plo + (phi - plo) * 0.25, plo + (phi - plo) * 0.75])
    if bx:
        fig.add_trace(go.Scatter(x=bx, y=by, mode="markers", name="Stacked buy imbalance", marker=dict(symbol="square", size=7, color="#00e676", line=dict(width=1, color="#003d1a"))), row=1, col=1)
    if sx:
        fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", name="Stacked sell imbalance", marker=dict(symbol="square", size=7, color="#ff1744", line=dict(width=1, color="#4a0010"))), row=1, col=1)
    # --- footprint numbers (bid × ask) for the last N candles ---------------------------------------------------------------
    if cells_n:
        cx, cy, ct, ix, iy, it, jx, jy, jt = [], [], [], [], [], [], [], [], []
        step, kL = fp["cells"]["step"], fp["cells"]["kL"]
        for i in idx[-int(cells_n):]:
            b, s = fp["cells"]["buys"][i], fp["cells"]["sells"][i]
            ap, bp = fp["imb"]["pts"][i]
            for j in range(len(b)):
                y = (kL[i] + j + 0.5) * step
                txt = f"{fp_k(s[j])}×{fp_k(b[j])}"
                if any(abs(y - q) < step * 0.01 for q in ap):
                    ix.append(lab[pos[i]]); iy.append(y); it.append(txt)
                elif any(abs(y - q) < step * 0.01 for q in bp):
                    jx.append(lab[pos[i]]); jy.append(y); jt.append(txt)
                else:
                    cx.append(lab[pos[i]]); cy.append(y); ct.append(txt)
        for xx, yy, tt, colr, nm in ((cx, cy, ct, "#cfd8e3", "bid × ask"), (ix, iy, it, "#00e676", "ask imbalance"), (jx, jy, jt, "#ff5252", "bid imbalance")):
            if xx:
                fig.add_trace(go.Scatter(x=xx, y=yy, mode="text", text=tt, textfont=dict(size=9, color=colr), name=nm, showlegend=False, hoverinfo="skip"), row=1, col=1)
    # --- setups (near LVN → flip candle → entry) -----------------------------------------------------------------------------
    for e in (fp["events"] if show_events else []):
        if e["entry"] < i0 or e["flip"] < i0 - 1 or e["entry"] >= n1:
            continue
        f_, k_ = pos.get(e["flip"], 0), pos.get(e["entry"], 0)
        _ashape(type="rect", x0=f_ - 0.45, x1=k_ + 0.45, y0=e["lo"], y1=e["hi"], line=dict(color="#ffee58", width=1, dash="dot"), fillcolor="rgba(255,238,88,0.08)", row=1, col=1)
        up = e["side"] == 1
        fig.add_trace(go.Scatter(x=[lab[k_]], y=[e["px"]], mode="markers", showlegend=False, marker=dict(symbol="triangle-up" if up else "triangle-down", size=13,
                                 color="#00e676" if up else "#ff1744", line=dict(width=1, color="#fff")),
                                 hovertemplate=f"{'LONG' if up else 'SHORT'} {e['px']:,.2f}<br>SL {e['sl']:,.2f}<br>LVN {e['lvn']:,.2f}<br>flip delta {e['flip_delta']:,.0f}<extra></extra>"), row=1, col=1)
        if np.isfinite(e["sl"]):
            fig.add_trace(go.Scatter(x=[lab[k_]], y=[e["sl"]], mode="markers", showlegend=False, marker=dict(symbol="x", size=9, color="#ff5252"), hovertemplate=f"SL {e['sl']:,.2f}<extra></extra>"), row=1, col=1)
    if focus is not None and focus["entry"] < n1:       # single-setup view: entry / SL / target / LVN lines
        e = focus
        rr = float(P.get("rr", 2.0)) if P.get("auto") and P.get("rr_on", True) else None
        lines = [(e["lvn"], "LVN", "#ff9800"), (e["px"], "Entry", "#ffffff")]
        if np.isfinite(e["sl"]):
            lines.append((e["sl"], "SL", "#ff5252"))
            if rr:
                lines.append((e["px"] + e["side"] * rr * abs(e["px"] - e["sl"]), f"Target 1:{rr:g}", "#00e676"))
        for yv, nm, colr in lines:
            fig.add_trace(go.Scatter(x=[lab[0], lab[-1]], y=[yv, yv], mode="lines+text", line=dict(color=colr, width=1.3, dash="dash"), text=["", f"{nm} {yv:,.2f}"],
                                     textposition="top left", textfont=dict(color=colr, size=12), showlegend=False, hoverinfo="skip"), row=1, col=1)
    if trades is not None and len(trades):
        lset = set(lab)
        ent = [(str(t_["Entry Time (IST)"])[5:16], t_["Entry Price"], t_["Side"]) for _, t_ in trades.iterrows() if str(t_["Entry Time (IST)"])[5:16] in lset]
        ext = [(str(t_["Exit Time (IST)"])[5:16], t_["Exit Price"], f"{t_['Exit Reason']} {t_['Points']:+.1f}") for _, t_ in trades.iterrows() if str(t_["Exit Time (IST)"])[5:16] in lset]
        if ent:
            fig.add_trace(go.Scatter(x=[a for a, _, _ in ent], y=[b for _, b, _ in ent], mode="markers", name="Backtest entry",
                                     marker=dict(symbol=["triangle-up" if "LONG" in str(c_).upper() or "BUY" in str(c_).upper() else "triangle-down" for _, _, c_ in ent], size=11, color="#ffffff", line=dict(width=1, color="#000"))), row=1, col=1)
        if ext:
            fig.add_trace(go.Scatter(x=[a for a, _, _ in ext], y=[b for _, b, _ in ext], mode="markers", name="Backtest exit", text=[c_ for _, _, c_ in ext],
                                     marker=dict(symbol="circle", size=8, color="#ffa726", line=dict(width=1, color="#000")), hovertemplate="%{text}<extra></extra>"), row=1, col=1)
    # --- delta panels ---------------------------------------------------------------------------------------------------------
    c_ = fp["cells"]
    fig.add_trace(go.Bar(x=lab, y=c_["btot"][i0:n1], name="Buyers (ask)", marker_color="rgba(0,230,118,0.55)", marker_line_width=0), row=2, col=1)
    fig.add_trace(go.Bar(x=lab, y=-c_["stot"][i0:n1], name="Sellers (bid)", marker_color="rgba(255,82,82,0.55)", marker_line_width=0), row=2, col=1)
    dl = c_["delta"][i0:n1]
    fig.add_trace(go.Scatter(x=lab, y=dl, mode="lines+markers", name="Delta", line=dict(color="#ffffff", width=1.2), marker=dict(size=4, color=np.where(dl >= 0, "#00e676", "#ff5252"))), row=2, col=1)
    fl = np.flatnonzero(fp["flip"][i0:n1])
    if len(fl):
        fig.add_trace(go.Scatter(x=[lab[j] for j in fl], y=dl[fl], mode="markers", name="Delta flip", marker=dict(symbol="diamond", size=11, color="#ffee58", line=dict(width=1, color="#000"))), row=2, col=1)
    cd = pd.Series(c_["delta"]).groupby(X.dates).cumsum().to_numpy() if reset_cd else np.cumsum(c_["delta"])
    fig.add_trace(go.Scatter(x=lab, y=cd[i0:n1], mode="lines", name="Cumulative delta", line=dict(color="#4dd0e1", width=2), fill="tozeroy", fillcolor="rgba(77,208,225,0.12)"), row=3, col=1)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", height=height, title=dict(text=title, font=dict(size=16)),
                      margin=dict(l=10, r=10, t=120, b=10), barmode="relative", legend=dict(orientation="h", y=1.075, x=0, font=dict(size=12)), xaxis_rangeslider_visible=False,
                      font=dict(size=12))
    fig.update_xaxes(type="category", nticks=10, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(side="right", gridcolor="rgba(255,255,255,0.05)")
    if win:      # zoomed single-setup view: scale the price axis to the candles (and the trade levels), not to the whole profile
        lo_, hi_ = float(X.l[i0:n1].min()), float(X.h[i0:n1].max())
        if focus is not None:
            for v_ in (focus["sl"], focus["px"]):
                if np.isfinite(v_):
                    lo_, hi_ = min(lo_, v_), max(hi_, v_)
        pad = (hi_ - lo_) * 0.12 or 1.0
        fig.update_yaxes(range=[lo_ - pad, hi_ + pad], row=1, col=1)
    fig.update_layout(shapes=list(fig.layout.shapes) + _shp)
    return brighten(fig)


def fp_setup_charts(df, X, P, fp, tf, key, max_n=10, picker=True):
    """One separate, zoomed chart per setup (LVN touch → flip candle → entry), newest first, with bid × ask numbers."""
    ev = fp["events"]
    if not ev:
        st.info("No setups yet.")
        return
    order = list(range(len(ev) - 1, -1, -1))
    n_show = min(len(order), int(max_n))
    for r_, j in enumerate(order[:n_show]):
        e = ev[j]
        i0, i1 = max(0, e["near"] - 8), min(X.n - 1, e["entry"] + 12)
        up = e["side"] == 1
        st.markdown(f"##### {'🟢 LONG' if up else '🔴 SHORT'} setup #{j + 1} · LVN {e['lvn']:,.2f} · flip candle {fmt_ts(X.t[e['flip']])} (delta {e['flip_delta']:+,.0f}) · entry {e['px']:,.2f}"
                    + (f" · SL {e['sl']:,.2f}" if np.isfinite(e["sl"]) else ""))
        plot(fp_figure(df, X, P, fp, tf, cells_n=i1 - i0 + 1, prof_days=1, win=(i0, i1), show_events=True, focus=e, height=760,
                       title=f"{('LONG' if up else 'SHORT')} setup #{j + 1} - {fmt_ts(X.t[e['entry']])}"), f"{key}_{j}")
    if len(order) > n_show:
        st.caption(f"Showing the latest {n_show} of {len(order)} setups - raise the number above to see more (the Word export button below still takes all charts shown).")


FP_SL_OPTS = ["Candle based (flip / previous candle) - fixed", "Candle based + trail by points", "Candle based + trail behind previous candle",
              "Fixed points", "Trailing points", "ATR based", "Trailing previous swing low / high"]
FP_TG_OPTS = ["Reward : risk of the SL (1:2 default)", "Absolute points", "Up to the current swing high / low (next pivot)", "Trailing target (points, display only)",
              "ATR based", "No target"]


def fp_cfg(cfg, sym, tf, per, P, ui):
    """Sidebar cfg + this tab's ticker / timeframe / footprint parameters / SL and target choices."""
    c = copy.deepcopy(cfg)
    P = dict(P)
    slm, tgm = ui["sl"], ui["tg"]
    P["auto"] = slm in FP_SL_OPTS[:3]
    P["rr_on"] = tgm == FP_TG_OPTS[0]
    P["rr"] = float(ui["rr"])
    c.update(sym=sym, tf=tf, period=per, strategy=FP_NAME)
    c["sp"] = {**c["sp"], FP_NAME: P}
    c["sl_pts"], c["tg_pts"] = float(ui["sl_pts"]), float(ui["tg_pts"])
    c["sl_mode"] = {FP_SL_OPTS[0]: "Custom points", FP_SL_OPTS[1]: "Trailing SL (points)", FP_SL_OPTS[2]: "Trailing previous candle low/high",
                    FP_SL_OPTS[3]: "Custom points", FP_SL_OPTS[4]: "Trailing SL (points)", FP_SL_OPTS[5]: "ATR based SL",
                    FP_SL_OPTS[6]: "Trailing previous swing low/high"}[slm]
    c["tg_mode"] = {FP_TG_OPTS[0]: "Risk reward", FP_TG_OPTS[1]: "Custom points", FP_TG_OPTS[2]: "Structure target (next pivot level)",
                    FP_TG_OPTS[3]: "Trailing target (display only)", FP_TG_OPTS[4]: "ATR based target", FP_TG_OPTS[5]: "No target"}[tgm]
    c["tg_rr"] = float(ui["rr"])
    c["sl_atr_mult"], c["tg_atr_mult"] = float(ui["sl_atr"]), float(ui["tg_atr"])
    return c


def fp_live_panel():
    """Read-only status of the shared live engine when it runs the footprint strategy (the Live tab's fragment does the ticking)."""
    st.session_state["_grp"] = "Footprint"
    L = live_state()
    cfg = L["cfg"]
    mine = bool(cfg and cfg["strategy"] == FP_NAME)
    pos, ltp = L["pos"], L["ltp"]
    if L["running"] and not mine:
        st.warning(f"The live engine is running **{cfg['strategy']}** on {cfg['sym']} - stop it in the Live tab before starting the footprint strategy (one live session at a time).")
        return
    if L["running"] and pos:
        st.success(f"🟢 **POSITION ACTIVE - {reco(pos['side'], cfg['segment'])}** · entered {fmt_ts(pos['t_entry'])} IST")
    elif L["running"]:
        st.info("🔵 **Running - no open position, waiting for a footprint signal**")
    else:
        st.warning("⏹ **Stopped** - press Start to trade the footprint strategy live")
    if L["err"]:
        st.error(L["err"])
    if ltp is None or not mine:
        st.caption("No live data yet.")
        return
    c = st.columns(5)
    c[0].metric("LTP", _nz(ltp))
    if pos:
        g, pts = pos_pnl(pos, ltp)
        c[1].metric("Entry", _nz(pos["entry"]))
        c[2].metric("Stop-loss", "-" if pos["sl"] is None else _nz(pos["sl"]))
        c[3].metric("Target", "-" if pos["tgt"] is None else _nz(pos["tgt"]))
        c[4].markdown(pnl_md("Live PnL", float(g)) + f"  \n{pts:+,.2f} pts")
    v = L.get("view")
    if v is not None and len(v["df"]) > 30:
        try:
            Pf = cfg["sp"][FP_NAME]
            d_ = v["df"]
            Xl = Ctx(d_, cfg["tf"], cfg["swing_k"])
            fpl = fp_prepare(Xl, Pf)
            st.markdown(f"**Footprint status:** {fpl['status']}")
            plot(fp_figure(d_, Xl, Pf, fpl, cfg["tf"], show_bars=120, cells_n=0, prof_days=2, show_events=False, title=f"{cfg['sym']} ({cfg['tf']}) live footprint", height=820), "fp_live_chart")
            if fpl["events"]:
                st.markdown("**Latest setups (one chart each)**")
                fp_setup_charts(d_, Xl, Pf, fpl, cfg["tf"], "fp_live_set", max_n=2)
        except Exception as e:  # noqa
            st.caption(f"live chart unavailable ({type(e).__name__}: {e})")
    tr = [t for t in L["trades"] if t.get("Strategy") == FP_NAME]
    if tr:
        t_ = pd.DataFrame(tr)
        st.dataframe(style_pnl(t_[[c_ for c_ in ["Entry Time (IST)", "Exit Time (IST)", "Recommendation", "Entry Price", "Exit Price", "Points", "Net PnL", "Exit Reason"] if c_ in t_.columns]].iloc[::-1],
                               ["Points", "Net PnL"]), hide_index=True, **STRETCH)
    if L["log"]:
        with st.expander("Log"):
            st.code("\n".join(L["log"][-15:]))


def tab_footprint(cfg):
    st.subheader("🦶 Footprint strategy - delta flip at a low-volume node")
    st.caption("Looks for price coming **near an LVN** (low-volume node of the previous-day profile, 09:15 → 09:15), then a **delta flip** candle (by N× average or an absolute "
               "value); the flip candle's high / low is marked and the trade is taken when price crosses it, with the SL below / above that candle (or the one before). "
               "⚠ Yahoo / Dhan history has **no tick or bid-ask data**, so buyers / sellers per price are **estimated from each candle's OHLCV** (up-legs = buying, "
               "down-legs = selling). It is a good proxy for studying the idea, not a true footprint; indices have no volume on Yahoo, so a range-based proxy is used there "
               "(prefer the N× mode, or a futures / stock ticker with real volume).")
    sym, _lab = ticker_single("fp")
    a = st.columns(5)
    tf = w_sel("Timeframe", "fp_tf", ["1m", "3m", "5m", "15m", "1h"], "5m", box=a[0])
    per = w_sel("Period", "fp_per", TF_PERIODS[tf], TF_DEFAULT_PERIOD[tf], box=a[1])
    show_bars = w_num("Candles to plot", "fp_bars", 150, box=a[2], min_value=30, step=10)
    cells_n = w_num("Show bid × ask numbers on the last N candles (0 = off)", "fp_cells", 0, box=a[3], min_value=0, step=5)
    prof_days = w_num("Volume-profile days drawn", "fp_pd", 3, box=a[4], min_value=1, max_value=20)
    o2 = st.columns(3)
    reset_cd = o2[0].checkbox("Reset cumulative delta every day", value=True, key="fp_resetcd")
    mark_ev = o2[1].checkbox("Also mark setups on the main chart", value=False, key="fp_markev", help="Off by default - every setup gets its own chart below.")
    n_setups = int(o2[2].number_input("Setup charts to show (newest first)", min_value=1, max_value=200, value=10, step=5, key="fp_nsetup"))
    sch = {k[0]: k for k in FP_SCHEMA}
    pick = lambda keys: [sch[k] for k in keys]
    with st.expander("Delta flip, volume profile and LVN / HVN", expanded=True):
        g = st.columns(3)
        P = render_params("fptab", pick(["flip_mode", "nx", "dabs", "avg_len"]), box=g[0])
        P.update(render_params("fptab", pick(["measure", "bins", "sess", "tol", "wait"]), box=g[1]))
        P.update(render_params("fptab", pick(["hvn_pct", "lvn_pct"]), box=g[2]))
    with st.expander("Footprint / imbalance settings"):
        g = st.columns(5)
        P.update(render_params("fptab", pick(["imb", "minfrac", "stack", "need_stack", "step"]), box=g[0]))
    with st.expander("Entry, stop-loss and targets (all configurable)", expanded=True):
        g = st.columns(4)
        P.update(render_params("fptab", pick(["trig", "dirrule"]), box=g[0]))
        P.update(render_params("fptab", pick(["valid", "buf"]), box=g[1]))
        P.update(render_params("fptab", pick(["slbase", "slbuf"]), box=g[2]))
        ui = {}
        h = st.columns(4)
        ui["sl"] = w_sel("Stop-loss type", "fp_slm", FP_SL_OPTS, FP_SL_OPTS[0], box=h[0])
        ui["tg"] = w_sel("Target type", "fp_tgm", FP_TG_OPTS, FP_TG_OPTS[0], box=h[1])
        ui["rr"] = w_num("Reward : risk (1:2 → 2)", "fp_rr", 2.0, box=h[2], min_value=0.1, step=0.5)
        ui["sl_pts"] = w_num("SL / trail points", "fp_slp", 20.0, box=h[3], min_value=0.05, step=1.0)
        h2 = st.columns(4)
        ui["tg_pts"] = w_num("Target points", "fp_tgp", 40.0, box=h2[0], min_value=0.05, step=1.0)
        ui["sl_atr"] = w_num("ATR SL multiple", "fp_sla", 1.5, box=h2[1], min_value=0.1, step=0.25)
        ui["tg_atr"] = w_num("ATR target multiple", "fp_tga", 3.0, box=h2[2], min_value=0.1, step=0.25)
        h2[3].caption("Quantity, segment, costs and Dhan orders come from the sidebar.")
    P.update(dict(auto=True, rr_on=True, rr=float(ui["rr"])))
    cfg2 = fp_cfg(cfg, sym, tf, per, P, ui)
    df, _ex, start, msg = load_for(cfg, sym, tf, per)
    if df is None:
        st.error(f"{sym}: {msg}")
        return
    X = Ctx(df, tf, cfg["swing_k"])
    fp = fp_prepare(X, cfg2["sp"][FP_NAME])
    if fp["proxy"]:
        st.warning("No volume in this data (typical for indices on Yahoo) - using candle range as a volume proxy. Absolute delta values are not meaningful; use the N× mode.")
    if TF_MIN.get(tf, 1) >= 1440:
        st.info("The previous-day volume profile needs an intraday timeframe.")
    ev = fp["events"]
    c = st.columns(5)
    c[0].metric("Candles", f"{X.n:,}")
    c[1].metric("Setups found", len(ev))
    c[2].metric("Delta flips", int(fp["flip"].sum()))
    c[3].metric("Stacked imbalances", int(fp["imb"]["nbuy"].sum() + fp["imb"]["nsell"].sum()))
    c[4].metric("Footprint step", f"{fp['step']:g}")
    st.markdown(f"**Now:** {fp['status']}")
    bt = st.session_state.get("fp_bt")
    tr_show = bt["tr"] if bt and bt.get("key") == (sym, tf, per) and len(bt["tr"]) else None
    plot(fp_figure(df, X, cfg2["sp"][FP_NAME], fp, tf, show_bars=int(show_bars), cells_n=int(cells_n), prof_days=int(prof_days), reset_cd=reset_cd, trades=tr_show, show_events=mark_ev,
                   title=f"{sym} ({tf}) - footprint, delta and volume profile"), "fp_chart", ns="fp_", sym=sym, df=df, tf=tf, k=cfg["swing_k"])
    if ev:
        rows = []
        for e in ev:
            rows.append({"LVN touched (IST)": fmt_ts(X.t[e["near"]]), "LVN price": round(e["lvn"], 2), "Flip candle (IST)": fmt_ts(X.t[e["flip"]]), "Flip delta": round(e["flip_delta"]),
                         "Flip high": round(e["hi"], 2), "Flip low": round(e["lo"], 2), "Entry candle (IST)": fmt_ts(X.t[e["entry"]]), "Side": "LONG" if e["side"] == 1 else "SHORT",
                         "Entry": round(e["px"], 2), "SL": None if not np.isfinite(e["sl"]) else round(e["sl"], 2)})
        with st.expander(f"Setups found ({len(rows)})"):
            t_ = pd.DataFrame(rows).iloc[::-1]
            st.dataframe(t_, hide_index=True, **STRETCH)
            downloads(t_, "footprint_setups", "fp_dl")
    st.markdown("#### 🔎 Setups, one chart each")
    fp_setup_charts(df, X, cfg2["sp"][FP_NAME], fp, tf, "fp_set", max_n=n_setups)
    st.markdown("#### 🧪 Backtest this footprint strategy")
    if st.button("▶ Run footprint backtest", type="primary", key="fp_bt_run"):
        with st.spinner("Back-testing…"):
            r = run_backtest(cfg2)
        r["key"] = (sym, tf, per)
        st.session_state["fp_bt"] = r
        st.rerun()
    if bt and bt.get("key") == (sym, tf, per) and "error" not in bt:
        m = bt["m"]
        st.dataframe(pd.DataFrame([cfg_summary(bt["cfg"])]), hide_index=True, **STRETCH)
        if m["Total trades"]:
            st.markdown(f"**Probability of profit (historical win rate of this setup): {m['Accuracy %']:.1f}%** · {m['Winning trades']} winners of {m['Total trades']} trades")
        show_metrics(m)
        if len(bt["tr"]):
            cols = ["Entry Time (IST)", "Exit Time (IST)", "Recommendation", "Entry Price", "SL Price", "Target Price", "Exit Price", "Points", "Net PnL", "Exit Reason"]
            t_ = bt["tr"][[c_ for c_ in cols if c_ in bt["tr"].columns]]
            st.dataframe(style_pnl(t_, ["Points", "Net PnL"]), hide_index=True, **STRETCH)
            downloads(bt["tr"], "footprint_backtest_trades", "fp_bt_dl")
        else:
            st.info("No trades - widen the period, lower the delta threshold or raise the LVN distance.")
    elif bt and "error" in bt:
        st.error(bt["error"])
    st.markdown("#### 📡 Live trading with the footprint strategy")
    st.caption("Uses the platform's shared live engine (one live session at a time): trades, SL / target handling, Dhan orders and alerts work exactly as in the Live tab, "
               "and the trades also appear in Trade history.")
    L = live_state()
    b1, b2, b3 = st.columns(3)
    b1.button("▶ Start", type="primary", on_click=cb_start, args=(cfg2,), disabled=L["running"], key="fp_lv_start")
    b2.button("⏹ Stop (square off & stop)", on_click=cb_stop, disabled=not L["running"], key="fp_lv_stop")
    b3.button("✖ Manual square-off", on_click=cb_square, disabled=not (L["running"] and live_positions(L)), key="fp_lv_sq")
    st.fragment(run_every=LIVE_REFRESH_SEC if L["running"] else None)(fp_live_panel)()



# ----------------------------------------------------------------------------
# OI & IV option-chain tab: open interest, change in OI %, IV and change in IV by strike (start / stop polling)
# ----------------------------------------------------------------------------
def oc_state():
    return st.session_state.setdefault("oc", {"running": False, "hist": [], "cur": None, "spot": None, "ts": None, "msg": "", "sym": None, "expiry": None, "n": 0})


def cb_oc_start():
    o = oc_state()
    o.update(running=True, hist=[], cur=None, msg="started", n=0)


def cb_oc_stop():
    oc_state()["running"] = False


def oc_demo(spot, step, n):
    """Synthetic option chain that drifts a little at every poll (DEMO mode, no broker needed)."""
    rng = np.random.default_rng(7)
    atm = round(spot / step) * step
    rows = []
    for j in range(-25, 26):
        k = atm + j * step
        for side in ("CE", "PE"):
            base = 900000 * np.exp(-abs(j) / 9) * (1.3 if (side == "CE" and j > 0) or (side == "PE" and j < 0) else 0.7) * (0.8 + 0.4 * rng.random())
            drift = np.random.default_rng(1000 * (j + 30) + (side == "PE") + 7919 * n).normal(0, 0.012) * n ** 0.5
            oi = max(base * (1 + drift), 1000.0)
            prev = base * (0.9 + 0.2 * rng.random())
            iv = 11 + 0.18 * abs(j) + (0.6 if side == "PE" else 0) + np.random.default_rng(55 * (j + 30) + n).normal(0, 0.12) * n ** 0.5
            dist = (k - spot) * (1 if side == "CE" else -1)
            rows.append({"strike": float(k), "side": side, "ltp": max(spot * 0.004 * np.exp(-max(dist, 0) / (step * 6)) + max(-dist, 0), 0.5), "oi": float(oi), "prev_oi": float(prev),
                         "vol": float(oi * 0.2), "iv": float(iv), "gamma": 0.0, "delta": 0.0, "secid": ""})
    return float(spot), pd.DataFrame(rows)


def oc_baseline(o, mode, mins):
    """Frame to compare the current chain with (or None)."""
    h = o["hist"]
    if mode.startswith("Previous snapshot"):
        return h[-2][1] if len(h) >= 2 else None
    if mode.startswith("Since start"):
        return h[0][1] if len(h) >= 2 else None
    if mode.startswith("N minutes"):
        if len(h) < 2:
            return None
        now = h[-1][0]
        best = None
        for t, d in h[:-1]:
            if (now - t).total_seconds() >= mins * 60:
                best = d
        return best if best is not None else h[0][1]
    return None


def oc_table(cur, base, mode, base_iv=None):
    """Wide frame per strike: oi, oi_chg, oi_pct, iv, iv_chg for CE and PE."""
    out = []
    for side in ("CE", "PE"):
        d = cur[cur["side"] == side].set_index("strike").sort_index()
        if mode.startswith("Previous day"):
            b_oi = d["prev_oi"]
            if base_iv is not None:      # no previous-day IV exists, so IV change is vs the first snapshot of this session
                bi = base_iv[base_iv["side"] == side].set_index("strike")
                b_iv = d.index.map(bi["iv"]).to_series(index=d.index)
            else:
                b_iv = pd.Series(np.nan, index=d.index)
        elif base is not None:
            b = base[base["side"] == side].set_index("strike")
            b_oi, b_iv = d.index.map(b["oi"]).to_series(index=d.index), d.index.map(b["iv"]).to_series(index=d.index)
        else:
            b_oi = pd.Series(np.nan, index=d.index)
            b_iv = pd.Series(np.nan, index=d.index)
        t = pd.DataFrame({f"{side}_oi": d["oi"], f"{side}_chg": d["oi"] - b_oi, f"{side}_pct": np.where(b_oi > 0, (d["oi"] / b_oi - 1) * 100, np.nan),
                          f"{side}_iv": d["iv"], f"{side}_ivchg": d["iv"] - b_iv, f"{side}_ltp": d["ltp"]})
        out.append(t)
    return out[0].join(out[1], how="outer").reset_index()


def oc_figure(w, spot, atm, title):
    from plotly.subplots import make_subplots
    ks = w["strike"].to_numpy(float)
    stp = float(np.median(np.diff(ks))) if len(ks) > 1 else 1.0
    bw = stp * 0.34
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.012, column_widths=[0.26, 0.26, 0.24, 0.24],
                        subplot_titles=("OI  (CALL ◀ ▶ PUT)", "OI change %", "IV %", "IV change"))
    GREEN, RED, UP, DN = "#26d07c", "#ff5470", "#00e676", "#ff1744"

    def bars(col, x, color, text, row_col, name, show=False):
        fig.add_trace(go.Bar(y=ks, x=x, orientation="h", width=bw, marker=dict(color=color, line=dict(width=0)), text=text, textposition="outside", cliponaxis=False,
                             textfont=dict(size=13, color="#e8eef8"), name=name, showlegend=show, hovertemplate="%{y:,.0f}  " + name + ": %{text}<extra></extra>"), row=1, col=col)
    # 1: OI
    bars(1, -w["CE_oi"].fillna(0), RED, [fp_k(v) if np.isfinite(v) else "" for v in w["CE_oi"]], 1, "Call OI", True)
    bars(1, w["PE_oi"].fillna(0), GREEN, [fp_k(v) if np.isfinite(v) else "" for v in w["PE_oi"]], 1, "Put OI", True)

    def chg_col(col, pe, ce, pe_t, ce_t):
        for ser, sign, txt in ((ce, -1, ce_t), (pe, 1, pe_t)):          # CALL on the left, PUT on the right
            v = ser.fillna(0).to_numpy(float)
            bars(col, sign * np.abs(v), [UP if x > 0 else DN if x < 0 else "#8b95a7" for x in v], txt, col, "CE" if sign < 0 else "PE")
    sgn = lambda v, f: ("" if not np.isfinite(v) else f(v))
    chg_col(2, w["PE_pct"], w["CE_pct"],
            [sgn(p, lambda v: f"{v:+.1f}%") + sgn(c_, lambda v: f" ({fp_k(v)})") for p, c_ in zip(w["PE_pct"], w["PE_chg"])],
            [sgn(p, lambda v: f"{v:+.1f}%") + sgn(c_, lambda v: f" ({fp_k(v)})") for p, c_ in zip(w["CE_pct"], w["CE_chg"])])
    bars(3, -w["CE_iv"].fillna(0), RED, [sgn(v, lambda x: f"{x:.1f}") for v in w["CE_iv"]], 3, "Call IV")
    bars(3, w["PE_iv"].fillna(0), GREEN, [sgn(v, lambda x: f"{x:.1f}") for v in w["PE_iv"]], 3, "Put IV")
    chg_col(4, w["PE_ivchg"], w["CE_ivchg"], [sgn(v, lambda x: f"{x:+.2f}") for v in w["PE_ivchg"]], [sgn(v, lambda x: f"{x:+.2f}") for v in w["CE_ivchg"]])
    for c_ in range(1, 5):
        fig.add_hline(y=atm, line=dict(color="#ffd54f", width=1.4, dash="dot"), row=1, col=c_)
        fig.add_vline(x=0, line=dict(color="#5b6578", width=1), row=1, col=c_)
    fig.add_annotation(xref="paper", yref="y", x=1.0, y=atm, text=f"  ATM {atm:,.0f}", showarrow=False, xanchor="left", font=dict(size=14, color="#ffd54f"))
    n = len(ks)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#0b0f17", height=max(560, 30 * n + 140), bargap=0.15, barmode="overlay",
                      title=dict(text=title, font=dict(size=19, family="Inter, Segoe UI, Roboto, sans-serif")), margin=dict(l=10, r=150, t=90, b=10),
                      font=dict(size=14, family="Inter, Segoe UI, Roboto, sans-serif"), legend=dict(orientation="h", y=1.07, x=0, font=dict(size=13)))
    fig.update_yaxes(tickmode="array", tickvals=ks, ticktext=[f"{k:,.0f}" for k in ks], tickfont=dict(size=14, color="#cfd8e3"), gridcolor="rgba(255,255,255,0.04)")
    fig.update_xaxes(showticklabels=False, gridcolor="rgba(255,255,255,0.03)", zeroline=False)
    for c_, cols_, pad in ((1, ("PE_oi", "CE_oi"), 1.75), (2, ("PE_pct", "CE_pct"), 2.2), (3, ("PE_iv", "CE_iv"), 1.75), (4, ("PE_ivchg", "CE_ivchg"), 2.2)):
        m_ = float(np.nanmax(np.abs(w[list(cols_)].to_numpy(float)))) if np.isfinite(w[list(cols_)].to_numpy(float)).any() else 1.0
        m_ = m_ if m_ > 0 else 1.0
        fig.update_xaxes(range=[-m_ * pad, m_ * pad], row=1, col=c_)
    fig.update_annotations(font=dict(size=14, color="#cfd8e3"))
    fig.add_annotation(xref="paper", yref="paper", x=0.0, y=-0.02, showarrow=False, xanchor="left", yanchor="top",
                       text="Left = CALL · Right = PUT · change panels: green = increase, red = decrease", font=dict(size=12, color="#9aa7bd"))
    return fig


def oc_panel():
    o = oc_state()
    st.session_state["_grp"] = "OI & IV chain"
    P = o.get("P") or {}
    if o["running"] and P:
        try:
            now = pd.Timestamp.now(tz=IST)
            if P["demo"]:
                o["n"] += 1
                spot, cur = oc_demo(P["demo_spot"], P["demo_step"], o["n"])
                err = None
            else:
                spot, cur, err = zh_chain(P["creds"], P["sid"], P["seg"], P["expiry"])
            if err:
                o["msg"] = err
            else:
                o.update(cur=cur, spot=spot, ts=now, msg="")
                o["hist"].append((now, cur))
                cut = now - pd.Timedelta(minutes=max(P["mins"], 1) * 2 + 5)
                o["hist"] = [(t, d) for t, d in o["hist"] if t >= cut or t == o["hist"][0][0]][-600:]
        except Exception as e:  # noqa
            o["msg"] = f"{type(e).__name__}: {e}"
    if o["msg"] and o["msg"] != "started":
        st.error(o["msg"] + (" (will retry)" if o["running"] else ""))
    if o["cur"] is None:
        st.info("Press **Start** to read the option chain." if not o["running"] else "Waiting for the first snapshot…")
        return
    cur, spot = o["cur"], float(o["spot"] or 0)
    base = oc_baseline(o, P["mode"], P["mins"])
    t_ = oc_table(cur, base, P["mode"], o["hist"][0][1] if len(o["hist"]) >= 2 else None)
    ks = np.sort(t_["strike"].unique())
    atm = float(ks[np.argmin(np.abs(ks - spot))])
    ia = int(np.where(ks == atm)[0][0])
    band = ks[max(0, ia - P["band"]): ia + P["band"] + 1]
    w = t_[t_["strike"].isin(band)].sort_values("strike").reset_index(drop=True)
    ce_oi, pe_oi = float(t_["CE_oi"].sum()), float(t_["PE_oi"].sum())
    mx_ce, mx_pe = t_.loc[t_["CE_oi"].idxmax(), "strike"], t_.loc[t_["PE_oi"].idxmax(), "strike"]
    pain = {k: float((t_["CE_oi"] * np.maximum(k - t_["strike"], 0)).sum() + (t_["PE_oi"] * np.maximum(t_["strike"] - k, 0)).sum()) for k in ks}
    mp = min(pain, key=pain.get)
    atm_row = t_[t_["strike"] == atm].iloc[0]
    c = st.columns(6)
    c[0].metric("Spot", f"{spot:,.2f}")
    c[1].metric("ATM strike", f"{atm:,.0f}")
    c[2].metric("PCR (OI)", f"{pe_oi / ce_oi:.2f}" if ce_oi else "-", help="Total put OI ÷ total call OI")
    c[3].metric("Resistance (max call OI)", f"{mx_ce:,.0f}")
    c[4].metric("Support (max put OI)", f"{mx_pe:,.0f}")
    c[5].metric("Max pain", f"{mp:,.0f}")
    d = st.columns(4)
    tc, tp = float(np.nansum(t_["CE_chg"])), float(np.nansum(t_["PE_chg"]))
    d[0].metric("Net call OI change", fp_k(tc) if np.isfinite(tc) else "-", delta=f"{tc:+,.0f}" if tc else None, delta_color="inverse")
    d[1].metric("Net put OI change", fp_k(tp) if np.isfinite(tp) else "-", delta=f"{tp:+,.0f}" if tp else None)
    d[2].metric("ATM call IV", f"{atm_row['CE_iv']:.2f}", delta=None if not np.isfinite(atm_row["CE_ivchg"]) else f"{atm_row['CE_ivchg']:+.2f}", delta_color="off")
    d[3].metric("ATM put IV", f"{atm_row['PE_iv']:.2f}", delta=None if not np.isfinite(atm_row["PE_ivchg"]) else f"{atm_row['PE_ivchg']:+.2f}", delta_color="off")
    if base is None and not P["mode"].startswith("Previous day"):
        st.caption("⏳ Changes appear after the second snapshot (a baseline is needed) - keep it running.")
    st.caption(f"Last update {o['ts'].strftime('%H:%M:%S')} IST · {len(o['hist'])} snapshots · changes vs **{P['mode']}**" + (" · ⚠ DEMO DATA (synthetic)" if P["demo"] else "")
               + ("  ·  IV change is vs the first snapshot (no previous-day IV)." if P["mode"].startswith("Previous day") else ""))
    ttl = f"{P['name']} · spot {spot:,.2f} · expiry {P['expiry']} · OI & IV by strike" + (" (DEMO)" if P["demo"] else "")
    plot(oc_figure(w, spot, atm, ttl), "oc_fig", export=False)
    show = w[["CE_ltp", "CE_iv", "CE_ivchg", "CE_pct", "CE_chg", "CE_oi", "strike", "PE_oi", "PE_chg", "PE_pct", "PE_ivchg", "PE_iv", "PE_ltp"]].copy()
    show.columns = ["CE LTP", "CE IV", "CE ΔIV", "CE ΔOI %", "CE ΔOI", "CE OI", "Strike", "PE OI", "PE ΔOI", "PE ΔOI %", "PE ΔIV", "PE IV", "PE LTP"]

    def col_(v):
        return "color:#00e676;font-weight:600" if v > 0 else "color:#ff5470;font-weight:600" if v < 0 else ""
    chg = [c_ for c_ in show.columns if "Δ" in c_]
    try:
        sty = show.style.map(col_, subset=chg).format({c_: "{:,.0f}" for c_ in ["CE OI", "PE OI", "CE ΔOI", "PE ΔOI", "Strike"]} |
                                                      {c_: "{:+.2f}" for c_ in ["CE ΔOI %", "PE ΔOI %", "CE ΔIV", "PE ΔIV"]} | {c_: "{:.2f}" for c_ in ["CE IV", "PE IV", "CE LTP", "PE LTP"]}, na_rep="-")
        st.dataframe(sty, hide_index=True, **STRETCH)
    except Exception:  # noqa
        st.dataframe(show, hide_index=True, **STRETCH)


def tab_oichain(cfg):
    st.subheader("📊 OI & IV chain - open interest, change in OI and IV by strike")
    st.caption("Thin horizontal bars per strike: **green = increase, red = decrease** for the change panels (put side on the left, call side on the right); the OI panel shows "
               "put OI (green, left) and call OI (red, right). Reads the live option chain from **Dhan** (≈ 1 request / 3 s) - press Start to poll, Stop to pause.")
    o = oc_state()
    sym, _lab = ticker_single("oc")
    res = dhan_resolve_underlying(sym) if not is_pair(sym) else None
    creds = cfg["creds"]
    a = st.columns(5)
    demo = a[0].checkbox("Demo data (no broker needed)", value=False, key="oc_demo", help="Synthetic chain that drifts at every poll - to preview the screen.")
    ready = bool(creds.get("client_id") and creds.get("token"))
    if not demo and not res:
        st.warning(f"{sym}: Dhan option chains are available for NIFTY / BANKNIFTY / SENSEX / FINNIFTY and NSE F&O stocks only (or tick Demo data).")
        return
    if not demo and not ready:
        st.warning("Enter your Dhan client id / token in the sidebar (tick 'Use Dhan data'), or tick Demo data.")
    sid, seg = (res[0], res[1]) if res else (0, "")
    exps = st.session_state.setdefault("oc_exps", {})
    if not demo and ready and res and sym not in exps:
        exps[sym], _e = zh_expiries(creds, sid, seg)
    elist = [str(e) for e in (exps.get(sym) or [])] or [str(expiry_on_or_after(pd.Timestamp.now(tz=IST).date(), sym, "Weekly"))]
    expiry = w_sel("Expiry", f"oc_exp_{slug(sym)}", elist, elist[0], box=a[1])
    poll = w_num("Refresh every (s)", "oc_poll", 5, box=a[2], min_value=3)
    band = w_num("Strikes each side of ATM", "oc_band", 12, box=a[3], min_value=3, max_value=40)
    mode = a[4].selectbox("Change measured vs", ["Previous day close (OI only)", "Previous snapshot", "Since start", "N minutes ago"], key="oc_mode")
    mins = w_num("N minutes", "oc_mins", 5, min_value=1) if mode.startswith("N minutes") else 5
    if demo:
        dd = st.columns(2)
        dsp = w_num("Demo spot", "oc_dspot", 24000.0, box=dd[0], min_value=10.0, step=50.0)
        dst = w_num("Demo strike step", "oc_dstep", 50.0, box=dd[1], min_value=0.5, step=5.0)
    else:
        dsp, dst = 0.0, 0.0
    o["P"] = dict(demo=demo, demo_spot=float(dsp), demo_step=float(dst), creds=creds, sid=sid, seg=seg, expiry=expiry, mode=mode, mins=int(mins), band=int(band),
                  name=_lab if not demo else "Demo chain")
    b = st.columns(3)
    b[0].button("▶ Start", type="primary", on_click=cb_oc_start, disabled=o["running"] or (not demo and not ready), key="oc_start")
    b[1].button("⏹ Stop", on_click=cb_oc_stop, disabled=not o["running"], key="oc_stop")
    b[2].caption("🟢 running" if o["running"] else "⏹ stopped")
    st.fragment(run_every=int(poll) if o["running"] else None)(oc_panel)()



# ----------------------------------------------------------------------------
# Price vs open interest tab: price / OI / change in OI / volume with a status label, unusual-activity flags and a plain-English read
# ----------------------------------------------------------------------------
POI_COL = {"Aggressive buying": "#00e676", "Long build-up": "#2ebd85", "Short covering": "#ffd400", "Long unwinding": "#ff9f43",
           "Short build-up": "#f6465d", "Aggressive selling": "#ff1744", "Choppy market": "#9aa4b2", "Other / no clear status": "#5b6578"}
POI_INFO = {   # status -> (who is dominating, action, explanation)
    "Aggressive buying": ("Buyers", "BUY (with a stop)", "Price is rising fast on a volume surge while open interest also rises - new long positions are being opened aggressively."),
    "Long build-up": ("Buyers", "BUY / hold longs", "Price is rising and open interest is rising - fresh money is going long, so the rise is backed by new positions."),
    "Short covering": ("Buyers - but only shorts closing", "HOLD - don't chase", "Price is rising while open interest FALLS - the rise comes from shorts buying back, not from new buyers. Such rallies often fade once the covering is done."),
    "Long unwinding": ("Sellers - longs exiting", "AVOID LONGS / reduce", "Price is falling while open interest falls - existing longs are giving up. It is weakness, but not yet aggressive new shorting."),
    "Short build-up": ("Sellers", "SELL / short bias", "Price is falling while open interest rises - new short positions are being added, so the fall is backed by fresh selling."),
    "Aggressive selling": ("Sellers", "SELL (with a stop)", "Price is falling fast on a volume surge while open interest rises - shorts are being opened aggressively."),
    "Choppy market": ("Neither side", "HOLD / stay out", "Price is going nowhere relative to its travel - buyers and sellers are cancelling each other out. Trend strategies get whipsawed here."),
    "Other / no clear status": ("Unclear", "HOLD", "Price or open interest is flat over the look-back, so none of the classic patterns applies."),
}


def poi_load(cfg, sym, tf, days):
    """Futures candles with open interest. A ratio / difference ticker combines the legs: price = ratio (difference), OI = relative OI (A / B or A - B)."""
    if is_pair(sym):
        a, op, b = split_pair(sym)
        da, ma = scv_load(cfg, a, tf, days)
        db, mb = scv_load(cfg, b, tf, days)
        if da is None or db is None:
            return None, ma or mb
        j = da.join(db, lsuffix="_a", rsuffix="_b", how="inner")
        if not len(j):
            return None, "the two legs have no common candles"
        f = (lambda p, q: p / q) if op == "/" else (lambda p, q: p - q)
        d = pd.DataFrame({k: f(j[f"{k}_a"], j[f"{k}_b"]) for k in ("open", "high", "low", "close", "oi")})
        d["high"], d["low"] = d[["open", "high", "low", "close"]].max(axis=1), d[["open", "high", "low", "close"]].min(axis=1)
        d["volume"] = j["volume_a"]
        return d, None
    return scv_load(cfg, sym, tf, days)


def poi_status(d, n, vx, atrx):
    """Per-bar status over the last n bars: the four classic price / OI reads, upgraded to Aggressive buying / selling when the move is
    big (≥ atrx × average range) on volume ≥ vx × average, and Choppy when price travels a lot but gets nowhere (efficiency ratio < 0.25)."""
    c, oi, v = d["close"], d["oi"], d["volume"]
    dp, do = c - c.shift(n), oi - oi.shift(n)
    rng = (d["high"] - d["low"]).rolling(14, min_periods=5).mean()
    vavg = v.rolling(20, min_periods=5).mean().shift(1)
    m = max(3 * n, 6)
    er = (c - c.shift(m)).abs() / c.diff().abs().rolling(m).sum().replace(0, np.nan)
    base = np.where(dp > 0, np.where(do < 0, "Short covering", np.where(do > 0, "Long build-up", "")),
                    np.where(dp < 0, np.where(do > 0, "Short build-up", np.where(do < 0, "Long unwinding", "")), ""))
    strong = ((dp.abs() >= atrx * rng) & (v >= vx * vavg)).to_numpy()
    st_ = np.where((base == "Long build-up") & strong, "Aggressive buying", np.where((base == "Short build-up") & strong, "Aggressive selling", base))
    chop = ((er < 0.25) & (dp.abs() < 0.75 * rng)).to_numpy() & ~strong
    st_ = np.where(chop, "Choppy market", st_)
    st_ = np.where(st_ == "", "Other / no clear status", st_)
    st_ = np.where(dp.isna() | do.isna() | rng.isna(), "", st_)
    return pd.Series(st_, index=d.index)


POI_ITEMS = ["Price", "Volume", "Open interest", "Change in OI"]
POI_DEF = {"z": {"Price": 2.0, "Volume": 2.0, "Open interest": 2.0, "Change in OI": 2.0},
           "pct": {"Price": 0.5, "Volume": 100.0, "Open interest": 1.0, "Change in OI": 0.3},
           "abs": {"Price": 0.0, "Volume": 0.0, "Open interest": 0.0, "Change in OI": 0.0}}


def poi_metrics(d, n, win=50):
    c, v, oi = d["close"], d["volume"], d["oi"]
    M = pd.DataFrame(index=d.index)
    M["Price|abs"] = c.diff()
    M["Price|pct"] = c.pct_change() * 100
    M["Volume|abs"] = v
    M["Volume|pct"] = (v / v.rolling(win, min_periods=10).mean().shift(1) - 1) * 100
    M["Open interest|abs"] = oi - oi.shift(n)
    M["Open interest|pct"] = (oi / oi.shift(n) - 1) * 100
    M["Change in OI|abs"] = oi.diff()
    M["Change in OI|pct"] = oi.diff() / oi.shift(1) * 100
    Z = pd.DataFrame(index=d.index)
    for it, col in (("Price", "Price|pct"), ("Volume", "Volume|abs"), ("Open interest", "Open interest|pct"), ("Change in OI", "Change in OI|abs")):
        s = M[col]
        Z[it] = (s - s.rolling(win, min_periods=10).mean().shift(1)) / s.rolling(win, min_periods=10).std().shift(1).replace(0, np.nan)
    return M, Z


def poi_flags(M, Z, mode, thr):
    F = pd.DataFrame(index=M.index)
    for it in POI_ITEMS:
        t = float(thr.get(it, 0) or 0)
        if t <= 0:
            F[it] = False
        elif mode == "z":
            F[it] = Z[it].abs() >= t
        elif mode == "pct":
            F[it] = (M[f"{it}|pct"] >= t) if it == "Volume" else (M[f"{it}|pct"].abs() >= t)
        else:
            F[it] = M[f"{it}|abs"].abs() >= t
    return F.fillna(False)


def poi_figure(d, title, kind, o, status, F, sym, tf):
    """kind 1: price + OI + change in OI (+ volume below).  kind 2: price + change in OI (+ volume below).  One shared time axis."""
    x = d.index.tz_convert(IST).tz_localize(None) if d.index.tz is not None else d.index
    use_oi = kind == 1 and o["show_oi"]
    use_doi = o["show_doi"]
    fig = go.Figure()
    ps = o["price"]
    if ps == "Candlestick":
        fig.add_trace(go.Candlestick(x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price", yaxis="y", whiskerwidth=0.6,
                                     increasing=dict(line=dict(color="#2ebd85", width=1), fillcolor="#2ebd85"), decreasing=dict(line=dict(color="#f6465d", width=1), fillcolor="#f6465d")))
    elif ps == "OHLC":
        fig.add_trace(go.Ohlc(x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price", yaxis="y"))
    elif ps == "Area":
        fig.add_trace(go.Scatter(x=x, y=d["close"], name="Price", yaxis="y", line=dict(color="#e8eef8", width=2), fill="tozeroy", fillcolor="rgba(232,238,248,0.08)"))
    else:
        fig.add_trace(go.Scatter(x=x, y=d["close"], name="Price", yaxis="y", line=dict(color="#e8eef8", width=2)))

    def series(y, name, style, col, axis, pos_neg=False):
        if style == "Bar":
            colr = np.where(y.fillna(0) >= 0, "#26a69a", "#ef5350") if pos_neg else col
            fig.add_trace(go.Bar(x=x, y=y, name=name, yaxis=axis, marker_color=colr, marker_line_width=0, opacity=0.6))
        elif style == "Area":
            fig.add_trace(go.Scatter(x=x, y=y, name=name, yaxis=axis, line=dict(color=col, width=1.6), fill="tozeroy",
                                     fillcolor={"#4fc3f7": "rgba(79,195,247,0.15)", "#ffb74d": "rgba(255,183,77,0.18)", "#a0aabe": "rgba(160,170,190,0.18)"}.get(col, "rgba(150,150,150,0.15)")))
        else:
            fig.add_trace(go.Scatter(x=x, y=y, name=name, yaxis=axis, line=dict(color=col, width=1.8)))
    if use_oi:
        series(d["oi"], "Open interest", o["oi"], "#4fc3f7", "y2")
    if use_doi:
        series(d["doi"], "Change in OI", o["doi"], "#ffb74d", "y3", pos_neg=True)
    series(d["volume"], "Volume", o["vol"], "#a0aabe", "y4")
    if o["marks"]:
        fl = F.reindex(d.index).fillna(False)
        anyf = fl.any(axis=1).to_numpy()
        if anyf.any():
            txt = [", ".join(c_ for c_ in POI_ITEMS if fl.iloc[i][c_]) for i in np.flatnonzero(anyf)]
            fig.add_trace(go.Scatter(x=x[anyf], y=d["close"].to_numpy()[anyf], mode="markers", name="Unusual activity", yaxis="y", text=txt,
                                     marker=dict(symbol="star", size=11, color="#ffd400", line=dict(color="#000", width=0.5)), hovertemplate="Unusual: %{text}<extra></extra>"))
    top = 0.93 if o["strip"] else 1.0
    if o["strip"]:
        for nm, col in POI_COL.items():
            m_ = (status == nm).to_numpy()
            if m_.any():
                fig.add_trace(go.Bar(x=x[m_], y=np.ones(int(m_.sum())), name=nm, yaxis="y5", marker_color=col, marker_line_width=0, hovertemplate=nm + "<extra></extra>"))
    L = dict(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", height=o["height"], margin=dict(l=10, r=10, t=70, b=10), hovermode="x unified",
             title=dict(text=title, x=0.01), legend=dict(orientation="h", y=1.06, x=0), bargap=0.05, barmode="overlay",
             xaxis=dict(domain=[0, 0.90 if (use_oi and use_doi) else 0.95], anchor="y4", rangeslider=dict(visible=False), gridcolor="rgba(255,255,255,0.05)", rangebreaks=scv_breaks(x, sym, tf)),
             yaxis=dict(domain=[0.27, top], anchor="x", side="left", title="Price", gridcolor="rgba(255,255,255,0.06)"),
             yaxis4=dict(domain=[0, 0.22], anchor="x", title="Volume", gridcolor="rgba(255,255,255,0.05)"))
    if use_oi:
        L["yaxis2"] = dict(overlaying="y", side="right", anchor="x", showgrid=False, title=dict(text="Open interest", font=dict(color="#4fc3f7")), tickfont=dict(color="#4fc3f7"))
    if use_doi:
        m = float(np.nanmax(np.abs(d["doi"].to_numpy(float)))) if d["doi"].notna().any() else 1.0
        m = m or 1.0
        L["yaxis3"] = dict(overlaying="y", side="right", anchor="free" if use_oi else "x", position=0.97 if use_oi else None, showgrid=False, range=[-m * 1.1, m * 4.5],
                           title=dict(text="Change in OI", font=dict(color="#ffb74d")), tickfont=dict(color="#ffb74d"))
        if not use_oi:
            L["yaxis3"].pop("position")
    if o["strip"]:
        L["yaxis5"] = dict(domain=[0.94, 1.0], anchor="x", visible=False, range=[0, 1])
    fig.update_layout(**L)
    return brighten(fig)


def poi_pies(d, status):
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "domain"}, {"type": "domain"}]], subplot_titles=("Status mix (share of candles)", "Volume: up candles vs down candles"))
    vc = status[status != ""].value_counts()
    fig.add_trace(go.Pie(labels=list(vc.index), values=list(vc.values), marker=dict(colors=[POI_COL.get(k, "#888") for k in vc.index]), hole=0.45, textinfo="label+percent"), row=1, col=1)
    up = float(d.loc[d["close"] >= d["open"], "volume"].sum())
    dn = float(d.loc[d["close"] < d["open"], "volume"].sum())
    fig.add_trace(go.Pie(labels=["Up-candle volume", "Down-candle volume"], values=[up, dn], marker=dict(colors=["#2ebd85", "#f6465d"]), hole=0.45, textinfo="label+percent"), row=1, col=2)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", height=330, margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    return fig


def poi_summary(d, n, status, M, F, sym):
    now = str(status.iloc[-1])
    who, act, why = POI_INFO.get(now, POI_INFO["Other / no clear status"])
    c, oi, v = d["close"], d["oi"], d["volume"]
    dp, do = float(c.iloc[-1] - c.iloc[-1 - n]), float(oi.iloc[-1] - oi.iloc[-1 - n])
    dpp, dop = dp / float(c.iloc[-1 - n]) * 100, do / float(oi.iloc[-1 - n]) * 100 if float(oi.iloc[-1 - n]) else float("nan")
    vavg = float(v.rolling(20, min_periods=5).mean().shift(1).iloc[-1])
    vx = float(v.iloc[-1]) / vavg if vavg else float("nan")
    run = 1
    for s_ in status.iloc[-2::-1]:
        if s_ == now:
            run += 1
        else:
            break
    lo20, hi20 = float(d["low"].iloc[-20:].min()), float(d["high"].iloc[-20:].max())
    cnt = status[status != ""].iloc[-30:].value_counts()
    bull = cnt.get("Aggressive buying", 0) + cnt.get("Long build-up", 0) + cnt.get("Short covering", 0)
    bear = cnt.get("Aggressive selling", 0) + cnt.get("Short build-up", 0) + cnt.get("Long unwinding", 0)
    L = [f"**Right now: {now}** - dominated by **{who}**. Suggested stance: **{act}**.", f"- {why}",
         f"- Over the last {n} candles price moved **{dp:+,.2f} ({dpp:+.2f}%)**, open interest **{do:+,.0f} ({dop:+.2f}%)**, and the latest candle's volume is "
         f"**{vx:.1f}×** its 20-candle average." + (f" This status has held for **{run}** candle{'s' if run > 1 else ''}." if run > 1 else " It has just appeared (1 candle) - wait for confirmation.")]
    if bull + bear:
        L.append(f"- Last 30 candles: **{bull}** bullish reads (aggressive buying / long build-up / short covering) vs **{bear}** bearish reads (aggressive selling / short build-up / long unwinding) → "
                 + ("**buyers have the upper hand**." if bull > 1.5 * bear else "**sellers have the upper hand**." if bear > 1.5 * bull else "**no clear winner - balanced / choppy**."))
    fl = F.iloc[-3:].any()
    hot = [i_ for i_ in POI_ITEMS if fl.get(i_, False)]
    if hot:
        L.append(f"- ⚠ Unusual activity in the last 3 candles: **{', '.join(hot)}** - moves are larger than normal, so expect faster swings.")
    if now in ("Aggressive buying", "Long build-up", "Short covering"):
        L.append(f"- Reference levels: recent 20-candle low **{lo20:,.2f}** (a close below it breaks the bullish read), high **{hi20:,.2f}**.")
    elif now in ("Aggressive selling", "Short build-up", "Long unwinding"):
        L.append(f"- Reference levels: recent 20-candle high **{hi20:,.2f}** (a close above it breaks the bearish read), low **{lo20:,.2f}**.")
    if now == "Short covering":
        L.append("- Trap risk: if open interest starts RISING again with price still up, it turns into a long build-up (stronger); if price stalls while OI keeps falling the rally is likely over.")
    L.append("_Futures price / volume / OI from Dhan. A rule-based read of recent candles - not a forecast or investment advice._")
    return L


POI_LEAN = {("CE", "Aggressive buying"): 2, ("CE", "Long build-up"): 2, ("CE", "Short covering"): 1, ("CE", "Long unwinding"): -1, ("CE", "Short build-up"): -2,
            ("CE", "Aggressive selling"): -2, ("PE", "Aggressive buying"): -2, ("PE", "Long build-up"): -2, ("PE", "Short covering"): -1, ("PE", "Long unwinding"): 1,
            ("PE", "Short build-up"): 2, ("PE", "Aggressive selling"): 2}
POI_OPT_TXT = {
    ("CE", "Aggressive buying"): "call buyers are piling in fast (premium ↑, OI ↑, big volume) - strongly bullish",
    ("CE", "Long build-up"): "call buyers are adding positions (premium ↑, OI ↑) - bullish",
    ("CE", "Short covering"): "call writers are buying back (premium ↑, OI ↓) - resistance is weakening, bullish",
    ("CE", "Long unwinding"): "call buyers are exiting (premium ↓, OI ↓) - bullish momentum fading",
    ("CE", "Short build-up"): "call writers are adding (premium ↓, OI ↑) - resistance building, bearish / capped",
    ("CE", "Aggressive selling"): "call writing is aggressive (premium ↓, OI ↑, big volume) - strong resistance, bearish",
    ("PE", "Aggressive buying"): "put buyers are piling in fast (premium ↑, OI ↑, big volume) - strongly bearish / heavy hedging",
    ("PE", "Long build-up"): "put buyers are adding positions (premium ↑, OI ↑) - bearish or hedging",
    ("PE", "Short covering"): "put writers are buying back (premium ↑, OI ↓) - support is weakening, bearish",
    ("PE", "Long unwinding"): "put buyers are exiting (premium ↓, OI ↓) - bearish pressure easing",
    ("PE", "Short build-up"): "put writers are adding (premium ↓, OI ↑) - support building, bullish",
    ("PE", "Aggressive selling"): "put writing is aggressive (premium ↓, OI ↑, big volume) - strong support, bullish",
}


def dhan_contract_series(secid, seg, instr, tf, days, creds):
    """Candles (+ open interest) of ONE option contract by security id -> (df[open..volume, oi], msg)."""
    try:
        base = BASE_TF.get(tf, tf)
        th, now = get_throttle(), datetime.now()
        common = {"securityId": str(secid), "exchangeSegment": seg, "instrument": instr, "oi": True}
        frames = []
        if base == "1d":
            th.wait()
            r = requests.post(f"{DHAN_API}/charts/historical", json={**common, "expiryCode": 0, "fromDate": (now - timedelta(days=int(days) + 5)).strftime("%Y-%m-%d"),
                                                                   "toDate": (now + timedelta(days=1)).strftime("%Y-%m-%d")}, headers=_hdr(creds), timeout=30)
            frames.append(r.json())
        else:
            iv = {"1m": "1", "5m": "5", "15m": "15", "60m": "60"}[base]
            end, total = now, min(int(days), 80)
            while total > 0:
                chunk = min(30, total)
                th.wait()
                r = requests.post(f"{DHAN_API}/charts/intraday", json={**common, "interval": iv, "fromDate": (end - timedelta(days=chunk)).strftime("%Y-%m-%d %H:%M:%S"),
                                                                      "toDate": end.strftime("%Y-%m-%d %H:%M:%S")}, headers=_hdr(creds), timeout=30)
                frames.append(r.json())
                end, total = end - timedelta(days=chunk), total - chunk
        dfs = []
        for js in frames:
            if isinstance(js, dict) and js.get("timestamp"):
                d = pd.DataFrame({k: js[k] for k in ("open", "high", "low", "close", "volume")})
                d["oi"] = js.get("open_interest", [np.nan] * len(d))
                d.index = pd.to_datetime(js["timestamp"], unit="s", utc=True)
                dfs.append(d)
        if not dfs:
            return None, f"Dhan returned no candles for contract {secid} ({str(frames[0])[:110]})"
        out = pd.concat(dfs).sort_index()
        return out[~out.index.duplicated()], None
    except Exception as e:  # noqa
        return None, f"Dhan option-candle error {str(e)[:100]}"


def poi_opt_get(creds, secid, seg, instr, tf, days, force=False):
    cache = st.session_state.setdefault("poi_ocache", {})
    k = (secid, tf, int(days))
    if force or k not in cache:
        with st.spinner(f"Fetching option contract {secid} candles with open interest from Dhan…"):
            cache[k] = dhan_contract_series(secid, seg, instr, tf, int(days), creds) + (datetime.now().strftime("%H:%M:%S"),)
    return cache[k]


def poi_leg_prep(d, n, vx, atrx, mk, thr):
    d = d.copy()
    d["doi"] = d["oi"].diff()
    status = poi_status(d, n, vx, atrx)
    M, Z = poi_metrics(d, n)
    return d, status, M, Z, poi_flags(M, Z, mk, thr)


def poi_opt_summary(legs, n, spot):
    """legs: {"CE": (d, status, F, k), "PE": (...)} -> markdown lines in plain English with the combined view of the underlying."""
    L, lean = [], 0
    oi_now, oi_chg = {}, {}
    for side in ("CE", "PE"):
        d, status, F, k = legs[side]
        now = str(status.iloc[-1]) or "Other / no clear status"
        lv = POI_LEAN.get((side, now), 0)
        lean += lv
        c, oi, v = d["close"], d["oi"], d["volume"]
        dp, do = float(c.iloc[-1] - c.iloc[-1 - n]), float(oi.iloc[-1] - oi.iloc[-1 - n])
        dpp = dp / float(c.iloc[-1 - n]) * 100 if float(c.iloc[-1 - n]) else float("nan")
        dop = do / float(oi.iloc[-1 - n]) * 100 if float(oi.iloc[-1 - n]) else float("nan")
        vavg = float(v.rolling(20, min_periods=5).mean().shift(1).iloc[-1])
        vx = float(v.iloc[-1]) / vavg if vavg else float("nan")
        oi_now[side], oi_chg[side] = float(oi.iloc[-1]), do
        txt = POI_OPT_TXT.get((side, now), "no clear option positioning (flat premium / OI or choppy)")
        L.append(f"- **{side} {k:g} - {now}:** {txt}. Over {n} candles premium **{dp:+,.2f} ({dpp:+.1f}%)**, OI **{do:+,.0f} ({dop:+.1f}%)**, latest volume **{vx:.1f}×** average.")
        hot = [i_ for i_ in POI_ITEMS if F.iloc[-3:][i_].any()]
        if hot:
            L.append(f"  - ⚠ Unusual in the last 3 candles: **{', '.join(hot)}**.")
    if lean >= 3:
        head, who, act = "Strongly bullish", "Buyers of the underlying", "BUY / hold longs (use a stop)"
    elif lean >= 1:
        head, who, act = "Mildly bullish", "Buyers have a slight edge", "HOLD longs / buy dips - wait for confirmation"
    elif lean <= -3:
        head, who, act = "Strongly bearish", "Sellers of the underlying", "SELL / short bias (use a stop)"
    elif lean <= -1:
        head, who, act = "Mildly bearish", "Sellers have a slight edge", "AVOID longs / reduce - wait for confirmation"
    else:
        sc = [POI_LEAN.get((s_, str(legs[s_][1].iloc[-1])), 0) for s_ in ("CE", "PE")]
        if sc[0] * sc[1] < 0:
            head, who, act = "Conflicting signals", "Nobody - call and put sides disagree", "HOLD / stay out"
        else:
            head, who, act = "No clear edge", "Neither side - choppy / quiet", "HOLD / stay out"
    ratio = oi_now["PE"] / oi_now["CE"] if oi_now["CE"] else float("nan")
    out = [f"**Combined read of the underlying (spot ≈ {spot:,.2f}): {head}** - dominated by **{who}**. Suggested stance: **{act}**."] + L
    out.append(f"- OI of the two strikes: PE **{oi_now['PE']:,.0f}** vs CE **{oi_now['CE']:,.0f}** (PE÷CE = **{ratio:.2f}**); change over {n} candles: PE **{oi_chg['PE']:+,.0f}**, CE **{oi_chg['CE']:+,.0f}**.")
    out.append("_Option premiums also move with the underlying, IV and time decay, so this reads positioning from OI + premium + volume together. Rule-based, not a forecast or investment advice._")
    return out


def poi_opt_render(cfg, sym, ctx, tf, days, n, vx, atrx, nbar, o, mk, thr, force):
    creds = cfg["creds"]
    legs, fails = {}, []
    for side in ("CE", "PE"):
        secid, k = ctx[side]
        df, msg, ts = poi_opt_get(creds, secid, ctx["seg"], ctx["instr"], tf, days, force)
        if df is None or df["oi"].isna().all() or len(df) < max(3 * n, 20) + 2:
            fails.append(f"{side} {k:g}: {msg or 'not enough candles / no open interest for this contract'}")
            continue
        d, status, M, Z, F = poi_leg_prep(df, n, vx, atrx, mk, thr)
        legs[side] = (d, status, F, k, M, Z, ts)
    for f_ in fails:
        st.warning(f_)
    if len(legs) < 2:
        st.info("Both contracts are needed for the combined read. Try a longer period, a more liquid strike, or a different timeframe.")
        return
    st.markdown("<div style='font-size:1.05rem;margin:2px 0 6px'>Expiry <b>%s</b> · %s · data %s</div>" % (ctx["expiry"], sym, legs["CE"][6]), unsafe_allow_html=True)
    cols = st.columns(2)
    for c_, side in zip(cols, ("CE", "PE")):
        d, status, F, k, M, Z, ts = legs[side]
        now = str(status.iloc[-1]) or "Other / no clear status"
        col = POI_COL.get(now, "#555")
        c_.markdown(f"<div style='padding:8px 14px;border-radius:10px;background:{col}22;border:2px solid {col};font-size:1.25rem;font-weight:700;color:{col}'>"
                    f"{side} {k:g} · STATUS: {now.upper()}</div>", unsafe_allow_html=True)
    for side in ("CE", "PE"):
        d, status, F, k, M, Z, ts = legs[side]
        w = d.iloc[-nbar:]
        plot(poi_figure(w, f"{side} {k:g} ({ctx['expiry']}): premium vs open interest vs change in OI, volume below", 1, o, status.reindex(w.index), F.reindex(w.index), sym, tf),
             f"poi_opt_{side}", export=False)
    if o["pies"]:
        pc = st.columns(2)
        for c_, side in zip(pc, ("CE", "PE")):
            d, status = legs[side][0], legs[side][1]
            c_.plotly_chart(poi_pies(d.iloc[-nbar:], status.reindex(d.iloc[-nbar:].index)), key=f"poi_pie_{side}", **STRETCH)
    st.markdown("##### Unusual activity")
    ev = []
    for side in ("CE", "PE"):
        d, status, F, k, M, Z, ts = legs[side]
        t_ = st.columns(4)
        lm, lf = M.iloc[-1], F.iloc[-1]
        for i_, it in enumerate(POI_ITEMS):
            pc_, ab = lm[f"{it}|pct"], lm[f"{it}|abs"]
            t_[i_].metric(("🔥 " if lf[it] else "") + f"{side} {it}" + (" (n-candle)" if it == "Open interest" else ""), f"{ab:+,.2f}" if it == "Price" else f"{ab:,.0f}",
                          f"{pc_:+.2f}%" if np.isfinite(pc_) else None, delta_color="off")
        for ts_ in F.index[-80:][::-1]:
            for it in POI_ITEMS:
                if F.at[ts_, it]:
                    ev.append({"Leg": f"{side} {k:g}", "Time (IST)": fmt_ts(ts_), "What": it, "Value": float(M.at[ts_, f"{it}|abs"]), "Percent": float(M.at[ts_, f"{it}|pct"]),
                               "σ vs normal": float(Z.at[ts_, it]) if np.isfinite(Z.at[ts_, it]) else None, "Status then": str(status.at[ts_])})
    if ev:
        st.dataframe(pd.DataFrame(ev).sort_values("Time (IST)", ascending=False).round(2), hide_index=True, **STRETCH)
    else:
        st.caption("Nothing unusual in the last 80 candles at the chosen thresholds.")
    st.markdown("##### What the charts are saying")
    for ln in poi_opt_summary({s_: (legs[s_][0], legs[s_][1], legs[s_][2], legs[s_][3]) for s_ in legs}, n, ctx["spot"]):
        st.markdown(ln)
    comb = pd.concat([legs[s_][0].assign(leg=s_, status=legs[s_][1]) for s_ in ("CE", "PE")])
    downloads(comb, f"price_vs_oi_options_{slug(sym)}", "poi_odl")


def poi_get(cfg, sym, tf, days, force=False):
    cache = st.session_state.setdefault("poi_cache", {})
    k = (sym, tf, int(days))
    if force or k not in cache:
        with st.spinner(f"Fetching {sym} futures candles with open interest from Dhan (0.3 s throttled)…"):
            cache[k] = poi_load(cfg, sym, tf, int(days)) + (datetime.now().strftime("%H:%M:%S"),)
    return cache[k]


def tab_poi(cfg):
    st.subheader("📈 Price vs open interest - price, OI, change in OI and volume together")
    st.caption("Compare how **price, open interest, change in OI and volume** move together, with a status label (short covering / short build-up / long unwinding / long build-up / "
               "aggressive buying or selling / choppy), unusual-activity flags and a plain-English read. Open interest comes from the near-month **futures** via Dhan, so the "
               "charts appear only after you add your Dhan client id / token in the sidebar (tick 'Use Dhan data'). Indian indices / F&O stocks only. "
               "Choose **Options** to get one chart for a CE strike and one for a PE strike of a chosen expiry, plus a combined read of the underlying.")
    creds = cfg["creds"]
    ready = bool(creds.get("client_id") and creds.get("token"))
    uni = st.selectbox("Universe", ["Ticker (dropdown / custom / ratio)", "All F&O stocks"] + list(SCV_INDEX_FILES), key="poi_uni",
                       help="Index universes (Nifty 50 / 100 / 200 / 500 …) list their stocks - pick one to chart it, or scan the whole list for its status.")
    syms, fno = [], True
    if uni.startswith("Ticker"):
        sym, _lab = ticker_single("poi")
        if is_pair(sym):
            st.info("Ratio / difference ticker: price = the ratio (difference) of the two futures; open interest = relative OI (A ÷ B or A − B); volume = leg A's.")
    else:
        fno = st.checkbox("Only stocks with futures (open interest exists)", value=True, key="poi_fno")
        syms, notes = scv_universe(uni, [], fno)
        for nt in notes:
            st.caption(f"ℹ️ {nt}")
        if not syms:
            st.warning("No stocks found for this universe (list download failed?).")
            return
        sym = st.selectbox(f"Stock ({len(syms)} in the universe)", syms, key="poi_stock")
    inst = st.radio("Instrument", ["Futures (price vs OI)", "Options (one chart for CE + one for PE)"], horizontal=True, key="poi_inst")
    opt = inst.startswith("Options")
    if opt and is_pair(sym):
        st.info("Options need a single (non-ratio) index or F&O stock.")
        return
    a = st.columns(6)
    tf = w_sel("Timeframe", "poi_tf", SCV_TFS, "15m", box=a[0])
    days = w_num("Period (days of history)", "poi_days", 10, box=a[1], min_value=1, max_value=80)
    n = int(w_num("Look-back candles (n)", "poi_n", 3, box=a[2], min_value=1, max_value=50))
    vx = w_num("Aggressive: volume ≥ × avg", "poi_vx", 1.5, box=a[3], min_value=0.0, step=0.1)
    atrx = w_num("Aggressive: move ≥ × avg range", "poi_atrx", 1.0, box=a[4], min_value=0.0, step=0.1)
    nbar = int(w_num("Candles to plot", "poi_bars", 200, box=a[5], min_value=30, step=10))
    b = st.columns(6)
    o = {"price": b[0].selectbox("Price as", ["Line", "Candlestick", "OHLC", "Area"], key="poi_ps"), "oi": b[1].selectbox("OI as", ["Line", "Bar", "Area"], key="poi_os"),
         "doi": b[2].selectbox("Change in OI as", ["Bar", "Line", "Area"], key="poi_ds"), "vol": b[3].selectbox("Volume as", ["Bar", "Line", "Area"], key="poi_vs"),
         "height": int(w_num("Chart height", "poi_h", 620, box=b[4], min_value=400, step=20))}
    o["pies"] = b[5].checkbox("Show pies", value=True, key="poi_pies")
    c = st.columns(5)
    o["show_oi"] = c[0].checkbox("Show OI line", value=True, key="poi_showoi")
    o["show_doi"] = c[1].checkbox("Show change in OI", value=True, key="poi_showdoi")
    o["strip"] = c[2].checkbox("Status strip on charts", value=True, key="poi_strip")
    o["marks"] = c[3].checkbox("Mark unusual candles", value=True, key="poi_marks")
    auto = run_toggle("auto-refresh (60 s)", "poi_auto", box=c[4])
    u = st.columns(5)
    umode = u[0].selectbox("Unusual activity measured as", ["σ (z-score vs last 50 candles)", "Percent", "Absolute number"], key="poi_um")
    mk = {"σ (": "z", "Per": "pct", "Abs": "abs"}[umode[:3]]
    lab = {"z": "σ ≥", "pct": "% ≥", "abs": "abs ≥ (0 = off)"}[mk]
    thr = {it: float(w_num(f"{it}: {lab}", f"poi_u_{mk}_{it}", POI_DEF[mk][it], box=u[1 + i], min_value=0.0, step=0.5 if mk == "z" else 1.0)) for i, it in enumerate(POI_ITEMS)}
    if mk == "pct":
        st.caption("Percent: price = candle move %, volume = % above its 50-candle average, OI = % change over n candles, change in OI = % of OI in one candle.")
    if not ready:
        st.info("🔒 Add your Dhan client id and access token in the sidebar (tick 'Use Dhan data') - the charts, status and summary are shown once the token is present.")
        return
    octx = None
    if opt:
        res = dhan_resolve_underlying(sym)
        if not res:
            st.warning(f"{sym}: Dhan option data exists for NIFTY / BANKNIFTY / SENSEX / FINNIFTY and NSE F&O stocks only.")
            return
        sid, seg_u = res[0], res[1]
        exps = st.session_state.setdefault("poi_exps", {})
        if sym not in exps:
            exps[sym], _e = zh_expiries(creds, sid, seg_u)
        elist = [str(e) for e in (exps.get(sym) or [])]
        if not elist:
            st.warning("Dhan returned no expiries for this underlying.")
            return
        e1, e2 = st.columns([1, 3])
        expiry = w_sel("Expiry", f"poi_exp_{slug(sym)}", elist, elist[0], box=e1)
        chain_cache = st.session_state.setdefault("poi_chain", {})
        ck = (sym, expiry)
        if ck not in chain_cache or (datetime.now() - chain_cache[ck][0]).total_seconds() > 60:
            spot_, ch_, err_ = zh_chain(creds, sid, seg_u, expiry)
            chain_cache[ck] = (datetime.now(), spot_, ch_, err_)
        _t, spot_, ch_, err_ = chain_cache[ck]
        if ch_ is None or not spot_:
            st.warning(f"Could not read the option chain ({err_}).")
            return
        ks = sorted(ch_["strike"].unique())
        ai = int(np.argmin(np.abs(np.asarray(ks) - spot_)))
        near = ks[max(0, ai - 25): ai + 26]
        atm_k = ks[ai]
        kc = e2.columns(3)
        ce_k = kc[0].selectbox("CE strike", near, index=near.index(atm_k), key=f"poi_cek_{slug(sym)}_{expiry}", format_func=lambda v: f"{v:g}" + ("  (ATM)" if v == atm_k else ""))
        pe_k = kc[1].selectbox("PE strike", near, index=near.index(atm_k), key=f"poi_pek_{slug(sym)}_{expiry}", format_func=lambda v: f"{v:g}" + ("  (ATM)" if v == atm_k else ""))
        kc[2].caption(f"Spot {spot_:,.2f} · ATM {atm_k:g}")
        sid_of = {}
        for side, k in (("CE", ce_k), ("PE", pe_k)):
            r_ = ch_[(ch_["strike"] == k) & (ch_["side"] == side)]
            sid_of[side] = (str(r_["secid"].iloc[0]) if len(r_) and str(r_["secid"].iloc[0]) not in ("", "0", "nan") else None, float(k))
        if not all(v[0] for v in sid_of.values()):
            st.warning("The chain has no security id for the chosen strike - pick another strike.")
            return
        octx = {"CE": sid_of["CE"], "PE": sid_of["PE"], "seg": "BSE_FNO" if dhan_name(sym) == "SENSEX" else "NSE_FNO",
                "instr": "OPTIDX" if ticker_class(sym) == "index" else "OPTSTK", "expiry": expiry, "spot": float(spot_)}

    def show():
        st.session_state["_grp"] = "Price vs OI"
        force = st.button("🔄 Load / refresh", key="poi_go") or bool(auto)
        if opt:
            poi_opt_render(cfg, sym, octx, tf, days, n, vx, atrx, nbar, o, mk, thr, force)
            return
        df, msg, ts = poi_get(cfg, sym, tf, days, force)
        if df is None:
            st.error(msg or "No data returned.")
            return
        d = df.copy()
        if d["oi"].isna().all():
            st.warning(f"{sym}: Dhan returned no open interest for this series.")
            return
        d["doi"] = d["oi"].diff()
        if len(d) < max(3 * n, 20) + 2:
            st.warning(f"Only {len(d)} candles - widen the period or reduce the look-back.")
            return
        status = poi_status(d, n, vx, atrx)
        M, Z = poi_metrics(d, n)
        F = poi_flags(M, Z, mk, thr)
        now = str(status.iloc[-1]) or "Other / no clear status"
        who, act, _w = POI_INFO.get(now, POI_INFO["Other / no clear status"])
        st.markdown(f"<div style='padding:10px 16px;border-radius:10px;background:{POI_COL.get(now, '#555')}22;border:2px solid {POI_COL.get(now, '#555')};"
                    f"font-size:1.5rem;font-weight:700;color:{POI_COL.get(now, '#ddd')}'>{sym} · {tf} · STATUS: {now.upper()} "
                    f"<span style='font-size:1rem;font-weight:500;color:#cfd8e6'> - {who} · {act} · data {ts}</span></div>", unsafe_allow_html=True)
        w = d.iloc[-nbar:]
        sw, Fw = status.reindex(w.index), F.reindex(w.index)
        base = f"{sym} {tf} (futures)"
        plot(poi_figure(w, f"{base}: price vs open interest vs change in OI, volume below", 1, o, sw, Fw, sym, tf), "poi_c1", export=False)
        plot(poi_figure(w, f"{base}: price vs change in OI, volume below", 2, o, sw, Fw, sym, tf), "poi_c2", export=False)
        if o["pies"]:
            st.plotly_chart(poi_pies(w, sw), key="poi_pie", **STRETCH)
        st.markdown("##### Unusual activity")
        lastM, lastZ, lastF = M.iloc[-1], Z.iloc[-1], F.iloc[-1]
        t_ = st.columns(4)
        for i_, it in enumerate(POI_ITEMS):
            pc, ab = lastM[f"{it}|pct"], lastM[f"{it}|abs"]
            t_[i_].metric(("🔥 " if lastF[it] else "") + it + (" (n-candle)" if it == "Open interest" else ""), f"{ab:+,.2f}" if it == "Price" else f"{ab:,.0f}",
                          f"{pc:+.2f}%" if np.isfinite(pc) else None, delta_color="off")
        ev = []
        for ts_ in F.index[-80:][::-1]:
            for it in POI_ITEMS:
                if F.at[ts_, it]:
                    ev.append({"Time (IST)": fmt_ts(ts_), "What": it, "Value": float(M.at[ts_, f"{it}|abs"]), "Percent": float(M.at[ts_, f"{it}|pct"]),
                               "σ vs normal": float(Z.at[ts_, it]) if np.isfinite(Z.at[ts_, it]) else None, "Status then": str(status.at[ts_])})
        if ev:
            st.dataframe(pd.DataFrame(ev).round(2), hide_index=True, **STRETCH)
        else:
            st.caption("Nothing unusual in the last 80 candles at the chosen thresholds.")
        st.markdown("##### What the chart is saying")
        for ln in poi_summary(d, n, status, M, F, sym):
            st.markdown(ln)
        downloads(w.assign(status=sw), f"price_vs_oi_{slug(sym)}", "poi_dl")

    st.fragment(run_every=60 if auto else None)(show)()
    if not uni.startswith("Ticker") and syms and not opt:
        with st.expander("🔍 Scan the whole universe for its current status"):
            cap = int(w_num("Max stocks to scan", "poi_cap", 30, min_value=1, max_value=300))
            if st.button("Scan status", key="poi_scan"):
                rows, prog = [], st.progress(0.0)
                for i, s_ in enumerate(syms[:cap]):
                    prog.progress((i + 1) / min(cap, len(syms)), text=f"{s_} ({i + 1}/{min(cap, len(syms))})")
                    d_, m_ = poi_get(cfg, s_, tf, days)[:2]
                    if d_ is None or d_["oi"].isna().all() or len(d_) < max(3 * n, 20) + 2:
                        continue
                    d_ = d_.copy()
                    d_["doi"] = d_["oi"].diff()
                    s0 = poi_status(d_, n, vx, atrx)
                    M0, Z0 = poi_metrics(d_, n)
                    F0 = poi_flags(M0, Z0, mk, thr)
                    nw = str(s0.iloc[-1])
                    rows.append({"Symbol": s_, "Status": nw, "Who dominates": POI_INFO.get(nw, POI_INFO["Other / no clear status"])[0], "Stance": POI_INFO.get(nw, POI_INFO["Other / no clear status"])[1],
                                 f"Price % ({n})": round((d_["close"].iloc[-1] / d_["close"].iloc[-1 - n] - 1) * 100, 2), f"OI % ({n})": round((d_["oi"].iloc[-1] / d_["oi"].iloc[-1 - n] - 1) * 100, 2),
                                 "Volume × avg": round(float(d_["volume"].iloc[-1] / d_["volume"].rolling(20, min_periods=5).mean().shift(1).iloc[-1]), 2),
                                 "Unusual": ", ".join(i_ for i_ in POI_ITEMS if F0.iloc[-3:][i_].any())})
                prog.empty()
                st.session_state["poi_scanres"] = pd.DataFrame(rows)
            R = st.session_state.get("poi_scanres")
            if R is not None and len(R):
                pick = st.multiselect("Filter status", sorted(R["Status"].unique()), default=[], key="poi_sf")
                st.dataframe(R[R["Status"].isin(pick)] if pick else R, hide_index=True, **STRETCH)



def main():
    st.markdown("<style>div[data-testid='stMetricValue']{font-size:1.25rem}</style>", unsafe_allow_html=True)
    st.title("📈 Algo Trading Platform")
    st.session_state["_unmapped"] = set()
    st.session_state["_figreg"] = {}
    cfg = render_sidebar()
    st.session_state["_cfg_now"] = cfg
    for t in sorted(st.session_state.get("_unmapped", [])):
        st.warning(f"“{t}” has no built-in market-data symbol (I could not find a free Yahoo ticker for it). "
                   f"Add one in the sidebar → Ticker aliases, e.g.  {t.lower()} = <symbol>")
    msg = st.session_state.pop("_applied_msg", None)
    if msg:
        st.success(msg)
    t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16, t17, t18, t19 = st.tabs(key="main_tabs", on_change="rerun", tabs=["🧪 Backtesting", "📡 Live trading", "📜 Trade history", "🎯 Optimization",
                                                            "🔎 Screener", "📊 Chart analysis", "🎭 Straddle analysis", "📐 Rule of 16",
                                                            "🎲 Option probability", "🔁 Short covering", "💥 Zero Hero", "💱 Currency returns", "📐 Chart patterns", "🧬 Similar setups",
                                                            "🦶 Footprint", "📊 OI & IV chain", "📈 Price vs OI", "📏 DRB screener", "➗ Ratio screener"])
    with t1:
        tabrun("Backtesting", tab_backtest, cfg)
    with t2:
        tabrun("Live", tab_live, cfg)
    with t3:
        tab_history()
    with t4:
        tabrun("Optimization", tab_optimize, cfg)
    with t5:
        tabrun("Screener", tab_screener, cfg)
    with t6:
        tabrun("Chart analysis", tab_analysis, cfg)
    with t7:
        tabrun("Straddle analysis", tab_straddle, cfg)
    with t8:
        lazy_tab("Rule of 16", t8, tab_rule16, cfg)
    with t9:
        lazy_tab("Option probability", t9, tab_optprob, cfg)
    with t10:
        tabrun("Short covering", tab_scv, cfg)
    with t11:
        tabrun("Zero Hero", tab_zerohero, cfg)
    with t12:
        tabrun("Currency returns", tab_currency, cfg)
    with t13:
        tabrun("Chart patterns", tab_patterns, cfg)
    with t14:
        tabrun("Similar setups", tab_similar, cfg)
    with t15:
        lazy_tab("Footprint", t15, tab_footprint, cfg)
    with t16:
        tabrun("OI & IV chain", tab_oichain, cfg)
    with t17:
        tabrun("Price vs OI", tab_poi, cfg)
    with t18:
        tabrun("DRB screener", tab_drb, cfg)
    with t19:
        tabrun("Ratio screener", tab_ratio_scan, cfg)
    alert_flush()


main()
