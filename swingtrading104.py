# -*- coding: utf-8 -*-
"""
ALGO TRADING PLATFORM  -  single-file, multi-user Streamlit app
================================================================
Run:   streamlit run algo_trading_platform.py
Deps:  pip install streamlit pandas numpy yfinance plotly requests openpyxl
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
    "Ratio tickers": {"NIFTY/USDINR": "^NSEI/USDINR=X", "NIFTY/GOLD": "^NSEI/GC=F",
                      "BANKNIFTY/NIFTY": "^NSEBANK/^NSEI", "BTC/ETH": "BTC-USD/ETH-USD",
                      "GOLD/SILVER": "GC=F/SI=F"},
}
TICK_FLAT = {f"{g} · {n}": s for g, d in TICKER_GROUPS.items() for n, s in d.items()}
CUSTOM_LABEL = "Custom ticker"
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


def ticker_class(sym: str) -> str:
    s = sym.upper()
    if "/" in s:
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
        return "Index options"
    if c == "stock":
        return "Stocks intraday"
    return "Spot / no segment"


def index_name(sym: str) -> str | None:
    return INDEX_YF.get(sym.upper())


def default_qty(sym: str, seg: str) -> int:
    nm = index_name(sym)
    if nm and seg in ("Index options", "Index futures"):
        return DEFAULT_LOT.get(nm, 1)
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


def make_ratio(d1, d2, tf):
    """Ratio OHLC aligned on ticker-1 timestamps; rows where ticker-2 is stale are dropped (non-overlapping hours)."""
    tol = pd.Timedelta(minutes=max(10, 2 * TF_MIN[tf])) if TF_MIN[tf] < 1440 else pd.Timedelta(days=5)
    u = d1.index.union(d2.index)
    src = pd.Series(d2.index, index=d2.index).reindex(u).ffill().reindex(d1.index)
    d2f = d2.reindex(u).ffill().reindex(d1.index)
    age = pd.Series(d1.index, index=d1.index) - src
    ok = (age <= tol) & src.notna() & d2f["close"].notna()
    d1k, d2k = d1[ok.values], d2f[ok.values]
    r = pd.DataFrame(index=d1k.index)
    for col in ["open", "high", "low", "close"]:
        r[col] = d1k[col] / d2k[col]
    r["high"] = r[["open", "high", "low", "close"]].max(axis=1)
    r["low"] = r[["open", "high", "low", "close"]].min(axis=1)
    r["volume"] = d1k["volume"]
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    return r, d1k, d2k


def fetch_series(sym, tf, source, creds, span_days):
    """Returns (df, extras, msg). extras holds the two legs for ratio tickers."""
    if "/" in sym:
        a, b = [x.strip() for x in sym.split("/", 1)]
        d1, m1 = fetch_one(a, tf, source, creds, span_days)
        d2, m2 = fetch_one(b, tf, source, creds, span_days)
        if d1 is None or d2 is None:
            return None, None, m1 or m2 or "ratio leg unavailable"
        r, d1k, d2k = make_ratio(d1, d2, tf)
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
    "FVG Retest": (st_fvg_retest, [("max", "Max active zones", 20)]),
    "Liquidity Sweep Reversal": (st_liqsweep, []),
    "Volume Breakout": (st_volbreak, [("len", "Volume avg length", 20), ("mult", "Volume × avg", 2.0)]),
    "RSI Reversion 30/70": (st_rsi_rev, [("len", "RSI length", 14), ("os", "Oversold", 30.0), ("ob", "Overbought", 70.0)]),
    "Pin Bar / Hammer": (st_pin, [("ratio", "Wick : body", 2.0)]),
}
ACT = ["Buy", "Sell", "None"]
IMMEDIATE = {
    "Simple Buy": [("repeat", "Re-enter after exit (live)", False)],
    "Simple Sell": [("repeat", "Re-enter after exit (live)", False)],
    "Price Threshold": [("above_act", "When price ≥ above-level", ["Buy", "Sell", "None"]), ("above_px", "Above price", 0.0),
                        ("below_act", "When price ≤ below-level", ["Sell", "Buy", "None"]), ("below_px", "Below price", 0.0)],
    "Price % Threshold": [("ref", "Reference", ["Previous close", "Session open", "Custom price"]), ("ref_px", "Custom reference", 0.0),
                          ("up_pct", "Up %", 1.0), ("up_act", "On up move", ["Buy", "Sell", "None"]),
                          ("dn_pct", "Down %", 1.0), ("dn_act", "On down move", ["Sell", "Buy", "None"])],
}
STRAT_NAMES = list(IMMEDIATE.keys()) + list(STRATS.keys()) + ["Hybrid"]
_ACT = {"Buy": 1, "Sell": -1, "None": 0}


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
    return nan, 0, nan, 0


def immediate_signals(X, name, p, start):
    n = X.n
    sig, px = np.zeros(n, np.int8), np.full(n, np.nan)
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
    if name in IMMEDIATE:
        sig, px = immediate_signals(X, name, P[name], start)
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
            "Step trail (n / l / k)"]
TG_MODES = ["Custom points", "Fixed percentage", "Trailing target (display only)", "Current candle low/high",
            "Previous candle low/high", "Trailing current candle low/high", "Trailing previous candle low/high",
            "Trailing current swing low/high", "Trailing previous swing low/high", "ATR based target",
            "Risk reward", "Strategy based exit (opposite signal)", "Reverse EMA crossover", "No target"]
EXIT_MODES = ("Strategy based exit (opposite signal)", "Reverse EMA crossover")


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


def init_sl(cfg, side, entry, X, i):
    m = cfg["sl_mode"]
    if m in EXIT_MODES:
        return None
    d = None
    if m == "Fixed percentage":
        d = entry * cfg["sl_pct"] / 100
    elif m == "ATR based SL":
        a = X.atr(cfg["atr_len"])[i]
        d = a * cfg["sl_atr_mult"] if not np.isnan(a) else None
    elif m == "Step trail (n / l / k)":
        d = cfg["st_n"]
    elif _is_ref(m):
        lvl = ref_level(m, side, X, i)
        if not np.isnan(lvl) and side * (entry - lvl) > 0:
            return float(lvl)
        a = X.atr(cfg["atr_len"])[i]
        d = a if not np.isnan(a) else cfg["sl_pts"]
    if d is None:
        d = cfg["sl_pts"]
    return entry - side * d


def init_tgt(cfg, side, entry, sl, X, i):
    """-> (target, display_only)"""
    m = cfg["tg_mode"]
    if m in EXIT_MODES or m == "No target":
        return None, False
    risk = abs(entry - sl) if sl is not None else cfg["sl_pts"]
    if m == "Custom points":
        return entry + side * cfg["tg_pts"], False
    if m == "Fixed percentage":
        return entry * (1 + side * cfg["tg_pct"] / 100), False
    if m == "Trailing target (display only)":
        return entry + side * cfg["tg_pts"], True
    if m == "ATR based target":
        a = X.atr(cfg["atr_len"])[i]
        return entry + side * (a * cfg["tg_atr_mult"] if not np.isnan(a) else cfg["tg_pts"]), False
    if m == "Risk reward":
        return entry + side * risk * cfg["tg_rr"], False
    if _is_ref(m):   # mirror the distance between entry and the reference level
        lvl = ref_level(m, side, X, i)
        dist = abs(entry - lvl) if not np.isnan(lvl) else risk
        return entry + side * dist, m.startswith("Trailing")
    return entry + side * cfg["tg_pts"], False


def open_pos(cfg, side, entry, X, i_sig, t_entry, qty=None):
    sl = init_sl(cfg, side, entry, X, i_sig)
    tg, disp = init_tgt(cfg, side, entry, sl, X, i_sig)
    i = i_sig
    return {"side": int(side), "entry": float(entry), "sl": sl, "tgt": tg, "init_sl": sl, "init_tgt": tg,
            "tgt_disp": disp, "hi": float(entry), "lo": float(entry), "t_entry": t_entry,
            "qty": cfg["qty"] if qty is None else qty,
            "sig_ohlc": (float(X.o[i]), float(X.h[i]), float(X.l[i]), float(X.c[i])), "last_bar": None}


def check_exit(p, hi, lo, o=None):
    s, sl, tg = p["side"], p["sl"], p["tgt"]
    if s == 1:
        if sl is not None and lo <= sl:
            return (sl if (o is None or o > sl) else o), ("Trailing SL hit" if sl != p["init_sl"] else "SL hit")
        if tg is not None and not p["tgt_disp"] and hi >= tg:
            return tg, "Target hit"
    else:
        if sl is not None and hi >= sl:
            return (sl if (o is None or o < sl) else o), ("Trailing SL hit" if sl != p["init_sl"] else "SL hit")
        if tg is not None and not p["tgt_disp"] and lo <= tg:
            return tg, "Target hit"
    return None


def _raise(p, cand):
    s = p["side"]
    if cand is None or np.isnan(cand):
        return
    if p["sl"] is None or (s == 1 and cand > p["sl"]) or (s == -1 and cand < p["sl"]):
        p["sl"] = float(cand)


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
    if cfg["tg_mode"] == "Trailing target (display only)":
        p["tgt"] = ext + s * cfg["tg_pts"]


def bar_trails(p, X, k, cfg):
    """Called once per CLOSED candle k."""
    s, c = p["side"], X.c[k]
    m = cfg["sl_mode"]
    if m.startswith("Trailing") and _is_ref(m):
        lvl = ref_level(m, s, X, k)
        if not np.isnan(lvl) and s * (c - lvl) > 0:
            _raise(p, lvl)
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
    return None


def simulate(X, sig, start, cfg, px=None):
    """Bar-level backtest.  Signal on candle N -> entry at N+1 open; SL checked before target (conservative)."""
    n, o, h, l, c, T = X.n, X.o, X.h, X.l, X.c, X.t
    trades = []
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
        pending, res, k = None, None, chk
        while k < n:
            if pending:
                res = (o[k], pending, k)
                break
            r = check_exit(pos, h[k], l[k], o[k])
            if r:
                res = (r[0], r[1], k)
                break
            price_trails(pos, h[k], l[k], cfg)
            bar_trails(pos, X, k, cfg)
            pending = signal_exit(pos, X, k, cfg, sig)
            k += 1
        if res is None:
            res = (c[n - 1], pending or "End of data", n - 1)
        xp, why, kx = res
        trades.append(make_record(cfg, pos, xp, T[kx], why, eb_time=T[eb]))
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
    if key == "options":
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


def make_record(cfg, pos, exit_px, t_exit, why, eb_time=None):
    s = pos["side"]
    pts = s * (exit_px - pos["entry"])
    gross = pts * pos["qty"]
    ch = charges(cfg, s, pos["entry"], exit_px, pos["qty"])
    so = pos["sig_ohlc"]
    return {"Entry Time (IST)": fmt_ts(eb_time or pos["t_entry"]), "Exit Time (IST)": fmt_ts(t_exit),
            "Side": "LONG" if s == 1 else "SHORT", "Recommendation": reco(s, cfg["segment"]),
            "Entry Price": round(pos["entry"], 4), "Exit Price": round(float(exit_px), 4),
            "SL Price": None if pos["init_sl"] is None else round(pos["init_sl"], 4),
            "Target Price": None if pos["init_tgt"] is None else round(pos["init_tgt"], 4),
            "Signal Candle Open": round(so[0], 4), "Signal Candle High": round(so[1], 4),
            "Signal Candle Low": round(so[2], 4), "Signal Candle Close": round(so[3], 4),
            "Highest Price": round(pos["hi"], 4), "Lowest Price": round(pos["lo"], 4),
            "Points": round(pts, 4), "Qty": pos["qty"], "PnL": round(gross, 2), "Charges": round(ch, 2),
            "Net PnL": round(gross - ch, 2), "Exit Reason": why}


def compute_metrics(tr: pd.DataFrame):
    keys = ["Total trades", "Winning trades", "Losing trades", "Points won", "Points lost", "Net points",
            "Accuracy %", "Sharpe ratio", "Profit factor", "Risk reward", "Max drawdown", "Total charges",
            "PnL before charges", "PnL after charges", "Expectancy"]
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
            "PnL after charges": round(float(net.sum()), 2), "Expectancy": round(float(net.mean()), 2)}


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
            for t, key in (("CE", "ce"), ("PE", "pe")):
                stk = atm if d[f"{key}_mode"] == "ATM" else d[f"{key}_strike"]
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


def dhan_order_leg(cfg, side, spot, entry=True, info=None):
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
    res = dhan_place(cfg, info["secid"], info["seg"], info["txn"], d["qty"], otype, info["product"], price)
    res["info"] = info
    return res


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


def w_txt(label, key, default="", box=st, **kw):
    st.session_state.setdefault(key, default)
    return box.text_input(label, key=key, **kw)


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
            F["adx"]["min"] = w_num("Min", "sb_f_adx_min", 20.0, box=c2, min_value=0.0, max_value=100.0)
            F["adx"]["max"] = w_num("Max", "sb_f_adx_max", 60.0, box=c3, min_value=0.0, max_value=100.0)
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
            F["angle"]["min"] = w_num("Min", "sb_f_angle_min", 0.0, box=c1, min_value=0.0, max_value=100.0)
            F["angle"]["max"] = w_num("Max", "sb_f_angle_max", 100.0, box=c2, min_value=0.0, max_value=100.0)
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
        sel = w_sel("Ticker", "sb_tk", TICK_OPTIONS, CUSTOM_LABEL)
        if sel == CUSTOM_LABEL:
            sym = (w_txt("Custom ticker  (A/B = ratio, e.g. ^NSEI/USDINR=X)", "sb_custom", "KAYNES.NS").strip().upper() or "KAYNES.NS")
        else:
            sym = TICK_FLAT[sel]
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
        sl_pts = w_num("SL points (also used as fallback)", "sb_sl_pts", 20.0, min_value=0.0001, format="%.4f")
        sl_pct = 1.0
        if sl_mode == "Fixed percentage":
            sl_pct = w_num("SL %", "sb_sl_pct", 1.0, min_value=0.01)
        atr_len = 14
        sl_atr = 1.5
        if sl_mode == "ATR based SL":
            atr_len = w_num("ATR length", "sb_atr_len", 14, min_value=1)
            sl_atr = w_num("SL = ATR ×", "sb_sl_atr", 1.5, min_value=0.1)
        st_n, st_l, st_k = 10.0, 0.0, 5.0
        if sl_mode == "Step trail (n / l / k)":
            st.caption("Initial SL = entry−n. Once price moves +k, SL = entry+l. Beyond entry+n, SL follows 1:1.")
            c1, c2, c3 = st.columns(3)
            st_n = w_num("n", "sb_st_n", 10.0, box=c1, min_value=0.0001)
            st_l = w_num("l", "sb_st_l", 0.0, box=c2)
            st_k = w_num("k", "sb_st_k", 5.0, box=c3, min_value=0.0)
        swing_k = 3
        if "swing" in sl_mode.lower():
            swing_k = w_num("Swing pivot strength", "sb_swing_k", 3, min_value=1)

        st.subheader("Target")
        tg_mode = w_sel("Target type", "sb_tg_mode", TG_MODES, "Custom points")
        tg_pts = w_num("Target points", "sb_tg_pts", 40.0, min_value=0.0001, format="%.4f")
        tg_pct, tg_atr, tg_rr = 2.0, 3.0, 2.0
        if tg_mode == "Fixed percentage":
            tg_pct = w_num("Target %", "sb_tg_pct", 2.0, min_value=0.01)
        if tg_mode == "ATR based target":
            atr_len = w_num("ATR length", "sb_atr_len", 14, min_value=1)
            tg_atr = w_num("Target = ATR ×", "sb_tg_atr", 3.0, min_value=0.1)
        if tg_mode == "Risk reward":
            tg_rr = w_num("Reward : 1 risk  (1:2 → 2)", "sb_tg_rr", 2.0, min_value=0.1)
        if "swing" in tg_mode.lower() and "swing" not in sl_mode.lower():
            swing_k = w_num("Swing pivot strength", "sb_swing_k", 3, min_value=1)
        xma, xfast, xslow = "EMA", 9, 21
        if "Reverse EMA crossover" in (sl_mode, tg_mode):
            c1, c2, c3 = st.columns(3)
            xma = w_sel("MA", "sb_xma", ["EMA", "SMA"], "EMA", box=c1)
            xfast = w_num("Fast", "sb_xfast", 9, box=c2, min_value=1)
            xslow = w_num("Slow", "sb_xslow", 21, box=c3, min_value=2)
        if sl_mode in EXIT_MODES or tg_mode in EXIT_MODES:
            st.caption("⚠ Exit-by-signal modes have no hard stop-loss.")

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

        st.subheader("Dhan")
        dhan_orders = w_chk("Place orders on Dhan (live trading)", "sb_dhan_orders", False)
        creds = {"client_id": "", "token": ""}
        D = {"qty": qty, "ce_mode": "ATM", "pe_mode": "ATM", "ce_strike": 0.0, "pe_strike": 0.0,
             "entry_type": "MARKET", "exit_type": "MARKET", "product": "INTRADAY", "limit_offset": 0.0}
        if use_dhan or dhan_orders:
            creds["client_id"] = w_txt("Dhan client id", "sb_dh_cid", "").strip()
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
            D["qty"] = w_num("Order quantity (lot size - editable, SEBI changes it)", "sb_dh_qty", default_qty(sym, dseg), min_value=1)
            c1, c2 = st.columns(2)
            D["entry_type"] = w_sel("Entry order", "sb_dh_entry", ["MARKET", "LIMIT"], "MARKET", box=c1)
            D["exit_type"] = w_sel("Square-off order", "sb_dh_exit", ["MARKET", "LIMIT"], "MARKET", box=c2)
            if "LIMIT" in (D["entry_type"], D["exit_type"]):
                D["limit_offset"] = w_num("Limit offset from LTP (points)", "sb_dh_off", 0.0)
            st.session_state["_dhan_cfg_preview"] = {"segment": dseg, "sym": sym}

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
        xma=xma, xfast=int(xfast), xslow=int(xslow), costs_on=costs_on, brk_flat=float(brk_flat),
        brk_delivery=float(brk_del), opt_prem=float(opt_prem), opt_delta=float(opt_delta),
        dhan_orders=dhan_orders, dhan=D, notif=N)
    if dhan_orders and segment == "Spot / no segment":
        cfg["segment"] = "Stocks intraday"
    return cfg


# ----------------------------------------------------------------------------
# Charts & exports
# ----------------------------------------------------------------------------
def rbreaks(sym, tf):
    if "/" in sym or ticker_class(sym) == "crypto":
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


def candle_fig(df, overlays, title, sym, tf, trades=None, pos=None, height=520, max_bars=1500, uirev="x"):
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
    if pos:
        fig.add_hline(y=pos["entry"], line=dict(color="#4aa3ff", dash="dot"), annotation_text="Entry")
        if pos["sl"] is not None:
            fig.add_hline(y=pos["sl"], line=dict(color="#ff5252", dash="dash"), annotation_text="SL")
        if pos["tgt"] is not None:
            fig.add_hline(y=pos["tgt"], line=dict(color="#00e676", dash="dash"), annotation_text="Target")
    fig.update_layout(title=title, template="plotly_dark", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_rangeslider_visible=False, uirevision=uirev, legend=dict(orientation="h", y=1.02, x=0),
                      xaxis=dict(rangebreaks=rbreaks(sym, tf)))
    return fig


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
    sl = cfg["sl_mode"] + (f" ({cfg['sl_pts']:g} pts)" if cfg["sl_mode"] in ("Custom points", "Trailing SL (points)", "Risk reward (SL = points)") else "")
    tg = cfg["tg_mode"] + (f" ({cfg['tg_pts']:g} pts)" if cfg["tg_mode"] == "Custom points" else
                           f" (1:{cfg['tg_rr']:g})" if cfg["tg_mode"] == "Risk reward" else "")
    on = [k.upper() for k, v in cfg["flt"].items() if k not in ("ma", "xtype") and v.get("on")]
    on += [k for k, v in cfg["flt"]["ma"].items() if v]
    return {"Ticker": cfg["sym"], "Timeframe / Period": f"{cfg['tf']} / {cfg['period']}", "Source": cfg["source"],
            "Strategy": cfg["strategy"], "Segment": cfg["segment"], "Qty": cfg["qty"], "Stop-loss": sl, "Target": tg,
            "Filters": ", ".join(on) or "none", "Flip": cfg["flip"], "Costs": cfg["costs_on"],
            "Dhan orders": cfg["dhan_orders"]}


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
    tr = pd.DataFrame(simulate(X, sig, start, cfg, px))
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
            "extras": ex, "cfg": cfg, "bars": len(df) - start, "warm": start}


def tab_backtest(cfg):
    st.subheader("🧪 Backtesting")
    st.dataframe(pd.DataFrame([cfg_summary(cfg)]), hide_index=True, **STRETCH)
    st.caption("Rules: signal on candle N → entry at N+1 open · long: low vs SL first, then high vs target · "
               "short: high vs SL first, then low vs target (conservative, no tick data).")
    if st.button("▶ Run backtest", type="primary", key="bt_run"):
        with st.spinner("Fetching data (0.3 s throttled) and testing…"):
            st.session_state["bt"] = run_backtest(copy.deepcopy(cfg))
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
    show_metrics(r["m"])
    st.markdown("#### Trades")
    if len(r["tr"]):
        show_cols = ["Entry Time (IST)", "Exit Time (IST)", "Recommendation", "Entry Price", "Exit Price", "SL Price",
                     "Target Price", "Signal Candle Open", "Signal Candle High", "Signal Candle Low",
                     "Signal Candle Close", "Points", "PnL", "Charges", "Net PnL", "Exit Reason"]
        st.dataframe(r["tr"][show_cols], hide_index=True, **STRETCH)
        downloads(r["tr"], f"backtest_{slug(c['sym'])}_{c['tf']}", "bt")
    else:
        st.info("No trades were generated for this configuration.")
    st.markdown("#### Chart")
    ex = r["extras"]
    names = ["Ratio"] + ([ex["t1"][0], ex["t2"][0]] if ex else [])
    figs = [candle_fig(r["df"], r["ov"], f"{c['sym']} ({c['tf']})", c["sym"], c["tf"], trades=r["tr"], uirev="bt")]
    if ex:
        for k in ("t1", "t2"):
            nm, d, ov = ex[k]
            figs.append(candle_fig(d, ov, f"{nm} ({c['tf']})", nm, c["tf"], height=380, uirev=f"bt{k}"))
    for i, f in enumerate(figs):
        st.plotly_chart(f, key=f"bt_chart_{i}", **STRETCH)


# ----------------------------------------------------------------------------
# Live trading
# ----------------------------------------------------------------------------
def live_state():
    if "live" not in st.session_state:
        st.session_state["live"] = dict(running=False, pos=None, trades=[], log=[], last_sig_ts=None, ltp=None, err=None,
                                        cfg=None, armed={}, fired=False, last_tick=None, view=None, warn=[], stale=False,
                                        ids=None, order_log=[], started=None, first=True, gap={}, info={}, sig_age=None)
    return st.session_state["live"]


def logmsg(L, txt):
    L["log"].append(f"{pd.Timestamp.now(tz=IST).strftime('%H:%M:%S')}  {txt}")
    L["log"] = L["log"][-60:]


def cb_start(cfg):
    L = live_state()
    if L["running"]:
        return
    L.update(running=True, cfg=copy.deepcopy(cfg), last_sig_ts=None, armed={}, fired=False, err=None, first=True,
             started=pd.Timestamp.now(tz=IST))
    logmsg(L, f"Live started: {cfg['sym']} {cfg['tf']} {cfg['strategy']}")


def close_position(L, price, reason):
    cfg, p = L["cfg"], L["pos"]
    if not p or cfg is None:
        return
    if cfg["dhan_orders"] and p.get("order"):
        res = dhan_order_leg(cfg, p["side"], price, False, info=p["order"])
        L["order_log"].append({"when": fmt_ts(pd.Timestamp.now(tz=IST)), "leg": "EXIT", **{k: res.get(k) for k in ("ok", "resp")}})
    now = pd.Timestamp.now(tz=IST)
    rec = make_record(cfg, p, price, now, reason)
    rec.update({"Ticker": cfg["sym"], "Timeframe": cfg["tf"], "Strategy": cfg["strategy"],
                "Duration": str(now - pd.Timestamp(p["t_entry"])).split(".")[0]})
    rec["Entry Time (IST)"] = fmt_ts(p["t_entry"])
    L["trades"].append(rec)
    L["pos"] = None
    if cfg["sp"].get(cfg["strategy"], {}).get("repeat"):
        L["fired"] = False
    logmsg(L, f"EXIT {rec['Recommendation']} @ {rec['Exit Price']} ({reason}) pts={rec['Points']} net={rec['Net PnL']}")
    for m in notify(cfg, f"EXIT {cfg['sym']} - {reason}", f"{rec['Recommendation']} entry {rec['Entry Price']} exit {rec['Exit Price']} "
                                                          f"points {rec['Points']} net PnL {rec['Net PnL']}"):
        logmsg(L, m)


def cb_stop():
    L = live_state()
    if L["pos"] and L["ltp"] is not None:
        close_position(L, L["ltp"], "Stopped by user")
    L["running"] = False
    logmsg(L, "Live stopped")


def cb_square():
    L = live_state()
    if L["pos"] and L["ltp"] is not None:
        close_position(L, L["ltp"], "Manual square-off")


def live_enter(L, cfg, X, side, ltp, i_sig):
    now = pd.Timestamp.now(tz=IST)
    qty = cfg["dhan"]["qty"] if cfg["dhan_orders"] else cfg["qty"]
    pos = open_pos(cfg, side, ltp, X, max(i_sig, 0), now, qty=qty)
    pos["last_bar"] = X.t[-2] if X.n >= 2 else None
    pos["order"] = None
    if cfg["dhan_orders"]:
        res = dhan_order_leg(cfg, side, ltp, True)
        pos["order"] = res.get("info")
        L["order_log"].append({"when": fmt_ts(now), "leg": "ENTRY", **{k: res.get(k) for k in ("ok", "resp")}})
        logmsg(L, f"Dhan entry order ok={res.get('ok')} {str(res.get('resp'))[:80]}")
    L["pos"] = pos
    logmsg(L, f"ENTRY {reco(side, cfg['segment'])} @ {ltp:.4f} SL={pos['sl']} TGT={pos['tgt']}")
    for m in notify(cfg, f"ENTRY {cfg['sym']} {reco(side, cfg['segment'])}", f"price {ltp} SL {pos['sl']} target {pos['tgt']}"):
        logmsg(L, m)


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
    L["view"] = {"df": df.iloc[-k:], "ov": ov, "extras": ex}
    if L["first"]:
        L["first"] = False
        if i >= 0:
            L["last_sig_ts"] = X.t[i]       # ignore signals that already fired before Start
    pos = L["pos"]
    if pos:
        r = check_exit(pos, ltp, ltp, None)                  # tick mode: SL/target vs LTP
        if r:
            close_position(L, r[0], r[1])
        else:
            price_trails(pos, ltp, ltp, cfg)
            if i >= 1 and X.t[i] != pos["last_bar"]:
                pos["last_bar"] = X.t[i]
                bar_trails(pos, X, i, cfg)
                why = signal_exit(pos, X, i, cfg, sig)
                if why:
                    close_position(L, ltp, why)
    if L["pos"] is None and L["running"]:
        if cfg["strategy"] in IMMEDIATE:
            side = immediate_live(L, cfg, X, ltp)
            if side:
                live_enter(L, cfg, X, side, ltp, i)
        elif i >= 1 and sig[i] != 0 and (L["last_sig_ts"] is None or X.t[i] > L["last_sig_ts"]):
            L["last_sig_ts"] = X.t[i]                        # signal on candle N → enter now (start of N+1)
            live_enter(L, cfg, X, int(sig[i]), ltp, i)


def live_panel():
    """Fragment body - only this block re-runs every few seconds."""
    L = live_state()
    cfg = L["cfg"] or st.session_state.get("_cfg_now")
    if L["running"]:
        try:
            live_tick(L)
        except Exception as e:  # noqa
            L["err"] = f"{type(e).__name__}: {e}"
    pos, ltp = L["pos"], L["ltp"]
    if L["running"] and pos:
        st.success(f"🟢 **POSITION ACTIVE — {reco(pos['side'], cfg['segment'])}**  ·  entered {fmt_ts(pos['t_entry'])} IST")
    elif L["running"]:
        st.info("🔵 **Running — no open position, waiting for a signal**")
    else:
        st.warning("⏹ **Stopped** — press Start to begin live trading" + ("  ·  position closed" if not pos else ""))
    if L["err"]:
        st.error(f"Data error (will retry automatically): {L['err']}")
    if L["stale"] and L["running"]:
        st.caption("⚠ Latest candle is old - market may be closed; values are not changing.")
    for w in L["warn"]:
        st.caption(f"⚠ {w}")
    if ltp is None:
        st.caption("No live data yet.")
        return
    c = st.columns(5)
    c[0].metric("LTP", f"{ltp:,.4f}".rstrip("0").rstrip("."))
    if pos:
        pts = pos["side"] * (ltp - pos["entry"])
        gross = pts * pos["qty"]
        c[1].metric("Entry", f"{pos['entry']:,.4f}".rstrip("0").rstrip("."))
        c[2].metric("Stop-loss", "—" if pos["sl"] is None else f"{pos['sl']:,.4f}".rstrip("0").rstrip("."))
        c[3].metric("Target" + (" (display)" if pos["tgt_disp"] else ""), "—" if pos["tgt"] is None else f"{pos['tgt']:,.4f}".rstrip("0").rstrip("."))
        c[4].metric("Live PnL", f"{gross:,.2f}", f"{pts:,.2f} pts")
        d = st.columns(5)
        d[0].metric("Highest in trade", f"{pos['hi']:,.4f}".rstrip("0").rstrip("."))
        d[1].metric("Lowest in trade", f"{pos['lo']:,.4f}".rstrip("0").rstrip("."))
        d[2].metric("Distance to SL", "—" if pos["sl"] is None else f"{pos['side'] * (ltp - pos['sl']):,.4f}".rstrip("0").rstrip("."))
        d[3].metric("Distance to target", "—" if pos["tgt"] is None else f"{pos['side'] * (pos['tgt'] - ltp):,.4f}".rstrip("0").rstrip("."))
        d[4].metric("Duration", str(pd.Timestamp.now(tz=IST) - pd.Timestamp(pos["t_entry"])).split(".")[0])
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
    if pos and cfg:
        if pos["sl"] is not None:
            lines.append(f"- **Exit:** SL in `{pos['side'] * (ltp - pos['sl']):,.4f}`")
        if pos["tgt"] is not None and not pos["tgt_disp"]:
            lines.append(f"- **Exit:** target in `{pos['side'] * (pos['tgt'] - ltp):,.4f}`")
        if cfg["sl_mode"] in EXIT_MODES or cfg["tg_mode"] in EXIT_MODES:
            lines.append("- **Exit:** waiting for opposite signal / reverse crossover on candle close")
    if L["sig_age"]:
        s, a = L["sig_age"]
        lines.append(f"- Last strategy signal: **{reco(s, cfg['segment'])}**, {a} candle(s) ago")
    b2.markdown("\n".join(lines) if lines else "_No gap metrics for this strategy._")
    if L["last_tick"] is not None:
        st.caption(f"Last update {L['last_tick'].strftime('%H:%M:%S')} IST · refresh every {LIVE_REFRESH_SEC}s · "
                   f"≥{REQUEST_DELAY}s between data requests")
    v = L["view"]
    if v:
        st.plotly_chart(candle_fig(v["df"], v["ov"], f"{cfg['sym']} ({cfg['tf']})", cfg["sym"], cfg["tf"], pos=pos, height=520, uirev="live"),
                        key="live_chart", **STRETCH)
        if v["extras"]:
            for k in ("t1", "t2"):
                nm, d, ov = v["extras"][k]
                st.plotly_chart(candle_fig(d, ov, f"{nm} ({cfg['tf']})", nm, cfg["tf"], height=340, uirev=f"live{k}"),
                                key=f"live_{k}", **STRETCH)
    with st.expander("Activity log"):
        st.code("\n".join(reversed(L["log"][-25:])) or "—")


def tab_live(cfg):
    st.subheader("📡 Live trading")
    L = live_state()
    shown = L["cfg"] if L["running"] and L["cfg"] else cfg
    st.dataframe(pd.DataFrame([cfg_summary(shown)]), hide_index=True, **STRETCH)
    if L["running"] and shown is not cfg:
        st.caption("Running with the configuration above (sidebar edits apply after Stop → Start).")
    c1, c2, c3 = st.columns(3)
    c1.button("▶ Start", type="primary", on_click=cb_start, args=(cfg,), disabled=L["running"], key="lv_start")
    c2.button("⏹ Stop (square off & stop)", on_click=cb_stop, disabled=not L["running"], key="lv_stop")
    c3.button("✖ Manual square-off", on_click=cb_square, disabled=not (L["running"] and L["pos"]), key="lv_sq")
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
                st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH) if rows else st.warning(str(ids))
            if L["order_log"]:
                st.dataframe(pd.DataFrame(L["order_log"]), hide_index=True, **STRETCH)
    frag = st.fragment(run_every=LIVE_REFRESH_SEC if L["running"] else None)(live_panel)
    frag()


# ----------------------------------------------------------------------------
# Trade history (live trades only)
# ----------------------------------------------------------------------------
def history_panel():
    L = live_state()
    tr = pd.DataFrame(L["trades"])
    if tr.empty:
        st.info("No live trades yet. Trades appear here automatically as soon as they are squared off or exited.")
        return
    m = compute_metrics(tr)
    show_metrics({k: m[k] for k in ["Total trades", "Winning trades", "Losing trades", "Accuracy %", "Points won",
                                    "Points lost", "Net points", "PnL before charges", "Total charges", "PnL after charges"]})
    cols = ["Entry Time (IST)", "Exit Time (IST)", "Ticker", "Timeframe", "Strategy", "Recommendation", "Entry Price",
            "Exit Price", "Highest Price", "Lowest Price", "Points", "Qty", "PnL", "Charges", "Net PnL", "Duration", "Exit Reason"]
    st.dataframe(tr[[c for c in cols if c in tr.columns]].iloc[::-1], hide_index=True, **STRETCH)
    downloads(tr, "live_trades", "hist")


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
    lab = next((k for k, v in TICK_FLAT.items() if v == r["Symbol"]), None)
    if lab:
        st.session_state["sb_tk"] = lab
    else:
        st.session_state["sb_tk"], st.session_state["sb_custom"] = CUSTOM_LABEL, r["Symbol"]
    st.session_state.update({"sb_tf": r["TF"], "sb_period": r["Period"], "sb_sl_mode": "Custom points",
                             "sb_sl_pts": float(r["SL pts"]), "sb_tg_mode": "Custom points", "sb_tg_pts": float(r["Target pts"])})
    st.session_state["opt_applied"] = f"Applied rank {r['Rank']}: {r['Symbol']} {r['TF']}/{r['Period']} SL {r['SL pts']} / T {r['Target pts']}"


def tab_optimize(cfg):
    st.subheader("🎯 Optimization")
    st.caption("Uses the strategy + entry filters currently set in the sidebar; searches timeframe / period / SL / target.")
    c1, c2 = st.columns(2)
    names = c1.multiselect("Tickers", TICK_OPTIONS[:-1], default=["Indices · NIFTY 50"], key="op_tk")
    custom = c2.text_input("Custom tickers (comma separated; A/B = ratio)", "", key="op_custom")
    c1, c2 = st.columns(2)
    tfs = c1.multiselect("Timeframes", TF_LIST, default=["1m"], key="op_tf")
    allp = sorted({p for v in TF_PERIODS.values() for p in v}, key=period_days)
    pers = c2.multiselect("Periods", allp, default=["7d"], key="op_per")
    methods = st.multiselect("SL / target search (combine freely)", ["Auto grid", "Greedy search", "Manual lists"],
                             default=["Auto grid"], key="op_methods")
    man_sl, man_tg = "", ""
    if "Manual lists" in methods:
        m1, m2 = st.columns(2)
        man_sl = m1.text_input("Manual SL points (comma separated)", "10,20,30", key="op_msl")
        man_tg = m2.text_input("Manual target points (comma separated)", "20,40,60", key="op_mtg")
    c1, c2, c3, c4 = st.columns(4)
    obj = c1.selectbox("Optimize by", OBJECTIVES, key="op_obj")
    rr_t = c2.number_input("RR (1:x)", 0.5, 20.0, 2.0, 0.5, key="op_rr")
    min_acc = c2.number_input("Target accuracy %", 1.0, 100.0, 90.0, 1.0, key="op_acc")
    min_tr = c3.number_input("Min trades", 1, 10000, 30, 1, key="op_mintr")
    min_comb = c4.number_input("Min combinations / series", 10, 5000, 150, 10, key="op_mincomb")
    top_n = c4.number_input("Rows to show", 5, 500, 50, 5, key="op_top")
    syms = [TICK_FLAT[n] for n in names] + [s.strip().upper() for s in custom.split(",") if s.strip()]
    pairs = [(t, p) for t in tfs for p in pers if p in TF_PERIODS[t]]
    st.caption(f"{len(syms)} tickers × {len(pairs)} timeframe/period pairs · ≥{REQUEST_DELAY}s between requests")
    if st.button("🚀 Run optimization", type="primary", key="op_run", disabled=not (syms and pairs and methods)):
        rows, skipped = [], []
        prog = st.progress(0.0, text="Starting…")
        total = len(syms) * len(pairs)
        done = 0
        for sym in syms:
            for tf, per in pairs:
                done += 1
                prog.progress(done / total, text=f"{sym} {tf}/{per} ({done}/{total})")
                cc = {**cfg, "sym": sym, "tf": tf, "period": per}
                df, ex, start, msg = load_for(cc, sym, tf, per)
                if df is None:
                    skipped.append(f"{sym} {tf}/{per}: {msg}")
                    continue
                X = Ctx(df, tf, cc["swing_k"])
                sig, info, gap, px = build_signals(X, cc, start)
                a = X.atr(14)[start:]
                atr = float(np.nanmedian(a)) if np.isfinite(a).any() else float(np.nanmedian(X.h - X.l))
                cc["qty"] = cfg["qty"]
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
                rr_only = obj.startswith("Risk")
                if "Auto grid" in methods:
                    n_sl = max(6, math.ceil(math.sqrt(min_comb * 1.5)))
                    if rr_only:
                        n_sl = int(min_comb)
                    rrs = [rr_t] if rr_only else list(np.linspace(0.5, 5.0, max(5, math.ceil(min_comb / n_sl))))
                    for mlt in np.linspace(0.2 if rr_only else 0.3, 6.0 if rr_only else 3.5, n_sl):
                        for rr in rrs:
                            ev(mlt * atr, mlt * atr * rr)
                if "Greedy search" in methods:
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
                if "Manual lists" in methods:
                    try:
                        for s_ in [float(x) for x in man_sl.split(",") if x.strip()]:
                            for t_ in ([s_ * rr_t] if rr_only else [float(x) for x in man_tg.split(",") if x.strip()]):
                                ev(s_, t_)
                    except ValueError:
                        pass
                nz = np.flatnonzero(sig[-3:])
                now_sig = "—"
                if len(nz):
                    j = len(sig) - 3 + nz[-1]
                    now_sig = f"{reco(int(sig[j]), cc['segment'])} ({len(sig) - 1 - j} bars ago)"
                for sc, (sl, tg), m in local:
                    rows.append({"Symbol": sym, "TF": tf, "Period": per, "SL pts": sl, "Target pts": tg,
                                 "Trades": m["Total trades"], "Accuracy %": m["Accuracy %"], "Net points": m["Net points"],
                                 "Net PnL": m["PnL after charges"], "Profit factor": m["Profit factor"],
                                 "RR": m["Risk reward"], "Sharpe": m["Sharpe ratio"], "Expectancy": m["Expectancy"],
                                 "Max DD": m["Max drawdown"], "Score": sc, "Signal now": now_sig})
        prog.empty()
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
    if st.session_state.get("opt_applied"):
        st.success(st.session_state["opt_applied"] + " - sidebar updated.")
    rows = st.session_state.get("opt_rows")
    if rows is None:
        return
    note, skipped, tested = st.session_state.get("opt_note", ("", [], 0))
    if note:
        st.warning(note)
    for s in skipped[:10]:
        st.caption(f"skipped {s}")
    if not rows:
        st.info("No results.")
        return
    df = pd.DataFrame(rows)
    st.caption(f"{tested} combinations tested · ranked by **{obj}**")
    st.dataframe(df.drop(columns=["Score"]), hide_index=True, **STRETCH)
    downloads(df.drop(columns=["Score"]), "optimization", "opt")
    a1, a2 = st.columns([2, 1])
    pick = a1.selectbox("Apply result to sidebar", df["Rank"].tolist(),
                        format_func=lambda r: f"#{r}  {df.loc[df['Rank'] == r, 'Symbol'].iloc[0]}  {df.loc[df['Rank'] == r, 'TF'].iloc[0]}/"
                                              f"{df.loc[df['Rank'] == r, 'Period'].iloc[0]}  SL {df.loc[df['Rank'] == r, 'SL pts'].iloc[0]}  "
                                              f"T {df.loc[df['Rank'] == r, 'Target pts'].iloc[0]}", key="op_pick")
    a2.button("Apply to sidebar", on_click=apply_opt, args=(int(pick) - 1,), key="op_apply")


# ----------------------------------------------------------------------------
# Screener
# ----------------------------------------------------------------------------
CRYPTO_MAJORS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK", "LTC", "BCH", "NEAR", "ATOM",
                 "TRX", "XLM", "ETC", "FIL"]


def tab_screener(cfg):
    st.subheader("🔎 Screener")
    st.caption("Scans a universe with the sidebar strategy / filters / SL / target. Every data request is spaced ≥0.3 s.")
    c1, c2, c3, c4 = st.columns(4)
    uni = c1.selectbox("Universe", ["Nifty 50 stocks", "Crypto majors", "Custom list"], key="sc_uni")
    tf = c2.selectbox("Timeframe", TF_LIST, index=TF_LIST.index(cfg["tf"]), key="sc_tf")
    per_opts = TF_PERIODS[tf]
    per = c3.selectbox("History period", per_opts, index=per_opts.index(TF_DEFAULT_PERIOD[tf]) if TF_DEFAULT_PERIOD[tf] in per_opts else 0, key="sc_per")
    win = c4.number_input("Recent window (candles)", 1, 500, 10, key="sc_win")
    custom = st.text_input("Custom tickers (comma separated)", "RELIANCE.NS, TCS.NS", key="sc_custom") if uni == "Custom list" else ""
    syms = ([f"{s}.NS" for s in NIFTY50_STOCKS] if uni == "Nifty 50 stocks"
            else [f"{s}-USD" for s in CRYPTO_MAJORS] if uni == "Crypto majors"
            else [s.strip().upper() for s in custom.split(",") if s.strip()])
    st.caption(f"{len(syms)} symbols → about {len(syms) * REQUEST_DELAY:.0f}s minimum")
    if st.button("🔎 Scan", type="primary", key="sc_run"):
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
        st.session_state["sc_res"] = (pd.DataFrame(rows), errs)
    res = st.session_state.get("sc_res")
    if res:
        df, errs = res
        if len(df):
            st.dataframe(df, hide_index=True, **STRETCH)
            downloads(df, "screener", "sc")
        else:
            st.info("No signals found in the selected universe.")
        if errs:
            with st.expander(f"{len(errs)} symbols skipped"):
                st.write("\n".join(errs))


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
    pos = open_pos(cfg, side, base, X, j, X.t[j])
    risk = abs(base - pos["sl"]) if pos["sl"] is not None else cfg["sl_pts"]
    fav = side * (now_px - fill) if not np.isnan(fill) else np.nan
    best = worst = np.nan
    if j + 1 < n and not np.isnan(fill):
        hi, lo = X.h[j + 1:], X.l[j + 1:]
        best = float(np.max(side * ((hi if side == 1 else lo) - fill)))
        worst = float(np.min(side * ((lo if side == 1 else hi) - fill)))
    f_arr = info.get("_fast", (X.ema(9), 0))[0]
    s_arr = info.get("_slow", (X.ema(21), 0))[0]
    vavg = X.sma(20, "v")[-1]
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
            "Scanned At": fmt_ts(now), "Strategy": cfg["strategy"]}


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


def ca_figure(df, X, start, sel, title, sym, tf, levels=None):
    from plotly.subplots import make_subplots
    s0 = start if len(df) - start >= 60 else max(len(df) - 300, 0)
    s0 = max(s0, len(df) - 2500)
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
    rh = [1.0] if not panels else [0.56] + [0.44 / len(panels)] * len(panels)
    fig = make_subplots(rows=1 + len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=rh)
    fig.add_trace(go.Candlestick(x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="Price",
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), row=1, col=1)
    pal = ["#f5a623", "#4aa3ff", "#b57bff", "#ffd400", "#00e5ff", "#ff7ab6", "#9be15d", "#ff9f6e"]

    def add(lab, arr, sty, col, row, i):
        y = np.asarray(arr, float)[s0:]
        if sty == "bar":
            colors = np.asarray(col, object)[s0:].tolist() if isinstance(col, list) else \
                ["#26a69a" if (v >= 0 or np.isnan(v)) else "#ef5350" for v in y]
            fig.add_trace(go.Bar(x=x, y=y, name=lab, marker_color=colors, opacity=0.8), row=row, col=1)
        else:
            fig.add_trace(go.Scatter(x=x, y=y, name=lab, mode="markers" if sty == "dot" else "lines",
                                     marker=dict(size=3, color=col or pal[i % 8]), line=dict(width=1.5, color=col or pal[i % 8])),
                          row=row, col=1)
    for i, (lab, arr, sty, col) in enumerate(over):
        add(lab, arr, sty, col, 1, i)
    for r, (name, traces, hl) in enumerate(panels, start=2):
        for j, (lab, arr, sty, col) in enumerate(traces):
            add(lab, arr, sty, col, r, j)
        for v in hl:
            fig.add_hline(y=v, row=r, col=1, line=dict(color="#777", width=1, dash="dot"))
        fig.update_yaxes(title_text=name, row=r, col=1)
    if levels:
        lo_, hi_ = float(d["low"].min()), float(d["high"].max())
        pad = (hi_ - lo_) * 0.15
        for lv in levels:
            if lo_ - pad <= lv["Price"] <= hi_ + pad:
                fig.add_hline(y=lv["Price"], row=1, col=1, line=dict(color=LVL_COL.get(lv["Group"], "#999"), width=1, dash="dash"),
                              annotation_text=lv["Level"], annotation_position="right", annotation_font_size=10)
    fig.update_layout(title=title, template="plotly_dark", height=520 + 150 * len(panels), margin=dict(l=10, r=60, t=40, b=10),
                      xaxis_rangeslider_visible=False, uirevision=f"ca_{sym}_{tf}", legend=dict(orientation="h", y=1.03, x=0),
                      bargap=0)
    fig.update_xaxes(rangebreaks=rbreaks(sym, tf), rangeslider_visible=False)
    return fig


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


def ca_use_sidebar(sym):
    st.session_state["ca_custom"] = sym
    st.session_state["ca_tk"] = []


def tab_analysis(cfg):
    st.subheader("📊 Chart analysis")
    st.caption("Pick tickers (ratio tickers like A/B supported), timeframe, period and any indicators. "
               "Indicators only draw if selected; the level read-out always appears below the chart.")
    c1, c2 = st.columns([3, 2])
    names = c1.multiselect("Tickers", TICK_OPTIONS[:-1], key="ca_tk")
    with c2:
        custom = w_txt("Custom tickers (comma separated, A/B = ratio)", "ca_custom", cfg["sym"])
    st.button("Use sidebar ticker", on_click=ca_use_sidebar, args=(cfg["sym"],), key="ca_use_sb")
    c1, c2, c3, c4 = st.columns(4)
    tf = w_sel("Timeframe", "ca_tf", TF_LIST, cfg["tf"], box=c1)
    per = w_sel("Period", "ca_period", TF_PERIODS[tf], cfg["period"] if cfg["period"] in TF_PERIODS[tf] else TF_DEFAULT_PERIOD[tf], box=c2)
    k = w_num("Swing strength (bars each side)", "ca_k", 3, box=c3, min_value=1, max_value=20)
    mark = w_chk("Mark key levels on chart", "ca_mark", False, box=c4)
    inds = st.multiselect("Indicators (none selected = clean candles)", list(CA_IND.keys()), key="ca_inds")
    sel = {}
    if inds:
        with st.expander("Indicator settings", expanded=True):
            cols = st.columns(min(4, len(inds)))
            for i, nm in enumerate(inds):
                with cols[i % len(cols)]:
                    st.markdown(f"**{nm}**")
                    if CA_IND[nm][1]:
                        sel[nm] = ca_params(nm, CA_IND[nm][1])
                    else:
                        sel[nm] = {}
    syms = [TICK_FLAT[n] for n in names] + [s.strip().upper() for s in custom.split(",") if s.strip()]
    syms = list(dict.fromkeys(syms))[:8]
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
    st.caption(f"Showing {tf_} / {per_}. Change tickers / timeframe and press the button again to reload; indicator changes apply instantly.")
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
            last, prev = float(df["close"].iloc[-1]), float(df["close"].iloc[-2])
            m = st.columns(4)
            m[0].metric(sym, fp(last), f"{(last / prev - 1) * 100:+.2f}%")
            m[1].metric("Bias", an["bias"].split(" ")[0])
            m[2].metric("ATR(14)", fp(an["atr"]))
            m[3].metric("Last candle (IST)", fmt_ts(df.index[-1])[5:16])
            st.plotly_chart(ca_figure(df, X, start, sel, f"{sym} ({tf_})", sym, tf_, an["levels"] if mark else None),
                            key=f"ca_chart_{sym}", **STRETCH)
            if it["ex"]:
                with st.expander("Ratio legs", expanded=True):
                    for key in ("t1", "t2"):
                        nm, d = it["ex"][key]
                        Xe = Ctx(d, tf_, int(k))
                        se = int(d.index.searchsorted(df.index[start]))
                        st.plotly_chart(ca_figure(d, Xe, se, sel, f"{nm} ({tf_})", nm, tf_), key=f"ca_leg_{sym}_{key}", **STRETCH)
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
                       "OB / FVG / sweep detection follows common SMC/ICT definitions; discretionary traders may mark them differently.")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.markdown("<style>div[data-testid='stMetricValue']{font-size:1.25rem}</style>", unsafe_allow_html=True)
    st.title("📈 Algo Trading Platform")
    cfg = render_sidebar()
    st.session_state["_cfg_now"] = cfg
    t1, t2, t3, t4, t5, t6 = st.tabs(["🧪 Backtesting", "📡 Live trading", "📜 Trade history", "🎯 Optimization",
                                      "🔎 Screener", "📊 Chart analysis"])
    with t1:
        tab_backtest(cfg)
    with t2:
        tab_live(cfg)
    with t3:
        tab_history()
    with t4:
        tab_optimize(cfg)
    with t5:
        tab_screener(cfg)
    with t6:
        tab_analysis(cfg)


main()
