"""AlgoDesk - single-file Streamlit trading platform (paper + Dhan).

Run:      streamlit run algo_app.py
Needs:    pip install streamlit plotly yfinance openpyxl requests pandas numpy

Multi-user rule: module level holds constants only. Everything a user changes lives in
st.session_state. The one shared object is the API rate limiter, shared on purpose
because data providers limit by server IP, not by browser session.

No TA libraries. Indicators follow TradingView (Pine) definitions.
"""
import io
import json
import math
import re
import smtplib
import threading
import time
import uuid
from datetime import datetime, timedelta, date
from email.message import EmailMessage
from itertools import product

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

IST = "Asia/Kolkata"

# ───────────────────────── Instruments ─────────────────────────
PRESETS = {
    "Nifty 50": "^NSEI", "Bank Nifty": "^NSEBANK", "Sensex": "^BSESN", "Fin Nifty": "NIFTY_FIN_SERVICE.NS",
    "Nifty Midcap 100": "NIFTY_MIDCAP_100.NS", "Nifty Next 50": "^NSMIDCP", "Nifty 500": "^CRSLDX",
    "Nifty IT": "^CNXIT", "Nifty Pharma": "^CNXPHARMA", "Nifty Auto": "^CNXAUTO", "Nifty Metal": "^CNXMETAL",
    "Nifty FMCG": "^CNXFMCG", "Nifty Energy": "^CNXENERGY", "Nifty Realty": "^CNXREALTY",
    "Nifty PSU Bank": "^CNXPSUBANK", "India VIX": "^INDIAVIX",
    "BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD", "BNB": "BNB-USD",
    "DOGE": "DOGE-USD", "ADA": "ADA-USD",
    "Gold": "GC=F", "Silver": "SI=F", "Crude Oil": "CL=F", "Natural Gas": "NG=F", "Copper": "HG=F",
    "USDINR": "INR=X", "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "JPY=X", "EURINR": "EURINR=X",
    "US 30Y Bond Fut": "ZB=F", "US 10Y Yield": "^TNX", "Dollar Index": "DX-Y.NYB",
    "S&P 500": "^GSPC", "Nasdaq 100": "^NDX", "Dow": "^DJI",
    "Reliance": "RELIANCE.NS", "HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS", "Infosys": "INFY.NS",
    "TCS": "TCS.NS", "SBI": "SBIN.NS", "Kaynes": "KAYNES.NS",
}
ALIASES = {"nifty": "^NSEI", "nifty50": "^NSEI", "banknifty": "^NSEBANK", "sensex": "^BSESN", "usbonds": "ZB=F",
           "gold": "GC=F", "silver": "SI=F", "usdinr": "INR=X", "btc": "BTC-USD", "eth": "ETH-USD",
           "crude": "CL=F", "dxy": "DX-Y.NYB", "indiavix": "^INDIAVIX", "finnifty": "NIFTY_FIN_SERVICE.NS"}
GROUPS = {
    "Broad indices": ["^NSEI", "^NSEBANK", "^BSESN", "^NSMIDCP", "NIFTY_MIDCAP_100.NS"],
    "Sector indices": ["^CNXIT", "^CNXPHARMA", "^CNXAUTO", "^CNXMETAL", "^CNXFMCG", "^CNXENERGY", "^CNXPSUBANK"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD"],
    "Commodities": ["GC=F", "SI=F", "CL=F", "NG=F", "HG=F"],
    "Forex": ["INR=X", "EURUSD=X", "GBPUSD=X", "JPY=X"],
    "Ratios": ["^NSEI/INR=X", "^NSEBANK/^NSEI", "GC=F/SI=F", "ETH-USD/BTC-USD"],
    "Large stocks": ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "SBIN.NS",
                     "BHARTIARTL.NS", "ITC.NS", "LT.NS", "AXISBANK.NS"],
}
RATIO_PRESETS = ["^NSEI/INR=X", "^NSEBANK/^NSEI", "^NSEI/GC=F", "GC=F/SI=F", "ETH-USD/BTC-USD", "^NSEI/ZB=F"]
DIFF_PRESETS = ["^NSEBANK - ^NSEI", "^BSESN - ^NSEI", "GC=F - SI=F"]

# timeframe -> (allowed periods, default period)
TF_PERIODS = {
    "1m": (["1d", "5d", "7d"], "7d"), "3m": (["1d", "5d", "7d"], "7d"),
    "5m": (["1d", "5d", "7d", "60d"], "60d"), "15m": (["1d", "5d", "7d", "60d"], "60d"),
    "1h": (["1mo", "3mo", "6mo", "1y", "2y", "3y"], "3mo"), "4h": (["1mo", "3mo", "6mo", "1y", "2y", "3y"], "6mo"),
    "1d": (["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"], "2y"),
    "3d": (["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"], "5y"),
    "1wk": (["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"], "5y"),
    "1mon": (["1y", "2y", "3y", "5y", "10y", "15y", "20y", "25y", "30y"], "10y"),
}
TF_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440, "3d": 4320,
              "1wk": 10080, "1mon": 43200}
TRADE_TYPES = ["Stocks Intraday", "Stocks Delivery", "Index Options", "Stock Options", "Index Futures",
               "Stock Futures"]
INDEX_META = {  # yahoo symbol: (dhan underlying id, option segment, underlying name, lot, strike step)
    "^NSEI": (13, "NSE_FNO", "NIFTY", 65, 50), "^NSEBANK": (25, "NSE_FNO", "BANKNIFTY", 30, 100),
    "^BSESN": (51, "BSE_FNO", "SENSEX", 20, 100), "NIFTY_FIN_SERVICE.NS": (27, "NSE_FNO", "FINNIFTY", 60, 50),
}


def resolve_symbol(text):
    t = str(text).strip()
    if not t:
        return ""
    if t in PRESETS:
        return PRESETS[t]
    return ALIASES.get(t.lower().replace(" ", ""), t.upper())


def parse_spec(text):
    """'A/B' ratio, 'A - B' difference (spaces required), else single symbol."""
    t = str(text).strip()
    if " - " in t:
        a, b = t.split(" - ", 1)
        return ("diff", resolve_symbol(a), resolve_symbol(b))
    if "/" in t:
        a, b = t.split("/", 1)
        return ("ratio", resolve_symbol(a), resolve_symbol(b))
    return ("single", resolve_symbol(t), None)


def spec_text(spec):
    kind, a, b = parse_spec(spec)
    return a if kind == "single" else (f"{a}/{b}" if kind == "ratio" else f"{a} - {b}")


def is_indian(spec):
    _, a, _ = parse_spec(spec)
    return a.endswith((".NS", ".BO")) or a.startswith(("^NSE", "^BSE", "^CNX", "^CRS", "^NSM", "NIFTY"))


# ───────────────────────── Rate limiter ─────────────────────────
class Throttle:
    def __init__(self):
        self.lock = threading.Lock()
        self.last = {}

    def wait(self, key, gap):
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.last.get(key, 0) + gap)
            self.last[key] = slot
        if slot > now:
            time.sleep(slot - now)


@st.cache_resource(show_spinner=False)
def throttle():
    return Throttle()


# ───────────────────────── Dhan REST ─────────────────────────
DHAN = "https://api.dhan.co/v2"


class DhanError(Exception):
    pass


def dhan_call(method, path, creds, body=None, gap=0.25, key="dhan"):
    cid, token = creds
    if not cid or not token:
        raise DhanError("Enter Dhan client id and access token in the sidebar.")
    throttle().wait(key, gap)
    try:
        r = requests.request(method, DHAN + path, json=body, timeout=15,
                             headers={"access-token": token, "client-id": cid,
                                      "Content-Type": "application/json", "Accept": "application/json"})
    except requests.RequestException as e:
        raise DhanError(f"Network error: {type(e).__name__}") from e
    if r.status_code >= 300:
        raise DhanError(f"Dhan {r.status_code}: {r.text[:300]}")
    return r.json() if r.text else {}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def instrument_master():
    r = requests.get("https://images.dhan.co/api-data/api-scrip-master.csv", timeout=90)
    r.raise_for_status()
    cols = ["SEM_EXM_EXCH_ID", "SEM_SEGMENT", "SEM_SMST_SECURITY_ID", "SEM_INSTRUMENT_NAME", "SEM_TRADING_SYMBOL",
            "SEM_LOT_UNITS", "SEM_EXPIRY_DATE", "SEM_STRIKE_PRICE", "SEM_OPTION_TYPE", "SEM_SERIES"]
    df = pd.read_csv(io.StringIO(r.text), usecols=lambda c: c in cols, low_memory=False)
    df["SEM_EXPIRY_DATE"] = pd.to_datetime(df["SEM_EXPIRY_DATE"], errors="coerce")
    return df


def dhan_underlying(sym):
    """(security_id, segment, instrument) of the cash instrument behind a yahoo symbol, or None."""
    if sym in INDEX_META:
        return str(INDEX_META[sym][0]), "IDX_I", "INDEX"
    if sym == "^INDIAVIX":
        return "21", "IDX_I", "INDEX"
    if not sym.endswith((".NS", ".BO")):
        return None
    exch = "NSE" if sym.endswith(".NS") else "BSE"
    base = sym.rsplit(".", 1)[0]
    m = instrument_master()
    q = m[(m.SEM_EXM_EXCH_ID == exch) & (m.SEM_SEGMENT == "E") & (m.SEM_TRADING_SYMBOL == base)]
    if exch == "NSE" and len(q) > 1:
        q = q[q.SEM_SERIES == "EQ"]
    if q.empty:
        return None
    return str(int(q.iloc[0].SEM_SMST_SECURITY_ID)), f"{exch}_EQ", "EQUITY"


def underlying_name(sym):
    return INDEX_META[sym][2] if sym in INDEX_META else sym.rsplit(".", 1)[0]


def derivative_rows(sym, kind):
    """kind 'OPT' or 'FUT'. Unexpired contracts for the underlying."""
    m = instrument_master()
    name = underlying_name(sym)
    exch = "BSE" if sym in ("^BSESN",) or sym.endswith(".BO") else "NSE"
    inst = ("OPTIDX" if sym in INDEX_META else "OPTSTK") if kind == "OPT" else (
        "FUTIDX" if sym in INDEX_META else "FUTSTK")
    q = m[(m.SEM_EXM_EXCH_ID == exch) & (m.SEM_INSTRUMENT_NAME == inst)
          & (m.SEM_TRADING_SYMBOL.astype(str).str.startswith(name + "-"))
          & (m.SEM_EXPIRY_DATE >= pd.Timestamp(datetime.now().date()))]
    return q.sort_values("SEM_EXPIRY_DATE")


def find_option(sym, expiry, strike, opt_type):
    q = derivative_rows(sym, "OPT")
    q = q[(q.SEM_EXPIRY_DATE.dt.date == expiry) & (np.isclose(q.SEM_STRIKE_PRICE, strike))
          & (q.SEM_OPTION_TYPE == opt_type)]
    if q.empty:
        return None
    r = q.iloc[0]
    return {"security_id": str(int(r.SEM_SMST_SECURITY_ID)), "symbol": r.SEM_TRADING_SYMBOL,
            "lot": int(r.SEM_LOT_UNITS), "segment": "BSE_FNO" if r.SEM_EXM_EXCH_ID == "BSE" else "NSE_FNO"}


def strike_step(sym, spot):
    if sym in INDEX_META:
        return INDEX_META[sym][4]
    for lim, step in ((100, 2.5), (250, 5), (500, 10), (1000, 20), (2500, 50), (10000, 100)):
        if spot < lim:
            return step
    return 500


def dhan_ltp(creds, segment, security_id):
    j = dhan_call("POST", "/marketfeed/ltp", creds, {segment: [int(security_id)]}, gap=1.05, key="dhan_q" + creds[0])
    return float(j["data"][segment][str(security_id)]["last_price"])


def dhan_candles(creds, security_id, segment, instrument, minutes, start, end, oi=False):
    """minutes None -> daily. Returns IST indexed OHLCV(+OI)."""
    frames = []
    cur = start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=85 if minutes else 3650))
        body = {"securityId": str(security_id), "exchangeSegment": segment, "instrument": instrument,
                "oi": bool(oi), "fromDate": cur.strftime("%Y-%m-%d"),
                "toDate": (nxt + timedelta(days=1)).strftime("%Y-%m-%d")}
        if minutes:
            body["interval"] = str(minutes)
            path = "/charts/intraday"
        else:
            body["expiryCode"] = 0
            path = "/charts/historical"
        try:
            j = dhan_call("POST", path, creds, body)
        except DhanError as e:
            if "DH-905" in str(e) or "DH-907" in str(e):  # no data for this window
                j = {}
            else:
                raise
        if j.get("timestamp"):
            d = pd.DataFrame({"Open": j["open"], "High": j["high"], "Low": j["low"], "Close": j["close"],
                              "Volume": j.get("volume", [0] * len(j["timestamp"]))})
            if oi and j.get("open_interest"):
                d["OI"] = j["open_interest"]
            d.index = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(IST)
            frames.append(d)
        cur = nxt + timedelta(days=1)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="last")].sort_index()


# ───────────────────────── Market data ─────────────────────────
def yf_history(symbol, **kw):
    """Every Yahoo request goes through here: 0.3 s spacing across all users."""
    import yfinance as yf
    last_err = None
    for attempt in range(3):
        throttle().wait("yf", 0.3)
        try:
            d = yf.Ticker(symbol).history(auto_adjust=True, actions=False, **kw)
            return d[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in d.columns]]
        except Exception as e:  # yfinance raises many types; retry then report
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Yahoo Finance request failed for {symbol}: {last_err}")


def period_days(period):
    n = int(re.match(r"\d+", period).group())
    unit = period[len(str(n)):]
    return n * {"d": 1, "mo": 31, "y": 366}[unit]


def resample(df, tf):
    """Session-anchored bars like TradingView. df index must be exchange-local time."""
    if df.empty:
        return df
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    if "OI" in df.columns:
        agg["OI"] = "last"
    day = df.index.normalize()
    if tf == "3d":
        num = pd.Series(1, index=df.index).groupby(df.index.year).cumsum() - 1
        keys = [df.index.year, (num // 3).values]
    else:
        ts = pd.Series(df.index, index=df.index)
        # 24h markets (UTC exchange clock) anchor at midnight, others at the session open
        first = pd.Series(day, index=df.index) if str(df.index.tz) == "UTC" else ts.groupby(day).transform("min")
        bucket = ((ts - first).dt.total_seconds() // (TF_MINUTES[tf] * 60)).astype(int)
        keys = [day, bucket.values]
    g = df.assign(_t=df.index).groupby(keys, sort=True)
    out = g.agg({**agg, "_t": "first"})
    out.index = pd.DatetimeIndex(out.pop("_t"))
    return out


def to_ist(df, daily):
    if df.empty:
        return df
    df = df.copy()
    if daily:  # keep the exchange's calendar date so different markets line up
        df.index = pd.DatetimeIndex(df.index.tz_localize(None).normalize()).tz_localize(IST)
    else:
        df.index = df.index.tz_convert(IST)
    df = df[~df.index.duplicated(keep="last")]
    return df.dropna(subset=["Open", "High", "Low", "Close"])


BASE_TF = {"1m": "1m", "3m": "1m", "5m": "5m", "15m": "15m", "1h": "60m", "4h": "60m",
           "1d": "1d", "3d": "1d", "1wk": "1wk", "1mon": "1mo"}


def yahoo_bars(symbol, tf, period, recent_only=False):
    """Bars including warm-up history before the requested period."""
    base = BASE_TF[tf]
    recent_only = recent_only and tf not in ("3d", "1wk", "1mon")
    now = datetime.now()
    if base == "1m":
        # Yahoo serves ~30 days of 1m, at most 8 days per request
        days = 4 if recent_only else min(29, period_days(period) + 8)
        parts, end = [], now + timedelta(days=1)
        floor = now - timedelta(days=days)
        while end > floor + timedelta(days=1):
            start = max(floor, end - timedelta(days=7))
            parts.append(yf_history(symbol, interval="1m", start=start.date(), end=end.date()))
            end = start
        parts = [p for p in parts if not p.empty]
        d = pd.concat(parts).sort_index() if parts else pd.DataFrame()
    elif base in ("5m", "15m"):
        d = yf_history(symbol, interval=base, period="5d" if recent_only else "60d")
    elif base == "60m":
        days = 15 if recent_only else min(729, period_days(period) + 200)
        d = yf_history(symbol, interval="60m", start=(now - timedelta(days=days)).date())
    else:
        d = yf_history(symbol, interval=base, period="3mo" if (recent_only and base == "1d") else "max")
    if d.empty:
        return d
    d = d[~d.index.duplicated(keep="last")].dropna(subset=["Close"])
    if tf in ("3m", "4h", "3d"):
        d = resample(d, tf)
    return to_ist(d, base in ("1d", "1wk", "1mo"))


def dhan_bars(creds, symbol, tf, period, recent_only=False):
    u = dhan_underlying(symbol)
    if u is None:
        return None
    sid, seg, inst = u
    end = datetime.now()
    recent_only = recent_only and tf not in ("3d", "1wk", "1mon")
    if TF_MINUTES[tf] < 1440:
        days = 5 if recent_only else period_days(period) + (15 if TF_MINUTES[tf] <= 15 else 200)
        native = {"1m": 1, "3m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 60}[tf]
        d = dhan_candles(creds, sid, seg, inst, native, end - timedelta(days=days), end)
        if d.empty:
            return d
        return resample(d, tf) if tf in ("3m", "4h") else d
    days = 90 if recent_only else period_days(period) + 500
    d = dhan_candles(creds, sid, seg, inst, None, end - timedelta(days=days), end)
    if d.empty:
        return d
    d = to_ist(d, True)
    if tf == "3d":
        d = resample(d, "3d")
    elif tf in ("1wk", "1mon"):
        keys = d.index.tz_localize(None).to_period("W" if tf == "1wk" else "M")
        g = d.assign(_t=d.index).groupby(keys)
        d = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum", "_t": "first"})
        d.index = pd.DatetimeIndex(d.pop("_t"))
    return d


def raw_bars(symbol, tf, period, source, creds, recent_only=False):
    if source == "dhan":
        d = dhan_bars(creds, symbol, tf, period, recent_only)
        if d is not None:
            return d, ""
        return yahoo_bars(symbol, tf, period, recent_only), f"{symbol} is not on Dhan, so Yahoo data is used for it."
    return yahoo_bars(symbol, tf, period, recent_only), ""


@st.cache_data(ttl=45, show_spinner=False, max_entries=300)
def cached_bars(symbol, tf, period, source, client_id, token):
    return raw_bars(symbol, tf, period, source, (client_id, token))


def combine_legs(a, b, kind, carry):
    """Ratio/difference bars. Markets with different hours: use common candles, or carry leg 2 forward."""
    if a.empty or b.empty:
        return pd.DataFrame(), a, b
    cols = ["Open", "High", "Low", "Close"]
    if carry:
        bb = b[cols].reindex(a.index.union(b.index)).ffill().reindex(a.index)
    else:
        bb = b[cols].reindex(a.index)
    step = a.index.to_series().diff().median()
    if not carry and step < pd.Timedelta(hours=20) and bb.notna().all(axis=1).sum() < 0.5 * len(a):
        # bar clocks differ: take leg 2's latest bar that started no more than one bar earlier
        bb = b[cols].reindex(a.index, method="ffill", tolerance=step)
    ok = bb.notna().all(axis=1)
    aa, bb = a[ok], bb[ok]
    if kind == "ratio":
        v = aa[cols] / bb[cols].replace(0, np.nan)
    else:
        v = aa[cols] - bb[cols]
    v = v.dropna()
    out = v.copy()
    out["High"], out["Low"] = v.max(axis=1), v.min(axis=1)  # same construction as TradingView spreads
    out["Volume"] = aa.loc[v.index, "Volume"]
    return out, a, b


def load_data(spec, tf, period, source="yahoo", creds=("", ""), carry=False, live=False, recent_only=False):
    """Returns dict(df=all bars incl. warm-up, start=index of first bar in the period, legs, warnings)."""
    kind, s1, s2 = parse_spec(spec)
    if not s1 or (kind != "single" and not s2):
        raise ValueError("Ticker is empty.")
    warns = []

    def one(sym):
        if live:
            d, w = raw_bars(sym, tf, period, source, creds, recent_only)
        else:
            d, w = cached_bars(sym, tf, period, source, creds[0], creds[1])
        if w:
            warns.append(w)
        if d.empty:
            raise ValueError(f"No data for '{sym}' ({tf}, {period}). Check the symbol; Yahoo does not carry "
                             "every instrument (GIFT Nifty, for example).")
        return d

    legs = {}
    if kind == "single":
        df = one(s1)
    else:
        a, b = one(s1), one(s2)
        df, a, b = combine_legs(a, b, kind, carry)
        legs = {s1: a, s2: b}
        if df.empty:
            raise ValueError(f"{s1} and {s2} have no candles at the same time on {tf}. Tick 'carry forward' "
                             "in the sidebar or use a daily timeframe.")
        if len(df) < 0.8 * len(a):
            warns.append(f"Only {len(df)} of {len(a)} {s1} candles have a matching {s2} candle (different hours).")
    start = period_start(df, period)
    if start < 50:
        warns.append(f"Only {start} warm-up candles exist before the period (provider limit), so long "
                     "indicators may differ slightly from TradingView in the first bars.")
    return {"df": df, "start": start, "legs": legs, "warnings": warns}


def period_start(df, period):
    if period.endswith("d"):  # trading days, so '1d' on a Sunday is still the last session
        days = df.index.normalize().unique()
        n = int(period[:-1])
        first = days[-n] if len(days) >= n else days[0]
    else:
        first = df.index[-1] - pd.Timedelta(days=period_days(period))
    return int(df.index.searchsorted(first))


# ───────────────────────── Indicators (TradingView definitions) ─────────────────────────
def sma(s, n):
    return s.rolling(int(n)).mean()


def ema(s, n):  # ta.ema: alpha 2/(n+1), seeded with the first value
    return s.ewm(span=int(n), adjust=False).mean()


def rma(s, n):  # ta.rma (Wilder): alpha 1/n, seeded with SMA of the first n values
    n = int(n)
    v = s.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    valid = np.flatnonzero(~np.isnan(v))
    if len(valid) >= n:
        first = valid[0]
        seed = first + n - 1
        x = v[seed:].copy()
        x[0] = v[first:seed + 1].mean()
        out[seed:] = pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    return pd.Series(out, index=s.index)


def wma(s, n):
    n = int(n)
    w = np.arange(1, n + 1, dtype=float)
    v = s.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        out[n - 1:] = np.lib.stride_tricks.sliding_window_view(v, n) @ w / w.sum()
    return pd.Series(out, index=s.index)


def hma(s, n):
    return wma(2 * wma(s, max(1, int(n) // 2)) - wma(s, n), max(1, int(math.sqrt(n))))


def stdev(s, n):  # ta.stdev is the population deviation
    return s.rolling(int(n)).std(ddof=0)


def true_range(df):
    pc = df.Close.shift()
    return pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return rma(true_range(df), n)


def rsi(s, n=14):
    d = s.diff()
    up, dn = rma(d.clip(lower=0), n), rma((-d).clip(lower=0), n)
    r = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return r.mask((dn == 0) & up.notna(), 100.0)


def macd(s, fast=12, slow=26, signal=9):
    line = ema(s, fast) - ema(s, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(s, n=20, mult=2.0):
    mid, dev = sma(s, n), stdev(s, n) * mult
    return mid + dev, mid, mid - dev


def dmi(df, n=14, smooth=14):
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).where(up.notna())
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).where(dn.notna())
    tr = rma(true_range(df).where(up.notna()), n)
    p = (100 * rma(pdm, n) / tr).replace([np.inf, -np.inf], np.nan).ffill()
    m = (100 * rma(mdm, n) / tr).replace([np.inf, -np.inf], np.nan).ffill()
    total = (p + m).replace(0, 1)
    return p, m, 100 * rma((p - m).abs() / total, smooth)


def supertrend(df, n=10, factor=3.0):
    """Returns (line, direction) where direction +1 = uptrend."""
    a = atr(df, n).to_numpy()
    hl2 = ((df.High + df.Low) / 2).to_numpy()
    c = df.Close.to_numpy()
    size = len(df)
    line, direction = np.full(size, np.nan), np.zeros(size)
    pu = pl = np.nan
    d = -1
    for i in range(size):
        if np.isnan(a[i]):
            continue
        u, l = hl2[i] + factor * a[i], hl2[i] - factor * a[i]
        if not np.isnan(pu):
            l = l if (l > pl or c[i - 1] < pl) else pl
            u = u if (u < pu or c[i - 1] > pu) else pu
            if d == 1:
                d = -1 if c[i] < l else 1
            else:
                d = 1 if c[i] > u else -1
        pu, pl = u, l
        direction[i] = d
        line[i] = l if d == 1 else u
    return pd.Series(line, df.index), pd.Series(direction, df.index)


def psar(df, start=0.02, inc=0.02, maximum=0.2):
    h, l, c = df.High.to_numpy(), df.Low.to_numpy(), df.Close.to_numpy()
    out = np.full(len(df), np.nan)
    if len(df) < 3:
        return pd.Series(out, df.index)
    up = c[1] > c[0]
    sar, ep, af = (l[0], h[1], start) if up else (h[0], l[1], start)
    for i in range(1, len(df)):
        if i > 1:
            sar = sar + af * (ep - sar)
            if up:
                sar = min(sar, l[i - 1], l[i - 2])
                if l[i] < sar:
                    up, sar, ep, af = False, ep, l[i], start
                elif h[i] > ep:
                    ep, af = h[i], min(af + inc, maximum)
            else:
                sar = max(sar, h[i - 1], h[i - 2])
                if h[i] > sar:
                    up, sar, ep, af = True, ep, h[i], start
                elif l[i] < ep:
                    ep, af = l[i], min(af + inc, maximum)
        out[i] = sar
    return pd.Series(out, df.index)


def vwap(df):
    """Session VWAP on hlc3, reset each day. NaN where the instrument has no volume."""
    src = (df.High + df.Low + df.Close) / 3
    day = df.index.normalize()
    pv = (src * df.Volume).groupby(day).cumsum()
    v = df.Volume.groupby(day).cumsum()
    return pv / v.replace(0, np.nan)


def stochastic(df, k=14, smooth=3, d=3):
    lo, hi = df.Low.rolling(k).min(), df.High.rolling(k).max()
    kk = sma(100 * (df.Close - lo) / (hi - lo).replace(0, np.nan), smooth)
    return kk, sma(kk, d)


def cci(df, n=20):
    tp = ((df.High + df.Low + df.Close) / 3)
    v = tp.to_numpy()
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        w = np.lib.stride_tricks.sliding_window_view(v, n)
        m = w.mean(axis=1)
        md = np.abs(w - m[:, None]).mean(axis=1)
        out[n - 1:] = (v[n - 1:] - m) / (0.015 * np.where(md == 0, np.nan, md))
    return pd.Series(out, df.index)


def williams_r(df, n=14):
    hi, lo = df.High.rolling(n).max(), df.Low.rolling(n).min()
    return 100 * (df.Close - hi) / (hi - lo).replace(0, np.nan)


def mfi(df, n=14):
    tp = (df.High + df.Low + df.Close) / 3
    d = tp.diff()
    pos = (tp * df.Volume).where(d > 0, 0.0).rolling(n).sum()
    neg = (tp * df.Volume).where(d < 0, 0.0).rolling(n).sum()
    return (100 - 100 / (1 + pos / neg.replace(0, np.nan))).mask((neg == 0) & (pos > 0), 100.0)


def obv(df):
    return (np.sign(df.Close.diff()).fillna(0) * df.Volume).cumsum()


def heikin_ashi(df):
    c = ((df.Open + df.High + df.Low + df.Close) / 4).to_numpy()
    o = np.empty(len(df))
    if len(df):
        o[0] = (df.Open.iloc[0] + df.Close.iloc[0]) / 2
    for i in range(1, len(df)):
        o[i] = (o[i - 1] + c[i - 1]) / 2
    return pd.Series(o, df.index), pd.Series(c, df.index)


def pivots(df, left=5, right=5):
    """Confirmed swing points. Values appear only `right` bars after the pivot (no look-ahead).
    Returns last_high, last_low, prev_high, prev_low as step series."""
    win = left + right + 1
    ph = df.High.shift(right).where(df.High.shift(right) == df.High.rolling(win).max())
    pl = df.Low.shift(right).where(df.Low.shift(right) == df.Low.rolling(win).min())

    def last_two(s):
        ev = s.dropna()
        return s.ffill(), ev.shift().reindex(s.index).ffill()

    lh, prevh = last_two(ph)
    ll, prevl = last_two(pl)
    return lh, ll, prevh, prevl


def daily_floor_pivots(df):
    """Classic pivot points from the previous day (previous month for daily+ charts)."""
    intraday = len(df) > 1 and df.index.to_series().diff().median() < pd.Timedelta(hours=20)
    key = df.index.normalize() if intraday else df.index.tz_localize(None).to_period("M")
    g = df.groupby(key).agg(H=("High", "max"), L=("Low", "min"), C=("Close", "last")).shift()
    p = (g.H + g.L + g.C) / 3
    lv = pd.DataFrame({"P": p, "R1": 2 * p - g.L, "S1": 2 * p - g.H, "R2": p + g.H - g.L, "S2": p - g.H + g.L})
    out = lv.reindex(key)
    out.index = df.index
    return out


# ───────────────────────── Signal helpers ─────────────────────────
def cross_up(a, b):
    return (a > b) & (a.shift() <= (b.shift() if isinstance(b, pd.Series) else b))


def cross_dn(a, b):
    return (a < b) & (a.shift() >= (b.shift() if isinstance(b, pd.Series) else b))


def fresh(c):
    """True only on the candle where a condition becomes true."""
    c = c.fillna(False).astype(bool)
    return c & ~c.shift(1, fill_value=False)


def recent(c, n):
    return c.fillna(False).astype(float).rolling(int(n), min_periods=1).max() > 0


def bull_fvg(df):
    return df.Low > df.High.shift(2)


def bear_fvg(df):
    return df.High < df.Low.shift(2)


def structure(df, n):
    """Break of structure / change of character from confirmed pivots."""
    lh, ll, _, _ = pivots(df, n, n)
    up = fresh(df.Close > lh)
    dn = fresh(df.Close < ll)
    state = pd.Series(np.where(up, 1, np.where(dn, -1, np.nan)), df.index).ffill()
    prev = state.shift()
    return up & (prev == 1), dn & (prev == -1), up & (prev == -1), dn & (prev == 1)


def sweeps(df, n):
    """Liquidity sweep: wick through the last swing, close back inside."""
    lh, ll, _, _ = pivots(df, n, n)
    bull = (df.Low < ll) & (df.Close > ll)
    bear = (df.High > lh) & (df.Close < lh)
    return fresh(bull), fresh(bear)


def zones(df, mult=1.5):
    """Demand = last down candle before an impulsive up move; supply is the mirror. Returns zone edges."""
    a = atr(df, 14)
    imp_up = (df.Close - df.Open) > mult * a
    imp_dn = (df.Open - df.Close) > mult * a
    d_low = df.Low.shift().where(imp_up).ffill()
    d_high = df.High.shift().where(imp_up).ffill()
    s_low = df.Low.shift().where(imp_dn).ffill()
    s_high = df.High.shift().where(imp_dn).ffill()
    return d_low, d_high, s_low, s_high


def fib_zone(df, n):
    """Pullback into the 38.2-61.8% band of the last N-bar swing."""
    hi, lo = df.High.rolling(n).max().shift(), df.Low.rolling(n).min().shift()
    rng = hi - lo
    age_hi = df.High.shift().rolling(n).apply(np.argmax, raw=True)
    age_lo = df.Low.shift().rolling(n).apply(np.argmin, raw=True)
    up_leg = age_hi > age_lo
    bull = up_leg & (df.Low <= hi - 0.382 * rng) & (df.Low >= hi - 0.618 * rng) & (df.Close > df.Open)
    bear = ~up_leg & (df.High >= lo + 0.382 * rng) & (df.High <= lo + 0.618 * rng) & (df.Close < df.Open)
    return bull, bear


def candle_patterns(df):
    body = (df.Close - df.Open).abs()
    rng = (df.High - df.Low).replace(0, np.nan)
    lw = df[["Open", "Close"]].min(axis=1) - df.Low
    uw = df.High - df[["Open", "Close"]].max(axis=1)
    po, pc = df.Open.shift(), df.Close.shift()
    bull_eng = (df.Close > df.Open) & (pc < po) & (df.Close >= po) & (df.Open <= pc)
    bear_eng = (df.Close < df.Open) & (pc > po) & (df.Close <= po) & (df.Open >= pc)
    hammer = (lw > 2 * body) & (uw < 0.25 * rng)
    star = (uw > 2 * body) & (lw < 0.25 * rng)
    return bull_eng | hammer, bear_eng | star


def session_minutes(df):
    return pd.Series(df.index.hour * 60 + df.index.minute, df.index)


def day_range(df, minutes):
    """High/low of the first `minutes` of each day, available only after that window."""
    day = df.index.normalize()
    first = pd.Series(df.index, df.index).groupby(day).transform("min")
    inside = (pd.Series(df.index, df.index) - first) < pd.Timedelta(minutes=minutes)
    hi = df.High.where(inside).groupby(day).cummax().groupby(day).ffill()
    lo = df.Low.where(inside).groupby(day).cummin().groupby(day).ffill()
    return hi.where(~inside), lo.where(~inside)


def volume_profile_poc(df, n, bins=24):
    """Point of control of the previous n candles (fixed range profile)."""
    h, l, v = df.High.to_numpy(), df.Low.to_numpy(), df.Volume.to_numpy(dtype=float)
    mid = (h + l + df.Close.to_numpy()) / 3
    if np.nansum(v) == 0:
        v = np.ones_like(v)  # no volume (indices): time-at-price profile
    out = np.full(len(df), np.nan)
    for i in range(n, len(df)):
        hist, edges = np.histogram(mid[i - n:i], bins=bins, weights=v[i - n:i])
        k = int(hist.argmax())
        out[i] = (edges[k] + edges[k + 1]) / 2
    return pd.Series(out, df.index)


# ───────────────────────── Strategies ─────────────────────────
def _none(df):
    f = pd.Series(False, df.index)
    return f, f


def s_simple_buy(df, p):
    return pd.Series(True, df.index), _none(df)[1]


def s_simple_sell(df, p):
    return _none(df)[0], pd.Series(True, df.index)


def s_ema_cross(df, p):
    f, s = ema(df.Close, p["fast"]), ema(df.Close, p["slow"])
    return cross_up(f, s), cross_dn(f, s)


def s_sma_cross(df, p):
    f, s = sma(df.Close, p["fast"]), sma(df.Close, p["slow"])
    return cross_up(f, s), cross_dn(f, s)


def s_triple_ema(df, p):
    a, b, c = ema(df.Close, p["fast"]), ema(df.Close, p["mid"]), ema(df.Close, p["slow"])
    return fresh((a > b) & (b > c)), fresh((a < b) & (b < c))


def s_ema_pullback(df, p):
    f, s = ema(df.Close, p["fast"]), ema(df.Close, p["slow"])
    long = (f > s) & (df.Low <= f) & (df.Close > f) & (df.Close > df.Open)
    short = (f < s) & (df.High >= f) & (df.Close < f) & (df.Close < df.Open)
    return fresh(long), fresh(short)


def _level_signals(df, level, above, below, pct=False):
    c = df.Close
    long, short = _none(df)
    for hit, action in ((fresh(c > level[0]), above), (fresh(c < level[1]), below)):
        if action == "Buy":
            long = long | hit
        elif action == "Sell":
            short = short | hit
    return long, short


def s_price_threshold(df, p):
    return _level_signals(df, (p["above_price"], p["below_price"]), p["above_action"], p["below_action"])


def s_pct_threshold(df, p):
    """Move from the previous day's close (previous candle on daily+ charts)."""
    day = df.index.normalize()
    if pd.Series(day).duplicated().any():
        ref = df.Close.groupby(day).last().shift().reindex(day)
        ref.index = df.index
    else:
        ref = df.Close.shift()
    levels = (ref * (1 + p["above_pct"] / 100), ref * (1 - p["below_pct"] / 100))
    return _level_signals(df, levels, p["above_action"], p["below_action"])


def s_rsi(df, p):
    r = rsi(df.Close, p["length"])
    return cross_up(r, p["long_level"]), cross_dn(r, p["short_level"])


def s_smc(df, p):
    """Sweep of liquidity, then a change of character or FVG in the reversal direction."""
    bu, be = sweeps(df, p["swing"])
    _, _, cu, cd = structure(df, max(2, p["swing"] // 2))
    w = p["window"]
    return fresh(recent(bu, w) & (cu | bull_fvg(df))), fresh(recent(be, w) & (cd | bear_fvg(df)))


def s_support_breakdown(df, p):
    lo = df.Low.rolling(p["lookback"]).min().shift()
    return _none(df)[0], fresh(df.Close < lo)


def s_resistance_breakout(df, p):
    hi = df.High.rolling(p["lookback"]).max().shift()
    return fresh(df.Close > hi), _none(df)[1]


def s_elliott(df, p):
    """Wave-3 entry: higher low after an up leg, then break of the wave-1 high (mirror for shorts).
    A rule-based approximation; Elliott counting is subjective."""
    lh, ll, ph, pl = pivots(df, p["swing"], p["swing"])
    long = (ll > pl) & (lh > ll) & (df.Close > lh)
    short = (lh < ph) & (ll < lh) & (df.Close < ll)
    return fresh(long), fresh(short)


def s_supertrend(df, p):
    _, d = supertrend(df, p["atr_len"], p["factor"])
    return (d == 1) & (d.shift() == -1), (d == -1) & (d.shift() == 1)


def s_macd(df, p):
    line, sig, _ = macd(df.Close, p["fast"], p["slow"], p["signal"])
    return cross_up(line, sig), cross_dn(line, sig)


def s_bb_breakout(df, p):
    u, _, l = bollinger(df.Close, p["length"], p["mult"])
    return fresh(df.Close > u), fresh(df.Close < l)


def s_bb_reversion(df, p):
    u, _, l = bollinger(df.Close, p["length"], p["mult"])
    return cross_up(df.Close, l), cross_dn(df.Close, u)


def s_donchian(df, p):
    hi, lo = df.High.rolling(p["length"]).max().shift(), df.Low.rolling(p["length"]).min().shift()
    return fresh(df.Close > hi), fresh(df.Close < lo)


def s_keltner(df, p):
    mid, a = ema(df.Close, p["length"]), atr(df, p["atr_len"])
    return fresh(df.Close > mid + p["mult"] * a), fresh(df.Close < mid - p["mult"] * a)


def s_heikin(df, p):
    o, c = heikin_ashi(df)
    trend = ema(df.Close, p["ema"])
    return fresh((c > o) & (df.Close > trend)), fresh((c < o) & (df.Close < trend))


def s_ichimoku(df, p):
    def mid(n):
        return (df.High.rolling(n).max() + df.Low.rolling(n).min()) / 2

    tenkan, kijun = mid(p["tenkan"]), mid(p["kijun"])
    a, b = ((tenkan + kijun) / 2).shift(p["kijun"] - 1), mid(p["senkou"]).shift(p["kijun"] - 1)
    top, bot = np.maximum(a, b), np.minimum(a, b)
    return cross_up(tenkan, kijun) & (df.Close > top), cross_dn(tenkan, kijun) & (df.Close < bot)


def s_vwap(df, p):
    v = vwap(df)
    return cross_up(df.Close, v), cross_dn(df.Close, v)


def s_adx_dmi(df, p):
    plus, minus, adx = dmi(df, p["length"], p["length"])
    return cross_up(plus, minus) & (adx > p["min_adx"]), cross_dn(plus, minus) & (adx > p["min_adx"])


def s_stoch(df, p):
    k, d = stochastic(df, p["k"], 3, 3)
    return cross_up(k, d) & (k < p["low"] + 10), cross_dn(k, d) & (k > p["high"] - 10)


def s_cci(df, p):
    c = cci(df, p["length"])
    return cross_up(c, p["level"]), cross_dn(c, -p["level"])


def s_williams(df, p):
    w = williams_r(df, p["length"])
    return cross_up(w, -80), cross_dn(w, -20)


def s_mfi(df, p):
    m = mfi(df, p["length"])
    return cross_up(m, 20), cross_dn(m, 80)


def s_roc(df, p):
    r = (df.Close / df.Close.shift(p["length"]) - 1) * 100
    return cross_up(r, p["threshold"]), cross_dn(r, -p["threshold"])


def s_psar(df, p):
    s = psar(df, p["step"], p["step"], p["max"])
    return cross_up(df.Close, s), cross_dn(df.Close, s)


def s_hma(df, p):
    h = hma(df.Close, p["length"])
    return fresh(h > h.shift()), fresh(h < h.shift())


def s_zscore(df, p):
    z = (df.Close - sma(df.Close, p["length"])) / stdev(df.Close, p["length"]).replace(0, np.nan)
    return cross_up(z, -p["z"]), cross_dn(z, p["z"])


def s_orb(df, p):
    hi, lo = day_range(df, p["minutes"])
    return fresh(df.Close > hi), fresh(df.Close < lo)


def _range_break(df, p):
    hi, lo = df.High.rolling(p["lookback"]).max().shift(), df.Low.rolling(p["lookback"]).min().shift()
    tight = (hi - lo) < p["atr_mult"] * atr(df, 14).shift()
    return fresh(tight & (df.Close > hi)), fresh(tight & (df.Close < lo))


def s_range_break(df, p):
    return _range_break(df, p)


def s_range_rsi(df, p):
    l, s = _range_break(df, p)
    r = rsi(df.Close, 14)
    return l & (r > 55), s & (r < 45)


def s_range_ema(df, p):
    l, s = _range_break(df, p)
    e = ema(df.Close, p["ema"])
    return l & (df.Close > e), s & (df.Close < e)


def s_range_fib(df, p):
    l, s = _range_break(df, p)
    bu, be = fib_zone(df, p["fib_len"])
    return fresh(recent(l, p["window"]) & bu), fresh(recent(s, p["window"]) & be)


def s_range_fvg(df, p):
    l, s = _range_break(df, p)
    return fresh(recent(l, p["window"]) & bull_fvg(df)), fresh(recent(s, p["window"]) & bear_fvg(df))


def s_inside_bar(df, p):
    inside = (df.High.shift() < df.High.shift(2)) & (df.Low.shift() > df.Low.shift(2))
    return inside & (df.Close > df.High.shift()), inside & (df.Close < df.Low.shift())


def s_engulf_ema(df, p):
    bu, be = candle_patterns(df)
    e = ema(df.Close, p["ema"])
    return bu & (df.Low <= e) & (df.Close > e), be & (df.High >= e) & (df.Close < e)


def s_nr7(df, p):
    rng = df.High - df.Low
    nr = (rng == rng.rolling(p["length"]).min()).shift(fill_value=False)
    return nr & (df.Close > df.High.shift()), nr & (df.Close < df.Low.shift())


def s_squeeze(df, p):
    u, m, l = bollinger(df.Close, p["length"], 2)
    a = atr(df, p["length"])
    sq = (u < m + 1.5 * a) & (l > m - 1.5 * a)
    released = recent(sq.shift(fill_value=False), 3) & ~sq
    return fresh(released & (df.Close > m)), fresh(released & (df.Close < m))


def s_fvg_entry(df, p):
    """ICT: price returns into the most recent fair value gap and closes away from it."""
    bg, sg = bull_fvg(df), bear_fvg(df)
    b_top, b_bot = df.Low.where(bg).ffill().shift(), df.High.shift(2).where(bg).ffill().shift()
    s_bot, s_top = df.High.where(sg).ffill().shift(), df.Low.shift(2).where(sg).ffill().shift()
    trend = ema(df.Close, p["ema"])
    long = (df.Low <= b_top) & (df.Close > b_bot) & (df.Close > df.Open) & (df.Close > trend)
    short = (df.High >= s_bot) & (df.Close < s_top) & (df.Close < df.Open) & (df.Close < trend)
    return fresh(long), fresh(short)


def s_judas(df, p):
    """ICT kill zone: false break of the opening range inside the first part of the session, then reversal."""
    hi, lo = day_range(df, p["range_min"])
    day = df.index.normalize()
    first = pd.Series(df.index, df.index).groupby(day).transform("min")
    zone = (pd.Series(df.index, df.index) - first) <= pd.Timedelta(minutes=p["zone_min"])
    swept_lo = (df.Low < lo).groupby(day).cummax().astype(bool)
    swept_hi = (df.High > hi).groupby(day).cummax().astype(bool)
    return fresh(zone & swept_lo & (df.Close > lo) & (df.Close > df.Open)), \
        fresh(zone & swept_hi & (df.Close < hi) & (df.Close < df.Open))


def s_price_action(df, p):
    """Composite: trend + at swing level + rejection/engulfing candle."""
    bu, be = candle_patterns(df)
    e = ema(df.Close, p["ema"])
    lo, hi = df.Low.rolling(p["lookback"]).min(), df.High.rolling(p["lookback"]).max()
    a = atr(df, 14)
    long = bu & (df.Close > e) & (df.Low <= lo.shift(2) + 2 * a)
    short = be & (df.Close < e) & (df.High >= hi.shift(2) - 2 * a)
    return fresh(long), fresh(short)


def s_macro_scalper(df, p):
    f, s, m = ema(df.Close, p["fast"]), ema(df.Close, p["slow"]), ema(df.Close, p["macro"])
    return cross_up(f, s) & (df.Close > m), cross_dn(f, s) & (df.Close < m)


def s_fib_ema(df, p):
    bu, be = fib_zone(df, p["length"])
    e = ema(df.Close, p["ema"])
    return fresh(bu & (df.Close > e)), fresh(be & (df.Close < e))


def s_fib_rsi(df, p):
    bu, be = fib_zone(df, p["length"])
    r = rsi(df.Close, 14)
    return fresh(bu & (r > 45) & (r > r.shift())), fresh(be & (r < 55) & (r < r.shift()))


def s_fib_pivot(df, p):
    bu, be = fib_zone(df, p["length"])
    pv = daily_floor_pivots(df)
    return fresh(bu & (df.Close > pv.P)), fresh(be & (df.Close < pv.P))


def s_fib_fvg(df, p):
    bu, be = fib_zone(df, p["length"])
    return fresh(bu & recent(bull_fvg(df), p["window"])), fresh(be & recent(bear_fvg(df), p["window"]))


def s_fib_pa(df, p):
    bu, be = fib_zone(df, p["length"])
    pu, pe = candle_patterns(df)
    return fresh(bu & pu), fresh(be & pe)


def s_trend_retest(df, p):
    """Trendline through the last two swing points is broken, retested, and the EMA agrees."""
    n, r = p["swing"], p["swing"]
    win = 2 * n + 1
    idx = np.arange(len(df))
    a = atr(df, 14)
    e = ema(df.Close, p["ema"])

    def line(values, is_high):
        roll = values.rolling(win).max() if is_high else values.rolling(win).min()
        cand = values.shift(r)
        ev = np.flatnonzero((cand == roll).to_numpy())
        out = np.full(len(df), np.nan)
        v = values.to_numpy()
        for k in range(1, len(ev)):
            i = ev[k]
            x1, x2 = ev[k - 1] - r, i - r
            if x2 == x1:
                continue
            end = ev[k + 1] if k + 1 < len(ev) else len(df)
            slope = (v[x2] - v[x1]) / (x2 - x1)
            out[i:end] = v[x2] + slope * (idx[i:end] - x2)
        return pd.Series(out, df.index)

    res, sup = line(df.High, True), line(df.Low, False)
    broke_up, broke_dn = recent(cross_up(df.Close, res), p["window"]), recent(cross_dn(df.Close, sup), p["window"])
    long = broke_up & (df.Low <= res + 0.3 * a) & (df.Close > res) & (df.Close > df.Open) & (df.Close > e)
    short = broke_dn & (df.High >= sup - 0.3 * a) & (df.Close < sup) & (df.Close < df.Open) & (df.Close < e)
    return fresh(long), fresh(short)


def s_ema_pivot_break(df, p):
    """Break of a floor pivot level, confirmed by the next candle holding beyond it, with EMA trend."""
    pv = daily_floor_pivots(df)
    e = ema(df.Close, p["ema"])
    long, short = _none(df)
    for col in ("R1", "R2", "P", "S1", "S2"):
        lv = pv[col]
        long = long | (cross_up(df.Close, lv).shift(fill_value=False) & (df.Close > lv)
                       & (df.Close > df.Close.shift()) & (df.Close > e))
        short = short | (cross_dn(df.Close, lv).shift(fill_value=False) & (df.Close < lv)
                         & (df.Close < df.Close.shift()) & (df.Close < e))
    return long, short


def s_vol_profile(df, p):
    poc = volume_profile_poc(df, p["length"])
    return cross_up(df.Close, poc), cross_dn(df.Close, poc)


def s_amd(df, p):
    """Accumulation (tight range) -> manipulation (false break) -> distribution (break the other way)."""
    n, w = p["lookback"], p["window"]
    hi, lo = df.High.rolling(n).max().shift(w), df.Low.rolling(n).min().shift(w)
    tight = (hi - lo) < p["atr_mult"] * atr(df, 14).shift(w)
    fake_dn, fake_up = recent(df.Low < lo, w), recent(df.High > hi, w)
    return fresh(tight & fake_dn & (df.Close > hi)), fresh(tight & fake_up & (df.Close < lo))


def s_sweep_reversal(df, p):
    return sweeps(df, p["swing"])


def s_bos(df, p):
    bu, bd, _, _ = structure(df, p["swing"])
    return bu, bd


def s_choch(df, p):
    _, _, cu, cd = structure(df, p["swing"])
    return cu, cd


RANGE_P = {"lookback": 20, "atr_mult": 5.0}
ACTIONS = ["Buy", "Sell", "Nothing"]
STRATEGIES = {  # name: (function, default parameters)
    "EMA Crossover": (s_ema_cross, {"fast": 9, "slow": 21}),
    "SMA Crossover": (s_sma_cross, {"fast": 9, "slow": 21}),
    "Simple Buy": (s_simple_buy, {}),
    "Simple Sell": (s_simple_sell, {}),
    "Price Threshold": (s_price_threshold, {"above_price": 25000.0, "above_action": "Buy",
                                            "below_price": 24000.0, "below_action": "Sell"}),
    "Price % Threshold": (s_pct_threshold, {"above_pct": 0.5, "above_action": "Buy",
                                            "below_pct": 0.5, "below_action": "Sell"}),
    "RSI 60/40": (s_rsi, {"length": 14, "long_level": 60, "short_level": 40}),
    "SMC": (s_smc, {"swing": 10, "window": 8}),
    "Triple EMA": (s_triple_ema, {"fast": 9, "mid": 21, "slow": 55}),
    "EMA Pullback": (s_ema_pullback, {"fast": 21, "slow": 55}),
    "Support Breakdown": (s_support_breakdown, {"lookback": 20}),
    "Resistance Breakout": (s_resistance_breakout, {"lookback": 20}),
    "Elliott Wave (approx)": (s_elliott, {"swing": 5}),
    "Supertrend": (s_supertrend, {"atr_len": 10, "factor": 3.0}),
    "MACD Crossover": (s_macd, {"fast": 12, "slow": 26, "signal": 9}),
    "Bollinger Breakout": (s_bb_breakout, {"length": 20, "mult": 2.0}),
    "Bollinger Reversion": (s_bb_reversion, {"length": 20, "mult": 2.0}),
    "Donchian Breakout": (s_donchian, {"length": 20}),
    "Keltner Breakout": (s_keltner, {"length": 20, "atr_len": 10, "mult": 2.0}),
    "Heikin Ashi Trend": (s_heikin, {"ema": 21}),
    "Ichimoku": (s_ichimoku, {"tenkan": 9, "kijun": 26, "senkou": 52}),
    "VWAP Crossover": (s_vwap, {}),
    "ADX DMI": (s_adx_dmi, {"length": 14, "min_adx": 20}),
    "Stochastic": (s_stoch, {"k": 14, "low": 20, "high": 80}),
    "CCI Breakout": (s_cci, {"length": 20, "level": 100}),
    "Williams %R": (s_williams, {"length": 14}),
    "Money Flow Index": (s_mfi, {"length": 14}),
    "ROC Momentum": (s_roc, {"length": 10, "threshold": 0.2}),
    "Parabolic SAR": (s_psar, {"step": 0.02, "max": 0.2}),
    "Hull MA Slope": (s_hma, {"length": 21}),
    "Z-Score Reversion": (s_zscore, {"length": 20, "z": 2.0}),
    "Opening Range Breakout": (s_orb, {"minutes": 15}),
    "Range Breakout": (s_range_break, dict(RANGE_P)),
    "Range Breakout + RSI": (s_range_rsi, dict(RANGE_P)),
    "Range Breakout + EMA": (s_range_ema, {**RANGE_P, "ema": 50}),
    "Range Breakout + Fibonacci": (s_range_fib, {**RANGE_P, "fib_len": 30, "window": 10}),
    "Range Breakout + FVG": (s_range_fvg, {**RANGE_P, "window": 5}),
    "Inside Bar Breakout": (s_inside_bar, {}),
    "Engulfing at EMA": (s_engulf_ema, {"ema": 21}),
    "NR7 Breakout": (s_nr7, {"length": 7}),
    "Volatility Squeeze": (s_squeeze, {"length": 20}),
    "ICT Fair Value Gap Entry": (s_fvg_entry, {"ema": 50}),
    "ICT Kill Zone Judas": (s_judas, {"range_min": 15, "zone_min": 90}),
    "Price Action Composite": (s_price_action, {"ema": 50, "lookback": 20}),
    "Macro Trend EMA Scalper": (s_macro_scalper, {"fast": 9, "slow": 21, "macro": 200}),
    "Fibonacci + EMA": (s_fib_ema, {"length": 30, "ema": 50}),
    "Fibonacci + RSI": (s_fib_rsi, {"length": 30}),
    "Fibonacci + Pivot Points": (s_fib_pivot, {"length": 30}),
    "Fibonacci + FVG": (s_fib_fvg, {"length": 30, "window": 8}),
    "Fibonacci + Price Action": (s_fib_pa, {"length": 30}),
    "Trendline Break Retest + EMA": (s_trend_retest, {"swing": 5, "ema": 50, "window": 15}),
    "EMA + Pivot S/R Break": (s_ema_pivot_break, {"ema": 21}),
    "Fixed Range Volume Profile": (s_vol_profile, {"length": 100}),
    "Accumulation Manipulation Distribution": (s_amd, {"lookback": 20, "window": 6, "atr_mult": 5.0}),
    "Liquidity Sweep Reversal": (s_sweep_reversal, {"swing": 10}),
    "Break of Structure": (s_bos, {"swing": 5}),
    "Change of Character": (s_choch, {"swing": 5}),
}
HYBRID, STRADDLE, ZERO_HERO = "Hybrid (all must agree)", "Straddle / Strangle", "Zero Hero (options, Dhan)"
IMMEDIATE = {"Simple Buy", "Simple Sell", "Price Threshold", "Price % Threshold"}
NOT_OPTIMIZABLE = {"Simple Buy", "Simple Sell", "Price Threshold", "Price % Threshold"}


def raw_signals(df, strategy, params):
    if strategy == HYBRID:
        parts = params.get("members") or []
        if not parts:
            return _none(df)
        w = params.get("window", 3)
        longs, shorts = pd.Series(True, df.index), pd.Series(True, df.index)
        for name in parts:
            l, s = raw_signals(df, name, params.get("member_params", {}).get(name, STRATEGIES[name][1]))
            longs &= recent(l, w)
            shorts &= recent(s, w)
        return fresh(longs), fresh(shorts)
    if strategy not in STRATEGIES:
        return _none(df)
    fn, defaults = STRATEGIES[strategy]
    l, s = fn(df, {**defaults, **(params or {})})
    return l.fillna(False).astype(bool), s.fillna(False).astype(bool)


# ───────────────────────── Entry filters ─────────────────────────
FILTERS = {  # name: default parameters
    "ADX range": {"length": 14, "min": 20.0, "max": 60.0},
    "Break of structure": {"swing": 5, "bars": 10},
    "Change of character": {"swing": 5, "bars": 10},
    "Volume N x average": {"length": 20, "n": 1.5},
    "Absolute OI": {"min_oi": 0.0},
    "Change in OI": {"mode": "N x average", "value": 1.5, "length": 20},
    "Change in regime": {"length": 20, "er": 0.3},
    "Supertrend": {"atr_len": 10, "factor": 3.0},
    "VWAP": {},
    "MACD": {"fast": 12, "slow": 26, "signal": 9},
    "Bollinger Bands": {"length": 20, "mult": 2.0},
    "RSI": {"length": 14, "long_min": 50.0, "short_max": 50.0},
    "Fair value gap": {"bars": 5},
    "Liquidity sweep": {"swing": 10, "bars": 10},
    "Demand zone sustain": {"mult": 1.5},
    "Supply zone sustain": {"mult": 1.5},
    "Crossover type": {"type": "Simple", "atr_mult": 1.0, "points": 5.0},
    "Crossover angle": {"fast": 9, "slow": 21, "min": 0.0, "max": 100.0},
    "EMA 20": {}, "SMA 20": {}, "EMA 63": {},
    "Daily SMA 50": {}, "Daily SMA 100": {}, "Daily SMA 200": {},
}
FILTER_CHOICES = {"mode": ["N x average", "Absolute"], "type": ["Simple", "ATR based candle", "Custom candle size"]}


def filter_masks(df, name, p, daily=None):
    p = {**FILTERS[name], **p}
    c = df.Close
    true = pd.Series(True, df.index)
    if name == "ADX range":
        adx = dmi(df, p["length"], p["length"])[2]
        ok = adx.between(p["min"], p["max"])
        return ok, ok
    if name in ("Break of structure", "Change of character"):
        bu, bd, cu, cd = structure(df, p["swing"])
        l, s = (bu, bd) if name == "Break of structure" else (cu, cd)
        return recent(l | (cu if name == "Break of structure" else l), p["bars"]), \
            recent(s | (cd if name == "Break of structure" else s), p["bars"])
    if name == "Volume N x average":
        if df.Volume.sum() == 0:
            return ~true, ~true
        ok = df.Volume > p["n"] * sma(df.Volume, p["length"])
        return ok, ok
    if name in ("Absolute OI", "Change in OI"):
        if "OI" not in df.columns:
            return ~true, ~true
        if name == "Absolute OI":
            ok = df.OI >= p["min_oi"]
        else:
            d = df.OI.diff().abs()
            ok = d >= p["value"] if p["mode"] == "Absolute" else d >= p["value"] * sma(d, p["length"])
        return ok, ok
    if name == "Change in regime":  # efficiency ratio: trending vs choppy
        change = (c - c.shift(p["length"])).abs()
        er = change / c.diff().abs().rolling(p["length"]).sum().replace(0, np.nan)
        ok = er >= p["er"]
        return ok, ok
    if name == "Supertrend":
        d = supertrend(df, p["atr_len"], p["factor"])[1]
        return d == 1, d == -1
    if name == "VWAP":
        v = vwap(df)
        return c > v, c < v
    if name == "MACD":
        line, sig, _ = macd(c, p["fast"], p["slow"], p["signal"])
        return line > sig, line < sig
    if name == "Bollinger Bands":
        mid = sma(c, p["length"])
        return c > mid, c < mid
    if name == "RSI":
        r = rsi(c, p["length"])
        return r >= p["long_min"], r <= p["short_max"]
    if name == "Fair value gap":
        return recent(bull_fvg(df), p["bars"]), recent(bear_fvg(df), p["bars"])
    if name == "Liquidity sweep":
        bu, be = sweeps(df, p["swing"])
        return recent(bu, p["bars"]), recent(be, p["bars"])
    if name == "Demand zone sustain":
        d_low, _, _, _ = zones(df, p["mult"])
        return c > d_low, true
    if name == "Supply zone sustain":
        _, _, _, s_high = zones(df, p["mult"])
        return true, c < s_high
    if name == "Crossover type":
        if p["type"] == "Simple":
            return true, true
        body = c - df.Open
        size = p["atr_mult"] * atr(df, 14) if p["type"] == "ATR based candle" else p["points"]
        return body >= size, -body >= size
    if name == "Crossover angle":
        spread = ema(c, p["fast"]) - ema(c, p["slow"])
        angle = np.degrees(np.arctan(spread.diff().abs() / atr(df, 14) * 10))
        ok = angle.between(p["min"], p["max"])
        return ok, ok
    if name in ("EMA 20", "SMA 20", "EMA 63"):
        line = sma(c, 20) if name == "SMA 20" else ema(c, int(name.split()[1]))
        return c > line, c < line
    if name.startswith("Daily SMA"):
        n = int(name.split()[-1])
        if daily is None or len(daily) <= n:
            return ~true, ~true
        d = sma(daily.Close, n).shift()  # previous day's value, so no look-ahead
        line = d.reindex(df.index.normalize(), method="ffill")
        line.index = df.index
        return c > line, c < line
    return true, true


def build_signals(df, cfg, daily=None):
    """Strategy + filters + flip + direction. Returns boolean arrays."""
    l, s = raw_signals(df, cfg["strategy"], cfg.get("params", {}))
    l, s = l.copy(), s.copy()
    for name, p in cfg.get("filters", {}).items():
        fl, fs = filter_masks(df, name, p, daily)
        l &= fl.fillna(False).astype(bool)
        s &= fs.fillna(False).astype(bool)
    if cfg.get("flip"):
        l, s = s, l
    direction = cfg.get("direction", "Both")
    if direction == "Long only":
        s = s & False
    elif direction == "Short only":
        l = l & False
    return l.to_numpy(), s.to_numpy()


# ───────────────────────── Stop-loss and target ─────────────────────────
SL_TYPES = [
    "Custom points", "Fixed percentage", "Trailing SL (points)", "Current candle low/high",
    "Previous candle low/high", "Trailing current candle low/high", "Trailing previous candle low/high",
    "Current swing low/high", "Trailing current swing low/high", "Trailing previous swing low/high",
    "ATR based", "Risk reward", "Strategy signal exit", "Reverse EMA crossover", "Stepwise trail (n, k, l)",
    "Activate trail after X points", "Step lock (every S points)", "Smart: Chandelier ATR trail",
    "Smart: Supertrend trail", "Smart: Parabolic SAR trail", "Smart: Breakeven then ATR trail",
    "Smart: EMA trail", "Smart: Swing + ATR buffer",
]
TARGET_TYPES = [
    "Custom points", "Fixed percentage", "Trailing target (display only)", "Current candle low/high",
    "Previous candle low/high", "Trailing current candle low/high", "Trailing previous candle low/high",
    "Current swing low/high", "Trailing current swing low/high", "Trailing previous swing low/high",
    "ATR based", "Risk reward", "Strategy signal exit", "Reverse EMA crossover",
    "Smart: Fibonacci 1.618 extension", "Smart: Next pivot level", "Smart: Bollinger band",
]
RISK_DEFAULTS = {"sl_points": 10.0, "sl_pct": 0.5, "tg_points": 20.0, "tg_pct": 1.0, "atr_len": 14,
                 "sl_atr": 1.5, "tg_atr": 3.0, "rr": 2.0, "swing": 5, "n": 10.0, "k": 5.0, "l": 0.0,
                 "activate": 100.0, "act_mode": "Trail", "act_value": 10.0, "step": 50.0, "step_sl": 20.0,
                 "buffer": 0.5, "rev_fast": 9, "rev_slow": 21, "fallback_sl": False, "fallback_sl_pts": 20.0,
                 "fallback_tg": False, "fallback_tg_pts": 40.0}


def risk_context(df, cfg):
    """Arrays the exit rules need, each known at the close of its bar."""
    r = {**RISK_DEFAULTS, **cfg.get("risk", {})}
    kinds = (cfg["sl_type"], cfg["tg_type"])
    text = " ".join(kinds)
    x = {"o": df.Open.to_numpy(float), "h": df.High.to_numpy(float), "l": df.Low.to_numpy(float),
         "c": df.Close.to_numpy(float), "atr": atr(df, r["atr_len"]).to_numpy()}
    if "swing" in text.lower() or "Fibonacci" in text:
        lh, ll, ph, pl = pivots(df, r["swing"], r["swing"])
        x.update(lh=lh.to_numpy(), ll=ll.to_numpy(), ph=ph.to_numpy(), pl=pl.to_numpy())
    if "Supertrend" in text:
        x["st"] = supertrend(df)[0].to_numpy()
    if "SAR" in text:
        x["sar"] = psar(df).to_numpy()
    if "Chandelier" in text:
        x["hh"], x["lw"] = df.High.rolling(22).max().to_numpy(), df.Low.rolling(22).min().to_numpy()
    if "EMA trail" in text:
        x["ema_t"] = ema(df.Close, r["rev_slow"]).to_numpy()
    if "Bollinger" in text:
        u, _, lo = bollinger(df.Close)
        x["bbu"], x["bbl"] = u.to_numpy(), lo.to_numpy()
    if "pivot level" in text:
        x["piv"] = daily_floor_pivots(df)[["S2", "S1", "P", "R1", "R2"]].to_numpy()
    if "Reverse EMA crossover" in kinds:
        f, s = ema(df.Close, r["rev_fast"]), ema(df.Close, r["rev_slow"])
        x["rev_long"], x["rev_short"] = cross_dn(f, s).to_numpy(), cross_up(f, s).to_numpy()
    return x, r


def structural_stop(kind, r, x, i, side):
    """Price level from chart structure at bar i (side +1 long, -1 short)."""
    lo = side == 1
    if "previous candle" in kind.lower():
        j = max(i - 1, 0)
        return x["l"][j] if lo else x["h"][j]
    if "current candle" in kind.lower():
        return x["l"][i] if lo else x["h"][i]
    if "previous swing" in kind:
        return x["pl"][i] if lo else x["ph"][i]
    if "swing" in kind.lower():
        v = x["ll"][i] if lo else x["lh"][i]
        if "buffer" in kind:
            v = v - side * r["buffer"] * x["atr"][i]
        return v
    return np.nan


def initial_stop(cfg, r, x, i, side, entry):
    kind = cfg["sl_type"]
    v = np.nan
    if kind in ("Custom points", "Trailing SL (points)"):
        v = entry - side * r["sl_points"]
    elif kind == "Fixed percentage":
        v = entry - side * abs(entry) * r["sl_pct"] / 100
    elif "candle" in kind or "swing" in kind.lower():
        v = structural_stop(kind, r, x, i, side)
    elif kind in ("ATR based", "Smart: Breakeven then ATR trail"):
        v = entry - side * r["sl_atr"] * x["atr"][i]
    elif kind == "Risk reward":
        tg_dist = {"Fixed percentage": abs(entry) * r["tg_pct"] / 100,
                   "ATR based": r["tg_atr"] * x["atr"][i]}.get(cfg["tg_type"], r["tg_points"])
        v = entry - side * tg_dist / max(r["rr"], 1e-9)
    elif kind == "Stepwise trail (n, k, l)":
        v = entry - side * r["n"]
    elif kind in ("Activate trail after X points", "Step lock (every S points)"):
        v = entry - side * r["sl_points"]
    elif kind == "Smart: Chandelier ATR trail":
        v = (x["hh"][i] if side == 1 else x["lw"][i]) - side * 3 * x["atr"][i]
    elif kind == "Smart: Supertrend trail":
        v = x["st"][i]
    elif kind == "Smart: Parabolic SAR trail":
        v = x["sar"][i]
    elif kind == "Smart: EMA trail":
        v = x["ema_t"][i]
    return v


def trail_stop(kind, r, x, i, side, entry, best, sl):
    """New stop after bar i closes (or after a live tick). Stops only ever tighten."""
    favour = (best - entry) * side
    v = np.nan
    if kind == "Trailing SL (points)":
        v = best - side * r["sl_points"]
    elif kind == "Stepwise trail (n, k, l)":
        if favour >= r["k"]:
            v = entry + side * (r["l"] + max(0.0, favour - r["n"]))
    elif kind == "Activate trail after X points":
        if favour >= r["activate"]:
            v = best - side * r["act_value"] if r["act_mode"] == "Trail" else entry + side * r["act_value"]
    elif kind == "Step lock (every S points)":
        steps = math.floor(favour / r["step"]) if r["step"] > 0 else 0
        if steps >= 1:
            v = entry + side * (steps * r["step"] - r["step_sl"])
    elif x is None:
        return sl
    elif kind.startswith("Trailing"):
        v = structural_stop(kind, r, x, i, side)
    elif kind == "Smart: Chandelier ATR trail":
        v = (x["hh"][i] if side == 1 else x["lw"][i]) - side * 3 * x["atr"][i]
    elif kind == "Smart: Supertrend trail":
        v = x["st"][i]
    elif kind == "Smart: Parabolic SAR trail":
        v = x["sar"][i]
    elif kind == "Smart: EMA trail":
        v = x["ema_t"][i]
    elif kind == "Smart: Breakeven then ATR trail":
        a = x["atr"][i]
        if favour >= r["sl_atr"] * a:
            v = max(entry * side, (best - side * r["sl_atr"] * a) * side) * side
    if v is None or np.isnan(v):
        return sl
    if side * (x["c"][i] - v) <= 0 if x is not None else False:
        return sl  # a level already beyond the close cannot be placed as a stop
    if sl is None:
        return v
    return max(sl, v) if side == 1 else min(sl, v)


def target_level(cfg, r, x, i, side, entry, sl):
    kind = cfg["tg_type"]
    hi = side == 1
    v = np.nan
    if kind in ("Custom points", "Trailing target (display only)"):
        v = entry + side * r["tg_points"]
    elif kind == "Fixed percentage":
        v = entry + side * abs(entry) * r["tg_pct"] / 100
    elif "previous candle" in kind.lower():
        j = max(i - 1, 0)
        v = x["h"][j] if hi else x["l"][j]
    elif "current candle" in kind.lower():
        v = x["h"][i] if hi else x["l"][i]
    elif "previous swing" in kind:
        v = x["ph"][i] if hi else x["pl"][i]
    elif "swing" in kind:
        v = x["lh"][i] if hi else x["ll"][i]
    elif kind == "ATR based":
        v = entry + side * r["tg_atr"] * x["atr"][i]
    elif kind == "Risk reward":
        dist = abs(entry - sl) if sl is not None else r["sl_points"]
        v = entry + side * r["rr"] * dist
    elif kind == "Smart: Fibonacci 1.618 extension":
        v = entry + side * 1.618 * abs(x["lh"][i] - x["ll"][i])
    elif kind == "Smart: Next pivot level":
        levels = x["piv"][i]
        ahead = levels[(levels - entry) * side > 0] if not np.isnan(levels).all() else []
        if len(ahead):
            v = ahead.min() if hi else ahead.max()
    elif kind == "Smart: Bollinger band":
        v = x["bbu"][i] if hi else x["bbl"][i]
    return v


def open_levels(cfg, r, x, i, side, entry, allow_negative=False):
    """Stop and target for a new trade. Returns (ok, sl, target)."""
    def valid(v, direction):
        return v is not None and not np.isnan(v) and (v - entry) * direction > 0 and (allow_negative or v > 0)

    exit_only = cfg["sl_type"] in ("Strategy signal exit", "Reverse EMA crossover")
    sl = None
    if not exit_only:
        v = initial_stop(cfg, r, x, i, side, entry)
        if valid(v, -side):
            sl = float(v)
    if sl is None and r["fallback_sl"]:
        v = entry - side * r["fallback_sl_pts"]
        sl = float(v) if valid(v, -side) else None
    if sl is None and not exit_only:
        return False, None, None  # never open a price-stop trade without a usable stop
    tg = None
    if cfg["tg_type"] not in ("Strategy signal exit", "Reverse EMA crossover"):
        v = target_level(cfg, r, x, i, side, entry, sl)
        if valid(v, side):
            tg = float(v)
    if tg is None and r["fallback_tg"]:
        v = entry + side * r["fallback_tg_pts"]
        tg = float(v) if valid(v, side) else None
    return True, sl, tg


# ───────────────────────── Costs (NSE/BSE, rates from April 2026) ─────────────────────────
def charges(trade_type, buy_price, sell_price, qty, exchange="NSE", brokerage_cap=20.0, dp_charge=15.34):
    buy, sell = abs(buy_price) * qty, abs(sell_price) * qty
    turnover = buy + sell
    brk = lambda v: min(brokerage_cap, 0.0003 * v)
    bse = exchange == "BSE"
    if trade_type == "Stocks Intraday":
        stt, stamp, txn = 0.00025 * sell, 0.00003 * buy, (0.0000375 if bse else 0.0000307) * turnover
        brokerage, dp = brk(buy) + brk(sell), 0.0
    elif trade_type == "Stocks Delivery":
        stt, stamp, txn = 0.001 * turnover, 0.00015 * buy, (0.0000375 if bse else 0.0000307) * turnover
        brokerage, dp = 0.0, dp_charge
    elif "Futures" in trade_type:
        stt, stamp, txn = 0.0005 * sell, 0.00002 * buy, (0.0 if bse else 0.0000183) * turnover
        brokerage, dp = brk(buy) + brk(sell), 0.0
    else:
        stt, stamp, txn = 0.0015 * sell, 0.00003 * buy, (0.000325 if bse else 0.0003553) * turnover
        brokerage, dp = 2 * brokerage_cap, 0.0
    sebi = 0.000001 * turnover
    gst = 0.18 * (brokerage + sebi + txn)
    return stt + stamp + txn + sebi + gst + brokerage + dp


def money(cfg, side, entry, exit_, qty):
    """(points, gross, charges, net). Options are modelled from the underlying with a delta."""
    points = (exit_ - entry) * side
    is_opt = "Options" in cfg.get("trade_type", "")
    delta = cfg.get("delta", 0.5) if is_opt else 1.0
    gross = points * delta * qty
    cost = 0.0
    if cfg.get("costs") and cfg.get("indian", True):
        if is_opt:
            prem = cfg.get("premium", 150.0)
            buy, sell = prem, max(prem + points * delta, 0.05)
        else:
            buy, sell = (entry, exit_) if side == 1 else (exit_, entry)
        cost = charges(cfg["trade_type"], buy, sell, qty, cfg.get("exchange", "NSE"), cfg.get("brokerage", 20.0))
    return points, gross, cost, gross - cost


def side_label(cfg, side):
    if "Options" in cfg.get("trade_type", ""):
        return "BUY CE" if side == 1 else "BUY PE"
    return "BUY (long)" if side == 1 else "SELL (short)"


def fmt_time(t):
    return pd.Timestamp(t).strftime("%d-%b-%Y %H:%M:%S")


def advice(t, sl_initial):
    risk = abs(t["Entry price"] - sl_initial) if sl_initial is not None else None
    mfe = t["MFE points"]
    if t["Points"] <= 0 and risk and mfe >= risk:
        return "Ran 1R in favour then lost: try breakeven or a trailing stop"
    if t["Points"] <= 0 and t["Bars held"] <= 1:
        return "Stopped almost at once: stop may be inside normal noise"
    if t["Points"] > 0 and mfe > 2 * t["Points"]:
        return "Left much of the move: try a wider target or trail"
    return ""


def make_trade(cfg, side, qty, entry_time, exit_time, entry, exit_, sl0, sl, tg, hi, lo, reason):
    points, gross, cost, net = money(cfg, side, entry, exit_, qty)
    t = {"Entry time (IST)": fmt_time(entry_time), "Exit time (IST)": fmt_time(exit_time),
         "Side": side_label(cfg, side), "Qty": qty, "Entry price": round(entry, 4), "Exit price": round(exit_, 4),
         "SL price": None if sl0 is None else round(sl0, 4), "Final SL": None if sl is None else round(sl, 4),
         "Target price": None if tg is None else round(tg, 4), "Highest": round(hi, 4), "Lowest": round(lo, 4),
         "Points": round(points, 4), "Gross PnL": round(gross, 2), "Charges": round(cost, 2),
         "PnL": round(net, 2), "Return %": round(points / abs(entry) * 100, 4) if entry else 0.0,
         "MFE points": round(max((hi - entry) * side, (lo - entry) * side, 0), 4), "Exit reason": reason}
    return t


# ───────────────────────── Backtest ─────────────────────────
def backtest(df, start, cfg, signals=None, ctx=None, daily=None):
    """Signal on candle N -> entry at N+1 open. Within a candle the stop is checked before the target.
    Returns (trades, skipped_entries)."""
    long_sig, short_sig = signals if signals is not None else build_signals(df, cfg, daily)
    x, r = ctx if ctx is not None else risk_context(df, cfg)
    o, h, l, c = x["o"], x["h"], x["l"], x["c"]
    n = len(df)
    times = df.index
    sl_type, tg_type = cfg["sl_type"], cfg["tg_type"]
    display_only = tg_type == "Trailing target (display only)"
    moving_target = tg_type.startswith("Trailing") and not display_only
    squareoff = cfg.get("squareoff_min")
    mins = (times.hour * 60 + times.minute).to_numpy()
    days = times.normalize().asi8
    intraday = n > 1 and TF_MINUTES.get(cfg.get("tf", "1m"), 1) < 1440
    qty = cfg.get("qty", 1)
    neg_ok = parse_spec(cfg.get("spec", ""))[0] == "diff" if cfg.get("spec") else False
    sig_idx = np.flatnonzero(long_sig | short_sig)
    trades, skipped = [], 0
    pos = max(start - 1, 0)
    while True:
        k = np.searchsorted(sig_idx, pos)
        if k >= len(sig_idx):
            break
        i = int(sig_idx[k])
        e = i + 1
        if e >= n:
            break
        pos = i + 1
        if long_sig[i] and short_sig[i]:
            continue
        side = 1 if long_sig[i] else -1
        if squareoff and intraday and (mins[e] >= squareoff or days[e] != days[i]):
            continue
        entry = o[e]
        ok, sl, tg = open_levels(cfg, r, x, i, side, entry, neg_ok)
        if not ok:
            skipped += 1
            continue
        sl0, best, hi, lo = sl, entry, entry, entry
        exit_price = reason = None
        j = e
        while j < n:
            gap_checks = j > e
            if squareoff and intraday and j > e and days[j] != days[e]:
                exit_price, reason, j = c[j - 1], "Intraday square-off", j - 1
                break
            sl_hit = sl is not None and (l[j] <= sl if side == 1 else h[j] >= sl)
            tg_hit = tg is not None and not display_only and (h[j] >= tg if side == 1 else l[j] <= tg)
            if sl_hit:  # conservative: stop first
                exit_price = o[j] if gap_checks and (o[j] - sl) * side < 0 else sl
                reason = "Stop-loss" if sl == sl0 else "Trailing stop"
            elif tg_hit:
                exit_price = o[j] if gap_checks and (o[j] - tg) * side > 0 else tg
                reason = "Target"
            if exit_price is not None:
                hi, lo = max(hi, h[j]), min(lo, l[j])
                break
            hi, lo = max(hi, h[j]), min(lo, l[j])
            best = hi if side == 1 else lo
            if squareoff and intraday and mins[j] >= squareoff:
                exit_price, reason = c[j], "Intraday square-off"
                break
            signal_exit = None
            if "Strategy signal exit" in (sl_type, tg_type) and (short_sig[j] if side == 1 else long_sig[j]):
                signal_exit = "Opposite strategy signal"
            if "Reverse EMA crossover" in (sl_type, tg_type) and x["rev_long" if side == 1 else "rev_short"][j]:
                signal_exit = "Reverse EMA crossover"
            if signal_exit and j + 1 < n:
                j += 1
                exit_price, reason = o[j], signal_exit
                hi, lo = max(hi, o[j]), min(lo, o[j])
                break
            sl = trail_stop(sl_type, r, x, j, side, entry, best, sl)
            if moving_target:
                v = target_level(cfg, r, x, j, side, entry, sl)
                if not np.isnan(v) and (v - c[j]) * side > 0:
                    tg = float(v)
            elif display_only and tg is not None:
                v = best + side * r["tg_points"]
                tg = max(tg, v) if side == 1 else min(tg, v)
            j += 1
        if exit_price is None:
            j = n - 1
            exit_price, reason = c[j], "Open at end of data"
        t = make_trade(cfg, side, qty, times[e], times[j], entry, float(exit_price), sl0, sl, tg, hi, lo, reason)
        t.update({"Signal time (IST)": fmt_time(times[i]), "Candle open": o[j], "Candle high": h[j],
                  "Candle low": l[j], "Candle close": c[j], "Bars held": j - e + 1})
        t["Recommendation"] = advice(t, sl0)
        t["_entry_i"], t["_exit_i"] = e, j
        trades.append(t)
        pos = max(j, i + 1)  # a signal on the exit candle may open the next trade
    return trades, skipped


def metrics(trades):
    n = len(trades)
    if n == 0:
        return {"Trades": 0, "Wins": 0, "Losses": 0, "Accuracy %": 0.0, "Points won": 0.0, "Points lost": 0.0,
                "Net points": 0.0, "Gross PnL": 0.0, "Charges": 0.0, "Net PnL": 0.0, "Expectancy": 0.0,
                "Profit factor": 0.0, "Risk reward": 0.0, "Sharpe": 0.0, "Max drawdown": 0.0, "Return %": 0.0}
    net = np.array([t["PnL"] for t in trades], float)
    pts = np.array([t["Points"] for t in trades], float)
    ret = np.array([t["Return %"] for t in trades], float)
    wins, losses = net[net > 0], net[net <= 0]
    eq = np.concatenate([[0], net.cumsum()])
    loss_sum = -losses.sum()
    return {"Trades": n, "Wins": len(wins), "Losses": len(losses), "Accuracy %": round(len(wins) / n * 100, 2),
            "Points won": round(float(pts[pts > 0].sum()), 2), "Points lost": round(float(pts[pts <= 0].sum()), 2),
            "Net points": round(float(pts.sum()), 2),
            "Gross PnL": round(sum(t["Gross PnL"] for t in trades), 2),
            "Charges": round(sum(t["Charges"] for t in trades), 2), "Net PnL": round(float(net.sum()), 2),
            "Expectancy": round(float(net.mean()), 2),
            "Profit factor": round(float(wins.sum() / loss_sum), 2) if loss_sum > 0 else (99.0 if len(wins) else 0.0),
            "Risk reward": round(float(wins.mean() / -losses.mean()), 2) if len(wins) and loss_sum > 0 else 0.0,
            "Sharpe": round(float(ret.mean() / ret.std(ddof=1)), 3) if n > 1 and ret.std(ddof=1) > 0 else 0.0,
            "Max drawdown": round(float((np.maximum.accumulate(eq) - eq).max()), 2),
            "Return %": round(float(ret.sum()), 3)}


# ───────────────────────── Straddle / strangle model ─────────────────────────
def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(spot, strike, days, vol, call, rate=0.065):
    t = max(days, 0.001) / 365
    if spot <= 0 or strike <= 0 or vol <= 0:
        return max(0.0, (spot - strike) if call else (strike - spot))
    d1 = (math.log(spot / strike) + (rate + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return spot * norm_cdf(d1) - strike * math.exp(-rate * t) * norm_cdf(d2)
    return strike * math.exp(-rate * t) * norm_cdf(-d2) - spot * norm_cdf(-d1)


class Basket:
    """Long CE + long PE with optional scale-in on whichever leg moves k points."""

    def __init__(self, ce, pe, qty, sc):
        self.sc = sc
        self.legs = {t: {"qty": qty, "cost": qty * px, "start": px, "steps": 0} for t, px in (("CE", ce), ("PE", pe))}
        self.base = qty
        self.entry_premium = ce + pe

    def adds(self, ce, pe):
        """Quantities to add now: list of (leg, qty, price)."""
        out = []
        sc = self.sc
        if not sc.get("on") or sc.get("k", 0) <= 0:
            return out
        for name, px in (("CE", ce), ("PE", pe)):
            leg = self.legs[name]
            move = px - leg["start"] if sc.get("mode", "In favour") == "In favour" else leg["start"] - px
            due = min(int(max(move, 0) // sc["k"]), int(sc["m"]))
            while leg["steps"] < due:
                leg["steps"] += 1
                out.append((name, int(self.base * sc["mult"]), px))
        return out

    def add(self, name, qty, price):
        self.legs[name]["qty"] += qty
        self.legs[name]["cost"] += qty * price

    def pnl(self, ce, pe):
        return (self.legs["CE"]["qty"] * ce - self.legs["CE"]["cost"]
                + self.legs["PE"]["qty"] * pe - self.legs["PE"]["cost"])

    def total_qty(self):
        return self.legs["CE"]["qty"] + self.legs["PE"]["qty"]


def straddle_strikes(spot, step, width):
    atm = round(spot / step) * step
    return atm + width * step, atm - width * step


def backtest_straddle(df, start, cfg):
    """Model premiums (Black-Scholes) on candle closes. One basket per day/holding window."""
    sc, r = cfg["straddle"], cfg["risk"]
    qty, vol = cfg["qty"], sc["vol"] / 100
    closes, times = df.Close.to_numpy(float), df.index
    intraday = TF_MINUTES[cfg["tf"]] < 1440
    trades, basket = [], None
    for i in range(start, len(df)):
        spot, t = closes[i], times[i]
        new_day = intraday and i > 0 and t.date() != times[i - 1].date()
        if basket is None:
            if i == len(df) - 1:
                break
            step = sc["step"]
            kc, kp = straddle_strikes(spot, step, sc["width"])
            born, expiry_days, i0 = t, sc["dte"], i
            ce, pe = bs_price(spot, kc, expiry_days, vol, True), bs_price(spot, kp, expiry_days, vol, False)
            basket = Basket(ce, pe, qty, sc)
            hi = lo = ce + pe
            continue
        left = expiry_days - (t - born).total_seconds() / 86400
        ce, pe = bs_price(spot, kc, left, vol, True), bs_price(spot, kp, left, vol, False)
        for name, q, px in basket.adds(ce, pe):
            basket.add(name, q, px)
        total = ce + pe
        hi, lo = max(hi, total), min(lo, total)
        move = total - basket.entry_premium
        reason = None
        day_end = intraday and (i + 1 >= len(df) or times[i + 1].date() != t.date())
        if move <= -r["sl_points"]:
            reason = "Premium stop-loss"
        elif move >= r["tg_points"]:
            reason = "Premium target"
        elif left <= 0.05:
            reason = "Expiry"
        elif day_end or new_day:
            reason = "End of day"
        elif i == len(df) - 1:
            reason = "Open at end of data"
        if reason:
            gross = basket.pnl(ce, pe)
            cost = 0.0
            if cfg["costs"] and cfg["indian"]:
                for name, px in (("CE", ce), ("PE", pe)):
                    leg = basket.legs[name]
                    cost += charges("Index Options", leg["cost"] / leg["qty"], px, leg["qty"], cfg["exchange"],
                                    cfg["brokerage"])
            tr = make_trade(cfg, 1, qty, born, t, basket.entry_premium, total, None, None, None, hi, lo, reason)
            tr.update({"Side": f"BUY {kc:g}CE + {kp:g}PE", "Qty": basket.total_qty(), "Points": round(move, 4),
                       "Gross PnL": round(gross, 2), "Charges": round(cost, 2), "PnL": round(gross - cost, 2),
                       "Signal time (IST)": fmt_time(born), "Candle open": df.Open.iloc[i],
                       "Candle high": df.High.iloc[i], "Candle low": df.Low.iloc[i], "Candle close": spot,
                       "Bars held": i - i0, "Recommendation": "Model premium, not traded prices",
                       "_entry_i": i0, "_exit_i": i})
            trades.append(tr)
            basket = None
    return trades, 0


# ───────────────────────── Optimizer ─────────────────────────
PARAM_GRID = {"fast": [5, 8, 9, 12, 13, 21], "slow": [21, 26, 34, 50, 55], "mid": [13, 21, 34],
              "macro": [100, 200], "ema": [20, 21, 34, 50, 100], "length": [7, 10, 14, 20, 30, 50],
              "lookback": [10, 15, 20, 30, 50], "swing": [3, 5, 8, 10], "window": [3, 5, 8, 12],
              "factor": [2.0, 2.5, 3.0, 4.0], "atr_len": [7, 10, 14], "mult": [1.5, 2.0, 2.5],
              "atr_mult": [3.0, 5.0, 8.0], "long_level": [55, 60, 65, 70], "short_level": [45, 40, 35, 30],
              "min_adx": [15, 20, 25], "minutes": [5, 15, 30], "range_min": [15, 30], "zone_min": [60, 90, 150],
              "z": [1.5, 2.0, 2.5], "threshold": [0.1, 0.2, 0.5, 1.0], "level": [100, 150], "k": [9, 14, 21],
              "step": [0.01, 0.02, 0.03], "fib_len": [20, 30, 50]}
OBJECTIVES = {  # label: (metric, sign)
    "Balanced score": ("score", 1), "Net PnL": ("Net PnL", 1), "Net points": ("Net points", 1),
    "Accuracy": ("Accuracy %", 1), "Risk reward": ("Risk reward", 1), "Expectancy": ("Expectancy", 1),
    "Sharpe ratio": ("Sharpe", 1), "Profit factor": ("Profit factor", 1), "Lowest max drawdown": ("Max drawdown", -1),
}


def auto_risk_profiles():
    """(sl_type, tg_type, overrides). ATR and percentage scale to any instrument's price."""
    out = []
    for sl in (1.0, 1.5, 2.0, 3.0):
        for rr in (1.0, 1.5, 2.0, 3.0):
            out.append(("ATR based", "Risk reward", {"sl_atr": sl, "rr": rr}))
    for p in (0.25, 0.5, 1.0, 2.0):
        for rr in (1.0, 2.0):
            out.append(("Fixed percentage", "Risk reward", {"sl_pct": p, "rr": rr}))
    out += [("Smart: Chandelier ATR trail", "Trailing target (display only)", {}),
            ("Smart: Supertrend trail", "Risk reward", {"rr": 2.0}),
            ("Smart: Breakeven then ATR trail", "ATR based", {"tg_atr": 3.0}),
            ("Trailing previous swing low/high", "Risk reward", {"rr": 2.0}),
            ("Current swing low/high", "Risk reward", {"rr": 2.0}),
            ("Previous candle low/high", "Risk reward", {"rr": 1.5}),
            ("ATR based", "Strategy signal exit", {"sl_atr": 2.0}),
            ("ATR based", "ATR based", {"sl_atr": 2.0, "tg_atr": 1.0}),
            ("ATR based", "ATR based", {"sl_atr": 3.0, "tg_atr": 0.75})]
    return out


def manual_risk_profiles(sl_types, tg_types, sl_values, tg_values, base):
    """Cross product of chosen types with chosen values (values apply to the unit of each type)."""
    def variants(kind, values, prefix):
        key = {"Custom points": "points", "Trailing SL (points)": "points", "Fixed percentage": "pct",
               "ATR based": "atr", "Trailing target (display only)": "points"}.get(kind)
        if kind == "Risk reward":
            return [{"rr": v} for v in values] or [{}]
        if key is None:
            return [{}]
        return [{f"{prefix}_{key}": v} for v in values] or [{}]

    out = []
    for s, t in product(sl_types, tg_types):
        if s == "Risk reward" and t == "Risk reward":
            continue
        for a, b in product(variants(s, sl_values, "sl"), variants(t, tg_values, "tg")):
            out.append((s, t, {**a, **b}))
    return out


def param_variants(strategy, base, rng, limit=60):
    keys = [k for k in base if k in PARAM_GRID]
    if not keys:
        return [dict(base)]
    grid = [sorted(set(PARAM_GRID[k]) | {base[k]}) for k in keys]
    total = math.prod(len(g) for g in grid)
    pick = range(total) if total <= limit else rng.choice(total, limit, replace=False)
    out = [dict(base)]
    for idx in pick:
        v, idx = dict(base), int(idx)
        for k, g in zip(keys, grid):
            idx, rem = divmod(idx, len(g))
            v[k] = g[rem]
        if "fast" in v and "slow" in v and v["fast"] >= v["slow"]:
            continue
        if "mid" in v and not v.get("fast", 0) < v["mid"] < v.get("slow", 10 ** 9):
            continue
        out.append(v)
    return out


def mutate(cand, rng):
    c = {**cand, "params": dict(cand["params"]), "over": dict(cand["over"])}
    pool = [("params", k) for k in c["params"] if isinstance(c["params"][k], (int, float))] + \
           [("over", k) for k in c["over"]]
    if not pool:
        return c
    for _ in range(int(rng.integers(1, 3))):
        where, k = pool[int(rng.integers(len(pool)))]
        v = c[where][k]
        nv = v * float(rng.choice([0.75, 0.85, 1.15, 1.3]))
        if isinstance(v, int):
            nv = max(2, int(round(nv)))
            if nv == v:
                nv = v + 1
        else:
            nv = round(nv, 4)
        c[where][k] = nv
    if "fast" in c["params"] and "slow" in c["params"] and c["params"]["fast"] >= c["params"]["slow"]:
        c["params"]["slow"] = c["params"]["fast"] + 5
    return c


class Evaluator:
    """Scores candidates on one dataset with a train / unseen split. Signals are reused across risk settings."""

    def __init__(self, df, start, base_cfg, split, daily):
        self.df, self.start, self.base, self.daily = df, start, base_cfg, daily
        self.cut = start + int((len(df) - start) * split)
        self.sig_cache, self.rows, self.seen = {}, [], set()

    def config(self, c):
        risk = {**self.base["risk"], **c["over"]}
        return {**self.base, "strategy": c["strategy"], "params": c["params"], "sl_type": c["sl"],
                "tg_type": c["tg"], "risk": risk, "filters": c["filters"]}

    def signals(self, cfg):
        key = json.dumps([cfg["strategy"], cfg["params"], cfg["filters"]], sort_keys=True, default=str)
        if key not in self.sig_cache:
            if len(self.sig_cache) > 400:
                self.sig_cache.clear()
            self.sig_cache[key] = build_signals(self.df, cfg, self.daily)
        return self.sig_cache[key]

    def run(self, c):
        key = json.dumps(c, sort_keys=True, default=str)
        if key in self.seen:
            return None
        self.seen.add(key)
        cfg = self.config(c)
        sig = self.signals(cfg)
        ctx = risk_context(self.df, cfg)
        cut = self.cut
        train_sig = (sig[0][:cut], sig[1][:cut])
        train_ctx = ({k: v[:cut] for k, v in ctx[0].items()}, ctx[1])
        train, _ = backtest(self.df.iloc[:cut], self.start, cfg, train_sig, train_ctx)
        row = {"cand": c, "train": metrics(train), "test": None, "sig": sig}
        if cut < len(self.df) - 2:
            test, _ = backtest(self.df, cut + 1, cfg, sig, ctx)
            row["test"] = metrics(test)
        row.pop("sig")
        self.rows.append(row)
        return row


def score_of(m, objective):
    metric, sign = OBJECTIVES[objective]
    if metric == "score":
        if m["Trades"] == 0:
            return -1e18
        pf = min(m["Profit factor"], 5.0)
        return m["Sharpe"] * math.sqrt(m["Trades"]) + 0.5 * (pf - 1) + (m["Accuracy %"] - 50) / 100
    return sign * m[metric]


def qualifies(m, rules):
    return (m["Trades"] >= rules["min_trades"] and m["Accuracy %"] >= rules["min_acc"]
            and m["Risk reward"] >= rules["min_rr"])


def verdict(row):
    te = row["test"]
    if te is None:
        return "Not tested"
    if te["Trades"] < 3:
        return "Too few unseen trades"
    return "Holds up" if te["Net PnL"] > 0 else "Fails on unseen data"


def optimize_dataset(ev, space, budget, method, objective, rules, rng, progress=None):
    """space: strategies, params (defaults), profiles, filter_sets."""
    strategies, profiles, fsets = space["strategies"], space["profiles"], space["filter_sets"]

    def cand(strategy, params, prof, filters):
        return {"strategy": strategy, "params": params, "sl": prof[0], "tg": prof[1], "over": prof[2],
                "filters": filters}

    def defaults(s):
        return dict(space["params"].get(s, STRATEGIES.get(s, (None, {}))[1]))

    tried = 0

    def go(c):
        nonlocal tried
        if tried >= budget:
            return False
        if ev.run(c) is not None:
            tried += 1
            if progress and tried % 10 == 0:
                progress(tried / budget)
        return True

    def ranked(k):
        rows = [r for r in ev.rows if r["train"]["Trades"] >= max(1, rules["min_trades"] // 2)] or ev.rows
        return sorted(rows, key=lambda r: score_of(r["train"], objective), reverse=True)[:k]

    variants = {s: param_variants(s, defaults(s), rng) for s in strategies}
    if method == "Exhaustive grid":
        for s in strategies:
            for params, prof, f in product(variants[s], profiles, fsets):
                if not go(cand(s, params, prof, f)):
                    return
        return

    def random_one():
        s = strategies[int(rng.integers(len(strategies)))]
        return cand(s, variants[s][int(rng.integers(len(variants[s])))],
                    profiles[int(rng.integers(len(profiles)))], fsets[int(rng.integers(len(fsets)))])

    if method == "Random search":
        misses = 0
        while tried < budget and misses < 300:
            before = tried
            go(random_one())
            misses = 0 if tried > before else misses + 1
        return

    # Smart staged: screen every strategy, then spend the budget around the best ones.
    stage1 = budget * 0.4
    probe = [profiles[int(k)] for k in rng.permutation(len(profiles))]
    for k, prof in enumerate(probe):
        if tried >= stage1:
            break
        for s in strategies:
            if tried >= budget:
                break
            go(cand(s, defaults(s), prof, fsets[0]))
    top = ranked(8)
    stage2 = budget * 0.7
    misses = 0
    while tried < stage2 and top and misses < 300:
        base = top[int(rng.integers(len(top)))]["cand"]
        s = base["strategy"]
        roll = rng.random()
        c = dict(base)
        if roll < 0.45:
            c["params"] = variants[s][int(rng.integers(len(variants[s])))]
        elif roll < 0.8 or len(fsets) == 1:
            p = profiles[int(rng.integers(len(profiles)))]
            c.update(sl=p[0], tg=p[1], over=p[2])
        else:
            c["filters"] = fsets[int(rng.integers(len(fsets)))]
        before = tried
        go(c)
        misses = 0 if tried > before else misses + 1
    misses = 0
    while tried < budget and misses < 500:  # refinement around the current leaders
        leaders = ranked(6)
        base = leaders[int(rng.integers(len(leaders)))]["cand"] if leaders and rng.random() < 0.8 else None
        before = tried
        go(mutate(base, rng) if base else random_one())
        misses = 0 if tried > before else misses + 1


def select_rows(rows, objective, rules, prefer_robust, top_n):
    """Returns (qualified, near_misses). Ranking uses training data; unseen data only confirms."""
    def key(r):
        holds = verdict(r) == "Holds up" if prefer_robust else True
        return (holds, score_of(r["train"], objective))

    good = [r for r in rows if qualifies(r["train"], rules)]
    near = [r for r in rows if not qualifies(r["train"], rules) and r["train"]["Trades"] > 0]
    good.sort(key=key, reverse=True)
    near.sort(key=lambda r: (min(r["train"]["Trades"], rules["min_trades"]), score_of(r["train"], objective)),
              reverse=True)

    def unique(seq):  # keep one row per identical result
        seen, out = set(), []
        for r in seq:
            k = (r["cand"]["strategy"], r["train"]["Trades"], r["train"]["Net PnL"])
            if k not in seen:
                seen.add(k)
                out.append(r)
            if len(out) >= top_n:
                break
        return out

    return unique(good), unique(near)


def current_signal(df, cfg, window, daily=None):
    """Latest signal on CLOSED candles within `window` bars, with levels."""
    closed = closed_bars(df, cfg["tf"])
    if len(closed) < 5:
        return None
    l, s = build_signals(closed, cfg, daily)
    hits = np.flatnonzero((l | s)[-max(1, window):])
    if not len(hits):
        return None
    i = len(closed) - max(1, window) + int(hits[-1]) if len(closed) >= window else int(hits[-1])
    side = 1 if l[i] else -1
    x, r = risk_context(closed, cfg)
    ref = float(df.Open.iloc[i + 1]) if i + 1 < len(df) else float(closed.Close.iloc[i])
    ok, sl, tg = open_levels(cfg, r, x, i, side, ref, parse_spec(cfg["spec"])[0] == "diff")
    if not ok:
        return None
    return {"side": side, "label": side_label(cfg, side), "bars_ago": len(closed) - 1 - i,
            "time": fmt_time(closed.index[i]), "entry": ref, "sl": sl, "target": tg, "ltp": float(df.Close.iloc[-1])}


def closed_bars(df, tf):
    """Drop the still-forming candle."""
    if df.empty:
        return df
    now = pd.Timestamp.now(tz=IST)
    last = df.index[-1]
    if TF_MINUTES[tf] < 1440:
        forming = now < last + pd.Timedelta(minutes=TF_MINUTES[tf])
    elif tf == "1d":
        forming = last.date() == now.date()
    else:
        forming = now < last + pd.Timedelta(minutes=TF_MINUTES[tf])
    return df.iloc[:-1] if forming else df


# ───────────────────────── Notifications ─────────────────────────
def send_email(c, subject, body, log):
    try:
        m = EmailMessage()
        m["From"], m["To"], m["Subject"] = c["from"], c["to"], subject
        m.set_content(body)
        with smtplib.SMTP_SSL(c.get("host", "smtp.gmail.com"), 465, timeout=15) as s:
            s.login(c["from"], c["password"])
            s.send_message(m)
    except Exception as e:  # a mail failure must never stop trading
        log.append(f"Email failed: {e}")


def send_whatsapp(c, body, log):
    """Meta WhatsApp Cloud API. Free-form text is delivered only inside a 24h customer window."""
    try:
        r = requests.post(f"https://graph.facebook.com/v21.0/{c['phone_id']}/messages", timeout=15,
                          headers={"Authorization": f"Bearer {c['token']}"},
                          json={"messaging_product": "whatsapp", "to": c["to"], "type": "text",
                                "text": {"body": body}})
        if r.status_code >= 300:
            log.append(f"WhatsApp failed: {r.status_code} {r.text[:200]}")
    except Exception as e:
        log.append(f"WhatsApp failed: {e}")


def notify(cfg, event, trade_info, log):
    fields = {"event": event, **trade_info}

    def render(template):
        try:
            return template.format(**fields)
        except (KeyError, ValueError, IndexError):
            return template + "\n" + str(fields)

    mail, wa = cfg.get("email"), cfg.get("whatsapp")
    if mail:
        threading.Thread(target=send_email, args=(mail, render(mail["subject"]), render(mail["body"]), log),
                         daemon=True).start()
    if wa:
        threading.Thread(target=send_whatsapp, args=(wa, render(wa["body"]), log), daemon=True).start()


# ───────────────────────── Dhan orders ─────────────────────────
FINAL_STATES = ("TRADED", "REJECTED", "CANCELLED", "EXPIRED")


def order_status(creds, order_id):
    j = dhan_call("GET", f"/orders/{order_id}", creds)
    return j[0] if isinstance(j, list) else j


def place_order(creds, contract, side, qty, order_type, price=0.0, product="INTRADAY"):
    """Places and confirms an order. Returns (filled_qty, average_price). Raises DhanError if not filled.
    Never resends: an unknown outcome is reported so it can be checked in the Dhan app."""
    body = {"dhanClientId": creds[0], "correlationId": uuid.uuid4().hex[:25], "transactionType": side,
            "exchangeSegment": contract["segment"], "productType": product, "orderType": order_type,
            "validity": "DAY", "securityId": str(contract["security_id"]), "quantity": int(qty),
            "price": round(float(price), 2) if order_type == "LIMIT" else 0.0}
    try:
        res = dhan_call("POST", "/orders", creds, body, gap=0.11, key="dhan_o" + creds[0])
    except Exception as e:
        if not isinstance(e, DhanError) or "Network error" in str(e) or str(e).startswith("Dhan 5"):
            raise DhanError(f"Order status UNKNOWN ({e}). Check the Dhan order book before doing anything.") from e
        raise
    oid = res.get("orderId")
    if not oid:
        raise DhanError(f"Order not accepted: {res}")
    info = {}
    try:
        for _ in range(6):
            time.sleep(0.5)
            info = order_status(creds, oid)
            if info.get("orderStatus") in FINAL_STATES:
                break
        if info.get("orderStatus") not in FINAL_STATES:
            dhan_call("DELETE", f"/orders/{oid}", creds)
            time.sleep(0.5)
            info = order_status(creds, oid)
            if info.get("orderStatus") not in FINAL_STATES:
                raise DhanError("cancel not confirmed")
    except Exception as e:
        raise DhanError(f"Order {oid} status UNKNOWN: {e}. Check the Dhan order book.") from e
    filled = int(info.get("filledQty") or info.get("filled_qty") or 0)
    if info.get("orderStatus") == "TRADED" and not filled:
        filled = int(qty)
    if filled <= 0:
        raise DhanError(f"Order {oid} not filled ({info.get('orderStatus')}) "
                        f"{info.get('omsErrorDescription', '')}")
    return filled, float(info.get("averageTradedPrice") or price or 0)


# ───────────────────────── Live engine (state is per session) ─────────────────────────
def new_live(cfg, data):
    closed = closed_bars(data["df"], cfg["tf"])
    return {"cfg": cfg, "history": data["df"], "position": None, "last_bar": closed.index[-1],
            "armed": True, "prev_cond": (False, False), "log": [], "errors": [], "ltp": float(data["df"].Close.iloc[-1]),
            "tick_time": None, "data_time": data["df"].index[-1], "run_id": uuid.uuid4().hex, "snapshots": [], "legs": data["legs"],
            "running": True, "halted": ""}


def log(live, msg):
    live["log"].insert(0, f"{datetime.now(tz=pd.Timestamp.now(tz=IST).tzinfo):%H:%M:%S}  {msg}")
    del live["log"][200:]


def refresh_bars(live):
    cfg = live["cfg"]
    new = load_data(cfg["spec"], cfg["tf"], cfg["period"], cfg["source"], cfg["creds"], cfg["carry"],
                    live=True, recent_only=True)
    df = pd.concat([live["history"], new["df"]])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    live["history"] = df.tail(6000)
    if new["legs"]:
        live["legs"] = new["legs"]
    live["data_time"] = df.index[-1]
    live["ltp"] = float(df.Close.iloc[-1])
    if cfg["source"] == "dhan" and parse_spec(cfg["spec"])[0] == "single":
        u = dhan_underlying(parse_spec(cfg["spec"])[1])
        if u:
            live["ltp"] = dhan_ltp(cfg["creds"], u[1], u[0])
    return live["history"]


def data_is_stale(live):
    tf = live["cfg"]["tf"]
    allowed = pd.Timedelta(minutes=max(TF_MINUTES[tf] * 3, 20)) if TF_MINUTES[tf] < 1440 else pd.Timedelta(days=5)
    return pd.Timestamp.now(tz=IST) - live["data_time"] > allowed


def option_contract(cfg, side, spot):
    d = cfg["dhan"]
    sym = parse_spec(cfg["spec"])[1]
    opt = "CE" if side == 1 else "PE"
    strike = d.get("ce_strike" if side == 1 else "pe_strike") or \
        round(spot / strike_step(sym, spot)) * strike_step(sym, spot)
    c = find_option(sym, d["expiry"], strike, opt)
    if not c:
        raise DhanError(f"No contract for {sym} {d['expiry']} {strike:g} {opt}")
    return c


def entry_contract(cfg, side, spot):
    """(contract, transaction type, product) for a new position."""
    tt = cfg["trade_type"]
    sym = parse_spec(cfg["spec"])[1]
    if parse_spec(cfg["spec"])[0] != "single":
        raise DhanError("Ratio and difference tickers cannot be ordered. Use paper mode.")
    if "Options" in tt:
        return option_contract(cfg, side, spot), "BUY", "INTRADAY" if cfg["dhan"]["intraday"] else "MARGIN"
    if "Futures" in tt:
        q = derivative_rows(sym, "FUT")
        if q.empty:
            raise DhanError(f"No futures contract for {sym}")
        r = q.iloc[0]
        seg = "BSE_FNO" if r.SEM_EXM_EXCH_ID == "BSE" else "NSE_FNO"
        c = {"security_id": str(int(r.SEM_SMST_SECURITY_ID)), "symbol": r.SEM_TRADING_SYMBOL, "segment": seg}
        return c, "BUY" if side == 1 else "SELL", "INTRADAY" if cfg["dhan"]["intraday"] else "MARGIN"
    u = dhan_underlying(sym)
    if not u or u[2] != "EQUITY":
        raise DhanError(f"{sym} is not a tradable NSE/BSE share. Choose an options or futures trade type.")
    if tt == "Stocks Delivery" and side == -1:
        raise DhanError("Delivery cannot open a short position.")
    c = {"security_id": u[0], "symbol": sym, "segment": u[1]}
    return c, "BUY" if side == 1 else "SELL", "CNC" if tt == "Stocks Delivery" else "INTRADAY"


def limit_price(cfg, which, contract, txn):
    if cfg["dhan"][which] != "LIMIT":
        return 0.0
    ltp = dhan_ltp(cfg["creds"], contract["segment"], contract["security_id"])
    offset = cfg["dhan"].get("limit_offset", 0.0)
    return ltp + offset if txn == "BUY" else max(ltp - offset, 0.05)


def enter_position(live, side, ref_price, signal_bar):
    cfg = live["cfg"]
    hist = closed_bars(live["history"], cfg["tf"])
    x, r = risk_context(hist, cfg)
    i = int(hist.index.searchsorted(signal_bar)) if signal_bar is not None else len(hist) - 1
    i = min(i, len(hist) - 1)
    ok, sl, tg = open_levels(cfg, r, x, i, side, ref_price, parse_spec(cfg["spec"])[0] == "diff")
    if not ok:
        log(live, f"Signal skipped: '{cfg['sl_type']}' gave no valid stop (enable fallback SL to allow it).")
        return
    pos = {"side": side, "qty": cfg["qty"], "entry": ref_price, "sl0": sl, "sl": sl, "tg": tg, "best": ref_price,
           "hi": ref_price, "lo": ref_price, "time": pd.Timestamp.now(tz=IST), "order": None, "id": uuid.uuid4().hex,
           "manual_sl": False, "manual_tg": False}
    if cfg.get("dhan", {}).get("enabled"):
        try:
            contract, txn, product = entry_contract(cfg, side, ref_price)
            filled, avg = place_order(cfg["creds"], contract, txn, pos["qty"], cfg["dhan"]["entry_type"],
                                      limit_price(cfg, "entry_type", contract, txn), product)
        except Exception as e:
            live["errors"].append(str(e))
            log(live, f"ENTRY ORDER FAILED: {e}")
            if "UNKNOWN" in str(e):
                live["halted"] = str(e)
            return
        pos["qty"] = filled
        pos["order"] = {"contract": contract, "txn": txn, "product": product, "fill": avg}
    live["position"] = pos
    msg = f"ENTRY {side_label(cfg, side)} @ {ref_price:.2f}  SL {sl if sl is None else round(sl, 2)}  " \
          f"TG {tg if tg is None else round(tg, 2)}"
    log(live, msg)
    notify(cfg, "ENTRY", {"ticker": cfg["spec"], "side": side_label(cfg, side), "price": round(ref_price, 2),
                          "sl": sl, "target": tg, "time": fmt_time(pos["time"]), "qty": pos["qty"]}, live["errors"])


def wait_for_next_candle(live):
    """After any exit, only a candle that closes from now on may open the next trade."""
    live["armed"] = False
    live["last_bar"] = closed_bars(live["history"], live["cfg"]["tf"]).index[-1]


def exit_position(live, history, reason, price=None):
    """Close the open position and append it to history. Returns False if the broker did not fill."""
    pos, cfg = live["position"], live["cfg"]
    if pos is None:
        return True
    price = live["ltp"] if price is None else price
    broker_note, premium = "", None
    if pos["order"]:
        o = pos["order"]
        txn = "SELL" if o["txn"] == "BUY" else "BUY"
        try:
            filled, avg = place_order(cfg["creds"], o["contract"], txn, pos["qty"], cfg["dhan"]["exit_type"],
                                      limit_price(cfg, "exit_type", o["contract"], txn), o["product"])
        except Exception as e:
            live["errors"].append(str(e))
            log(live, f"EXIT ORDER FAILED, position still open: {e}")
            pos["exit_fails"] = pos.get("exit_fails", 0) + 1
            if "UNKNOWN" in str(e) or pos["exit_fails"] >= 3:
                live["halted"] = f"Exit not completed, position may still be OPEN. {e}"
            return False
        done_qty, done_value = pos.get("done", (0, 0.0))
        done_qty, done_value = done_qty + filled, done_value + filled * avg
        if filled < pos["qty"]:
            pos["qty"] -= filled
            pos["done"] = (done_qty, done_value)
            live["errors"].append(f"Partial exit: {pos['qty']} still open.")
            return False
        pos["qty"], avg = done_qty, done_value / done_qty
        premium = (o["fill"], avg, 1 if o["txn"] == "BUY" else -1)
        broker_note = f"{o['contract']['symbol']} {o['fill']:.2f} -> {avg:.2f}"
    t = make_trade(cfg, pos["side"], pos["qty"], pos["time"], pd.Timestamp.now(tz=IST), pos["entry"], price,
                   pos["sl0"], pos["sl"], pos["tg"], pos["hi"], pos["lo"], reason)
    if premium:  # real fills beat the delta model
        gross = (premium[1] - premium[0]) * premium[2] * pos["qty"]
        cost = t["Charges"]
        if cfg["costs"]:
            buy, sell = (premium[0], premium[1]) if premium[2] == 1 else (premium[1], premium[0])
            cost = charges(cfg["trade_type"], buy, sell, pos["qty"], cfg["exchange"], cfg["brokerage"])
        t.update({"Gross PnL": round(gross, 2), "Charges": round(cost, 2), "PnL": round(gross - cost, 2)})
    t.update({"Ticker": cfg["spec"], "Timeframe": cfg["tf"], "Strategy": cfg["strategy"],
              "Mode": "DHAN" if pos["order"] else "PAPER", "Broker": broker_note})
    st.session_state.history.append(t)
    live["position"] = None
    wait_for_next_candle(live)
    log(live, f"EXIT {reason} @ {price:.2f}  PnL {t['PnL']:.2f}")
    notify(cfg, "EXIT", {"ticker": cfg["spec"], "side": t["Side"], "price": round(price, 2), "sl": t["Final SL"],
                         "target": t["Target price"], "time": t["Exit time (IST)"], "qty": t["Qty"],
                         "pnl": t["PnL"], "reason": reason}, live["errors"])
    return True


def manage_position(live, history):
    pos, cfg = live["position"], live["cfg"]
    ltp, side = live["ltp"], pos["side"]
    pos["hi"], pos["lo"] = max(pos["hi"], ltp), min(pos["lo"], ltp)
    pos["best"] = pos["hi"] if side == 1 else pos["lo"]
    if pos["sl"] is not None and (ltp - pos["sl"]) * side <= 0:
        exit_position(live, history, "Stop-loss (set by hand)" if pos.get("manual_sl")
                      else "Stop-loss" if pos["sl"] == pos["sl0"] else "Trailing stop")
        return
    display_only = cfg["tg_type"] == "Trailing target (display only)" and not pos.get("manual_tg")
    if pos["tg"] is not None and not display_only and (ltp - pos["tg"]) * side >= 0:
        exit_position(live, history, "Target")
        return
    sq = cfg.get("squareoff_min")
    now = pd.Timestamp.now(tz=IST)
    if sq and now.hour * 60 + now.minute >= sq:
        exit_position(live, history, "Intraday square-off")
        return
    closed = closed_bars(history, cfg["tf"])
    x, r = risk_context(closed, cfg)
    j = len(closed) - 1
    # candle-based trails use only candles that closed after entry
    candle_ok = closed.index[j] >= pos["time"] - pd.Timedelta(minutes=TF_MINUTES[cfg["tf"]])
    point_based = cfg["sl_type"] in ("Trailing SL (points)", "Stepwise trail (n, k, l)",
                                     "Activate trail after X points", "Step lock (every S points)")
    if pos.get("manual_sl"):
        pass  # a stop placed by hand stays where it was put
    elif point_based:
        pos["sl"] = trail_stop(cfg["sl_type"], r, None, j, side, pos["entry"], pos["best"], pos["sl"])
    elif candle_ok:
        pos["sl"] = trail_stop(cfg["sl_type"], r, x, j, side, pos["entry"], pos["best"], pos["sl"])
    if pos.get("manual_tg"):
        pass
    elif cfg["tg_type"].startswith("Trailing") and not display_only and candle_ok:
        v = target_level(cfg, r, x, j, side, pos["entry"], pos["sl"])
        if not np.isnan(v) and (v - ltp) * side > 0:
            pos["tg"] = float(v)
    elif display_only and pos["tg"] is not None:
        v = pos["best"] + side * r["tg_points"]
        pos["tg"] = max(pos["tg"], v) if side == 1 else min(pos["tg"], v)
    if "Reverse EMA crossover" in (cfg["sl_type"], cfg["tg_type"]) and candle_ok:
        if x["rev_long" if side == 1 else "rev_short"][j]:
            exit_position(live, history, "Reverse EMA crossover")
            return
    if "Strategy signal exit" in (cfg["sl_type"], cfg["tg_type"]) and candle_ok:
        l, s = build_signals(closed, cfg, live.get("daily"))
        if (s if side == 1 else l)[j]:
            exit_position(live, history, "Opposite strategy signal")


def condition_now(live):
    """For immediate strategies: (long_condition, short_condition) from the latest price."""
    cfg, p, ltp = live["cfg"], live["cfg"]["params"], live["ltp"]
    name = cfg["strategy"]
    long = short = False
    if name == "Simple Buy":
        long = True
    elif name == "Simple Sell":
        short = True
    else:
        if name == "Price Threshold":
            above, below = ltp > p["above_price"], ltp < p["below_price"]
        else:
            df = live["history"]
            prior = df.Close[df.index.normalize() < df.index[-1].normalize()]
            if prior.empty:
                return False, False
            change = (ltp / prior.iloc[-1] - 1) * 100
            above, below = change > p["above_pct"], change < -p["below_pct"]
        for hit, action in ((above, p["above_action"]), (below, p["below_action"])):
            if hit and action == "Buy":
                long = True
            elif hit and action == "Sell":
                short = True
    if cfg.get("flip"):
        long, short = short, long
    if cfg.get("direction") == "Long only":
        short = False
    elif cfg.get("direction") == "Short only":
        long = False
    return long, short


def look_for_entry(live, history):
    cfg = live["cfg"]
    now = pd.Timestamp.now(tz=IST)
    sq = cfg.get("squareoff_min")
    if sq and now.hour * 60 + now.minute >= sq:
        return
    if data_is_stale(live):
        return
    closed = closed_bars(history, cfg["tf"])
    bar = closed.index[-1]
    new_candle = bar > live["last_bar"]
    if cfg["strategy"] in IMMEDIATE:
        long, short = condition_now(live)
        simple = cfg["strategy"].startswith("Simple")
        prev = live["prev_cond"]
        live["prev_cond"] = (long, short)
        if simple:
            fire_l, fire_s = long and live["armed"], short and live["armed"]
            if new_candle:
                live["armed"], live["last_bar"] = True, bar
        else:  # threshold: act when the price newly crosses
            fire_l, fire_s = long and not prev[0], short and not prev[1]
        if fire_l or fire_s:
            side = 1 if fire_l else -1
            if cfg["filters"]:
                probe = {**cfg, "strategy": "Simple Buy" if side == 1 else "Simple Sell", "flip": False,
                         "direction": "Both"}
                l, s = build_signals(closed, probe, live.get("daily"))
                if not (l if side == 1 else s)[-1]:
                    return
            live["armed"] = False
            enter_position(live, side, live["ltp"], None)
        return
    if not new_candle:
        return
    live["last_bar"] = bar
    l, s = build_signals(closed, cfg, live.get("daily"))
    if l[-1] != s[-1]:
        enter_position(live, 1 if l[-1] else -1, live["ltp"], bar)  # first price of candle N+1


# ── straddle and zero hero ──
def straddle_premiums(live, pos=None):
    """(ce, pe, contracts). Dhan premiums when enabled, else Black-Scholes model."""
    cfg = live["cfg"]
    sc = cfg["straddle"]
    spot = live["ltp"]
    real = cfg.get("dhan", {}).get("enabled") or (cfg["source"] == "dhan" and cfg["creds"][1]
                                                   and parse_spec(cfg["spec"])[1] in INDEX_META)
    if pos:
        kc, kp, born, contracts = pos["kc"], pos["kp"], pos["time"], pos["contracts"]
    else:
        step = sc["step"]
        kc, kp = straddle_strikes(spot, step, sc["width"])
        born, contracts = pd.Timestamp.now(tz=IST), None
        if real and parse_spec(cfg["spec"])[0] == "single":
            sym = parse_spec(cfg["spec"])[1]
            expiry = cfg["dhan"]["expiry"]
            ce, pe = find_option(sym, expiry, kc, "CE"), find_option(sym, expiry, kp, "PE")
            contracts = {"CE": ce, "PE": pe} if ce and pe else None
    if contracts:
        px = [dhan_ltp(cfg["creds"], contracts[k]["segment"], contracts[k]["security_id"]) for k in ("CE", "PE")]
        return px[0], px[1], contracts, kc, kp
    left = sc["dte"] - (pd.Timestamp.now(tz=IST) - born).total_seconds() / 86400
    vol = sc["vol"] / 100
    return bs_price(spot, kc, left, vol, True), bs_price(spot, kp, left, vol, False), None, kc, kp


def straddle_order(live, contracts, name, side, qty):
    cfg = live["cfg"]
    product = "INTRADAY" if cfg["dhan"]["intraday"] else "MARGIN"
    which = "entry_type" if side == "BUY" else "exit_type"
    return place_order(cfg["creds"], contracts[name], side, qty, cfg["dhan"][which],
                       limit_price(cfg, which, contracts[name], side), product)


def enter_straddle(live):
    cfg = live["cfg"]
    ce, pe, contracts, kc, kp = straddle_premiums(live)
    qty, fills = cfg["qty"], {"CE": ce, "PE": pe}
    ordered = bool(cfg["dhan"]["enabled"])
    if ordered:
        if not contracts:
            live["halted"] = "Option contracts not found for this ticker/expiry/strike."
            return
        done = []
        try:
            for name in ("CE", "PE"):
                filled, avg = straddle_order(live, contracts, name, "BUY", qty)
                done.append((name, filled))
                fills[name] = avg or fills[name]
                if filled != qty:
                    raise DhanError(f"{name} partially filled ({filled}/{qty})")
        except Exception as e:
            live["errors"].append(str(e))
            live["halted"] = f"Straddle entry incomplete: {e}. Filled legs: {done}. Check and close them in Dhan."
            return
    basket = Basket(fills["CE"], fills["PE"], qty, cfg["straddle"])
    live["position"] = {"basket": basket, "kc": kc, "kp": kp, "contracts": contracts, "ordered": ordered,
                        "time": pd.Timestamp.now(tz=IST), "entry": basket.entry_premium, "ce": fills["CE"],
                        "pe": fills["PE"], "hi": basket.entry_premium, "lo": basket.entry_premium}
    log(live, f"ENTRY {kc:g}CE {fills['CE']:.2f} + {kp:g}PE {fills['PE']:.2f} x {qty}")
    notify(cfg, "ENTRY", {"ticker": cfg["spec"], "side": "STRADDLE", "price": round(basket.entry_premium, 2),
                          "sl": cfg["risk"]["sl_points"], "target": cfg["risk"]["tg_points"],
                          "time": fmt_time(live["position"]["time"]), "qty": qty}, live["errors"])


def exit_straddle(live, reason):
    pos, cfg = live["position"], live["cfg"]
    ce, pe, _, _, _ = straddle_premiums(live, pos)
    px = {"CE": ce, "PE": pe}
    basket = pos["basket"]
    if pos["ordered"]:
        for name in ("CE", "PE"):
            leg = basket.legs[name]
            if leg.get("closed"):
                px[name] = leg["closed"]
                continue
            try:
                filled, avg = straddle_order(live, pos["contracts"], name, "SELL", leg["qty"])
                if filled != leg["qty"]:
                    raise DhanError(f"{name} partial exit {filled}/{leg['qty']}")
                leg["closed"] = px[name] = avg or px[name]
            except Exception as e:
                live["errors"].append(str(e))
                live["halted"] = f"Straddle exit incomplete: {e}. Check the Dhan position book."
                return False
    gross = basket.pnl(px["CE"], px["PE"])
    cost = 0.0
    if cfg["costs"] and cfg["indian"]:
        for name in ("CE", "PE"):
            leg = basket.legs[name]
            cost += charges("Index Options", leg["cost"] / leg["qty"], px[name], leg["qty"], cfg["exchange"],
                            cfg["brokerage"])
    total = px["CE"] + px["PE"]
    t = make_trade(cfg, 1, cfg["qty"], pos["time"], pd.Timestamp.now(tz=IST), pos["entry"], total, None, None, None,
                   pos["hi"], pos["lo"], reason)
    t.update({"Side": f"BUY {pos['kc']:g}CE + {pos['kp']:g}PE", "Qty": basket.total_qty(),
              "Gross PnL": round(gross, 2), "Charges": round(cost, 2), "PnL": round(gross - cost, 2),
              "Ticker": cfg["spec"], "Timeframe": cfg["tf"], "Strategy": cfg["strategy"],
              "Mode": "DHAN" if pos["ordered"] else ("PAPER" if pos["contracts"] else "PAPER (model premium)"),
              "Broker": ""})
    st.session_state.history.append(t)
    live["position"] = None
    wait_for_next_candle(live)
    log(live, f"EXIT straddle {reason}  PnL {t['PnL']:.2f}")
    notify(cfg, "EXIT", {"ticker": cfg["spec"], "side": "STRADDLE", "price": round(total, 2), "sl": "", "target": "",
                         "time": t["Exit time (IST)"], "qty": t["Qty"], "pnl": t["PnL"], "reason": reason},
           live["errors"])
    return True


def manage_straddle(live):
    pos, cfg = live["position"], live["cfg"]
    ce, pe, _, _, _ = straddle_premiums(live, pos)
    pos["ce"], pos["pe"] = ce, pe
    total = ce + pe
    pos["hi"], pos["lo"] = max(pos["hi"], total), min(pos["lo"], total)
    move = total - pos["entry"]
    if move <= -cfg["risk"]["sl_points"]:
        exit_straddle(live, "Premium stop-loss")
        return
    if move >= cfg["risk"]["tg_points"]:
        exit_straddle(live, "Premium target")
        return
    sq = cfg.get("squareoff_min")
    now = pd.Timestamp.now(tz=IST)
    if sq and now.hour * 60 + now.minute >= sq:
        exit_straddle(live, "Intraday square-off")
        return
    for name, q, px in pos["basket"].adds(ce, pe):
        if pos["ordered"]:
            try:
                q, avg = straddle_order(live, pos["contracts"], name, "BUY", q)
                px = avg or px
            except Exception as e:
                live["errors"].append(str(e))
                live["halted"] = f"Scale-in order problem: {e}. Check the Dhan position book."
                return
        pos["basket"].add(name, q, px)
        log(live, f"SCALE-IN {name} +{q} @ {px:.2f}")


def option_chain(creds, sym, expiry):
    if sym in INDEX_META:
        sid, seg = INDEX_META[sym][0], "IDX_I"
    else:
        u = dhan_underlying(sym)
        if not u:
            raise DhanError(f"No option chain for {sym}")
        sid, seg = int(u[0]), u[1]
    j = dhan_call("POST", "/optionchain", creds,
                  {"UnderlyingScrip": int(sid), "UnderlyingSeg": seg, "Expiry": str(expiry)},
                  gap=3.05, key="dhan_oc" + creds[0] + sym)
    return j.get("data", {})


ZERO_HERO_FACTORS = ["Premium rising", "IV rising", "OI falling (short covering)", "OI change N x",
                     "Volume N x (30s)", "Spot breaks resistance/support", "ATR expanding", "Momentum (price change)",
                     "Gamma blast (near expiry, ATM gamma)"]


def zero_hero_scan(live, expiry):
    """Poll the chain, keep about 2 minutes of snapshots, score CE and PE confluences."""
    cfg = live["cfg"]
    z = cfg["zero_hero"]
    sym = parse_spec(cfg["spec"])[1]
    chain = option_chain(cfg["creds"], sym, expiry)
    spot = float(chain.get("last_price") or live["ltp"])
    oc = {float(k): v for k, v in chain.get("oc", {}).items()}
    if not oc:
        return None
    now = time.time()
    live["snapshots"].append((now, spot, oc))
    live["snapshots"] = [s for s in live["snapshots"] if now - s[0] <= 150]
    step = strike_step(sym, spot)
    atm = min(oc, key=lambda k: abs(k - spot))
    closed = closed_bars(live["history"], cfg["tf"])
    a = atr(closed, 14)
    res, sup = closed.High.tail(20).max(), closed.Low.tail(20).min()

    def ago(seconds):
        old = [s for s in live["snapshots"] if now - s[0] >= seconds]
        return old[-1] if old else None

    out = {}
    for side, leg, strike in ((1, "ce", atm + z["otm"] * step), (-1, "pe", atm - z["otm"] * step)):
        cur = oc.get(strike, {}).get(leg)
        s30, s60, s90 = ago(30), ago(60), ago(90)
        if not cur or not s30 or not s60:
            out[side] = (strike, cur, {})
            continue
        p30, p60 = s30[2].get(strike, {}).get(leg, {}), s60[2].get(strike, {}).get(leg, {})
        vol_now = cur.get("volume", 0) - p30.get("volume", 0)
        vol_prev = None
        if s90:
            vol_prev = (p30.get("volume", 0) - s90[2].get(strike, {}).get(leg, {}).get("volume", 0)) / 2
        doi = cur.get("oi", 0) - p60.get("oi", 0)
        base_doi = abs(cur.get("oi", 0) - cur.get("previous_oi", 0)) / 375  # average per minute today
        price, old_price = cur.get("last_price", 0), p60.get("last_price", 0)
        checks = {
            "Premium rising": price > p30.get("last_price", price),
            "IV rising": cur.get("implied_volatility", 0) > p60.get("implied_volatility", 0),
            "OI falling (short covering)": doi < 0,
            "OI change N x": base_doi > 0 and abs(doi) >= z["oi_nx"] * base_doi,
            "Volume N x (30s)": bool(vol_prev and vol_now >= z["vol_nx"] * vol_prev),
            "Spot breaks resistance/support": spot > res if side == 1 else spot < sup,
            "ATR expanding": bool(a.iloc[-1] > a.tail(20).mean()),
            "Momentum (price change)": old_price > 0 and (price / old_price - 1) * 100 >= z["momentum_pct"],
            "Gamma blast (near expiry, ATM gamma)": (expiry - date.today()).days <= 1
            and abs(strike - spot) <= 2 * step and cur.get("greeks", {}).get("gamma", 0) > 0 and price > old_price,
        }
        out[side] = (strike, cur, {k: v for k, v in checks.items() if k in z["factors"]})
    return out


def tick(live):
    """One polling cycle. Every provider call is rate limited."""
    cfg = live["cfg"]
    history = refresh_bars(live)
    live["tick_time"] = pd.Timestamp.now(tz=IST)
    if live["halted"]:
        return
    if cfg["strategy"] == STRADDLE:
        if live["position"]:
            manage_straddle(live)
        elif not data_is_stale(live):
            bar = closed_bars(history, cfg["tf"]).index[-1]
            sq = cfg.get("squareoff_min")
            now = pd.Timestamp.now(tz=IST)
            if (live["armed"] or bar > live["last_bar"]) and not (sq and now.hour * 60 + now.minute >= sq):
                live["armed"], live["last_bar"] = False, bar
                enter_straddle(live)
        return
    if live["position"]:
        manage_position(live, history)
        return
    if cfg["strategy"] == ZERO_HERO:
        scan = zero_hero_scan(live, cfg["dhan"]["expiry"])
        live["zero"] = scan
        if not scan or data_is_stale(live):
            return
        for side, (strike, cur, checks) in scan.items():
            if sum(checks.values()) >= cfg["zero_hero"]["min_conf"]:
                cfg["dhan"]["ce_strike" if side == 1 else "pe_strike"] = strike
                enter_position(live, side, live["ltp"], None)
                return
        return
    look_for_entry(live, history)


# ───────────────────────── UI helpers ─────────────────────────
OWN_OPTIONS = ["Custom ticker", "Ratio (preset)", "Custom ratio", "Difference (preset)", "Custom difference"]


def init(key, value):
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def select(label, options, key, default=None, where=st, **kw):
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]
    return where.selectbox(label, options, key=key, **kw)


def number(label, key, default, where=st, **kw):
    cast = int if isinstance(default, int) else float
    init(key, cast(default))
    st.session_state[key] = cast(st.session_state[key])
    return where.number_input(label, key=key, step=cast(1) if cast is int else None, **kw)


def check(label, key, default=False, where=st, **kw):
    init(key, default)
    return where.checkbox(label, key=key, **kw)


def text(label, key, default="", where=st, **kw):
    init(key, default)
    return where.text_input(label, key=key, **kw)


def ticker_picker(prefix, where=st, label="Ticker", same_as=None):
    """The one ticker dropdown used everywhere. Returns a spec string."""
    options = list(PRESETS) + OWN_OPTIONS
    if same_as:
        options = ["Same as sidebar"] + options
    choice = select(label, options, f"{prefix}_choice", "Same as sidebar" if same_as else "Nifty 50", where)
    if choice == "Same as sidebar":
        return same_as
    if choice == "Custom ticker":
        return spec_text(text("Yahoo symbol (e.g. KAYNES.NS)", f"{prefix}_custom", "KAYNES.NS", where))
    if choice == "Ratio (preset)":
        return select("Ratio", RATIO_PRESETS, f"{prefix}_ratio", where=where)
    if choice == "Difference (preset)":
        return select("Difference", DIFF_PRESETS, f"{prefix}_diff", where=where)
    if choice in ("Custom ratio", "Custom difference"):
        a = text("Ticker 1", f"{prefix}_t1", "usbonds" if choice == "Custom ratio" else "^NSEBANK", where)
        b = text("Ticker 2", f"{prefix}_t2", "^NSEI", where)
        if not a.strip() or not b.strip():
            return ""
        x, y = resolve_symbol(a), resolve_symbol(b)
        return f"{x}/{y}" if choice == "Custom ratio" else f"{x} - {y}"
    return PRESETS[choice]


def set_picker(prefix, spec):
    kind, a, b = parse_spec(spec)
    s = st.session_state
    if kind == "single":
        name = next((n for n, v in PRESETS.items() if v == a), None)
        s[f"{prefix}_choice"] = name or "Custom ticker"
        if not name:
            s[f"{prefix}_custom"] = a
    else:
        s[f"{prefix}_choice"] = "Custom ratio" if kind == "ratio" else "Custom difference"
        s[f"{prefix}_t1"], s[f"{prefix}_t2"] = a, b


def default_trade_type(sym, current=None):
    if sym in INDEX_META:
        return current if current and ("Options" in current or "Futures" in current) and "Stock" not in current \
            else "Index Options"
    return current if current and current.startswith("Stock") else "Stocks Intraday"


def default_qty(sym, trade_type):
    if sym in INDEX_META and ("Options" in trade_type or "Futures" in trade_type):
        return INDEX_META[sym][3]
    return 1


def apply_config(cfg):
    """on_click callback: push a full configuration into the sidebar widgets."""
    s = st.session_state
    spec = cfg["spec"]
    set_picker("s", spec)
    sym = parse_spec(spec)[1]
    s["s_tf"] = cfg["tf"]
    s[f"s_period_{cfg['tf']}"] = cfg["period"]
    s["s_strategy"] = cfg["strategy"]
    for k, v in cfg.get("params", {}).items():
        base = STRATEGIES.get(cfg["strategy"], (None, {}))[1].get(k, v)
        s[f"p__{cfg['strategy']}__{k}"] = type(base)(v)
    s["s_sl"], s["s_tg"] = cfg["sl_type"], cfg["tg_type"]
    for k, v in cfg.get("risk", {}).items():
        s[f"r_{k}"] = type(RISK_DEFAULTS[k])(v)
    for name in FILTERS:
        s[f"f_{name}"] = name in cfg.get("filters", {})
        for k, v in cfg.get("filters", {}).get(name, {}).items():
            s[f"fp__{name}__{k}"] = type(FILTERS[name][k])(v)
    s["s_flip"] = bool(cfg.get("flip", False))
    s["s_direction"] = cfg.get("direction", "Both")
    if cfg.get("trade_type"):
        s[f"tt_{sym in INDEX_META}"] = cfg["trade_type"]
    s["applied_note"] = f"Applied to sidebar: {spec} · {cfg['tf']} · {cfg['strategy']}"


def param_inputs(strategy, where):
    params = {}
    cols = where.columns(2)
    for n, (k, default) in enumerate(STRATEGIES[strategy][1].items()):
        key = f"p__{strategy}__{k}"
        label = k.replace("_", " ")
        col = cols[n % 2]
        if k.endswith("_action"):
            params[k] = select(label, ACTIONS, key, default, col)
        else:
            extra = {"min_value": 1} if isinstance(default, int) else {}
            params[k] = number(label, key, default, col, **extra)
    return params


def risk_inputs(sl_type, tg_type, where):
    r = dict(RISK_DEFAULTS)

    def num(k, label):
        extra = {"min_value": 1} if isinstance(RISK_DEFAULTS[k], int) else {}
        r[k] = number(label, f"r_{k}", RISK_DEFAULTS[k], where, **extra)

    def need(kind, prefix):
        if kind in ("Custom points", "Trailing SL (points)", "Trailing target (display only)",
                    "Step lock (every S points)", "Activate trail after X points"):
            num(f"{prefix}_points", "Stop points" if prefix == "sl" else "Target points")
        if kind == "Fixed percentage":
            num(f"{prefix}_pct", "Stop %" if prefix == "sl" else "Target %")
        if "ATR" in kind and "Chandelier" not in kind:
            num(f"{prefix}_atr", "Stop ATR multiple" if prefix == "sl" else "Target ATR multiple")

    need(sl_type, "sl")
    need(tg_type, "tg")
    if "Risk reward" in (sl_type, tg_type):
        num("rr", "Reward per 1 risk (1 : N)")
        if sl_type == "Risk reward" and tg_type == "Custom points":
            pass
    if "ATR" in sl_type + tg_type:
        num("atr_len", "ATR length")
    if "swing" in (sl_type + tg_type).lower() or "Fibonacci" in tg_type:
        num("swing", "Swing strength (bars each side)")
    if sl_type == "Stepwise trail (n, k, l)":
        num("n", "n: initial stop distance")
        num("k", "k: move that triggers first trail")
        num("l", "l: locked points above entry")
    if sl_type == "Activate trail after X points":
        num("activate", "X: activate after points in favour")
        r["act_mode"] = select("Then", ["Trail", "Lock at entry +"], "r_act_mode", "Trail", where)
        num("act_value", "Trail distance / locked points")
    if sl_type == "Step lock (every S points)":
        num("step", "S: every points in favour")
        num("step_sl", "Stop distance below each step")
    if sl_type == "Smart: Swing + ATR buffer":
        num("buffer", "ATR buffer beyond swing")
    if "Reverse EMA crossover" in (sl_type, tg_type) or sl_type == "Smart: EMA trail":
        num("rev_fast", "Exit EMA fast")
        num("rev_slow", "Exit EMA slow / trail EMA")
    r["fallback_sl"] = check("Fallback SL points", "r_fallback_sl", where=where,
                             help="Used only when the chosen stop cannot be calculated, or as a hard stop for "
                                  "signal-based exits.")
    if r["fallback_sl"]:
        num("fallback_sl_pts", "Fallback SL points ")
    r["fallback_tg"] = check("Fallback target points", "r_fallback_tg", where=where)
    if r["fallback_tg"]:
        num("fallback_tg_pts", "Fallback target points ")
    return r


@st.cache_data(ttl=60, show_spinner=False)
def last_price(symbol):
    d = yf_history(symbol, period="5d", interval="1d")
    return float(d.Close.iloc[-1]) if len(d) else 0.0


def sidebar():
    s = st.sidebar
    s.title("AlgoDesk")
    use_dhan_data = check("Use Dhan as data source", "s_dhan_data", where=s,
                          help="Off = Yahoo Finance (0.3 s between requests).")
    spec = ticker_picker("s", s) or "^NSEI"
    kind, sym, sym2 = parse_spec(spec)
    carry = False
    if kind != "single":
        carry = check("Carry forward leg 2 when its market is closed", "s_carry", where=s)
        s.caption(f"{spec_text(spec)}")
    c1, c2 = s.columns(2)
    tf = select("Timeframe", list(TF_PERIODS), "s_tf", "1m", c1)
    periods, default_period = TF_PERIODS[tf]
    period = select("Period", periods, f"s_period_{tf}", default_period, c2)

    strategy = select("Strategy", list(STRATEGIES) + [HYBRID, STRADDLE, ZERO_HERO], "s_strategy",
                      "EMA Crossover", s)
    params, straddle, zero = {}, None, None
    with s.expander("Strategy parameters", expanded=True):
        if strategy == HYBRID:
            init("s_hybrid", ["EMA Crossover", "RSI 60/40"])
            members = st.multiselect("All of these must agree", [n for n in STRATEGIES if n not in IMMEDIATE],
                                     key="s_hybrid")
            window = number("Agree within N candles", "s_hybrid_window", 3, min_value=1)
            member_params = {}
            for m in members:
                if STRATEGIES[m][1]:
                    st.caption(m)
                    member_params[m] = param_inputs(m, st)
            params = {"members": members, "window": window, "member_params": member_params}
        elif strategy == STRADDLE:
            straddle = {
                "width": number("Strike offset in steps (0 = straddle)", "st_width", 0, min_value=0),
                "step": number("Strike step", "st_step_" + sym,
                               float(INDEX_META[sym][4]) if sym in INDEX_META else 50.0),
                "vol": number("Model volatility % (used without Dhan)", "st_vol", 14.0),
                "dte": number("Model days to expiry", "st_dte", 7.0),
                "on": check("Scale in", "st_on"),
            }
            if straddle["on"]:
                straddle["mode"] = select("Add to a leg when it moves", ["In favour", "Against"], "st_mode")
                straddle["k"] = number("Every k premium points", "st_k", 5.0)
                straddle["mult"] = number("Add quantity as multiple of initial", "st_mult", 1.0)
                straddle["m"] = number("Maximum steps per leg", "st_m", 10, min_value=1)
            st.caption("Stop and target below apply to combined CE+PE premium points.")
        elif strategy == ZERO_HERO:
            zero = {
                "factors": st.multiselect("Confluences to check", ZERO_HERO_FACTORS,
                                          default=ZERO_HERO_FACTORS, key="zh_factors"),
                "min_conf": number("Minimum confluences required", "zh_min", 6, min_value=1),
                "otm": number("Strikes out of the money", "zh_otm", 2, min_value=0),
                "vol_nx": number("Volume N x", "zh_vnx", 2.0),
                "oi_nx": number("OI change N x", "zh_onx", 2.0),
                "momentum_pct": number("Premium momentum % per minute", "zh_mom", 5.0),
            }
            st.caption("Live only, needs Dhan data API. Set stop/target as percentages of spot or points.")
        elif STRATEGIES[strategy][1]:
            params = param_inputs(strategy, st)
        else:
            st.caption("No parameters.")

    with s.expander("Stop-loss and target", expanded=True):
        sl_type = select("Stop-loss", SL_TYPES, "s_sl", "Custom points")
        tg_type = select("Target", TARGET_TYPES, "s_tg", "Custom points")
        risk = risk_inputs(sl_type, tg_type, st)

    filters = {}
    with s.expander("Entry filters"):
        for name, defaults in FILTERS.items():
            if not check(name, f"f_{name}"):
                continue
            p = {}
            cols = st.columns(2)
            for n, (k, default) in enumerate(defaults.items()):
                key, col = f"fp__{name}__{k}", cols[n % 2]
                if k in FILTER_CHOICES:
                    p[k] = select(k, FILTER_CHOICES[k], key, default, col)
                else:
                    extra = {"min_value": 1} if isinstance(default, int) else {}
                    p[k] = number(f"{k} ", key, default, col, **extra)
            filters[name] = p

    with s.expander("Direction and session"):
        direction = select("Direction", ["Both", "Long only", "Short only"], "s_direction", "Both")
        flip = check("Flip trades (long signal trades short)", "s_flip")
        squareoff_min = None
        if check("Intraday square-off time", "s_sq_on"):
            init("s_sq_time", datetime(2000, 1, 1, 15, 15).time())
            t = st.time_input("Square off at (IST)", key="s_sq_time")
            squareoff_min = t.hour * 60 + t.minute

    indian = is_indian(spec)
    tt_key = f"tt_{sym in INDEX_META}"
    trade_type = select("Trade type", TRADE_TYPES, tt_key, default_trade_type(sym), s)
    qty = number("Quantity", f"qty_{sym}_{trade_type}", default_qty(sym, trade_type), s, min_value=1,
                 help="Lot sizes change from time to time; edit as needed.")
    delta, premium = 0.5, 150.0
    if "Options" in trade_type and strategy != STRADDLE:
        with s.expander("Option PnL estimate"):
            delta = number("Assumed delta", "s_delta", 0.5)
            premium = number("Assumed premium (for charges)", "s_premium", 150.0)
            st.caption("Backtest option PnL = underlying points x delta. Time decay is not modelled.")
    costs = check("Include SEBI/exchange charges in PnL", "s_costs", where=s)
    brokerage = number("Brokerage cap per order (Rs)", "s_brk", 20.0, s) if costs else 20.0
    if costs and not indian:
        s.caption("Indian charges are not applied to non-NSE/BSE instruments.")

    dhan_on = check("Enable Dhan orders", "s_dhan_orders", where=s)
    creds = ("", "")
    dhan = {"enabled": dhan_on, "intraday": True, "entry_type": "MARKET", "exit_type": "MARKET",
            "expiry": None, "ce_strike": None, "pe_strike": None, "limit_offset": 0.0}
    if dhan_on or use_dhan_data:
        with s.expander("Dhan credentials", expanded=True):
            cid = text("Client id", "s_cid")
            token = text("Access token", "s_token", type="password")
            creds = (cid.strip(), token.strip())
    needs_expiry = strategy in (STRADDLE, ZERO_HERO)
    if dhan_on or needs_expiry and use_dhan_data:
        with s.expander("Dhan order setup", expanded=True):
            try:
                dhan_setup(dhan, spec, trade_type, strategy, creds)
            except Exception as e:  # instrument list or quote unavailable
                st.error(f"Could not resolve instruments: {e}")
            if dhan_on:
                st.warning("Real orders. Stops are watched by this app, not held at the broker: if this page "
                           "closes, your position stays open. API orders need a whitelisted static IP.")

    email = whatsapp = None
    if check("Email notifications", "s_mail_on", where=s):
        with s.expander("Email", expanded=True):
            email = {"from": text("From (Gmail)", "m_from"), "to": text("To", "m_to"),
                     "password": text("App passcode", "m_pw", type="password"),
                     "subject": text("Subject", "m_sub", "{event} {side} {ticker}")}
            init("m_body", "{event} {side} {ticker} @ {price}\nQty {qty}\nSL {sl}  Target {target}\n{time}")
            email["body"] = st.text_area("Body", key="m_body")
    if check("WhatsApp notifications", "s_wa_on", where=s):
        with s.expander("WhatsApp (Meta Cloud API)", expanded=True):
            whatsapp = {"token": text("API token", "w_token", type="password"),
                        "phone_id": text("Phone number id", "w_pid"), "to": text("To (e.g. 9198...)", "w_to")}
            init("w_body", "{event} {side} {ticker} @ {price} SL {sl} TG {target}")
            whatsapp["body"] = st.text_area("Message", key="w_body")

    return {"spec": spec_text(spec), "tf": tf, "period": period, "strategy": strategy, "params": params,
            "sl_type": sl_type, "tg_type": tg_type, "risk": risk, "filters": filters, "flip": flip,
            "direction": direction, "qty": qty, "trade_type": trade_type, "costs": costs, "delta": delta,
            "premium": premium, "brokerage": brokerage, "indian": indian,
            "exchange": "BSE" if sym in ("^BSESN",) or sym.endswith(".BO") else "NSE",
            "source": "dhan" if use_dhan_data else "yahoo", "creds": creds, "carry": carry,
            "squareoff_min": squareoff_min, "dhan": dhan, "email": email, "whatsapp": whatsapp,
            "straddle": straddle, "zero_hero": zero}


def dhan_setup(dhan, spec, trade_type, strategy, creds):
    kind, sym, _ = parse_spec(spec)
    if kind != "single":
        st.info("Ratio and difference tickers cannot be ordered.")
        return
    dhan["intraday"] = check("Intraday product (off = carry forward)", "d_intraday", True)
    dhan["entry_type"] = select("Entry order", ["MARKET", "LIMIT"], "d_entry")
    dhan["exit_type"] = select("Square-off order", ["MARKET", "LIMIT"], "d_exit")
    if "LIMIT" in (dhan["entry_type"], dhan["exit_type"]):
        dhan["limit_offset"] = number("Limit offset from LTP (points)", "d_offset", 0.0)
    st.caption("Dhan converts API market orders into protected limit orders.")
    under = dhan_underlying(sym)
    if under:
        st.code(f"Underlying: {sym}\nSecurity id: {under[0]}  Segment: {under[1]}")
    if "Options" in trade_type or strategy in (STRADDLE, ZERO_HERO):
        rows = derivative_rows(sym, "OPT")
        if rows.empty:
            st.error(f"No options listed for {sym}.")
            return
        expiries = sorted(rows.SEM_EXPIRY_DATE.dt.date.unique())
        dhan["expiry"] = select("Expiry", expiries, "d_expiry_" + sym)
        strikes = sorted(rows[rows.SEM_EXPIRY_DATE.dt.date == dhan["expiry"]].SEM_STRIKE_PRICE.unique())
        spot = last_price(sym)
        atm = min(strikes, key=lambda k: abs(k - spot))
        for key, opt, label in (("ce_strike", "CE", "CE strike"), ("pe_strike", "PE", "PE strike")):
            pick = select(label, ["ATM (auto)"] + [float(x) for x in strikes], f"d_{key}_{sym}")
            dhan[key] = None if pick == "ATM (auto)" else pick
            c = find_option(sym, dhan["expiry"], dhan[key] or atm, opt)
            if c:
                st.code(f"{c['symbol']}\nSecurity id: {c['security_id']}  Lot: {c['lot']}  {c['segment']}")
    elif "Futures" in trade_type:
        rows = derivative_rows(sym, "FUT")
        if rows.empty:
            st.error(f"No futures listed for {sym}.")
        else:
            r = rows.iloc[0]
            st.code(f"{r.SEM_TRADING_SYMBOL}\nSecurity id: {int(r.SEM_SMST_SECURITY_ID)}  "
                    f"Lot: {int(r.SEM_LOT_UNITS)}")


# ── charts and exports ──
COLORS = ["#f59e0b", "#2563eb", "#9333ea", "#0d9488", "#db2777", "#64748b", "#84cc16", "#ea580c"]


def candle_chart(df, overlays=None, trades=None, hlines=None, segments=None, panes=None, bars=300,
                 height=560, title="", key="chart", draw=False):
    view = df.tail(int(bars))
    fmt = "%d %b %H:%M" if len(df) > 1 and df.index.to_series().diff().median() < pd.Timedelta(hours=20) \
        else "%d %b %Y"
    if len(view) and view.index[0].year != view.index[-1].year:
        fmt = "%d %b %y %H:%M" if "%H" in fmt else fmt
    x = view.index.strftime(fmt)
    panes = panes or {}
    rows = 1 + len(panes)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.66] + [0.34 / len(panes)] * len(panes) if panes else [1])
    fig.add_trace(go.Candlestick(x=x, open=view.Open, high=view.High, low=view.Low, close=view.Close, name="Price",
                                 increasing=dict(line=dict(color="#089981", width=1), fillcolor="#089981"),
                                 decreasing=dict(line=dict(color="#f23645", width=1), fillcolor="#f23645")), 1, 1)
    for n, (name, series) in enumerate((overlays or {}).items()):
        fig.add_trace(go.Scatter(x=x, y=series.reindex(view.index), name=name, mode="lines",
                                 line=dict(width=1.3, color=COLORS[n % len(COLORS)])), 1, 1)
    offset = len(df) - len(view)
    if trades:
        for flag, col, price, symbol, colr in (("Entry", "_entry_i", "Entry price", "triangle-up", "#1d4ed8"),
                                               ("Exit", "_exit_i", "Exit price", "x", "#111827")):
            pts = [(x[t[col] - offset], t[price], f"{flag} {t['Side']}<br>{t.get('Exit reason', '')}")
                   for t in trades if offset <= t[col] < len(df)]
            if pts:
                fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], text=[p[2] for p in pts],
                                         mode="markers", name=flag, marker=dict(symbol=symbol, size=10, color=colr)),
                              1, 1)
    for label, value, colr in (hlines or []):
        if value is not None and not np.isnan(value):
            fig.add_hline(y=value, line=dict(color=colr, width=1, dash="dash"), annotation_text=f"{label} {value:.2f}",
                          row=1, col=1)
    for seg in (segments or []):  # (name, [(bar index, price)...], colour)
        pts = [(x[i - offset], v) for i, v in seg[1] if offset <= i < len(df)]
        if len(pts) >= 2:
            fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines", name=seg[0],
                                     line=dict(color=seg[2], width=2)), 1, 1)
    for n, (pane, content) in enumerate(panes.items()):
        for m, (name, series) in enumerate(content.items()):
            data = series.reindex(view.index)
            if name in ("Volume", "Histogram", "Change in OI"):
                fig.add_trace(go.Bar(x=x, y=data, name=name, marker_color="#94a3b8"), n + 2, 1)
            else:
                fig.add_trace(go.Scatter(x=x, y=data, name=name, line=dict(width=1.2, color=COLORS[m % 8])), n + 2, 1)
        fig.update_yaxes(title_text=pane, row=n + 2, col=1)
    fig.update_xaxes(type="category", nticks=10, rangeslider_visible=False, showgrid=False)
    fig.update_yaxes(side="right", gridcolor="rgba(128,128,128,0.18)")
    fig.update_layout(height=height + 130 * len(panes), title=title, margin=dict(l=5, r=5, t=40 if title else 10, b=5),
                      legend=dict(orientation="h", y=1.02, x=0), uirevision=key, hovermode="x unified",
                      dragmode="drawline" if draw else "pan", newshape=dict(line=dict(color="#2563eb", width=2)))
    config = {"scrollZoom": True, "displaylogo": False}
    if draw:
        config["modeBarButtonsToAdd"] = ["drawline", "drawopenpath", "drawrect", "drawcircle", "eraseshape"]
        config["editable"] = True
    st.plotly_chart(fig, width="stretch", key=key, config=config)


def excel_bytes(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


def downloads(df, name, key):
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV", df.to_csv(index=False).encode(), f"{name}.csv", "text/csv", key=key + "csv")
    c2.download_button("Download Excel", excel_bytes(df), f"{name}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=key + "xlsx")


def metric_grid(items, per_row=5):
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, (label, value) in zip(cols, items[start:start + per_row]):
            col.metric(label, value)


def load_for(cfg, spec=None, tf=None, period=None):
    return load_data(spec or cfg["spec"], tf or cfg["tf"], period or cfg["period"], cfg["source"], cfg["creds"],
                     cfg["carry"])


def daily_for(cfg, spec=None):
    """Daily bars, only when a daily-SMA filter is on."""
    if not any(f.startswith("Daily SMA") for f in cfg["filters"]):
        return None
    return load_data(spec or cfg["spec"], "1d", "2y", cfg["source"], cfg["creds"], cfg["carry"])["df"]


def leg_charts(legs, key, bars=300, emas=(9, 21)):
    for sym, d in legs.items():
        candle_chart(d, {f"EMA {n}": ema(d.Close, n) for n in emas}, bars=bars, height=380, title=sym,
                     key=f"{key}_{sym}")


def cfg_for(base, spec, tf, period):
    """Adapt the sidebar settings to another ticker (quantity, trade type, exchange)."""
    kind, sym, _ = parse_spec(spec)
    same = spec_text(spec) == base["spec"]
    tt = base["trade_type"] if same else default_trade_type(sym, base["trade_type"])
    return {**base, "spec": spec_text(spec), "tf": tf, "period": period, "trade_type": tt,
            "qty": base["qty"] if same else default_qty(sym, tt), "indian": is_indian(spec),
            "exchange": "BSE" if sym == "^BSESN" or sym.endswith(".BO") else "NSE"}


def universe_picker(prefix, base):
    groups = st.multiselect("Ticker groups", list(GROUPS), key=f"{prefix}_groups")
    names = st.multiselect("Tickers", list(PRESETS), key=f"{prefix}_names")
    extra = st.text_area("Custom tickers, one per line (ratio: a/b, difference: a - b)", key=f"{prefix}_extra",
                         placeholder="KAYNES.NS\nusbonds/^NSEI\n^NSEBANK - ^NSEI")
    specs = [s for g in groups for s in GROUPS[g]] + [PRESETS[n] for n in names] + \
            [line for line in re.split(r"[\n,]+", extra) if line.strip()]
    if not specs:
        specs = [base["spec"]]
        st.caption(f"Nothing selected, so the sidebar ticker ({base['spec']}) is used.")
    return list(dict.fromkeys(spec_text(s) for s in specs))


# ───────────────────────── Tab: Backtest ─────────────────────────
def run_backtest(cfg):
    if cfg["strategy"] == ZERO_HERO:
        raise ValueError("Zero Hero needs live option-chain data, so it cannot be backtested.")
    data = load_for(cfg)
    df, start = data["df"], data["start"]
    if cfg["strategy"] == STRADDLE:
        trades, skipped = backtest_straddle(df, start, cfg)
    else:
        trades, skipped = backtest(df, start, cfg, daily=daily_for(cfg))
    return {"data": data, "trades": trades, "skipped": skipped, "cfg": cfg}


def tab_backtest(cfg):
    st.caption(f"{cfg['spec']} · {cfg['tf']} · {cfg['period']} · {cfg['strategy']} · SL: {cfg['sl_type']} · "
               f"Target: {cfg['tg_type']} · qty {cfg['qty']} · {cfg['source']}")
    if st.button("Run backtest", type="primary", key="bt_run"):
        try:
            with st.spinner("Fetching data and testing..."):
                st.session_state.bt = run_backtest(cfg)
        except Exception as e:
            st.session_state.pop("bt", None)
            st.error(str(e))
    res = st.session_state.get("bt")
    if not res:
        return
    used, data, trades = res["cfg"], res["data"], res["trades"]
    df, start = data["df"], data["start"]
    for w in data["warnings"]:
        st.warning(w)
    if used["spec"] != cfg["spec"] or used["tf"] != cfg["tf"] or used["strategy"] != cfg["strategy"]:
        st.info(f"Showing the last run ({used['spec']}, {used['tf']}, {used['strategy']}). Run again to update.")
    st.caption(f"Tested {fmt_time(df.index[start])} to {fmt_time(df.index[-1])} IST · {len(df) - start} candles "
               f"+ {start} warm-up candles")
    m = metrics(trades)
    hold = (df.Close.iloc[-1] - df.Close.iloc[start]) / abs(df.Close.iloc[start]) * 100
    metric_grid([("Total trades", m["Trades"]), ("Winning trades", m["Wins"]), ("Losing trades", m["Losses"]),
                 ("Accuracy", f"{m['Accuracy %']}%"), ("Net points", m["Net points"]),
                 ("Points won", m["Points won"]), ("Points lost", m["Points lost"]),
                 ("Sharpe (per trade)", m["Sharpe"]), ("Profit factor", m["Profit factor"]),
                 ("Risk reward", m["Risk reward"]), ("Max drawdown", m["Max drawdown"]),
                 ("Charges", m["Charges"]), ("PnL before charges", m["Gross PnL"]),
                 ("PnL after charges", m["Net PnL"]), ("Expectancy / trade", m["Expectancy"]),
                 ("Return (sum of trades)", f"{m['Return %']}%"), ("Buy and hold", f"{hold:.2f}%")])
    if res["skipped"]:
        st.warning(f"{res['skipped']} signals skipped because '{used['sl_type']}' gave no valid stop.")
    if not trades:
        st.info("No trades. Loosen filters, lengthen the period or change strategy.")
    else:
        table = pd.DataFrame(trades).drop(columns=["_entry_i", "_exit_i"])
        first = ["Signal time (IST)", "Entry time (IST)", "Exit time (IST)", "Side", "Qty", "Entry price",
                 "Exit price", "SL price", "Target price", "Candle open", "Candle high", "Candle low",
                 "Candle close", "Points", "PnL", "Exit reason", "Recommendation"]
        table = table[first + [c for c in table.columns if c not in first]]
        st.subheader("Trades")
        st.dataframe(table, hide_index=True, width="stretch")
        downloads(table, "backtest_trades", "bt_dl")
        with st.expander("Returns by day and month"):
            t = pd.DataFrame({"when": pd.to_datetime(table["Exit time (IST)"], format="%d-%b-%Y %H:%M:%S"),
                              "PnL": table["PnL"], "Return %": table["Return %"]})
            for label, fmt in (("Day", "%Y-%m-%d"), ("Month", "%Y-%m")):
                st.dataframe(t.groupby(t.when.dt.strftime(fmt).rename(label))[["PnL", "Return %"]].sum().reset_index(),
                             hide_index=True, width="stretch")
        equity = table["PnL"].cumsum()
        fig = go.Figure(go.Scatter(y=equity, x=list(range(1, len(equity) + 1)), fill="tozeroy", name="Equity"))
        fig.update_layout(height=250, title="Cumulative PnL by trade", margin=dict(l=5, r=5, t=40, b=5))
        st.plotly_chart(fig, width="stretch", key="bt_equity")
    st.subheader("Price chart")
    bars = st.slider("Candles shown", 50, max(60, min(len(df), 3000)), min(300, max(60, len(df))), key="bt_bars")
    fast, slow = used["params"].get("fast", 9), used["params"].get("slow", 21)
    candle_chart(df, {f"EMA {fast}": ema(df.Close, fast), f"EMA {slow}": ema(df.Close, slow)}, trades,
                 bars=bars, key="bt_chart")
    if data["legs"]:
        leg_charts(data["legs"], "bt_leg", bars, (fast, slow))


# ───────────────────────── Live chart (TradingView Lightweight Charts, draggable SL / target) ─────────────────────────
LC_URL = "https://cdn.jsdelivr.net/npm/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"
LC_HTML = """<div class="lc-root"><div class="lc-bar"><span class="lc-title"></span>
<button data-act="add_sl">+ Stop</button><button data-act="add_tg">+ Target</button>
<button data-act="remove_tg">Remove target</button><button data-act="auto">Resume auto trail</button>
<button data-act="latest">Latest candle</button></div><div class="lc-msg"></div>
<div class="lc-wrap"><div class="lc-chart"></div><div class="lc-over"></div></div></div>"""
LC_CSS = """
.lc-root{font-family:system-ui,sans-serif;font-size:12px;width:100%}
.lc-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:4px}
.lc-title{font-weight:600;margin-right:auto;color:#787b86}
.lc-bar button{border:1px solid #9ca3af;background:transparent;color:#787b86;border-radius:6px;padding:5px 10px;cursor:pointer}
.lc-msg{color:#d97706;min-height:15px}
.lc-wrap{position:relative;width:100%}
.lc-chart{width:100%;height:100%}
.lc-over{position:absolute;left:0;top:0;bottom:28px;overflow:hidden;pointer-events:none;z-index:5}
.lc-line{position:absolute;left:0;width:100%;height:28px;margin-top:-14px;pointer-events:none;user-select:none;-webkit-user-select:none}
.lc-line.drag{pointer-events:auto;cursor:ns-resize;touch-action:none}
.lc-rule{position:absolute;left:0;right:0;top:13px;border-top:2px dashed}
.lc-tag{position:absolute;top:3px;padding:3px 8px;border-radius:5px;color:#fff;white-space:nowrap;font-size:11px;font-weight:600;line-height:16px}
.lc-entry .lc-tag{left:6px}.lc-sl .lc-tag,.lc-tg .lc-tag{right:6px}
.lc-entry .lc-rule{border-top-style:solid}
@media (pointer:coarse){.lc-line{height:40px;margin-top:-20px}.lc-rule{top:19px}.lc-tag{top:9px}.lc-bar button{padding:9px 12px}}
"""
LC_JS = """
function loadLib(url){
  if (window.LightweightCharts) return Promise.resolve();
  if (!window.__lcLoading) window.__lcLoading = new Promise((ok, bad) => {
    const s = document.createElement('script'); s.src = url; s.onload = ok;
    s.onerror = () => { window.__lcLoading = null; s.remove(); bad(); }; document.head.appendChild(s);
  });
  return window.__lcLoading;
}
const COLORS = {entry: '#2563eb', sl: '#f23645', tg: '#089981'};
const EMA_COLORS = ['#f59e0b', '#8b5cf6'];

function build(root, data){
  const S = {root, drag: null, pending: {}, range: null, lines: {}, priceLines: {}, emas: {}, head: null, last: null, fit: null};
  const q = c => root.querySelector(c);
  S.wrap = q('.lc-wrap'); S.over = q('.lc-over'); S.msg = q('.lc-msg'); S.title = q('.lc-title');
  S.wrap.style.height = Math.max(320, Math.min(data.height, Math.round(window.innerHeight * 0.68))) + 'px';
  const L = window.LightweightCharts;
  S.chart = L.createChart(q('.lc-chart'), {autoSize: true,
    layout: {background: {color: 'transparent'}, textColor: '#787b86'},
    grid: {vertLines: {color: 'rgba(128,128,128,.12)'}, horzLines: {color: 'rgba(128,128,128,.12)'}},
    crosshair: {mode: 0}, timeScale: {timeVisible: true, secondsVisible: false, rightOffset: 6},
    handleScroll: {vertTouchDrag: false}});
  S.candles = S.chart.addCandlestickSeries({upColor: '#089981', downColor: '#f23645', borderVisible: false,
    wickUpColor: '#089981', wickDownColor: '#f23645',
    autoscaleInfoProvider: original => {
      if (S.drag && S.range) return S.range;           // scale stays still while a line is dragged
      const r = original(); if (!r) return r;
      for (const k of ['entry', 'sl', 'tg']) { const v = level(S, k);
        if (v != null) { r.priceRange.minValue = Math.min(r.priceRange.minValue, v);
                         r.priceRange.maxValue = Math.max(r.priceRange.maxValue, v); } }
      S.range = r; return r; }});
  for (const kind of ['entry', 'sl', 'tg']) {
    const el = document.createElement('div');
    el.className = 'lc-line lc-' + kind + (kind === 'entry' ? '' : ' drag');
    el.innerHTML = '<div class="lc-rule"></div><div class="lc-tag"></div>';
    el.querySelector('.lc-rule').style.borderColor = COLORS[kind];
    el.querySelector('.lc-tag').style.background = COLORS[kind];
    el.style.display = 'none'; S.over.appendChild(el); S.lines[kind] = el;
    if (kind !== 'entry') wireDrag(S, kind, el);
  }
  root.querySelectorAll('button').forEach(b => b.onclick = () => click(S, b.dataset.act));
  const place = () => {
    if (!root.isConnected) return;
    const n = S.data.bars.length;
    if (S.needFit && S.wrap.clientWidth > 0) {
      S.chart.timeScale().setVisibleLogicalRange({from: Math.max(0, n - (S.wrap.clientWidth < 600 ? 60 : 130)), to: n + 6});
      S.needFit = false; }
    S.over.style.width = S.chart.timeScale().width() + 'px';
    for (const kind of ['entry', 'sl', 'tg']) {
      const el = S.lines[kind], v = level(S, kind);
      const y = v == null ? null : S.candles.priceToCoordinate(v);
      if (y == null) { el.style.display = 'none'; continue; }
      el.style.display = 'block'; el.style.top = y + 'px';
      const text = label(S, kind, v), tag = el.querySelector('.lc-tag');
      if (tag.textContent !== text) tag.textContent = text;
    }
    requestAnimationFrame(place);
  };
  S.start = () => requestAnimationFrame(place);
  return S;
}

function level(S, kind){
  const p = S.data.pos; if (!p) return null;
  if (S.drag && S.drag.kind === kind) return S.drag.price;
  if (S.pending[kind]) return S.pending[kind].price;
  return p[kind];
}
const fmt = (S, v) => v.toLocaleString('en-IN', {minimumFractionDigits: S.digits, maximumFractionDigits: S.digits});
const signed = (v, d) => (v >= 0 ? '+' : '\\u2212') + Math.abs(v).toFixed(d);
function label(S, kind, v){
  const p = S.data.pos;
  if (kind === 'entry') return 'ENTRY ' + fmt(S, p.entry) + ' \\u00b7 ' + p.label + ' \\u00d7 ' + p.qty;
  const pts = (v - p.entry) * p.side, pct = pts / Math.abs(p.entry) * 100;
  let out = (kind === 'sl' ? 'SL ' : 'TARGET ') + fmt(S, v) + ' \\u00b7 ' + signed(pts, S.digits) + ' pts \\u00b7 ' + signed(pct, 2) + '%';
  if (kind === 'tg') {
    const sl = level(S, 'sl');
    let risk = sl == null ? 0 : (p.entry - sl) * p.side, initial = '';
    if (risk <= 0 && p.sl0 != null) { risk = (p.entry - p.sl0) * p.side; initial = ' (initial)'; }
    if (risk > 0 && pts > 0) out += ' \\u00b7 R:R 1:' + (pts / risk).toFixed(2) + initial;
    if (p.display_only) out += ' \\u00b7 display only';
  }
  if (S.wrap.clientWidth < 500)   // phones: same facts, fewer characters
    out = out.replace('TARGET', 'TGT').replace(' pts', 'pt').replace('R:R ', '').replace(/ \\u00b7 /g, ' ');
  return out;
}

function emit(S, kind, price){
  const n = Date.now();
  if (price != null) S.pending[kind] = {price, n};
  S.send('action', {pos: S.data.pos.id, kind, price, n});
}
function click(S, act){
  if (act === 'latest') { S.chart.timeScale().scrollToRealTime(); return; }
  const p = S.data.pos; if (!p) return;
  const gap = S.data.atr || Math.abs(p.entry) * 0.003;
  const round = v => Math.round(v / S.step) * S.step;
  if (act === 'add_sl') emit(S, 'sl', round(S.data.ltp - p.side * 1.5 * gap));
  else if (act === 'add_tg') emit(S, 'tg', round(S.data.ltp + p.side * 3 * gap));
  else emit(S, act, null);
}
function wireDrag(S, kind, el){
  const move = e => {
    if (!S.drag || S.drag.id !== e.pointerId) return;
    e.preventDefault();
    const box = S.wrap.getBoundingClientRect();
    const y = Math.max(2, Math.min(e.clientY - box.top - S.drag.grab, box.height - 30));
    const price = S.candles.coordinateToPrice(y);
    if (price != null) { S.drag.price = Math.round(price / S.step) * S.step; S.drag.moved = true; }
  };
  el.addEventListener('pointerdown', e => {
    const v = level(S, kind); if (v == null) return;
    e.preventDefault(); e.stopPropagation();
    const grab = e.clientY - S.wrap.getBoundingClientRect().top - S.candles.priceToCoordinate(v);
    el.setPointerCapture(e.pointerId);
    S.drag = {kind, id: e.pointerId, price: v, grab, moved: false};
  });
  el.addEventListener('pointermove', move);
  el.addEventListener('pointerup', e => {
    if (!S.drag || S.drag.id !== e.pointerId) return;
    const d = S.drag; S.drag = null;
    if (d.moved) emit(S, d.kind, d.price);
  });
  el.addEventListener('pointercancel', () => { S.drag = null; });
}

function update(S, data){
  S.data = data;
  const last = data.bars[data.bars.length - 1];
  const ref = Math.abs(last[4]);
  S.digits = ref < 2 ? 5 : ref < 100 ? 4 : 2;
  S.step = ref < 2 ? 0.00001 : ref < 100 ? 0.0001 : 0.05;
  const candle = b => ({time: b[0], open: b[1], high: b[2], low: b[3], close: b[4]});
  const head = JSON.stringify(data.bars.slice(0, -1));
  const fresh = S.fit !== data.fit_id;
  if (fresh) S.candles.applyOptions({priceFormat: {type: 'price', precision: S.digits, minMove: S.step}});
  if (!fresh && head === S.head) S.candles.update(candle(last));      // only the forming candle moved
  else S.candles.setData(data.bars.map(candle));
  Object.entries(data.emas).forEach(([name, values], i) => {
    if (!S.emas[name]) S.emas[name] = S.chart.addLineSeries({color: EMA_COLORS[i % 2], lineWidth: 1, title: name,
      priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
    const points = data.bars.map((b, k) => values[k] == null ? {time: b[0]} : {time: b[0], value: values[k]});
    if (!fresh && head === S.head && values[values.length - 1] != null) S.emas[name].update(points[points.length - 1]);
    else S.emas[name].setData(points);
  });
  Object.keys(S.emas).filter(n => !(n in data.emas)).forEach(n => { S.chart.removeSeries(S.emas[n]); delete S.emas[n]; });
  S.head = head;
  if (fresh) { S.fit = data.fit_id; S.needFit = true; S.pending = {}; }
  for (const k of Object.keys(S.pending)) if (!data.pos || data.ack >= S.pending[k].n) delete S.pending[k];
  if (!data.pos) S.drag = null;
  S.title.textContent = data.title;
  S.msg.textContent = data.message || '';
  const p = data.pos;
  const show = {add_sl: p && p.sl == null, add_tg: p && p.tg == null, remove_tg: p && p.tg != null,
                auto: p && (p.manual_sl || p.manual_tg), latest: true};
  S.root.querySelectorAll('button').forEach(b => b.style.display = show[b.dataset.act] ? '' : 'none');
}

export default function(component){
  const {data, parentElement, setTriggerValue} = component;
  const root = parentElement.querySelector('.lc-root');
  root.__data = data; root.__send = setTriggerValue;
  loadLib(data.lib).then(() => {
    const d = root.__data;
    let S = root.__state;
    const first = !S;
    if (first) S = root.__state = build(root, d);
    S.send = root.__send;
    update(S, d);
    if (first) S.start();
  }).catch(() => { root.querySelector('.lc-msg').textContent = 'Chart library could not load (no internet access to cdn.jsdelivr.net).'; });
}
"""
LIVE_CHART = st.components.v2.component("algodesk_live_chart", html=LC_HTML, css=LC_CSS, js=LC_JS)


def chart_payload(df, tf, fast, slow, title, fit_id, ltp=None, pos=None, ack=0, message="", height=540, bars=300):
    """Last `bars` candles in the chart's format. Times are shifted so the axis reads IST."""
    view = df.tail(bars)
    rows = [[int(t.timestamp()) + 19800, float(o), float(h), float(l), float(c)]
            for t, o, h, l, c in zip(view.index, view.Open, view.High, view.Low, view.Close)]
    if ltp is not None and rows and len(closed_bars(view, tf)) < len(view):  # forming candle follows the LTP
        rows[-1][4] = float(ltp)
        rows[-1][2], rows[-1][3] = max(rows[-1][2], float(ltp)), min(rows[-1][3], float(ltp))
    emas = {f"EMA {n}": [None if np.isnan(v) else round(float(v), 6) for v in ema(df.Close, n).tail(bars)]
            for n in (fast, slow)}
    a = float(atr(df.tail(200), 14).iloc[-1]) if len(df) > 14 else 0.0
    return {"lib": LC_URL, "bars": rows, "emas": emas, "title": title, "fit_id": fit_id, "pos": pos, "ack": ack,
            "message": message, "height": height, "atr": 0.0 if np.isnan(a) else a,
            "ltp": float(view.Close.iloc[-1] if ltp is None else ltp)}


def apply_level_action(live, event):
    """A stop or target was dragged, added, removed or released on the chart."""
    pos = live.get("position")
    if not event:
        return
    live["ack"] = event.get("n", 0)
    if not pos or "side" not in pos or event.get("pos") != pos["id"]:
        return
    kind, price, side, ltp = event.get("kind"), event.get("price"), pos["side"], live["ltp"]
    live["chart_msg"] = ""
    if kind == "auto":
        pos["manual_sl"] = pos["manual_tg"] = False
        log(live, "Automatic stop/target management resumed")
        return
    if kind == "remove_tg":
        pos["tg"], pos["manual_tg"] = None, True
        log(live, "Target removed by hand")
        return
    if kind not in ("sl", "tg") or price is None or not math.isfinite(float(price)):
        return
    price = round(float(price), 5)
    name, direction = ("Stop", -side) if kind == "sl" else ("Target", side)
    negative_ok = parse_spec(live["cfg"]["spec"])[0] == "diff"
    if (price - ltp) * direction <= 0 or (price <= 0 and not negative_ok):
        live["chart_msg"] = f"{name} not moved: {price:,.2f} is on the wrong side of the current price " \
                            f"{ltp:,.2f} and would exit at once."
        return
    pos[kind], pos[f"manual_{kind}"] = price, True
    log(live, f"{name} set by hand to {price:,.2f}")


def on_chart_action():
    live = st.session_state.get("live")
    result = st.session_state.get("lv_chart")
    if live and result is not None:
        apply_level_action(live, result.get("action"))


def draw_live_chart(live):
    cfg, pos, df = live["cfg"], live["position"], live["history"]
    fast, slow = cfg["params"].get("fast", 9), cfg["params"].get("slow", 21)
    levels = None
    if pos and "side" in pos:
        levels = {"id": pos["id"], "side": pos["side"], "entry": pos["entry"], "sl": pos["sl"], "sl0": pos["sl0"],
                  "tg": pos["tg"], "qty": pos["qty"], "label": side_label(cfg, pos["side"]),
                  "manual_sl": pos.get("manual_sl", False), "manual_tg": pos.get("manual_tg", False),
                  "display_only": cfg["tg_type"] == "Trailing target (display only)" and not pos.get("manual_tg")}
    title = f"{cfg['spec']} · {cfg['tf']}"
    LIVE_CHART(data=chart_payload(df, cfg["tf"], fast, slow, title, f"{title}|{live['run_id']}", live["ltp"],
                                  levels, live.get("ack", 0), live.get("chart_msg", "")),
               key="lv_chart", on_action_change=on_chart_action)
    for sym, d in live["legs"].items():
        LIVE_CHART(data=chart_payload(d, cfg["tf"], fast, slow, sym, f"{sym}|{cfg['tf']}|{live['run_id']}",
                                      height=380), key=f"lv_leg_{sym}", on_action_change=lambda: None)


# ───────────────────────── Tab: Live ─────────────────────────
def start_live():
    cfg = st.session_state.current_cfg
    live = st.session_state.get("live")
    if live and live["position"]:
        st.session_state.live_error = "Close the open position before starting again."
        return
    try:
        if cfg["strategy"] in (ZERO_HERO, STRADDLE) and cfg["dhan"]["enabled"] and not cfg["dhan"]["expiry"]:
            raise ValueError("Pick an option expiry in 'Dhan order setup' first.")
        if cfg["strategy"] == ZERO_HERO and not (cfg["creds"][1] and cfg["dhan"]["expiry"]):
            raise ValueError("Zero Hero needs Dhan data: tick 'Use Dhan as data source' and enter credentials.")
        if cfg["strategy"] == ZERO_HERO and "Options" not in cfg["trade_type"]:
            raise ValueError("Zero Hero is options only: set Trade type to Index Options or Stock Options.")
        live = new_live(cfg, load_for(cfg))
        live["daily"] = daily_for(cfg)
        st.session_state.live = live
        st.session_state.live_error = ""
        log(live, f"Started {cfg['spec']} {cfg['tf']} {cfg['strategy']}")
    except Exception as e:
        st.session_state.live_error = str(e)


def close_now(reason):
    live = st.session_state.live
    if not live["position"]:
        return True
    try:
        history = live["history"]
        try:
            history = refresh_bars(live)
        except Exception as e:  # exit on the last known price rather than not at all
            log(live, f"Quote refresh failed: {e}")
        if live["cfg"]["strategy"] == STRADDLE:
            return exit_straddle(live, reason)
        return exit_position(live, history, reason)
    except Exception as e:
        st.session_state.live_error = f"Exit failed: {e}"
        return False


def stop_live():
    live = st.session_state.get("live")
    if not live:
        return
    if close_now("Stopped by user"):
        live["running"] = False
        log(live, "Stopped")


def square_off():
    live = st.session_state.get("live")
    if live and close_now("Manual square-off"):
        live["armed"] = False  # wait for the next signal or candle


def clear_halt():
    st.session_state.live["halted"] = ""


def forget_position():
    st.session_state.live["position"] = None
    st.session_state.live["halted"] = ""


def strategy_board(live, df):
    """Current indicator values and how far the price is from triggering."""
    cfg, p, ltp = live["cfg"], live["cfg"]["params"], live["ltp"]
    name = cfg["strategy"]
    c = df.Close
    rows = []

    def add(label, value, note=""):
        rows.append({"Item": label, "Value": f"{value:,.2f}" if isinstance(value, (float, np.floating)) else value,
                     "To trigger": note})

    if name in ("EMA Crossover", "SMA Crossover", "EMA Pullback", "Triple EMA", "Macro Trend EMA Scalper"):
        fn = sma if name == "SMA Crossover" else ema
        label = "SMA" if name == "SMA Crossover" else "EMA"
        d = {**STRATEGIES[name][1], **p}
        values = {k: float(fn(c, d[k]).iloc[-1]) for k in ("fast", "mid", "slow", "macro") if k in d}
        for k, v in values.items():
            add(f"{label} {d[k]}", v)
        gap = values["fast"] - values["slow"]
        add("Fast minus slow", gap, f"needs {abs(gap):.2f} to cross {'down' if gap > 0 else 'up'}")
    elif name == "RSI 60/40":
        v = float(rsi(c, p["length"]).iloc[-1])
        add(f"RSI {p['length']}", v, f"long: {max(0, p['long_level'] - v):.2f} below {p['long_level']}; "
                                     f"short: {max(0, v - p['short_level']):.2f} above {p['short_level']}")
    elif name == "Price Threshold":
        add("Upper price", float(p["above_price"]), f"{p['above_price'] - ltp:.2f} away ({p['above_action']})")
        add("Lower price", float(p["below_price"]), f"{ltp - p['below_price']:.2f} away ({p['below_action']})")
    elif name == "Price % Threshold":
        prior = df.Close[df.index.normalize() < df.index[-1].normalize()]
        if len(prior):
            ch = (ltp / prior.iloc[-1] - 1) * 100
            add("Change %", float(ch), f"up: {p['above_pct'] - ch:.2f}%; down: {ch + p['below_pct']:.2f}%")
    elif name in ("Resistance Breakout", "Support Breakdown", "Donchian Breakout") or name.startswith("Range"):
        n = p.get("lookback", p.get("length", 20))
        hi, lo = float(df.High.tail(n).max()), float(df.Low.tail(n).min())
        add(f"{n}-bar high", hi, f"{hi - ltp:.2f} away")
        add(f"{n}-bar low", lo, f"{ltp - lo:.2f} away")
    elif name == "Supertrend":
        line = float(supertrend(df, p["atr_len"], p["factor"])[0].iloc[-1])
        add("Supertrend", line, f"{abs(ltp - line):.2f} to flip")
    elif name == "MACD Crossover":
        line, sig, _ = macd(c, p["fast"], p["slow"], p["signal"])
        add("MACD", float(line.iloc[-1]))
        add("Signal", float(sig.iloc[-1]), f"gap {abs(line.iloc[-1] - sig.iloc[-1]):.2f}")
    elif name.startswith("Bollinger"):
        u, mid, lo = bollinger(c, p["length"], p["mult"])
        add("Upper band", float(u.iloc[-1]), f"{u.iloc[-1] - ltp:.2f} away")
        add("Lower band", float(lo.iloc[-1]), f"{ltp - lo.iloc[-1]:.2f} away")
    else:
        for k, v in p.items():
            if k not in ("member_params",):
                add(k, str(v))
        add("EMA 9", float(ema(c, 9).iloc[-1]))
        add("EMA 21", float(ema(c, 21).iloc[-1]))
        add("RSI 14", float(rsi(c, 14).iloc[-1]))
    for fname, fp in cfg["filters"].items():
        l, s = filter_masks(df, fname, fp, live.get("daily"))
        add(f"Filter: {fname}", f"long {'pass' if bool(l.iloc[-1]) else 'fail'} / "
                                f"short {'pass' if bool(s.iloc[-1]) else 'fail'}")
    return pd.DataFrame(rows).astype(str)


def live_panel():
    live = st.session_state.get("live")
    if not live:
        st.info("Press Start to begin. Without 'Enable Dhan orders' every trade is paper only.")
        return
    cfg = live["cfg"]
    error = ""
    if live["running"]:
        try:
            tick(live)
        except Exception as e:  # a bad poll must not kill the session; next cycle retries
            error = f"{type(e).__name__}: {e}"
    pos = live["position"]
    mode = "DHAN ORDERS" if cfg["dhan"]["enabled"] else "PAPER"
    state = "RUNNING" if live["running"] else "STOPPED"
    banner = f"{state} · {mode} · {cfg['spec']} · {cfg['tf']} · {cfg['strategy']} · " \
             f"{'POSITION ACTIVE' if pos else 'NO POSITION (closed)'}"
    (st.success if pos else st.info)(banner)
    draw_live_chart(live)  # fixed position in the panel, so it updates in place instead of being rebuilt
    pos = live["position"]
    st.caption(f"SL: {cfg['sl_type']} · Target: {cfg['tg_type']} · qty {cfg['qty']} · period {cfg['period']} · "
               f"filters: {', '.join(cfg['filters']) or 'none'} · last poll "
               f"{fmt_time(live['tick_time']) if live['tick_time'] is not None else '-'} · last candle "
               f"{fmt_time(live['data_time'])}")
    if live["halted"]:
        st.error(f"Trading paused: {live['halted']}")
        c1, c2 = st.columns(2)
        c1.button("I checked Dhan: resume", on_click=clear_halt, key="resume")
        c2.button("I closed it at the broker: drop position", on_click=forget_position, key="forget")
    if error:
        st.warning(error)
    for e in live["errors"][-3:]:
        st.error(e)
    if live["running"] and data_is_stale(live):
        st.warning("Data is old (market closed or feed delayed). No new entries are taken.")
    if pos and cfg["strategy"] != STRADDLE:
        st.caption("Drag the SL or TARGET line on the chart to move it. A line you move stays put until you press "
                   "'Resume auto trail'. These levels are watched by this app, not placed at the broker.")
    closed_pnl = sum(t["PnL"] for t in st.session_state.history)
    ltp = live["ltp"]
    items = [("LTP", f"{ltp:,.2f}"), ("Closed PnL (session)", f"{closed_pnl:,.2f}")]
    if pos and cfg["strategy"] == STRADDLE:
        b = pos["basket"]
        total = pos["ce"] + pos["pe"]
        items += [(f"{pos['kc']:g} CE", f"{pos['ce']:.2f}"), (f"{pos['kp']:g} PE", f"{pos['pe']:.2f}"),
                  ("Entry premium", f"{pos['entry']:.2f}"), ("Current premium", f"{total:.2f}"),
                  ("Open PnL", f"{b.pnl(pos['ce'], pos['pe']):,.2f}"), ("Total quantity", b.total_qty()),
                  ("Highest premium", f"{pos['hi']:.2f}"), ("Lowest premium", f"{pos['lo']:.2f}"),
                  ("To stop", f"{total - (pos['entry'] - cfg['risk']['sl_points']):.2f}"),
                  ("To target", f"{pos['entry'] + cfg['risk']['tg_points'] - total:.2f}")]
    elif pos:
        points, gross, cost, net = money(cfg, pos["side"], pos["entry"], ltp, pos["qty"])
        sl, tg, side = pos["sl"], pos["tg"], pos["side"]
        items += [("Side", side_label(cfg, side)), ("Entry price", f"{pos['entry']:,.2f}"),
                  ("Stop-loss", "signal exit" if sl is None else f"{sl:,.2f}"),
                  ("Target", "none" if tg is None else f"{tg:,.2f}"), ("Points", f"{points:,.2f}"),
                  ("Live PnL (after charges)" if cfg["costs"] else "Live PnL", f"{net:,.2f}"),
                  ("Return", f"{points / abs(pos['entry']) * 100:.3f}%"),
                  ("Highest in trade", f"{pos['hi']:,.2f}"), ("Lowest in trade", f"{pos['lo']:,.2f}"),
                  ("Distance to SL", "-" if sl is None else f"{(ltp - sl) * side:,.2f}"),
                  ("Distance to target", "-" if tg is None else f"{(tg - ltp) * side:,.2f}"),
                  ("Entry time (IST)", pos["time"].strftime("%H:%M:%S")),
                  ("Duration", str(pd.Timestamp.now(tz=IST) - pos["time"]).split(".")[0].replace("0 days ", ""))]
    metric_grid(items, 4)
    df = live["history"]
    closed = closed_bars(df, cfg["tf"])
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Strategy status**")
        if cfg["strategy"] == ZERO_HERO:
            for side, (strike, cur, checks) in (live.get("zero") or {}).items():
                st.write(f"{'CE' if side == 1 else 'PE'} {strike:g}: {sum(checks.values())} of "
                         f"{cfg['zero_hero']['min_conf']} needed" if checks else
                         f"{'CE' if side == 1 else 'PE'} {strike:g}: collecting 60 s of snapshots")
                if checks:
                    st.dataframe(pd.DataFrame({"Confluence": checks.keys(),
                                               "Met": ["yes" if v else "no" for v in checks.values()]}),
                                 hide_index=True, width="stretch")
        elif cfg["strategy"] != STRADDLE:
            st.dataframe(strategy_board(live, closed), hide_index=True, width="stretch")
        else:
            st.write("Enters CE and PE together, then waits for the premium stop or target.")
    with right:
        st.markdown("**Activity**")
        st.code("\n".join(live["log"][:12]) or "-")


def tab_live(cfg):
    live = st.session_state.get("live")
    running = bool(live and live["running"])
    c1, c2, c3 = st.columns(3)
    c1.button("Start", type="primary", on_click=start_live, disabled=running, width="stretch", key="lv_start")
    c2.button("Stop (square off and stop)", on_click=stop_live, disabled=not running, width="stretch",
              key="lv_stop")
    c3.button("Manual square-off", on_click=square_off, disabled=not running,
              width="stretch", key="lv_sq")  # trades open inside the fragment, so never tie this to a position
    if st.session_state.get("live_error"):
        st.error(st.session_state.live_error)
    if running:
        st.caption("Settings are locked at Start. Stop and start again to apply sidebar changes. "
                   "Keep this page open: trading runs only while it is.")
    # only this block re-runs on the timer, the rest of the page is left alone
    st.fragment(run_every=1.0 if running else None)(live_panel)()


# ───────────────────────── Tab: Trade history ─────────────────────────
def history_panel():
    trades = st.session_state.history
    if not trades:
        st.info("No live trades yet. Closed live trades appear here automatically.")
        return
    m = metrics(trades)
    metric_grid([("Trades", m["Trades"]), ("Won", m["Wins"]), ("Lost", m["Losses"]),
                 ("Accuracy", f"{m['Accuracy %']}%"), ("Total PnL", m["Net PnL"]), ("Points won", m["Points won"]),
                 ("Points lost", m["Points lost"]), ("Net points", m["Net points"]), ("Charges", m["Charges"]),
                 ("Return", f"{m['Return %']}%")])
    table = pd.DataFrame(trades)
    first = ["Ticker", "Strategy", "Mode", "Entry time (IST)", "Exit time (IST)", "Side", "Qty", "Entry price",
             "Exit price", "PnL", "Highest", "Lowest", "Exit reason"]
    table = table[first + [c for c in table.columns if c not in first]]
    st.dataframe(table, hide_index=True, width="stretch")
    downloads(table, "live_trades", "hist_dl")


def tab_history():
    live = st.session_state.get("live")
    st.caption("History belongs to this browser session. Download it before closing the page.")
    st.fragment(run_every=2.0 if live and live["running"] else None)(history_panel)()


# ───────────────────────── Tab: Optimizer ─────────────────────────
def parse_values(textval):
    return [float(v) for v in re.split(r"[,\s]+", textval.strip()) if v]


def result_table(rows, rules):
    out = []
    for n, r in enumerate(rows, 1):
        c, tr, te = r["cand"], r["train"], r["test"] or {}
        sig = r["signal"]
        out.append({
            "Rank": n, "Ticker": r["spec"], "TF": r["tf"], "Period": r["period"], "Strategy": c["strategy"],
            "Parameters": ", ".join(f"{k}={v}" for k, v in c["params"].items()) or "-", "Stop-loss": c["sl"],
            "Target": c["tg"], "SL/Target settings": ", ".join(f"{k}={v}" for k, v in c["over"].items()) or "-",
            "Filters": ", ".join(c["filters"]) or "-", "Verdict": verdict(r),
            "Signal now": "-" if not sig else f"{sig['label']} ({sig['bars_ago']} bars ago)",
            "Entry": sig and round(sig["entry"], 4), "Signal SL": sig and sig["sl"] and round(sig["sl"], 4),
            "Signal target": sig and sig["target"] and round(sig["target"], 4),
            "Trades": tr["Trades"], "Accuracy %": tr["Accuracy %"], "Net PnL": tr["Net PnL"],
            "Net points": tr["Net points"], "Expectancy": tr["Expectancy"], "Profit factor": tr["Profit factor"],
            "Risk reward": tr["Risk reward"], "Sharpe": tr["Sharpe"], "Max DD": tr["Max drawdown"],
            "Unseen trades": te.get("Trades"), "Unseen accuracy %": te.get("Accuracy %"),
            "Unseen net PnL": te.get("Net PnL"), "Unseen profit factor": te.get("Profit factor"),
        })
    return pd.DataFrame(out)


def tab_optimizer(cfg):
    st.markdown("Searches strategies, parameters, stops, targets and filters. Ranking uses the first part of the "
                "data; the rest is held back to show whether a setup survives on candles it was not tuned on.")
    c1, c2 = st.columns(2)
    with c1:
        specs = universe_picker("op", cfg)
        init("op_tfs", ["1m"])
        tfs = st.multiselect("Timeframes", list(TF_PERIODS), key="op_tfs")
        periods = {t: select(f"Period for {t}", TF_PERIODS[t][0], f"op_per_{t}", TF_PERIODS[t][1]) for t in tfs}
    with c2:
        optimizable = [s for s in STRATEGIES if s not in NOT_OPTIMIZABLE]
        if check("All strategies", "op_all", True):
            strategies = optimizable
            st.caption(f"{len(optimizable)} strategies.")
        else:
            init("op_strats", [cfg["strategy"]] if cfg["strategy"] in optimizable else ["EMA Crossover"])
            strategies = st.multiselect("Strategies", optimizable, key="op_strats")
        method = select("Search method", ["Smart staged (greedy, recommended)", "Random search", "Exhaustive grid"],
                        "op_method")
        method = method if method != "Smart staged (greedy, recommended)" else "Smart staged"
        budget = number("Combinations per ticker and timeframe", "op_budget", 150, min_value=1)
        objective = select("Optimise for", list(OBJECTIVES), "op_obj")
    c3, c4, c5, c6 = st.columns(4)
    min_trades = number("Minimum trades", "op_min_trades", 30, c3, min_value=0)
    min_acc = number("Minimum accuracy %", f"op_min_acc_{objective == 'Accuracy'}",
                     90.0 if objective == "Accuracy" else 0.0, c4)
    min_rr = number("Minimum risk reward (1 : N)", f"op_min_rr_{objective == 'Risk reward'}",
                    2.0 if objective == "Risk reward" else 0.0, c5)
    top_n = number("Rows per ticker/timeframe", "op_top", 5, c6, min_value=1)
    mode = select("Stops and targets", ["Auto (ATR, %, trailing and structure)", "Manual choices",
                                        "Keep sidebar stop and target"], "op_mode")
    if mode == "Manual choices":
        a, b = st.columns(2)
        init("op_sls", ["Custom points"])
        init("op_tgs", ["Custom points"])
        sls = a.multiselect("Stop-loss types", SL_TYPES, key="op_sls")
        tgs = b.multiselect("Target types", TARGET_TYPES, key="op_tgs")
        slv = text("Stop values (points, %, ATR multiple)", "op_slv", "10, 20, 30", a)
        tgv = text("Target values (points, %, ATR multiple, or RR)", "op_tgv", "20, 40, 60", b)
    a, b = st.columns(2)
    try_filters = a.multiselect("Entry filters to try (each on its own, and none)",
                                [f for f in FILTERS if f not in ("Absolute OI", "Change in OI")], key="op_filters")
    if check("Also try filter pairs", "op_pairs", where=a):
        pass
    split = b.slider("Share of data used for tuning (rest is unseen)", 0.5, 1.0, 0.7, 0.05, key="op_split")
    prefer = check("Rank setups that hold up on unseen data first", "op_prefer", True, b)
    jobs = [(s, t) for s in specs for t in tfs]
    st.caption(f"{len(jobs)} job(s) x up to {budget} combinations. Charges "
               f"{'included' if cfg['costs'] else 'NOT included (tick charges in the sidebar)'}.")
    if st.button(f"Run optimisation ({len(jobs)} jobs)", type="primary", key="op_run", disabled=not jobs):
        if not strategies:
            st.error("Choose at least one strategy.")
            return
        try:
            if mode == "Manual choices":
                profiles = manual_risk_profiles(sls, tgs, parse_values(slv), parse_values(tgv), cfg["risk"])
            elif mode.startswith("Keep"):
                profiles = [(cfg["sl_type"], cfg["tg_type"], {})]
            else:
                profiles = auto_risk_profiles()
        except ValueError:
            st.error("Stop and target values must be numbers separated by commas.")
            return
        if not profiles:
            st.error("Choose at least one stop-loss and one target type.")
            return
        base_filters = cfg["filters"]
        fsets = [dict(base_filters)] + [{**base_filters, f: dict(FILTERS[f])} for f in try_filters]
        if st.session_state.get("op_pairs"):
            fsets += [{**base_filters, a_: dict(FILTERS[a_]), b_: dict(FILTERS[b_])}
                      for i, a_ in enumerate(try_filters) for b_ in try_filters[i + 1:]]
        rules = {"min_trades": min_trades, "min_acc": min_acc, "min_rr": min_rr}
        bar, good, near, problems = st.progress(0.0, "Starting"), [], [], []
        t0 = time.time()
        for n, (spec, tf) in enumerate(jobs):
            label = f"{spec} {tf} ({n + 1}/{len(jobs)})"
            bar.progress(n / len(jobs), f"{label}: fetching")
            try:
                job_cfg = cfg_for(cfg, spec, tf, periods[tf])
                data = load_for(job_cfg)
                daily = load_data(spec, "1d", "2y", cfg["source"], cfg["creds"], cfg["carry"])["df"] \
                    if any(f.startswith("Daily SMA") for fs in fsets for f in fs) else None
                ev = Evaluator(data["df"], data["start"], job_cfg, split, daily)
                space = {"strategies": strategies, "profiles": profiles, "filter_sets": fsets,
                         "params": {cfg["strategy"]: cfg["params"]} if cfg["strategy"] in STRATEGIES else {}}
                optimize_dataset(ev, space, budget, method, objective, rules, np.random.default_rng(42),
                                 lambda f, n=n, label=label: bar.progress(
                                     min(1.0, (n + f) / len(jobs)),
                                     f"{label}: testing · {time.time() - t0:.0f}s elapsed"))
                g, nm = select_rows(ev.rows, objective, rules, prefer, top_n)
                for r in g + nm:
                    full = ev.config(r["cand"])
                    r.update(spec=job_cfg["spec"], tf=tf, period=periods[tf], cfg=full,
                             signal=current_signal(data["df"], full, 3, daily))
                good += g
                near += nm
            except Exception as e:
                problems.append(f"{label}: {e}")
        bar.progress(1.0, f"Done in {time.time() - t0:.0f}s")

        def key(r):
            return (verdict(r) == "Holds up" if prefer else True, score_of(r["train"], objective))

        good.sort(key=key, reverse=True)
        near.sort(key=lambda r: score_of(r["train"], objective), reverse=True)
        st.session_state.opt = {"good": good, "near": near, "problems": problems, "rules": rules}
    res = st.session_state.get("opt")
    if not res:
        return
    for p in res["problems"]:
        st.warning(p)
    for title, rows, key in (("Qualified setups", res["good"], "good"),
                             ("Best available below your minimums", res["near"], "near")):
        st.subheader(title)
        if not rows:
            st.write("None." if key == "good" else "Nothing else to show.")
            continue
        table = result_table(rows, res["rules"])
        st.dataframe(table, hide_index=True, width="stretch")
        downloads(table, f"optimisation_{key}", f"op_dl_{key}")
        idx = st.selectbox("Setup to apply", range(len(rows)), key=f"op_pick_{key}",
                           format_func=lambda i, t=table: f"#{t.Rank[i]} {t.Ticker[i]} {t.TF[i]} · {t.Strategy[i]} "
                                                          f"({t['Accuracy %'][i]}%)")
        idx = min(idx or 0, len(rows) - 1)
        st.button("Apply to sidebar", key=f"op_apply_{key}", on_click=apply_config, args=(rows[idx]["cfg"],))
    st.caption("Testing many combinations will always find some that look good by chance. Treat 'Holds up' as a "
               "reason to paper trade, not as proof.")


# ───────────────────────── Tab: Signal screener ─────────────────────────
def tab_screener(cfg):
    c1, c2 = st.columns(2)
    with c1:
        specs = universe_picker("sc", cfg)
    with c2:
        tf = select("Timeframe", list(TF_PERIODS), "sc_tf", "5m")
        period = select("Period", TF_PERIODS[tf][0], f"sc_per_{tf}", TF_PERIODS[tf][1])
        usable = [s for s in STRATEGIES if s not in IMMEDIATE]
        init("sc_strats", [cfg["strategy"]] if cfg["strategy"] in usable else ["EMA Crossover"])
        strategies = st.multiselect("Strategies", usable, key="sc_strats")
        window = number("Signal within last N closed candles", "sc_window", 3, min_value=1)
    st.caption("Stops, targets and filters come from the sidebar. Only closed candles count.")
    if st.button("Scan", type="primary", key="sc_run"):
        found, problems = [], []
        bar = st.progress(0.0)
        for n, spec in enumerate(specs):
            bar.progress(n / len(specs), f"{spec}")
            try:
                base = cfg_for(cfg, spec, tf, period)
                df = load_for(base)["df"]
                daily = daily_for(base, spec)
                for name in strategies:
                    params = cfg["params"] if name == cfg["strategy"] else dict(STRATEGIES[name][1])
                    c = {**base, "strategy": name, "params": params}
                    sig = current_signal(df, c, window, daily)
                    if sig:
                        found.append({"cfg": c, **sig})
            except Exception as e:
                problems.append(f"{spec}: {e}")
        bar.progress(1.0, "Done")
        found.sort(key=lambda r: r["bars_ago"])
        st.session_state.scan = {"found": found, "problems": problems}
    res = st.session_state.get("scan")
    if not res:
        return
    for p in res["problems"]:
        st.warning(p)
    if not res["found"]:
        st.info("No signals in the window.")
        return
    table = pd.DataFrame([{"Ticker": r["cfg"]["spec"], "TF": r["cfg"]["tf"], "Strategy": r["cfg"]["strategy"],
                           "Signal": r["label"], "Bars ago": r["bars_ago"], "Signal time (IST)": r["time"],
                           "Entry": r["entry"], "Stop": r["sl"], "Target": r["target"], "LTP": r["ltp"]}
                          for r in res["found"]])
    st.dataframe(table, hide_index=True, width="stretch")
    downloads(table, "signals", "sc_dl")
    idx = st.selectbox("Signal to apply", range(len(res["found"])), key="sc_pick",
                       format_func=lambda i: f"{table.Ticker[i]} · {table.Strategy[i]} · {table.Signal[i]}")
    idx = min(idx or 0, len(res["found"]) - 1)
    st.button("Apply to sidebar", key="sc_apply", on_click=apply_config, args=(res["found"][idx]["cfg"],))


# ───────────────────────── Tab: Chart analysis ─────────────────────────
INDICATORS = ["EMA", "SMA", "Hull MA", "VWAP", "Supertrend", "Bollinger Bands", "Keltner", "Donchian",
              "Ichimoku", "Parabolic SAR", "Pivot Points", "Volume", "RSI", "MACD", "ADX/DMI", "ATR",
              "Stochastic", "CCI", "Williams %R", "MFI", "OBV", "ROC"]
PATTERNS = ["Trendlines", "Parallel channel", "Triangle", "Flag and pole", "V / inverted V", "Rounding top/bottom",
            "Cup and handle", "Double top/bottom", "Head and shoulders", "Fibonacci"]


def periods_of(textval, fallback):
    try:
        out = [int(float(v)) for v in re.split(r"[,\s]+", textval.strip()) if v]
        return [v for v in out if v > 0] or fallback
    except ValueError:
        return fallback


def indicator_layers(df, chosen):
    over, panes = {}, {}
    c = df.Close
    if not chosen:
        return over, panes
    for name in chosen:
        if name in ("EMA", "SMA", "Hull MA"):
            fn = {"EMA": ema, "SMA": sma, "Hull MA": hma}[name]
            for n in periods_of(text(f"{name} lengths", f"ca_{name}", "9, 21" if name == "EMA" else "50"), [20]):
                over[f"{name} {n}"] = fn(c, n)
        elif name == "RSI":
            panes["RSI"] = {f"RSI {n}": rsi(c, n) for n in periods_of(text("RSI lengths", "ca_rsi", "14"), [14])}
        elif name == "VWAP":
            over["VWAP"] = vwap(df)
        elif name == "Supertrend":
            n = number("Supertrend ATR length", "ca_stn", 10, min_value=1)
            over["Supertrend"] = supertrend(df, n, number("Supertrend factor", "ca_stf", 3.0))[0]
        elif name == "Bollinger Bands":
            n = number("BB length", "ca_bbn", 20, min_value=1)
            u, m, l = bollinger(c, n, number("BB multiplier", "ca_bbm", 2.0))
            over.update({"BB upper": u, "BB mid": m, "BB lower": l})
        elif name == "Keltner":
            n = number("Keltner length", "ca_kn", 20, min_value=1)
            m, a = ema(c, n), atr(df, 10)
            over.update({"KC upper": m + 2 * a, "KC lower": m - 2 * a})
        elif name == "Donchian":
            n = number("Donchian length", "ca_dn", 20, min_value=1)
            over.update({"DC upper": df.High.rolling(n).max(), "DC lower": df.Low.rolling(n).min()})
        elif name == "Ichimoku":
            def mid(n):
                return (df.High.rolling(n).max() + df.Low.rolling(n).min()) / 2

            t, k = mid(9), mid(26)
            over.update({"Tenkan": t, "Kijun": k, "Span A": ((t + k) / 2).shift(25), "Span B": mid(52).shift(25)})
        elif name == "Parabolic SAR":
            over["SAR"] = psar(df)
        elif name == "Pivot Points":
            pv = daily_floor_pivots(df)
            over.update({k: pv[k] for k in ("R2", "R1", "P", "S1", "S2")})
        elif name == "Volume":
            panes["Volume"] = {"Volume": df.Volume, "Avg 20": sma(df.Volume, 20)}
        elif name == "MACD":
            line, sig, hist = macd(c)
            panes["MACD"] = {"Histogram": hist, "MACD": line, "Signal": sig}
        elif name == "ADX/DMI":
            p, m, a = dmi(df)
            panes["ADX"] = {"ADX": a, "+DI": p, "-DI": m}
        elif name == "Stochastic":
            k, d = stochastic(df)
            panes["Stoch"] = {"%K": k, "%D": d}
        else:
            n = number(f"{name} length", f"ca_len_{name}", 14, min_value=1)
            series = {"ATR": lambda: atr(df, n), "CCI": lambda: cci(df, n), "Williams %R": lambda: williams_r(df, n),
                      "MFI": lambda: mfi(df, n), "OBV": lambda: obv(df),
                      "ROC": lambda: (c / c.shift(n) - 1) * 100}[name]()
            panes[name] = {name: series}
    return over, panes


def swing_points(df, n):
    h, l = df.High.to_numpy(), df.Low.to_numpy()
    highs = [i for i in range(n, len(df) - n) if h[i] == h[i - n:i + n + 1].max()]
    lows = [i for i in range(n, len(df) - n) if l[i] == l[i - n:i + n + 1].min()]
    return highs, lows


def detect_patterns(df, chosen, n=5, window=150):
    """Rule-of-thumb geometry on recent swings. Returns (segments for the chart, notes)."""
    base = max(0, len(df) - window)
    view = df.iloc[base:]
    highs, lows = swing_points(view, n)
    h, l, c = view.High.to_numpy(), view.Low.to_numpy(), view.Close.to_numpy()
    a = float(atr(df, 14).iloc[-1] or 0)
    end = len(view) - 1
    seg, notes = [], []

    def fit(idx, vals):
        idx = idx[-4:]
        if len(idx) < 2:
            return None
        return np.polyfit(idx, vals[idx], 1)

    def line(name, f, x0, color):
        seg.append((name, [(base + x0, f[0] * x0 + f[1]), (base + end, f[0] * end + f[1])], color))

    top, bot = fit(highs, h), fit(lows, l)
    flat = a * 0.03
    if top is not None and bot is not None:
        x0 = min(highs[-4:][0], lows[-4:][0])
        if "Trendlines" in chosen:
            line("Resistance trendline", top, highs[-4:][0], "#dc2626")
            line("Support trendline", bot, lows[-4:][0], "#16a34a")
            notes.append(f"Trendlines: resistance {'rising' if top[0] > 0 else 'falling'}, "
                         f"support {'rising' if bot[0] > 0 else 'falling'}.")
        if "Parallel channel" in chosen:
            if abs(top[0] - bot[0]) <= max(abs(top[0]), abs(bot[0]), flat) * 0.35:
                slope = (top[0] + bot[0]) / 2
                up = [slope, max(h[x0:] - slope * np.arange(x0, end + 1))]
                dn = [slope, min(l[x0:] - slope * np.arange(x0, end + 1))]
                line("Channel top", up, x0, "#7c3aed")
                line("Channel bottom", dn, x0, "#7c3aed")
                notes.append(f"Parallel channel, {'up' if slope > flat else 'down' if slope < -flat else 'flat'}.")
        if "Triangle" in chosen:
            shape = None
            if abs(top[0]) <= flat and bot[0] > flat:
                shape = "Ascending triangle"
            elif abs(bot[0]) <= flat and top[0] < -flat:
                shape = "Descending triangle"
            elif top[0] < -flat and bot[0] > flat:
                shape = "Symmetrical (converging) triangle"
            if shape:
                line(shape + " top", top, x0, "#ea580c")
                line(shape + " bottom", bot, x0, "#ea580c")
                notes.append(f"{shape}.")
    if "Flag and pole" in chosen and len(view) > 30:
        pole = c[-15] - c[-30]
        flag = view.iloc[-15:]
        if abs(pole) > 4 * a and flag.High.max() - flag.Low.min() < 0.5 * abs(pole):
            seg.append(("Pole", [(base + end - 29, c[-30]), (base + end - 14, c[-15])], "#0891b2"))
            seg.append(("Flag top", [(base + end - 14, flag.High.max()), (base + end, flag.High.max())], "#0891b2"))
            seg.append(("Flag bottom", [(base + end - 14, flag.Low.min()), (base + end, flag.Low.min())], "#0891b2"))
            notes.append(f"{'Bull' if pole > 0 else 'Bear'} flag after a {abs(pole):.2f} point pole.")
    if "V / inverted V" in chosen and len(view) > 30:
        w = c[-30:]
        for name, k, sign in (("V reversal", int(w.argmin()), 1), ("Inverted V", int(w.argmax()), -1)):
            if 8 <= k <= 22 and (w[0] - w[k]) * sign > 3 * a and (w[-1] - w[k]) * sign > 3 * a:
                s = end - 29
                seg.append((name, [(base + s, w[0]), (base + s + k, w[k]), (base + end, w[-1])], "#be185d"))
                notes.append(f"{name} in the last 30 candles.")
    if ("Rounding top/bottom" in chosen or "Cup and handle" in chosen) and len(view) >= 60:
        m = min(100, len(view))
        x, y = np.arange(m), c[-m:]
        q = np.polyfit(x, y, 2)
        curve = np.polyval(q, x)
        r2 = 1 - ((y - curve) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
        vertex = -q[1] / (2 * q[0]) if q[0] else -1
        if r2 > 0.7 and 0.3 * m < vertex < 0.7 * m and "Rounding top/bottom" in chosen:
            pts = [(base + end - m + 1 + int(i), float(curve[i])) for i in range(0, m, 5)]
            seg.append(("Rounding curve", pts, "#4f46e5"))
            notes.append(f"Rounding {'bottom' if q[0] > 0 else 'top'} (fit {r2:.0%}).")
        if "Cup and handle" in chosen:
            cup, handle = y[:-12], y[-12:]
            cx = np.arange(len(cup))
            cq = np.polyfit(cx, cup, 2)
            fitted = np.polyval(cq, cx)
            cr2 = 1 - ((cup - fitted) ** 2).sum() / max(((cup - cup.mean()) ** 2).sum(), 1e-12)
            depth = max(cup[0], cup[-1]) - cup.min()
            pull = cup[-1] - handle.min()
            if cq[0] > 0 and cr2 > 0.6 and depth > 3 * a and 0 < pull < 0.5 * depth \
                    and abs(cup[0] - cup[-1]) < 0.35 * depth:
                seg.append(("Cup", [(base + end - m + 1 + int(i), float(fitted[i])) for i in range(0, len(cup), 4)],
                            "#4f46e5"))
                notes.append(f"Cup and handle; breakout level near {max(cup[0], cup[-1]):.2f}.")
    if "Double top/bottom" in chosen:
        for name, idx, vals, col in (("Double top", highs, h, "#dc2626"), ("Double bottom", lows, l, "#16a34a")):
            if len(idx) >= 2 and abs(vals[idx[-1]] - vals[idx[-2]]) <= 0.5 * a and idx[-1] - idx[-2] > 2 * n:
                seg.append((name, [(base + i, vals[i]) for i in idx[-2:]], col))
                notes.append(f"{name} near {vals[idx[-1]]:.2f}.")
    if "Head and shoulders" in chosen:
        for name, idx, vals, sign in (("Head and shoulders", highs, h, 1), ("Inverse head and shoulders", lows, l, -1)):
            if len(idx) >= 3:
                i1, i2, i3 = idx[-3:]
                if (vals[i2] - max(sign * vals[i1], sign * vals[i3]) * sign) * sign > a \
                        and abs(vals[i1] - vals[i3]) <= a:
                    seg.append((name, [(base + i, vals[i]) for i in (i1, i2, i3)], "#9333ea"))
                    notes.append(f"{name} with head at {vals[i2]:.2f}.")
    if "Fibonacci" in chosen and highs and lows:
        recent_view = view.iloc[-100:]
        hi, lo = recent_view.High.max(), recent_view.Low.min()
        up = recent_view.High.to_numpy().argmax() > recent_view.Low.to_numpy().argmin()
        for ratio in (0, 0.236, 0.382, 0.5, 0.618, 0.786, 1):
            level = hi - (hi - lo) * ratio if up else lo + (hi - lo) * ratio
            seg.append((f"Fib {ratio}", [(base + max(0, end - 99), level), (base + end, level)], "#a16207"))
        notes.append(f"Fibonacci drawn on the {'up' if up else 'down'} swing {lo:.2f} to {hi:.2f}.")
    return seg, notes


def market_read(df):
    """Plain-language levels, SMC/ICT observations and a trade idea."""
    c, price = df.Close, float(df.Close.iloc[-1])
    a = float(atr(df, 14).iloc[-1])
    lh, ll, ph, pl = pivots(df, 5, 5)
    highs, lows = swing_points(df.tail(300), 5)
    tail = df.tail(300)
    res = sorted({round(float(tail.High.iloc[i]), 2) for i in highs if tail.High.iloc[i] > price})[:3]
    sup = sorted({round(float(tail.Low.iloc[i]), 2) for i in lows if tail.Low.iloc[i] < price}, reverse=True)[:3]
    out = {"Support and resistance": [
        f"Resistance above: {', '.join(map(str, res)) or 'none nearby (price is at recent highs)'}.",
        f"Support below: {', '.join(map(str, sup)) or 'none nearby (price is at recent lows)'}."]}
    bs, ss = sweeps(df, 5)
    sweep_lines = []
    for name, s, side in (("Sell-side (lows)", bs, "bullish"), ("Buy-side (highs)", ss, "bearish")):
        hits = np.flatnonzero(s.to_numpy()[-20:])
        sweep_lines.append(f"{name} liquidity swept {20 - 1 - hits[-1]} candles ago: {side} hint." if len(hits)
                           else f"{name} liquidity: not swept in the last 20 candles.")
    out["Liquidity"] = sweep_lines
    bu, bd, cu, cd = structure(df, 5)
    events = [(np.flatnonzero(s.to_numpy()), label) for s, label in
              ((bu, "bullish break of structure"), (bd, "bearish break of structure"),
               (cu, "bullish change of character"), (cd, "bearish change of character"))]
    events = [(idx[-1], label) for idx, label in events if len(idx)]
    smc = [f"Latest structure event: {max(events)[1]}, {len(df) - 1 - max(events)[0]} candles ago."
           if events else "No structure break yet."]
    d_low, d_high, s_low, s_high = zones(df)
    if not np.isnan(d_low.iloc[-1]):
        smc.append(f"Demand zone (order block): {d_low.iloc[-1]:.2f} to {d_high.iloc[-1]:.2f}.")
    if not np.isnan(s_high.iloc[-1]):
        smc.append(f"Supply zone (order block): {s_low.iloc[-1]:.2f} to {s_high.iloc[-1]:.2f}.")
    out["SMC"] = smc
    ict = []
    for name, mask, lo_s, hi_s in (("Bullish", bull_fvg(df), df.High.shift(2), df.Low),
                                   ("Bearish", bear_fvg(df), df.High, df.Low.shift(2))):
        hits = np.flatnonzero(mask.to_numpy())
        if len(hits):
            i = hits[-1]
            ict.append(f"{name} fair value gap {lo_s.iloc[i]:.2f} to {hi_s.iloc[i]:.2f}, "
                       f"{len(df) - 1 - i} candles ago.")
    hi50, lo50 = float(df.High.tail(50).max()), float(df.Low.tail(50).min())
    eq = (hi50 + lo50) / 2
    ict.append(f"Price is in {'premium' if price > eq else 'discount'} of the 50-candle range (mid {eq:.2f}).")
    out["ICT"] = ict
    pv = daily_floor_pivots(df).iloc[-1]
    e20, e50, e200 = (float(ema(c, n).iloc[-1]) for n in (20, 50, 200))
    out["Key technical levels"] = [
        f"Pivot {pv.P:.2f} · R1 {pv.R1:.2f} · R2 {pv.R2:.2f} · S1 {pv.S1:.2f} · S2 {pv.S2:.2f}.",
        f"EMA 20 {e20:.2f} · EMA 50 {e50:.2f} · EMA 200 {e200:.2f}.",
        f"RSI {float(rsi(c).iloc[-1]):.1f} · ATR {a:.2f} · ADX {float(dmi(df)[2].iloc[-1]):.1f}."]
    score = sum([price > e20, e20 > e50, price > e200, float(rsi(c).iloc[-1]) > 50,
                 supertrend(df)[1].iloc[-1] == 1])
    side = 1 if score >= 4 else -1 if score <= 1 else 0
    if side == 0:
        idea = ["No trade: trend measures disagree. Wait for a break of "
                f"{res[0] if res else hi50:.2f} or {sup[0] if sup else lo50:.2f}."]
    else:
        swing = float(ll.iloc[-1] if side == 1 else lh.iloc[-1])
        stop = swing - side * 0.25 * a
        if np.isnan(stop) or (price - stop) * side < 0.5 * a or (price - stop) * side > 4 * a:
            stop = price - side * 1.5 * a
        risk = abs(price - stop)
        idea = [f"{'Long' if side == 1 else 'Short'} bias ({score if side == 1 else 5 - score}/5 trend checks).",
                f"Entry about {price:.2f}, stop {stop:.2f}.",
                "Targets: " + ", ".join(f"T{k} {price + side * k * risk:.2f}" for k in (1, 2, 3)) + ".",
                "Why: price, EMAs, RSI and Supertrend mostly agree; the stop sits beyond the last swing "
                "(or 1.5 ATR). This is a rules-based read, not advice."]
    out["Recommendation"] = idea
    return out


def bins_table(df, legs, spec, count):
    """Per bin of the ratio/difference value: average and total candle return of each series."""
    _, s1, s2 = parse_spec(spec)
    data = pd.DataFrame({spec: df.Close, s1: legs[s1].Close.reindex(df.index), s2: legs[s2].Close.reindex(df.index)})
    rets = data.pct_change() * 100
    if parse_spec(spec)[0] == "diff":
        rets[spec] = data[spec].diff() / data[spec].shift().abs() * 100
    value = data[spec].shift()  # bin where the candle started, so returns follow the level
    lo, hi = float(data[spec].min()), float(data[spec].max())
    edges = np.linspace(lo, hi, int(count) + 1)
    which = np.clip(np.digitize(value, edges[1:-1]), 0, count - 1)
    which_now = int(np.clip(np.digitize([data[spec].iloc[-1]], edges[1:-1])[0], 0, count - 1))
    rows = []
    for b in range(count):
        m = (which == b) & value.notna().to_numpy()
        row = {"Bin": f"{edges[b]:.4g} to {edges[b + 1]:.4g}", "Candles": int(m.sum())}
        for col in data.columns:
            row[f"{col} avg %"] = round(float(rets[col][m].mean()), 4) if m.any() else 0.0
            row[f"{col} total %"] = round(float(rets[col][m].sum()), 2)
        rows.append(row)
    return pd.DataFrame(rows), which_now


def tab_chart(cfg):
    c1, c2, c3 = st.columns(3)
    spec = ticker_picker("ca", c1, same_as=cfg["spec"])
    tf = select("Timeframe", list(TF_PERIODS), "ca_tf", "15m", c2)
    period = select("Period", TF_PERIODS[tf][0], f"ca_per_{tf}", TF_PERIODS[tf][1], c3)
    chosen = st.multiselect("Indicators", INDICATORS, key="ca_ind")
    show_patterns = check("Show chart patterns", "ca_pat_on")
    patterns = []
    if show_patterns:
        init("ca_pats", ["Trendlines", "Triangle"])
        patterns = st.multiselect("Patterns", PATTERNS, key="ca_pats")
    draw = check("Drawing tools (lines, shapes; toolbar top-right of chart)", "ca_draw")
    if st.button("Analyse", type="primary", key="ca_run") and spec:
        try:
            st.session_state.ca = {"data": load_for(cfg, spec, tf, period), "spec": spec, "tf": tf}
        except Exception as e:
            st.error(str(e))
    res = st.session_state.get("ca")
    if not res:
        return
    data, spec = res["data"], res["spec"]
    df = data["df"]
    for w in data["warnings"]:
        st.warning(w)
    with st.expander("Indicator settings", expanded=bool(chosen)):
        over, panes = indicator_layers(df, chosen)
    bars = st.slider("Candles shown", 50, max(60, min(len(df), 2000)), min(200, max(60, len(df))), key="ca_bars")
    segments, notes = detect_patterns(df, patterns) if patterns else ([], [])
    candle_chart(df, over, segments=segments, panes=panes, bars=bars, height=650, title=f"{spec} · {res['tf']}",
                 key="ca_chart", draw=draw)
    if draw:
        st.caption("Drawings reset when the chart reloads.")
    if show_patterns and patterns:
        st.write(" ".join(notes) if notes else "None of the selected patterns found in recent candles.")
    if data["legs"]:
        leg_charts(data["legs"], "ca_leg", bars)
    if len(df) > 60:
        for title, lines in market_read(df).items():
            st.markdown(f"**{title}**")
            st.markdown("\n".join(f"- {x}" for x in lines))
    if data["legs"]:
        st.markdown("**Bins**")
        count = number("Number of bins", "ca_bins", 5, min_value=1)
        table, now = bins_table(df.iloc[data["start"]:], data["legs"], spec, count)
        styled = table.style.apply(lambda r: ["font-weight: bold; background-color: rgba(245,158,11,.25)"
                                              if r.name == now else ""] * len(r), axis=1)
        st.table(styled)
        st.caption("Returns of the candle that followed each level. The highlighted bin is where price is now.")
        downloads(table, "bins", "ca_bins_dl")


# ───────────────────────── Tab: Rule of 16 ─────────────────────────
def previous_close(symbol):
    """Close of the last completed day before today (IST)."""
    d = yf_history(symbol, period="1mo", interval="1d")
    d = d[d.index.date < pd.Timestamp.now(tz=IST).date()].dropna(subset=["Close"])
    if d.empty:
        raise ValueError(f"No daily data for {symbol}")
    return float(d.Close.iloc[-1]), d.index[-1].date()


def tab_rule16(cfg):
    st.markdown("Daily 1σ move = spot × (volatility ÷ 16) ÷ 100, because √252 ≈ 16. The annual column is "
                "spot × volatility ÷ 100.")
    c1, c2 = st.columns(2)
    init("r16_names", ["Nifty 50", "Bank Nifty", "Sensex"])
    names = c1.multiselect("Tickers", list(PRESETS), key="r16_names")
    extra = c2.text_input("Custom tickers (comma separated; a/b and a - b work)", key="r16_extra")
    specs = [PRESETS[n] for n in names] + [spec_text(x) for x in extra.split(",") if x.strip()]
    if st.button("Fetch previous close and India VIX", type="primary", key="r16_fetch"):
        rows, problems = [], []
        try:
            vix, vix_day = previous_close("^INDIAVIX")
        except Exception as e:
            vix, vix_day = 0.0, None
            problems.append(str(e))
        for spec in specs:
            try:
                kind, a, b = parse_spec(spec)
                pa, day = previous_close(a)
                spot = pa if kind == "single" else (pa / previous_close(b)[0] if kind == "ratio"
                                                    else pa - previous_close(b)[0])
                vol, source = vix, f"India VIX {vix_day}"
                if a not in INDEX_META or kind != "single":
                    h = load_data(spec, "1d", "1y", "yahoo")["df"]
                    h = h[h.index.date < pd.Timestamp.now(tz=IST).date()]
                    vol = float(np.log(h.Close.abs() / h.Close.abs().shift()).tail(20).std() * math.sqrt(252) * 100)
                    source = "20-day realised (estimate; overwrite with IV)"
                rows.append({"Ticker": spec, "Previous close": round(spot, 4), "Volatility %": round(vol, 2),
                             "Volatility source": source, "Close date": str(day)})
            except Exception as e:
                problems.append(f"{spec}: {e}")
        st.session_state.r16 = {"rows": pd.DataFrame(rows), "problems": problems,
                                "version": st.session_state.get("r16", {}).get("version", 0) + 1}
    res = st.session_state.get("r16")
    if not res or res["rows"].empty:
        for p in (res or {}).get("problems", []):
            st.warning(p)
        return
    for p in res["problems"]:
        st.warning(p)
    st.caption("Spot and volatility are editable.")
    edited = st.data_editor(res["rows"], hide_index=True, width="stretch", key=f"r16_edit_{res['version']}",
                            disabled=["Ticker", "Volatility source", "Close date"])
    out = []
    for _, r in edited.iterrows():
        spot, vol = float(r["Previous close"]), float(r["Volatility %"])
        daily, annual = spot * vol / 16 / 100, spot * vol / 100
        row = {"Ticker": r["Ticker"], "Spot": spot, "1σ day move": round(daily, 2), "1σ annual move": round(annual, 2)}
        for k in (1, 2, 3):
            row[f"-{k}σ"], row[f"+{k}σ"] = round(spot - k * daily, 2), round(spot + k * daily, 2)
        for k in (1, 2, 3):
            row[f"Annual -{k}σ"], row[f"Annual +{k}σ"] = round(spot - k * annual, 2), round(spot + k * annual, 2)
        out.append(row)
    table = pd.DataFrame(out)
    st.dataframe(table, hide_index=True, width="stretch")
    downloads(table, "rule_of_16", "r16_dl")


# ───────────────────────── Main ─────────────────────────
def main():
    st.set_page_config(page_title="AlgoDesk", layout="wide")
    st.session_state.setdefault("history", [])
    cfg = sidebar()
    st.session_state.current_cfg = cfg
    note = st.session_state.pop("applied_note", None)
    if note:
        st.toast(note)
    tabs = st.tabs(["Backtest", "Optimizer", "Live trading", "Trade history", "Signal screener", "Chart analysis",
                    "Rule of 16"])
    views = [lambda: tab_backtest(cfg), lambda: tab_optimizer(cfg), lambda: tab_live(cfg), tab_history,
             lambda: tab_screener(cfg), lambda: tab_chart(cfg), lambda: tab_rule16(cfg)]
    for tab, view in zip(tabs, views):
        with tab:
            view()


if __name__ == "__main__":
    main()
