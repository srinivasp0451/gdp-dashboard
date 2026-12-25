"""
NSE Algo Lab: research, backtest, optimise and trade NSE stocks / F&O from one Streamlit file.

Install:  pip install "streamlit>=1.40" pandas numpy plotly requests groq yfinance kiteconnect
Run:      streamlit run nse_algo_lab.py

Data roles
  * NSE MCP (mcp.nseindia.in): official, free, read-only. NSE says it is for information and
    learning, NOT real-time trading, so this app uses it only for research and backtests.
  * Yahoo Finance (yfinance): unofficial feed, for research / paper trading.
  * Zerodha Kite Connect: live data and real orders.
Educational software. Not investment advice. No strategy here is guaranteed to make money.
"""
from __future__ import annotations

import itertools
import json
import math
import os
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

IST = ZoneInfo("Asia/Kolkata")
MCP_URLS = {"NSE history (bhavcopy)": "https://mcp.nseindia.in/bhavcopy/cm/mcp",
            "NSE live snapshot (cmmkt)": "https://mcp.nseindia.in/cmmkt/mcp"}
STATE_FILE = "algo_lab_positions.json"
SEGMENTS = ["Delivery", "Intraday", "Futures", "Options"]


# ───────────────────────────── NSE MCP client ─────────────────────────────
class MCPClient:
    """Small Streamable-HTTP MCP client (JSON-RPC; handles JSON and SSE replies)."""

    def __init__(self, url: str):
        self.url, self.sid, self._id = url, None, 0
        self.http = requests.Session()
        self.protocol = "2025-06-18"
        res = self._rpc("initialize", {"protocolVersion": self.protocol, "capabilities": {},
                                       "clientInfo": {"name": "nse-algo-lab", "version": "1.0"}})
        self.protocol = res.get("protocolVersion", self.protocol)
        self._rpc("notifications/initialized", notify=True)

    def _rpc(self, method, params=None, notify=False):
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self._id += 1
            body["id"] = self._id
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
                   "MCP-Protocol-Version": self.protocol}
        if self.sid:
            headers["Mcp-Session-Id"] = self.sid
        with self.http.post(self.url, json=body, headers=headers, timeout=45, stream=True) as r:
            r.raise_for_status()
            self.sid = r.headers.get("mcp-session-id", self.sid)
            if notify:
                return None
            if "text/event-stream" in r.headers.get("content-type", ""):
                msg, buf = None, []
                for raw in r.iter_lines():
                    line = raw.decode("utf-8")
                    if line.startswith("data:"):
                        buf.append(line[5:].strip())
                    elif not line and buf:
                        cand, buf = json.loads("\n".join(buf)), []
                        if cand.get("id") == body["id"]:
                            msg = cand
                            break
                if msg is None:
                    raise RuntimeError("MCP stream ended without a reply")
            else:
                msg = r.json()
        if "error" in msg:
            raise RuntimeError(f"MCP error: {msg['error'].get('message')}")
        return msg.get("result", {})

    def tools(self):
        out, cursor = [], None
        while True:
            res = self._rpc("tools/list", {"cursor": cursor} if cursor else {})
            out += res.get("tools", [])
            cursor = res.get("nextCursor")
            if not cursor:
                return out

    def call(self, name, args):
        res = self._rpc("tools/call", {"name": name, "arguments": args})
        text = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        if res.get("isError"):
            raise RuntimeError(text or "tool failed")
        return res.get("structuredContent") or text


def _as_json(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def _find(obj, pred):
    """Depth-first search of nested JSON for the first value satisfying pred."""
    obj = _as_json(obj)
    if pred(obj):
        return obj
    for child in (obj.values() if isinstance(obj, dict) else obj if isinstance(obj, list) else []):
        hit = _find(child, pred)
        if hit is not None:
            return hit
    return None


def _norm_key(k):
    return "".join(ch for ch in str(k).lower() if ch.isalnum())


def normalise_ohlc(records) -> pd.DataFrame:
    aliases = {
        "date": ["date", "tradedate", "traddt", "timestamp", "datetime", "time"],
        "open": ["open", "openprice", "opnpric"], "high": ["high", "highprice", "hghpric"],
        "low": ["low", "lowprice", "lwpric"], "close": ["close", "closeprice", "clspric"],
        "volume": ["volume", "totaltradedquantity", "tottrdqty", "ttltradgvol", "tradedvolume", "qty"],
    }
    raw = pd.DataFrame(records)
    cols = {_norm_key(c): c for c in raw.columns}
    out = {}
    for name, names in aliases.items():
        src = next((cols[n] for n in names if n in cols), None)
        if src is None and name != "volume":
            raise ValueError(f"No '{name}' column. Columns received: {list(raw.columns)}")
        out[name] = raw[src] if src is not None else 0
    df = pd.DataFrame(out)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert(IST).dt.tz_localize(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).set_index("date").sort_index()
    return df[~df.index.duplicated(keep="last")]


@st.cache_data(ttl=3600, show_spinner="Reading history from NSE MCP…")
def mcp_history(symbol: str, days: int) -> pd.DataFrame:
    client = MCPClient(MCP_URLS["NSE history (bhavcopy)"])
    tool = next((t for t in client.tools() if t["name"] == "get_stock_history"), None)
    if not tool:
        raise RuntimeError("get_stock_history is not offered by the server")
    props = tool.get("inputSchema", {}).get("properties", {})
    sym_key = next((k for k in props if "symbol" in k.lower()), "symbol")
    end_key = next((k for k in props if _norm_key(k) == "enddate"), "endDate")
    cutoff = pd.Timestamp(date.today() - timedelta(days=days))
    frames, end, seen = [], None, set()
    for _ in range(25):  # server returns at most ~3 months per call
        args = {sym_key: symbol.upper()}
        if end:
            args[end_key] = end
        res = client.call(tool["name"], args)
        rows = _find(res, lambda v: isinstance(v, list) and v and isinstance(v[0], dict)
                     and any("close" in _norm_key(k) for k in v[0]))
        if not rows:
            if not frames:
                raise RuntimeError(f"Unrecognised reply: {str(res)[:300]}")
            break
        frames.append(normalise_ohlc(rows))
        holder = _find(res, lambda v: isinstance(v, dict) and "next_end_date" in v)
        end = holder["next_end_date"] if holder else None
        if not end or end in seen or frames[-1].index.min() <= cutoff:
            break
        seen.add(end)
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="last")].loc[cutoff:]


# ───────────────────────────── other data sources ─────────────────────────
@st.cache_data(ttl=300, show_spinner="Downloading from Yahoo Finance…")
def yahoo_history(symbol: str, interval: str, days: int) -> pd.DataFrame:
    import yfinance as yf
    ticker = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK"}.get(symbol.upper(), symbol.upper() + ".NS")
    cap = {"5m": 59, "15m": 59, "60m": 729}.get(interval, days)
    df = yf.Ticker(ticker).history(period=f"{min(days, cap)}d", interval=interval, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"Yahoo returned nothing for {ticker}")
    if df.index.tz is not None:
        df.index = df.index.tz_convert(IST).tz_localize(None)
    df.columns = [c.lower() for c in df.columns]
    return df[["open", "high", "low", "close", "volume"]].dropna()


@st.cache_data
def demo_history(symbol: str, interval: str, days: int) -> pd.DataFrame:
    """Random walk. Only for trying the UI; results mean nothing."""
    rng = np.random.default_rng(sum(map(ord, symbol)))
    bdays = pd.bdate_range(end=date.today(), periods=max(int(days * 5 / 7), 60))
    if interval == "1d":
        idx, vol = bdays, 0.015
    else:
        m = int(interval[:-1])
        idx = pd.DatetimeIndex([d + pd.Timedelta(minutes=555 + k) for d in bdays[-120:]
                                for k in range(0, 375, m)])
        vol = 0.015 / math.sqrt(375 / m)
    close = 1000 * np.exp(np.cumsum(rng.normal(0.0001, vol, len(idx))))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, vol / 5, len(idx)))
    wick = np.abs(rng.normal(0, vol / 2, len(idx)))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + wick),
                         "low": np.minimum(open_, close) * (1 - wick), "close": close,
                         "volume": rng.integers(1e4, 1e6, len(idx))}, index=idx)


def kite_history(kite, token: int, interval: str, days: int) -> pd.DataFrame:
    name = {"1d": "day", "5m": "5minute", "15m": "15minute", "60m": "60minute"}[interval]
    cap = {"1d": 1999, "5m": 99, "15m": 199, "60m": 399}[interval]
    now = datetime.now(IST).replace(tzinfo=None)
    rows = kite.historical_data(token, now - timedelta(days=min(days, cap)), now, name)
    if not rows:
        raise RuntimeError("Kite returned no candles")
    return normalise_ohlc(rows)


@st.cache_data(ttl=3600)
def kite_instruments(_kite, exchange: str) -> pd.DataFrame:
    return pd.DataFrame(_kite.instruments(exchange))


def kite_token(kite, symbol: str) -> int:
    name = {"NIFTY": "NIFTY 50", "BANKNIFTY": "NIFTY BANK"}.get(symbol, symbol)
    ins = kite_instruments(kite, "NSE")
    hit = ins[ins.tradingsymbol == name]
    if hit.empty:
        raise ValueError(f"{symbol} not found in Kite NSE instruments")
    return int(hit.iloc[0].instrument_token)


def split_warnings(df: pd.DataFrame):
    """Overnight gaps this large usually mean an unadjusted split/bonus."""
    gap = df.open / df.close.shift() - 1
    return df.index[gap.abs() > 0.25]


# ───────────────────────────── indicators & strategies ────────────────────
def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def cross_up(a, b):
    return (a > b) & (a.shift() <= b.shift())


def cross_dn(a, b):
    return (a < b) & (a.shift() >= b.shift())


def to_signal(long, short):
    return pd.Series(np.where(long, 1, np.where(short, -1, 0)), index=long.index)


def s_ema(df, fast, slow):
    f, s = ema(df.close, fast), ema(df.close, slow)
    return to_signal(cross_up(f, s), cross_dn(f, s))


def s_supertrend(df, period, mult):
    a, mid = atr(df, period), (df.high + df.low) / 2
    ub, lb = (mid + mult * a).to_numpy(copy=True), (mid - mult * a).to_numpy(copy=True)
    c, trend = df.close.to_numpy(), np.zeros(len(df))
    for i in range(1, len(df)):
        if np.isnan(ub[i - 1]):
            continue
        if not (ub[i] < ub[i - 1] or c[i - 1] > ub[i - 1]):
            ub[i] = ub[i - 1]
        if not (lb[i] > lb[i - 1] or c[i - 1] < lb[i - 1]):
            lb[i] = lb[i - 1]
        trend[i] = 1 if c[i] > ub[i - 1] else -1 if c[i] < lb[i - 1] else (trend[i - 1] or 1)
    t = pd.Series(trend, index=df.index)
    return to_signal((t == 1) & (t.shift() == -1), (t == -1) & (t.shift() == 1))


def s_rsi(df, period, lower):
    r = rsi(df.close, period)
    lo, hi = pd.Series(lower, df.index), pd.Series(100 - lower, df.index)
    return to_signal(cross_up(r, lo), cross_dn(r, hi))


def s_bollinger(df, period, dev):
    m, sd = df.close.rolling(period).mean(), df.close.rolling(period).std()
    return to_signal(cross_up(df.close, m - dev * sd), cross_dn(df.close, m + dev * sd))


def s_donchian(df, period):
    hi, lo = df.high.rolling(period).max().shift(), df.low.rolling(period).min().shift()
    return to_signal((df.close > hi) & (df.close.shift() <= hi.shift()),
                     (df.close < lo) & (df.close.shift() >= lo.shift()))


def s_macd(df, fast, slow):
    m = ema(df.close, fast) - ema(df.close, slow)
    sig = m.ewm(span=9, adjust=False).mean()
    return to_signal(cross_up(m, sig), cross_dn(m, sig))


def s_orb(df, bars):
    day = df.index.normalize()
    n = df.groupby(day).cumcount()
    hi = df.high.where(n < bars).groupby(day).cummax().groupby(day).ffill()
    lo = df.low.where(n < bars).groupby(day).cummin().groupby(day).ffill()
    up, dn = (n >= bars) & (df.close > hi), (n >= bars) & (df.close < lo)
    return to_signal(up & (up.groupby(day).cumsum() == 1), dn & (dn.groupby(day).cumsum() == 1))


def s_vwap(df, trend_ema):
    day = df.index.normalize()
    tp = (df.high + df.low + df.close) / 3
    vol = df.volume.replace(0, 1)
    vwap = (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()
    e = ema(df.close, trend_ema)
    return to_signal(cross_up(df.close, vwap) & (df.close > e), cross_dn(df.close, vwap) & (df.close < e))


STRATEGIES = {  # name: (function, parameter grid, intraday only)
    "EMA crossover": (s_ema, {"fast": [9, 12, 20], "slow": [26, 50]}, False),
    "Supertrend": (s_supertrend, {"period": [7, 10, 14], "mult": [2.0, 3.0]}, False),
    "RSI reversal": (s_rsi, {"period": [7, 14], "lower": [25, 30, 35]}, False),
    "Bollinger reversion": (s_bollinger, {"period": [20, 30], "dev": [2.0, 2.5]}, False),
    "Donchian breakout": (s_donchian, {"period": [10, 20, 55]}, False),
    "MACD": (s_macd, {"fast": [8, 12], "slow": [21, 26]}, False),
    "Opening range breakout": (s_orb, {"bars": [1, 2, 4]}, True),
    "VWAP trend": (s_vwap, {"trend_ema": [20, 50]}, True),
}


# ───────────────────────────── costs, options, backtest ───────────────────
def charges(segment, buy_value, sell_value, cfg):
    """Indian statutory charges + brokerage for one round trip. Verify against your contract note."""
    turnover = buy_value + sell_value
    stt = {"Delivery": 0.001 * turnover, "Intraday": 0.00025 * sell_value,
           "Futures": 0.0005 * sell_value, "Options": 0.0015 * sell_value}[segment]
    stamp = {"Delivery": 0.00015, "Intraday": 0.00003, "Futures": 0.00002, "Options": 0.00003}[segment] * buy_value
    txn = cfg["txn_pct"][segment] / 100 * turnover
    if segment == "Delivery":
        brokerage = 0.0
    elif segment == "Options":
        brokerage = 2 * cfg["brokerage"]
    else:
        brokerage = min(cfg["brokerage"], 0.0003 * buy_value) + min(cfg["brokerage"], 0.0003 * sell_value)
    sebi = turnover * 1e-6
    return stt + stamp + txn + brokerage + sebi + 0.18 * (brokerage + txn + sebi)


def bs_price(spot, strike, years, vol, call, rate=0.065):
    if years <= 1e-6 or vol <= 0:
        return max(spot - strike, 0) if call else max(strike - spot, 0)
    d1 = (math.log(spot / strike) + (rate + vol * vol / 2) * years) / (vol * math.sqrt(years))
    d2 = d1 - vol * math.sqrt(years)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    disc = strike * math.exp(-rate * years)
    return spot * N(d1) - disc * N(d2) if call else disc * N(-d2) - spot * N(-d1)


def backtest(df, sig, cfg):
    """Signal on bar close, fill next bar open. If stop and target share a bar, stop wins."""
    seg, intraday = cfg["segment"], cfg["segment"] == "Intraday"
    bar = df.index.to_series().diff().median() if len(df) > 1 else pd.Timedelta("1D")
    daily_bars = bar >= pd.Timedelta("20h")
    day_trade = intraday or (cfg.get("fno_intraday", False) and not daily_bars)
    o, h, l, c = (df[k].to_numpy(float) for k in ["open", "high", "low", "close"])
    a, s, idx = atr(df).to_numpy(), sig.to_numpy(), df.index
    daily_close = df.close.groupby(df.index.normalize()).last()
    vol_d = daily_close.pct_change().rolling(20).std().shift() * math.sqrt(252) * cfg["iv_mult"]
    vol = vol_d.reindex(df.index.normalize()).to_numpy()
    slip = cfg["slippage_bps"] / 1e4
    lot = cfg["lot"] if seg in ("Futures", "Options") else 1
    cash, pos, trades, curve = float(cfg["capital"]), None, [], []
    sq = cfg["square_off"]

    def premium(p, spot, ts):
        elapsed = (ts - p["time"]).total_seconds() / 86400
        return bs_price(spot, p["strike"], max(cfg["dte"] - elapsed, 0) / 365, p["vol"], p["dir"] == 1)

    def close_out(i, spot, reason):
        nonlocal cash, pos
        d, q = pos["dir"], pos["qty"]
        if seg == "Options":
            exit_px = premium(pos, spot, idx[i]) * (1 - cfg["option_slip_pct"] / 100)
            buy, sell = pos["entry"] * q, exit_px * q
            gross = sell - buy
        else:
            exit_px = spot * (1 - d * slip)
            buy, sell = (pos["entry"] * q, exit_px * q) if d == 1 else (exit_px * q, pos["entry"] * q)
            gross = sell - buy
        cost = charges(seg, buy, sell, cfg)
        pnl = gross - cost
        cash += pnl
        trades.append({"entry_time": pos["time"], "exit_time": idx[i], "side": "LONG" if d == 1 else "SHORT",
                       "qty": q, "entry": pos["entry"], "exit": exit_px, "charges": cost, "pnl": pnl,
                       "R": pnl / pos["risk"], "reason": reason})
        pos = None

    for i in range(1, len(df)):
        ts = idx[i]
        late = day_trade and not daily_bars and (ts + bar).time() >= sq
        day_end = day_trade and (i + 1 == len(df) or idx[i + 1].date() != ts.date())
        if pos and s[i - 1] == -pos["dir"]:
            close_out(i, o[i], "reverse signal")
        d = int(s[i - 1])
        allowed = d != 0 and not (seg == "Delivery" and d < 0) and not late
        if day_trade and idx[i - 1].date() != ts.date():
            allowed = False  # do not carry yesterday's last signal into today
        if not pos and allowed and a[i - 1] > 0 and cash > 0:
            dist = a[i - 1] * cfg["atr_mult"]
            entry_u = o[i] * (1 + d * slip)
            stop, target = entry_u - d * dist, entry_u + d * dist * cfg["rr"]
            risk_budget = cash * cfg["risk_pct"] / 100
            p = {"dir": d, "stop": stop, "target": target, "time": ts, "i": i}
            if seg == "Options":
                v = vol[i]
                if not np.isnan(v) and v > 0:
                    p.update(vol=v, strike=entry_u)
                    prem = premium(p, entry_u, ts) * (1 + cfg["option_slip_pct"] / 100)
                    unit_risk = max(prem - premium(p, stop, ts), prem * 0.1)
                    lots = int(min(risk_budget / (unit_risk * lot), cash * 0.98 / (prem * lot))) if prem > 0 else 0
                    if lots:
                        p.update(entry=prem, qty=lots * lot, risk=unit_risk * lots * lot)
                        pos = p
            else:
                margin = {"Delivery": 1.0, "Intraday": cfg["intraday_margin"], "Futures": cfg["fut_margin"]}[seg]
                units = min(risk_budget / dist, cash * 0.98 / (entry_u * margin))
                qty = int(units // lot) * lot
                if qty > 0:
                    p.update(entry=entry_u, qty=qty, risk=dist * qty)
                    pos = p
        if pos:
            d, stop, tgt = pos["dir"], pos["stop"], pos["target"]
            if d * (o[i] - stop) <= 0:
                close_out(i, o[i], "gap through stop")
            elif (l[i] <= stop) if d == 1 else (h[i] >= stop):
                close_out(i, stop, "stop")
            elif d * (o[i] - tgt) >= 0:
                close_out(i, o[i], "gap through target")
            elif (h[i] >= tgt) if d == 1 else (l[i] <= tgt):
                close_out(i, tgt, "target")
            elif late or day_end:
                close_out(i, c[i], "square-off")
            elif seg == "Options" and (ts - pos["time"]).days >= cfg["dte"]:
                close_out(i, c[i], "expiry")
        mtm = 0.0
        if pos:
            px = premium(pos, c[i], ts) if seg == "Options" else c[i]
            mtm = (px - pos["entry"]) * pos["qty"] * (1 if seg == "Options" else pos["dir"])
        curve.append((ts, cash + mtm))
    if pos:
        close_out(len(df) - 1, c[-1], "end of data")
        curve[-1] = (idx[-1], cash)
    equity = pd.Series(dict(curve), dtype=float)
    return pd.DataFrame(trades), equity


def metrics(trades, equity, capital):
    if equity.empty:
        return {"Trades": 0, "Return %": 0.0, "CAGR %": 0.0, "Max DD %": 0.0, "Sharpe": 0.0,
                "Win %": 0.0, "Profit factor": 0.0, "Expectancy R": 0.0, "Avg win/loss": 0.0, "Charges ₹": 0.0}
    daily = equity.groupby(equity.index.normalize()).last()
    rets = daily.div(daily.shift().fillna(capital)) - 1
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    total = equity.iloc[-1] / capital - 1
    peak = equity.cummax().clip(lower=capital)
    wins = trades.pnl[trades.pnl > 0] if len(trades) else pd.Series(dtype=float)
    losses = trades.pnl[trades.pnl <= 0] if len(trades) else pd.Series(dtype=float)
    return {
        "Trades": len(trades), "Return %": round(total * 100, 2),
        "CAGR %": round(((1 + total) ** (1 / years) - 1) * 100, 2) if years >= 1 and total > -1 else np.nan,
        "Max DD %": round((equity / peak - 1).min() * 100, 2),
        "Sharpe": round(rets.mean() / rets.std() * math.sqrt(252), 2) if rets.std() > 0 else 0.0,
        "Win %": round(len(wins) / len(trades) * 100, 1) if len(trades) else 0.0,
        "Profit factor": round(min(wins.sum() / -losses.sum(), 99), 2) if losses.sum() < 0 else (99 if len(wins) else 0),
        "Expectancy R": round(trades.R.mean(), 3) if len(trades) else 0.0,
        "Avg win/loss": round(wins.mean() / -losses.mean(), 2) if len(wins) and losses.sum() < 0 else 0.0,
        "Charges ₹": round(trades.charges.sum()) if len(trades) else 0,
    }


def score(m, objective, min_trades):
    if m["Trades"] < min_trades:
        return -1e9
    if objective == "Return / drawdown":
        return m["Return %"] / max(abs(m["Max DD %"]), 1)
    if objective == "Sharpe":
        return m["Sharpe"]
    return m["Expectancy R"] * math.sqrt(m["Trades"])


def optimise(df, names, cfg, rr_list, atr_list, objective, min_trades, progress=None):
    """Choose parameters on the first 70% only, then report the untouched last 30%."""
    cut = int(len(df) * 0.7)
    jobs = []
    for name in names:
        fn, grid, intra = STRATEGIES[name]
        if intra and (df.index.to_series().diff().median() >= pd.Timedelta("20h")):
            continue
        for combo in itertools.product(*grid.values()):
            jobs.append((name, fn, dict(zip(grid, combo))))
    total, done, best = len(jobs), 0, {}
    for name, fn, params in jobs:
        sig = fn(df, **params)
        for rr, am in itertools.product(rr_list, atr_list):
            c = {**cfg, "rr": rr, "atr_mult": am}
            m = metrics(*backtest(df.iloc[:cut], sig.iloc[:cut], c), c["capital"])
            sc = score(m, objective, min_trades)
            if sc > best.get(name, (-math.inf,))[0]:
                best[name] = (sc, params, rr, am, m, sig)
        done += 1
        if progress:
            progress.progress(done / total, f"{name}: {done}/{total} parameter sets")
    rows = []
    for name, (sc, params, rr, am, train, sig) in best.items():
        c = {**cfg, "rr": rr, "atr_mult": am}
        test = metrics(*backtest(df.iloc[cut:], sig.iloc[cut:], c), c["capital"])
        ok = sc > -1e9 and train["Expectancy R"] > 0 and test["Expectancy R"] > 0 and test["Trades"] >= max(5, min_trades // 3)
        rows.append({"Strategy": name, "Params": json.dumps(params), "RR": rr, "ATR×": am,
                     "Train score": round(sc, 2) if sc > -1e9 else None,
                     "Train return %": train["Return %"], "Train trades": train["Trades"],
                     "Test return %": test["Return %"], "Test trades": test["Trades"],
                     "Test expectancy R": test["Expectancy R"], "Test max DD %": test["Max DD %"],
                     "Holds out-of-sample": "✅" if ok else "❌"})
    return pd.DataFrame(rows)


# ───────────────────────────── Groq assistant ─────────────────────────────
def groq_client():
    from groq import Groq
    if not st.session_state.get("groq_key"):
        st.info("Enter your Groq API key in the sidebar to use the AI features.")
        st.stop()
    return Groq(api_key=st.session_state.groq_key)


def agent_answer(question, model):
    """Groq tool-calling loop over both NSE MCP servers (read-only)."""
    client, specs, route = groq_client(), [], {}
    wanted = {"get_stock_history", "get_52_week_high_low", "moving_average", "get_volume_analysis",
              "compare_stocks", "get_top_movers", "get_market_breadth", "get_corporate_actions",
              "search_symbols", "cm_get_stock_quote", "cm_get_live_gainers", "cm_get_live_losers"}
    for url in MCP_URLS.values():
        mcp = MCPClient(url)
        for t in mcp.tools():
            if t["name"] in wanted:
                route[t["name"]] = mcp
                specs.append({"type": "function", "function": {
                    "name": t["name"], "description": (t.get("description") or "")[:160],
                    "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}}})
    msgs = [{"role": "system", "content":
             f"You are an NSE research assistant. Today is {date.today()}. Use tools for every market number. "
             "History is unadjusted for splits; live data is delayed. Never promise returns."},
            {"role": "user", "content": question}]
    used = []
    for turn in range(5):
        kw = {"tools": specs, "tool_choice": "auto" if turn < 4 else "none"} if specs else {}
        msg = client.chat.completions.create(model=model, messages=msgs, max_completion_tokens=1500, **kw).choices[0].message
        if not msg.tool_calls:
            return msg.content, used
        msgs.append({"role": "assistant", "content": msg.content or "",
                     "tool_calls": [t.model_dump() for t in msg.tool_calls]})
        for tc in msg.tool_calls:
            try:
                out = route[tc.function.name].call(tc.function.name, json.loads(tc.function.arguments or "{}"))
                out = out if isinstance(out, str) else json.dumps(out)
            except Exception as e:  # report to the model so it can correct itself
                out = f"ERROR: {e}"
            used.append(f"{tc.function.name}({tc.function.arguments})")
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out[:3500]})
    return "Stopped: too many tool calls.", used


# ───────────────────────────── order management ───────────────────────────
def load_positions():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def save_positions(p):
    with open(STATE_FILE + ".tmp", "w") as f:
        json.dump(p, f, indent=1, default=str)
    os.replace(STATE_FILE + ".tmp", STATE_FILE)


def tick_round(x, tick):
    return round(round(x / tick) * tick, 2)


def marketable(side, ltp, tick):
    """Limit price 0.5% through the market, so it behaves like a capped market order."""
    return tick_round(ltp * (1.005 if side == "BUY" else 0.995), tick)


def last_price(kite, pos):
    if kite:
        key = f"{pos['exchange']}:{pos['tsym']}"
        return kite.ltp(key)[key]["last_price"]
    yahoo_history.clear()
    return float(yahoo_history(pos["symbol"], "5m", 5).close.iloc[-1])


def order_state(kite, oid):
    return kite.order_history(oid)[-1]


def finish(p, price, why):
    d = 1 if p["side"] == "BUY" else -1
    p.update(status="CLOSED", exit=price, note=why, pnl=round((price - p["entry"]) * d * p["qty"], 2),
             closed=str(datetime.now(IST).date()))


def manage(p, kite, force=False):
    """Advance one position through PENDING → OPEN → CLOSED."""
    if p["status"] in ("CLOSED", "ATTENTION"):
        return
    now = datetime.now(IST)
    is_open = now.weekday() < 5 and time(9, 15) <= now.time() <= time(15, 40)
    exit_side = "SELL" if p["side"] == "BUY" else "BUY"
    d = 1 if p["side"] == "BUY" else -1
    today = str(now.date())
    sq_due = p["product"] == "MIS" and (now.time() >= time.fromisoformat(p["square_off"]) or today > p["opened"])

    if p["mode"] == "paper":
        if not is_open and not force:
            return
        px = last_price(None if p["segment"] in ("Delivery", "Intraday") and not kite else kite, p)
        p["ltp"] = px
        if p["status"] == "PENDING":
            if force or sq_due:
                p.update(status="CLOSED", note="entry cancelled", pnl=0, closed=str(now.date()))
            elif d * (px - p["entry"]) <= 0:
                p.update(status="OPEN", entry=px)
        elif p["status"] == "OPEN":
            why = ("manual exit" if force else "stop" if d * (px - p["stop"]) <= 0
                   else "target" if d * (px - p["target"]) >= 0 else "square-off" if sq_due else None)
            if why:
                finish(p, px, why)
        return

    if kite is None or not is_open:
        return
    if today > p["opened"] and (p["status"] == "PENDING" or p["product"] == "MIS"):
        p.update(status="ATTENTION", note="Day order or MIS position from an earlier session. Check Kite.")
        return
    if p.get("exit_id") and p.get("exit_day") != today:  # day orders expire overnight
        held = sum(x["quantity"] for x in kite.positions()["net"]
                   if x["tradingsymbol"] == p["tsym"] and x["product"] == p["product"])
        if p["product"] != "NRML" or held != p["qty"] * (1 if p["side"] == "BUY" else -1):
            p.update(status="ATTENTION", note="Exit order expired and holdings do not match. Check Kite.")
            return
        p["exit_id"] = None  # position still held: place a fresh stop below
    px = last_price(kite, p)
    p["ltp"] = px
    if p["status"] == "PENDING":
        o = order_state(kite, p["entry_id"])
        if o["status"] in ("COMPLETE", "REJECTED", "CANCELLED"):
            if o.get("filled_quantity", 0) > 0:
                p.update(status="OPEN", qty=o["filled_quantity"], entry=o["average_price"])
            else:
                p.update(status="CLOSED", note=f"entry {o['status']}: {o.get('status_message')}", pnl=0,
                         closed=str(now.date()))
        elif force or sq_due:
            kite.cancel_order("regular", p["entry_id"])
        if p["status"] != "OPEN":
            return

    if p["product"] == "CNC":  # delivery: exchange-side OCO GTT holds stop + target
        if force:
            if p.get("gtt_id") and not p.get("exit_id"):
                kite.delete_gtt(p["gtt_id"])
                p["gtt_id"] = None
        elif not p.get("gtt_id") and not p.get("exit_id"):
            legs = [{"transaction_type": "SELL", "quantity": p["qty"], "order_type": "LIMIT", "product": "CNC",
                     "price": tick_round(x * 0.995, p["tick"])} for x in (p["stop"], p["target"])]
            try:
                res = kite.place_gtt(trigger_type=kite.GTT_TYPE_OCO, tradingsymbol=p["tsym"], exchange=p["exchange"],
                                     trigger_values=[p["stop"], p["target"]], last_price=px, orders=legs)
                p["gtt_id"] = res["trigger_id"]
            except Exception as e:  # never retry blindly: that could duplicate the order
                p.update(status="ATTENTION", note=f"GTT not confirmed: {e}. CHECK KITE; position may be unprotected.")
            return
        elif p.get("gtt_id"):
            status = kite.get_gtt(p["gtt_id"])["status"]
            if status != "active":
                p.update(status="ATTENTION", note=f"GTT is '{status}'. Confirm the fill in Kite.")
            return

    if p.get("exit_id"):
        o = order_state(kite, p["exit_id"])
        if o["status"] == "COMPLETE":
            finish(p, o["average_price"], p.get("exit_reason", "stop"))
            return
        if o["status"] in ("REJECTED", "CANCELLED"):
            p.update(status="ATTENTION",
                     note=f"Exit order {o['status']}: {o.get('status_message')}. CHECK KITE NOW; position may be unprotected.")
            return
        stuck_stop = o["status"] == "OPEN" and d * (px - p["stop"]) <= 0
        reason = "manual exit" if force else "square-off" if sq_due else "target" if d * (px - p["target"]) >= 0 else None
        if reason or stuck_stop:
            kite.modify_order("regular", p["exit_id"], order_type="LIMIT", price=marketable(exit_side, px, p["tick"]))
            p["exit_reason"] = reason or "stop"
    else:
        args = dict(variety="regular", exchange=p["exchange"], tradingsymbol=p["tsym"], transaction_type=exit_side,
                    quantity=p["qty"], product=p["product"], tag="algolab")
        if force or sq_due or d * (px - p["stop"]) <= 0 or d * (px - p["target"]) >= 0:
            args.update(order_type="LIMIT", price=marketable(exit_side, px, p["tick"]))
            p["exit_reason"] = "manual exit" if force else "exit rule"
        else:
            args.update(order_type="SL", trigger_price=p["stop"],
                        price=tick_round(p["stop"] * (1 - 0.005 * d), p["tick"]))
        try:
            p["exit_id"], p["exit_day"] = kite.place_order(**args), today
        except Exception as e:  # never retry blindly: that could duplicate the order
            p.update(status="ATTENTION", note=f"Exit order not confirmed: {e}. CHECK KITE; position may be unprotected.")


def resolve_instrument(kite, symbol, segment, direction, spot):
    if segment in ("Delivery", "Intraday"):
        ins = kite_instruments(kite, "NSE")
        row = ins[ins.tradingsymbol == symbol].iloc[0]
        return "NSE", symbol, 1, float(row.tick_size)
    ins = kite_instruments(kite, "NFO")
    kind = "FUT" if segment == "Futures" else ("CE" if direction == 1 else "PE")
    x = ins[(ins["name"] == symbol) & (ins.instrument_type == kind)].copy()
    x["expiry"] = pd.to_datetime(x.expiry)
    x = x[x.expiry.dt.date > date.today()]  # skip expiry-day contracts
    if x.empty:
        raise ValueError(f"No {kind} contract for {symbol}")
    x = x[x.expiry == x.expiry.min()]
    row = x.iloc[0] if kind == "FUT" else x.loc[(x.strike - spot).abs().idxmin()]
    return "NFO", row.tradingsymbol, int(row.lot_size), float(row.tick_size)


# ───────────────────────────── UI ─────────────────────────────────────────
def sidebar():
    sb = st.sidebar
    sb.title("⚙️ Setup")
    st.session_state.groq_key = sb.text_input("Groq API key", type="password", help="console.groq.com → API Keys")
    model = "openai/gpt-oss-120b"
    if st.session_state.groq_key:
        try:
            ids = sorted(m.id for m in groq_client().models.list().data
                         if not any(x in m.id for x in ("whisper", "guard", "tts", "orpheus")))
            model = sb.selectbox("Groq model", ids, index=ids.index(model) if model in ids else 0)
            sb.success("Groq connected")
        except Exception as e:
            sb.error(f"Groq: {e}")

    with sb.expander("Zerodha Kite (needed for live orders)"):
        key = st.text_input("API key", type="password")
        secret = st.text_input("API secret", type="password")
        if key:
            st.markdown(f"[Log in to Kite](https://kite.zerodha.com/connect/login?v=3&api_key={key}), "
                        "then copy `request_token` from the redirect URL.")
        rt = st.text_input("request_token")
        if st.button("Connect Kite") and key and secret and rt:
            try:
                from kiteconnect import KiteConnect
                k = KiteConnect(api_key=key)
                k.set_access_token(k.generate_session(rt, secret)["access_token"])
                st.session_state.kite = k
            except Exception as e:
                st.error(str(e))
        if st.session_state.get("kite"):
            st.success("Kite connected")

    sb.subheader("Market")
    segment = sb.selectbox("Segment", SEGMENTS)
    symbol = sb.text_input("Symbol", "RELIANCE").strip().upper()
    source = sb.selectbox("Data source", ["Yahoo Finance", "NSE MCP (daily)", "Kite", "CSV upload", "Demo (random)"])
    interval = sb.selectbox("Candle", ["5m", "15m", "60m"] if segment == "Intraday" else ["1d", "60m", "15m", "5m"])
    days = sb.slider("History (days)", 30, 1800, 59 if interval in ("5m", "15m") else 730)
    upload = sb.file_uploader("CSV: date, open, high, low, close, volume", type="csv") if source == "CSV upload" else None

    sb.subheader("Risk")
    capital = sb.number_input("Capital ₹", 10_000, 100_000_000, 500_000, 10_000)
    risk = sb.slider("Risk per trade %", 0.1, 5.0, 1.0, 0.1)
    rr = sb.slider("Reward : risk", 1.0, 5.0, 2.0, 0.25)
    am = sb.slider("Stop = ATR ×", 0.5, 5.0, 1.5, 0.25)
    lot = sb.number_input("F&O lot size (check NSE)", 1, 100_000, 500) if segment in ("Futures", "Options") else 1
    fno_day = sb.checkbox("F&O: square off same day") if segment in ("Futures", "Options") else False
    with sb.expander("Costs & assumptions"):
        brokerage = st.number_input("Brokerage ₹/order", 0.0, 100.0, 20.0)
        slippage = st.number_input("Slippage (bps)", 0.0, 100.0, 5.0)
        txn = st.number_input("Exchange txn % of turnover", 0.0, 1.0,
                              {"Delivery": 0.00307, "Intraday": 0.00307, "Futures": 0.00183, "Options": 0.03553}[segment],
                              format="%.5f", key=f"txn_{segment}")
        sq = st.time_input("Intraday square-off", time(14, 55) if segment == "Intraday" else time(15, 15), key=f"sq_{segment}")
        intra_m = st.number_input("Intraday margin fraction", 0.2, 1.0, 0.2)
        fut_m = st.number_input("Futures margin fraction", 0.05, 1.0, 0.2)
        dte = st.number_input("Option days to expiry", 1, 90, 20)
        iv = st.number_input("IV = realised vol ×", 0.5, 3.0, 1.15)
        opt_slip = st.number_input("Option slippage %", 0.0, 10.0, 0.5)
    cfg = dict(segment=segment, capital=capital, risk_pct=risk, rr=rr, atr_mult=am, lot=int(lot),
               brokerage=brokerage, slippage_bps=slippage, txn_pct={segment: txn}, square_off=sq,
               intraday_margin=intra_m, fut_margin=fut_m, dte=dte, iv_mult=iv, option_slip_pct=opt_slip,
               fno_intraday=fno_day)
    return model, symbol, source, interval, days, upload, cfg


def get_data(symbol, source, interval, days, upload):
    if source == "Yahoo Finance":
        return yahoo_history(symbol, interval, days)
    if source == "NSE MCP (daily)":
        if interval != "1d":
            raise ValueError("NSE MCP history is end-of-day only. Choose 1d, or another source.")
        return mcp_history(symbol, days)
    if source == "Kite":
        if not st.session_state.get("kite"):
            raise ValueError("Connect Kite first (sidebar).")
        return kite_history(st.session_state.kite, kite_token(st.session_state.kite, symbol), interval, days)
    if source == "CSV upload":
        if upload is None:
            raise ValueError("Upload a CSV in the sidebar.")
        upload.seek(0)
        return normalise_ohlc(pd.read_csv(upload))
    return demo_history(symbol, interval, days)


def usable(df):
    names = [n for n, v in STRATEGIES.items() if not v[2]]
    if df.index.to_series().diff().median() < pd.Timedelta("20h"):
        names = list(STRATEGIES)
    return names


def tab_backtest(df, cfg, symbol, model):
    name = st.selectbox("Strategy", usable(df))
    fn, grid, _ = STRATEGIES[name]
    cols = st.columns(len(grid))
    params = {k: col.selectbox(k, v, key=f"{name}{k}") for col, (k, v) in zip(cols, grid.items())}
    sig = fn(df, **params)
    trades, equity = backtest(df, sig, cfg)
    m = metrics(trades, equity, cfg["capital"])
    items = list(m.items())
    for row in (items[:5], items[5:]):
        for col, (k, v) in zip(st.columns(5), row):
            col.metric(k, "n/a" if pd.isna(v) else v)
    hold = (df.close.iloc[-1] / df.close.iloc[0] - 1) * 100
    st.caption(f"Buy & hold over the same window: {hold:.2f}% (before costs).")
    if m["Trades"] < 30:
        st.warning("Fewer than 30 trades: too small a sample to trust these numbers.")

    fig = go.Figure(go.Candlestick(x=df.index.astype(str), open=df.open, high=df.high, low=df.low,
                                   close=df.close, name=symbol))
    for side, mark, val in (("Buy signal", "triangle-up", 1), ("Sell signal", "triangle-down", -1)):
        pts = df[sig == val]
        fig.add_scatter(x=pts.index.astype(str), y=pts.close, mode="markers", name=side,
                        marker=dict(symbol=mark, size=10))
    fig.update_layout(height=450, xaxis=dict(type="category", nticks=8, rangeslider_visible=False))
    st.plotly_chart(fig)
    st.subheader("Equity curve")
    st.line_chart(equity)
    if len(trades):
        st.dataframe(trades.round(2))
        st.download_button("Download trades CSV", trades.to_csv(index=False), f"{symbol}_{name}.csv")
    if st.button("🤖 Ask Groq to critique this backtest"):
        prompt = (f"Critique this backtest sceptically: sample size, drawdown, costs, overfitting, what to test next. "
                  f"{symbol}, {cfg['segment']}, {name} {params}, RR {cfg['rr']}, metrics {m}, buy-hold {hold:.1f}%")
        try:
            res = groq_client().chat.completions.create(model=model, max_completion_tokens=1200,
                                                         messages=[{"role": "user", "content": prompt}])
            st.markdown(res.choices[0].message.content)
        except Exception as e:
            st.error(f"Groq: {e}")


def tab_optimise(df, cfg, symbol, source, interval, days, upload):
    st.write("Parameters are picked on the first 70% of the data and judged on the last 30%.")
    names = st.multiselect("Strategies", usable(df), usable(df))
    rrs = st.multiselect("Reward:risk values", [1.0, 1.5, 2.0, 2.5, 3.0, 4.0], [1.5, 2.0, 3.0])
    ams = st.multiselect("ATR stop values", [1.0, 1.5, 2.0, 3.0], [1.5, 2.0])
    objective = st.selectbox("Rank by", ["Expectancy × √trades", "Return / drawdown", "Sharpe"])
    min_tr = st.slider("Minimum training trades", 3, 100, 15)
    extra = st.text_input("Scan more symbols (comma separated)", "")
    if st.button("Run optimiser", type="primary") and names and rrs and ams:
        symbols = [symbol] + [s.strip().upper() for s in extra.split(",") if s.strip() and s.strip().upper() != symbol]
        bar, out = st.progress(0.0), []
        for sym in symbols:
            try:
                data = df if sym == symbol else get_data(sym, source, interval, days, upload)
                res = optimise(data, names, cfg, rrs, ams, objective, min_tr, bar)
                res.insert(0, "Symbol", sym)
                out.append(res)
            except Exception as e:
                st.error(f"{sym}: {e}")
        bar.empty()
        if out:
            st.session_state.opt = pd.concat(out).sort_values("Train score", ascending=False, na_position="last")
    if "opt" in st.session_state:
        st.dataframe(st.session_state.opt, hide_index=True)
        st.caption("Ranked by training score. Testing many combinations produces lucky winners, even ✅ rows. "
                   "Paper trade before risking money, and do not re-tune against the test period.")


def tab_live(df, cfg, symbol, source, interval):
    kite = st.session_state.get("kite")
    seg = cfg["segment"]
    mode = st.radio("Mode", ["Paper", "LIVE (real money)"], horizontal=True)
    live = mode.startswith("LIVE")
    if live and not kite:
        st.error("Connect Kite in the sidebar to trade live.")
    if live:
        st.warning("Since April 2026 brokers accept API orders only from your registered static IP. "
                   "Confirm with Zerodha that you are eligible. Keep exactly ONE tab open: it places stops, manages targets "
                   "and square-off. Delivery exits need DDPI/eDIS authorisation. Close F&O before expiry yourself. "
                   "The daily loss limit blocks new entries; it does not close open positions.")
    positions = load_positions()

    c1, c2, c3 = st.columns(3)
    max_orders = c1.number_input("Max entries per day", 1, 50, 5)
    max_loss = c2.number_input("Daily loss limit ₹", 500, 10_000_000, int(cfg["capital"] * 0.02))
    max_value = c3.number_input("Max order value ₹", 1000, 100_000_000, int(cfg["capital"]))

    name = st.selectbox("Live strategy", usable(df), key="live_name")
    fn, grid, _ = STRATEGIES[name]
    cols = st.columns(len(grid))
    params = {k: col.selectbox(k, v, key=f"live_{name}{k}") for col, (k, v) in zip(cols, grid.items())}

    if st.button("Check for signal"):
        st.session_state.pop("ticket", None)
        try:
            if live and source != "Kite":
                raise ValueError("Live mode needs Data source = Kite.")
            if source not in ("Kite", "Yahoo Finance"):
                raise ValueError("Signals need current data: choose Kite or Yahoo Finance.")
            if source == "Yahoo Finance":
                yahoo_history.clear()
            data = get_data(symbol, source, interval, 59 if interval in ("5m", "15m") else 400, None)
            now = datetime.now(IST).replace(tzinfo=None)
            if interval == "1d":  # drop today's candle while it is still forming
                if data.index[-1].date() == now.date() and now.time() < time(15, 40):
                    data = data.iloc[:-1]
                stale = (now.date() - data.index[-1].date()).days > 4
            else:
                length = timedelta(minutes=int(interval[:-1]))
                data = data[data.index + length <= now]
                stale = now - (data.index[-1] + length) > length
            direction = int(fn(data, **params).iloc[-1])
            st.write(f"Last closed candle: **{data.index[-1]}**, close ₹{data.close.iloc[-1]:,.2f}")
            if stale:
                st.warning("Data is stale (market closed or feed delayed). No order ticket.")
            elif direction == 0 or (seg == "Delivery" and direction < 0):
                st.info("No actionable signal on this candle.")
            elif seg in ("Futures", "Options") and not kite:
                st.warning("F&O tickets need Kite for contract, lot size and price.")
            else:
                spot, a = float(data.close.iloc[-1]), float(atr(data).iloc[-1])
                if kite:
                    exch, tsym, lot, tick = resolve_instrument(kite, symbol, seg, direction, spot)
                    px = kite.ltp(f"{exch}:{tsym}")[f"{exch}:{tsym}"]["last_price"]
                else:
                    exch, tsym, lot, tick, px = "NSE", symbol, 1, 0.05, spot
                side = "SELL" if direction < 0 and seg != "Options" else "BUY"
                d = 1 if side == "BUY" else -1
                dist = a * cfg["atr_mult"]
                if seg == "Options":  # long premium only; ATM delta ≈ 0.5
                    dist = min(dist * 0.5, px * 0.5)
                entry = marketable(side, px, tick)
                margin = {"Delivery": 1, "Intraday": cfg["intraday_margin"], "Futures": cfg["fut_margin"], "Options": 1}[seg]
                units = min(cfg["capital"] * cfg["risk_pct"] / 100 / dist, cfg["capital"] / (entry * margin),
                            max_value / entry)
                qty = int(units // lot) * lot
                if qty <= 0:
                    st.warning(f"Risk or order-value limit is too small for one unit/lot ({lot}). No trade.")
                else:
                    st.session_state.ticket = dict(
                        symbol=symbol, segment=seg, mode="live" if live else "paper", exchange=exch, tsym=tsym,
                        side=side, qty=qty, entry=entry, stop=tick_round(entry - d * dist, tick),
                        target=tick_round(entry + d * dist * cfg["rr"], tick), tick=tick,
                        product="CNC" if seg == "Delivery" else "MIS" if seg == "Intraday" or cfg["fno_intraday"] else "NRML",
                        square_off=cfg["square_off"].strftime("%H:%M"), strategy=name, made=datetime.now(IST).isoformat())
        except Exception as e:
            st.error(str(e))

    t = st.session_state.get("ticket")
    if t and t["symbol"] == symbol and t["segment"] == seg and (t["mode"] == "live") == live:
        st.subheader("Order ticket")
        st.table(pd.DataFrame([{k: t[k] for k in ["tsym", "side", "qty", "entry", "stop", "target", "product"]}]))
        st.write(f"Risk ≈ ₹{abs(t['entry'] - t['stop']) * t['qty']:,.0f} (gaps and slippage can make it larger).")
        confirm = st.text_input("Type CONFIRM to send a real order") if live else "CONFIRM"
        if st.button("Place entry order", type="primary"):
            today = str(datetime.now(IST).date())
            now = datetime.now(IST)
            day = [p for p in positions if p["mode"] == t["mode"]
                   and (p.get("closed") == today or p["status"] != "CLOSED")]
            pnl = sum(p.get("pnl", 0) if p["status"] == "CLOSED" else
                      (p.get("ltp", p["entry"]) - p["entry"]) * p["qty"] * (1 if p["side"] == "BUY" else -1) for p in day)
            problems = [msg for bad, msg in [
                (confirm != "CONFIRM", "Type CONFIRM exactly."),
                (st.session_state.get("killed", False), "Kill switch is on."),
                ((now - datetime.fromisoformat(t["made"])).total_seconds() > 90, "Ticket expired. Check the signal again."),
                (sum(p["opened"] == today and p["mode"] == t["mode"] for p in positions) >= max_orders, "Daily entry limit reached."),
                (pnl <= -max_loss, "Daily loss limit reached."),
                (any(p["tsym"] == t["tsym"] and p["mode"] == t["mode"] and p["status"] != "CLOSED" for p in positions),
                 "A position in this instrument is already active."),
                (live and (now.weekday() >= 5 or not time(9, 15) <= now.time() < time(15, 15)), "Outside entry hours."),
                (t["product"] != "CNC" and now.time() >= cfg["square_off"], "Past square-off time."),
            ] if bad]
            if problems:
                st.error(" ".join(problems))
            else:
                p = {**t, "status": "PENDING", "opened": today}
                try:
                    if live:
                        p["entry_id"] = kite.place_order(
                            variety="regular", exchange=p["exchange"], tradingsymbol=p["tsym"],
                            transaction_type=p["side"], quantity=p["qty"], product=p["product"],
                            order_type="LIMIT", price=p["entry"], tag="algolab")
                    st.success("Entry recorded; the monitor below will manage it.")
                except Exception as e:
                    p.update(status="ATTENTION", note=f"Order result unknown: {e}. Check the Kite order book.")
                    st.error(p["note"])
                positions.append(p)
                save_positions(positions)
                st.session_state.pop("ticket")

    monitor()


@st.fragment(run_every=15)
def monitor():
    st.subheader("Position monitor (refreshes every 15 s)")
    kite, positions = st.session_state.get("kite"), load_positions()
    kill = st.button("🛑 KILL SWITCH: cancel entries and exit everything")
    if kill:
        st.session_state.killed = True
    for i, p in enumerate(positions):
        try:
            manage(p, kite, force=st.session_state.get("killed", False))
        except Exception as e:
            st.error(f"{p['tsym']}: {e}")
        if p["status"] == "ATTENTION":
            st.error(f"{p['tsym']}: {p['note']}")
            if st.button("I have checked the broker; mark closed", key=f"ack{i}"):
                p.update(status="CLOSED", closed=str(datetime.now(IST).date()))
                p.setdefault("pnl", 0)
        save_positions(positions)
    if st.session_state.get("killed"):
        st.warning("Kill switch is on.")
        if st.button("Reset kill switch"):
            st.session_state.killed = False
    if positions:
        st.dataframe(pd.DataFrame(positions).reindex(
            columns=["mode", "tsym", "side", "qty", "entry", "stop", "target", "ltp", "status", "pnl", "note"]),
            hide_index=True)
    else:
        st.caption("No positions yet.")


def tab_assistant(model):
    st.write("Ask about NSE data. Groq picks the NSE MCP tools. Research only; it cannot place orders.")
    q = st.text_area("Question", "Compare RELIANCE, TCS and INFY over the last 3 months.")
    if st.button("Ask"):
        try:
            with st.spinner("Working…"):
                answer, used = agent_answer(q, model)
            st.markdown(answer or "(empty reply)")
            with st.expander("Tools used"):
                st.code("\n".join(used) or "none")
        except Exception as e:
            st.error(f"{e}\n\nA 429 means the Groq rate limit; wait or ask something narrower.")


def main():
    st.set_page_config("NSE Algo Lab", "📈", layout="wide")
    st.title("📈 NSE Algo Lab")
    model, symbol, source, interval, days, upload, cfg = sidebar()
    st.caption("Educational tool, not investment advice. Backtests do not predict future returns.")
    df = None
    try:
        df = get_data(symbol, source, interval, days, upload)
        if len(df) < 80:
            st.error(f"Only {len(df)} candles; need at least 80. Increase history.")
            df = None
    except Exception as e:
        st.error(f"Data: {e}")
    if df is not None:
        if source == "Demo (random)":
            st.warning("Demo data is random noise. Use it only to try the screens.")
        gaps = split_warnings(df)
        if len(gaps):
            st.warning(f"Price gaps over 25% on {', '.join(str(g.date()) for g in gaps[:5])}: likely an unadjusted "
                       "split/bonus. Results are unreliable.")
            if st.checkbox("Use only data after the last such gap", True):
                df = df.loc[gaps[-1]:]
                if len(df) < 80:
                    st.error("Too little data after the gap.")
                    df = None
    if df is not None and cfg["segment"] in ("Futures", "Options"):
        st.info("F&O backtests use the underlying's price. Futures ignore basis and rollover; option prices are "
                "Black-Scholes estimates from realised volatility, not traded premiums.")

    bt, op, lv, ai = st.tabs(["Backtest", "Optimise / find best", "Paper & live", "AI + NSE MCP"])
    if df is not None:
        with bt:
            tab_backtest(df, cfg, symbol, model)
        with op:
            tab_optimise(df, cfg, symbol, source, interval, days, upload)
    with lv:
        if df is not None:
            tab_live(df, cfg, symbol, source, interval)
        else:
            monitor()  # open positions stay managed even if data loading fails
    with ai:
        tab_assistant(model)


if __name__ == "__main__":
    main()
