# ============================================================
# Yahoo Finance direct REST client — bypasses the yfinance
# Python library which gets blocked on Vercel serverless IPs.
# Uses Yahoo's undocumented but stable v8/v10 JSON endpoints.
# ============================================================

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
import time
from urllib.parse import quote as url_quote
from utils.cache import cache_ttl

_CRUMB_LOCK = threading.RLock()
_THREAD_LOCAL = threading.local()
_TICKER_RE = re.compile(r"^[\^A-Za-z0-9&.=\-]{1,24}$")

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://finance.yahoo.com/",
}


def _safe_ticker(ticker: str) -> str:
    clean = (ticker or "").strip()
    if not clean or not _TICKER_RE.match(clean):
        return ""
    return url_quote(clean, safe="^.")


def _get_session() -> requests.Session:
    """Returns a thread-local requests.Session with pooled HTTP keep-alive connections."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(_DEFAULT_HEADERS)
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        if _CRUMB_COOKIES:
            sess.cookies.update(_CRUMB_COOKIES)
        _THREAD_LOCAL.session = sess
    return sess


_CHART_URL  = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
_QUOTE_URL  = "https://query1.finance.yahoo.com/v10/finance/quoteSummary/{ticker}"


def _get(url, params=None, retries=2):
    """Lock-free per-thread pooled GET with fast retry backoff."""
    sess = _get_session()
    for attempt in range(retries + 1):
        try:
            r = sess.get(url, params=params, timeout=10)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429 and attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                return None
        except Exception:
            if attempt < retries:
                time.sleep(0.3 * (attempt + 1))
    return None


@cache_ttl(seconds=300)
def get_history(ticker: str, period: str = None, interval: str = "1d", start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    Returns OHLCV DataFrame for the given ticker.
    period:   1d 5d 1mo 3mo 6mo 1y 2y 5y
    interval: 1m 5m 15m 1h 1d 1wk 1mo
    start_date: YYYY-MM-DD string
    end_date: YYYY-MM-DD string
    """
    params = {"interval": interval, "includeAdjustedClose": "true"}
    if start_date and end_date:
        try:
            # Parse YYYY-MM-DD strings to epoch timestamps
            dt_start = datetime.strptime(start_date, "%Y-%m-%d")
            dt_end = datetime.strptime(end_date, "%Y-%m-%d")
            params["period1"] = int(dt_start.replace(tzinfo=timezone.utc).timestamp())
            params["period2"] = int(dt_end.replace(tzinfo=timezone.utc).timestamp())
        except Exception:
            if period:
                params["range"] = period
            else:
                params["range"] = "1y"
    else:
        if period:
            params["range"] = period
        else:
            params["range"] = "1y"

    safe_tk = _safe_ticker(ticker)
    if not safe_tk:
        return pd.DataFrame()
    data = _get(
        _CHART_URL.format(ticker=safe_tk),
        params=params,
    )
    if not data:
        return pd.DataFrame()

    try:
        result = data["chart"]["result"]
        if not result:
            return pd.DataFrame()
        r = result[0]
        timestamps = r.get("timestamp", [])
        quote = r["indicators"]["quote"][0]
        adjclose_list = r["indicators"].get("adjclose", [{}])
        adjclose = adjclose_list[0].get("adjclose", []) if adjclose_list else []

        # Use the instrument's exchange timezone so US sessions never split at IST midnight
        t_upper = (ticker or "").upper()
        is_indian_sym = t_upper.endswith((".NS", ".BO")) or t_upper in ("^NSEI", "^BSESN", "^NSEBANK", "^CNXIT")
        meta_tz = (r.get("meta") or {}).get("exchangeTimezoneName")
        target_tz = "Asia/Kolkata" if is_indian_sym else (meta_tz or "America/New_York")
        try:
            idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(target_tz)
        except Exception:
            idx = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Kolkata" if is_indian_sym else "America/New_York")

        df = pd.DataFrame({
            "Open":   quote.get("open",   []),
            "High":   quote.get("high",   []),
            "Low":    quote.get("low",    []),
            "Close":  quote.get("close",  []),
            "Volume": quote.get("volume", []),
        }, index=idx)

        if adjclose:
            df["Adj Close"] = adjclose

        df.index.name = "Date"
        df.dropna(subset=["Close"], inplace=True)
        return df
    except Exception:
        return pd.DataFrame()


@cache_ttl(seconds=3600)
def get_ticker_inception_metadata(ticker: str) -> dict:
    """
    Returns asset listing inception metadata and total historical trading span.
    Extracts firstTradeDate from Yahoo Finance chart metadata and computes:
    - first_trade_date: YYYY-MM-DD
    - first_trade_date_formatted: e.g. '13 Nov 2024'
    - first_trade_timestamp: epoch
    - calendar_age_days: integer
    - calendar_age_human: e.g. '11 months', '1.4 years', '18 years'
    - total_trading_sessions_recorded: integer
    - is_newly_listed: bool (true if listed <= 2 years ago)
    """
    ticker_clean = ticker.strip().upper()
    safe_tk = _safe_ticker(ticker_clean)
    data = _get(
        _CHART_URL.format(ticker=safe_tk),
        params={"interval": "1d", "range": "max"},
    ) if safe_tk else None
    if not data or "chart" not in data or not data["chart"].get("result"):
        return {
            "ticker": ticker_clean,
            "first_trade_date": None,
            "first_trade_date_formatted": "Unknown",
            "calendar_age_days": 0,
            "calendar_age_human": "Unknown",
            "total_trading_sessions_recorded": 0,
            "is_newly_listed": False,
        }

    try:
        r = data["chart"]["result"][0]
        meta = r.get("meta", {})
        first_trade_ts = meta.get("firstTradeDate")
        timestamps = r.get("timestamp", [])

        if not first_trade_ts and timestamps:
            first_trade_ts = timestamps[0]

        if not first_trade_ts:
            return {
                "ticker": ticker_clean,
                "first_trade_date": None,
                "first_trade_date_formatted": "Unknown",
                "calendar_age_days": 0,
                "calendar_age_human": "Unknown",
                "total_trading_sessions_recorded": len(timestamps) if timestamps else 0,
                "is_newly_listed": False,
            }

        now_utc = datetime.now(timezone.utc)
        dt_first = datetime.fromtimestamp(first_trade_ts, timezone.utc)
        age_delta = now_utc - dt_first
        age_days = max(1, age_delta.days)

        if age_days < 30:
            age_human = f"{age_days} days"
        elif age_days < 365:
            months = round(age_days / 30.44, 1)
            age_human = f"{months} months"
        else:
            years = round(age_days / 365.25, 1)
            age_human = f"{years} years"

        total_sessions = len(timestamps) if timestamps else 0

        return {
            "ticker": ticker_clean,
            "first_trade_date": dt_first.strftime("%Y-%m-%d"),
            "first_trade_date_formatted": dt_first.strftime("%d %b %Y"),
            "first_trade_timestamp": first_trade_ts,
            "calendar_age_days": age_days,
            "calendar_age_human": age_human,
            "total_trading_sessions_recorded": total_sessions,
            "is_newly_listed": age_days <= 730,  # <= 2 years
            "currency": meta.get("currency", "INR" if (ticker_clean.endswith(".NS") or ticker_clean.endswith(".BO")) else "USD"),
        }
    except Exception as exc:
        return {
            "ticker": ticker_clean,
            "first_trade_date": None,
            "first_trade_date_formatted": "Unknown",
            "calendar_age_days": 0,
            "calendar_age_human": "Unknown",
            "total_trading_sessions_recorded": 0,
            "is_newly_listed": False,
        }


@cache_ttl(seconds=60)
def get_quote(ticker: str) -> dict:
    """
    Returns a live price snapshot dict using the chart meta endpoint.
    Fields: price, prevClose, dayHigh, dayLow, volume, marketCap,
            change, changePct, timestamp
    """
    safe_tk = _safe_ticker(ticker)
    if not safe_tk:
        return {}
    data = _get(
        _CHART_URL.format(ticker=safe_tk),
        params={"interval": "1d", "range": "2d"},
    )
    if not data:
        return {}

    try:
        result = data["chart"]["result"]
        if not result:
            return {}
        meta = result[0]["meta"]

        price      = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        day_high   = meta.get("regularMarketDayHigh")
        day_low    = meta.get("regularMarketDayLow")
        volume     = meta.get("regularMarketVolume")
        mkt_cap    = meta.get("marketCap")

        # Extract regular market open (from meta or quote indicators)
        open_val = meta.get("regularMarketOpen")
        if open_val is None:
            quotes = result[0].get("indicators", {}).get("quote", [{}])[0]
            opens = [x for x in quotes.get("open", []) if x is not None]
            if opens:
                open_val = opens[-1]

        change = change_pct = None
        if price and prev_close and prev_close != 0:
            change     = round(price - prev_close, 2)
            change_pct = round((price - prev_close) / prev_close * 100, 2)

        gmtoffset = meta.get("gmtoffset")
        market_time = meta.get("regularMarketTime")
        price_date_str = ""
        if market_time is not None:
            if gmtoffset is not None:
                tz = timezone(timedelta(seconds=gmtoffset))
                dt = datetime.fromtimestamp(market_time, tz)
            else:
                dt = datetime.fromtimestamp(market_time, timezone.utc)
            tz_name = meta.get("timezone", "")
            price_date_str = dt.strftime("%Y-%m-%d %H:%M:%S") + (f" {tz_name}" if tz_name else "")

        curr_code = meta.get("currency")
        is_in = ticker.endswith(".NS") or ticker.endswith(".BO") or curr_code == "INR"
        curr_sym = "₹" if is_in else ("$" if curr_code == "USD" else (curr_code or "$"))

        return {
            "price":      round(price, 2) if price else None,
            "open":       round(open_val, 2) if open_val is not None else None,
            "prevClose":  round(prev_close, 2) if prev_close else None,
            "dayHigh":    round(day_high, 2) if day_high else None,
            "dayLow":     round(day_low, 2) if day_low else None,
            "volume":     int(volume) if volume else None,
            "marketCap":  mkt_cap,
            "change":     change,
            "changePct":  change_pct,
            "timestamp":  datetime.now().strftime("%H:%M:%S"),
            "price_date": price_date_str,
            "regularMarketTime": market_time,
            "longName":   meta.get("longName"),
            "fiftyTwoWeekHigh": meta.get("fiftyTwoWeekHigh"),
            "fiftyTwoWeekLow":  meta.get("fiftyTwoWeekLow"),
            "currency":   curr_code,
            "currency_symbol": curr_sym,
            "asset_type": get_asset_type(ticker),
        }
    except Exception:
        return {}


_CRUMB = None
_CRUMB_COOKIES = None


def _ensure_crumb():
    global _CRUMB, _CRUMB_COOKIES
    with _CRUMB_LOCK:
        if _CRUMB is not None:
            sess = _get_session()
            if _CRUMB_COOKIES:
                sess.cookies.update(_CRUMB_COOKIES)
            return _CRUMB
        try:
            sess = _get_session()
            sess.get("https://fc.yahoo.com", headers={"Accept": "*/*"}, timeout=8)
            r = sess.get("https://query2.finance.yahoo.com/v1/test/getcrumb", headers={"Accept": "*/*"}, timeout=8)
            if r.status_code == 200:
                _CRUMB = r.text.strip()
                _CRUMB_COOKIES = sess.cookies.get_dict()
                return _CRUMB
        except Exception as e:
            print(f"Failed to fetch Yahoo Finance crumb: {e}")
        return None


@cache_ttl(seconds=3600)
def get_info(ticker: str) -> dict:
    """
    Returns fundamental info via quoteSummary (price + defaultKeyStatistics
    + financialData modules).
    """
    global _CRUMB
    safe_tk = _safe_ticker(ticker)
    if not safe_tk:
        return {}
    crumb = _ensure_crumb()
    params = {"modules": "price,defaultKeyStatistics,financialData,summaryDetail,assetProfile"}
    if crumb:
        params["crumb"] = crumb

    data = _get(
        _QUOTE_URL.format(ticker=safe_tk),
        params=params,
    )

    # If unauthorized, try resetting crumb and retrying once
    if not data:
        with _CRUMB_LOCK:
            _CRUMB = None
        crumb = _ensure_crumb()
        if crumb:
            params["crumb"] = crumb
            data = _get(
                _QUOTE_URL.format(ticker=safe_tk),
                params=params,
            )

    if not data:
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            inf = t.info
            if inf and len(inf) > 5:
                return inf
        except Exception:
            pass
        return {}

    try:
        res = data.get("quoteSummary", {}).get("result", [])
        if not res:
            try:
                import yfinance as yf
                t = yf.Ticker(ticker)
                inf = t.info
                if inf and len(inf) > 5:
                    return inf
            except Exception:
                pass
            return {}

        out = {}
        for module in res[0].values():
            if isinstance(module, dict):
                for k, v in module.items():
                    if isinstance(v, dict) and "raw" in v:
                        out[k] = v["raw"]
                    elif not isinstance(v, dict):
                        out[k] = v
        return out
    except Exception:
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            inf = t.info
            if inf and len(inf) > 5:
                return inf
        except Exception:
            pass
        return {}


# ─────────────────────────────────────────────────────────────
# Asset type detection — ETF, EQUITY, INDEX
# ─────────────────────────────────────────────────────────────
_GLOBAL_ETFS = frozenset({
    "SPY", "QQQ", "VOO", "IVV", "VTI", "IWM", "DIA", "GLD", "SLV",
    "ARKK", "SMH", "XLF", "XLE", "XLK", "EEM", "VEA", "VWO", "SCHD",
    "TLT", "IEF", "SHY", "XBI", "IBB", "VNQ", "VIG", "VYM",
})

_ETF_PATTERNS = (
    "BEES", "MON100", "MONQ50", "MAFANG", "CPSEETF", "GOLDETF",
    "SILVETF", "ITBEES", "BANKBEES", "LIQUIDBEES", "SILVERBEES",
    "JUNIORBEES", "SETFNN50", "KOTAKNV20", "MID150BEES", "HDFCNIFTY",
    "ICICINIFTY", "NIFTYETF", "KOTAKBKETF", "Q50", "NV20",
)

_ASSET_TYPE_CACHE: Dict[str, str] = {}
_TICKER_ASSET_MAP: Optional[Dict[str, str]] = None
_ASSET_MAP_LOCK = threading.Lock()


def _get_ticker_asset_map() -> Dict[str, str]:
    """Lazily builds an O(1) symbol -> asset_type lookup from TICKER_LIST."""
    global _TICKER_ASSET_MAP
    if _TICKER_ASSET_MAP is not None:
        return _TICKER_ASSET_MAP
    with _ASSET_MAP_LOCK:
        if _TICKER_ASSET_MAP is not None:
            return _TICKER_ASSET_MAP
        mapping: Dict[str, str] = {}
        try:
            from services.ticker_manager import TICKER_LIST
            for entry in TICKER_LIST:
                sym = (entry.get("symbol") or "").upper()
                if not sym:
                    continue
                t_val = (entry.get("type") or "").upper()
                s_val = (entry.get("sector") or "").upper()
                name_val = f" {(entry.get('name') or '').upper()} "
                if (
                    "ETF" in t_val
                    or s_val == "ETF"
                    or " ETF " in name_val
                    or " BEES " in name_val
                ):
                    mapping[sym] = "ETF"
                elif t_val == "INDEX" or sym.startswith("^"):
                    mapping[sym] = "INDEX"
                else:
                    mapping[sym] = "EQUITY"
        except Exception:
            pass
        _TICKER_ASSET_MAP = mapping
        return _TICKER_ASSET_MAP


def get_asset_type(ticker: str, info: Optional[Dict] = None) -> str:
    """
    Returns 'ETF', 'EQUITY', 'INDEX', or 'MUTUALFUND'.
    Accurately identifies ETFs for both global markets (quoteType=='ETF')
    and Indian markets (where NSE/BSE lists ETFs under quoteType=='EQUITY').
    Fast-paths ^ indices, known ETF patterns/sets, and the in-memory TICKER_LIST
    catalog before falling back to Yahoo Finance get_info() (or caller-supplied info).
    """
    t = ticker.strip().upper()
    if t.startswith("^"):
        return "INDEX"

    cached = _ASSET_TYPE_CACHE.get(t)
    if cached is not None:
        return cached

    clean_t = t.replace(".NS", "").replace(".BO", "")
    if clean_t in _GLOBAL_ETFS or t in _GLOBAL_ETFS:
        _ASSET_TYPE_CACHE[t] = "ETF"
        return "ETF"

    if any(p in t for p in _ETF_PATTERNS) or t.endswith("ETF.NS") or t.endswith("ETF.BO"):
        _ASSET_TYPE_CACHE[t] = "ETF"
        return "ETF"

    catalog_hit = _get_ticker_asset_map().get(t)
    if catalog_hit is not None:
        _ASSET_TYPE_CACHE[t] = catalog_hit
        return catalog_hit

    if info is None:
        info = get_info(ticker) or {}
    qt = (info.get("quoteType") or "").upper()
    if qt == "ETF":
        _ASSET_TYPE_CACHE[t] = "ETF"
        return "ETF"
    if qt == "INDEX":
        _ASSET_TYPE_CACHE[t] = "INDEX"
        return "INDEX"
    if qt == "MUTUALFUND":
        _ASSET_TYPE_CACHE[t] = "MUTUALFUND"
        return "MUTUALFUND"

    # Check longName / shortName for ETF indicators (e.g. "Nippon India ETF Nifty 50 BeES")
    names = [info.get("longName") or "", info.get("shortName") or ""]
    for name in names:
        upper_name = f" {name.upper()} "
        if " ETF " in upper_name or upper_name.endswith(" ETF ") or " BEES " in upper_name:
            _ASSET_TYPE_CACHE[t] = "ETF"
            return "ETF"

    if qt in ("EQUITY", "STOCK"):
        _ASSET_TYPE_CACHE[t] = "EQUITY"
        return "EQUITY"

    return "EQUITY"


# Curated metadata fallback for top Indian ETFs where Yahoo Finance lacks fundProfile/fundPerformance
_INDIAN_ETF_META_FALLBACK = {
    'NIFTYBEES.NS': {
        'total_assets': 3.1e11,          # ~₹31,000 Cr
        'expense_ratio': 0.0004,         # 0.04%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'Large Cap Index ETF',
        'inception_date': '2001-12-28',
    },
    'BANKBEES.NS': {
        'total_assets': 1.2e11,          # ~₹12,000 Cr
        'expense_ratio': 0.0016,         # 0.16%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'Banking Sector ETF',
        'inception_date': '2004-05-27',
    },
    'GOLDBEES.NS': {
        'total_assets': 1.15e11,         # ~₹11,500 Cr
        'expense_ratio': 0.0079,         # 0.79%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'Commodity Gold ETF',
        'inception_date': '2007-03-08',
    },
    'SILVERBEES.NS': {
        'total_assets': 3.2e10,          # ~₹3,200 Cr
        'expense_ratio': 0.0053,         # 0.53%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'Commodity Silver ETF',
        'inception_date': '2022-01-13',
    },
    'JUNIORBEES.NS': {
        'total_assets': 4.8e10,          # ~₹4,800 Cr
        'expense_ratio': 0.0012,         # 0.12%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'Next 50 Index ETF',
        'inception_date': '2003-02-21',
    },
    'MON100.NS': {
        'total_assets': 7.5e10,          # ~₹7,500 Cr
        'expense_ratio': 0.0058,         # 0.58%
        'fund_family': 'Motilal Oswal Mutual Fund',
        'category': 'International US Tech ETF',
        'inception_date': '2011-03-29',
    },
    'MAFANG.NS': {
        'total_assets': 2.4e10,          # ~₹2,400 Cr
        'expense_ratio': 0.0064,         # 0.64%
        'fund_family': 'Mirae Asset Mutual Fund',
        'category': 'International US FANG+ ETF',
        'inception_date': '2021-05-06',
    },
    'MONQ50.NS': {
        'total_assets': 1.1e10,          # ~₹1,100 Cr
        'expense_ratio': 0.0050,         # 0.50%
        'fund_family': 'Motilal Oswal Mutual Fund',
        'category': 'International US Nasdaq Q-50 ETF',
        'inception_date': '2021-12-28',
    },
    'CPSEETF.NS': {
        'total_assets': 4.1e11,          # ~₹41,000 Cr
        'expense_ratio': 0.0005,         # 0.05%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'PSU / Dividend ETF',
        'inception_date': '2014-03-28',
    },
    'ITBEES.NS': {
        'total_assets': 2.6e10,          # ~₹2,600 Cr
        'expense_ratio': 0.0022,         # 0.22%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'IT Sector ETF',
        'inception_date': '2020-06-19',
    },
    'LIQUIDBEES.NS': {
        'total_assets': 1.5e11,          # ~₹15,000 Cr
        'expense_ratio': 0.0069,         # 0.69%
        'fund_family': 'Nippon India Mutual Fund',
        'category': 'Liquid / Money Market ETF',
        'inception_date': '2003-07-08',
    },
    'SETFNN50.NS': {
        'total_assets': 2.1e10,          # ~₹2,100 Cr
        'expense_ratio': 0.0015,         # 0.15%
        'fund_family': 'SBI Mutual Fund',
        'category': 'Next 50 Index ETF',
        'inception_date': '2016-09-21',
    },
    'KOTAKNV20.NS': {
        'total_assets': 1.8e9,           # ~₹180 Cr
        'expense_ratio': 0.0014,         # 0.14%
        'fund_family': 'Kotak Mahindra Mutual Fund',
        'category': 'Smart Beta Nifty 50 Value 20 ETF',
        'inception_date': '2015-12-14',
    },
}


def get_etf_meta(ticker: str) -> dict:
    """
    Returns ETF-specific metadata fields from Yahoo Finance.
    Works alongside get_info() — uses the same cache.
    Fields: AUM (totalAssets), ytdReturn, 3Y/5Y avg return,
            expense ratio (annualReportExpenseRatio), fund inception date.
    Provides curated fallback for prominent Indian ETFs where Yahoo Finance
    omits mutual fund/ETF detail modules.
    Returns empty dict for non-ETF tickers or when data unavailable.
    """
    if get_asset_type(ticker) != "ETF":
        return {}

    info = get_info(ticker)
    if not info:
        return {}

    def _safe(val):
        try:
            f = float(val)
            import math
            return None if (math.isnan(f) or math.isinf(f)) else f
        except (TypeError, ValueError):
            return None

    # Inception date
    inception_ts = info.get("fundInceptionDate")
    inception_date = None
    if inception_ts:
        try:
            inception_date = datetime.fromtimestamp(inception_ts).strftime("%Y-%m-%d")
        except Exception:
            pass

    t_clean = ticker.strip().upper()
    fallback = _INDIAN_ETF_META_FALLBACK.get(t_clean, {})

    total_assets  = _safe(info.get("totalAssets")) or fallback.get('total_assets')
    expense_ratio = _safe(info.get("annualReportExpenseRatio")) or fallback.get('expense_ratio')
    fund_family   = info.get("fundFamily") or fallback.get('fund_family')
    category      = info.get("category") or fallback.get('category')
    inception_date = inception_date or fallback.get('inception_date')

    return {
        "total_assets":          total_assets,       # AUM in native currency
        "ytd_return":            _safe(info.get("ytdReturn")),
        "three_year_avg_return": _safe(info.get("threeYearAverageReturn")),
        "five_year_avg_return":  _safe(info.get("fiveYearAverageReturn")),
        "expense_ratio":         expense_ratio,
        "inception_date":        inception_date,
        "fund_family":           fund_family,
        "category":              category,
        "nav":                   _safe(info.get("navPrice")),
    }


@cache_ttl(seconds=3600)
def get_etf_holdings(ticker: str) -> dict:
    """
    Fetches ETF holdings and sector breakdown from Yahoo Finance quoteSummary topHoldings module.
    Returns:
      {
        "holdings": [{"symbol": "NVDA", "name": "NVIDIA Corp", "weight_pct": 8.08}, ...],
        "sectors": [{"sector": "Technology", "weight_pct": 32.5}, ...]
      }
    Returns empty lists if not available (e.g. Indian ETFs where NSE doesn't provide it).
    """
    t = (ticker or "").strip().upper()
    if not t or get_asset_type(t) != "ETF":
        return {"holdings": [], "sectors": []}

    global _CRUMB
    crumb = _ensure_crumb()
    params = {"modules": "topHoldings"}
    if crumb:
        params["crumb"] = crumb

    safe_tk = _safe_ticker(t)
    if not safe_tk:
        return {"holdings": [], "sectors": []}
    data = _get(
        _QUOTE_URL.format(ticker=safe_tk),
        params=params,
    )
    if not data:
        return {"holdings": [], "sectors": []}

    try:
        res = data.get("quoteSummary", {}).get("result", [])
        if not res or not res[0] or not isinstance(res[0], dict):
            return {"holdings": [], "sectors": []}

        th = res[0].get("topHoldings") or {}
        raw_holdings = th.get("holdings") or []
        raw_sectors = th.get("sectorWeightings") or []

        holdings = []
        for h in raw_holdings:
            if not isinstance(h, dict):
                continue
            name = h.get("holdingName") or h.get("symbol")
            sym = h.get("symbol")
            pct_raw = h.get("holdingPercent")
            val = pct_raw.get("raw") if isinstance(pct_raw, dict) else pct_raw
            if val is not None:
                try:
                    f_val = float(val)
                    import math
                    if not (math.isnan(f_val) or math.isinf(f_val)):
                        holdings.append({
                            "symbol": sym,
                            "name": name or sym or "Unknown",
                            "weight_pct": round(f_val * 100, 2)
                        })
                except (TypeError, ValueError):
                    continue

        sectors = []
        for s in raw_sectors:
            if not isinstance(s, dict):
                continue
            for k, v in s.items():
                val = v.get("raw") if isinstance(v, dict) else v
                if val is not None:
                    try:
                        f_val = float(val)
                        import math
                        if f_val > 0 and not (math.isnan(f_val) or math.isinf(f_val)):
                            sector_name = str(k).replace("_", " ").title()
                            sectors.append({
                                "sector": sector_name,
                                "weight_pct": round(f_val * 100, 2)
                            })
                    except (TypeError, ValueError):
                        continue

        return {"holdings": holdings, "sectors": sectors}
    except Exception:
        return {"holdings": [], "sectors": []}


@cache_ttl(seconds=3600)
def get_fundamentals_data(ticker: str) -> dict:
    """
    Fetches rich fundamental data for long-term investor analysis:
    - 5-year annual income statement (revenue, net income, EPS)
    - Dividend history, yield, payout ratio, ex-dividend date
    - Ownership breakdown: promoter/insider %, FII/institutions %, retail %
    - Earnings per quarter (last 8 quarters) for trend visualization
    Uses Yahoo Finance quoteSummary with multiple modules.
    """
    global _CRUMB
    crumb = _ensure_crumb()

    modules = ",".join([
        "incomeStatementHistory",
        "incomeStatementHistoryQuarterly",
        "earningsHistory",
        "summaryDetail",
        "defaultKeyStatistics",
        "financialData",
        "majorHoldersBreakdown",
        "insiderHolders",
        "calendarEvents",
        "price",
    ])

    params = {"modules": modules}
    if crumb:
        params["crumb"] = crumb

    safe_tk = _safe_ticker(ticker)
    if not safe_tk:
        return {}

    def _fetch_quote_summary():
        res = _get(_QUOTE_URL.format(ticker=safe_tk), params=params)
        if not res:
            with _CRUMB_LOCK:
                _CRUMB = None
            crumb2 = _ensure_crumb()
            if crumb2:
                params["crumb"] = crumb2
            res = _get(_QUOTE_URL.format(ticker=safe_tk), params=params)
        return res

    def _fetch_5y_chart():
        return _get(
            _CHART_URL.format(ticker=safe_tk),
            params={"interval": "1d", "range": "5y", "events": "dividends"},
        )

    # Fetch quoteSummary and 5y chart+dividends in parallel (1 roundtrip instead of 5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_summary = pool.submit(_fetch_quote_summary)
        f_chart = pool.submit(_fetch_5y_chart)
        data = f_summary.result()
        chart_data = f_chart.result()

    if not data:
        return {}

    try:
        result = data.get("quoteSummary", {}).get("result", [])
        if not result:
            return {}
        r = result[0]

        def raw(d, key):
            v = d.get(key, {})
            if isinstance(v, dict):
                return v.get("raw")
            return v

        # ── 1. Annual income statement (last 5 years) ────────────────────────
        annual_stmts = r.get("incomeStatementHistory", {}).get("incomeStatementHistory", [])
        income_annual = []
        for stmt in annual_stmts:
            end_date = raw(stmt, "endDate")
            year = datetime.fromtimestamp(end_date).year if end_date else None
            income_annual.append({
                "year": year,
                "revenue": raw(stmt, "totalRevenue"),
                "net_income": raw(stmt, "netIncome"),
                "gross_profit": raw(stmt, "grossProfit"),
                "ebit": raw(stmt, "ebit"),
                "eps": raw(stmt, "dilutedEps"),
            })
        income_annual = list(reversed(income_annual))  # oldest first

        # Fallback if annual income statement history is empty but company financialData exists
        fd = r.get("financialData", {})
        ks = r.get("defaultKeyStatistics", {})
        if not income_annual:
            tot_rev = raw(fd, "totalRevenue")
            net_inc = raw(fd, "netIncomeToCommon") or raw(ks, "netIncomeToCommon")
            if tot_rev or net_inc:
                curr_yr = datetime.now().year
                income_annual.append({
                    "year": f"TTM ({curr_yr})",
                    "revenue": tot_rev,
                    "net_income": net_inc,
                    "gross_profit": raw(fd, "grossProfits"),
                    "ebit": raw(fd, "ebitda") or raw(fd, "operatingCashflow"),
                    "eps": raw(ks, "trailingEps"),
                })

        # ── 2. Quarterly earnings (last 8 quarters) ──────────────────────────
        quarterly_stmts = r.get("incomeStatementHistoryQuarterly", {}).get("incomeStatementHistory", [])
        income_quarterly = []
        for stmt in quarterly_stmts[:8]:
            end_date = raw(stmt, "endDate")
            label = datetime.fromtimestamp(end_date).strftime("%b '%y") if end_date else None
            income_quarterly.append({
                "quarter": label,
                "revenue": raw(stmt, "totalRevenue"),
                "net_income": raw(stmt, "netIncome"),
                "eps": raw(stmt, "dilutedEps"),
            })
        income_quarterly = list(reversed(income_quarterly))  # oldest first

        # Fallback if quarterly is empty but annual/TTM exists
        if not income_quarterly and income_annual:
            for item in income_annual:
                income_quarterly.append({
                    "quarter": str(item.get("year")),
                    "revenue": item.get("revenue"),
                    "net_income": item.get("net_income"),
                    "eps": item.get("eps"),
                })

        # ── 3. Dividend data ─────────────────────────────────────────────────
        sd = r.get("summaryDetail", {})
        ks = r.get("defaultKeyStatistics", {})
        calendar = r.get("calendarEvents", {})

        div_yield = raw(sd, "dividendYield")
        div_rate   = raw(sd, "dividendRate")
        payout_ratio = raw(sd, "payoutRatio")
        five_yr_avg_yield = raw(sd, "fiveYearAvgDividendYield")

        # Ex-dividend date
        ex_div_ts = raw(sd, "exDividendDate")
        ex_div_date = None
        if ex_div_ts:
            try:
                ex_div_date = datetime.fromtimestamp(ex_div_ts).strftime("%d %b %Y")
            except Exception:
                pass

        # Last split info
        last_split_factor = raw(ks, "lastSplitFactor")
        last_split_date_ts = raw(ks, "lastSplitDate")
        last_split_date = None
        if last_split_date_ts:
            try:
                last_split_date = datetime.fromtimestamp(last_split_date_ts).strftime("%d %b %Y")
            except Exception:
                pass

        # ── 4. Dividend history from prefetched 5y v8 chart (with events) ──
        div_history = []
        try:
            if chart_data:
                events = chart_data.get("chart", {}).get("result", [{}])[0].get("events", {})
                dividends_raw = events.get("dividends", {})
                for ts_str, div_info in dividends_raw.items():
                    ts = int(ts_str)
                    amount = div_info.get("amount", 0)
                    div_history.append({
                        "date": datetime.fromtimestamp(ts).strftime("%d %b %Y"),
                        "year": datetime.fromtimestamp(ts).year,
                        "amount": round(float(amount), 2),
                        "_ts": ts,
                    })
                div_history = sorted(div_history, key=lambda x: x["_ts"])
                for d in div_history:
                    d.pop("_ts", None)
        except Exception:
            pass

        # Aggregate dividends per year for bar chart
        div_by_year = {}
        for d in div_history:
            yr = d["year"]
            div_by_year[yr] = round(div_by_year.get(yr, 0) + d["amount"], 2)
        div_annual = [{"year": yr, "dividend": amt} for yr, amt in sorted(div_by_year.items())]

        # ── 5. Ownership / shareholding breakdown ────────────────────────────
        mhb = r.get("majorHoldersBreakdown", {})
        insiders_pct    = raw(mhb, "insidersPercentHeld")   # promoter / insider group
        institutions_pct = raw(mhb, "institutionsPercentHeld")  # FII + DII
        retail_pct = None
        if insiders_pct is not None and institutions_pct is not None:
            retail_pct = max(0.0, 1.0 - insiders_pct - institutions_pct)

        # Top institutional holders
        inst_holders_raw = r.get("insiderHolders", {}).get("holders", [])
        top_insiders = []
        for h in inst_holders_raw[:5]:
            top_insiders.append({
                "name": h.get("name", ""),
                "relation": h.get("relation", ""),
                "shares": raw(h, "shares"),
                "transaction": h.get("transactionDescription", ""),
                "date": raw(h, "latestTransDate"),
            })

        # ── 6. Price CAGR computed from the single prefetched 5y chart ────────
        price_cagr = {}
        try:
            price_module = r.get("price", {})
            current_price = raw(price_module, "regularMarketPrice")
            if current_price and chart_data:
                chart_res = chart_data.get("chart", {}).get("result", [])
                if chart_res:
                    ts_arr = chart_res[0].get("timestamp", [])
                    closes = chart_res[0].get("indicators", {}).get("quote", [{}])[0].get("close", [])
                    valid_pts = [(t, float(c)) for t, c in zip(ts_arr, closes) if t is not None and c is not None and c > 0]
                    if valid_pts:
                        last_ts = valid_pts[-1][0]
                        for years in (1, 3, 5):
                            target_ts = last_ts - years * 365.25 * 86400
                            window_pts = [pt for pt in valid_pts if pt[0] >= target_ts]
                            min_bars = max(10, int(years * 200))
                            if len(window_pts) >= min_bars:
                                start_ts, start_price = window_pts[0]
                                actual_years = max((last_ts - start_ts) / (365.25 * 86400), 0.25)
                                cagr = ((current_price / start_price) ** (1.0 / actual_years) - 1) * 100
                                price_cagr[f"{years}y"] = round(cagr, 2)
        except Exception:
            pass

        # ── 7. Key ratios ─────────────────────────────────────────────────────
        fd = r.get("financialData", {})
        total_cash = raw(fd, "totalCash")
        total_debt = raw(fd, "totalDebt")
        net_debt = (total_debt - total_cash) if (total_debt is not None and total_cash is not None) else None
        ebitda = raw(fd, "ebitda")
        net_debt_to_ebitda = None
        if net_debt is not None and ebitda and ebitda > 0:
            net_debt_to_ebitda = round(net_debt / ebitda, 2)

        asset_profile = r.get("assetProfile", {})
        price_mod = r.get("price", {})
        sector_str = str(asset_profile.get("sector") or "")
        industry_str = str(asset_profile.get("industry") or "")
        comp_name = str(price_mod.get("shortName") or price_mod.get("longName") or ticker)
        fin_terms = ["finance", "financial", "bank", "insurance", "lending", "nbfc", "credit"]
        is_financial = (
            any(term in sector_str.lower() or term in industry_str.lower() or term in comp_name.lower() for term in fin_terms)
            or any(kw in ticker.upper() for kw in ["BANK", "FINANCE", "FINSERV", "BAJFINANCE", "MUTHOOT", "IRFC", "PFC", "REC", "HDFC"])
        )

        ratios = {
            "pe_ratio": raw(sd, "trailingPE") or raw(ks, "trailingPE"),
            "forward_pe": raw(sd, "forwardPE") or raw(ks, "forwardPE"),
            "peg_ratio": raw(ks, "pegRatio"),
            "pb_ratio": raw(ks, "priceToBook") or raw(sd, "priceToBook"),
            "enterprise_to_ebitda": raw(ks, "enterpriseToEbitda"),
            "roe": raw(fd, "returnOnEquity"),
            "roa": raw(fd, "returnOnAssets"),
            "debt_to_equity": raw(fd, "debtToEquity"),
            "total_cash": total_cash,
            "total_debt": total_debt,
            "net_debt": net_debt,
            "ebitda": ebitda,
            "net_debt_to_ebitda": net_debt_to_ebitda,
            "current_ratio": raw(fd, "currentRatio"),
            "revenue_growth": raw(fd, "revenueGrowth"),
            "earnings_growth": raw(fd, "earningsGrowth"),
            "gross_margins": raw(fd, "grossMargins"),
            "profit_margins": raw(fd, "profitMargins"),
            "operating_margins": raw(fd, "operatingMargins"),
            "is_financial": is_financial,
        }

        # ── 8. 3-Year Compounded Growth (Screener.in style) ───────────────────
        sales_cagr_3y = None
        profit_cagr_3y = None
        if len(income_annual) >= 4:
            yrs = max(1, len(income_annual) - 1)
            r_start = income_annual[0].get("revenue")
            r_end = income_annual[-1].get("revenue")
            if r_start and r_end and r_start > 0 and r_end > 0:
                sales_cagr_3y = round(((r_end / r_start) ** (1.0 / yrs) - 1.0) * 100.0, 1)

            p_start = income_annual[0].get("net_income")
            p_end = income_annual[-1].get("net_income")
            if p_start and p_end and p_start > 0 and p_end > 0:
                profit_cagr_3y = round(((p_end / p_start) ** (1.0 / yrs) - 1.0) * 100.0, 1)
        elif len(income_annual) >= 2:
            yrs = max(1, len(income_annual) - 1)
            r_start = income_annual[0].get("revenue")
            r_end = income_annual[-1].get("revenue")
            if r_start and r_end and r_start > 0 and r_end > 0:
                sales_cagr_3y = round(((r_end / r_start) ** (1.0 / yrs) - 1.0) * 100.0, 1)

            p_start = income_annual[0].get("net_income")
            p_end = income_annual[-1].get("net_income")
            if p_start and p_end and p_start > 0 and p_end > 0:
                profit_cagr_3y = round(((p_end / p_start) ** (1.0 / yrs) - 1.0) * 100.0, 1)

        # ── 9. Automated Pros & Cons Digest (Screener.in style) ──────────────
        pros = []
        cons = []

        de_val = ratios.get("debt_to_equity")
        de = (de_val / 100.0) if (de_val is not None and de_val > 2.0) else de_val
        peg = ratios.get("peg_ratio")
        opm = ratios.get("operating_margins")
        promoter = round(insiders_pct * 100, 1) if insiders_pct is not None else None
        div_y = round(div_yield * 100, 2) if div_yield else None
        earn_growth = ratios.get("earnings_growth")
        pe = ratios.get("pe_ratio")

        # Pros Evaluation
        if net_debt is not None and net_debt <= 0:
            pros.append("Company is virtually debt-free with net cash reserves.")
        elif not is_financial and de is not None and de <= 0.6:
            pros.append(f"Prudent balance sheet with low financial leverage (D/E: {de:.2f}x).")
        elif is_financial:
            pros.append("Regulated financial institution adhering to statutory capital adequacy reserves.")

        if peg is not None and 0 < peg < 1.0:
            pros.append(f"PEG ratio of {peg:.2f} indicates earnings growth is trading at an attractive multiple.")

        if opm is not None and opm >= 0.12:
            pros.append(f"Strong operating profitability margin of {opm * 100:.1f}% reflecting institutional pricing power.")

        if sales_cagr_3y is not None and sales_cagr_3y >= 10.0:
            pros.append(f"Healthy medium-term revenue compounding of +{sales_cagr_3y:.1f}% p.a. over the past 3 years.")

        if promoter is not None and promoter >= 50.0:
            pros.append(f"High promoter commitment with {promoter:.1f}% equity skin-in-the-game.")

        if net_debt_to_ebitda is not None and 0 < net_debt_to_ebitda <= 1.5:
            pros.append(f"Net debt is conservative and fully repayable within {net_debt_to_ebitda:.1f} years of operating EBITDA.")

        if div_y is not None and div_y >= 1.0:
            pros.append(f"Provides tangible shareholder cash returns with a {div_y:.2f}% dividend yield.")

        # Cons Evaluation
        if earn_growth is not None and earn_growth < -0.05:
            cons.append(f"Recent quarterly net earnings contracted by {abs(earn_growth * 100):.1f}% YoY.")

        if profit_cagr_3y is not None and profit_cagr_3y <= 3.0 and (sales_cagr_3y or 0) > 8.0:
            cons.append(f"3-year profit compounding has lagged revenue ({profit_cagr_3y:+.1f}% p.a.), signaling margin pressure.")

        if pe is not None and pe >= 35.0:
            cons.append(f"Stock trades at a rich valuation multiple of {pe:.1f}x P/E, requiring sustained high execution.")

        if peg is not None and peg >= 2.2:
            cons.append(f"Growth is priced at a premium with a PEG ratio of {peg:.2f}.")

        if not is_financial and de is not None and de > 1.2:
            cons.append(f"Elevated debt-to-equity ratio of {de:.2f}x increases vulnerability to rising interest rates.")

        if promoter is not None and promoter < 30.0:
            cons.append(f"Low promoter holding ({promoter:.1f}%) exposes the stock to potential ownership dilution.")

        # Fallback guarantees
        if not pros:
            pros.append("Established market footprint and operational presence in its sector.")
            if opm is not None and opm > 0:
                pros.append(f"Maintains positive operating margins of {opm * 100:.1f}%.")

        if not cons:
            if div_y is None or div_y == 0:
                cons.append("Company does not currently pay dividends, retaining cash for operations.")
            cons.append("Subject to broader industry cyclicality and macroeconomic market conditions.")

        return {
            "ticker": ticker,
            "income_annual": income_annual,
            "income_quarterly": income_quarterly,
            "sales_cagr_3y": sales_cagr_3y,
            "profit_cagr_3y": profit_cagr_3y,
            "net_debt_to_ebitda": net_debt_to_ebitda,
            "pros_and_cons": {
                "pros": pros[:4],
                "cons": cons[:4],
            },
            "dividend": {
                "yield_pct": round(div_yield * 100, 2) if div_yield else None,
                "rate": div_rate,
                "payout_ratio_pct": round(payout_ratio * 100, 1) if payout_ratio else None,
                "five_yr_avg_yield_pct": round(five_yr_avg_yield, 2) if five_yr_avg_yield else None,
                "ex_dividend_date": ex_div_date,
                "last_split_factor": last_split_factor,
                "last_split_date": last_split_date,
                "history": div_history[-20:],  # last 20 payments
                "annual_totals": div_annual[-6:],  # last 6 years
            },
            "ownership": {
                "promoter_pct": round(insiders_pct * 100, 2) if insiders_pct is not None else None,
                "institutions_pct": round(institutions_pct * 100, 2) if institutions_pct is not None else None,
                "retail_pct": round(retail_pct * 100, 2) if retail_pct is not None else None,
                "top_insiders": top_insiders,
            },
            "price_cagr": price_cagr,
            "ratios": ratios,
        }
    except Exception as e:
        print(f"[FUNDAMENTALS] Error parsing data for {ticker}: {e}")
        return {}

