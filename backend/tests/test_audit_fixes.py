from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from desk_engine import evaluate_committee, evaluate_risk_gate
from services.desk_adapter import build_desk_context
from utils.cache import TTLInMemoryCache, cache_ttl
from yf_client import _safe_ticker, get_history


client = TestClient(app)


def test_desk_pct_does_not_inflate_calm_atr_or_drawdown():
    res = evaluate_risk_gate({
        "atr_pct": 1.2,
        "max_drawdown_pct": -1.5,
        "volatility_percentile": 25.0,
        "price_freshness_sec": 30,
        "market_open": True,
        "orderbook_available": True,
        "options_available": True,
    })
    atr_factor = next(f for f in res.risk_factors if f["factor"] == "ATR %")
    assert atr_factor["value"] == 1.2
    assert atr_factor["severity"] == "NORMAL"
    assert res.state == "PASS"


@patch("services.desk_adapter.get_quote")
@patch("services.desk_adapter.get_history")
@patch("services.desk_adapter.get_info")
def test_desk_adapter_preserves_small_debt_to_equity_pct(mock_info, mock_hist, mock_quote):
    dates = pd.date_range(end="2026-09-18", periods=60, freq="B", tz="Asia/Kolkata")
    close = np.linspace(100, 110, 60)
    mock_hist.return_value = pd.DataFrame(
        {"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1000000},
        index=dates,
    )
    mock_quote.return_value = {"price": 110.0}
    mock_info.return_value = {
        "currentPrice": 110.0,
        "sharesOutstanding": 1000000,
        "freeCashflow": 5000000,
        "debtToEquity": 4.5,
    }
    ctx = build_desk_context("LOWDEBT.NS")
    assert ctx.debt_to_equity == pytest.approx(4.5)
    committee = evaluate_committee(ctx.model_dump(exclude_none=True))
    assert "HIGH_LEVERAGE" not in committee["desks"]["fundamental"]["flags"]


def test_safe_ticker_blocks_url_injection():
    assert _safe_ticker("AAPL") == "AAPL"
    assert _safe_ticker("M&M.NS") == "M%26M.NS"
    assert _safe_ticker("^NSEI") == "^NSEI"
    assert _safe_ticker("AAPL?crumb=evil") == ""
    assert _safe_ticker("AAPL/../../etc") == ""


@patch("yf_client._get")
def test_get_history_respects_exchange_timezone(mock_get):
    mock_get.return_value = {
        "chart": {
            "result": [{
                "meta": {"exchangeTimezoneName": "America/New_York"},
                "timestamp": [1700058600, 1700062200],
                "indicators": {
                    "quote": [{
                        "open": [100.0, 101.0],
                        "high": [102.0, 103.0],
                        "low": [99.0, 100.0],
                        "close": [101.0, 102.0],
                        "volume": [1000, 1200],
                    }]
                },
            }]
        }
    }
    df_us = get_history("AAPLTZ", period="1d", interval="1h")
    assert str(df_us.index.tz) == "America/New_York"

    df_in = get_history("RELIANCETZ.NS", period="1d", interval="1h")
    assert str(df_in.index.tz) == "Asia/Kolkata"


def test_cache_bounded_eviction_and_unhashable_kwargs():
    c = TTLInMemoryCache(maxsize=2)
    c.set("a", 1, 60)
    c.set("b", 2, 60)
    c.set("c", 3, 60)
    assert c.get("a") is None
    assert c.get("b") == 2
    assert c.get("c") == 3

    calls = 0

    @cache_ttl(seconds=60)
    def fn(payload):
        nonlocal calls
        calls += 1
        return payload["x"] * 2

    assert fn({"x": 5}) == 10
    assert fn({"x": 5}) == 10
    assert calls == 1


@patch("routers.analysis.get_history")
@patch("routers.analysis.get_benchmark_history", create=True)
def test_backtest_zero_trades_returns_zero_sharpe_and_sortino(mock_bench, mock_hist):
    dates = pd.date_range(end="2026-09-18", periods=60, freq="B", tz="Asia/Kolkata")
    flat = np.full(60, 100.0)
    mock_hist.return_value = pd.DataFrame(
        {"Open": flat, "High": flat, "Low": flat, "Close": flat, "Volume": np.full(60, 1000)},
        index=dates,
    )
    res = client.get("/api/backtest?ticker=FLAT.NS&period=1y")
    assert res.status_code == 200
    stats = res.json()["stats"]
    assert stats["total_trades"] == 0
    assert stats["sharpe_ratio"] == 0.0
    assert stats["sortino_ratio"] == 0.0


@patch("routers.analysis.get_info")
def test_valuation_uses_custom_dcf_params_and_exposes_fair_value(mock_info):
    mock_info.return_value = {
        "currentPrice": 100.0,
        "sharesOutstanding": 1_000_000,
        "freeCashflow": 20_000_000,
        "totalCash": 5_000_000,
        "totalDebt": 2_000_000,
        "longName": "Test Co",
        "currency": "INR",
    }
    res1 = client.get("/api/valuation?ticker=TESTVAL.NS&growth_rate=0.05&discount_rate=0.12")
    res2 = client.get("/api/valuation?ticker=TESTVAL.NS&growth_rate=0.15&discount_rate=0.10")
    assert res1.status_code == 200
    assert res2.status_code == 200
    d1, d2 = res1.json(), res2.json()
    assert d1["fair_value"] is not None
    assert d2["fair_value"] > d1["fair_value"]
    assert "upside_downside" in d1
