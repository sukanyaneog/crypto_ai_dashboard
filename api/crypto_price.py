"""
Crypto Price API — fetches live BTC market data from CoinGecko (free, no key).

Provides:
    get_live_price()   – current price, 24 h change, volume, market cap
    get_ohlcv()        – historical OHLCV from Binance via ccxt
    get_fear_greed()   – Fear & Greed index from alternative.me
"""

import logging
import time
from functools import lru_cache

import requests
import pandas as pd
import ccxt

logger = logging.getLogger(__name__)

# ─── CoinGecko ───────────────────────────────────────────────────────────────
COINGECKO_URL = "https://api.coingecko.com/api/v3/simple/price"
COINGECKO_PARAMS = {
    "ids":              "bitcoin",
    "vs_currencies":    "usd",
    "include_24hr_change": "true",
    "include_24hr_vol": "true",
    "include_market_cap": "true",
    "include_last_updated_at": "true",
}

# ─── Fear & Greed ─────────────────────────────────────────────────────────────
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1"

# Cache — CoinGecko free tier allows ~10-30 req/min; 60 s TTL is safe
_price_cache: dict = {}
_cache_ts:    float = 0.0
CACHE_TTL = 60   # seconds


def get_live_price(force: bool = False) -> dict:
    """
    Return live BTC price data.

    Keys: price, change_24h, volume_24h, market_cap, updated_at
    Falls back to last cached value on network error.
    """
    global _price_cache, _cache_ts

    now = time.time()
    if not force and _price_cache and (now - _cache_ts) < CACHE_TTL:
        return _price_cache

    try:
        resp = requests.get(COINGECKO_URL, params=COINGECKO_PARAMS, timeout=5)
        resp.raise_for_status()
        data = resp.json()["bitcoin"]

        _price_cache = {
            "price":      data["usd"],
            "change_24h": data.get("usd_24h_change", 0.0),
            "volume_24h": data.get("usd_24h_vol", 0.0),
            "market_cap": data.get("usd_market_cap", 0.0),
            "updated_at": data.get("last_updated_at", int(now)),
        }
        _cache_ts = now
        logger.debug("Live price fetched: $%s", _price_cache["price"])

    except Exception as exc:
        logger.debug("CoinGecko fetch failed (%s); trying CSV fallback.", exc)
        if not _price_cache:
            # Seed cache from last saved market data so dashboard shows real price
            try:
                import pandas as pd
                df    = pd.read_csv("data/market_data.csv")
                price = float(df["close"].iloc[-1])
                _price_cache = {
                    "price": price, "change_24h": 0.0,
                    "volume_24h": 0.0, "market_cap": 0.0,
                    "updated_at": int(now),
                }
                logger.info("Seeded live price from CSV: $%s", price)
            except Exception:
                _price_cache = {
                    "price": 0.0, "change_24h": 0.0,
                    "volume_24h": 0.0, "market_cap": 0.0,
                    "updated_at": int(now),
                }

    return _price_cache


def get_fear_greed() -> dict:
    """
    Fetch the Crypto Fear & Greed Index.

    Returns dict with keys: value (0-100), label, timestamp
    """
    try:
        resp = requests.get(FEAR_GREED_URL, timeout=5)
        resp.raise_for_status()
        entry = resp.json()["data"][0]
        return {
            "value":     int(entry["value"]),
            "label":     entry["value_classification"],
            "timestamp": entry["timestamp"],
        }
    except Exception as exc:
        logger.warning("Fear & Greed fetch failed (%s).", exc)
        return {"value": 50, "label": "Neutral", "timestamp": ""}


def get_ohlcv(
    symbol:    str = "BTC/USDT",
    timeframe: str = "1h",
    limit:     int = 500,
) -> pd.DataFrame:
    """
    Fetch OHLCV bars from Binance using ccxt.
    Saves to data/market_data.csv as a side-effect.
    """
    exchange = ccxt.binance({"enableRateLimit": True})
    ohlcv    = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

    df = pd.DataFrame(
        ohlcv,
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    out_path = "data/market_data.csv"
    import os; os.makedirs("data", exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved %d bars → %s", len(df), out_path)

    return df
