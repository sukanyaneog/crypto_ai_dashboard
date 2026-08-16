"""
Technical Indicators — enriches a price DataFrame with a comprehensive
set of momentum, trend, volatility, and volume indicators.
"""

import pandas as pd
import numpy as np
import ta


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a standard suite of technical indicators to *df* (in-place copy).

    Input columns expected: open, high, low, close, volume
    """
    df = df.copy()
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df.get("volume", pd.Series(np.ones(len(df)), index=df.index))

    # ── Momentum ─────────────────────────────────────────────────────────────
    df["rsi"]   = ta.momentum.RSIIndicator(close, window=14).rsi()
    df["stoch"] = ta.momentum.StochasticOscillator(high, low, close).stoch()

    # ── Trend ─────────────────────────────────────────────────────────────────
    macd_obj    = ta.trend.MACD(close)
    df["macd"]        = macd_obj.macd()
    df["macd_signal"] = macd_obj.macd_signal()
    df["macd_hist"]   = macd_obj.macd_diff()

    df["ema_9"]  = ta.trend.EMAIndicator(close, window=9).ema_indicator()
    df["ema_20"] = ta.trend.EMAIndicator(close, window=20).ema_indicator()
    df["ema_50"] = ta.trend.EMAIndicator(close, window=50).ema_indicator()
    df["sma_200"]= ta.trend.SMAIndicator(close, window=200).sma_indicator()

    adx_obj     = ta.trend.ADXIndicator(high, low, close)
    df["adx"]   = adx_obj.adx()

    # ── Volatility ────────────────────────────────────────────────────────────
    bb          = ta.volatility.BollingerBands(close)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"]   = bb.bollinger_mavg()
    df["bb_width"] = bb.bollinger_wband()

    df["atr"]        = ta.volatility.AverageTrueRange(high, low, close).average_true_range()
    df["volatility"] = close.pct_change().rolling(20).std()

    # ── Volume ────────────────────────────────────────────────────────────────
    df["obv"]  = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
    df["vwap"] = ta.volume.VolumeWeightedAveragePrice(
        high=high, low=low, close=close, volume=volume
    ).volume_weighted_average_price()

    return df


def compute_support_resistance(df: pd.DataFrame, window: int = 20) -> dict:
    """
    Identify key support and resistance levels using rolling pivots.

    Returns a dict with 'support' and 'resistance' price lists.
    """
    recent  = df["close"].tail(100)
    highs   = df["high"].tail(100)
    lows    = df["low"].tail(100)

    resistance_levels = []
    support_levels    = []

    for i in range(window, len(recent) - window):
        # Local high → resistance
        if highs.iloc[i] == highs.iloc[i - window : i + window].max():
            resistance_levels.append(float(highs.iloc[i]))
        # Local low → support
        if lows.iloc[i] == lows.iloc[i - window : i + window].min():
            support_levels.append(float(lows.iloc[i]))

    # Cluster nearby levels (within 0.5 %)
    def cluster(levels, tol=0.005):
        levels = sorted(set(levels))
        clusters = []
        for lvl in levels:
            if clusters and abs(clusters[-1] - lvl) / clusters[-1] < tol:
                clusters[-1] = (clusters[-1] + lvl) / 2   # merge
            else:
                clusters.append(lvl)
        return clusters

    return {
        "support":    cluster(support_levels)[-5:],   # 5 nearest
        "resistance": cluster(resistance_levels)[-5:],
    }


def get_indicator_signals(df: pd.DataFrame) -> dict:
    """
    Derive simple bullish / bearish / neutral signals from indicators.

    Returns a dict mapping indicator name → signal string.
    """
    last = df.iloc[-1]
    signals = {}

    # RSI
    if last["rsi"] < 30:
        signals["RSI"] = ("Oversold — Bullish", "bullish")
    elif last["rsi"] > 70:
        signals["RSI"] = ("Overbought — Bearish", "bearish")
    else:
        signals["RSI"] = (f"Neutral ({last['rsi']:.1f})", "neutral")

    # MACD
    if last["macd"] > last["macd_signal"]:
        signals["MACD"] = ("Bullish crossover", "bullish")
    else:
        signals["MACD"] = ("Bearish crossover", "bearish")

    # EMA trend
    if last["ema_9"] > last["ema_20"] > last["ema_50"]:
        signals["EMA"] = ("Uptrend aligned", "bullish")
    elif last["ema_9"] < last["ema_20"] < last["ema_50"]:
        signals["EMA"] = ("Downtrend aligned", "bearish")
    else:
        signals["EMA"] = ("Mixed / ranging", "neutral")

    # Bollinger Band squeeze
    if last["bb_width"] < df["bb_width"].quantile(0.1):
        signals["BB"] = ("Squeeze — breakout pending", "neutral")
    elif last["close"] > last["bb_upper"]:
        signals["BB"] = ("Price above upper band", "bearish")
    elif last["close"] < last["bb_lower"]:
        signals["BB"] = ("Price below lower band", "bullish")
    else:
        signals["BB"] = ("Within bands", "neutral")

    # ADX trend strength
    if last["adx"] > 25:
        signals["ADX"] = (f"Strong trend ({last['adx']:.1f})", "bullish")
    else:
        signals["ADX"] = (f"Weak / ranging ({last['adx']:.1f})", "neutral")

    return signals
