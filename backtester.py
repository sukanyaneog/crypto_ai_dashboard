"""
Backtester — simple event-driven strategy backtester.

Strategies:
    rsi_strategy     – classic RSI oversold / overbought
    macd_strategy    – MACD signal-line crossover
    hybrid_strategy  – combines RSI + MACD + EMA trend filter
"""

from __future__ import annotations
import pandas as pd


def _pnl(start: float, end: float) -> float:
    return (end - start) / start * 100


# ─────────────────────────────────────────────────────────────────────────────
# RSI strategy
# ─────────────────────────────────────────────────────────────────────────────

def rsi_strategy(df: pd.DataFrame, initial_balance: float = 10_000) -> dict:
    """
    Buy when RSI < 30 (oversold), sell when RSI > 70 (overbought).

    Returns summary dict with final balance, return %, and trade count.
    """
    balance = initial_balance
    btc     = 0.0
    trades  = 0

    for _, row in df.iterrows():
        rsi = row.get("rsi")
        if pd.isna(rsi):
            continue

        if rsi < 30 and balance > 0:
            btc      = balance / row["close"]
            balance  = 0.0
            trades  += 1

        elif rsi > 70 and btc > 0:
            balance  = btc * row["close"]
            btc      = 0.0
            trades  += 1

    final = balance + btc * df.iloc[-1]["close"]
    return {
        "strategy":        "RSI (30/70)",
        "initial_balance": initial_balance,
        "final_balance":   round(final, 2),
        "return_pct":      round(_pnl(initial_balance, final), 2),
        "trades":          trades,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MACD crossover strategy
# ─────────────────────────────────────────────────────────────────────────────

def macd_strategy(df: pd.DataFrame, initial_balance: float = 10_000) -> dict:
    """
    Buy on MACD bullish crossover (macd crosses above signal),
    sell on bearish crossover.
    """
    balance  = initial_balance
    btc      = 0.0
    trades   = 0
    prev_diff = 0.0

    for _, row in df.iterrows():
        if pd.isna(row.get("macd")) or pd.isna(row.get("macd_signal")):
            continue

        diff = row["macd"] - row["macd_signal"]

        if diff > 0 and prev_diff <= 0 and balance > 0:
            btc     = balance / row["close"]
            balance = 0.0
            trades += 1

        elif diff < 0 and prev_diff >= 0 and btc > 0:
            balance = btc * row["close"]
            btc     = 0.0
            trades += 1

        prev_diff = diff

    final = balance + btc * df.iloc[-1]["close"]
    return {
        "strategy":        "MACD Crossover",
        "initial_balance": initial_balance,
        "final_balance":   round(final, 2),
        "return_pct":      round(_pnl(initial_balance, final), 2),
        "trades":          trades,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid strategy (RSI + MACD + EMA filter)
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_strategy(df: pd.DataFrame, initial_balance: float = 10_000) -> dict:
    """
    Buy when RSI < 35 AND MACD histogram positive AND price > EMA-50.
    Sell when RSI > 65 OR price < EMA-50.
    """
    balance = initial_balance
    btc     = 0.0
    trades  = 0

    for _, row in df.iterrows():
        rsi  = row.get("rsi", float("nan"))
        hist = row.get("macd_hist", float("nan"))
        ema  = row.get("ema_50", float("nan"))
        px   = row["close"]

        if any(pd.isna(v) for v in [rsi, hist, ema]):
            continue

        buy_signal  = rsi < 35 and hist > 0 and px > ema
        sell_signal = rsi > 65 or px < ema

        if buy_signal and balance > 0:
            btc      = balance / px
            balance  = 0.0
            trades  += 1

        elif sell_signal and btc > 0:
            balance  = btc * px
            btc      = 0.0
            trades  += 1

    final = balance + btc * df.iloc[-1]["close"]
    return {
        "strategy":        "Hybrid (RSI + MACD + EMA)",
        "initial_balance": initial_balance,
        "final_balance":   round(final, 2),
        "return_pct":      round(_pnl(initial_balance, final), 2),
        "trades":          trades,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Run all strategies
# ─────────────────────────────────────────────────────────────────────────────

def run_all(df: pd.DataFrame, initial_balance: float = 10_000) -> list[dict]:
    return [
        rsi_strategy(df,    initial_balance),
        macd_strategy(df,   initial_balance),
        hybrid_strategy(df, initial_balance),
    ]
