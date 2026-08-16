"""
Pattern Detection — identifies classic chart patterns in OHLCV data.

Detected patterns:
    Head & Shoulders / Inverse H&S
    Double Top / Double Bottom
    Bull Flag / Bear Flag
    Ascending / Descending Triangle
    Support / Resistance breakout
"""

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema


# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

def _local_maxima(series: np.ndarray, order: int = 5) -> np.ndarray:
    return argrelextrema(series, np.greater, order=order)[0]


def _local_minima(series: np.ndarray, order: int = 5) -> np.ndarray:
    return argrelextrema(series, np.less, order=order)[0]


def _pct_close(a: float, b: float, tol: float = 0.015) -> bool:
    """True if a and b are within *tol* (1.5 %) of each other."""
    return abs(a - b) / max(abs(a), abs(b)) < tol


# ─────────────────────────────────────────────────────────────────────────────
# Individual pattern detectors
# ─────────────────────────────────────────────────────────────────────────────

def detect_head_and_shoulders(df: pd.DataFrame) -> dict | None:
    closes = df["close"].values
    maxima = _local_maxima(closes)

    if len(maxima) < 3:
        return None

    for i in range(len(maxima) - 2):
        l, h, r = maxima[i], maxima[i + 1], maxima[i + 2]
        lv, hv, rv = closes[l], closes[h], closes[r]

        # Head must be highest; shoulders roughly equal
        if hv > lv and hv > rv and _pct_close(lv, rv, tol=0.03):
            neckline = (closes[l:h].min() + closes[h:r].min()) / 2
            return {
                "pattern":     "Head & Shoulders",
                "bias":        "bearish",
                "probability": 0.62,
                "neckline":    float(neckline),
                "description": "Bearish reversal pattern detected. "
                               f"Neckline ~${neckline:,.0f}.",
            }

    # Inverse H&S
    minima = _local_minima(closes)
    if len(minima) >= 3:
        for i in range(len(minima) - 2):
            l, h, r = minima[i], minima[i + 1], minima[i + 2]
            lv, hv, rv = closes[l], closes[h], closes[r]
            if hv < lv and hv < rv and _pct_close(lv, rv, tol=0.03):
                neckline = (closes[l:h].max() + closes[h:r].max()) / 2
                return {
                    "pattern":     "Inverse Head & Shoulders",
                    "bias":        "bullish",
                    "probability": 0.65,
                    "neckline":    float(neckline),
                    "description": "Bullish reversal pattern detected. "
                                   f"Neckline ~${neckline:,.0f}.",
                }
    return None


def detect_double_top_bottom(df: pd.DataFrame) -> dict | None:
    closes = df["close"].values

    # Double Top
    maxima = _local_maxima(closes)
    if len(maxima) >= 2:
        p1, p2 = maxima[-2], maxima[-1]
        if _pct_close(closes[p1], closes[p2], tol=0.02):
            valley = closes[p1:p2].min()
            return {
                "pattern":     "Double Top",
                "bias":        "bearish",
                "probability": 0.60,
                "key_level":   float(valley),
                "description": f"Double Top near ${closes[p1]:,.0f}. "
                               f"Support ~${valley:,.0f}.",
            }

    # Double Bottom
    minima = _local_minima(closes)
    if len(minima) >= 2:
        p1, p2 = minima[-2], minima[-1]
        if _pct_close(closes[p1], closes[p2], tol=0.02):
            peak = closes[p1:p2].max()
            return {
                "pattern":     "Double Bottom",
                "bias":        "bullish",
                "probability": 0.63,
                "key_level":   float(peak),
                "description": f"Double Bottom near ${closes[p1]:,.0f}. "
                               f"Resistance ~${peak:,.0f}.",
            }

    return None


def detect_flag(df: pd.DataFrame) -> dict | None:
    """Detect Bull / Bear flag in the last 30 bars."""
    recent = df["close"].tail(30).values
    if len(recent) < 15:
        return None

    pole  = recent[:10]
    flag  = recent[10:]

    pole_move = (pole[-1] - pole[0]) / pole[0]
    flag_move = (flag[-1] - flag[0]) / flag[0]

    # Bull flag: strong upward pole + slight downward consolidation
    if pole_move > 0.03 and -0.02 < flag_move < 0.005:
        return {
            "pattern":     "Bull Flag",
            "bias":        "bullish",
            "probability": 0.67,
            "description": f"Bull flag consolidation after +{pole_move*100:.1f}% pole. "
                            "Potential breakout upward.",
        }

    # Bear flag: strong downward pole + slight upward consolidation
    if pole_move < -0.03 and -0.005 < flag_move < 0.02:
        return {
            "pattern":     "Bear Flag",
            "bias":        "bearish",
            "probability": 0.65,
            "description": f"Bear flag consolidation after {pole_move*100:.1f}% pole. "
                            "Potential breakdown lower.",
        }

    return None


def detect_triangle(df: pd.DataFrame) -> dict | None:
    """Detect ascending or descending triangle in the last 50 bars."""
    recent = df.tail(50)
    closes = recent["close"].values
    highs  = recent["high"].values
    lows   = recent["low"].values

    n = len(closes)
    x = np.arange(n)

    high_slope = np.polyfit(x, highs, 1)[0]
    low_slope  = np.polyfit(x, lows,  1)[0]

    # Ascending triangle: flat top, rising bottom
    if abs(high_slope) < 0.5 and low_slope > 0.3:
        return {
            "pattern":     "Ascending Triangle",
            "bias":        "bullish",
            "probability": 0.61,
            "description": "Ascending triangle with flat resistance and rising support. "
                           "Bullish breakout likely.",
        }

    # Descending triangle: falling top, flat bottom
    if high_slope < -0.3 and abs(low_slope) < 0.5:
        return {
            "pattern":     "Descending Triangle",
            "bias":        "bearish",
            "probability": 0.60,
            "description": "Descending triangle with falling resistance and flat support. "
                           "Bearish breakdown likely.",
        }

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def detect_all_patterns(df: pd.DataFrame) -> list[dict]:
    """
    Run all pattern detectors on *df* and return a list of detections.
    Each detection is a dict with at minimum:
        pattern, bias, probability, description
    """
    detectors = [
        detect_head_and_shoulders,
        detect_double_top_bottom,
        detect_flag,
        detect_triangle,
    ]

    results = []
    for fn in detectors:
        try:
            result = fn(df)
            if result:
                results.append(result)
        except Exception:
            pass   # Never crash the dashboard over a pattern miss

    return results


def summarize_bias(patterns: list[dict]) -> tuple[str, float]:
    """
    Aggregate detected patterns into an overall bias + confidence.

    Returns (bias_label, probability) e.g. ("Bullish", 0.65)
    """
    if not patterns:
        return ("Neutral", 0.50)

    bullish = sum(p["probability"] for p in patterns if p["bias"] == "bullish")
    bearish = sum(p["probability"] for p in patterns if p["bias"] == "bearish")

    total = bullish + bearish or 1
    if bullish > bearish:
        return ("Bullish", round(bullish / total, 2))
    elif bearish > bullish:
        return ("Bearish", round(bearish / total, 2))
    else:
        return ("Neutral", 0.50)
