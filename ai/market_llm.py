"""
AI Market Insight — generates natural-language market commentary using
a local Ollama LLM (default: llama3 or mistral).

Falls back to a rule-based summary when Ollama is unavailable, so the
dashboard always shows something useful without requiring the LLM.
"""

import logging
import os
import textwrap
from typing import Any

import requests

logger = logging.getLogger(__name__)

OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# Timeout for Ollama requests (seconds)
OLLAMA_TIMEOUT = 30


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt(context: dict) -> str:
    """Construct a concise market-analysis prompt from dashboard context."""
    patterns = context.get("patterns", [])
    pat_text = (
        ", ".join(p["pattern"] for p in patterns)
        if patterns else "No clear pattern detected"
    )

    signals = context.get("signals", {})
    sig_text = "\n".join(
        f"  {k}: {v[0]}" for k, v in signals.items()
    ) if signals else "  N/A"

    sr = context.get("support_resistance", {})
    support    = sr.get("support",    [])
    resistance = sr.get("resistance", [])

    return textwrap.dedent(f"""
    You are a professional cryptocurrency analyst. Write a concise, insightful
    market summary (3-4 sentences) for BTC/USD based on the following data.

    Current price : ${context.get('price', 0):,.2f}
    24h change    : {context.get('change_24h', 0):+.2f}%
    Fear & Greed  : {context.get('fear_greed_label', 'Neutral')} ({context.get('fear_greed', 50)})

    ARIMA forecast : ${context.get('arima', 0):,.2f}
    LSTM forecast  : ${context.get('lstm', 0):,.2f}
    Hybrid forecast: ${context.get('hybrid', 0):,.2f}

    Chart patterns : {pat_text}
    Support levels : {[f'${s:,.0f}' for s in support[-3:]]}
    Resistance lvls: {[f'${r:,.0f}' for r in resistance[-3:]]}

    Technical signals:
    {sig_text}

    Provide a clear, professional insight. Include:
    - Overall market bias (bullish / bearish / neutral)
    - Key levels to watch
    - What the AI models suggest
    Keep it under 80 words. Do NOT use bullet points.
    """).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Ollama call
# ─────────────────────────────────────────────────────────────────────────────

def _call_ollama(prompt: str) -> str | None:
    """Call the local Ollama server; return text or None on failure."""
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.4, "num_predict": 200},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as exc:
        logger.debug("Ollama unavailable (%s); using rule-based fallback.", exc)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based fallback
# ─────────────────────────────────────────────────────────────────────────────

def _rule_based_insight(context: dict) -> str:
    """Generate a template-driven insight when the LLM is offline."""
    price      = context.get("price", 0)
    change     = context.get("change_24h", 0)
    hybrid     = context.get("hybrid", price)
    patterns   = context.get("patterns", [])
    fg_label   = context.get("fear_greed_label", "Neutral")

    direction  = "upward" if hybrid > price else "downward"
    sentiment  = "bullish" if change > 0 else "bearish"
    pat_text   = patterns[0]["description"] if patterns else "No dominant chart pattern."

    change_str = f"{change:+.2f}%"
    return (
        f"BTC is trading at ${price:,.2f} ({change_str} in 24 h), with market "
        f"sentiment reading {fg_label}. The hybrid AI model projects {direction} "
        f"movement toward ${hybrid:,.2f}. {pat_text} "
        f"Overall bias appears {sentiment} based on current momentum."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_market_insight(context: dict) -> str:
    """
    Generate an AI market insight string.

    Parameters
    ----------
    context : dict
        Expected keys: price, change_24h, fear_greed, fear_greed_label,
                       arima, lstm, hybrid, patterns, signals,
                       support_resistance

    Returns
    -------
    str – natural-language market commentary
    """
    prompt  = _build_prompt(context)
    insight = _call_ollama(prompt)

    if not insight:
        insight = _rule_based_insight(context)

    return insight
