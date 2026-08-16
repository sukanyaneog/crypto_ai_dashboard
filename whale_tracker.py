"""
Whale Tracker — detects large BTC transactions from the mempool.

Sources:
    Blockchain.com unconfirmed-transactions API (public)
"""

import logging
import requests

logger = logging.getLogger(__name__)

MEMPOOL_URL = "https://blockchain.info/unconfirmed-transactions?format=json"
SATOSHI     = 1e8


def detect_whales(min_btc: float = 50, timeout: int = 8) -> list[dict]:
    """
    Return a list of unconfirmed transactions larger than *min_btc*.

    Each entry contains:
        hash, btc, usd_approx (if price known), inputs, outputs
    """
    try:
        resp = requests.get(MEMPOOL_URL, timeout=timeout)
        resp.raise_for_status()
        txs  = resp.json().get("txs", [])
    except Exception as exc:
        logger.warning("Whale tracker fetch failed: %s", exc)
        return []

    whales = []
    for tx in txs:
        total_out = sum(o.get("value", 0) for o in tx.get("out", []))
        btc       = total_out / SATOSHI

        if btc >= min_btc:
            whales.append({
                "hash":    tx.get("hash", ""),
                "btc":     round(btc, 4),
                "inputs":  len(tx.get("inputs", [])),
                "outputs": len(tx.get("out", [])),
                "fee_sat": tx.get("fee", 0),
            })

    whales.sort(key=lambda x: x["btc"], reverse=True)
    return whales


if __name__ == "__main__":
    results = detect_whales(min_btc=50)
    if results:
        for w in results[:5]:
            print(f"🐋  {w['btc']:.2f} BTC  |  {w['hash'][:20]}…")
    else:
        print("No whale transactions detected (or API unavailable).")
