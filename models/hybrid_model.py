"""
Hybrid Model — ensemble of ARIMA (statistical) + LSTM (deep learning).

Weighted average blend; weights are tunable via environment variable
HYBRID_ARIMA_WEIGHT (default 0.4 → 40 % ARIMA, 60 % LSTM).
"""

import os
import logging
from models.arima_model import predict_arima
from models.lstm_model  import predict_lstm

logger = logging.getLogger(__name__)

# Default blending weights (must sum to 1.0)
ARIMA_WEIGHT = float(os.getenv("HYBRID_ARIMA_WEIGHT", 0.4))
LSTM_WEIGHT  = 1.0 - ARIMA_WEIGHT


def hybrid_prediction() -> dict:
    """
    Combine ARIMA and LSTM forecasts into an ensemble prediction.

    Returns
    -------
    dict with keys:
        price        – blended point estimate
        lower        – blended lower confidence bound
        upper        – blended upper confidence bound
        arima_price  – raw ARIMA point forecast
        lstm_price   – raw LSTM point forecast
        weights      – (arima_weight, lstm_weight) tuple
    """
    arima = predict_arima()
    lstm  = predict_lstm()

    blended_price = ARIMA_WEIGHT * arima["price"] + LSTM_WEIGHT * lstm["price"]
    blended_lower = ARIMA_WEIGHT * arima["lower"] + LSTM_WEIGHT * lstm["lower"]
    blended_upper = ARIMA_WEIGHT * arima["upper"] + LSTM_WEIGHT * lstm["upper"]

    logger.debug(
        "Hybrid blend — ARIMA: %.2f  LSTM: %.2f  → Hybrid: %.2f",
        arima["price"], lstm["price"], blended_price,
    )

    return {
        "price":       blended_price,
        "lower":       blended_lower,
        "upper":       blended_upper,
        "arima_price": arima["price"],
        "lstm_price":  lstm["price"],
        "weights":     (ARIMA_WEIGHT, LSTM_WEIGHT),
    }
