"""
ARIMA Model — Autoregressive Integrated Moving Average forecasting.
Trains on BTC close prices and provides next-step predictions with
confidence intervals for visualization.
"""

import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA

logger = logging.getLogger(__name__)

DATA_FILE  = Path("data/market_data.csv")
MODEL_FILE = Path("models/arima_model.pkl")

# Sensible ARIMA order; can be overridden via train_arima(order=...)
DEFAULT_ORDER = (5, 1, 0)


def train_arima(order: tuple = DEFAULT_ORDER) -> None:
    """Fit an ARIMA model on historical close prices and persist it."""
    df = pd.read_csv(DATA_FILE)
    series = df["close"].dropna()

    logger.info("Training ARIMA%s on %d samples …", order, len(series))
    model_fit = ARIMA(series, order=order).fit()

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_FILE, "wb") as fh:
        pickle.dump(model_fit, fh)

    logger.info("ARIMA model saved → %s", MODEL_FILE)


def predict_arima(steps: int = 1) -> dict:
    """
    Return ARIMA forecast for the next `steps` periods.

    Returns
    -------
    dict with keys:
        price     – point forecast (float, or list when steps > 1)
        lower     – 95 % confidence interval lower bound
        upper     – 95 % confidence interval upper bound
    """
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"No trained ARIMA model found at {MODEL_FILE}. "
            "Run train_arima() first."
        )

    with open(MODEL_FILE, "rb") as fh:
        model_fit = pickle.load(fh)

    forecast_result = model_fit.get_forecast(steps=steps)
    forecast_mean   = forecast_result.predicted_mean
    conf_int        = forecast_result.conf_int(alpha=0.05)

    if steps == 1:
        return {
            "price": float(forecast_mean.iloc[0]),
            "lower": float(conf_int.iloc[0, 0]),
            "upper": float(conf_int.iloc[0, 1]),
        }

    return {
        "price": forecast_mean.tolist(),
        "lower": conf_int.iloc[:, 0].tolist(),
        "upper": conf_int.iloc[:, 1].tolist(),
    }
