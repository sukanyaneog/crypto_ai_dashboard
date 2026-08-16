"""
Main Pipeline — data collection → feature engineering → model training.

Run once before launching the dashboard:
    python main_pipeline.py
"""

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from utils.helpers              import setup_logging, ensure_dirs
from api.crypto_price           import get_ohlcv
from analysis.technical_indicators import add_features
from models.arima_model         import train_arima
from models.lstm_model          import train_lstm

setup_logging()
logger = logging.getLogger(__name__)


def run_pipeline(
    symbol:    str = "BTC/USDT",
    timeframe: str = "1h",
    limit:     int = 500,
) -> None:
    ensure_dirs("data", "models")

    logger.info("── Step 1: Fetching market data (%s, %s, %d bars) ──", symbol, timeframe, limit)
    df = get_ohlcv(symbol=symbol, timeframe=timeframe, limit=limit)
    logger.info("Fetched %d rows.", len(df))

    logger.info("── Step 2: Adding technical features ──")
    df = add_features(df)
    df.to_csv("data/market_data.csv", index=False)
    logger.info("Enriched data saved.")

    logger.info("── Step 3: Training ARIMA ──")
    train_arima()

    logger.info("── Step 4: Training LSTM ──")
    train_lstm()

    logger.info("✓ Pipeline complete. Launch the dashboard with:")
    logger.info("    python dashboard/dashboard.py")


if __name__ == "__main__":
    run_pipeline()
