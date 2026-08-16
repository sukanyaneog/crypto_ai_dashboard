"""
LSTM Model — sequence-based deep learning price predictor.
Trains a two-layer LSTM on a sliding window of close prices,
then returns a point forecast together with a naïve uncertainty band.
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

DATA_FILE  = Path("data/market_data.csv")
MODEL_FILE = Path("models/lstm_model.keras")
WINDOW     = 50          # look-back period in bars
EPOCHS     = 5
BATCH      = 32
LSTM_UNITS = 64


def _build_sequences(scaled: np.ndarray, window: int):
    X, y = [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i - window : i])
        y.append(scaled[i])
    return np.array(X), np.array(y)


def train_lstm(window: int = WINDOW) -> None:
    """Build and train the LSTM; persist the model and scaler."""
    # Lazy import so the module loads fast when only predict_lstm() is needed
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Input, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    import pickle

    df     = pd.read_csv(DATA_FILE)
    prices = df["close"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(prices)

    X, y = _build_sequences(scaled, window)

    model = Sequential([
        Input(shape=(X.shape[1], 1)),
        LSTM(LSTM_UNITS, return_sequences=True),
        Dropout(0.2),
        LSTM(LSTM_UNITS),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_FILE)

    # Persist scaler alongside the model
    scaler_path = MODEL_FILE.with_suffix(".scaler.pkl")
    with open(scaler_path, "wb") as fh:
        pickle.dump(scaler, fh)

    logger.info("LSTM model saved → %s", MODEL_FILE)


def predict_lstm(window: int = WINDOW, n_simulations: int = 50) -> dict:
    """
    Predict the next close price using the trained LSTM.

    Uses Monte-Carlo Dropout (inference-time dropout) to build a
    lightweight uncertainty estimate.

    Returns
    -------
    dict with keys:
        price  – median point forecast
        lower  – 5th-percentile uncertainty band
        upper  – 95th-percentile uncertainty band
    """
    import pickle
    from tensorflow.keras.models import load_model
    import tensorflow as tf

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"No trained LSTM model found at {MODEL_FILE}. "
            "Run train_lstm() first."
        )

    model = load_model(MODEL_FILE)

    scaler_path = MODEL_FILE.with_suffix(".scaler.pkl")
    if scaler_path.exists():
        with open(scaler_path, "rb") as fh:
            scaler = pickle.load(fh)
    else:
        # Fallback: refit scaler on current data
        df     = pd.read_csv(DATA_FILE)
        prices = df["close"].values.reshape(-1, 1)
        scaler = MinMaxScaler().fit(prices)

    df     = pd.read_csv(DATA_FILE)
    prices = df["close"].values.reshape(-1, 1)
    scaled = scaler.transform(prices)

    input_seq = scaled[-window:].reshape(1, window, 1)

    # Monte-Carlo dropout — run the model `n_simulations` times with
    # training=True to keep Dropout active and sample a distribution
    preds = np.array([
        model(input_seq, training=True).numpy()[0, 0]
        for _ in range(n_simulations)
    ])

    preds_inv = scaler.inverse_transform(preds.reshape(-1, 1)).flatten()

    return {
        "price": float(np.median(preds_inv)),
        "lower": float(np.percentile(preds_inv, 5)),
        "upper": float(np.percentile(preds_inv, 95)),
    }
