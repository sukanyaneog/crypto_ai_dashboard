"""
Utility helpers used across the project.
"""

import logging
import os
from pathlib import Path


def setup_logging(level: str = "INFO") -> None:
    """Configure project-wide logging with a clean formatter."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_dirs(*paths: str) -> None:
    """Create directories (including parents) if they do not exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def models_exist() -> bool:
    """Return True only if both the ARIMA pickle and LSTM model are present."""
    return (
        Path("models/arima_model.pkl").exists()
        and Path("models/lstm_model.keras").exists()
    )


def fmt_price(price: float) -> str:
    """Format a price for display, e.g. '$62,345.78'."""
    return f"${price:,.2f}"


def fmt_pct(pct: float) -> str:
    """Format a percentage change, e.g. '+1.34%' or '-0.82%'."""
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.2f}%"
