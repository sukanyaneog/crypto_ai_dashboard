# Crypto AI Dashboard

# 🧠 Crypto AI Dashboard

A **professional, open-source AI-powered cryptocurrency analytics dashboard** combining real-time market data, deep learning predictions, chart pattern detection, and local LLM market commentary.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Dash](https://img.shields.io/badge/Dash-2.17-informational) ![TF](https://img.shields.io/badge/TensorFlow-2.15-orange) ![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Feature | Details |
|---|---|
| **Live BTC Price** | CoinGecko API, auto-refreshes every 15 s |
| **ARIMA Forecast** | Statistical time-series model with confidence intervals |
| **LSTM Forecast** | Deep learning with Monte-Carlo dropout uncertainty |
| **Hybrid Forecast** | Weighted ensemble of ARIMA + LSTM |
| **Pattern Detection** | H&S, Double Top/Bottom, Bull/Bear Flag, Triangles |
| **Technical Indicators** | RSI, MACD, EMA, Bollinger Bands, ADX, OBV |
| **Support / Resistance** | Auto-detected key price levels |
| **Fear & Greed Index** | Live sentiment gauge from alternative.me |
| **AI Market Commentary** | Local LLM via Ollama (with rule-based fallback) |
| **Dark Pro UI** | Glassmorphism, Orbitron/Rajdhani fonts, animated live badge |

---

## 🗂 Project Structure

```
crypto_ai_dashboard/
├── api/
│   └── crypto_price.py          # CoinGecko + Binance OHLCV
├── models/
│   ├── arima_model.py            # ARIMA training & prediction
│   ├── lstm_model.py             # LSTM training & MC-dropout prediction
│   └── hybrid_model.py           # Weighted ensemble
├── analysis/
│   ├── technical_indicators.py   # RSI, MACD, BB, EMAs, ADX, OBV …
│   └── pattern_detection.py      # H&S, flags, triangles, double top/bottom
├── ai/
│   └── market_llm.py             # Ollama LLM + rule-based fallback
├── dashboard/
│   ├── dashboard.py              # Main Dash app
│   └── charts.py                 # All Plotly figure builders
├── utils/
│   └── helpers.py                # Logging, dir creation, formatters
├── data/                         # CSV market data (auto-generated)
├── backtester.py                 # RSI / MACD / Hybrid backtest strategies
├── whale_tracker.py              # Large mempool transaction detector
├── sentiment_analysis.py         # VADER headline sentiment scoring
├── main_pipeline.py              # One-shot data → train pipeline
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the data pipeline (first time)

```bash
python main_pipeline.py
```

This will:
- Fetch 500 hourly BTC/USDT bars from Binance
- Add technical indicators
- Train the ARIMA and LSTM models

### 3. Launch the dashboard

```bash
python dashboard/dashboard.py
```

Open **http://localhost:8050** in your browser.

---

## 🤖 AI Commentary with Ollama (Optional)

The dashboard generates natural-language market insights using a local LLM.
Without Ollama, a smart rule-based summary is shown automatically.

### Install Ollama

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows — download from https://ollama.com
```

### Pull a model

```bash
ollama pull llama3        # recommended (8 B, ~4 GB)
# or
ollama pull mistral       # lighter alternative
```

### Start the Ollama server

```bash
ollama serve
```

### Configure model (optional)

```bash
export OLLAMA_MODEL=mistral   # default: llama3
export OLLAMA_URL=http://localhost:11434/api/generate
```

---

## ⚙️ Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434/api/generate` | Ollama server endpoint |
| `OLLAMA_MODEL` | `llama3` | Model name to use |
| `HYBRID_ARIMA_WEIGHT` | `0.4` | ARIMA weight in hybrid blend |

---

## 📊 Dashboard Sections

```
┌─────────────────────────────────────────────────────────────┐
│  HEADER — Live BTC price · 24h change · LIVE badge          │
├──────────────────────────┬──────────────────────────────────┤
│  KPI CARDS               │  ARIMA · LSTM · HYBRID forecasts │
├──────────────────────────┴──────────────────────────────────┤
│  MARKET STATS · FEAR & GREED · KEY LEVELS (S/R)             │
├─────────────────────────────────────────────────────────────┤
│  CANDLESTICK CHART with BB, EMAs, prediction lines + bands  │
├───────────────────────────┬─────────────────────────────────┤
│  PREDICTION COMPARISON    │  DELTA GAUGE (% move)           │
├───────────────────────────┼─────────────────────────────────┤
│  DETECTED PATTERNS        │  INDICATOR SIGNALS              │
├─────────────────────────────────────────────────────────────┤
│  AI MARKET COMMENTARY (LLM or rule-based)                   │
├─────────────────────────────────────────────────────────────┤
│  RSI + MACD INDICATOR PANEL                                  │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔄 Re-training Models

To retrain with fresh data:

```bash
python main_pipeline.py
```

---

## 📦 Tech Stack

- **Dash + Plotly** — interactive dashboard & charts
- **TensorFlow / Keras** — LSTM deep learning
- **statsmodels** — ARIMA time-series forecasting
- **ta** — technical analysis indicators
- **scipy** — signal processing for pattern detection
- **ccxt** — Binance OHLCV data
- **CoinGecko API** — live BTC price (free, no key required)
- **Ollama** — local open-source LLM

---

## 📄 License

MIT — free to use, modify, and distribute.
