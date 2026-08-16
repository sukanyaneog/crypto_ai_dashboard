"""
Crypto AI Dashboard — main Dash application.

Run from the project root:
    python dashboard/dashboard.py
"""

import logging
import os
import sys
import traceback
import importlib.util
import pathlib

# ── Path setup: project root = one level above this file ─────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

# All file paths resolved from project root, regardless of CWD
DATA_FILE = os.path.join(PROJECT_ROOT, "data", "market_data.csv")

import pandas as pd
from dash import Dash, dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.graph_objs as go

from api.crypto_price              import get_live_price, get_fear_greed
from models.arima_model            import predict_arima
from models.lstm_model             import predict_lstm
from models.hybrid_model           import hybrid_prediction
from analysis.technical_indicators import add_features, compute_support_resistance, get_indicator_signals
from analysis.pattern_detection    import detect_all_patterns, summarize_bias
from ai.market_llm                 import generate_market_insight

# Safe charts import — avoids "from dashboard.charts" circular name conflict
_charts_path = pathlib.Path(__file__).parent / "charts.py"
_spec = importlib.util.spec_from_file_location("_charts", _charts_path)
_charts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_charts)
make_candle_chart          = _charts.make_candle_chart
make_prediction_comparison = _charts.make_prediction_comparison
make_indicator_panel       = _charts.make_indicator_panel
make_delta_gauge           = _charts.make_delta_gauge

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Orbitron:wght@700;900&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg-deep:     #060b17;
  --bg-panel:    rgba(10,18,35,0.9);
  --bg-card:     rgba(15,26,50,0.85);
  --border-glow: rgba(0,245,255,0.18);
  --cyan:        #00f5ff;
  --amber:       #ffb800;
  --magenta:     #ff006e;
  --green:       #00e676;
  --red:         #ff4d6d;
  --text-primary:#e2e8f0;
  --text-muted:  #7c8db0;
  --font-display:'Orbitron', monospace;
  --font-body:   'Rajdhani', sans-serif;
  --font-mono:   'JetBrains Mono', monospace;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: var(--bg-deep);
  background-image:
    radial-gradient(ellipse 80% 50% at 20% 10%, rgba(0,245,255,0.05) 0%, transparent 60%),
    radial-gradient(ellipse 60% 40% at 80% 80%, rgba(255,0,110,0.04) 0%, transparent 60%);
  font-family: var(--font-body);
  color: var(--text-primary);
  min-height: 100vh;
}
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-deep); }
::-webkit-scrollbar-thumb { background: var(--border-glow); border-radius: 3px; }
.sidebar {
  position: fixed; top: 0; left: 0; bottom: 0; width: 220px;
  background: linear-gradient(180deg, rgba(0,15,40,0.97) 0%, rgba(6,11,23,0.99) 100%);
  border-right: 1px solid var(--border-glow);
  padding: 28px 20px; z-index: 100;
  display: flex; flex-direction: column; gap: 8px;
}
.sidebar-logo {
  font-family: var(--font-display); font-size: 1.3rem; font-weight: 900;
  background: linear-gradient(135deg, var(--cyan), var(--magenta));
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  letter-spacing: 1px; margin-bottom: 4px;
}
.sidebar-sub {
  font-size: 0.7rem; color: var(--text-muted);
  letter-spacing: 3px; text-transform: uppercase; margin-bottom: 28px;
}
.nav-item {
  display: flex; align-items: center; gap: 10px;
  padding: 10px 14px; border-radius: 8px; color: var(--text-muted);
  font-size: 0.85rem; font-weight: 500; letter-spacing: 0.5px;
  cursor: pointer; transition: all 0.2s ease;
  border: 1px solid transparent; text-decoration: none;
}
.nav-item:hover { color: var(--cyan); background: rgba(0,245,255,0.06); border-color: rgba(0,245,255,0.15); }
.sidebar-version { margin-top: auto; font-size: 0.65rem; color: rgba(124,141,176,0.4); text-align: center; letter-spacing: 2px; }
.main-content { margin-left: 220px; padding: 28px 32px; max-width: 1600px; }
.page-header {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 28px; padding-bottom: 20px;
  border-bottom: 1px solid rgba(255,255,255,0.06);
}
.page-title { font-family: var(--font-display); font-size: 1.6rem; font-weight: 700; color: var(--text-primary); letter-spacing: 1px; }
.live-badge {
  display: flex; align-items: center; gap: 6px;
  background: rgba(0,230,118,0.1); border: 1px solid rgba(0,230,118,0.3);
  border-radius: 20px; padding: 6px 14px;
  font-size: 0.75rem; font-family: var(--font-mono); color: var(--green); letter-spacing: 1px;
}
.live-dot { width: 7px; height: 7px; background: var(--green); border-radius: 50%; animation: pulse 1.5s infinite; }
@keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.4;transform:scale(0.8)} }
.glass-card {
  background: var(--bg-card); border: 1px solid var(--border-glow); border-radius: 14px;
  padding: 22px 24px; backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.glass-card:hover { border-color: rgba(0,245,255,0.3); box-shadow: 0 0 24px rgba(0,245,255,0.06); }
.kpi-grid { display: grid; grid-template-columns: repeat(4,1fr); gap: 16px; margin-bottom: 24px; }
.kpi-card {
  background: var(--bg-card); border: 1px solid var(--border-glow); border-radius: 14px;
  padding: 20px 22px; position: relative; overflow: hidden; transition: all 0.25s ease;
}
.kpi-card::before {
  content:''; position:absolute; top:0;left:0;right:0; height:2px;
  background: var(--accent-color, var(--cyan)); opacity:0.7;
}
.kpi-card:hover { transform:translateY(-2px); box-shadow:0 8px 32px rgba(0,0,0,0.4); }
.kpi-label { font-size:0.7rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:2px; margin-bottom:10px; }
.kpi-value { font-family:var(--font-mono); font-size:1.7rem; font-weight:500; line-height:1; margin-bottom:6px; }
.kpi-change { font-size:0.8rem; font-family:var(--font-mono); }
.kpi-icon { position:absolute; top:16px; right:18px; font-size:1.4rem; opacity:0.25; }
.section-header { display:flex; align-items:center; gap:10px; margin-bottom:16px; }
.section-title { font-family:var(--font-display); font-size:0.95rem; font-weight:700; color:var(--text-primary); letter-spacing:1.5px; text-transform:uppercase; }
.section-line { flex:1; height:1px; background:linear-gradient(90deg,rgba(0,245,255,0.3),transparent); }
.section-dot { width:6px; height:6px; border-radius:50%; background:var(--cyan); box-shadow:0 0 8px var(--cyan); }
.pattern-pill { display:inline-flex; align-items:center; gap:8px; padding:7px 14px; border-radius:24px; font-size:0.8rem; font-weight:600; margin:4px; letter-spacing:0.5px; }
.pattern-bullish { background:rgba(0,230,118,0.12); border:1px solid rgba(0,230,118,0.35); color:var(--green); }
.pattern-bearish { background:rgba(255,77,109,0.12); border:1px solid rgba(255,77,109,0.35); color:var(--red); }
.pattern-neutral { background:rgba(255,184,0,0.1); border:1px solid rgba(255,184,0,0.3); color:var(--amber); }
.signal-row { display:flex; align-items:center; justify-content:space-between; padding:9px 0; border-bottom:1px solid rgba(255,255,255,0.04); font-size:0.85rem; }
.signal-name { color:var(--text-muted); font-weight:500; }
.signal-val-bullish { color:var(--green); font-family:var(--font-mono); font-size:0.8rem; }
.signal-val-bearish { color:var(--red); font-family:var(--font-mono); font-size:0.8rem; }
.signal-val-neutral { color:var(--amber); font-family:var(--font-mono); font-size:0.8rem; }
.insight-box {
  background:linear-gradient(135deg,rgba(0,245,255,0.04) 0%,rgba(255,0,110,0.03) 100%);
  border:1px solid rgba(0,245,255,0.2); border-radius:12px;
  padding:20px 24px; font-size:0.95rem; line-height:1.7;
  color:var(--text-primary); position:relative;
}
.insight-box::before {
  content:'◈ AI INSIGHT'; position:absolute; top:-10px; left:20px;
  background:var(--bg-deep); padding:2px 10px; font-size:0.65rem;
  color:var(--cyan); letter-spacing:3px; font-family:var(--font-mono);
}
.fg-bar-wrapper { margin-top:10px; }
.fg-bar { height:8px; border-radius:4px; background:linear-gradient(90deg,#ff4d6d 0%,#ff8c42 25%,#ffb800 50%,#8bc34a 75%,#00e676 100%); position:relative; margin-bottom:6px; }
.fg-needle { position:absolute; top:-4px; width:4px; height:16px; background:white; border-radius:2px; transform:translateX(-50%); box-shadow:0 0 8px rgba(255,255,255,0.6); transition:left 0.5s ease; }
.fg-labels { display:flex; justify-content:space-between; font-size:0.65rem; color:var(--text-muted); letter-spacing:1px; }
.two-col { display:grid; grid-template-columns:1fr 1fr; gap:20px; margin-bottom:24px; }
.three-col { display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; margin-bottom:24px; }
.full-row { margin-bottom:24px; }
.level-tag { display:inline-block; padding:4px 10px; border-radius:6px; font-family:var(--font-mono); font-size:0.8rem; margin:3px; }
.support-tag    { background:rgba(0,230,118,0.1); color:var(--green); border:1px solid rgba(0,230,118,0.25); }
.resistance-tag { background:rgba(255,77,109,0.1); color:var(--red);   border:1px solid rgba(255,77,109,0.25); }
.error-box { background:rgba(255,77,109,0.1); border:1px solid rgba(255,77,109,0.4); border-radius:10px; padding:20px 24px; font-family:monospace; font-size:0.85rem; color:#ff8fa3; white-space:pre-wrap; }
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_df() -> pd.DataFrame:
    try:
        df = pd.read_csv(DATA_FILE)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = add_features(df)
        return df
    except Exception as exc:
        logger.warning("Failed to load market data: %s", exc)
        return pd.DataFrame()

def _color_change(pct):  return "#00e676" if pct >= 0 else "#ff4d6d"
def _arrow(pct):         return "▲" if pct >= 0 else "▼"
def _kpi_color(pred, cur): return "#00e676" if pred >= cur else "#ff4d6d"

def _empty_fig(msg="No data"):
    return go.Figure().update_layout(
        template="plotly_dark", paper_bgcolor="#0a0e1a", plot_bgcolor="#0a0e1a",
        height=400,
        annotations=[dict(text=msg, xref="paper", yref="paper",
                          x=0.5, y=0.5, showarrow=False,
                          font=dict(size=14, color="#7c8db0"))],
    )

# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Crypto AI Dashboard",
    update_title=None,
    suppress_callback_exceptions=True,
)

app.index_string = app.index_string.replace(
    "</head>",
    f"<style>{CUSTOM_CSS}</style></head>",
)

sidebar = html.Div(className="sidebar", children=[
    html.Div("CRYPTOQUANT", className="sidebar-logo"),
    html.Div("AI RESEARCH PLATFORM", className="sidebar-sub"),
    html.A("⬡  Market Overview",   href="#overview",    className="nav-item"),
    html.A("⬡  AI Predictions",    href="#predictions", className="nav-item"),
    html.A("⬡  Pattern Analysis",  href="#analysis",    className="nav-item"),
    html.A("⬡  Indicators",        href="#indicators",  className="nav-item"),
    html.A("⬡  AI Market Insight", href="#insight",     className="nav-item"),
    html.Div("v2.0 · OPEN SOURCE", className="sidebar-version"),
])

app.layout = html.Div([
    dcc.Interval(id="interval", interval=60_000, n_intervals=0),
    sidebar,
    html.Div(id="main-content", className="main-content"),
])


# ─────────────────────────────────────────────────────────────────────────────
# Main callback
# ─────────────────────────────────────────────────────────────────────────────

def _safe_pred(price: float) -> dict:
    return {"price": price, "lower": price * 0.995, "upper": price * 1.005}


@app.callback(
    Output("main-content", "children"),
    Input("interval", "n_intervals"),
)
def update_dashboard(_n):
    # ── Live price ──────────────────────────────────────────────────────────
    try:
        live = get_live_price()
    except Exception:
        logger.error("get_live_price:\n%s", traceback.format_exc())
        live = {"price": 0.0, "change_24h": 0.0, "volume_24h": 0.0, "market_cap": 0.0}

    try:
        fg = get_fear_greed()
    except Exception:
        fg = {"value": 50, "label": "Neutral"}

    price     = live["price"]
    change_24 = live["change_24h"]
    vol_24    = live["volume_24h"]
    mcap      = live["market_cap"]

    # ── Historical data ──────────────────────────────────────────────────────
    df = _load_df()
    has_data = not df.empty

    if has_data and price == 0.0:
        price = float(df["close"].iloc[-1])
    if has_data and price > 0:
        df.iloc[-1, df.columns.get_loc("close")] = price

    # ── Model predictions ────────────────────────────────────────────────────
    try:
        arima_res = predict_arima()
    except Exception:
        logger.warning("predict_arima:\n%s", traceback.format_exc())
        arima_res = _safe_pred(price)

    try:
        lstm_res = predict_lstm()
    except Exception:
        logger.warning("predict_lstm:\n%s", traceback.format_exc())
        lstm_res = _safe_pred(price)

    try:
        hybrid_res = hybrid_prediction()
    except Exception:
        logger.warning("hybrid_prediction:\n%s", traceback.format_exc())
        hybrid_res = {
            "price": (arima_res["price"] + lstm_res["price"]) / 2,
            "lower": min(arima_res["lower"], lstm_res["lower"]),
            "upper": max(arima_res["upper"], lstm_res["upper"]),
        }

    predictions = {"arima": arima_res, "lstm": lstm_res, "hybrid": hybrid_res}

    # ── Analysis ─────────────────────────────────────────────────────────────
    try:
        sr = compute_support_resistance(df) if has_data else {"support": [], "resistance": []}
    except Exception:
        logger.warning("support_resistance:\n%s", traceback.format_exc())
        sr = {"support": [], "resistance": []}

    try:
        signals = get_indicator_signals(df) if has_data else {}
    except Exception:
        logger.warning("indicator_signals:\n%s", traceback.format_exc())
        signals = {}

    try:
        patterns = detect_all_patterns(df) if has_data else []
    except Exception:
        logger.warning("pattern_detection:\n%s", traceback.format_exc())
        patterns = []

    bias, bias_prob = summarize_bias(patterns)

    # ── AI insight ────────────────────────────────────────────────────────────
    try:
        insight_text = generate_market_insight({
            "price": price, "change_24h": change_24,
            "fear_greed": fg["value"], "fear_greed_label": fg["label"],
            "arima": arima_res["price"], "lstm": lstm_res["price"],
            "hybrid": hybrid_res["price"],
            "patterns": patterns, "signals": signals, "support_resistance": sr,
        })
    except Exception:
        logger.warning("market_insight:\n%s", traceback.format_exc())
        insight_text = "Market insight temporarily unavailable."

    # ── Charts ────────────────────────────────────────────────────────────────
    try:
        fig_candle = make_candle_chart(df, predictions, sr) if has_data else _empty_fig("Run main_pipeline.py to load data")
    except Exception:
        logger.error("candle_chart:\n%s", traceback.format_exc())
        fig_candle = _empty_fig("Chart error — check terminal logs")

    try:
        fig_compare = make_prediction_comparison(price, predictions)
    except Exception:
        logger.error("prediction_comparison:\n%s", traceback.format_exc())
        fig_compare = _empty_fig("Chart error — check terminal logs")

    try:
        fig_ind = make_indicator_panel(df) if has_data else _empty_fig("No indicator data")
    except Exception:
        logger.error("indicator_panel:\n%s", traceback.format_exc())
        fig_ind = _empty_fig("Chart error — check terminal logs")

    try:
        fig_delta = make_delta_gauge(price, predictions)
    except Exception:
        logger.error("delta_gauge:\n%s", traceback.format_exc())
        fig_delta = _empty_fig("Chart error — check terminal logs")

    # ── KPI helpers ────────────────────────────────────────────────────────────
    def kpi(label, value, sub, accent, icon):
        return html.Div(className="kpi-card", style={"--accent-color": accent}, children=[
            html.Div(icon, className="kpi-icon"),
            html.Div(label, className="kpi-label"),
            html.Div(value, className="kpi-value", style={"color": accent}),
            html.Div(sub,   className="kpi-change", style={"color": accent}),
        ])

    def sh(title):
        return html.Div(className="section-header", children=[
            html.Div(className="section-dot"),
            html.Div(title, className="section-title"),
            html.Div(className="section-line"),
        ])

    arima_pct  = (arima_res["price"]  - price) / price * 100 if price else 0
    lstm_pct   = (lstm_res["price"]   - price) / price * 100 if price else 0
    hybrid_pct = (hybrid_res["price"] - price) / price * 100 if price else 0

    fg_color = "#00e676" if fg["value"] >= 60 else "#ff4d6d" if fg["value"] <= 40 else "#ffb800"

    # ── Layout ────────────────────────────────────────────────────────────────
    return html.Div([
        # Header
        html.Div(className="page-header", children=[
            html.Div("Crypto AI Dashboard", className="page-title"),
            html.Div(className="live-badge", children=[
                html.Div(className="live-dot"),
                html.Span("LIVE"),
            ]),
        ]),

        # KPI cards
        html.Div(id="overview", className="kpi-grid", children=[
            kpi("BTC / USD",        f"${price:,.2f}",             f"{_arrow(change_24)} {abs(change_24):.2f}% (24h)", _color_change(change_24), "₿"),
            kpi("ARIMA Forecast",   f"${arima_res['price']:,.2f}", f"{_arrow(arima_pct)} {abs(arima_pct):.2f}%",      _kpi_color(arima_res['price'], price), "◈"),
            kpi("LSTM Forecast",    f"${lstm_res['price']:,.2f}",  f"{_arrow(lstm_pct)} {abs(lstm_pct):.2f}%",        _kpi_color(lstm_res['price'], price), "⬡"),
            kpi("Hybrid Forecast",  f"${hybrid_res['price']:,.2f}",f"{_arrow(hybrid_pct)} {abs(hybrid_pct):.2f}%",   _kpi_color(hybrid_res['price'], price), "⟁"),
        ]),

        # Meta row
        html.Div(className="three-col", children=[
            html.Div(className="glass-card", children=[
                sh("MARKET STATS"),
                html.Div(className="signal-row", children=[html.Span("Market Cap",   className="signal-name"), html.Span(f"${mcap/1e9:,.1f}B",   className="signal-val-neutral")]),
                html.Div(className="signal-row", children=[html.Span("24h Volume",   className="signal-name"), html.Span(f"${vol_24/1e9:,.1f}B", className="signal-val-neutral")]),
                html.Div(className="signal-row", children=[html.Span("Overall Bias", className="signal-name"),
                    html.Span(f"{bias}  {bias_prob*100:.0f}%",
                              className=f"signal-val-{'bullish' if bias=='Bullish' else 'bearish' if bias=='Bearish' else 'neutral'}")]),
            ]),
            html.Div(className="glass-card", children=[
                sh("FEAR & GREED"),
                html.Div(style={"textAlign": "center", "padding": "6px 0 10px"}, children=[
                    html.Div(str(fg["value"]), style={"fontFamily": "'JetBrains Mono',monospace", "fontSize": "2.4rem", "color": fg_color}),
                    html.Div(fg["label"], style={"color": fg_color, "fontSize": "0.8rem", "letterSpacing": "2px", "textTransform": "uppercase"}),
                ]),
                html.Div(className="fg-bar-wrapper", children=[
                    html.Div(className="fg-bar", children=[html.Div(className="fg-needle", style={"left": f"{fg['value']}%"})]),
                    html.Div(className="fg-labels", children=[html.Span("Fear"), html.Span("Neutral"), html.Span("Greed")]),
                ]),
            ]),
            html.Div(className="glass-card", children=[
                sh("KEY LEVELS"),
                html.Div("RESISTANCE", style={"color": "#ff4d6d", "fontSize": "0.65rem", "letterSpacing": "2px", "marginBottom": "6px"}),
                html.Div([html.Span(f"${r:,.0f}", className="level-tag resistance-tag") for r in reversed(sr.get("resistance", [])[-3:])]),
                html.Hr(style={"borderColor": "rgba(255,255,255,0.06)", "margin": "10px 0"}),
                html.Div("SUPPORT", style={"color": "#00e676", "fontSize": "0.65rem", "letterSpacing": "2px", "marginBottom": "6px"}),
                html.Div([html.Span(f"${s:,.0f}", className="level-tag support-tag") for s in reversed(sr.get("support", [])[-3:])]),
            ]),
        ]),

        # Main chart
        html.Div(id="predictions", className="full-row glass-card", style={"padding": "10px"},
                 children=[dcc.Graph(figure=fig_candle, config={"displayModeBar": False})]),

        # Comparison + delta
        html.Div(className="two-col", children=[
            html.Div(className="glass-card", style={"padding": "10px"}, children=[dcc.Graph(figure=fig_compare, config={"displayModeBar": False})]),
            html.Div(className="glass-card", style={"padding": "10px"}, children=[dcc.Graph(figure=fig_delta,   config={"displayModeBar": False})]),
        ]),

        # Patterns + signals
        html.Div(id="analysis", className="two-col", children=[
            html.Div(className="glass-card", children=[
                sh("DETECTED PATTERNS"),
                html.Div([
                    html.Div(className=f"pattern-pill pattern-{p['bias']}", children=[
                        html.Span("▲" if p["bias"]=="bullish" else "▼"), html.Span(p["pattern"]),
                        html.Span(f"{p['probability']*100:.0f}%", style={"opacity":"0.6","fontSize":"0.72rem"}),
                    ]) for p in patterns
                ] or [html.Div("No strong patterns detected.", style={"color":"#7c8db0","fontSize":"0.85rem","padding":"8px 0"})]),
                html.Br(),
                html.Div([html.Div(p["description"], style={"fontSize":"0.82rem","color":"#a0aec0","padding":"6px 0","borderBottom":"1px solid rgba(255,255,255,0.04)"}) for p in patterns]),
            ]),
            html.Div(id="indicators", className="glass-card", children=[
                sh("INDICATOR SIGNALS"),
                html.Div([
                    html.Div(className="signal-row", children=[
                        html.Span(ind, className="signal-name"),
                        html.Span(label, className=f"signal-val-{bias_s}"),
                    ]) for ind, (label, bias_s) in signals.items()
                ] or [html.Div("Load market data to see signals.", style={"color":"#7c8db0","fontSize":"0.85rem"})]),
            ]),
        ]),

        # AI insight
        html.Div(id="insight", className="full-row", children=[
            sh("AI MARKET COMMENTARY"),
            html.Div(insight_text, className="insight-box"),
        ]),

        # Indicator charts
        html.Div(className="full-row glass-card", style={"padding": "10px"},
                 children=[dcc.Graph(figure=fig_ind, config={"displayModeBar": False})]),

        html.Div("CryptoQuant AI Dashboard · Open Source · Data: CoinGecko + Binance",
                 style={"textAlign":"center","color":"#2d3748","padding":"32px 0 16px","fontSize":"0.72rem","letterSpacing":"2px"}),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_dashboard(debug=False, port=8050):
    logger.info("Starting Crypto AI Dashboard on http://localhost:%d", port)
    app.run(debug=debug, port=port, host="0.0.0.0")


if __name__ == "__main__":
    run_dashboard(debug=True)
