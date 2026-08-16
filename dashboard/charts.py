"""
Charts — all Plotly figure builders for the dashboard.
Each function returns a go.Figure; the dashboard simply calls dcc.Graph(figure=…).
"""

import numpy as np
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots

# ── Shared theme colours ──────────────────────────────────────────────────────
DARK_BG    = "#0a0e1a"
GRID_COLOR = "rgba(255,255,255,0.06)"
CYAN       = "#00f5ff"
AMBER      = "#ffb800"
MAGENTA    = "#ff006e"
GREEN      = "#00e676"
RED_SOFT   = "#ff4d6d"
WHITE      = "#e2e8f0"

# ── Base layout (NO xaxis/yaxis here — set per-chart to avoid duplicate-kwarg errors) ──
LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor=DARK_BG,
    plot_bgcolor=DARK_BG,
    font=dict(family="'Rajdhani', 'JetBrains Mono', monospace", color=WHITE, size=12),
    margin=dict(l=50, r=30, t=55, b=40),
    legend=dict(
        bgcolor="rgba(0,0,0,0.4)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
    ),
)

# Reusable single-axis style
_AX = dict(gridcolor=GRID_COLOR, zeroline=False)


def _apply_base(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        **LAYOUT_BASE,
        xaxis=_AX,
        yaxis=_AX,
        title=dict(text=title, font=dict(size=15)),
        height=height,
    )
    return fig


def _hex_to_rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"{r},{g},{b}"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Candlestick + Model Forecasts
# ─────────────────────────────────────────────────────────────────────────────

def make_candle_chart(
    df: pd.DataFrame,
    predictions: dict,
    support_resistance: dict | None = None,
) -> go.Figure:
    df_chart  = df.tail(120).copy()
    last_time = df_chart["timestamp"].iloc[-1]
    next_time = last_time + pd.Timedelta(hours=1)
    cur_price = float(df_chart["close"].iloc[-1])

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )

    # ── Candlesticks ──────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df_chart["timestamp"],
        open=df_chart["open"],
        high=df_chart["high"],
        low=df_chart["low"],
        close=df_chart["close"],
        name="BTC/USD",
        increasing_line_color=GREEN,
        decreasing_line_color=RED_SOFT,
        increasing_fillcolor="rgba(0,230,118,0.3)",
        decreasing_fillcolor="rgba(255,77,109,0.3)",
    ), row=1, col=1)

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    if "bb_upper" in df_chart.columns:
        fig.add_trace(go.Scatter(
            x=df_chart["timestamp"], y=df_chart["bb_upper"],
            name="BB Upper", line=dict(color="rgba(255,184,0,0.4)", width=1, dash="dot"),
            showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df_chart["timestamp"], y=df_chart["bb_lower"],
            name="BB Lower", line=dict(color="rgba(255,184,0,0.4)", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(255,184,0,0.04)",
            showlegend=False,
        ), row=1, col=1)

    # ── EMA overlays ──────────────────────────────────────────────────────────
    if "ema_20" in df_chart.columns:
        fig.add_trace(go.Scatter(
            x=df_chart["timestamp"], y=df_chart["ema_20"],
            name="EMA 20", line=dict(color=CYAN, width=1),
        ), row=1, col=1)
    if "ema_50" in df_chart.columns:
        fig.add_trace(go.Scatter(
            x=df_chart["timestamp"], y=df_chart["ema_50"],
            name="EMA 50", line=dict(color=AMBER, width=1),
        ), row=1, col=1)

    # ── Prediction lines with confidence bands ────────────────────────────────
    def _add_pred(label, color, pred_dict):
        price = pred_dict["price"]
        lower = pred_dict.get("lower", price * 0.995)
        upper = pred_dict.get("upper", price * 1.005)

        fig.add_trace(go.Scatter(
            x=[last_time, next_time, next_time, last_time],
            y=[cur_price, upper, lower, cur_price],
            fill="toself",
            fillcolor=f"rgba({_hex_to_rgb(color)},0.08)",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=[last_time, next_time],
            y=[cur_price, price],
            mode="lines+markers",
            name=label,
            line=dict(color=color, width=2.5, dash="dash"),
            marker=dict(size=[6, 12], symbol=["circle", "diamond"]),
        ), row=1, col=1)

        fig.add_annotation(
            x=next_time, y=price,
            text=f"  {label}: ${price:,.0f}",
            showarrow=False,
            font=dict(color=color, size=11),
            xanchor="left",
        )

    _add_pred("ARIMA",  AMBER,   predictions["arima"])
    _add_pred("LSTM",   CYAN,    predictions["lstm"])
    _add_pred("HYBRID", MAGENTA, predictions["hybrid"])

    # ── Support / Resistance zones ────────────────────────────────────────────
    if support_resistance:
        for lvl in support_resistance.get("support", []):
            fig.add_hline(y=lvl, line=dict(color=GREEN, width=0.8, dash="dot"),
                          annotation_text=f"S ${lvl:,.0f}",
                          annotation_font_color=GREEN, row=1, col=1)
        for lvl in support_resistance.get("resistance", []):
            fig.add_hline(y=lvl, line=dict(color=RED_SOFT, width=0.8, dash="dot"),
                          annotation_text=f"R ${lvl:,.0f}",
                          annotation_font_color=RED_SOFT, row=1, col=1)

    # ── Volume bars ───────────────────────────────────────────────────────────
    colors = [GREEN if c >= o else RED_SOFT
              for c, o in zip(df_chart["close"], df_chart["open"])]
    fig.add_trace(go.Bar(
        x=df_chart["timestamp"],
        y=df_chart["volume"],
        name="Volume",
        marker_color=colors,
        opacity=0.6,
        showlegend=False,
    ), row=2, col=1)

    # ── Layout (xaxis/yaxis set explicitly — NOT via **LAYOUT_BASE) ───────────
    fig.update_layout(
        **LAYOUT_BASE,
        height=700,
        title=dict(text="BTC/USD  ·  Price Chart & AI Forecasts", font=dict(size=15)),
        xaxis=dict(rangeslider=dict(visible=False), gridcolor=GRID_COLOR, zeroline=False),
        xaxis2=dict(gridcolor=GRID_COLOR, zeroline=False),
        yaxis=dict(gridcolor=GRID_COLOR, zeroline=False),
        yaxis2=dict(gridcolor=GRID_COLOR, zeroline=False),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Prediction Comparison
# ─────────────────────────────────────────────────────────────────────────────

def make_prediction_comparison(current: float, predictions: dict) -> go.Figure:
    models = ["ARIMA", "LSTM", "HYBRID"]
    prices = [predictions["arima"]["price"], predictions["lstm"]["price"], predictions["hybrid"]["price"]]
    lowers = [predictions["arima"].get("lower", p * 0.995) for p in prices]
    uppers = [predictions["arima"].get("upper", p * 1.005) for p in prices]
    colors = [AMBER, CYAN, MAGENTA]

    fig = go.Figure()

    fig.add_hline(
        y=current,
        line=dict(color=WHITE, width=1.5, dash="dot"),
        annotation_text=f"Current  ${current:,.0f}",
        annotation_font_color=WHITE,
    )

    for name, price, lower, upper, color in zip(models, prices, lowers, uppers, colors):
        diff = price - current
        sign = "▲" if diff >= 0 else "▼"
        pct  = diff / current * 100 if current else 0
        fig.add_trace(go.Bar(
            x=[name],
            y=[price],
            name=f"{name}  {sign}{abs(pct):.2f}%",
            marker_color=color,
            marker_line=dict(color=color, width=2),
            opacity=0.85,
            error_y=dict(
                type="data", symmetric=False,
                array=[upper - price], arrayminus=[price - lower],
                color=color, thickness=2, width=8,
            ),
            text=[f"${price:,.0f}"],
            textposition="outside",
            textfont=dict(color=color, size=13),
        ))

    _apply_base(fig, "AI Model Predictions vs Current Market Price", 420)
    fig.update_layout(
        bargap=0.35,
        showlegend=True,
        yaxis=dict(
            range=[min(lowers) * 0.998, max(uppers) * 1.002],
            gridcolor=GRID_COLOR,
            zeroline=False,
        ),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. RSI + MACD indicator panel
# ─────────────────────────────────────────────────────────────────────────────

def make_indicator_panel(df: pd.DataFrame) -> go.Figure:
    df_chart = df.tail(120).copy()

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.5],
        vertical_spacing=0.05,
        subplot_titles=["RSI (14)", "MACD"],
    )

    if "rsi" in df_chart.columns:
        fig.add_trace(go.Scatter(
            x=df_chart["timestamp"], y=df_chart["rsi"],
            name="RSI", line=dict(color=CYAN, width=1.5),
        ), row=1, col=1)
        fig.add_hline(y=70, line=dict(color=RED_SOFT, dash="dot", width=1), row=1, col=1)
        fig.add_hline(y=30, line=dict(color=GREEN,    dash="dot", width=1), row=1, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="rgba(255,255,255,0.03)", line_width=0, row=1, col=1)

    if "macd" in df_chart.columns:
        hist_colors = [GREEN if v >= 0 else RED_SOFT
                       for v in df_chart["macd_hist"].fillna(0)]
        fig.add_trace(go.Bar(
            x=df_chart["timestamp"], y=df_chart["macd_hist"],
            name="Histogram", marker_color=hist_colors, opacity=0.7,
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df_chart["timestamp"], y=df_chart["macd"],
            name="MACD", line=dict(color=CYAN, width=1.5),
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df_chart["timestamp"], y=df_chart["macd_signal"],
            name="Signal", line=dict(color=AMBER, width=1.5),
        ), row=2, col=1)

    fig.update_layout(
        **LAYOUT_BASE,
        height=460,
        xaxis=_AX,
        yaxis=_AX,
        xaxis2=_AX,
        yaxis2=_AX,
        title=dict(text="Technical Indicators", font=dict(size=15)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Prediction delta gauge
# ─────────────────────────────────────────────────────────────────────────────

def make_delta_gauge(current: float, predictions: dict) -> go.Figure:
    models = ["ARIMA", "LSTM", "HYBRID"]
    pcts = [
        (predictions["arima"]["price"]  - current) / current * 100 if current else 0,
        (predictions["lstm"]["price"]   - current) / current * 100 if current else 0,
        (predictions["hybrid"]["price"] - current) / current * 100 if current else 0,
    ]
    colors = [GREEN if p >= 0 else RED_SOFT for p in pcts]

    fig = go.Figure(go.Bar(
        x=pcts,
        y=models,
        orientation="h",
        marker_color=colors,
        text=[f"{p:+.2f}%" for p in pcts],
        textposition="outside",
        textfont=dict(size=13),
    ))

    fig.add_vline(x=0, line=dict(color=WHITE, width=1.5))
    _apply_base(fig, "Predicted Move from Current Price (%)", 260)
    fig.update_layout(
        xaxis=dict(zeroline=True, zerolinecolor=WHITE, gridcolor=GRID_COLOR),
    )
    return fig