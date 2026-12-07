"""Shared helpers: data loading (cached once per server), colours, small UI pieces."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
MAIN = "#5B3A9E"
GREEN = "seagreen"


# ---------- cached loaders: run once, shared by every visitor ----------
@st.cache_resource(show_spinner="Loading PCA model…")
def load_pca():
    z = np.load(DATA / "shoe_pca.npz")
    pca = {k: z[k] for k in z.files}
    pca["rotation"] = pca["rotation"].astype(np.float64)
    pca["images"] = pca["images"]                       # 2000 x 4096, uint8 (0-255), column-major 64x64
    pca["results"] = json.loads((DATA / "pca_results.json").read_text())
    pca["meta"] = pd.read_csv(DATA / "shoes_meta.csv")
    return pca


@st.cache_resource(show_spinner="Running the Data 1 models…")
def load_data1():
    import data1_calc as c
    rate = c.load_rate(DATA / "rate_final.csv")
    return dict(rate=rate, d1=c.compute_d1(rate), std=c.compute_std(rate, DATA / "rate_cells.csv"))


@st.cache_resource(show_spinner="Loading accident reports…")
def load_data2():
    import data2_calc as c
    return c.load_all()


# ---------- shoe pictures ----------
def shoe_img(pixels, highlight=False, scale=3):
    """64x64 grey picture (values 0-1, stored column by column like R) -> RGB array for st.image."""
    m = np.clip(np.asarray(pixels, dtype=float), 0, 1).reshape(64, 64, order="F")
    m = np.kron(m, np.ones((scale, scale)))
    rgb = np.repeat((m * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    if highlight:
        b = 2 * scale
        col = np.array([0x5B, 0x3A, 0x9E], np.uint8)
        rgb[:b], rgb[-b:], rgb[:, :b], rgb[:, -b:] = col, col, col, col
    return rgb


def signed_img(values, highlight=False):
    """grey = 0, white = +, black = - (scaled by the largest absolute value)"""
    v = np.asarray(values, dtype=float)
    s = np.max(np.abs(v)) or 1.0
    return shoe_img(0.5 + v / (2 * s), highlight)


# ---------- small UI pieces ----------
def box(text, kind="note"):
    styles = {
        "note": "background:#F4F0FB;color:#3A2470;border-left:4px solid #5B3A9E;",
        "warn": "background:#FFF8E6;color:#5C4813;border:1px solid #F3E2B3;border-radius:10px;",
        "learn": "background:#E8F5E9;border-left:4px solid seagreen;",
        "finding": "background:#f1f6fa;color:#243746;border-left:4px solid #0072B2;",
        "next": "border:1px dashed seagreen;border-radius:5px;",
        "intro": "background:#f8f9fa;border:1px solid #e3e6e8;border-radius:6px;",
    }
    st.markdown(f"<div style='{styles[kind]}padding:10px 14px;margin:8px 0;font-size:0.95rem;'>{text}</div>",
                unsafe_allow_html=True)


def learn(body, title="Observation & What We Learned"):
    box(f"<b>{title}</b><br>{body}", "learn")


def next_q(body, title="Next Questions"):
    box(f"<b>{title}</b><br>{body}", "next")


def big_card(label, value, color=None, border=GREEN, bg="#F2F8F4", sub=None):
    c = f"color:{color};" if color else ""
    s = f"<div style='font-size:0.85rem;color:#555'>{sub}</div>" if sub else ""
    st.markdown(f"<div style='border:1.5px solid {border};background:{bg};border-radius:10px;padding:10px 14px;"
                f"margin-bottom:8px'><div style='font-weight:600'>{label}</div>"
                f"<div style='font-size:1.8rem;font-weight:700;{c}'>{value}</div>{s}</div>",
                unsafe_allow_html=True)


def plotly_base(fig, height=None, **kw):
    kw.setdefault("margin", dict(l=10, r=10, t=40, b=10))
    fig.update_layout(template="simple_white", font=dict(size=13), **({"height": height} if height else {}), **kw)
    return fig


def html_table(df, height=None):
    h = f"max-height:{height}px;overflow-y:auto;" if height else ""
    st.markdown(f"<div style='{h}'>" + df.to_html(index=False, escape=False, classes="tafs-table") + "</div>",
                unsafe_allow_html=True)


CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
table.tafs-table {border-collapse: collapse; width: 100%; font-size: 0.9rem;}
table.tafs-table th, table.tafs-table td {border-bottom: 1px solid #e5e5e5; padding: 6px 8px; text-align: left; vertical-align: top;}
table.tafs-table tr:nth-child(even) td {background: #fafafa;}
mark {background: #ffe066; padding: 0 2px;}
div[data-testid="stMetricValue"] {color: #5B3A9E;}
</style>
"""
