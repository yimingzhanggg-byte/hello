"""Terminal/Lichess-inspired CSS theme for BridgeFish V0.1."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    /* Global sleek dark-terminal tone */
    .stApp {
        background-color: #0e1117;
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.0rem;
        padding-bottom: 1.5rem;
        max-width: 1480px;
    }
    /* Header bar */
    .bf-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #262c36;
        padding-bottom: 0.55rem;
        margin-bottom: 0.75rem;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .bf-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        color: #f8fafc;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .bf-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 4px;
        font-size: 0.76rem;
        font-weight: 600;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        margin-left: 0.4rem;
    }
    .bf-badge-pimc {
        background-color: #3b2f13;
        color: #fbbf24;
        border: 1px solid #785a1a;
    }
    .bf-badge-bm {
        background-color: #172536;
        color: #60a5fa;
        border: 1px solid #2b4c73;
    }
    /* Stockfish Evaluation Bar */
    .bf-eval-wrap {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 0.35rem;
    }
    .bf-eval-num {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .bf-eval-bar-outer {
        width: 42px;
        height: 410px;
        border: 1px solid #475569;
        border-radius: 4px;
        overflow: hidden;
        position: relative;
        background: #111318;
        display: flex;
        flex-direction: column;
    }
    .bf-eval-black {
        background: #181b20;
        width: 100%;
        transition: height 0.25s ease;
    }
    .bf-eval-white {
        background: #f1f5f9;
        width: 100%;
        transition: height 0.25s ease;
    }
    .bf-eval-midline {
        position: absolute;
        top: 50%;
        left: 0;
        right: 0;
        height: 2px;
        background: #ef4444;
        opacity: 0.8;
        z-index: 5;
    }
    .bf-eval-sub {
        font-size: 0.72rem;
        color: #94a3b8;
        text-align: center;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        line-height: 1.3;
    }
    /* Bridge table */
    .bf-table-box {
        background: #13221c;
        border: 1px solid #264236;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
    }
    .bf-trick-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        grid-template-rows: auto auto auto;
        gap: 0.35rem;
        align-items: center;
        justify-items: center;
        min-height: 120px;
        background: #0f1b16;
        border: 1px solid #1f3b2e;
        border-radius: 6px;
        padding: 0.55rem;
        margin: 0.4rem 0;
    }
    .bf-card-face {
        display: inline-block;
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 4px;
        padding: 0.16rem 0.42rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-weight: 700;
        font-size: 0.92rem;
        min-width: 2.3rem;
        text-align: center;
        box-shadow: 0 1px 2px rgba(0,0,0,0.35);
    }
    .bf-card-red {
        color: #dc2626;
    }
    .bf-card-black {
        color: #0f172a;
    }
    .bf-seat-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .bf-seat-active {
        color: #4ade80;
    }
    .bf-hand-line {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.88rem;
        line-height: 1.5;
        background: #0d131a;
        border: 1px solid #1e293b;
        border-radius: 5px;
        padding: 0.45rem 0.65rem;
    }
    .bf-hidden-hand {
        background: #111827;
        border: 1px dashed #334155;
        border-radius: 5px;
        padding: 0.45rem 0.65rem;
        font-size: 0.80rem;
        color: #94a3b8;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    .bf-status-strip {
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        background: #11161f;
        border: 1px solid #242d3d;
        border-radius: 5px;
        padding: 0.4rem 0.7rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.82rem;
        margin-bottom: 0.5rem;
    }
    /* Compact card buttons */
    div[data-testid="stButton"] > button {
        padding: 0.2rem 0.35rem;
        min-height: 1.9rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.84rem;
        font-weight: 700;
    }
    .bf-telemetry {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.75rem;
        color: #94a3b8;
        border-top: 1px solid #242d3d;
        padding-top: 0.4rem;
        margin-top: 0.5rem;
    }
</style>
"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
