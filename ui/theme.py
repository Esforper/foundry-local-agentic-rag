"""Design tokens + global CSS injection for the light-corporate look.

Single source of truth for colors and the one CSS block. Components in
ui/components.py emit HTML that uses the class names defined here, so the
Streamlit-DOM-dependent selectors are kept small and robust.
"""
from __future__ import annotations

import streamlit as st

# --- Design tokens (named, referenced by components too) ---
COLORS = {
    "ink": "#1B1B1F",       # primary text
    "slate": "#5C5C66",     # secondary text
    "surface": "#FFFFFF",   # cards / content
    "canvas": "#F5F7FA",    # page / section background
    "brand": "#0078D4",     # Microsoft blue (accent)
    "brand_deep": "#005A9E",  # hover / pressed
    "brand_soft": "#E8F1FB",  # tinted brand background
    "line": "#E5E7EB",      # hairline borders
    "success": "#107C10",
    "warning": "#B76E00",   # accessible amber on light bg
    "danger": "#D13438",
}

# Microsoft/Fluent native font stack — no CDN needed (satisfies the offline rule).
FONT_STACK = (
    '"Segoe UI Variable", "Segoe UI", system-ui, -apple-system, '
    '"Helvetica Neue", Arial, sans-serif'
)

_CSS_VARS = {
    "dp-ink": COLORS["ink"],
    "dp-slate": COLORS["slate"],
    "dp-surface": COLORS["surface"],
    "dp-canvas": COLORS["canvas"],
    "dp-brand": COLORS["brand"],
    "dp-brand-deep": COLORS["brand_deep"],
    "dp-brand-soft": COLORS["brand_soft"],
    "dp-line": COLORS["line"],
    "dp-success": COLORS["success"],
    "dp-warning": COLORS["warning"],
    "dp-danger": COLORS["danger"],
    "dp-font": FONT_STACK,
}

# Static CSS. NOTE: plain string (not f-string) so literal { } need no escaping;
# color values come in via the :root vars built in _root_vars().
_STATIC_CSS = """
/* --- Typography: personality via weight/tracking, not exotic faces --- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
    font-family: var(--dp-font);
    color: var(--dp-ink);
}
[data-testid="stAppViewContainer"] { background: var(--dp-canvas); }
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; max-width: 1100px; }
h1, h2, h3, h4 { font-family: var(--dp-font); letter-spacing: -0.02em; color: var(--dp-ink); }
h1 { font-weight: 700; }
h2, h3 { font-weight: 600; }

/* --- Buttons --- */
.stButton > button, .stDownloadButton > button {
    border-radius: 8px;
    font-weight: 600;
    border: 1px solid var(--dp-line);
    transition: transform .04s ease, box-shadow .12s ease, background .12s ease;
}
.stButton > button:hover { box-shadow: 0 2px 8px rgba(15,20,40,.10); transform: translateY(-1px); }
.stButton > button[kind="primary"] { border-color: transparent; }

/* --- Tabs: pill-like, quiet --- */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--dp-line); }
.stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; font-weight: 600; }

/* --- Inputs --- */
[data-baseweb="input"], [data-baseweb="textarea"], .stTextInput input, .stChatInput {
    border-radius: 10px !important;
}

/* --- Header card (brand bar) --- */
.dp-header {
    background: linear-gradient(180deg, var(--dp-surface), var(--dp-canvas));
    border: 1px solid var(--dp-line);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 6px;
    box-shadow: 0 1px 2px rgba(15,20,40,.04);
}
.dp-header-title { display: flex; align-items: center; gap: 10px; }
.dp-header-title .dp-mark {
    width: 38px; height: 38px; border-radius: 10px; flex: 0 0 auto;
    background: var(--dp-brand); color: #fff; font-size: 20px;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 3px 10px rgba(0,120,212,.35);
}
.dp-header-title h1 { margin: 0; font-size: 1.5rem; line-height: 1.15; }
.dp-header-sub { color: var(--dp-slate); font-size: .86rem; margin-top: 6px; }

/* --- Pills / chips --- */
.dp-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 10px; border-radius: 999px; font-size: .74rem; font-weight: 600;
    background: var(--dp-brand-soft); color: var(--dp-brand-deep);
    border: 1px solid rgba(0,120,212,.18);
}
.dp-pill.neutral { background: #EEF0F3; color: var(--dp-slate); border-color: var(--dp-line); }
.dp-pill.dot::before {
    content: ""; width: 7px; height: 7px; border-radius: 50%;
    background: var(--dp-success); display: inline-block;
}

/* --- Generic card --- */
.dp-card {
    background: var(--dp-surface); border: 1px solid var(--dp-line);
    border-radius: 12px; padding: 14px 16px; margin-bottom: 10px;
    box-shadow: 0 1px 2px rgba(15,20,40,.04);
}
.dp-card .dp-card-title { font-weight: 600; color: var(--dp-ink); }
.dp-card .dp-card-meta { color: var(--dp-slate); font-size: .8rem; }

/* --- Metric card --- */
.dp-metric {
    background: var(--dp-surface); border: 1px solid var(--dp-line);
    border-radius: 12px; padding: 14px 16px; text-align: left;
}
.dp-metric .dp-metric-val { font-size: 1.7rem; font-weight: 700; color: var(--dp-brand-deep); line-height: 1; }
.dp-metric .dp-metric-label { color: var(--dp-slate); font-size: .8rem; margin-top: 6px; }

/* --- Score bar (retrieval similarity) --- */
.dp-score { display: flex; align-items: center; gap: 8px; }
.dp-score .dp-track { flex: 1; height: 7px; border-radius: 999px; background: #EDEFF3; overflow: hidden; }
.dp-score .dp-fill { height: 100%; border-radius: 999px; }
.dp-score .dp-score-val { font-variant-numeric: tabular-nums; font-size: .78rem; color: var(--dp-slate); min-width: 34px; text-align: right; }

/* --- Verdict card (verifier) --- */
.dp-verdict { border-radius: 12px; padding: 12px 14px; border: 1px solid; display: flex; gap: 10px; align-items: flex-start; }
.dp-verdict .dp-v-icon { font-size: 1.1rem; line-height: 1.2; }
.dp-verdict .dp-v-title { font-weight: 600; }
.dp-verdict .dp-v-note { font-size: .82rem; opacity: .9; }
.dp-verdict.grounded  { background: #EAF6EA; border-color: rgba(16,124,16,.28); color: #0B5D0B; }
.dp-verdict.partial   { background: #FBF3E4; border-color: rgba(183,110,0,.30); color: #7A4B00; }
.dp-verdict.ungrounded{ background: #FBECEC; border-color: rgba(209,52,56,.30); color: #8A2225; }

/* --- Agent pipeline stepper (the signature element) --- */
.dp-steps { display: flex; align-items: center; margin: 6px 0 2px; }
.dp-steps .dp-node { display: flex; flex-direction: column; align-items: center; text-align: center; width: 74px; }
.dp-steps .dp-dot {
    width: 32px; height: 32px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; border: 2px solid var(--dp-line); background: var(--dp-surface);
    color: var(--dp-slate); transition: all .25s ease;
}
.dp-steps .dp-label { font-size: .7rem; margin-top: 6px; color: var(--dp-slate); font-weight: 600; }
.dp-steps .dp-rail { flex: 1; height: 3px; background: var(--dp-line); margin: 0 -6px 22px; border-radius: 2px; transition: background .25s ease; }
.dp-steps .dp-node.done .dp-dot { background: var(--dp-brand); border-color: var(--dp-brand); color: #fff; box-shadow: 0 3px 10px rgba(0,120,212,.30); }
.dp-steps .dp-node.done .dp-label { color: var(--dp-brand-deep); }
.dp-steps .dp-node.active .dp-dot { border-color: var(--dp-brand); color: var(--dp-brand-deep); animation: dp-pulse 1.1s ease-in-out infinite; }
.dp-steps .dp-rail.done { background: var(--dp-brand); }
@keyframes dp-pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(0,120,212,.35);} 50% { box-shadow: 0 0 0 6px rgba(0,120,212,0);} }

/* --- Route card: the router's decision, explained --- */
.dp-route {
    background: var(--dp-brand-soft);
    border: 1px solid rgba(0,120,212,.22);
    border-left: 3px solid var(--dp-brand);
    border-radius: 10px; padding: 10px 14px; margin: 4px 0 10px;
}
.dp-route-head { display: flex; align-items: center; gap: 8px; }
.dp-route-icon { font-size: 1rem; }
.dp-route-title { font-weight: 600; font-size: .9rem; color: var(--dp-brand-deep); }
.dp-route-reason { color: var(--dp-ink); font-size: .84rem; margin-top: 4px; }
.dp-route-signals { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.dp-route-signals .dp-pill { font-size: .68rem; font-weight: 500; }

/* --- Tool call trace --- */
.dp-tool {
    border-left: 2px solid var(--dp-line); padding: 6px 0 6px 12px; margin-bottom: 8px;
}
.dp-tool-name { font-size: .86rem; font-weight: 600; }
.dp-tool-name code { background: var(--dp-brand-soft); color: var(--dp-brand-deep);
    padding: 1px 6px; border-radius: 5px; font-size: .85em; }
.dp-tool-args { color: var(--dp-slate); font-weight: 400; font-size: .8rem; margin-left: 6px; }
.dp-tool-result {
    color: var(--dp-slate); font-size: .78rem; margin-top: 4px;
    white-space: pre-wrap; max-height: 90px; overflow: hidden;
    -webkit-mask-image: linear-gradient(180deg, #000 60%, transparent);
            mask-image: linear-gradient(180deg, #000 60%, transparent);
}

/* --- Answer meta strip (timing, route, model) --- */
.dp-meta {
    display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
    margin: 2px 0 8px; color: var(--dp-slate); font-size: .74rem;
}

/* --- Source citation header (document + section breadcrumb) --- */
.dp-src-doc { font-weight: 600; font-size: .88rem; color: var(--dp-ink); }
.dp-src-section {
    color: var(--dp-brand-deep); font-size: .76rem; margin-top: 1px;
    background: var(--dp-brand-soft); display: inline-block;
    padding: 1px 7px; border-radius: 5px; border: 1px solid rgba(0,120,212,.16);
}

/* --- Sub-question row --- */
.dp-subq { padding: 8px 0; border-bottom: 1px dashed var(--dp-line); }
.dp-subq:last-child { border-bottom: none; }
.dp-subq .dp-subq-q { font-weight: 600; font-size: .9rem; }
.dp-subq .dp-subq-src { color: var(--dp-slate); font-size: .78rem; margin-top: 2px; }

/* --- Example questions (each maps to a route) --- */
.dp-examples-title { color: var(--dp-slate); font-size: .82rem; font-weight: 600; margin: 6px 0 8px; }
.dp-examples { display: flex; flex-direction: column; gap: 6px; margin-bottom: 12px; }
.dp-example {
    display: flex; align-items: center; gap: 9px;
    background: var(--dp-surface); border: 1px solid var(--dp-line);
    border-radius: 9px; padding: 8px 12px;
}
.dp-example-icon { font-size: .95rem; }
.dp-example-q { flex: 1; font-size: .86rem; color: var(--dp-ink); }
.dp-example .dp-pill { font-size: .68rem; flex: 0 0 auto; }

/* --- Chunk outline (Belgeler tab) --- */
.dp-outline { padding: 6px 0; border-bottom: 1px dashed var(--dp-line); }
.dp-outline:last-child { border-bottom: none; }
.dp-outline-sec {
    font-size: .74rem; font-weight: 600; color: var(--dp-brand-deep);
    background: var(--dp-brand-soft); display: inline-block;
    padding: 1px 7px; border-radius: 5px; border: 1px solid rgba(0,120,212,.16);
}
.dp-outline-txt { color: var(--dp-slate); font-size: .78rem; margin-top: 3px; }

/* --- Latency bars (Testler tab) --- */
.dp-lat { display: flex; align-items: center; gap: 9px; padding: 3px 0; font-size: .78rem; }
.dp-lat-id {
    font-weight: 600; color: var(--dp-ink); min-width: 30px;
    font-variant-numeric: tabular-nums;
}
.dp-lat-route {
    color: var(--dp-slate); min-width: 52px; font-size: .7rem;
    text-transform: uppercase; letter-spacing: .04em;
}
.dp-lat-track { flex: 1; height: 9px; border-radius: 999px; background: #EDEFF3; overflow: hidden; }
.dp-lat-fill { display: block; height: 100%; border-radius: 999px; background: var(--dp-brand); }
.dp-lat-val {
    color: var(--dp-slate); min-width: 48px; text-align: right;
    font-variant-numeric: tabular-nums;
}

/* --- Empty state --- */
.dp-empty { text-align: center; color: var(--dp-slate); padding: 6px 0 14px; }
.dp-empty .dp-empty-title { font-weight: 600; color: var(--dp-ink); margin-top: 4px; }

/* Respect reduced motion. */
@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
}
"""


def _root_vars() -> str:
    body = ";".join(f"--{name}:{value}" for name, value in _CSS_VARS.items())
    return ":root{" + body + "}"


def inject_css() -> None:
    """Inject the single global style block. Call once, right after set_page_config."""
    st.markdown(f"<style>{_root_vars()}{_STATIC_CSS}</style>", unsafe_allow_html=True)


def score_color(score: float) -> str:
    """Green (high) -> amber (mid) -> slate (low) for similarity bars/badges."""
    if score >= 0.75:
        return COLORS["success"]
    if score >= 0.5:
        return COLORS["warning"]
    return COLORS["slate"]
