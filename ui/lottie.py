"""Optional Lottie support. Loads a *local* JSON asset (offline-safe).

Drop <name>.json files into assets/lottie/ to enable animations. If the
package or the file is missing, callers fall back to a CSS/emoji visual.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

try:
    from streamlit_lottie import st_lottie  # type: ignore
    _HAS_LOTTIE = True
except Exception:  # pragma: no cover - optional
    _HAS_LOTTIE = False

_ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "lottie"


@st.cache_data(show_spinner=False)
def _load(name: str) -> dict | None:
    path = _ASSET_DIR / f"{name}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def render_local_lottie(name: str, height: int = 180, key: str | None = None) -> bool:
    """Render a local Lottie if available. Returns True if something was drawn."""
    if not _HAS_LOTTIE:
        return False
    data = _load(name)
    if not data:
        return False
    st_lottie(data, height=height, key=key or name)
    return True
