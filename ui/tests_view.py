"""Streamlit "Testler" tab: three panels that visualize the project's test story.

  1. Plan-uyum matrisi   — every requirement from the plan PDF + its evidence.
  2. Birim testleri       — runs pytest (model-free) and shows pass/fail.
  3. Canlı değerlendirme  — runs the real model over the question set and charts it.

Kept out of ui/components.py so the test visualization is self-contained.
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

from eval import run_eval as R

BASE = Path(__file__).resolve().parents[1]
REQ_PATH = BASE / "eval" / "plan_requirements.json"
QUESTIONS_PATH = BASE / "eval" / "questions.json"
RESULTS_JSON = BASE / "eval" / "results.json"

_MODE_LABEL = {
    "simple": "⚡ Basit RAG (baseline)",
    "auto": "🤖 Otomatik (yönlendirici)",
    "derin": "🧠 Derin (çok ajanlı)",
    "arac": "🛠️ Araç kullanan ajan",
}


def _esc(text: str) -> str:
    return html.escape(str(text))


# --- Panel 1: plan-conformance matrix -------------------------------------
def render_plan_matrix() -> None:
    data = json.loads(REQ_PATH.read_text(encoding="utf-8"))
    reqs = data["requirements"]
    st.caption(
        f"Kaynak plan: **{_esc(data['source_document'])}** · {len(reqs)} gereksinim. "
        "Her madde `tests/test_plan_conformance.py` ile otomatik doğrulanır — "
        "aşağıdaki *Birim testleri* ile denetleyebilirsin."
    )
    phases: dict[str, list] = {}
    for r in reqs:
        phases.setdefault(r["phase"], []).append(r)

    for phase, items in phases.items():
        st.markdown(f"#### {_esc(phase)}")
        for r in items:
            check = r.get("check")
            chip = f'<span class="dp-pill neutral">{_esc(check)}</span>' if check else ""
            st.markdown(
                f"""<div class="dp-card">
                      <div class="dp-card-title">✅
                        <span style="color:var(--dp-slate);font-weight:700">{_esc(r['id'])}</span>
                        &nbsp;{_esc(r['requirement'])}</div>
                      <div class="dp-card-meta" style="margin-top:6px">
                        Kanıt: <code>{_esc(r['evidence'])}</code>&nbsp;&nbsp;{chip}</div>
                    </div>""",
                unsafe_allow_html=True,
            )


# --- Panel 2: unit-test runner --------------------------------------------
def render_unit_tests() -> None:
    if st.button("🧪 Birim testlerini çalıştır", type="primary"):
        with st.spinner("pytest çalışıyor (model gerektirmez)..."):
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"],
                cwd=str(BASE), capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
        out = (proc.stdout or "") + (proc.stderr or "")
        summary = next((ln for ln in reversed(out.splitlines()) if ln.strip()), "")
        if proc.returncode == 0:
            st.success(f"Tüm testler geçti · {summary}")
        else:
            st.error(f"Bazı testler başarısız · {summary}")
        with st.expander("pytest çıktısı"):
            st.code(out[-4000:] or "(çıktı yok)", language="text")


# --- Panel 3: live evaluation ---------------------------------------------
def _latency_chart(rows: list[dict]) -> None:
    """Per-question latency as labelled bars.

    Drawn in HTML rather than st.bar_chart so the Testler tab needs no plotting
    dependency, and so each bar can carry its question id and route — which is
    what makes the chart readable: the fast bars are the refusals.
    """
    longest = max((r["latency"] for r in rows), default=0.0) or 1.0
    lines = []
    for row in rows:
        width = max(2, round(row["latency"] / longest * 100))
        route = (row.get("route") or {}).get("mode") or "—"
        lines.append(
            f'<div class="dp-lat">'
            f'<span class="dp-lat-id">{_esc(row["id"])}</span>'
            f'<span class="dp-lat-route">{_esc(route)}</span>'
            f'<span class="dp-lat-track"><span class="dp-lat-fill" style="width:{width}%"></span></span>'
            f'<span class="dp-lat-val">{row["latency"]:.1f}s</span>'
            f"</div>"
        )
    st.markdown("".join(lines), unsafe_allow_html=True)


def _render_sections(sections: list[dict]) -> None:
    for section in sections:
        rows = section["rows"]
        summary = section.get("summary") or R.summarize(rows)
        st.markdown(f"### Mod: {_MODE_LABEL.get(section['mode'], section['mode'])}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Toplam", summary["total"])
        c2.metric("✅ Geçen", summary["ok"])
        c3.metric("⚠️/❌", summary["warn"] + summary["fail"])
        c4.metric("Ort. gecikme", f"{summary['avg_latency']:.1f} sn")

        timed = [r for r in rows if not r["guarded"]]
        if timed:
            st.caption("Soru başına gecikme — kısa çubuklar modele hiç gitmeyen sorular.")
            _latency_chart(timed)

        for r in rows:
            title = f"{r['verdict']} [{r['id']}] {r['question'] or '(boş sorgu)'} — {r['latency']:.1f}s"
            with st.expander(title):
                route = (r.get("route") or {}).get("mode")
                badge = f" · rota: `{route}`" if route else ""
                if r.get("repaired"):
                    badge += " · 🔁 yeniden üretildi"
                st.caption(f"Kategori: {r['category']}{badge} · {r['note']}")
                st.markdown(r["answer"])
                if r["sources"]:
                    srcs = ", ".join(
                        s["source_name"]
                        + (f" ({s['score']:.2f})" if s.get("score") is not None else " (madde)")
                        for s in r["sources"]
                    )
                    st.markdown(f"**Kaynaklar:** {srcs}")
                if r.get("verification"):
                    v = r["verification"]
                    st.caption(f"Doğrulayıcı: {v.get('verdict')} — {v.get('note', '')}")
        st.divider()


def render_eval(get_client) -> None:
    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["cases"]

    choices = {
        "🤖 Otomatik (yönlendirici)": ["auto"],
        "⚡ Basit RAG (baseline)": ["simple"],
        "🧠 Derin (çok ajanlı)": ["derin"],
        "🛠️ Araç kullanan ajan": ["arac"],
        "Baseline + Otomatik (karşılaştır)": ["simple", "auto"],
    }
    c1, c2 = st.columns([2, 3], vertical_alignment="bottom")
    mode_label = c1.selectbox("Mod", list(choices))
    limit = c2.slider("Kaç soru çalıştırılsın", 1, len(cases), len(cases))

    if st.button("▶️ Değerlendirmeyi çalıştır (gerçek modeli koşturur)", type="primary"):
        modes = choices[mode_label]
        selected = cases[:limit]

        client = get_client()
        with st.spinner("Belgeler hazırlanıyor (gerekirse ingest)..."):
            R.ensure_documents_ingested(client)

        progress = st.progress(0.0, text="Değerlendirme başlıyor...")
        total = len(modes) * len(selected)
        done = 0
        sections = []
        for mode in modes:
            rows = []
            for case in selected:
                row = R.evaluate_case(case, client, mode)
                rows.append(row)
                done += 1
                progress.progress(
                    done / total,
                    text=f"[{_MODE_LABEL.get(mode, mode)}] {row['id']} → "
                         f"{row['verdict']} ({row['latency']:.1f} sn)",
                )
            sections.append({"mode": mode, "rows": rows})
        R.save_results(sections)
        progress.empty()
        st.session_state["_eval_sections"] = sections
        st.toast("Değerlendirme tamamlandı", icon="✅")

    sections = st.session_state.get("_eval_sections")
    if not sections and RESULTS_JSON.exists():
        sections = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["sections"]
        st.caption("Kayıtlı son sonuç gösteriliyor (`eval/results.json`).")

    if not sections:
        st.info(
            "Henüz sonuç yok. Yukarıdan **Değerlendirmeyi çalıştır** ile başlat "
            "ya da terminalde `python -m eval.run_eval --mode both`."
        )
        return
    _render_sections(sections)
