"""Design tokens + the single global CSS block.

The look comes from the subject, not from a UI kit. This assistant answers
questions about a Turkish *yönetmelik*, so the interface borrows the shape of an
official publication: a dark masthead with a gold rule under it, the article
number hanging in the left margin, a hairline separating it from the text, and
the text set beside it. That structure is also exactly what the app has to prove
— every sentence traces back to `MADDE 54 › a) Kınama`, or it declines to answer.

Where the colour goes
---------------------
Three colours carry meaning and nothing else does. **Printed blue** marks
provenance: the article path, a citation, a matched term. **Seal gold** belongs
to the masthead and the stamp, and appears nowhere else — the moment gold starts
labelling data it stops reading as foil. **Seal red** marks a refusal or a
generation that collapsed.

The signature is the stamp
--------------------------
An answer that passes the grounding check gets *stamped*, the way a checked
document is. It is the one flourish on the page, and it is data rather than
decoration: three verdicts, three stamps. Everything around it stays quiet.

Fonts ship with Windows, because the app's premise is that it runs with no
network. Sitka Banner (a text face cut for headings, used only for the
masthead), Bahnschrift (condensed, technical — signage and official forms) for
labels and article numbers, Segoe UI for prose, Consolas for anything the
machine produced. All four cover Turkish, including ğ ş ı İ.
"""
from __future__ import annotations

import streamlit as st

# --- Design tokens (named; components read these too) ---
COLORS = {
    "ink": "#101A2E",        # masthead field, and the darkest text
    "night": "#1B2742",      # the masthead's second stop
    "text": "#1A1F2B",       # running prose
    "slate": "#5B6270",      # secondary text
    "paper": "#FCFAF6",      # the page an answer is printed on
    "canvas": "#EAE7E0",     # archive grey, faintly warm
    "gold": "#B08A2E",       # foil: masthead rule and stamp, nothing else
    "gold_light": "#E3C578",
    "brand": "#0B5CAB",      # printed blue — provenance, and only provenance
    "brand_deep": "#08447E",
    "brand_soft": "#E7EEF7",
    "line": "#D9D4C9",       # the ruled line
    "success": "#1E6B41",
    "warning": "#8A5A00",
    "danger": "#8E1B1B",     # seal red — refusal, collapse
}

#: Masthead wordmark only. A text face with the weight of a printed publication.
DISPLAY_STACK = '"Sitka Banner", "Sitka Heading", Cambria, Georgia, serif'
#: Labels, eyebrows, article numbers, buttons — the language of official forms.
LABEL_STACK = '"Bahnschrift", "Segoe UI Variable Display", "Segoe UI", sans-serif'
#: Body face. Native, and the one that shapes Turkish correctly at small sizes.
FONT_STACK = (
    '"Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, '
    '"Helvetica Neue", Arial, sans-serif'
)
#: Anything the machine produced: article numbers, scores, tool calls, timings.
MONO_STACK = '"Consolas", "Cascadia Mono", ui-monospace, monospace'

_CSS_VARS = {
    "dp-ink": COLORS["ink"],
    "dp-night": COLORS["night"],
    "dp-text": COLORS["text"],
    "dp-slate": COLORS["slate"],
    "dp-paper": COLORS["paper"],
    "dp-canvas": COLORS["canvas"],
    "dp-gold": COLORS["gold"],
    "dp-gold-light": COLORS["gold_light"],
    "dp-brand": COLORS["brand"],
    "dp-brand-deep": COLORS["brand_deep"],
    "dp-brand-soft": COLORS["brand_soft"],
    "dp-line": COLORS["line"],
    "dp-success": COLORS["success"],
    "dp-warning": COLORS["warning"],
    "dp-danger": COLORS["danger"],
    "dp-font": FONT_STACK,
    "dp-display": DISPLAY_STACK,
    "dp-label": LABEL_STACK,
    "dp-mono": MONO_STACK,
}

# Static CSS. Plain string (not an f-string) so literal { } need no escaping;
# colours arrive through the :root vars built in _root_vars().
_STATIC_CSS = """
/* --- Page ------------------------------------------------------------- */
html, body, [data-testid="stAppViewContainer"] {
    font-family: var(--dp-font);
    color: var(--dp-text);
}
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(1200px 400px at 50% -120px, rgba(16,26,46,.10), transparent 70%),
        var(--dp-canvas);
}
[data-testid="stMainBlockContainer"] { padding-top: 0; max-width: 1000px; }
[data-testid="stHeader"] { background: transparent; }

h1, h2, h3, h4 {
    font-family: var(--dp-label);
    color: var(--dp-ink);
    letter-spacing: .002em;
    font-weight: 600;
}

/* Section headings get the rule a printed section heading has. */
[data-testid="stMainBlockContainer"] h3 {
    border-bottom: 1px solid var(--dp-line);
    padding-bottom: .35rem;
    margin-bottom: .8rem;
}

/* --- Masthead ---------------------------------------------------------- */
.dp-masthead {
    position: relative;
    background: linear-gradient(160deg, var(--dp-ink) 0%, var(--dp-night) 62%, #24334F 100%);
    color: #F3F1EC;
    padding: 22px 26px 0;
    margin: 0 0 18px;
    border-radius: 0 0 3px 3px;
    box-shadow: 0 14px 34px -22px rgba(16,26,46,.85);
    overflow: hidden;
}
/* An engraved ground, not a gradient wash: the faint ruling of official paper. */
.dp-masthead::before {
    content: "";
    position: absolute; inset: 0;
    background-image: repeating-linear-gradient(
        90deg, rgba(255,255,255,.05) 0 1px, transparent 1px 7px);
    opacity: .5;
    pointer-events: none;
}
.dp-mast-top { display: flex; align-items: center; gap: 16px; position: relative; }
.dp-mast-words { flex: 1; min-width: 0; }
.dp-eyebrow {
    font-family: var(--dp-label); font-size: .68rem; font-weight: 600;
    letter-spacing: .22em; color: var(--dp-gold-light);
    display: flex; align-items: center; gap: 9px;
}
.dp-eyebrow::after {
    content: ""; flex: 1; height: 1px;
    background: linear-gradient(90deg, rgba(227,197,120,.55), transparent);
}
.dp-masthead h1 {
    font-family: var(--dp-display);
    font-size: 2.05rem; line-height: 1.06; font-weight: 700;
    color: #FCFAF6; margin: 8px 0 0; letter-spacing: .002em;
}
.dp-mast-lede {
    color: rgba(243,241,236,.72); font-size: .84rem; margin-top: 7px; max-width: 56ch;
}
/* The foil rule. It draws itself once on load — the only entrance animation. */
.dp-mast-rule {
    height: 2px; margin: 16px 0 0;
    background: linear-gradient(90deg,
        var(--dp-gold) 0%, var(--dp-gold-light) 22%, var(--dp-gold) 45%, rgba(176,138,46,.15) 100%);
    transform-origin: left center;
    animation: dp-draw .7s cubic-bezier(.2,.7,.2,1) both;
}
@keyframes dp-draw { from { transform: scaleX(0); } }
/* Runtime facts are data. Set them as data, divided by rules. */
.dp-mast-rail {
    display: flex; flex-wrap: wrap; align-items: center; gap: 0 16px;
    padding: 9px 0 12px; position: relative;
    font-family: var(--dp-mono); font-size: .715rem;
    color: rgba(243,241,236,.62);
}
.dp-mast-rail b { color: #F3F1EC; font-weight: 600; }
.dp-mast-rail .dp-fact + .dp-fact {
    border-left: 1px solid rgba(243,241,236,.18); padding-left: 16px;
}
.dp-live { display: inline-flex; align-items: center; gap: 7px; }
.dp-live::before {
    content: ""; width: 6px; height: 6px; border-radius: 50%;
    background: #57D08A; box-shadow: 0 0 0 0 rgba(87,208,138,.5);
    animation: dp-beacon 2.4s ease-out infinite;
}
@keyframes dp-beacon {
    70%  { box-shadow: 0 0 0 6px rgba(87,208,138,0); }
    100% { box-shadow: 0 0 0 0 rgba(87,208,138,0); }
}

/* --- The seal: masthead mark, and the shape the stamp repeats ----------- */
.dp-seal {
    flex: 0 0 auto; width: 58px; height: 58px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-family: var(--dp-display); font-size: 27px; line-height: 1;
    color: #14203A;
    background:
        radial-gradient(circle at 32% 28%, var(--dp-gold-light), var(--dp-gold) 62%, #8C6A1C 100%);
    box-shadow: 0 0 0 1px rgba(255,255,255,.28) inset,
                0 0 0 4px rgba(176,138,46,.20),
                0 6px 18px -8px rgba(0,0,0,.7);
}

/* --- Answer surface ---------------------------------------------------- */
[data-testid="stChatMessage"] {
    background: transparent;
    padding: 4px 0 2px;
    animation: dp-rise .22s ease-out;
}
@keyframes dp-rise { from { opacity: 0; transform: translateY(4px); } }
/* The assistant answers on paper; the question stays on the archive ground. */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: var(--dp-paper);
    border: 1px solid var(--dp-line);
    border-left: 3px solid var(--dp-brand);
    border-radius: 3px;
    padding: 14px 18px 10px;
    box-shadow: 0 10px 26px -24px rgba(16,26,46,.9);
}
[data-testid="stChatMessage"] p { font-size: .93rem; line-height: 1.62; }
/* Streamlit's avatars are full-colour emoji, the loudest thing on a page whose
   point is quiet evidence. Keep the affordance, drop the volume. */
[data-testid^="stChatMessageAvatar"] {
    border-radius: 3px !important;
    filter: grayscale(1) contrast(.85);
    opacity: .5;
}

/* --- Buttons ----------------------------------------------------------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 3px;
    font-family: var(--dp-label); font-weight: 600; letter-spacing: .03em;
    border: 1px solid var(--dp-line); background: var(--dp-paper);
    transition: background .14s ease, border-color .14s ease, color .14s ease;
}
.stButton > button:hover { border-color: var(--dp-brand); color: var(--dp-brand); }
.stButton > button[kind="primary"] {
    background: var(--dp-ink); color: #FCFAF6; border-color: var(--dp-ink);
}
.stButton > button[kind="primary"]:hover { background: var(--dp-night); color: #fff; }

/* --- Tabs: a ruled index, not pills ------------------------------------ */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--dp-line); }
.stTabs [data-baseweb="tab"] {
    border-radius: 0;
    font-family: var(--dp-label); font-weight: 600; letter-spacing: .05em;
    text-transform: uppercase; font-size: .78rem;
}
.stTabs [aria-selected="true"] { color: var(--dp-brand-deep); }

/* --- Inputs ------------------------------------------------------------ */
[data-baseweb="input"], [data-baseweb="textarea"], .stTextInput input {
    border-radius: 3px !important;
}
[data-testid="stChatInput"] {
    border-color: var(--dp-line); border-radius: 3px;
    background: var(--dp-paper);
    box-shadow: 0 12px 30px -26px rgba(16,26,46,.9);
}
[data-testid="stChatInput"]:focus-within { border-color: var(--dp-brand); }

/* --- Expanders: filed, not floating ------------------------------------ */
[data-testid="stExpander"] details {
    background: var(--dp-paper); border: 1px solid var(--dp-line); border-radius: 3px;
}
[data-testid="stExpander"] summary {
    font-family: var(--dp-label); font-weight: 600; font-size: .8rem;
    letter-spacing: .03em; color: var(--dp-slate);
}
[data-testid="stExpander"] summary:hover { color: var(--dp-brand); }

/* --- The article spine: this app's structural device --------------------
   Article path in a left gutter, hairline rule, text hanging beside it —
   the shape a printed regulation already has, reused to show provenance. */
.dp-spine {
    display: grid;
    grid-template-columns: minmax(150px, 240px) 1fr;
    gap: 0 18px;
    padding: 11px 0;
    border-top: 1px solid var(--dp-line);
}
.dp-spine:first-of-type { border-top: none; }
.dp-spine-path {
    font-family: var(--dp-label);
    font-size: .8rem; font-weight: 600; line-height: 1.35;
    color: var(--dp-brand); text-align: right;
    border-right: 2px solid var(--dp-brand-soft);
    padding-right: 16px; word-break: break-word;
}
.dp-spine-path .dp-spine-doc {
    display: block; font-family: var(--dp-font); font-weight: 400;
    font-size: .72rem; color: var(--dp-slate); margin-top: 3px;
}
.dp-spine-path.dp-unpathed { color: var(--dp-slate); }
.dp-spine-body { font-size: .86rem; line-height: 1.55; color: var(--dp-text); }

/* --- Similarity -------------------------------------------------------- */
.dp-score { display: flex; align-items: center; gap: 9px; }
.dp-score .dp-track { flex: 1; height: 4px; background: #DFDBD2; overflow: hidden; }
.dp-score .dp-fill { height: 100%; }
.dp-score .dp-score-val {
    font-family: var(--dp-mono); font-variant-numeric: tabular-nums;
    font-size: .73rem; color: var(--dp-slate); min-width: 34px; text-align: right;
}

/* --- The stamp: the signature element ----------------------------------- */
.dp-stamp-row {
    display: flex; align-items: center; gap: 14px;
    margin: 12px 0 4px; padding-top: 11px; border-top: 1px solid var(--dp-line);
}
.dp-stamp {
    flex: 0 0 auto; width: 64px; height: 64px; border-radius: 50%;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; transform: rotate(-8deg);
    border: 2px solid currentColor;
    box-shadow: 0 0 0 1px currentColor inset;
    animation: dp-press .34s cubic-bezier(.2,1.3,.4,1) both;
}
.dp-stamp .dp-stamp-glyph { font-size: 17px; line-height: 1; }
.dp-stamp .dp-stamp-word {
    font-family: var(--dp-label); font-size: .5rem; font-weight: 700;
    letter-spacing: .1em; margin-top: 3px;
}
@keyframes dp-press {
    from { opacity: 0; transform: rotate(-24deg) scale(1.7); }
    to   { opacity: 1; transform: rotate(-8deg) scale(1); }
}
.dp-stamp.grounded   { color: var(--dp-success); }
.dp-stamp.partial    { color: var(--dp-warning); }
.dp-stamp.ungrounded { color: var(--dp-danger); }
.dp-stamp-title {
    font-family: var(--dp-label); font-weight: 600; font-size: .86rem; color: var(--dp-ink);
}
.dp-stamp-note { font-size: .79rem; color: var(--dp-slate); margin-top: 2px; }

/* --- Agent ledger: which node is running -------------------------------- */
.dp-ledger { display: flex; align-items: stretch; gap: 0; margin: 2px 0 4px; }
.dp-ledger .dp-step {
    flex: 1; padding: 8px 10px 9px; border-top: 2px solid var(--dp-line);
    font-family: var(--dp-label); font-size: .72rem; font-weight: 600;
    letter-spacing: .04em; color: var(--dp-slate);
    transition: color .2s ease, border-color .2s ease;
}
.dp-ledger .dp-step .dp-step-no {
    font-family: var(--dp-mono); font-size: .66rem; font-weight: 400;
    display: block; opacity: .6; margin-bottom: 2px;
}
.dp-ledger .dp-step.done { color: var(--dp-brand-deep); border-top-color: var(--dp-brand); }
.dp-ledger .dp-step.active {
    color: var(--dp-ink); border-top-color: var(--dp-gold);
    animation: dp-working 1.3s ease-in-out infinite;
}
@keyframes dp-working { 50% { opacity: .55; } }

/* --- Tool calls: the agent's own log ------------------------------------ */
.dp-tool {
    border-left: 2px solid var(--dp-brand-soft);
    padding: 3px 0 9px 14px; margin-bottom: 8px;
}
.dp-tool-head {
    display: flex; align-items: baseline; flex-wrap: wrap; gap: 8px;
    font-family: var(--dp-mono); font-size: .8rem;
}
.dp-tool-head .dp-tool-name {
    background: var(--dp-brand-soft); color: var(--dp-brand-deep);
    padding: 1px 7px; border-radius: 3px; font-weight: 600;
}
.dp-tool-head .dp-tool-args { color: var(--dp-slate); font-size: .76rem; }
.dp-tool-head .dp-tool-cost {
    margin-left: auto; color: var(--dp-slate); font-size: .72rem;
    font-variant-numeric: tabular-nums;
}
.dp-tool-note {
    font-family: var(--dp-label); font-size: .72rem; letter-spacing: .03em;
    color: var(--dp-warning); margin-top: 4px;
}
.dp-tool-result {
    color: var(--dp-slate); font-size: .75rem; margin-top: 6px;
    font-family: var(--dp-mono); white-space: pre-wrap;
    max-height: 96px; overflow: hidden;
    -webkit-mask-image: linear-gradient(180deg, #000 55%, transparent);
            mask-image: linear-gradient(180deg, #000 55%, transparent);
}
/* One line saying what the agent reached for, always visible under an answer. */
.dp-toolstrip {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    font-family: var(--dp-mono); font-size: .73rem; color: var(--dp-slate);
    margin: 8px 0 2px;
}
.dp-toolstrip .dp-chip {
    background: var(--dp-brand-soft); color: var(--dp-brand-deep);
    border: 1px solid rgba(11,92,171,.18); border-radius: 3px; padding: 1px 7px;
}
.dp-toolstrip .dp-chip.genel { background: #F1EEE6; color: #6B5A2E; border-color: rgba(176,138,46,.3); }

/* --- Answer meta strip --------------------------------------------------- */
.dp-meta {
    display: flex; flex-wrap: wrap; gap: 0 14px; align-items: center;
    margin: 10px 0 2px; padding-top: 8px; border-top: 1px solid var(--dp-line);
    color: var(--dp-slate); font-family: var(--dp-mono); font-size: .71rem;
}
.dp-meta b { color: var(--dp-ink); font-weight: 600; }
.dp-meta .dp-meta-flag { color: var(--dp-danger); }

/* --- The answer itself --------------------------------------------------- */
/* Everything in an assistant bubble used to be set at the same size: the
   answer, the tool strip, the grounding note, the sources. Four things of equal
   weight is no hierarchy at all, and readers reported not being able to tell
   which part was the answer. So the answer is typeset as the answer — larger,
   darker, under its own label, with a rule closing it — and the machinery below
   stays where it is, quiet. No new colour: the separation is type and space. */
.dp-answer-label {
    font-family: var(--dp-label); font-size: .62rem; font-weight: 600;
    letter-spacing: .22em; color: var(--dp-slate);
    margin: 0 0 6px;
}
[class*="st-key-dpcevap"] {
    border-bottom: 1px solid var(--dp-line);
    padding-bottom: 10px; margin-bottom: 10px;
}
/* The figure, pulled out of the sentence that states it. Most questions here
   are "kaç gün", "yüzde kaç" — the number is what the reader came for, and it
   was previously buried mid-paragraph at the same size as the tool log. Shown
   only when the answer states exactly one; see `ui.components.answer_card`. */
.dp-answer-figure {
    font-family: var(--dp-display);
    font-size: 2.15rem; line-height: 1.05; font-weight: 600;
    color: var(--dp-ink);
    margin: 0 0 6px;
    letter-spacing: -.01em;
}
.dp-answer-figure::after {
    content: ""; display: block;
    width: 34px; height: 2px; margin-top: 8px;
    background: var(--dp-gold);
}
[class*="st-key-dpcevap"] p,
[class*="st-key-dpcevap"] li {
    font-size: 1.06rem !important; line-height: 1.7 !important;
    color: var(--dp-ink);
}
[class*="st-key-dpcevap"] p:first-of-type { margin-top: 0; }
[class*="st-key-dpcevap"] p:last-child { margin-bottom: 0; }
/* The figure the question asked for. The model emits it bolded; this makes the
   emphasis mean something on a page where nothing else is bold. */
[class*="st-key-dpcevap"] strong {
    font-weight: 600; color: var(--dp-brand-deep);
    background: var(--dp-brand-soft);
    padding: 0 4px; border-radius: 2px;
}
/* A quoted regulation is still the answer, so it keeps the size — but it says
   plainly that it is a quotation. */
[class*="st-key-dpcevap"] blockquote {
    border-left: 2px solid var(--dp-gold); background: transparent;
    margin: 8px 0; padding: 2px 0 2px 12px;
}
[class*="st-key-dpcevap"] blockquote p { font-size: .99rem !important; }

/* --- Example questions --------------------------------------------------- */
.dp-examples-title {
    font-family: var(--dp-label); color: var(--dp-slate); font-size: .7rem;
    font-weight: 600; letter-spacing: .14em; margin: 4px 0 8px;
}
/* Starter questions are real buttons, dressed as filed cards. Scoped by the
   key Streamlit stamps on each widget so no other button is caught by this. */
[class*="st-key-ornek_"] button {
    background: var(--dp-paper);
    border: 1px solid var(--dp-line); border-left: 2px solid var(--dp-gold);
    border-radius: 3px; min-height: 66px; padding: 12px 15px;
    justify-content: flex-start; text-align: left;
    font-family: var(--dp-font); font-weight: 400; font-size: .87rem;
    color: var(--dp-text); line-height: 1.45;
    transition: border-color .14s ease, color .14s ease, transform .14s ease;
}
[class*="st-key-ornek_"] button:hover {
    border-left-color: var(--dp-brand); border-color: var(--dp-brand-soft);
    color: var(--dp-brand-deep); transform: translateX(2px);
}
/* Streamlit centres a button's label; these questions read as filed lines, so
   the override has to reach both the flex container and the markdown inside. */
[class*="st-key-ornek_"] button { justify-content: flex-start !important; }
[class*="st-key-ornek_"] button > div { width: 100%; }
[class*="st-key-ornek_"] button p { text-align: left !important; width: 100%; }

/* --- Cards, metrics, empty state ----------------------------------------- */
.dp-card {
    background: var(--dp-paper); border: 1px solid var(--dp-line);
    border-radius: 3px; padding: 13px 16px; margin-bottom: 8px;
}
.dp-card .dp-card-title { font-weight: 600; color: var(--dp-ink); }
.dp-card .dp-card-meta {
    color: var(--dp-slate); font-size: .75rem; font-family: var(--dp-mono);
}
.dp-metric {
    background: var(--dp-paper); border: 1px solid var(--dp-line);
    border-top: 2px solid var(--dp-gold);
    border-radius: 3px; padding: 14px 16px;
}
.dp-metric .dp-metric-val {
    font-family: var(--dp-display); font-size: 2.1rem; font-weight: 700;
    color: var(--dp-ink); line-height: 1; font-variant-numeric: tabular-nums;
}
.dp-metric .dp-metric-label {
    color: var(--dp-slate); font-size: .72rem; margin-top: 8px; letter-spacing: .1em;
    font-family: var(--dp-label); font-weight: 600;
}
.dp-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 2px 8px; border-radius: 3px;
    font-family: var(--dp-mono); font-size: .71rem;
    background: transparent; color: var(--dp-slate); border: 1px solid var(--dp-line);
}
.dp-empty { text-align: center; color: var(--dp-slate); padding: 22px 0 26px; }
.dp-empty .dp-empty-title {
    font-family: var(--dp-label); font-weight: 600; color: var(--dp-ink);
    margin-top: 8px; font-size: 1rem;
}

/* --- Latency bars (Testler) ---------------------------------------------- */
.dp-lat { display: flex; align-items: center; gap: 10px; padding: 3px 0; font-size: .76rem; }
.dp-lat-id { font-family: var(--dp-mono); font-weight: 600; color: var(--dp-ink); min-width: 30px; }
.dp-lat-route {
    font-family: var(--dp-mono); color: var(--dp-slate); min-width: 92px; font-size: .68rem;
}
.dp-lat-track { flex: 1; height: 6px; background: #DFDBD2; overflow: hidden; }
.dp-lat-fill { display: block; height: 100%; background: var(--dp-brand); }
.dp-lat-val {
    font-family: var(--dp-mono); color: var(--dp-slate);
    min-width: 48px; text-align: right; font-variant-numeric: tabular-nums;
}

/* Query terms found inside a cited passage — marked with the provenance
   colour rather than a highlighter yellow: it is the same claim as the path. */
.dp-hit {
    background: var(--dp-brand-soft); color: inherit;
    box-shadow: inset 0 -1px 0 var(--dp-brand); padding: 0 1px;
}

@media (max-width: 640px) {
    .dp-masthead h1 { font-size: 1.5rem; }
    .dp-spine { grid-template-columns: 1fr; gap: 6px; }
    .dp-spine-path { text-align: left; border-right: none; padding-right: 0; }
}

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
    """Ink (high) -> amber (mid) -> slate (low) for similarity bars.

    High similarity gets the provenance colour rather than a green: the bar is
    saying "this passage is why", which is the same claim the article path makes.
    """
    if score >= 0.75:
        return COLORS["brand"]
    if score >= 0.5:
        return COLORS["warning"]
    return COLORS["slate"]
