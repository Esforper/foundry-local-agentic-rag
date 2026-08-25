"""Shared browser driving for the demo recording.

The recording is scripted rather than hand-driven for one reason: a model answer
takes over a minute on this machine, so a take is several minutes long and any
mistake means doing all of it again. A script makes the run repeatable, and it
puts the scene boundaries in a manifest the editor can use instead of scrubbing.

Two details that make a scripted run *look* hand-driven:

* a synthetic cursor, because Playwright's clicks never move the real one — a
  page where things click themselves reads as a bug, not a demo;
* typing with a per-character delay, so the question appears at human speed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

#: Page zoom. 1920x1080 is the delivery resolution, but Streamlit's text at that
#: width is too small to read in a compressed video, so the page is zoomed and
#: recorded natively rather than upscaled afterwards.
ZOOM = 1.25

APP_URL = "http://127.0.0.1:8501/"

#: Streamlit's own chrome is not part of the product being demonstrated.
CLEAN_CSS = """
[data-testid="stToolbar"], [data-testid="stStatusWidget"], #MainMenu,
[data-testid="stDecoration"], footer { display: none !important; }
header { background: transparent !important; height: 0 !important; }
html { zoom: %s; }
::-webkit-scrollbar { width: 0 !important; height: 0 !important; }
""" % ZOOM

_CURSOR_JS = """
() => {
  if (window.__demoCursor) return;
  const c = document.createElement('div');
  c.id = '__demo-cursor';
  c.style.cssText = [
    'position:fixed', 'left:50%', 'top:60%', 'width:20px', 'height:20px',
    'margin:-10px 0 0 -10px', 'border-radius:50%',
    'background:rgba(0,120,212,0.28)', 'border:2px solid #0078D4',
    'box-shadow:0 2px 10px rgba(0,120,212,0.35)',
    'z-index:2147483647', 'pointer-events:none',
    'transition:left .5s cubic-bezier(.4,0,.2,1), top .5s cubic-bezier(.4,0,.2,1), transform .18s ease'
  ].join(';');
  document.body.appendChild(c);
  window.__demoCursor = c;
  window.__demoCursorTo = (x, y) => { c.style.left = x + 'px'; c.style.top = y + 'px'; };
  window.__demoCursorTap = () => {
    c.style.transform = 'scale(0.55)';
    setTimeout(() => { c.style.transform = 'scale(1)'; }, 180);
  };
}
"""


class Demo:
    """One recording session: drives the page and stamps scene boundaries."""

    def __init__(self, page, manifest_path: Path):
        self.page = page
        self.manifest_path = manifest_path
        self.started = time.perf_counter()
        self.marks: list[dict] = []
        self._scene: dict | None = None

    # --- timeline ---------------------------------------------------------
    def at(self) -> float:
        return round(time.perf_counter() - self.started, 2)

    def scene(self, key: str, title: str, pace: str = "real"):
        """Open a scene. `pace` is advice to the editor: real | fast."""
        self.end_scene()
        self._scene = {"key": key, "title": title, "pace": pace, "start": self.at()}
        return self

    def end_scene(self) -> None:
        if self._scene is not None:
            self._scene["end"] = self.at()
            self.marks.append(self._scene)
            self._scene = None

    def save(self) -> None:
        self.end_scene()
        self.manifest_path.write_text(
            json.dumps({"zoom": ZOOM, "scenes": self.marks}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # --- page helpers -----------------------------------------------------
    def open_app(self) -> None:
        self.page.goto(APP_URL, wait_until="networkidle", timeout=240_000)
        self.page.wait_for_timeout(4000)
        self.polish()

    def polish(self) -> None:
        """Re-apply the demo chrome. Streamlit re-mounts nodes on every rerun."""
        self.page.add_style_tag(content=CLEAN_CSS)
        self.page.evaluate(_CURSOR_JS)

    def hold(self, ms: int) -> None:
        self.page.wait_for_timeout(ms)

    def cursor_to(self, locator, settle: int = 650) -> None:
        """Glide the synthetic cursor onto an element."""
        box = locator.bounding_box()
        if not box:
            return
        x = (box["x"] + box["width"] / 2) / ZOOM
        y = (box["y"] + box["height"] / 2) / ZOOM
        self.page.evaluate("([x, y]) => window.__demoCursorTo && window.__demoCursorTo(x, y)", [x, y])
        self.hold(settle)

    def click(self, locator, settle: int = 650) -> None:
        self.cursor_to(locator, settle)
        self.page.evaluate("() => window.__demoCursorTap && window.__demoCursorTap()")
        self.hold(180)
        locator.click()

    # Scrolling is done entirely inside the page, and never through `window`.
    # Streamlit scrolls `section[data-testid="stMain"]`, not the document, so
    # window.scrollBy is a silent no-op here — the call succeeds, nothing moves,
    # and the scene plays out against a page that never scrolled. Find the
    # element that actually has overflow and scroll that.
    _SCROLLER_JS = """
    () => {
      const cands = [document.querySelector('section[data-testid="stMain"]'),
                     document.querySelector('[data-testid="stAppViewContainer"]'),
                     document.scrollingElement, document.documentElement, document.body];
      for (const el of cands) {
        if (el && el.scrollHeight > el.clientHeight + 4) return el;
      }
      return document.scrollingElement || document.documentElement;
    }
    """

    def scroll_top(self, hold: int = 800) -> None:
        self.page.evaluate(
            f"() => ({self._SCROLLER_JS})().scrollTo({{top: 0, behavior: 'smooth'}})"
        )
        self.hold(hold)

    def scroll_by(self, dy: int, hold: int = 900) -> None:
        self.page.evaluate(
            f"(dy) => ({self._SCROLLER_JS})().scrollBy({{top: dy, behavior: 'smooth'}})", dy
        )
        self.hold(hold)

    def reveal(self, locator, hold: int = 1100, block: str = "center") -> None:
        """Smooth-scroll an element into view instead of jumping to it."""
        locator.evaluate(
            "(el, block) => el.scrollIntoView({behavior: 'smooth', block: block})", block
        )
        self.hold(hold)

    def ask(self, question: str, type_delay: int = 42) -> None:
        """Type a question into the chat box and send it.

        Typed character by character rather than filled: a question that appears
        all at once reads as automation, and the few seconds of typing are the
        video's chance to let the viewer read what is being asked.
        """
        box = self.page.get_by_placeholder("Sorunuzu yazın")
        self.cursor_to(box, 500)
        box.click()
        # `type` was renamed in Playwright 1.4x; support either.
        typer = getattr(box, "press_sequentially", None) or box.type
        typer(question, delay=type_delay)
        self.hold(500)
        box.press("Enter")

    #: Generous, because recording is itself a load on the machine the model runs
    #: on. Measured on the same question: 66s with no browser, 92s with a browser,
    #: and 200-290s while capturing video — the encoder competes with CPU
    #: inference for the same cores. A timeout tuned to the unrecorded number
    #: aborts the scene it is supposed to be waiting for.
    ANSWER_TIMEOUT_MS = 1_500_000

    def wait_for_answer(self, timeout_ms: int | None = None) -> float:
        """Block until the status widget reports completion. Returns seconds waited.

        The previous answer's "Tamamlandı" is still on screen in the moment
        between pressing Enter and Streamlit re-running the script, so waiting
        for that text directly can return instantly and hand the recorder a
        half-generated answer. Wait for the old one to go first.
        """
        timeout_ms = self.ANSWER_TIMEOUT_MS if timeout_ms is None else timeout_ms
        t = time.perf_counter()
        try:
            self.page.wait_for_function(
                "() => !document.body.innerText.includes('Tamamlandı')", timeout=30_000
            )
        except Exception:
            pass  # first question of the session: there was nothing to clear
        self.page.get_by_text("Tamamlandı", exact=False).last.wait_for(
            state="visible", timeout=timeout_ms
        )
        self.hold(1200)
        self.polish()
        return round(time.perf_counter() - t, 1)
