"""Record the demo screencast for the project video.

Usage (app must already be running on :8501, Foundry Local service Ready):

    python tools/record_demo.py --out <dir>

Produces <dir>/demo.webm plus <dir>/manifest.json — the scene boundaries, so the
edit can cut and speed-ramp without scrubbing the timeline by hand.

Scene selection is not arbitrary. The questions come from a dry run against the
real model: the one the scenario originally called for ("kopya çeken öğrenciye
hangi ceza verilir") is this corpus's known retrieval gap, and the model answers
it by echoing its own prompt. Building a demo around a question measured to fail
would be a strange thing to do on purpose.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from demo_driver import APP_URL, Demo  # noqa: E402
from rag.console import use_utf8_stdout  # noqa: E402

Q_REFUSE = "Yemekhanede bugün öğle yemeğinde ne var?"
Q_SIMPLE = "Öğrenciler sınav sırasında hangi kurallara uymak zorundadır?"
Q_TOOL = "Madde 54'e göre kınama cezası hangi eylemleri kapsar?"

GUIDE = "Öğrenci Disiplin Soruşturması Kılavuzu.pdf"


def scene_giris(d: Demo) -> None:
    """The product in one frame: local, offline, and which models."""
    d.scene("giris", "Açılış — yerel ve çevrimdışı", pace="real")
    page = d.page
    d.hold(1200)
    d.cursor_to(page.get_by_text("Yerel & çevrimdışı"), 900)
    d.hold(900)
    d.cursor_to(page.get_by_text("Sohbet · qwen3-1.7b"), 700)
    d.hold(1100)
    # The four example questions are the router's four routes, spelled out.
    d.cursor_to(page.get_by_text("tek odaklı"), 600)
    d.cursor_to(page.get_by_text("bileşik soru"), 600)
    d.cursor_to(page.get_by_text("madde atfı"), 600)
    d.cursor_to(page.get_by_text("alan dışı"), 800)
    d.hold(1000)


def scene_reddet(d: Demo) -> None:
    """The strongest live moment: an out-of-domain question never reaches the model."""
    d.scene("reddet", "Yönlendirici — alan dışı soru reddediliyor", pace="real")
    d.ask(Q_REFUSE)
    waited = d.wait_for_answer(timeout_ms=120_000)
    d.hold(1200)
    # Located by class, not by text. Streamlit keeps every tab's markup in the
    # DOM, and the Testler tab's plan matrix contains the words "Yönlendirici
    # ajan" — so `get_by_text(...).last` matched a hidden div, `bounding_box()`
    # returned None, and both the scroll and the cursor were skipped without an
    # error. The card lands at the viewport's bottom edge, so `block="end"`
    # brings all of it in rather than centring what will not fit.
    card = d.page.locator(".dp-route").last
    d.reveal(card, hold=1300, block="end")
    d.cursor_to(card, 900)
    d.hold(3200)  # long enough to read the reason line and the signal chips
    print(f"  reddet: {waited}s", flush=True)


def scene_basit(d: Demo) -> None:
    d.scene("basit", "Basit rota — getir ve cevapla", pace="fast")
    d.ask(Q_SIMPLE)
    waited = d.wait_for_answer()
    print(f"  basit: {waited}s", flush=True)

    d.scene("basit_sonuc", "Basit rota — cevap, doğrulayıcı, kaynaklar", pace="real")
    page = d.page
    d.hold(1200)
    verdict = page.locator(".dp-verdict").last
    d.reveal(verdict)
    d.cursor_to(verdict, 900)
    d.hold(2000)
    sources = page.get_by_text("Kullanılan kaynaklar").last
    d.reveal(sources)
    d.click(sources)
    d.hold(2600)
    d.scroll_by(260, 2200)


def scene_belgeler(d: Demo) -> None:
    """Where retrieval quality is actually decided: how the file was cut up."""
    d.scene("belgeler", "Belgeler — yapıya duyarlı parçalama", pace="real")
    page = d.page
    d.scroll_top(700)
    d.click(page.get_by_role("tab", name="Belgeler"))
    d.hold(2200)
    d.polish()
    d.cursor_to(page.get_by_text("Yüklü belge").first, 800)
    d.cursor_to(page.get_by_text("Toplam parça").first, 1200)

    outline = page.get_by_text(f"'{GUIDE}' nasıl parçalandı?").first
    d.reveal(outline, block="start")
    d.click(outline)
    d.hold(2000)
    d.polish()
    for _ in range(4):
        d.scroll_by(330, 1500)
    d.hold(1200)


def scene_arac(d: Demo) -> None:
    d.scene("arac", "Araç kullanan ajan — modelin kendi araması", pace="fast")
    page = d.page
    d.click(page.get_by_role("tab", name="Sohbet"))
    d.hold(1400)
    d.polish()
    d.scroll_by(20000, 900)  # down to the chat box
    d.ask(Q_TOOL)
    waited = d.wait_for_answer()
    print(f"  arac: {waited}s", flush=True)

    d.scene("arac_sonuc", "Araç çağrıları ve madde yolu", pace="real")
    d.hold(1200)
    try:
        calls = page.get_by_text("Ajanın yaptığı araç çağrıları").last
        d.reveal(calls)
        d.click(calls)
        d.hold(3000)
    except Exception:
        print("  (araç çağrıları paneli yok — model araç çağırmamış olabilir)", flush=True)
    sources = page.get_by_text("Kullanılan kaynaklar").last
    d.reveal(sources)
    d.click(sources)
    d.hold(3000)


def scene_testler(d: Demo) -> None:
    d.scene("testler", "Testler — plan matrisi ve birim testleri", pace="real")
    page = d.page
    d.scroll_top(700)
    d.click(page.get_by_role("tab", name="Testler"))
    d.hold(2000)
    d.polish()
    for _ in range(3):
        d.scroll_by(320, 1300)

    run = page.get_by_text("Birim testlerini çalıştır").first
    d.reveal(run)
    d.click(run)
    d.scene("testler_yesil", "Birim testleri yeşil", pace="real")
    page.get_by_text("Tüm testler geçti", exact=False).wait_for(state="visible", timeout=240_000)
    d.polish()
    d.hold(2600)

    d.scene("olcum", "Kayıtlı değerlendirme — rota dağılımı ve gecikme", pace="real")
    try:
        chart = page.get_by_text("Soru başına gecikme", exact=False).first
        d.reveal(chart, block="start")
        d.hold(3200)
        d.scroll_by(300, 2400)
    except Exception:
        print("  (gecikme grafiği bulunamadı)", flush=True)


SCENES = [scene_giris, scene_reddet, scene_basit, scene_belgeler, scene_arac, scene_testler]


def warm_up(browser) -> None:
    """Boot the app's Foundry client in a throwaway session, before recording.

    `get_foundry_client` is cached per *process*, not per session, so paying for
    it here means the recorded session never shows it. That matters more than it
    sounds: the boot spinner would otherwise land on the refusal question, which
    is the one moment in the video that has to look instant — the whole point of
    it is that the router answers in under two seconds without calling a model.
    """
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, locale="tr-TR")
    page = ctx.new_page()
    try:
        page.goto(APP_URL, wait_until="networkidle", timeout=240_000)
        page.wait_for_timeout(3000)
        box = page.get_by_placeholder("Sorunuzu yazın")
        box.click()
        box.fill(Q_REFUSE)
        box.press("Enter")
        page.get_by_text("Tamamlandı", exact=False).last.wait_for(
            state="visible", timeout=300_000
        )
        print("  isinma tamam", flush=True)
    except Exception:
        print(f"  isinma atlandi:\n{traceback.format_exc()}", flush=True)
    finally:
        ctx.close()


def main() -> None:
    use_utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="Comma-separated scene names.")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    video_dir = out / "raw"
    video_dir.mkdir(exist_ok=True)

    picked = args.only.split(",") if args.only else []
    wanted = [s for s in SCENES if not picked or s.__name__[len("scene_"):] in picked]

    started = time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--force-color-profile=srgb", "--hide-scrollbars"])
        if not args.no_warmup:
            print("[  0.0s] isinma: Foundry istemcisi kuruluyor", flush=True)
            warm_up(browser)
        ctx = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            record_video_dir=str(video_dir),
            record_video_size={"width": 1920, "height": 1080},
            locale="tr-TR",
        )
        page = ctx.new_page()
        d = Demo(page, out / "manifest.json")
        try:
            d.open_app()
            for scene in wanted:
                name = scene.__name__[len("scene_"):]
                print(f"[{d.at():7.1f}s] sahne: {name}", flush=True)
                try:
                    scene(d)
                except Exception:
                    print(f"  HATA ({name}):\n{traceback.format_exc()}", flush=True)
                    d.polish()
                d.save()
        finally:
            d.save()
            ctx.close()  # the video is only written on context close
            browser.close()

    # Playwright names the file after an internal id; give it a stable one.
    files = sorted(video_dir.glob("*.webm"), key=lambda f: f.stat().st_mtime)
    if files:
        target = out / "demo.webm"
        target.unlink(missing_ok=True)
        files[-1].rename(target)
        print(f"\nvideo : {target}  ({target.stat().st_size / 1e6:.1f} MB)")
    print(f"sahne : {out / 'manifest.json'}")
    print(f"sure  : {time.time() - started:.0f}s")
    print(json.dumps(json.loads((out / "manifest.json").read_text(encoding="utf-8")),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
