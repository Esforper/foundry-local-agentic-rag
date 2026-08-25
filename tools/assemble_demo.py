"""Cut and speed-ramp the recorded screencast into a deliverable video.

    python tools/assemble_demo.py --take <dir> [--factor 5] [--offset 0.0]

Reads <dir>/demo.webm and <dir>/manifest.json and writes <dir>/demo_final.mp4
plus <dir>/cue_sheet.md.

Why speed-ramp at all: an answer takes over a minute on this CPU, so a real-time
recording is mostly a progress spinner. The scenes the recorder marked `fast` are
exactly those waits. They are sped up and **labelled on screen** — the label is
the point. A demo that quietly hides its latency is lying about the thing this
project spent most of its effort measuring; one that says "5× hızlandırıldı" in
the corner is just edited. Everything else stays at 1×, including the refusal,
which is genuinely fast and has to be seen to be believed.

Re-shooting one scene
---------------------
`--take` may be repeated. Takes are read in play order and a scene is taken from
the first take that has it, so a re-shot opening can be spliced in front of an
otherwise good recording:

    python tools/assemble_demo.py --take kayit/take5 --take kayit/take4

This matters because a take is expensive and not reproducible: the model's
answers differ every run, and a take whose answers came out clean is worth
keeping even when one scene needs another pass.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.console import ARROW, use_utf8_stdout  # noqa: E402

#: Segoe UI covers Turkish; drawtext needs a real font file, not a family name.
FONT = "C:/Windows/Fonts/segoeui.ttf"


def _ffmpeg_font(path: str) -> str:
    """Escape a Windows path for ffmpeg's filter-argument parser."""
    return path.replace("\\", "/").replace(":", r"\:")


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets,r_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    num, den = (int(x) for x in stream["r_frame_rate"].split("/"))
    return int(stream["nb_read_packets"]) / (num / den)


def auto_offset(total: float, scenes: list[dict]) -> float:
    """How far a take's video clock lags its recorder's clock.

    The recorder starts its stopwatch before navigating; the video's first frame
    only exists once the page paints, so the two clocks differ by the page-load
    time. Both stop together, so the gap is the difference between the last
    scene's end and the video's length. Measured at ~0.2-2s depending on load —
    small, but enough to slide a speed change onto the wrong side of an answer.
    """
    return round(total - scenes[-1]["end"], 2)


def collect(takes: list[Path], offset_override: float | None) -> tuple[list[dict], list[dict]]:
    """Resolve takes into (ffmpeg inputs, scenes in play order).

    **The last take gives the running order**; earlier takes override individual
    scenes by key. That split matters: a re-shoot usually covers a few scenes
    from anywhere in the video, so taking the order from the re-shoot would play
    them in the order they were filmed rather than the order they belong in.
    """
    inputs: list[dict] = []
    loaded: list[dict] = []
    for path in takes:
        video = path / "demo.webm"
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        total = duration(video)
        offset = (auto_offset(total, manifest["scenes"])
                  if offset_override is None else offset_override)
        inputs.append({"video": video, "total": total, "offset": offset, "take": path.name})
        loaded.append({key_scene["key"]: key_scene for key_scene in manifest["scenes"]})
        loaded[-1]["__order__"] = [s["key"] for s in manifest["scenes"]]

    order: list[str] = list(loaded[-1]["__order__"])
    for take in loaded[:-1]:                      # scenes only an override take has
        for key in take["__order__"]:
            if key not in order:
                order.append(key)

    plan: list[dict] = []
    used = [0] * len(loaded)
    for key in order:
        for index, take in enumerate(loaded):
            if key in take:
                plan.append({**take[key], "input": index})
                used[index] += 1
                break

    for index, source in enumerate(inputs):
        print(f"çekim {index}: {source['take']} · {source['total']:.1f}s "
              f"· kayma {source['offset']:+.2f}s · {used[index]} sahne kullanıldı")
    return inputs, plan


def merge_scenes(plan: list[dict]) -> list[dict]:
    """Collapse neighbouring scenes that share a pace *and* a source take.

    Fewer cuts means fewer concat seams, and pace is the only thing the filter
    graph varies. Scenes from different takes can never merge — they are
    different files with different clocks.
    """
    merged: list[dict] = []
    for s in plan:
        last = merged[-1] if merged else None
        contiguous = (
            last is not None
            and last["pace"] == s["pace"]
            and last["input"] == s["input"]
            and abs(last["end"] - s["start"]) < 0.5
        )
        if contiguous:
            last["end"] = s["end"]
            last["titles"].append(s["title"])
        else:
            merged.append({"pace": s["pace"], "start": s["start"], "end": s["end"],
                           "input": s["input"], "titles": [s["title"]]})
    return merged


def resolve(segments: list[dict], inputs: list[dict], factor: float, tail: float) -> list[dict]:
    """Turn scene timestamps into trim windows on their own take's timeline."""
    out: list[dict] = []
    for seg in segments:
        source = inputs[seg["input"]]
        extra = tail if seg is segments[-1] else 0.0
        start = max(0.0, seg["start"] + source["offset"])
        end = min(source["total"], seg["end"] + source["offset"] + extra)
        if end - start < 0.4:
            continue
        speed = factor if seg["pace"] == "fast" else 1.0
        out.append({**seg, "trim_start": start, "trim_end": end, "speed": speed,
                    "length": (end - start) / speed})
    return out


def _mmss(seconds: float) -> str:
    return f"{int(seconds) // 60}:{seconds % 60:04.1f}"


def write_cue_sheet(take: Path, resolved: list[dict], factor: float) -> Path:
    """Timestamps in the *finished* video, for the voice-over pass.

    Without this the narrator has to scrub the timeline to find where each scene
    landed — and the speed ramps mean the finished timestamps have no simple
    relationship to the recording's.
    """
    lines = [
        "# Cue sheet — demo_final.mp4",
        "",
        "Nihai videodaki zaman kodları. Seslendirmeyi bunlara hizala.",
        "",
        "| Başlangıç | Süre | Hız | Ekranda ne var |",
        "|---|---|---|---|",
    ]
    clock = 0.0
    for seg in resolved:
        speed = "⏩ " + format(factor, "g") + "×" if seg["speed"] != 1 else "1×"
        lines.append(f"| **{_mmss(clock)}** | {seg['length']:.1f}s | {speed} | "
                     f"{' · '.join(seg['titles'])} |")
        clock += seg["length"]
    lines += ["", f"**Toplam:** {_mmss(clock)}", ""]
    path = take / "cue_sheet.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build(takes: list[Path], factor: float, offset: float | None, tail: float) -> Path:
    inputs, plan = collect(takes, offset)
    resolved = resolve(merge_scenes(plan), inputs, factor, tail)

    filters, parts = [], []
    label = _ffmpeg_font(FONT)
    for i, seg in enumerate(resolved):
        chain = (f"[{seg['input']}:v]trim=start={seg['trim_start']:.2f}:end={seg['trim_end']:.2f},"
                 "setpts=PTS-STARTPTS")
        if seg["speed"] != 1:
            chain += f",setpts=PTS/{factor:g}"
            chain += (
                f",drawtext=fontfile='{label}':text='{factor:g}× hızlandırıldı'"
                ":fontcolor=white:fontsize=30:box=1:boxcolor=0x0078D4@0.92:boxborderw=14"
                ":x=w-tw-48:y=48"
            )
        filters.append(f"{chain}[v{i}]")
        parts.append(f"[v{i}]")

    out = takes[0] / "demo_final.mp4"
    write_cue_sheet(takes[0], resolved, factor)

    graph = ";".join(filters) + ";" + "".join(parts) + f"concat=n={len(parts)}:v=1:a=0[out]"
    cmd = ["ffmpeg", "-y"]
    for source in inputs:
        cmd += ["-i", str(source["video"])]
    cmd += [
        "-filter_complex", graph, "-map", "[out]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "20",
        "-pix_fmt", "yuv420p", "-r", "30", "-movflags", "+faststart",
        str(out),
    ]

    print(f"\n{len(resolved)} parça:")
    for seg in resolved:
        mark = f"{factor:g}x" if seg["speed"] != 1 else "1x"
        print(f"  {mark:>4}  [{inputs[seg['input']]['take']}] "
              f"{seg['trim_start']:7.1f} {ARROW} {seg['trim_end']:7.1f}  "
              f"{' | '.join(seg['titles'])}")
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"\nçıktı : {out}  ({out.stat().st_size / 1e6:.1f} MB · {duration(out):.1f}s)")
    return out


def main() -> None:
    use_utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", action="append", required=True,
                    help="Take directory. Repeat in play order to splice a re-shot scene.")
    ap.add_argument("--factor", type=float, default=5.0)
    ap.add_argument("--offset", type=float, default=None,
                    help="Shift every manifest timestamp. Default: measured per take.")
    ap.add_argument("--tail", type=float, default=2.0,
                    help="Extra seconds kept after the final scene.")
    args = ap.parse_args()
    build([Path(t) for t in args.take], args.factor, args.offset, args.tail)


if __name__ == "__main__":
    main()
