"""Console output that survives a Turkish Windows terminal.

`python` on Windows picks the OEM/ANSI code page for stdout — cp1254 on a
Turkish install. Turkish letters print fine there, but the symbols a CLI reaches
for (✓, →, ✅) are not in the code page, so `print` raises `UnicodeEncodeError`
and takes the whole command down with it. That is a crash on the *reporting*
line, after the real work succeeded, which is the most annoying kind.

`use_utf8_stdout()` switches the stream to UTF-8 and asks it to substitute
rather than raise, so the worst case is a replacement glyph instead of a
traceback.
"""
from __future__ import annotations

import sys

#: ASCII status markers. Preferred over ✓/✗ even with the reconfigure above,
#: because a substituted glyph is still unreadable — these always render.
OK = "[OK]"
FAIL = "[HATA]"
SKIP = "[ATLANDI]"
ARROW = "->"


def use_utf8_stdout() -> None:
    """Make stdout/stderr UTF-8 and non-fatal on unencodable characters."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # a redirected or already-detached stream
            pass
