"""Share a compact navigation bar and embedded styles between the two local views."""

from pathlib import Path

ASSETS = Path(__file__).parent
TABS = [
    ("overview", "Overview"),
    ("policy", "Router"),
    ("benchmarks", "Public data"),
    ("readers", "Models &amp; judge"),
    ("traces", "Traces"),
]
MARK = """<div class="brand">
<svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true">
<path d="M3 22V7a3 3 0 0 1 5.5-1.65L19 21.4A3.2 3.2 0 0 0 25 20V6" stroke="currentColor" stroke-width="3.4" stroke-linecap="round"/>
<path d="M3 22 15 5" stroke="var(--signal)" stroke-width="3.4" stroke-linecap="round"/>
<circle cx="15" cy="5" r="3.2" fill="var(--signal)"/>
</svg>MemRoute</div>"""
PLAY_LINK = '<a href="/" class="play-link">Playground</a>'


def frame(template, *, playground=False, report_available=True):
    links = []
    if playground:
        links.append(PLAY_LINK.replace("<a ", '<a aria-current="page" '))
    if report_available:
        path = "/report" if playground else ""
        links.extend(f'<a href="{path}#{key}">{title}</a>' for key, title in TABS)
    nav = '<nav aria-label="Workspace">' + "".join(links) + "</nav>"
    return (
        template.replace("__COMMON__", (ASSETS / "ui.css").read_text(encoding="utf8"))
        .replace("__NAV__", nav)
        .replace("__MARK__", MARK)
    )
