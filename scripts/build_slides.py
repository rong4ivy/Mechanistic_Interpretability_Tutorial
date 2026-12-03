"""Build a Marp deck into slides-only PDF + HTML and a slides-plus-notes handout.

Usage:  python scripts/build_slides.py slides/01_transformer.md [more decks ...]

Needs Node.js; Marp CLI is run through npx (version pinned below).
Outputs go to slides/build/.
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

MARP = ["npx", "--yes", "@marp-team/marp-cli@4.5.1"]
ROOT = Path(__file__).resolve().parents[1]
THEME = ROOT / "slides" / "theme" / "mi-tutorial.css"

DIRECTIVE_KEYS = {
    "class", "paginate", "header", "footer", "backgroundColor", "backgroundImage",
    "backgroundPosition", "backgroundRepeat", "backgroundSize", "color", "theme", "size", "style",
}
_COMMENT = re.compile(r"<!--(.*?)-->", re.S)


def is_directive(comment: str) -> bool:
    """A Marp directive comment, e.g. ``_class: compact`` (not a note)."""
    lines = [ln.strip() for ln in comment.strip().splitlines() if ln.strip()]
    if not lines:
        return False
    for ln in lines:
        m = re.match(r"_?([A-Za-z]+)\s*:", ln)
        if not m or m.group(1) not in DIRECTIVE_KEYS:
            return False
    return True


def strip_front_matter(md: str) -> str:
    if md.startswith("---"):
        end = md.find("\n---", 3)
        if end != -1:
            return md[end + 4:]
    return md


def split_slides(md: str) -> list[tuple[str, str]]:
    """Return ``(slide body without notes, notes text)`` for every slide."""
    body = strip_front_matter(md)
    chunks = re.split(r"^---\s*$", body, flags=re.M)
    slides = []
    for chunk in chunks:
        if not chunk.strip():
            continue
        notes = [c.strip() for c in _COMMENT.findall(chunk) if not is_directive(c)]
        content = _COMMENT.sub(lambda m: m.group(0) if is_directive(m.group(1)) else "", chunk)
        slides.append((content.strip(), "\n\n".join(notes)))
    return slides


def _marp(args: list[str]) -> None:
    subprocess.run(MARP + ["--theme-set", str(THEME), "--html", "--allow-local-files", *args],
                   check=True, stdin=subprocess.DEVNULL)


def _notes_html(text: str) -> str:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    return "\n".join(f"<p>{html.escape(p)}</p>" for p in paras)


def build(deck: Path) -> None:
    out = ROOT / "slides" / "build"
    out.mkdir(parents=True, exist_ok=True)
    stem = deck.stem
    _marp([str(deck), "--pdf", "-o", str(out / f"{stem}.pdf")])
    _marp([str(deck), "-o", str(out / f"{stem}.html")])
    img_dir = out / f"{stem}_images"
    img_dir.mkdir(exist_ok=True)
    _marp([str(deck), "--images", "png", "-o", str(img_dir / f"{stem}.png")])
    images = sorted(img_dir.glob(f"{stem}.*.png"), key=lambda p: int(p.suffixes[-2][1:]))
    slides = split_slides(deck.read_text(encoding="utf-8"))
    if len(images) != len(slides):
        raise SystemExit(f"{deck}: {len(images)} images but {len(slides)} slides")
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{html.escape(stem)} — slides and notes</title>",
        "<style>body{max-width:960px;margin:2em auto;font:17px/1.55 system-ui,sans-serif;color:#1d2733}"
        "img{width:100%;border:1px solid #ccd;border-radius:6px}"
        "section{margin-bottom:3em}h2{font-size:14px;color:#667}</style></head><body>",
    ]
    for i, (img, (_, notes)) in enumerate(zip(images, slides), start=1):
        parts.append(f"<section><h2>Slide {i}</h2><img src='{img_dir.name}/{img.name}' alt='Slide {i}'>"
                     f"{_notes_html(notes)}</section>")
    parts.append("</body></html>")
    (out / f"{stem}_handout.html").write_text("\n".join(parts), encoding="utf-8")
    print(f"built {stem}: pdf, html, handout")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        build(Path(arg).resolve())
