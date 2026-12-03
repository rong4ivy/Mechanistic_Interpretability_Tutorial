"""Check slide decks against the tutorial's rules.

Usage:  python scripts/check_slides.py slides/            (all decks + figure folder)
        python scripts/check_slides.py slides/01_x.md     (one deck)

Rules
  a. no code blocks on slides (code lives in the notebooks)
  b. every slide has written notes (an HTML comment of at least 40 words);
     title and section-divider slides are exempt
  c. no course traces (week, lecture, lab session, seminar, ...) outside citations
  d. every image exists and lives in slides/figures/
  e. every file in slides/figures/ is made by a script in code/figures/ or listed in FIGURES.md
  f. a slide that shows a paper figure (FIGURES.md, source not "author's own") has a cite block
Exit status 1 if any problem is found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_slides import split_slides  # noqa: E402

MIN_NOTE_WORDS = 40
BANNED = ["week", "lecture", "lab session", "seminar", "your presentation", "proposal"]
_CITE = re.compile(r'<div class="(?:cite|refs)"[^>]*>.*?</div>', re.S)
_IMG = re.compile(r'<img[^>]*\bsrc="([^"]+)"|!\[[^\]]*\]\(([^)\s]+)')


def _figure_sources(root: Path) -> dict[str, str]:
    """File name -> source column, from the table in FIGURES.md."""
    table = root / "FIGURES.md"
    rows = {}
    if table.exists():
        for line in table.read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 2 and cells[0] and not set(cells[0]) <= set("-: ") and cells[0] != "File":
                rows[cells[0].strip("`")] = cells[1]
    return rows


def _is_exempt(body: str) -> bool:
    return bool(re.search(r"_class:\s*(title|section)\b", body))


def check_deck(path: Path, root: Path | None = None) -> list[str]:
    path = Path(path)
    root = root or path.resolve().parent.parent
    figures_dir = (root / "slides" / "figures").resolve()
    sources = _figure_sources(root)
    problems = []
    for n, (body, notes) in enumerate(split_slides(path.read_text(encoding="utf-8")), start=1):
        where = f"{path.name} slide {n}"
        if "```" in body:
            problems.append(f"{where}: code block on a slide (move code to a notebook)")
        if not _is_exempt(body) and len(notes.split()) < MIN_NOTE_WORDS:
            problems.append(f"{where}: notes missing or shorter than {MIN_NOTE_WORDS} words")
        plain = _CITE.sub("", body + "\n" + notes)
        plain = re.sub(r"https?://\S+", "", plain)
        for word in BANNED:
            if re.search(rf"\b{re.escape(word)}\b", plain, re.I):
                problems.append(f"{where}: course word '{word}'")
        has_cite = bool(re.search(r'class="cite"', body))
        for m in _IMG.finditer(body):
            src = m.group(1) or m.group(2)
            target = (path.parent / src).resolve()
            if not target.exists() or target.parent != figures_dir:
                problems.append(f"{where}: figure '{src}' missing or not in slides/figures/")
                continue
            source = sources.get(target.name, "")
            if source and "author's own" not in source.lower() and not has_cite:
                problems.append(f"{where}: paper figure '{target.name}' needs a cite block")
    return problems


def check_figures(root: Path) -> list[str]:
    root = Path(root)
    listed = set(_figure_sources(root))
    scripts = " ".join(p.read_text(encoding="utf-8") for p in (root / "code" / "figures").glob("*.py"))
    problems = []
    for f in sorted((root / "slides" / "figures").glob("*")):
        if f.is_file() and f.name not in listed and f.name not in scripts:
            problems.append(f"slides/figures/{f.name}: not made by code/figures/*.py and not in FIGURES.md")
    return problems


def main(args: list[str]) -> int:
    problems = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            for deck in sorted(p.glob("[0-9][0-9]_*.md")):
                problems += check_deck(deck)
            problems += check_figures(p.resolve().parent)
        else:
            problems += check_deck(p)
    for line in problems:
        print(line)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["slides/"]))
