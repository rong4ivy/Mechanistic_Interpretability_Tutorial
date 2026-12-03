"""Report relative links in Markdown files that point to files which do not exist.

Usage:  python scripts/check_links.py   (from the repository root)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_LINK = re.compile(r"\]\(([^)\s]+)\)")
SKIP_DIRS = {".git", ".venv", "node_modules", ".superpowers", "build"}


def broken_links(root: Path) -> list[str]:
    root = Path(root)
    problems = []
    for md in sorted(root.rglob("*.md")):
        if SKIP_DIRS & set(md.relative_to(root).parts):
            continue
        for target in _LINK.findall(md.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue
            path = target.split("#")[0]
            if path and not (md.parent / path).exists():
                problems.append(f"{md.relative_to(root)}: {target}")
    return problems


if __name__ == "__main__":
    found = broken_links(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
    print("\n".join(found) or "all links resolve")
    raise SystemExit(1 if found else 0)
