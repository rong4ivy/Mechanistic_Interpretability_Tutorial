import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_slides import check_deck, check_figures  # noqa: E402
from build_slides import split_slides  # noqa: E402

FRONT = "---\nmarp: true\ntheme: mi-tutorial\n---\n\n"
LONG = " ".join(["This note explains the slide in full written sentences for a reader."] * 5)
FIG_TABLE = ("| File | Source | Figure | URL | Licence |\n|---|---|---|---|---|\n"
             "| paper.png | Vaswani et al. (2017) | Fig. 1 | https://arxiv.org/abs/1706.03762 | arXiv |\n"
             "| mine.png | author's own | – | – | CC BY 4.0 |\n")


def _repo(tmp_path):
    (tmp_path / "slides" / "figures").mkdir(parents=True)
    (tmp_path / "code" / "figures").mkdir(parents=True)
    (tmp_path / "FIGURES.md").write_text(FIG_TABLE)
    for f in ("paper.png", "mine.png"):
        (tmp_path / "slides" / "figures" / f).write_bytes(b"png")
    return tmp_path


def _deck(tmp_path, body="# A slide\n\n- a point", notes=LONG):
    root = _repo(tmp_path)
    deck = root / "slides" / "01_test.md"
    note = f"<!--\n{notes}\n-->\n" if notes else ""
    deck.write_text(FRONT + f"<!-- _class: compact -->\n\n{body}\n\n{note}")
    return deck


def test_clean_deck_passes(tmp_path):
    assert check_deck(_deck(tmp_path)) == []


def test_flags_code_fence(tmp_path):
    assert any("code" in p for p in check_deck(_deck(tmp_path, body="```python\nx = 1\n```")))


def test_flags_missing_notes(tmp_path):
    assert any("notes" in p for p in check_deck(_deck(tmp_path, notes="")))


def test_directive_comment_is_not_notes(tmp_path):
    # the deck has a `_class` directive but no notes: still flagged
    assert any("notes" in p for p in check_deck(_deck(tmp_path, notes="")))


def test_flags_course_word(tmp_path):
    assert any("week" in p.lower() for p in check_deck(_deck(tmp_path, notes=LONG + " In Week 3 we saw it.")))


def test_course_word_inside_citation_is_allowed(tmp_path):
    body = '# A\n\n<div class="cite"><p>Smith (2020). Lecture Notes in Computer Science.</p></div>'
    assert check_deck(_deck(tmp_path, body=body)) == []


def test_flags_missing_figure(tmp_path):
    assert any("figure" in p for p in check_deck(_deck(tmp_path, body='<img src="figures/nope.png">')))


def test_flags_uncited_paper_figure(tmp_path):
    problems = check_deck(_deck(tmp_path, body='<img src="figures/paper.png">'))
    assert any("cite" in p for p in problems)


def test_cited_paper_figure_and_own_figure_pass(tmp_path):
    body = ('<img src="figures/paper.png">\n<img src="figures/mine.png">\n'
            '<div class="cite"><p>Vaswani et al. (2017), Fig. 1.</p></div>')
    assert check_deck(_deck(tmp_path, body=body)) == []


def test_check_figures_flags_unlisted_file(tmp_path):
    root = _repo(tmp_path)
    (root / "slides" / "figures" / "orphan.png").write_bytes(b"png")
    (root / "slides" / "figures" / "scripted.png").write_bytes(b"png")
    (root / "code" / "figures" / "make.py").write_text("plt.savefig('slides/figures/scripted.png')")
    problems = check_figures(root)
    assert len(problems) == 1 and "orphan.png" in problems[0]


def test_split_slides_separates_notes():
    md = FRONT + "<!-- _class: title -->\n# A\n<!--\nnote a\n-->\n\n---\n\n# B\n<!--\nnote b\n-->\n"
    slides = split_slides(md)
    assert len(slides) == 2
    assert slides[1] == ("# B", "note b")
    assert slides[0] == ("<!-- _class: title -->\n# A", "note a")
