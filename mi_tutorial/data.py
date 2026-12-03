"""Small datasets used by the notebooks.

* Subject–verb agreement prefixes (constructed for this tutorial; design after Linzen et al., 2016).
* Matched positive/negative event pairs for valence (constructed for this tutorial).
* Eleven basic colour terms with colour coordinates (XKCD colour survey, CC0, via matplotlib).

Sources and licences: ``data/DATA_SOURCES.md`` in the repository.
"""

from __future__ import annotations

import random
import itertools
from pathlib import Path

import pandas as pd

_DIR = Path(__file__).parent / "datasets"

AGREEMENT_SUBJECTS = [("key", "keys"), ("author", "authors"), ("picture", "pictures"), ("road", "roads"),
                      ("label", "labels"), ("teacher", "teachers"), ("bottle", "bottles"), ("friend", "friends"),
                      ("door", "doors"), ("letter", "letters"),                       # train
                      ("doctor", "doctors"), ("window", "windows"), ("player", "players"),
                      ("book", "books"), ("girl", "girls"), ("car", "cars")]          # test: new nouns
AGREEMENT_NEARBY = [("cabinet", "cabinets"), ("table", "tables"), ("house", "houses"), ("chair", "chairs")]
AGREEMENT_PREPS = ["to the", "near the", "behind the"]
N_AGREEMENT_TRAIN_NOUNS = 10

VALENCE_FRAME = "{}. Now I feel"
NEUTRAL_EVENTS = ["The train arrived at the station", "The meeting ended at three",
                  "The report has six sections", "The shop opens at nine",
                  "I bought a new notebook", "The bus was on time",
                  "It is Tuesday today", "The window faces the street"]

COLOUR_TERMS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "grey", "black", "white"]


def agreement_items() -> pd.DataFrame:
    """All prefixes 'The <subject> <prep> <nearby noun>' (16 subjects × 4 nouns × 3 preps × 2 × 2 = 768).

    Columns: prefix, subject_noun (singular form), subject ('sg'/'pl'), nearby ('sg'/'pl'), prep,
    split ('train' for the first 10 subject nouns, 'test' for the 6 new ones).
    """
    rows = []
    for k, ((s_sg, s_pl), (n_sg, n_pl), prep) in enumerate(
            itertools.product(AGREEMENT_SUBJECTS, AGREEMENT_NEARBY, AGREEMENT_PREPS)):
        split = "train" if AGREEMENT_SUBJECTS.index((s_sg, s_pl)) < N_AGREEMENT_TRAIN_NOUNS else "test"
        for subj, s in [("sg", s_sg), ("pl", s_pl)]:
            for near, n in [("sg", n_sg), ("pl", n_pl)]:
                rows.append({"prefix": f"The {s} {prep} {n}", "subject_noun": s_sg, "subject": subj,
                             "nearby": near, "prep": prep, "split": split})
    return pd.DataFrame(rows)


def valence_pairs() -> pd.DataFrame:
    """30 matched event pairs (positive, negative); the first 20 are 'train', the last 10 'test'."""
    return pd.read_csv(_DIR / "valence_pairs.csv")


def srgb_to_lab(hex_colour: str) -> tuple[float, float, float]:
    """Convert an sRGB colour such as '#ff0000' to CIELAB (D65 white point)."""
    h = hex_colour.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    r, g, b = lin
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def colour_terms() -> pd.DataFrame:
    """Eleven basic colour terms with their XKCD-survey colour and its CIELAB coordinates."""
    from matplotlib.colors import XKCD_COLORS

    rows = []
    for term in COLOUR_TERMS:
        hex_colour = XKCD_COLORS[f"xkcd:{term}"]
        L, a, b = srgb_to_lab(hex_colour)
        rows.append({"term": term, "hex": hex_colour, "L": L, "a": a, "b": b})
    return pd.DataFrame(rows)


IOI_NAMES = ["Mary", "John", "Alice", "Bob", "Tom", "James", "Sarah", "Kate", "Paul", "Anna", "Mark", "Lisa"]
IOI_TEMPLATES = [
    "When {A} and {B} went to the store, {C} gave a drink to",
    "When {A} and {B} went to the park, {C} gave a ball to",
    "After {A} and {B} went to the office, {C} handed a letter to",
    "When {A} and {B} got a snack at the cafe, {C} decided to give it to",
]


def ioi_items(n: int = 24, seed: int = 0) -> pd.DataFrame:
    """Indirect-object prompts in the style of Wang et al. (2023), each with an ABC comparison prompt.

    ``clean``: "When IO and S went …, S gave a drink to" (answer: IO).
    ``corrupt``: the same template with three other names, so no name is repeated.
    Every name is one GPT-2 token with a leading space.
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        io, s, a, b, c = rng.sample(IOI_NAMES, 5)
        t = IOI_TEMPLATES[i % len(IOI_TEMPLATES)]
        rows.append(dict(clean=t.format(A=io, B=s, C=s), corrupt=t.format(A=a, B=b, C=c),
                         io=io, s=s, template=i % len(IOI_TEMPLATES)))
    return pd.DataFrame(rows)
