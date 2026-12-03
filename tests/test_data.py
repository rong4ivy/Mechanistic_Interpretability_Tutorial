from mi_tutorial.data import agreement_items, colour_terms, srgb_to_lab, valence_pairs


def test_agreement_items_shape_and_splits():
    d = agreement_items()
    assert len(d) == 768
    assert set(d.split) == {"train", "test"}
    assert not set(d[d.split == "train"].subject_noun) & set(d[d.split == "test"].subject_noun)
    assert d.prefix.str.startswith("The ").all()
    assert set(d.subject) == set(d.nearby) == {"sg", "pl"}


def test_valence_pairs_loaded():
    v = valence_pairs()
    assert len(v) >= 26
    assert (v.split.iloc[:20] == "train").all() and (v.split.iloc[20:] == "test").all()
    assert (v.positive.str.len() > 0).all() and (v.negative.str.len() > 0).all()


def test_srgb_to_lab_known_values():
    for got, want, tol in [(srgb_to_lab("#ffffff"), (100, 0, 0), 0.5),
                           (srgb_to_lab("#000000"), (0, 0, 0), 0.5),
                           (srgb_to_lab("#ff0000"), (53.24, 80.09, 67.20), 0.1)]:
        assert all(abs(g - w) < tol for g, w in zip(got, want)), got


def test_colour_terms():
    c = colour_terms().set_index("term")
    assert len(c) == 11
    assert c.loc["white", "L"] > c.loc["grey", "L"] > c.loc["black", "L"]


def test_ioi_items_pairs_clean_and_abc_prompts():
    from mi_tutorial.data import ioi_items
    d = ioi_items(n=12, seed=0)
    assert len(d) == 12 and set(d.columns) >= {"clean", "corrupt", "io", "s"}
    r = d.iloc[0]
    assert r.clean.count(r.s) == 2 and r.clean.count(r.io) == 1   # S repeated, IO once
    assert r.io not in r.corrupt and r.s not in r.corrupt          # ABC: three other names
    assert len(r.clean.split()) == len(r.corrupt.split())
