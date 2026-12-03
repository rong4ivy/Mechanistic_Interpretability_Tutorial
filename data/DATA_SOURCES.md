# Data sources

The datasets used by the notebooks are small and ship inside the helper package (`mi_tutorial/datasets/` and `mi_tutorial/data.py`), so they also work after `pip install` on Colab.

| Dataset | Where | Source | Licence |
|---|---|---|---|
| Subject–verb agreement prefixes (768 = 16 subject nouns × 4 nearby nouns × 3 prepositions × 2 × 2 numbers) | `mi_tutorial/data.py`, `agreement_items()` | Constructed for this tutorial. The design, a subject followed by an "attractor" noun of the same or different number, follows Linzen, T., Dupoux, E., & Goldberg, Y. (2016). Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies. *TACL*, 4, 521–535. | CC BY 4.0 |
| Valence event pairs (30 matched positive/negative events; 20 train, 10 test) and 8 neutral events | `mi_tutorial/datasets/valence_pairs.csv`, `valence_pairs()`, `NEUTRAL_EVENTS` | Constructed for this tutorial. | CC BY 4.0 |
| Eleven basic colour terms with sRGB values | `mi_tutorial/data.py`, `colour_terms()` | XKCD colour survey: Munroe, R. (2010). *Color Survey Results*. <https://blog.xkcd.com/2010/05/03/color-survey-results/>; values as distributed with matplotlib (`matplotlib.colors.XKCD_COLORS`). Converted to CIELAB (D65) by `srgb_to_lab`. | CC0 (public domain) |

The colour-term study discussed in deck 04 (Abdou et al., 2021) uses the Color Lexicon of American English (Lindsey & Brown, 2014). Those data are not redistributed here; the notebook's colour RSA is a smaller analogue with the XKCD colours.
