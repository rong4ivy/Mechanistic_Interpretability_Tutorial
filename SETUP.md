# Setup

## Option 1: Google Colab (nothing to install)

Click the **Open in Colab** badge at the top of any notebook. The first code cell installs the helper package `mi_tutorial` when it detects Colab. Core notebooks run on Colab's free CPU; extended notebooks (from unit 03 on) need a GPU: *Runtime → Change runtime type → T4 GPU*.

## Option 2: your own computer

Requirements: Python 3.10 or newer, about 2 GB of free disk space (GPT-2 small is about 500 MB; it is downloaded once and cached by Hugging Face).

```bash
git clone https://github.com/rong4ivy/Mechanistic_Interpretability_Tutorial
cd Mechanistic_Interpretability_Tutorial
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,tl,nnsight]"
jupyter lab
```

The extras are optional: `tl` installs TransformerLens, `nnsight` installs nnsight (both used from notebook 02 on), and `dev` installs Jupyter and the test tools.

Check the installation:

```bash
pytest -m "not slow"        # fast unit tests on a tiny model
pytest -m slow              # tests with GPT-2 small (downloads it)
```

The notebooks run on the CPU. On Apple silicon the code deliberately does not switch to the `mps` device, because some operations give slightly different numbers there and the notebooks check exact equalities.

## Models that need a Hugging Face token

GPT-2, Pythia and Qwen models download without an account. Some later notebooks use Gemma 2 (for its ready-made sparse autoencoders). Gemma requires accepting its licence on Hugging Face once, and a token:

1. Accept the licence on the model page, e.g. <https://huggingface.co/google/gemma-2-2b>.
2. Create a read token at <https://huggingface.co/settings/tokens>.
3. Run `huggingface-cli login` locally, or add the token as a Colab secret named `HF_TOKEN`.

## Building the slides

The decks in `slides/` are [Marp](https://marp.app/) Markdown. They render on GitHub as plain Markdown; to get PDF, HTML and a handout with the written notes under each slide you need [Node.js](https://nodejs.org/) (18 or newer):

```bash
python scripts/check_slides.py slides/                 # rules: no code on slides, notes on every slide, figures cited
python scripts/build_slides.py slides/01_transformer.md  # -> slides/build/01_transformer.{pdf,html} and _handout.html
make slides                                            # all decks
```

Marp CLI is fetched automatically through `npx` the first time. In VS Code, the *Marp for VS Code* extension previews the decks; add `slides/theme/mi-tutorial.css` to the setting `markdown.marp.themes`.

## Running all checks

```bash
make test           # unit tests
make lint-slides    # slide rules
make notebooks      # runs every core and solutions notebook (a few minutes)
python scripts/check_links.py
```
