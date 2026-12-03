# Looking Inside a Language Model

**A hands-on tutorial in mechanistic interpretability: record, read and change what a language model computes, and learn what each method can and cannot show.**

Most tutorials on interpretability teach *how to run* a method. This one also teaches *what a result licenses*: every unit pairs a method with its controls and ends with a table that sorts each claim by the kind of evidence behind it (association, intervention, counterfactual). The core notebooks run on an ordinary laptop with GPT-2 small; extended notebooks repeat classic published results on larger open models on a free Colab GPU.

Two running examples connect all units:

- **Valence** — *We won the final. Now I feel* → *happy* or *sad*?
- **Subject–verb agreement** — *The keys to the cabinet* → *is* or *are*?

## About this project

This tutorial began as one module of an advanced seminar for graduate students on language models and cognition that I teach at the University of Tübingen. The lectures and lab sessions of that module have since been extended into a self-contained resource: every slide comes with written notes for self-study, every number on a slide is reproduced by a notebook, and no course context is needed to follow it.

The aim is to help more people understand mechanistic interpretability: what it means to look inside a language model, how the main methods work, and how to tell what a result does and does not show. It is written for anyone curious about how language models work, including students, researchers from linguistics, psychology and cognitive science, and engineers new to the field. Some Python helps; no prior interpretability knowledge is assumed.

## Learning path

Each unit has a slide deck with written notes (ideas, no code) and notebooks (code, no new ideas).

| # | Unit | Question | Slides | Notebooks |
|---|---|---|---|---|
| 00 | Introduction | What is mechanistic interpretability, and how to use this tutorial | [deck](slides/00_introduction.md) | — |
| 01 | The Transformer | How does a model turn tokens into a next-token probability? | [deck](slides/01_transformer.md) | [core](notebooks/01_transformer/core.ipynb) · [exercises](notebooks/01_transformer/exercises.ipynb) · [solutions](notebooks/01_transformer/solutions.ipynb) |
| 02 | Getting at activations | What is an activation, and how do we record it? | [deck](slides/02_activations.md) | [core](notebooks/02_activations/core.ipynb) · [exercises](notebooks/02_activations/exercises.ipynb) · [solutions](notebooks/02_activations/solutions.ipynb) |
| 03 | Look | What does each layer "think"? Logit lens, direct logit attribution, attention patterns | [deck](slides/03_look.md) | [core](notebooks/03_look/core.ipynb) · [exercises](notebooks/03_look/exercises.ipynb) · [solutions](notebooks/03_look/solutions.ipynb) |
| 04 | Read | What information is in the activations? Probes and controls, PCA, RSA | [deck](slides/04_read.md) | [core](notebooks/04_read/core.ipynb) · [exercises](notebooks/04_read/exercises.ipynb) · [solutions](notebooks/04_read/solutions.ipynb) |
| 05 | Change | Does the model use it? Steering, patching, ablation, concept erasure | [deck](slides/05_change.md) | [core](notebooks/05_change/core.ipynb) · [exercises](notebooks/05_change/exercises.ipynb) · [solutions](notebooks/05_change/solutions.ipynb) |
| 06 | Frontier | Features, superposition, sparse autoencoders | coming | coming |
| 07 | Capstone | One question from start to finish, then a project of your own | coming | coming |

Every notebook has an **Open in Colab** badge at the top. Slides render on GitHub as Markdown; PDF, HTML and a slides-plus-notes handout can be built locally (see [SETUP.md](SETUP.md)).

## Supporting material

- [MATH_PRIMER.md](MATH_PRIMER.md) — the little linear algebra and probability the tutorial uses, one screen per idea
- [GLOSSARY.md](GLOSSARY.md) — every technical term, with the unit where it first appears
- [CHECKLIST.md](CHECKLIST.md) — questions to answer before writing any conclusion
- [FIGURES.md](FIGURES.md) — source of every figure that was not made by this repository's code

## Running it

```bash
git clone https://github.com/rong4ivy/Mechanistic_Interpretability_Tutorial
cd Mechanistic_Interpretability_Tutorial
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,tl,nnsight]"
jupyter lab notebooks/01_transformer/core.ipynb
```

Details, Colab, and building the slides: [SETUP.md](SETUP.md).

The small package `mi_tutorial/` holds the helper functions the notebooks share (loading a model, recording activations, pooling words, the logit lens, …). Each function is short, documented and tested (`pytest`).

## Other resources on mechanistic interpretability

This tutorial is one entry point among many. These are excellent places to continue:

**Courses and tutorials**
- [ARENA](https://github.com/callummcdougall/ARENA_3.0) — in-depth coding exercises; chapter 1 covers transformer interpretability, circuits (including the full IOI replication) and sparse autoencoders
- [Learn Mechanistic Interpretability](https://learnmechinterp.com/) — a structured curriculum of short articles on the field's main ideas
- [Causal Foundations for Interpretability](https://causality4mechinterp.github.io/) — the EMNLP 2026 tutorial on the causal framing of interpretability claims
- Neel Nanda, [Getting started in mechanistic interpretability](https://www.neelnanda.io/mechanistic-interpretability/getting-started) and his [glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary)

**Research**
- [Transformer Circuits Thread](https://transformer-circuits.pub/) — Anthropic's interpretability research, starting with [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/) (Distill, 2020) — the essay that set out the circuits programme
- Sharkey et al. (2025), [Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496) — a survey of what is not yet solved
- Bereska & Gavves (2024), [Mechanistic Interpretability for AI Safety — A Review](https://arxiv.org/abs/2404.14082)
- [AI Alignment Forum: interpretability](https://www.alignmentforum.org/tag/interpretability-ml-and-ai) — ongoing discussion and new results

**Tools**
- [TransformerLens](https://transformerlensorg.github.io/TransformerLens/) — hooks into every activation of many open models
- [nnsight](https://nnsight.net/) and [NDIF](https://ndif.us/) — interventions on any PyTorch model, including remote access to very large models
- [SAELens](https://github.com/jbloomAus/SAELens) — training and analysing sparse autoencoders
- [Neuronpedia](https://www.neuronpedia.org/) — an interactive browser of features found in open models

## Licences

Code is released under the [MIT licence](LICENSE). Slides, notes and written documentation are released under [CC BY 4.0](LICENSE-CONTENT). Figures reproduced from published papers keep their original copyright; each is cited on its slide and listed in [FIGURES.md](FIGURES.md).

## Acknowledgements

The tutorial draws on [Learn Mechanistic Interpretability](https://learnmechinterp.com/), the [ARENA](https://github.com/callummcdougall/ARENA_3.0) interpretability exercises, the EMNLP 2026 tutorial [Causal Foundations for Interpretability](https://causality4mechinterp.github.io/), [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), [nnsight](https://nnsight.net/) and [Neuronpedia](https://www.neuronpedia.org/).
