---
marp: true
theme: mi-tutorial
paginate: true
size: 16:9
html: true
math: katex
title: "00 · Introduction — Looking Inside a Language Model"
description: What mechanistic interpretability is, the look / read / change frame, and how this tutorial is organised
header: Introduction
---

<!-- _class: title -->

# Looking Inside a Language Model

## A hands-on tutorial in mechanistic interpretability

Deck 00 · Introduction
<br>
github.com/rong4ivy/Mechanistic_Interpretability_Tutorial

<!--
This tutorial is about opening a language model and studying what happens inside it while it reads a sentence.

Most work on language models treats them from the outside. We give the model a sentence, it gives us a continuation or a probability, and we study that output: does it prefer the grammatical sentence of a minimal pair, does it answer the question correctly. That kind of testing is useful, but it cannot tell us how the model arrives at its answer.

A language model is, at bottom, a very long calculation. While it reads a sentence it computes millions of intermediate numbers, and none of them is hidden: we can record every one. This tutorial teaches three things you can do with those numbers. You can look at them, you can read information out of them, and you can change them while the model is running and watch what happens to its output.

Each deck comes with notebooks. The decks explain the ideas; the notebooks run every method on GPT-2, a small open model that runs on an ordinary laptop. You can read the decks on their own, but the methods only really make sense once you have run them yourself.
-->

---

<!-- _class: compact -->

# What is mechanistic interpretability?

<div class="box">

**Mechanistic interpretability** explains **how** a neural network produces its output, by studying the computations **inside** it.

</div>

**What it studies**

- **Activations:** the numbers the model computes for one input, e.g. 768 numbers per token per layer in GPT-2 small
- **Components:** the parts that compute them: layers, attention heads, MLP neurons
- **Features and circuits:** meaningful patterns in the activations, and the paths that connect them

**Behavioural testing** scores the **output**; mechanistic interpretability looks at what happens **between** input and output.

<!--
Mechanistic interpretability tries to explain how a neural network produces its output, by studying the computations inside it. The key word is "how". Behavioural testing tells us what a model does; mechanistic interpretability asks how it does it.

It studies three kinds of objects.

The first is activations. When a model reads a sentence, it turns every token into a list of numbers, and then transforms those lists again and again, layer after layer. In GPT-2 small, every token at every layer is represented by 768 numbers. These numbers are called activations because they are the activity of the network for this particular input, a little like the activity of neurons in a brain. Most of this tutorial is about activations.

The second is components: the parts of the network that compute those numbers. The model is built from layers, and each layer contains two kinds of parts. Attention heads move information between tokens, and an MLP, a small network with many units called neurons, transforms the information at each token. We can ask what one particular head or neuron does.

The third is features and circuits. A feature is a meaningful pattern in the activations, for example a pattern that is strong whenever the text is about something frightening. A circuit is a chain of components that connects features to an output, like a small algorithm inside the model.
-->

---

<!-- _class: compact -->

# An analogy: the neuroscience of a language model

| A neuroscientist can … | In a language model, we can … | Method (deck) |
|---|---|---|
| record neurons | look at every **activation** | logit lens (03) |
| decode a stimulus from brain activity | **read** a property from activations | probes, PCA, RSA (04) |
| stimulate a brain area | **add** a direction while the model runs | steering (05) |
| lesion a region, or swap a signal | **remove** or **copy** an activation | ablation, patching (05) |

- **Easier than neuroscience:** every number is visible, exactly, with no noise; the same input can be rerun as often as we like
- **Harder than it sounds:** millions of numbers, and **none of them comes with a label**

<!--
If this sounds abstract, an analogy helps: mechanistic interpretability is like neuroscience, but on a language model instead of a brain.

Read the table row by row. A neuroscientist records neurons, for example with electrodes; we can record every activation in the model, and the first method we use for looking at them is the logit lens. A neuroscientist decodes what a person is seeing from their brain activity; we can read properties such as "positive or negative" from the activations, with probes, PCA and RSA. A neuroscientist stimulates a brain area to see what changes in behaviour; we can add a direction to the activations while the model runs, which is called steering. And a neuroscientist studies lesions, or swaps signals between conditions; we can switch off parts of the model, which is ablation, or copy activations from one input into another, which is patching.

In some ways this is much easier than neuroscience. Every number is visible, exactly, with no measurement noise, and we can run the same input again and again, changing one thing at a time. In other ways it is hard: there are millions of numbers, and none of them comes with a label saying "this one means fear". Finding out what they mean is the whole game, and it is easy to fool yourself along the way.
-->

---

# Three questions: look, read, change

1. **Look:** what happens inside the model, layer by layer?
2. **Read:** what information do the activations contain?
3. **Change:** does the model actually **use** that information?

<div class="red">

Reading shows that information **is there**. Only changing the activations shows that the model **uses** it.

</div>

<!--
Everything in this tutorial is organised around three questions.

Look: what happens inside the model, layer by layer? We follow one sentence through the model and watch how the prediction forms. The methods here are simple and visual, and they give us a first picture of where things happen.

Read: what information do the activations contain? Can we tell from the numbers whether a sentence is about something good or bad, or whether the subject of a sentence is singular or plural? The methods are probes, PCA and RSA, and they are the methods you will meet most often in papers.

Change: does the model actually use that information? Here we edit the activations while the model runs and watch whether its behaviour changes. The methods are steering, patching and ablation.

The red box is the most important idea of the whole tutorial. Finding that information can be read from the activations does not show that the model uses it. The information might be there as a side effect, never consulted when the model chooses its next word. Only an intervention, changing the activations and observing the output, can show use. We come back to this distinction in every deck.
-->

---

<!-- _class: compact -->

# Two running examples

<div class="cols">
<div class="box">

**Valence: good or bad news?**

*We won the final. Now I feel* → **happy** or **sad**?
*We lost the final. Now I feel* → **happy** or **sad**?

Is "good vs bad" written in the activations, and does the model use it to choose *happy*?

</div>
<div class="contrast">

**Agreement: singular or plural?**

*The key to the cabinets* → **is** or **are**?
*The keys to the cabinet* → **is** or **are**?

Is the **subject's** number written in the activations, separately from the nearby noun's?

</div>
</div>

Both have **one number to measure** the behaviour: a score for *happy* over *sad*, or *are* over *is*.

<!--
Two examples run through the whole tutorial, so that each new method can be compared with the ones before.

The first is valence: whether an event is good or bad news. Every sentence ends with "Now I feel", and we ask the model whether "happy" or "sad" is the more likely next word. If the model has understood that winning a final is good news, it should prefer "happy" after the first sentence and "sad" after the second. Then we ask: is "good versus bad" written somewhere in the activations, and does the model use it to choose its answer?

The second is subject–verb agreement, a classic case in linguistics. In "The key to the cabinets", the subject "key" is singular but the noun right before the verb, "cabinets", is plural. The model should still prefer "is". Humans sometimes get this wrong, which is called agreement attraction. We ask whether the model keeps the subject's number separately from the nearby noun's number, and whether it uses it.

Both examples have one big advantage: a single number measures the behaviour. For valence, it is how much more the model prefers "happy" than "sad"; for agreement, how much more it prefers "are" than "is". Every method can then be judged by what it does to that number.
-->

---

<!-- _class: compact -->

# How this tutorial is organised

| # | Deck and notebooks | Question |
|---|---|---|
| 00 | Introduction | What is this, and how to use it |
| 01 | The Transformer | How does a model turn tokens into a next-token probability? |
| 02 | Getting at activations | What is an activation, and how do we record it? |
| 03 | Look | What does each layer "think"? |
| 04 | Read | What information is in the activations? |
| 05 | Change | Does the model use it? |
| 06 | Frontier | Features, superposition, sparse autoencoders |
| 07 | Capstone | One question from start to finish, then your own project |

Each unit: **deck** (ideas) → **core** notebook (laptop) → **exercises** → **extended** notebook (larger model, free GPU)

<!--
The tutorial has eight units. Each one is a slide deck with written notes, like this one, and a set of notebooks.

The first two units are foundations. Unit 01 explains how a Transformer works, the architecture behind all current language models. Unit 02 explains what exactly an activation is and how to record it, including several decisions that look technical but can change a result: which layer, which token, how to turn a word of several tokens into one vector.

Units 03 to 05 are the three questions: look, read, change. Unit 06 covers the frontier, ideas the field is still working out, such as superposition and sparse autoencoders. Unit 07 puts everything together on one question, from the first behavioural measurement to the final intervention, and then suggests a project you can run yourself.

Each unit follows the same pattern. The deck gives the ideas without code. The core notebook runs every method on GPT-2 small on an ordinary laptop, with plain PyTorch so that nothing is hidden. The exercises ask you to apply the method to your own words or sentences, with solutions in a separate notebook. From unit 03 on, an extended notebook repeats a classic published result on a larger model, using free GPU time on Google Colab and the standard research libraries.
-->

---

<!-- _class: compact -->

# What you need

- **Python:** you can run a notebook and read short functions
- **A little linear algebra:** vectors, dot product, cosine similarity, matrix product → `MATH_PRIMER.md`
- **A laptop** for the core notebooks; a free **Google Colab** account for the extended ones
- **Words** you meet for the first time → `GLOSSARY.md`

Not needed: training neural networks, a GPU of your own, prior knowledge of Transformers

<div class="pointer">→ Setup: <code>SETUP.md</code> · Notebooks start with unit 01</div>

<!--
The tutorial assumes very little.

You should be able to run a Jupyter notebook and read short Python functions. You do not need to write large programs: the exercises ask for a few lines at a time, and every helper function you need is in the small package that comes with the repository.

You need a little linear algebra: what a vector is, what a dot product and cosine similarity measure, and what multiplying a vector by a matrix does. If any of these is rusty, the file MATH_PRIMER.md explains each one on a single screen, with a tiny worked example and a pointer to the notebook cell where it is used.

The core notebooks run on an ordinary laptop in a few minutes each, after GPT-2 has been downloaded once. The extended notebooks use larger models and run on the free GPU of Google Colab.

You do not need to know how to train a neural network, and you do not need to know anything about Transformers: unit 01 builds that up from the start. Whenever a term is new, the file GLOSSARY.md gives a short definition and says where the term first appears.
-->

---

<!-- _class: compact -->

# How to read a result

Every notebook ends with the same table:

| Claim | Evidence | Kind of evidence |
|---|---|---|
| "Positive and negative events are separated along one direction at layer 6" | mass-mean probe, held-out pairs | <span class="rung">association</span> |
| "Adding that direction makes *happy* more likely" | steering, random-direction control | <span class="rung">intervention</span> |

- **Association:** the information is there; **intervention:** changing it changes the output; **counterfactual:** what this input would have done had one thing been different
- Before writing any conclusion, go through `CHECKLIST.md`

<!--
Interpretability results are easy to over-read, so every notebook ends with the same kind of table: the claim, written as a careful sentence; the evidence behind it; and what kind of evidence it is.

The last column uses three kinds of evidence, which come from the study of causality. Association means that some information can be found in the activations: a probe can read it, or two things go together. Intervention means that changing the activations changes the output: we pushed along a direction and the model's preference moved. Counterfactual is the strongest: what this particular input would have produced had one specific thing been different, which is what patching between two nearly identical sentences tries to answer.

The two example rows show the difference. That positive and negative events are separated along one direction is an association: it tells us the information is present. That adding the direction makes "happy" more likely is an intervention: it tells us the model's output depends on it, at least when we push.

The file CHECKLIST.md turns this into a list of questions to answer before you write a conclusion: what exactly is claimed, what the control conditions were, which layer was chosen and when, and how far the result generalises. Using it every time is the simplest way to avoid the most common mistakes in this field.
-->
