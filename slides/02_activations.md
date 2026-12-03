---
marp: true
theme: mi-tutorial
paginate: true
size: 16:9
html: true
math: katex
title: "02 · Getting at activations"
description: What an activation is, where and how to record it, and the decisions that turn a word into a vector
header: Getting at activations
---

<!-- _class: title -->

# Getting at activations

## What to record, where, and how

Deck 02 · Looking Inside a Language Model
<br>
Notebook: `notebooks/02_activations/`

<!--
Every method in the following decks starts the same way: run the model on some text and record some of the numbers it computes on the way. This deck is about that first step.

It sounds like a technicality, and in code it is often only a few lines. But several decisions hide in those lines: which numbers to record, at which layer, for which token, how to turn a word that is split into several tokens into one vector, which sentence to put the word into, and whether to subtract an average before comparing vectors. Each of these decisions can change the result of a study, and many papers do not report them.

The deck first defines what an activation is and where in a Transformer block it can be recorded. It then goes through the decisions one by one, with an example for each, and ends with the libraries that make recording easier and a list of what a methods section should state.

The notebook for this deck records activations in two ways, with Hugging Face's built-in option and with hooks, checks that both give the same numbers, and reproduces every example on these slides.
-->

---

<!-- _class: compact -->

# Weights, activations, behaviour: three different things

| | What it is | Changes with the input? | Example in GPT-2 small |
|---|---|---|---|
| **Weights** (parameters) | numbers learned in training | no, fixed after training | 124,439,808 numbers |
| **Activations** | numbers computed **for one input** | yes | 13 × 768 per token in the residual stream |
| **Behaviour** | the output: logits, probabilities, text | yes | logit difference *are* − *is* = 3.36 |

- Interpretability **records** activations, **relates** them to behaviour, and sometimes **edits** them
- The weights stay untouched: an edit lasts for **one** forward pass

<!--
Three words are easy to confuse, so it is worth fixing them before anything else.

Weights, also called parameters, are the numbers the model learned during training: the embedding tables, the attention matrices, the MLP matrices. After training they are fixed. GPT-2 small has about 124 million of them, and they are the same whatever text you give the model.

Activations are the numbers the model computes for one particular input as it runs. They change with every input. In the residual stream alone, GPT-2 small produces 13 vectors of 768 numbers for each token: one after the embedding and one after each of the twelve blocks. There are many more activations inside each block.

Behaviour is what comes out at the end: the logits, the probabilities, or the generated text. In this tutorial behaviour is usually summarised by a single number, such as the logit difference between "are" and "is".

Interpretability methods record activations, relate them to behaviour, and in decks 05 and 06 edit them. When we edit, we change activations during one forward pass; the weights are not touched, so the model is back to normal for the next input. This is an important difference from fine-tuning, which changes the weights permanently.
-->

---

<!-- _class: compact -->

# Where we can record: four places in every block

<div class="cols" style="grid-template-columns:1.9fr 1fr; font-size:0.9em">
<div>

<img class="fig" src="figures/fig02_hook_points.png" style="width:100%">

</div>
<div>

1. **Residual stream** after each block: the default for probes, steering, logit lens
2. **Attention pattern**: where each head looks (deck 01: not an explanation)
3. **Attention output**: what attention adds to the stream
4. **MLP output**: what the MLP adds to the stream

Also possible: single heads, MLP neurons (3,072 per layer), queries / keys / values

</div>
</div>

<!--
Inside each block there are several places where numbers can be recorded. The figure shows the four that are used most.

Point 1 is the residual stream after the block: the running vector that the whole model reads from and writes to. This is the default for most methods in this tutorial: the logit lens, probes, steering and most patching experiments work here. It is also what Hugging Face returns when you ask for "hidden states".

Point 2 is the attention pattern: for every head, a table of how much each position attends to each earlier position. Deck 01 showed why these patterns are a source of hypotheses, not explanations.

Points 3 and 4 are the outputs of the attention layer and of the MLP: the two corrections that the block adds to the residual stream. Recording them separately lets us ask which part of a block wrote some information. By construction, the residual stream after the block equals the residual stream before it plus these two outputs; the notebook checks this equation with real numbers.

Finer places exist too: the output of a single attention head, the 3,072 neurons inside each MLP, or the queries, keys and values. Deck 03 uses single heads for direct logit attribution.
-->

---

<!-- _class: compact -->

# Shapes: texts × positions × numbers

| Object | Shape for one sentence of 5 tokens | Note |
|---|---|---|
| hidden states | 13 × (1, 5, 768) | index 0 = embeddings, index ℓ = after the first ℓ blocks |
| one layer, one token | 768 | the vector most methods use |
| attention pattern, one layer | (1, 12, 5, 5) | heads × query position × key position |
| MLP neurons, one layer | (1, 5, 3,072) | inside the MLP, before it projects back |
| logits | (1, 5, 50,257) | a score for every token, at **every** position |

<div class="red">In Hugging Face GPT-2 the <strong>last</strong> hidden state already has the final LayerNorm applied; the other twelve do not.</div>

<!--
Most mistakes with activations are shape mistakes, so it helps to know the shapes by heart.

Hidden states come as thirteen tensors, one per position in the residual stream: index 0 is the embedding, and index l is the stream after the first l blocks. In code the blocks are numbered from 0, so index l is the output of block h[l−1]; "layer l" in this tutorial always means index l. Each has the shape batch by positions by 768. For one sentence of five tokens, that is one by five by 768. Most methods then pick one layer and one token, which leaves a single vector of 768 numbers.

The attention pattern of one layer has one table per head: twelve heads, each with five query positions and five key positions. The MLP neurons are the 3,072 numbers inside each MLP. The logits have a score for every vocabulary token at every position, not only the last one, because the model predicts the next token at each position at the same time.

The red box is a trap that catches many people, including published code. In Hugging Face's GPT-2, the last of the thirteen hidden states is returned after the final LayerNorm, while the other twelve are returned before it. So the last state is not directly comparable to the others, and a method that applies the final LayerNorm itself, such as the logit lens, must not apply it to the last state a second time. The notebook demonstrates both facts.
-->

---

<!-- _class: compact -->

# Two ways to record

<div class="cols">
<div class="box">

**Ask for all hidden states**

- one option when running the model
- returns all 13 residual-stream states
- simple, but only the residual stream

</div>
<div class="contrast">

**Attach a hook**

- a small function called when a chosen module finishes
- can record (or change) **any** module's output
- must be **removed** afterwards, or it keeps running

</div>
</div>

- Libraries (last slides) are convenient wrappers around hooks
- Same numbers either way: a good first check of your own code

<div class="pointer">→ Notebook 02, sections 1–2</div>

<!--
There are two basic ways to get activations out of a model.

The first is to ask for them. Hugging Face models take an option that makes them return all hidden states along with the output. It is the simplest way, and it is all you need for the residual stream. It does not give you the attention output, the MLP output or the neurons.

The second is a hook. In PyTorch, a hook is a small function that you attach to one part of the model, for example the MLP of block 6. Every time that part finishes its computation, PyTorch calls your function with its input and output. Your function can store the output, which is recording, or return a modified output, which is how steering and patching work in deck 05.

Hooks have one danger: they stay attached until you remove them. A forgotten hook keeps recording or, worse, keeps changing activations in every later run, and nothing warns you. The helper used in the notebooks attaches hooks only inside a "with" block and always removes them at the end, even when an error happens.

Both ways give exactly the same numbers for the residual stream, which makes a good first check of any new code. The libraries on the last slides are convenient wrappers around hooks.
-->

---

<!-- _class: compact -->

# Which position?

| Choice | Answers | Typical use |
|---|---|---|
| **last token** | what the model has gathered for its **next** prediction | valence (*Now I feel* ___), agreement (verb position) |
| **the word's own tokens** | how the model represents **this word** in context | word meaning, lexical semantics |
| **mean over the sentence** | a rough summary of the whole input | sentence classification |

- The causal mask: a token's vector depends **only on tokens before it**
- Padding in batches: take each text's last **real** token, not the last slot

<!--
After choosing where in the block to record, we must choose which token's vector to use. A sentence of ten tokens gives ten vectors per layer, and they carry different information.

The last token is the place where the model prepares its next prediction. Because of the causal mask, it is also the only position that has seen the whole input. That makes it the natural choice when the question is about what the model is about to say: in the valence example, the vector at "feel" in "Now I feel"; in the agreement example, the position right before the verb.

The word's own tokens are the choice when the question is about how a word is represented in context, for example whether "bank" in "river bank" is closer to "shore" than "bank" in "bank account". Note that, again because of the causal mask, the vector of a word only reflects the context to its left.

The mean over all tokens of a sentence gives a rough summary and is common in sentence classification, but it mixes the vectors of very different words.

A practical trap: when sentences of different lengths are run together in a batch, the shorter ones are padded with filler tokens. The last slot is then a filler, not the sentence's last real token. The helper in the notebooks uses the attention mask to find each sentence's true last token; the notebook checks that batched and single runs give the same vectors, up to tiny floating-point differences (about one in ten thousand).
-->

---

<!-- _class: compact -->

# Words split into several tokens: mean or last?

<div class="cols">
<div>

*Eiffel* → <span class="tok a">␣E</span><span class="tok b">iff</span><span class="tok c">el</span> in GPT-2

| Pooling | What the vector reflects |
|---|---|
| **mean** of the word's tokens | all its pieces, equally |
| **last** token | the piece that has seen the whole word |

</div>
<div class="contrast">

**A measurement artefact**

Chinese kinship terms 祖母 · 外祖母 · 伯母 · 舅母 all **end in 母** ("mother")

Last-token vectors look alike for a **measurement** reason, not because the model treats the relatives as similar

</div>
</div>

<div class="red">Report the pooling, and check whether the result survives the other choice.</div>

<!--
Many words are split into several tokens. GPT-2 cuts "Eiffel" into three pieces: E with a leading space, iff, and el. "The vector of Eiffel" is therefore not defined until we decide how to combine three vectors into one.

The two common choices are the mean of all the word's token vectors and the vector of its last token. The mean treats all pieces equally. The last token is the only piece that has seen the whole word, because of the causal mask, so some researchers prefer it as "the word's representation in context".

The box on the right shows how the last-token choice can create a pattern that has nothing to do with meaning. The Chinese kinship terms for paternal grandmother, maternal grandmother, the wife of father's elder brother and the wife of mother's brother all end in the same character, 母, "mother". If each word is represented by its last token, all four vectors partly reflect the same character, and they look similar to each other for a measurement reason. A study of kinship structure would then find "similarity" that the pooling choice put there.

The rule that follows is simple: report which pooling you used, and check whether the result survives the other choice. If it does not, that is a finding about the measurement, not about the model.
-->

---

<!-- _class: compact -->

# Carrier sentences: the frame must fit every word

- Isolated words are unusual inputs: put each word into **frames**, e.g. *This is my* ___ *.*, and average over several frames
- A frame can **leak** a feature into every vector

<div class="cols">
<div class="box">

**Leak by agreement**

Hindi *merā* / *merī* "my" agrees in gender with the noun: the frame **tells** the model the gender

</div>
<div class="contrast">

**Leak by fit**

*I drank the* ___ fits *water* but not *idea*: vectors differ because the **sentence** is odd, not the word

</div>
</div>

<div class="red">If you find a feature in the vectors, first check that the frames did not put it there.</div>

<div class="pointer">→ Notebook 02, section 4 · Exercise (c): frames for a gender-marked language</div>

<!--
Language models are trained on running text, so a word on its own is an unusual input and its vector can be odd. The usual remedy is to put each word into carrier sentences, or frames, such as "This is my blank", and to average the word's vector over several frames.

Frames solve one problem and can create another: they can leak information into every vector.

The first kind of leak is through agreement. In Hindi, the word for "my" agrees in gender with the noun that follows: merā before a masculine noun, merī before a feminine one. A frame with the correct form of "my" tells the model the gender of the noun before the noun even appears. If a probe later finds grammatical gender in the vectors, it may simply be reading the frame.

The second kind of leak is through fit. "I drank the water" is a normal sentence; "I drank the idea" is not. If one set of words fits the frame and another does not, their vectors can differ because the sentences are odd, not because the words differ in the way we care about.

So the frames must fit every word equally well, and they must not contain any word that already signals the feature under study. The notebook's exercise asks you to design such frames for a gender-marked language.
-->

---

<!-- _class: compact -->

# Which layer?

| Layer | What it tends to contain |
|---|---|
| **0** (embeddings) | the token itself and its position; no context at all |
| **middle** | context integrated; often the best place to **read** information |
| **last** | busy predicting the **next** token: features of the current word fade |

- Results often **change a lot** across layers: the same words can look structured at one layer and not at another
- Choose the layer **before** looking at the results, or report **all** layers
- Picking the best of 13 layers after the fact is a **multiple-comparison** problem

<!--
The residual stream has thirteen states per token, and they are not equally useful for every question.

Layer 0, the embedding, contains only the token and its position. It has no context at all, so it is essentially a static word vector.

The middle layers have integrated information from the context and have not yet committed to the next prediction. Across many studies, they are often where information about a word or a sentence can be read most easily. The last layers are increasingly busy with predicting the next token, so properties of the current word can fade there, even when the model clearly used them earlier.

As a consequence, results can change a lot across layers. The same set of words can look neatly structured at a middle layer and unstructured at the last one, so a conclusion drawn from one layer may not hold for the model as a whole.

There are two honest ways to deal with this. Either choose the layer before looking at the results, for example by a rule fixed in advance or on separate data, or report the results for all layers, for example as a curve. What is not honest is to try all thirteen layers and report only the best one: with thirteen tries, one of them will look good by chance. That is the multiple-comparison problem, and the notebooks show layer curves for this reason.
-->

---

<!-- _class: compact -->

# All vectors look alike: subtract the mean

Cosine similarity with *happy* · GPT-2 small, layer 6, last token of *I feel* ___

| | *glad* | *cheerful* | *sad* | *miserable* | *angry* | *table* | *window* |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw vectors | .91 | .89 | .87 | .88 | .86 | .59 | .60 |
| after subtracting the mean | **.44** | .11 | .04 | .03 | −.01 | **−.49** | −.48 |

- Raw vectors share a large **common part**: everything looks similar
- Like comparing heights on a hillside: first **subtract the hill**
- Even after centring, *happy* is close to *sad*: both are **feelings** in the same contexts

<div class="cite"><p>Computed in notebook 02 (GPT-2 small). On the shared direction: Ethayarajh, K. (2019). How Contextual are Contextualized Word Representations? <em>EMNLP-IJCNLP 2019</em>, 55–65.</p></div>

<!--
Before comparing vectors, there is a practical point that confuses many beginners: why do papers so often subtract the mean?

The tool here is cosine similarity, which measures whether two vectors point in the same direction, ignoring their length: 1 means the same direction, 0 unrelated, minus 1 opposite.

The table puts eight words into the same frame, "I feel happy", "I feel glad", "I feel table", and so on, and compares GPT-2's vector of the last token at layer 6. In the raw row, happy and glad have a cosine of .91, happy and sad .87, and even happy and table .59. Everything looks similar. That is because the vectors of a language model share a large common part: they all point roughly in the same direction. Ethayarajh showed this in 2019 for GPT-2 and other models; it is often called anisotropy.

An analogy: to compare the heights of people standing at different places on a hillside, you first subtract the hill. Subtracting the mean vector of the set removes the common part, and what remains are the differences between the words. After centring, glad is clearly closest to happy, and table and window are far away.

Notice, though, that sad is still not far from happy, about as close as cheerful. Happy and sad are both feeling words used in the same contexts, so overall similarity says "same kind of word", not "same meaning". Separating happy from sad needs a specific direction, which is the subject of deck 04.
-->

---

<!-- _class: compact -->

# Storing activations for a dataset

$$\text{bytes} = \text{texts} \times \text{layers} \times \text{width} \times \text{bytes per number}$$

| Recording | Size (32-bit) | Size (16-bit) |
|---|---:|---:|
| 1,000 sentences × 13 layers × 768, **last token only** | 40 MB | 20 MB |
| same, **every token** (20 tokens each) | 0.8 GB | 0.4 GB |
| Llama 3.1 8B: 1,000 × 33 layers × 4,096, last token | 0.54 GB | 0.27 GB |

- Record once, save to disk, analyse many times
- Store only what the question needs: positions and layers

<!--
For a single sentence, activations take almost no memory. For a dataset, they add up quickly, and it is worth estimating the size before starting a run.

The formula is simple: the number of texts, times the number of layers, times the width of the vectors, times the bytes per number, which is four for standard 32-bit numbers and two for 16-bit numbers.

The table gives three examples. A thousand sentences, all thirteen layers of GPT-2 small, last token only, take about 40 megabytes: nothing. The same thousand sentences with every token recorded, at twenty tokens per sentence, take twenty times as much, close to a gigabyte. A larger model multiplies this again: Llama 3.1 8B has 33 residual-stream states per token and 4,096 numbers per state, so even last-token vectors for a thousand sentences take half a gigabyte.

Two habits follow. Record the activations once, save them to disk, and run all analyses on the saved file; running the model again for every analysis wastes time and risks small differences between runs. And store only what the question needs: if the question is about the last token, there is no reason to keep the others. Half-precision, 16-bit storage halves the size and is precise enough for most analyses. The notebook computes these sizes and saves and reloads a small dataset.
-->

---

<!-- _class: compact -->

# Libraries: the same recording, less code

| Library | What it does | Best for |
|---|---|---|
| **transformers** + PyTorch hooks | any model; you write the hook yourself | learning, small experiments (this tutorial's core notebooks) |
| **TransformerLens** | a **named hook** at every point; cache all activations in one call | logit lens, attribution, patching, circuits |
| **nnsight** (+ NDIF) | read and edit activations of any PyTorch model inside a `trace` block; **remote** runs of large open models | probing, steering, patching at scale |
| **pyvene** | interventions written as **configurations** | systematic steering and patching experiments |

<div class="box">Start with plain hooks to see what happens; switch to a library once you know what it does for you.</div>

<div class="cite"><p>TransformerLens: Nanda, N., &amp; Bloom, J. (2022), github.com/TransformerLensOrg/TransformerLens · nnsight: Fiotto-Kaufman, J., et al. (2025). NNsight and NDIF. <em>ICLR 2025</em> · pyvene: Wu, Z., et al. (2024). pyvene: A Library for Understanding and Improving PyTorch Models via Interventions. <em>NAACL 2024 Demos</em></p></div>

<div class="pointer">→ Notebook 02, section 7: the same vectors from TransformerLens and nnsight</div>

<!--
Hooks are all one really needs, but several open libraries make recording and editing activations much more convenient.

TransformerLens, started by Neel Nanda, gives every internal point of a model a name, such as the residual stream before block 6 or the pattern of head 9 in block 9, and can store all of them in one call. It is the standard tool for the logit lens, attribution and patching on smaller models, and many tutorials use it. Its current version wraps Hugging Face models directly; older versions also rearranged the weights slightly, so numbers from old and new code can differ a little, which the notebook explains.

nnsight wraps any PyTorch or Hugging Face model. You write ordinary-looking code inside a "trace" block, and nnsight records or edits the activations you name. Through a service called NDIF it can run large open models remotely, without a GPU of your own.

pyvene, from Stanford, describes interventions such as steering and patching as configurations, which makes large systematic experiments easier to set up and to report.

The core notebooks of this tutorial use plain hooks, because then nothing is hidden. Section 7 of notebook 02 records the same vectors with TransformerLens and nnsight and checks that they agree with the plain version; the extended notebooks from deck 03 on use these libraries.
-->

---

# What to report in a methods section

| Decision | Example |
|---|---|
| model and version | GPT-2 small (124M), Hugging Face `gpt2` |
| where in the block | residual stream after the first ℓ blocks |
| which layer(s), chosen how | all 13, reported as a curve |
| which position | last token of *Now I feel* |
| multi-token words | mean of the word's tokens; checked with last token |
| frames | 5 frames, listed in the appendix; averaged |
| centring | mean of the training set subtracted |

<div class="pointer">→ Notebook 02: <code>core.ipynb</code> runs every step; <code>exercises.ipynb</code> varies layer, pooling and frames · Checklist: <code>CHECKLIST.md</code></div>

<!--
This deck has introduced a series of decisions that sit between "run the model" and "here is a vector". The table turns them into a list of what a methods section should state, with an example answer for each.

Name the model exactly, including its size and the version or source of the weights. Say where in the block the activations were recorded; most often this is the residual stream after a given block. Say which layer or layers were used and how the choice was made; reporting all layers as a curve is the safest option. Say which token's vector was used. For words of several tokens, say how they were pooled, and ideally show that the result holds with the other choice. List the carrier frames and say how many were averaged. And say whether a mean was subtracted, and which mean: the mean of all data, or only of the training data.

None of these decisions is exotic, and each one has changed the conclusions of published studies. A reader who knows all of them can judge and reproduce your result; a reader who does not has to trust you.

The core notebook for this deck runs every step described here. The exercises ask you to vary the layer, the pooling and the frames for a word list of your own and see how much the results move.
-->
