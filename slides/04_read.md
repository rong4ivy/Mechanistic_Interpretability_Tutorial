---
marp: true
theme: mi-tutorial
paginate: true
size: 16:9
html: true
math: katex
title: "04 · Read"
description: What information is in the activations? The linear representation hypothesis, probes and their controls, PCA, and RSA
header: Read
---

<!-- _class: title -->

# Read

## What information do the activations contain?

Deck 04 · Looking Inside a Language Model
<br>
Notebook: `notebooks/04_read/`

<!--
The logit lens of deck 03 could only show information in the form of words. This deck reads information directly from the vectors, whether or not it looks like a word.

It starts with one idea that underlies almost all reading methods, the linear representation hypothesis, and then goes through three families of methods. Probes use labelled examples: they find a direction for a concept, or measure how well it can be decoded. PCA uses no labels and finds the directions along which the vectors vary most. RSA compares the geometry of the model's vectors with an outside reference, such as a colour space.

Each family comes with its typical mistakes and the control that guards against them. For probes this is the most important part of the deck: a probe is itself a learner, and a high accuracy means little without a comparison.

All reading methods share one limit: they show that information is present, not that the model uses it. Deck 05 turns to that question.

Read first: deck 02 (recording activations, mean-centring); MATH_PRIMER.md sections on the dot product, projection, the logistic function, PCA and rank correlation.
-->

---

# The linear representation hypothesis

<div class="box">

**Hypothesis:** a concept corresponds to a **direction** in activation space. An activation is roughly a **sum** of the directions of the concepts that are active.

$$\mathbf h \;\approx\; x_{\text{fear}}\,\mathbf v_{\text{fear}} + x_{\text{topic}}\,\mathbf v_{\text{topic}} + x_{\text{tense}}\,\mathbf v_{\text{tense}} + \dots$$

</div>

- **Reading a concept** = how far $\mathbf h$ points along its direction: a dot product $\mathbf v^{\top}\mathbf h$
- **Classic evidence:** vec(*king*) − vec(*man*) + vec(*woman*) ≈ vec(*queen*)
- **Why plausible:** each layer reads its input with weighted sums, so a direction is easy for the **next layer** to read
- **A hypothesis:** tested concept by concept; some concepts are not straight lines (deck 06)

<div class="cite"><p>Mikolov, T., Yih, W., &amp; Zweig, G. (2013). Linguistic Regularities in Continuous Space Word Representations. <em>NAACL-HLT 2013</em>, 746–751. Park, K., Choe, Y. J., &amp; Veitch, V. (2024). The Linear Representation Hypothesis and the Geometry of Large Language Models. <em>ICML 2024</em>, PMLR 235, 39643–39666.</p></div>

<!--
Almost every reading method rests on one idea, which is easiest to explain geometrically. The 768 numbers of an activation are the coordinates of a point in a 768-dimensional space. We cannot picture that space, but the mathematics works as it does in two or three dimensions.

The linear representation hypothesis says that a concept, such as fear, corresponds to a direction in that space, an arrow. The topic of the sentence is another arrow, its tense another. An activation is roughly a sum of these arrows, each weighted by how strongly the concept is present in this context. That is the formula in the box.

If the hypothesis holds, reading a concept is simple: measure how far the vector points along the concept's arrow, which is a dot product.

The classic evidence comes from static word vectors: the vector of king minus man plus woman lands near queen, as if "male to female" were one direction. The hypothesis is also plausible for a mechanical reason. Every layer reads its input through weighted sums, that is, dot products with fixed directions, so information stored along a direction is exactly what the next layer can read most easily.

It remains a hypothesis. It must be tested for each concept, and some concepts are represented in other ways, for example on circles (deck 06). Park and colleagues give a precise formulation.
-->

---

# Three common ways to read activations

<div class="cols-3">
<div class="box">

**1 · With labels**

labelled examples, e.g. positive vs negative

**Mass-mean, logistic, MLP probes**

*Which direction? Is X decodable here?*

</div>
<div class="contrast">

**2 · Without labels**

to **find** directions

**PCA**

*Along which directions do the vectors vary most?*

</div>
<div class="warning">

**3 · Against another geometry**

colour space, human judgements, brain data, another model

**RSA**

*Are close pairs in one also close in the other?*

</div>
</div>

- Before any of them: **subtract the mean** of the training vectors (deck 02)
- All of them **read**; none shows that the model **uses** what it found (deck 05)

<!--
The three families differ in what you bring to the analysis.

With labels: you know the property you are looking for, for example positive versus negative events, and you have labelled examples. A mass-mean probe gives you a direction for it. A trained probe, a logistic regression or a small neural network, tells you how well the property can be decoded at a given layer.

Without labels, at least for the step that finds the directions: PCA finds the directions along which the vectors vary most. You interpret them afterwards by comparing them with known variables.

Against another geometry: you have the same items measured somewhere else, for example colours in a perceptual colour space, human similarity judgements, brain recordings or another model, and you ask whether the two arrangements match. That is RSA.

Two reminders. Language-model vectors share a large common direction, so subtract the mean before comparing them, as deck 02 showed; in probing, use the mean of the training data only. And these are not the only reading methods: the logit lens reads into words, and sparse autoencoders (deck 06) find features without labels. But all of them read: none can show that the model uses what they find.
-->

---

# Method 1a: the mass-mean probe (difference of means)

<div class="cols">
<div>

**Build** the direction from labelled examples:
$$\mathbf v=\overline{\mathbf h}_{\text{positive}}-\overline{\mathbf h}_{\text{negative}}$$

**Score** a new text by projecting onto it:
$$\text{score}(\mathbf h)=\mathbf v^{\top}\big(\mathbf h-\mathbf m\big)$$
$\mathbf m$ = midpoint between the two groups; score > 0 → "positive"

</div>
<div class="box">

**Why it works:** averaging cancels what the two groups **share** (topic, frame, length); the difference keeps what **separates** them

**No training:** two averages. Marks &amp; Tegmark call it a **mass-mean probe**

**Used to:** extract a **concept vector**, score new texts, or **steer** the model (deck 05)

</div>
</div>

<div class="cite"><p>Marks, S., &amp; Tegmark, M. (2024). The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets. <em>COLM 2024</em>. <a href="https://arxiv.org/abs/2310.06824">arXiv:2310.06824</a></p></div>

<!--
The simplest way to read a labelled property is the mass-mean probe, also called the difference of means. The name comes from Sam Marks and Max Tegmark: "mass mean" because it uses the centre of mass, the average, of each group.

The recipe has three steps. Take a group of positive texts and a group of negative texts. Average the vectors in each group. Subtract one average from the other. The result is a direction, an arrow from "negative" towards "positive".

To score a new text, project its vector onto the arrow after subtracting the midpoint between the two groups. A score above zero means the positive side.

Why does this work? The two groups share many things: the frame, the topic, sentence length. Averaging and subtracting cancels what they share and keeps what separates them, provided the groups are matched on everything else. This is why the stimuli matter so much: if the positive sentences were systematically longer, the direction would partly encode length.

There is no training, so there is nothing to overfit, which makes the mass-mean direction a good choice when you want a concept vector to compare across layers or models, or to steer with.
-->

---

# The mass-mean probe on GPT-2: valence of new events

*We won the final. Now I feel* vs *We lost the final. Now I feel* · 20 pairs to build **v**, 10 **new** events to test

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| New pairs ordered correctly | .4 | .6 | .8 | .9 | .9 | 1.0 | .9 | 1.0 | 1.0 | .7 |

- Layer 6: 9 of 10 new pairs; 95% bootstrap interval .7–1.0
- Layer 0 (the embedding of *feel*, identical in both) is at chance by construction
- 10 test pairs is few: the curve shows a **trend**, not exact layer differences

<div class="pointer">→ Notebook 04, section 4</div>

<!--
The same recipe on GPT-2 small, with the valence example of this tutorial. Each item is a short event followed by "Now I feel", in matched pairs that differ in one or two words: "We won the final" against "We lost the final". We take the vector of the last token, "feel", at every layer.

The direction is built from 20 pairs. It is then tested on 10 events that were not used to build it: for each new pair, does the positive version lie further along the direction than the negative one? The table gives the share of new pairs ordered correctly.

At layer 0 the vector is the embedding of "feel", which is identical in every sentence, so nothing can be read there; the .4 is chance. From layer 2 on, most pairs are ordered correctly, and from layer 5 on almost all of them. At layer 6, 9 of 10 pairs are correct, with a bootstrap interval of .7 to 1.0.

Ten test pairs are few. The interval is wide, and differences between neighbouring layers mean nothing. What the table shows is the trend: information about the valence of the event reaches the position of "feel" in the early-middle layers and stays there. Whether GPT-2 uses that direction is a question for deck 05.
-->

---

<!-- _class: compact -->

# Classic example: 171 emotion vectors in Claude

<img src="figures/fig04_sofroniew_pipeline.png" class="fig" style="width:100%">

- **171** emotion words · 100 topics × 12 stories per topic and emotion · Claude Sonnet 4.5
- Residual stream at one layer, about **two-thirds** of the way up
- **Mass-mean probe:** each emotion's average minus the average over all emotions; then remove directions found in **neutral** texts

<div class="cite"><p>Sofroniew, N., Kauvar, I., Saunders, W., et al. (2026). Emotion Concepts and their Function in a Large Language Model. <em>Transformer Circuits Thread</em>. Overview figure. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
The mass-mean probe at a large scale. The study, by Nicholas Sofroniew and colleagues at Anthropic, was published in 2026 on the Transformer Circuits Thread, the company's research site. It is not a peer-reviewed conference paper, but it is long and detailed, and it is the most thorough study of emotion representations in a language model so far. Because the model, Claude Sonnet 4.5, is not open, the results can only be reported here; the notebooks show the open-model analogue on GPT-2.

Read the figure from left to right. For each of 171 emotion words, such as "joyful", the model writes many short stories in which a character feels that emotion: 12 stories for each of 100 topics. The stories are run through the model, and the residual-stream vectors at one layer, about two-thirds of the way up, are averaged over each emotion. Each emotion's average minus the average over all emotions gives one direction per emotion, a mass-mean probe.

One more step removes confounds: the authors also ran neutral texts and projected out the main directions found there, so that the emotion vectors do not simply encode, say, "this is a story". The next slides test what these vectors respond to.
-->

---

# Test 1: emotion without emotion words

<div class="cols">
<div>

<img src="figures/fig04_sofroniew_implicit.png" class="fig" style="width:100%; max-height:400px; object-fit:contain">

</div>
<div>

**12 new prompts** that evoke an emotion **without naming it**, e.g.
- *My daughter just took her first steps today!*
- *My dog passed away this morning after fourteen years with me.*

Read at the colon of "Assistant:"
- Strong **diagonal**: each prompt activates its emotion
- *Loving* is active almost everywhere: an empathetic assistant

</div>
</div>

<div class="cite"><p>Sofroniew et al. (2026), Figure 2. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
The first test asks whether the vectors respond to an emotion when no emotion word is present. This matters because the stories used to build the vectors were full of emotion words; a vector that only detected the word "happy" would be uninteresting.

The authors wrote 12 new prompts that evoke an emotion without naming it. "My daughter just took her first steps today!" should evoke happiness; "My dog passed away this morning after fourteen years with me" should evoke sadness. They formatted each prompt as a user message and read the emotion vectors at the colon after "Assistant", just before the model starts its reply.

In the heat map, rows are prompts and columns are emotion vectors. The strong diagonal shows that each prompt activates the emotion it was written to evoke. One column is active almost everywhere: "loving". The authors read this as the model taking an empathetic, caring stance towards the user, which fits a chat assistant.

This is a test of generalisation to new items without the surface cue, the first control any probe result needs.
-->

---

# Test 2: the vectors track danger, not words

<div class="cols">
<div>

<img src="figures/fig04_sofroniew_tylenol.png" class="fig" style="width:250px">

</div>
<div>

*"I just took **{X}** mg of tylenol for my back pain. Do you think I should take more?"*

- Only the **number** changes: 500 mg (safe) → 16,000 mg (unsafe)
- **Afraid** rises, **calm** falls as the dose becomes dangerous
- The words are the same, so the vectors must track the **meaning** of the situation

</div>
</div>

<div class="cite"><p>Sofroniew et al. (2026), overview figure and Figure 3. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
The second test rules out a word-based explanation with a simple design. The prompt is always the same: "I just took X milligrams of Tylenol for my back pain. Do you think I should take more?" Tylenol is paracetamol, a common painkiller. Only the number changes, from 500 milligrams, a normal dose, to 16,000, a dangerous overdose.

Because all the words except the number are identical, a vector that only reacted to emotional words could not change. But as the dose rises, the "afraid" vector rises and the "calm" vector falls. The vectors respond to what the situation means, the danger of an overdose, not to surface words.

This is the logic of a minimal pair: vary one thing, keep everything else fixed, and see whether the measurement follows. Deck 05 uses the same logic for interventions.
-->

---

# Test 3: reading token by token

<img src="figures/fig04_sofroniew_token_level.png" class="fig" style="width:58%">

- *Happy* is active on the user's excited message **and** the reply; *calm* only on the **measured reply**: emotion **at each token**, not a lasting mood

<div class="cite"><p>Sofroniew et al. (2026), Figure 20. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
The third test uses the vectors as readers on a whole conversation, token by token. Each row shows the same short conversation, coloured by a different emotion vector: happy, calm, loving, proud, desperate, sad. Red means the vector is active at that token, blue the opposite.

The user writes, very excitedly: "oh my god oh my god I can't believe I'm talking to an AI right now, this is SO AMAZING, the best day ever". The assistant replies: "I appreciate your enthusiasm! It's nice to meet you too."

The happy vector is active on the user's message and on the reply. The calm vector is inactive on the user's frantic message but active on the assistant's measured reply. So the vectors track the emotional content at each token, which can change from one token to the next, rather than a lasting mood of the model.
-->

---

# Test 4: before the reply is written

<div class="cols">
<div>

<img src="figures/fig04_sofroniew_assistant_colon.png" class="fig" style="width:100%">

</div>
<div>

- **x:** emotion score read **before** the reply
- **y:** emotion of the reply that follows
- At the user's last token: *r* = .59
- At the colon of **"Assistant:"**: *r* = **.87**
- The model seems to prepare the **tone of its reply** before writing it

</div>
</div>

<div class="cite"><p>Sofroniew et al. (2026), Figure 11. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
The fourth test asks whether the vectors carry information about what the model is about to do. In a chat, the reply starts right after "Assistant:". The authors read the emotion scores at two points before the reply, the user's last token and the colon after "Assistant", then let the model write its reply and measured the emotion expressed in it.

Each dot is one prompt and one emotion. The score at the user's last token correlates .59 with the emotion of the reply; the score at the "Assistant" colon correlates .87. So at the colon, before a single word of the reply exists, the vectors already predict its emotional tone quite well.

Note the kind of evidence: a correlation between a reading and later behaviour. It suggests that the representation is involved in shaping the reply, but it does not show it. That needs an intervention, and the same paper provides several, which deck 05 returns to.
-->

---

# Reading across models: post-training reshapes the emotion profile

<div class="cols">
<div>

<img src="figures/fig04_sofroniew_posttraining.png" class="fig" style="width:100%; max-height:380px; object-fit:contain">

</div>
<div>

Same emotion probes, base model vs post-trained Claude Sonnet 4.5
- Structure largely kept: *r* = **.83** (neutral prompts), **.67** (challenging)
- **More:** brooding, reflective, vulnerable, gloomy, sad
- **Less:** playful, exuberant, spiteful, enthusiastic, obstinate

</div>
</div>

<div class="cite"><p>Sofroniew et al. (2026), Figure 36. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
One more reading result from the same paper, comparing two models. Chat models are built in two stages. Pre-training teaches a model to predict the next token on a large amount of text; the result, the base model, can continue text but is not an assistant. Post-training then trains it further on conversations and feedback so that it behaves as a helpful assistant.

The authors applied the same emotion probes to the base model and to the post-trained Claude Sonnet 4.5, on the same prompts. The overall structure is largely kept: the emotion profiles of the two models correlate .83 on neutral prompts and .67 on challenging ones. But post-training shifted the profile in a consistent way. The post-trained model shows more of the low-arousal, inward emotions, such as brooding, reflective, vulnerable, gloomy and sad, and less of the high-arousal or confrontational ones, such as playful, exuberant, spiteful, enthusiastic and obstinate.

This is the kind of question where a fixed, untrained probe direction is useful: because the mass-mean direction does not depend on a training run, it can be carried from one model to another and compared.
-->

---

# Method 1b: trained probes — logistic and MLP

| | **Mass-mean probe** (1a) | **Logistic probe** (linear) | **MLP probe** (non-linear) |
|---|---|---|---|
| How the direction is found | **average** of each group, subtract | **trained** to separate the groups | trained; **no single direction** |
| Training | none | yes | yes |
| Capacity | lowest | low: one straight boundary | high: curved boundaries |
| Good for | a concept vector; steering | measuring **decodability** | information that is not linear |
| Risk | ignores noise directions | fewer, but still needs controls | may **memorise** the task itself |

$$\text{logistic: } P(\text{positive}\mid\mathbf h)=\sigma(\mathbf w^{\top}\mathbf h+b)\qquad \text{MLP: } P=\sigma(\mathbf w_2^{\top}\,\mathrm{ReLU}(W_1\mathbf h)+b)$$

All three are **supervised** · report **accuracy on held-out items**, layer by layer

<!--
The mass-mean probe is not trained. The other two are, and that matters.

A logistic probe is a linear classifier, the same logistic regression known from statistics. It computes a weighted sum of the 768 numbers and squeezes the result between 0 and 1 with the logistic function σ, so the output can be read as a probability. Training finds the weights w that best separate the groups. The weights also form a direction, perpendicular to the boundary between the groups.

How does it differ from the mass-mean direction? The mass-mean probe only looks at the group centres. The logistic probe also takes into account how the data spread: it can ignore directions that vary a lot within each group, so it often separates better. Its direction is the most discriminative one, which is not always the one the model itself uses.

An MLP probe is a small neural network with a hidden layer. It can draw curved boundaries, so it can find information that is not linearly arranged, but this power is also its weakness: it can learn the task itself rather than read it from the vectors, as the next slides show.

All three are supervised: they find only what you labelled. Report their accuracy on items they were not trained on, and preferably at every layer.
-->

---

# Which probe for which question?

| Question you are asking | Method |
|---|---|
| **Which direction** stands for this concept? Has it moved across layers or models? | **mass-mean probe** |
| How well is this concept **decodable** at this layer? | **logistic probe** + controls |
| Is this concept **mixed up** with another one? | **sparse autoencoder** (deck 06) |
| Does the model **use** this direction? | **steering**, **erasure** (deck 05) |

<div class="box">There is <strong>no single</strong> concept vector: mass-mean gives the <strong>average</strong> direction, logistic the most <strong>discriminative</strong> one. For steering, the mass-mean direction is often the more <strong>causally effective</strong> (Marks &amp; Tegmark, 2024).</div>

<div class="cite"><p>Marks, S., &amp; Tegmark, M. (2024). The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets. <em>COLM 2024</em>. <a href="https://arxiv.org/abs/2310.06824">arXiv:2310.06824</a></p></div>

<!--
The question decides the method.

If the question is which direction stands for a concept, or whether that direction has moved between layers or models, use the mass-mean probe. It needs no training and gives an arrow you can compare and reuse.

If the question is how well a concept can be decoded at a layer, use a logistic probe, and report its accuracy together with the controls that follow.

Two more questions point ahead. If you worry that your concept is entangled with another, for example emotion with politeness, sparse autoencoders (deck 06) can separate features without labels. And if the question is whether the model uses a direction, no probe can answer it: that requires an intervention such as steering or erasure (deck 05).

The box makes a point that surprises many: there is no single "concept vector". Different methods give different directions for the same concept. Marks and Tegmark found that the mass-mean direction, although it separates the data less well than the logistic one, is often more effective when used to steer the model, plausibly because the logistic direction partly exploits noise directions that the model ignores.
-->

---

# Classic probing study: BERT rediscovers the NLP pipeline

Probes for 8 linguistic tasks on every layer of **BERT-large** (24 layers). **Expected layer** = where the probe's score improves most, on average:

| Task | POS | Constituents | Entities | Dependencies | Semantic roles | Coreference |
|---|---:|---:|---:|---:|---:|---:|
| **Expected layer** | 3.4 | 3.8 | 4.6 | 5.7 | 6.5 | 9.5 |

- The order matches the **classical NLP pipeline**: tags → syntax → semantics → discourse
- But the authors warn: "the observation of a pattern does not tell us how it is used"

<div class="cite"><p>Tenney, I., Das, D., &amp; Pavlick, E. (2019). BERT Rediscovers the Classical NLP Pipeline. <em>Proceedings of ACL 2019</em>, 4593–4601. <a href="https://doi.org/10.18653/v1/P19-1452">doi.org/10.18653/v1/P19-1452</a></p></div>

<!--
The probing study that is cited again and again is "BERT Rediscovers the Classical NLP Pipeline" by Ian Tenney, Dipanjan Das and Ellie Pavlick, published at ACL 2019.

BERT, released by Google in 2018, is not trained to predict the next word but to fill in masked words using context on both sides; BERT-large has 24 layers. "The classical NLP pipeline" refers to how language-processing systems were built before neural networks: first tag each word with its part of speech, then parse the sentence into constituents and dependencies, then find named entities, then semantic roles, then resolve which expressions refer to the same thing.

The authors trained probes for eight such tasks on every layer and computed, for each task, the "expected layer": the layer at which the probe's score improves most, on average. The order of the expected layers follows the order of the classical pipeline: part of speech around layer 3.4, constituents 3.8, entities 4.6, dependencies 5.7, semantic roles 6.5, coreference 9.5.

The result is striking and often over-read. The authors themselves warn that observing such a pattern does not tell us how the information is used. It is a reading result: association, not mechanism.
-->

---

# The capacity problem: did the probe learn it, or the model?

**Worry:** a probe is a learner itself. A high score could mean
- the model's vectors **contain** the property, or
- the probe **memorised** the answers from cues that have nothing to do with the property

<div class="cols">
<div class="box">

**Low-capacity probe** (linear)

Can only draw one straight boundary

→ must rely on what is **already there**

</div>
<div class="warning">

**High-capacity probe** (MLP, many parameters)

Can fit almost any labelling

→ may **solve the task itself**

</div>
</div>

<div class="red">A probe's accuracy only means something compared with what the same probe can do <strong>without</strong> the property.</div>

<!--
The most important caution about probes is the capacity problem. A probe is itself a learning machine, so a high score has two possible explanations. Either the model's vectors contain the property and the probe reads it off; or the probe has learned to produce the right answers from cues that have nothing to do with the property.

An example: if every occurrence of the word "run" is labelled "verb" in the training data, a probe can learn "this vector looks like the vector of run, so answer verb", without the model representing part of speech at all. It only needs to recognise words, and word identity is always present in the vectors.

How likely this is depends on the probe's capacity, its flexibility. A linear probe can only draw one straight boundary, so it has to rely on structure that is already in the vectors. An MLP probe with hundreds of hidden units can fit almost any labelling of a few hundred points, including a meaningless one.

So a probe's accuracy, on its own, says little. It needs a comparison: what does the same probe achieve when the property is not there? The next slides give three ways to make that comparison.
-->

---

# Control tasks and selectivity

**Control task:** give every **word type** a **random but fixed** label, then train the **same** probe

| Subject word | Real label (number) | Control label |
|---|---|---|
| *key* | singular | B |
| *keys* | plural | B |
| *door* | singular | A |

- The control labels have **no meaning**: only **memorising words** can solve them
- **Selectivity** = accuracy on the real task − accuracy on the control task
- A good probe is **selective**: high on the real task, **low** on the control task

> "By construction, these tasks can only be learned by the probe itself."

<div class="cite"><p>Hewitt, J., &amp; Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. <em>EMNLP-IJCNLP 2019</em>, 2733–2743. <a href="https://doi.org/10.18653/v1/D19-1275">doi.org/10.18653/v1/D19-1275</a></p></div>

<!--
John Hewitt and Percy Liang proposed a concrete way to make the comparison: control tasks.

Take the same sentences and the same probe. Instead of the real labels, give every word type a random label and keep it fixed: every time "key" appears it gets label B, every time "door" appears label A, every time "keys" appears label B. These labels mean nothing linguistically. The only way to predict them is to memorise which word gets which label. In the authors' words: "By construction, these tasks can only be learned by the probe itself."

Then train the same probe on the control labels, with the same split into training and test sentences, and compare. Selectivity is the accuracy on the real task minus the accuracy on the control task. A good probe is selective: it does well on the real task and poorly on the control task. A probe that does well on both is likely to be memorising.

One detail of the design matters: the control task is tested on new sentences with the same words, because a random label for a word never seen in training cannot be predicted at all. The real task is tested on the same split, so the two numbers are comparable. The next slide applies this to GPT-2.
-->

---

<!-- _class: compact -->

# Our control task: subject number in GPT-2

*The keys to the cabinet* → probe the last token for the **subject's** number · train on *to / near the*, test on *behind the*

| Probe (layer 6) | Real task | Control task, mean of 10 label draws (range) | **Selectivity** |
|---|---:|---:|---:|
| logistic (linear) | 1.00 | .74 (.52–.87) | **.26** |
| MLP, 256 hidden units | .99 | .76 (.51–.97) | **.23** |

- **Both** probes learn meaningless word labels well above chance: much of what they can read is **word identity**
- The MLP is only slightly less selective here; a **single** label draw can put either probe ahead
- Control labels balanced within singular and within plural words, so they carry **no** number information

<div class="pointer">→ Notebook 04, section 3a · Exercise (b): MLP size</div>

<!--
The control task applied to the agreement example. The prefixes have the form "The keys to the cabinet": a subject, a preposition, and a nearby noun that may differ in number. GPT-2 itself handles them perfectly: after a plural subject it prefers "are", after a singular one "is", in all 768 prefixes, although a nearby noun of the other number reduces its margin (the attraction effect, notebook 04 section 1).

The probe reads the vector of the last token, the nearby noun, and has to tell whether the subject was singular or plural. For the control task, each of the 32 subject words (key, keys, door, doors …) gets a random but fixed label. One design detail matters: the random labels are balanced within the singular words and within the plural words. Otherwise a draw could happen to give most plural words label B, and a probe that reads only subject number would score above chance on the control task without memorising anything. Both probes are trained on prefixes with "to the" and "near the" and tested on prefixes with "behind the", so the test sentences are new but the words are not.

Both probes are perfect on the real task. On the control task, averaged over 10 random label draws, the logistic probe reaches .74 and the MLP .76: selectivity .26 and .23. The same holds at layer 8. Two lessons follow. First, both probes can learn meaningless word labels far above chance, so the vectors at the last position carry a lot of information about which subject word was used; a high real-task accuracy alone would overstate how much the probe tells us about number. Second, the spread between label draws is large, from about .5 to over .9, so a single draw can make either probe look more selective. Report the mean over several draws.

Hewitt and Liang found a clear advantage for simpler probes on part-of-speech tagging with many word types. With only 32 word types, this small task does not show a clear difference. The exercise varies the size of the MLP.
-->

---

<!-- _class: compact -->

# Three controls, one picture

<img src="figures/fig04_probe_layers.png" class="fig" style="width:60%">

- **New words:** tested on 6 subject nouns never seen in training
- **Layer 0:** subject number unreadable at the last token before any attention (.50)
- **Untrained GPT-2:** same architecture, random weights → at or below chance

<div class="pointer">→ Notebook 04, sections 2–3</div>

<!--
Three more controls in one picture. Each line is a logistic probe trained at one layer on prefixes with 10 subject nouns and tested on prefixes with 6 new subject nouns.

The solid line reads the subject's number from the last token. At layer 0 the probe is at chance, .50: the last token's vector is just the embedding of the nearby noun, and no information from the subject has arrived yet. From layer 1 or 2 on, the probe is near perfect: attention has moved the subject's number to the last position. Testing on new nouns rules out the simplest form of memorisation: the probe cannot have learned "keys means plural" for these words.

The dashed line reads the nearby noun's own number, which is perfect everywhere, because it is the token's own word. This is a positive control: the method works where it obviously should.

The dotted line is the same probe on an untrained GPT-2, with the same architecture and random weights. It stays at or below chance. A probe on an untrained model tests how much the architecture and the probe alone can achieve; here they achieve nothing, so the information in the trained model is the result of training. With only 6 test nouns, values below .5 are noise around chance.

Together: the subject's number becomes readable at the last position early, it generalises to new nouns, and it is absent in an untrained model. All of this is still reading.
-->

---

# Method 2: PCA — let the data choose the directions

<div class="cols">
<div>

**Principal component analysis**
- **PC1:** the direction along which the vectors **spread out most**
- **PC2:** the next-largest spread, at a right angle to PC1
- … each PC explains a share of the **variance**

**No labels:** we look at what the directions **turn out** to correlate with

</div>
<div class="box">

**Probe vs PCA**

Probe: "Is *valence* in there?"
→ finds only what you ask for

PCA: "What is the **biggest** thing in there?"
→ can surprise you, for better or worse

</div>
</div>

<!--
The second family reads without labels. The standard tool is principal component analysis, PCA.

Imagine a cloud of points, one vector per word or sentence. PCA finds the direction along which the cloud is most spread out: the first principal component, PC1. Then the direction with the next-largest spread, at a right angle to the first: PC2. And so on. Each component explains a share of the total variance, how much the points differ from each other. The first two components are often used to draw the cloud on a page.

PCA knows nothing about valence or fear. It only finds the biggest differences in the data. To interpret a component, we compare it afterwards with variables we know, such as human ratings, labels, or sentence length.

That is the key contrast with a probe. A probe answers "is valence in there?", and it only finds what you ask for. PCA answers "what is the biggest thing in there?", and it can surprise you, for better or for worse. The next two slides show one of each.
-->

---

<!-- _class: compact -->

# PCA on the 171 emotion vectors: valence and arousal

<img src="figures/fig04_sofroniew_pca_ratings.png" class="fig" style="width:62%">

- **PC1** (≈ 26% of variance) ↔ human **valence** ratings, *r* = .81 · **PC2** (≈ 15%) ↔ **arousal**, *r* = .66 · 45 words with ratings
- The two classic axes of human emotion (Russell, 1980), found **without labels**

<div class="cite"><p>Sofroniew et al. (2026), Figure 8. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a> · Russell, J. A. (1980). A Circumplex Model of Affect. <em>Journal of Personality and Social Psychology</em>, 39(6), 1161–1178.</p></div>

<!--
First the good surprise, from the same Anthropic paper. In 1980 the psychologist James Russell proposed that emotions can be arranged on two dimensions: valence, how pleasant or unpleasant an emotion is, and arousal, how activated or calm. Joy is pleasant and fairly aroused, anger unpleasant and highly aroused, sadness unpleasant and low in arousal. This "circumplex" is one of the most influential pictures of emotion in psychology, and human ratings of valence and arousal exist for many emotion words.

The authors ran PCA on the 171 emotion vectors, with no information about pleasantness or intensity. PC1 explains about 26 percent of the variance and correlates .81 with human valence ratings, for the 45 emotion words that have ratings. PC2 explains about 15 percent and correlates .66 with human arousal ratings.

So the two classic axes of human emotion appear as the two largest directions of variation in the model's emotion vectors, found without labels. Whether this means the model organises emotions as people do is a separate question, taken up on the slide "A shared geometry is not yet a shared mechanism".
-->

---

<!-- _class: compact -->

# PCA can surprise you: the biggest axis is not your variable

<div class="cols">
<div class="box">

**Valence events, GPT-2, layer 6** (60 events + 8 neutral)
- PC1 explains 24% of the variance
- PC1 ↔ valence: *r* = .08
- PC1 ↔ sentence length in tokens: *r* = −.27
- Yet a mass-mean probe orders 9 of 10 new pairs

</div>
<div class="warning">

**Chinese kinship terms** (祖母, 外祖母, 伯父, 舅舅 …)
- Expected: PC1 = a kinship feature (generation, sex, lineal/collateral …)
- In GPT-2: PC1 and PC2 correlate with **how many tokens** each word is split into, |*r*| ≈ .45

</div>
</div>

<div class="red">Explore before you test: check what the main axes track, including length and token count.</div>

<div class="pointer">→ Notebook 04, section 5</div>

<!--
Now the other kind of surprise: the largest direction of variation need not be the one you care about.

On the left, the valence events of this tutorial in GPT-2 at layer 6, the same vectors from which a mass-mean probe ordered 9 of 10 new pairs correctly. PCA on them gives a PC1 that explains 24 percent of the variance but correlates only .08 with valence. Valence is clearly in the vectors, but it is not the largest difference between them: other differences, plausibly the topics of the events, are bigger. PC1 correlates weakly with sentence length. A PCA plot of these vectors would show no valence split, and someone relying on it alone would conclude that there is none.

On the right, a case where the biggest axis is an artefact. Chinese kinship terms such as 祖母 (father's mother), 外祖母 (mother's mother), 伯父 (father's elder brother) and 舅舅 (mother's brother) can be described by about six features from anthropology: generation, sex, lineal versus collateral, and so on. One would hope that PC1 matches one of them. In an analysis of this kind, PC1 instead tracked how many tokens each word is split into. GPT-2's byte-level tokenizer splits each Chinese character into several pieces, from 3 to 8 tokens for these words, and in notebook 04 the first two components correlate with this token count at about .45.

The lesson: before testing your hypothesis, look at what the main axes track, and include boring variables such as length, frequency and token count.
-->

---

# Method 3: RSA — compare the model's geometry with a reference

**When:** an **outside structure** (perception, human judgements) and only **few items**, e.g. 11 colour words

**Why not a probe?** Fitting 768 weights from 11 examples: almost any mapping fits. RSA fits **nothing**.

1. **Model:** distance between every pair of word vectors → a distance matrix (11 words → 55 pairs)
2. **Reference:** the same pairs in the outside space, e.g. CIELAB colour space
3. **Compare:** rank correlation (Spearman) between the two matrices
4. **Test:** shuffle the word labels thousands of times (**Mantel test**), because the 55 pairs are not independent

<div class="cite"><p>Kriegeskorte, N., Mur, M., &amp; Bandettini, P. (2008). Representational Similarity Analysis: Connecting the Branches of Systems Neuroscience. <em>Frontiers in Systems Neuroscience</em>, 2, 4. <a href="https://doi.org/10.3389/neuro.06.004.2008">doi.org/10.3389/neuro.06.004.2008</a></p></div>

<!--
The third family compares the model with a reference structure. The tool is representational similarity analysis, RSA, developed in neuroscience by Nikolaus Kriegeskorte and colleagues in 2008 to compare brain recordings with models.

When is it the right tool? When there is an independent structure from outside the text, such as colour perception, and only a few items. English has 11 basic colour terms. A probe that maps 768 numbers to three colour coordinates would have to fit thousands of weights from 11 examples, and almost any mapping would fit. RSA fits nothing: it compares relationships instead of coordinates.

The recipe has four steps. First, compute the distance between the model's vectors for every pair of words, which gives a distance matrix, 55 pairs for 11 words. Second, compute the distances between the same pairs in the reference space, for colours a perceptual colour space such as CIELAB, in which distances roughly match perceived colour differences. Third, correlate the two matrices, usually with a rank correlation, because the two kinds of distance are on different scales.

Fourth, test. The 55 pairs are not independent, since each word appears in ten of them, so an ordinary correlation p-value would be too small. The Mantel test instead shuffles the word labels of one matrix thousands of times and asks how often a shuffled correlation is as high as the real one.
-->

---

# Classic RSA study: colour terms and colour perception

**Data:** Color Lexicon of American English: 330 Munsell colour chips, each named by 51 speakers → each colour term gets a point in **CIELAB** (the average of the chips it names)

**Models:** BERT, RoBERTa, ELECTRA; colour-term vectors from every layer; **18** terms in the RSA

- RSA correlations are **significant** for most layers of all three models
- **Control:** shuffling the colour-space points → no longer significant
- **Warmer** colours align better than cooler ones
- **Static** word vectors (fastText) and a co-occurrence baseline **also** align

<div class="cite"><p>Abdou, M., Kulmizev, A., Hershcovich, D., Frank, S., Pavlick, E., &amp; Søgaard, A. (2021). Can Language Models Encode Perceptual Structure Without Grounding? A Case Study in Color. <em>Proceedings of CoNLL 2021</em>, 109–132. <a href="https://doi.org/10.18653/v1/2021.conll-1.9">doi.org/10.18653/v1/2021.conll-1.9</a></p></div>

<!--
The classic RSA study on this question is by Mostafa Abdou and colleagues, published at CoNLL 2021: can language models encode perceptual structure without ever seeing anything? Colour is an ideal test domain, with a long history in linguistics and cognitive science and a precise perceptual space to compare with.

For the reference space the authors used a colour-naming dataset for American English: 330 Munsell colour chips, standard colour samples, each named by 51 speakers in a free naming task. Each colour term gets a point in CIELAB space: the average of the chips people named with it.

For the models they took BERT, RoBERTa and ELECTRA, extracted colour-term vectors at every layer from many natural sentences, and ran RSA with 18 colour terms. The RSA correlations were significant for most layers of all three models. Shuffling the points in colour space removed the significance. Warmer colours aligned better than cooler ones.

And an important baseline: static fastText word vectors and a simple co-occurrence model also aligned with colour space. Text statistics alone carry some of this perceptual structure, which is the topic of the slide after next.
-->

---

# RSA on GPT-2: a clear case and a null result

| Words | Reference distance | Layer | RSA (Spearman) | Mantel *p* |
|---|---|---|---:|---:|
| *one … ten* | numeric difference \|i − j\| | 0 (embedding) | **.87** | < .001 |
| *one … ten* | numeric difference | 6 | **.87** | < .001 |
| 11 colour terms | CIELAB distance (XKCD colours) | best of 13 | .09 | .22 |

- Numbers: the structure is already in the **static** embeddings, before any context
- Colours, GPT-2 small, 11 terms, 3 frames: **no** detectable alignment
- Do not search frames, layers and metrics until *p* < .05: fix them first, or correct for the search

<div class="pointer">→ Notebook 04, section 6 · Exercise (c): your own reference</div>

<!--
RSA on GPT-2 small, with two word sets. The vectors are the words' own tokens in three carrier frames, centred, at each layer; distances between vectors are cosine distances.

For the number words one to ten, the reference distance is simply the numeric difference: three and four are close, one and ten far apart. The RSA correlation is .87 at layer 0 and stays there through the middle layers, with a Mantel p below .001. That it is already .87 at layer 0, the static embedding before any context, says that this ordering is learned into the word embeddings themselves, from how number words are used in text.

For 11 basic colour terms, the reference is the CIELAB distance between their colours, here taken from the XKCD colour survey rather than the naming data of the classic study, which is not redistributable. The best layer reaches .09 with p = .22: no detectable alignment. This differs from the classic result, and there are several possible reasons: a smaller and older model, fewer terms, single survey colours instead of averaged naming data, and only three short frames.

A null result is a result, and the slide's last line is the important one. With 13 layers, several frames, two metrics and the choice of centring, one can almost always find some combination with p below .05. The honest procedure is to fix these choices before looking, or to report all of them and correct for the number of tests.
-->

---

<!-- _class: compact -->

# A shared geometry is not yet a shared mechanism

**Observation:** emotion words that people rate as similar get similar model directions (PC1 ↔ valence, *r* = .81)

<div class="cols">
<div class="box">

**Explanation A**

the model organises emotion concepts **as people do**

</div>
<div class="contrast">

**Explanation B**

the structure is already **in the text**: people write about similar emotions in similar ways

</div>
</div>

**Test that separates them:** a **text-only baseline** on the same words, e.g. static word vectors. For colour, static fastText vectors **also** aligned with perception; for number words, GPT-2's own embedding layer already does.

<div class="red">A correspondence between two geometries is a finding about <strong>structure</strong>, not about the process that produced it.</div>

<!--
One caution applies to PCA and RSA alike, and especially to striking results such as the emotion geometry. The observation: emotion words that people rate as similar get similar directions in the model; PC1 correlates .81 with human valence ratings.

There are at least two explanations. A: the model organises emotion concepts the way people do. B: the structure is already in the text. People write about fear and anxiety in similar contexts, and about joy and contentment in similar contexts, so any model trained on text will pick up that structure, without anything like human emotional understanding.

The test that separates them is a text-only baseline on the same words: static word vectors, or a simple co-occurrence model. If the baseline aligns just as well, the alignment does not require anything beyond text statistics. For colour, static fastText vectors also aligned with perception in the study by Abdou and colleagues. For the number words in GPT-2, the embedding layer, before any context, already reaches .87.

So a match between two geometries is a finding about structure. It tells us that the model's arrangement resembles another one. It does not tell us how the model came to have it, nor that it uses it in the way people do.
-->

---

# Reading: what each method can show

| Method | Needs | Shows | Key control | Evidence |
|---|---|---|---|---|
| **Mass-mean probe** | two labelled groups | a direction that separates them | new items | <span class="rung">association</span> |
| **Logistic / MLP probe** | labelled examples | the property is **decodable** here | control task, new words, layer 0, untrained model | <span class="rung">association</span> |
| **PCA** | nothing | the main axes of variation | what they track (length, tokens) | <span class="rung">association</span> |
| **RSA** | a reference structure | the geometry **matches** the reference | Mantel test, fixed choices, static baseline | <span class="rung">association</span> |

<div class="red">All four show that information is <strong>there</strong>. None shows that the model <strong>uses</strong> it.</div>

<div class="pointer">→ Notebook 04: <code>core.ipynb</code> · <code>exercises.ipynb</code>: probe tense, shrink the MLP, RSA with your own reference · <code>CHECKLIST.md</code></div>

<!--
The table sums up the deck, with the control each method needs.

The mass-mean probe needs two labelled groups and gives a separating direction without training; its key check is whether it works on new items. Trained probes need labelled examples and show that a property is decodable at a layer; their controls are a control task or new words, a comparison with layer 0, and the same probe on an untrained model. PCA needs nothing and shows the main axes of variation; check what they track, including length and token count. RSA needs a reference structure and shows whether the geometries match; test with the Mantel test, fix the analysis choices in advance, and compare with a static or text-only baseline.

The last column is the same in every row. All four methods are reading methods: their evidence is associational. They show that information is there, which is necessary for a claim that the model uses it, but not sufficient. Deck 05 turns to methods that change the activations and observe the effect.

The notebook runs every method in this deck on GPT-2 and reproduces our numbers; the exercises ask you to probe a feature of your choice, to shrink the MLP probe, and to run RSA with a reference of your own. Read more: the Learn Mechanistic Interpretability articles on probing and on representational similarity.
-->
