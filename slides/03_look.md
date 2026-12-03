---
marp: true
theme: mi-tutorial
paginate: true
size: 16:9
html: true
math: katex
title: "03 · Look"
description: What does each layer "think"? The logit lens, direct logit attribution, attention patterns, and a classic study of the latent language of multilingual models
header: Look
---

<!-- _class: title -->

# Look

## What does each layer "think"?

Deck 03 · Looking Inside a Language Model
<br>
Notebook: `notebooks/03_look/`

<!--
This deck is the first of three on methods. It asks the simplest question one can ask about a model's inside: if we stopped the computation half-way, what would the model say?

Three tools answer versions of this question. The logit lens decodes the residual stream at every layer into words, so we can watch a prediction being assembled. Direct logit attribution splits the final prediction into the contributions of the individual components that wrote it. Attention patterns show where each head looks.

All three are ways of looking: they describe what happens in one run of the model. None of them changes anything, so none of them can show on its own that a component is needed for the behaviour. The deck ends with a classic study that used the logit lens to ask whether multilingual models think in English, and with what such a study can and cannot conclude.

Read first: deck 01 (the residual stream, the unembedding) and deck 02 (hidden states, the final LayerNorm).
-->

---

# The residual stream, read from the outside

<div class="flow" style="flex-wrap:nowrap; gap:6px; font-size:0.86em">
<div class="node">token<br><span class="small"><em>of</em></span></div><div class="arrow">→</div>
<div class="node dark">embed<br><span class="small">768 numbers</span></div><div class="arrow">→</div>
<div class="node">+ block 1<br><span class="small">attention + MLP</span></div><div class="arrow">→</div>
<div class="node">… + block 12 …</div><div class="arrow">→</div>
<div class="node dark">final LayerNorm<br>+ unembedding</div><div class="arrow">→</div>
<div class="node">50,257 scores</div>
</div>

- Every block **adds** its output to one running vector per token
- Only the **last** state is normally turned into scores for the next token
- The question of this deck: what would the **earlier** states say?

<!--
Deck 01 introduced the residual stream: one running vector per token, to which every attention layer and every MLP adds its output. Nothing is overwritten; each block reads the current vector and adds something to it.

At the top, two fixed steps turn the last vector into a score for every token of the vocabulary: the final LayerNorm, which rescales the vector, and the unembedding, a matrix with one row per token. In GPT-2 the unembedding is the token-embedding table used the other way round.

Because the stream is a sum that grows layer by layer, the vector at layer 6 is a "partial sum" of what the final vector will be. This suggests a simple experiment: feed the partial sum through the same two output steps and see what the model would predict if it had to stop there. That experiment is the logit lens.
-->

---

# The logit lens: ask every layer for its guess

<div class="flow" style="flex-wrap:nowrap; gap:6px; font-size:0.9em">
<div class="node">state at<br>layer ℓ</div><div class="arrow">→</div>
<div class="node dark">final<br>LayerNorm</div><div class="arrow">→</div>
<div class="node dark">unembedding<br><span class="small">the model's own output layer</span></div><div class="arrow">→</div>
<div class="node">"if you had to answer now,<br>what would you say?"</div>
</div>

- Decodes **every** layer with the model's own output steps: no training, no new model
- Shows how a prediction **forms** across layers
- Two cautions:
  - Apply the final LayerNorm; without it, middle layers decode mostly to *the* and commas
  - Early layers are not built to be read by the output layer: rough guesses ≠ no information

<div class="cite"><p>nostalgebraist (2020). interpreting GPT: the logit lens. <em>LessWrong</em>. <a href="https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens">lesswrong.com/posts/AcKRB8wDpdaN6v6ru</a></p></div>

<!--
The logit lens was proposed in 2020 in a blog post by a researcher who writes as nostalgebraist. A logit is the raw score the model gives a possible next token, before softmax turns the scores into probabilities.

The method takes the vector at some layer, applies the final LayerNorm and the unembedding, exactly as the model does with its last vector, and reads off the top tokens. There is nothing to train: the method reuses the model's own output layer. Doing this for every layer shows how the prediction develops on its way up.

Two cautions. First, the final LayerNorm must be applied. Code that skips it decodes the middle layers almost entirely to frequent tokens such as "the" and commas, which makes it look as if the answer only appears at the very end; that is an artefact of the method. In Hugging Face GPT-2 the last hidden state already includes the LayerNorm, so it must not be applied a second time (deck 02).

Second, early layers are not trained to be read by the output layer. Their decoded guesses can look like noise although the vector already contains useful information in a form the output layer cannot read. The logit lens can show that something is there; a nonsense guess does not show that nothing is there.
-->

---

<!-- _class: compact -->

# Every word, every layer: the logit lens as a map

<img src="figures/fig03_logit_lens_map.png" class="fig" style="width:74%">

<div class="pointer">→ Notebook 03, section 1</div>

<!--
The figure applies the logit lens to every position and every layer of one sentence, "The Eiffel Tower is located in the city of", in GPT-2 small.

Each column is one input token, shown at the bottom. Each row is a layer, from 0 (the embedding) at the bottom to 12 at the top. Each cell shows the token the model would predict next if it stopped at that layer; the colour is the probability of that guess, from pale (low) to dark blue (high).

The bottom row mostly repeats the input token itself: at layer 0 the vector is little more than the token's own embedding, and the output layer reads it back. Higher up, the columns show sensible continuations. After "iff" the model predicts "el" with high confidence from about layer 10; after "el" it predicts "Tower" from about layer 8, so the model is assembling the name from its pieces. After "is" the prediction becomes "located".

The framed last column is the prediction after "of": "the" in the early layers, then England, East, Ing, Rome, London, and Paris at layers 11 and 12. Even at the top the colour is pale: GPT-2 small gives Paris only a modest probability. The next slide follows this column in detail.
-->

---

# How *Paris* climbs

*The Eiffel Tower is located in the city of* ___

| Layer | 0 | 4 | 6 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|
| **Top guess** | *destro* | *the* | *England* | *Ing* | *Rome* | *London* | ***Paris*** |
| **Rank of *Paris*** (of 50,257) | 22,947 | 838 | 255 | 96 | 13 | 2 | **1** |

- Layers 1–5: a **grammatical** guess (*the*)
- Layers 6–10: **some place** (*England, Rome, London*)
- Layer 11: **the** city

<div class="red">The answer is not looked up in one step. It is built up over layers.</div>

<div class="pointer">→ Notebook 03, section 1: these numbers, recomputed</div>

<!--
The table follows one word through the layers. The second row is the rank of " Paris" among all 50,257 tokens of GPT-2's vocabulary; rank 1 means it is the top guess.

At layer 0 Paris is at rank 22,947, practically invisible. By layer 4 the top guess is "the", which fits almost any context after "city of"; Paris has climbed to rank 838. At layer 6 the top guess is England: the model now seems to expect a place name. Paris is at 255. At layer 9 the top guess is Rome and Paris is at 13; at layer 10 London is first and Paris second; at layer 11 Paris is first.

So the prediction develops in stages: first a grammatically possible word, then the category of a place, then the specific city. From the outside the model simply says Paris; from the inside one can watch the answer being assembled.

A word of caution about reading such tables: the stages are a description of one sentence in one model. Whether "category before instance" is a general pattern is a separate question, which needs many sentences, and ideally an intervention.
-->

---

# An emotion sentence: the feeling arrives in the middle

*I was so scared that my hands were* ___

| Layer | 2 | 5 | 7 | 8 | 9 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| **Top guess** | *not* | *not* | *not* | *broken* | *numb* | *bleeding* | *going* |
| **2nd, 3rd** | *already, also* | *already, nt* | *numb, going* | *numb, hurt* | *hurt, broken* | *hurt, hurting* | ***shaking***, *on* |

- Layers 2–7: **function words** (*not, already*)
- Layers 8–10: **bodily states** (*numb, hurt, broken*)
- Top layer: *shaking* in second place

<div class="box">Something emotion-related becomes readable as words in the middle layers. Deck 04 reads such information directly from the vectors.</div>

<!--
A sentence closer to the valence example: "I was so scared that my hands were". A person would continue with shaking, trembling or sweating.

In layers 2 to 7 the decoded guesses are function words: not, already, also. They are frequent after "my hands were" in general, whatever the emotion. Around layer 8 the guesses change to bodily states: broken, numb, hurt. At layer 10 the top three are bleeding, hurt and hurting. At the last layer "shaking" is in second place, behind "going" (as in "my hands were going numb").

GPT-2 small is a small model, and its guesses are not always the human ones. But the table shows the content of "scared" shaping the prediction from the middle layers on.

The limit of the logit lens is visible here too. It only shows information in the form of output words. Whether the vector at layer 4 already encodes "this sentence is about fear" cannot be seen this way; deck 04 introduces probes, which read such information directly.
-->

---

# When the logit lens fails: the tuned lens

<div class="cols">
<div>

**Problem:** early layers use the space differently from the last layer, so decoding them with the last layer's output steps gives poor guesses

**Tuned lens:** learn a small affine map per layer that translates its state into the last layer's space, then decode

</div>
<div class="box">

- Predictions from early layers become much more accurate
- Works for models where the logit lens fails almost completely (e.g. some larger open models)
- Costs training per model, and the translator itself may add information

</div>
</div>

<div class="cite"><p>Belrose, N., Furman, Z., Smith, L., Halawi, D., Ostrovsky, I., McKinney, L., Biderman, S., &amp; Steinhardt, J. (2023). Eliciting Latent Predictions from Transformers with the Tuned Lens. arXiv:2303.08112. <a href="https://arxiv.org/abs/2303.08112">arxiv.org/abs/2303.08112</a></p></div>

<!--
The logit lens assumes that every layer writes in the same "language" as the last one, so that the last layer's output steps can read it. That is only roughly true. Early layers organise the space differently, and in some models, including several larger open ones, the logit lens gives almost meaningless output for most layers.

The tuned lens, by Belrose and colleagues, fixes this with a small learned translator for each layer: an affine map, trained so that the translated state, decoded with the usual output steps, predicts the same distribution as the model's final layer. Its decoded guesses from early layers are much better than the logit lens's.

The price is training a translator for every layer of every model, and a conceptual worry: a trained translator might find information that the model itself does not use, or add some of its own. This is the same worry that comes up with trained probes in deck 04.

For GPT-2 small the logit lens works reasonably well, so this tutorial uses it; the tuned lens is the step to take when it does not.
-->

---

# Direct logit attribution: who wrote the answer?

The final state is a **sum**: embedding + 12 attention outputs + 12 MLP outputs

$$\text{logit}(\textit{are}) - \text{logit}(\textit{is}) \;\approx\; \sum_{\text{components } c} \big(\text{output}_c \text{ after LayerNorm scale}\big)^{\top}\big(\mathbf u_{\textit{are}} - \mathbf u_{\textit{is}}\big)$$

- Each component's output, projected on the **difference** of the two answers' unembedding rows
- Exact once the final LayerNorm's scale is held fixed: the parts add up to the total
- Measures only the **direct** effect: what a component writes straight to the output

<div class="pointer">→ Notebook 03, section 5</div>

<!--
The logit lens asks what the stream says at each layer. Direct logit attribution, DLA for short, asks a related question: which components wrote the final answer?

Because the residual stream is a sum, the final state is the embedding plus the output of every attention layer and every MLP. The final LayerNorm subtracts the mean and divides by the standard deviation of the final state; if we treat that standard deviation as fixed, which it is for this one input, the LayerNorm becomes a linear map. The unembedding is linear too. So the logit of any token is a sum of contributions, one per component, and so is the difference between two logits.

For the agreement example, we take the unembedding rows of "are" and "is", subtract them, and project each component's output onto this difference. A positive number means the component pushes towards "are"; a negative one, towards "is". The parts add up exactly to the model's logit difference, which the notebook checks.

DLA only measures direct effects. A component that does its work by changing what later layers do, for example an early head that moves the subject's number to the last position, gets little or no credit, although the answer depends on it.
-->

---

<!-- _class: compact -->

# DLA on *The keys to the cabinet* → *are* vs *is*

<img src="figures/fig03_dla_agreement.png" class="fig" style="width:100%">

- Total 3.36 = the model's logit difference · most of it written by **MLPs 10 and 11**
- Largest heads: **7.4**, **10.9**, **11.10**; the embedding pushes the other way (*cabinet* is singular)

<!--
The left panel shows the direct contribution of every component to logit(are) minus logit(is), at the last position of "The keys to the cabinet". The bars sum to 3.36, the model's own logit difference.

Most of the push towards "are" is written by the last two MLPs, with about 1.75 and 1.35. Several attention layers in the second half add smaller amounts. The embedding contributes negatively: the last token is "cabinet", a singular noun, and its own embedding points towards "is". The early components are slightly negative as well; the information that the subject is plural has to arrive at the last position from "keys", and it does so only later.

The right panel splits the attention layers into their 144 heads. Three heads stand out: head 4 of block 7, head 9 of block 10 and head 10 of block 11, written 7.4, 10.9 and 11.10. Notice that the head numbers follow the code convention: block 7 is model.transformer.h[7], the eighth block.

What this does not yet show is whether these heads are needed. A head could write "are" directly and still be redundant, and a head with no direct effect could be essential. The next slide tests one of them.
-->

---

# Checking a look with a change: ablate one head

| Head 7.4 | Logit difference *are* − *is* |
|---|---:|
| unchanged model | 3.36 |
| head output set to **zero** | 2.98 |
| head output set to its **mean** over other sentences | 2.99 |
| its direct attribution (DLA) | 0.46 |

- The drop (≈ 0.37) is close to the head's DLA: here the direct effect is most of the story
- For other heads the two can differ a lot: **indirect** effects through later layers

<div class="pointer">→ Notebook 03, section 6 · Exercise (c): find a head where they disagree</div>

<!--
DLA is a description. To test whether a component matters, we have to change it: this is the step from looking to intervening, the subject of deck 05. The slide gives a first taste.

We remove the output of head 7.4, either by setting it to zero or by replacing it with its average output over other agreement sentences. Mean ablation is usually the safer choice, because a zero vector may be a value the model never sees. Both bring the logit difference down from 3.36 to about 2.98, a drop of about 0.37. The head's direct attribution was 0.46. So for this head, most of its effect on the answer is direct.

That agreement is not guaranteed. A head can have a large DLA and a small ablation effect, because later components compensate. Or a head can have no DLA and a large ablation effect, because it works indirectly, for example by moving information that later components use. The exercise asks you to find such a head.

The general point: looking methods suggest hypotheses; interventions test them.
-->

---

<!-- _class: compact -->

# Attention patterns: where does head 7.4 look?

<div class="cols">
<div>

<img src="figures/fig03_attention_head.png" class="fig" style="width:92%">

</div>
<div>

At *cabinet*, head 7.4 attends:
- *The* **.47** · *keys* **.13** · *to* .19 · *the* .20

The head writes *are*, yet looks at *keys* only a little

- Attention says **where** information is read from, not **what** is read or how it is used
- Many heads park attention on the first token when they have "nothing to do"

<div class="red">An attention map is a hypothesis about information flow, not an explanation.</div>

</div>
</div>

<!--
Attention patterns are the most-shown pictures in interpretability, and the easiest to over-read. The figure shows the attention weights of head 7.4 on our sentence: row = the position doing the attending, column = the position attended to. Each row sums to one, and the upper triangle is empty because of the causal mask.

At the last position, "cabinet", the head puts .47 of its attention on the first token "The", .13 on "keys", and about .2 each on "to" and "the". If attention were a direct readout of "what the head is about", we would expect it to look at "keys", the plural subject. It does so only a little, and yet it is the head with the largest direct push towards "are".

There are several reasons why such a mismatch is common. Attention weights say how much of each position's value vector is mixed in, but value vectors can differ greatly in size, so a small weight on a large vector can dominate. Many heads also park attention on the first token when they have little to do, which makes the first column look important. And the values read at "the" or "to" already contain information moved there from "keys" by earlier layers.

Deck 01 made the same point with the average over heads. The only way to test which positions a head's effect depends on is to intervene, for example by patching the input at "keys", which deck 05 does.
-->

---

# A classic study: *Do Llamas Work in English?*

**Question:** Llama 2 saw mostly English (0.13% Chinese). Does it use **English as a pivot**?

**Method:** logit lens on the last token · Llama-2 7B, 13B, 70B · English is **not** in the task

<div class="box">
Français: "vertu" - 中文: "德" · Français: "siège" - 中文: "座" · Français: "neige" - 中文: "雪"
Français: "montagne" - 中文: "山" · Français: "fleur" - 中文: "  ← next: <strong>花</strong> (<em>flower</em>)
</div>

<div class="cols">
<div class="contrast">

**If English is a pivot**
middle layers decode to ***flower***, and **花** appears only at the end

</div>
<div class="warning">

**If there is no pivot**
middle layers go straight to **花**; *flower* never leads

</div>
</div>

<div class="cite"><p>Wendler, C., Veselovsky, V., Monea, G., &amp; West, R. (2024). Do Llamas Work in English? On the Latent Language of Multilingual Transformers. <em>Proceedings of ACL 2024</em>, 15366–15394. <a href="https://doi.org/10.18653/v1/2024.acl-long.820">doi.org/10.18653/v1/2024.acl-long.820</a></p></div>

<!--
A classic study shows what the logit lens can do on a question that linguists care about. Wendler and colleagues asked whether multilingual models "think in English".

Llama 2, released by Meta in 2023, was trained on data that is about 90 percent English; Chinese makes up only 0.13 percent of its tokens. Yet it handles Chinese, French or Russian reasonably well. A popular claim is that such models translate the input into English, work in English and translate back. The authors tested this claim by looking inside.

The key is the prompt design. The model sees four French words with their Chinese translations, then a fifth French word, fleur, whose translation is missing. Any model that can do the task predicts 花, the Chinese word for flower. English never appears in the prompt.

The logic is in the two boxes. If English serves as a pivot, the logit lens at the middle layers should decode to the English word "flower", and 花 should only win at the end. If there is no pivot, the middle layers should move straight towards 花. The design makes the two hypotheses predict different patterns, which is what a good look needs.

The authors also chose single-token target words and filtered prompts so that the English and Chinese words do not share a first token, so that the two can be told apart in the decoded output.
-->

---

# One prompt, every layer: *fleur* → *flower* → 花

<div class="cols">
<div>

<img src="figures/fig03_wendler_fleur.png" class="fig" style="width:88%">

</div>
<div>

Logit lens on the **last four tokens**, Llama-2-7B. Read the **right column** bottom → top:
- Layers 1–17: **no meaningful word**, very uncertain
- Layers 19–25: ***flower***, in **English**
- Layers 27–32: **花**, in Chinese

Colour: red = very uncertain · blue = confident

</div>
</div>

<div class="cite"><p>Wendler et al. (2024), Figure 1. Llama-2-7B. <a href="https://doi.org/10.18653/v1/2024.acl-long.820">doi.org/10.18653/v1/2024.acl-long.820</a></p></div>

<!--
The figure is the same kind of map as our Eiffel Tower map, for one translation prompt in Llama 2 with 7 billion parameters: columns are the last four tokens of the prompt, rows are the 32 layers, each cell shows the decoded token. Here the colour shows uncertainty, the entropy of the decoded distribution: red is very uncertain, blue is confident.

Read the rightmost column from the bottom, the position where the model must produce the Chinese word. In layers 1 to 17 the decoded tokens are meaningless fragments, and everything is red: nothing the output layer can read yet. Around layer 19 the English word "flower" appears and the colour turns blue: the model is suddenly confident, and what it is confident about is the English word. It stays there until about layer 25. Only from about layer 27 does the Chinese word 花 take over.

For this one prompt, then, the pivot prediction holds: the meaning appears first as an English word, and the Chinese answer only at the end. One prompt is an illustration; the next slides show the summary over hundreds of prompts.
-->

---

# Three phases: input space → concept space → output space

<div class="flow" style="flex-wrap:nowrap; gap:6px; font-size:0.8em">
<div class="node">French<br><em>fleur</em></div><div class="arrow">→</div>
<div class="node"><strong>1 · Input space</strong><br><span class="small">early layers<br>high uncertainty · low token energy<br>no word wins yet</span></div><div class="arrow">→</div>
<div class="node dark"><strong>2 · Concept space</strong><br><span class="small">middle layers<br>uncertainty drops sharply<br>the concept, closest to <em>flower</em></span></div><div class="arrow">→</div>
<div class="node"><strong>3 · Output space</strong><br><span class="small">last layers<br>token energy rises<br>mapped into the target language</span></div><div class="arrow">→</div>
<div class="node">Chinese<br><strong>花</strong></div>
</div>

- **Uncertainty (entropy):** how spread out the decoded guesses are
- **Token energy:** how much the vector already looks like an **output word**
- Phase 2 is the core finding: the model has the **meaning** before it has the **language**

<div class="cite"><p>Wendler et al. (2024): the three-phase interpretation of the logit-lens results. <a href="https://doi.org/10.18653/v1/2024.acl-long.820">doi.org/10.18653/v1/2024.acl-long.820</a></p></div>

<!--
The authors summarise the pattern as three phases, using two measures that recur in later work.

Entropy measures how spread out the decoded distribution is: high entropy means the layer spreads its probability over many tokens, low entropy means one token gets most of it. Token energy is the authors' own measure of how close the vector is to the region where the output layer's word vectors lie; low token energy means the vector is elsewhere, doing internal work.

In phase 1, the input space, entropy is high and token energy low: no word wins and the model is still processing the input. In phase 2, the concept space, entropy drops sharply: the model now "knows" what the answer is about, and the closest word is the English one. Token energy is still low: the vector is not yet an output word; it only lies nearest to the English one. In phase 3, the output space, token energy rises and the concept is mapped into the language the task asks for.

The core finding is phase 2: the meaning appears before the language of the answer, in a space whose nearest words are English.
-->

---

# Across 353 prompts: English first, then Chinese

<div class="cols">
<div>

<img src="figures/fig03_wendler_translation.png" class="fig" style="width:100%">

</div>
<div>

Translation into Chinese, Llama-2-7B: probability of the **English** word (orange) and the **Chinese** word (blue)
1. **First half** of the layers: neither
2. **Middle**: English rises sharply
3. **Last layers**: Chinese overtakes English

Same pattern for 13B and 70B, and for a fill-in-the-blank task

</div>
</div>

<div class="cite"><p>Wendler et al. (2024), Figure 2a. Translation prompts from German, French and Russian into Chinese. <a href="https://doi.org/10.18653/v1/2024.acl-long.820">doi.org/10.18653/v1/2024.acl-long.820</a></p></div>

<!--
The figure averages over 353 translation prompts from German, French and Russian into Chinese, again for the 7-billion-parameter Llama 2. The x-axis is the layer; the y-axis is the logit-lens probability of the correct Chinese word (blue) and of its English counterpart (orange). Shaded bands show the variation across prompts.

The three phases are visible in the average. In the first half of the layers, neither word gets any probability. Around layer 16 the English word rises sharply and becomes the top candidate. Then English declines while Chinese grows, and in the last layers Chinese overtakes English.

The authors found the same pattern for the 13- and 70-billion-parameter models and for a cloze task, where the model has to fill in a missing word in a Chinese sentence. In a pure repetition task, where the model only copies a Chinese word, Chinese rises together with English: no meaning has to be worked out there, which fits the interpretation.
-->

---

# What the study shows, and what it does not

<div class="cols">
<div class="box">

**The authors' interpretation**

The middle layers work in an abstract **concept space** that lies **closer to English** than to other languages.

Not a literal translation into English and back.

</div>
<div class="contrast">

**Why it matters for linguistics**

An English bias in "concept space" could shape a model's word choice, grammar and metaphors in other languages.

</div>
</div>

- **Limit 1:** the logit lens only sees what can be decoded **into tokens**
- **Limit 2:** a description of the forward pass; no intervention tests that the English-like stage is **used**
- **Lesson:** the output is simply a correct 花; only the inside shows the **English detour**

<!--
How far does the evidence go? The authors are careful. They do not claim that Llama literally translates into English and back. Their interpretation, supported by further geometric analyses in the paper, is that the middle layers work in an abstract concept space that lies closer to English than to other languages, plausibly because English dominated the training data. The English word shows up in the logit lens because the concept sits near the English token.

Why this matters for linguistics: if a model's concepts are organised with an English bias, that could influence what it does in other languages, from word choice to grammatical preferences to metaphors. The authors raise these concerns themselves.

Two limits. First, the logit lens only sees information that can be decoded into tokens; anything not word-like stays invisible. Second, the study looks and does not intervene. It shows that an English-like state appears on the way; it does not show that the model needs that state to produce the Chinese word. Testing that would take an intervention, the subject of deck 05. The extended notebook of this unit repeats the logit-lens analysis on an open multilingual model.

The general lesson of looking: from the outside, the model just translated fleur into 花. Only the inside showed the detour.
-->

---

# Looking: what each tool can show

| Tool | Shows | Does not show | Kind of evidence |
|---|---|---|---|
| **Logit lens** (tuned lens) | what each layer would predict | information that is not word-like | <span class="rung">association</span> |
| **Direct logit attribution** | which components write the answer directly | indirect effects; whether a part is needed | <span class="rung">association</span> (exact decomposition) |
| **Attention patterns** | where each head reads from | what is read, or whether it is used | <span class="rung">association</span> |
| **Ablating a head** | whether the answer changes without it | why; which routes compensate | <span class="rung">intervention</span> |

<div class="pointer">→ Notebook 03: <code>core.ipynb</code> runs every tool on GPT-2 · <code>exercises.ipynb</code>: your own prompt, DLA for <em>Paris</em>, an indirect head · <code>CHECKLIST.md</code></div>

<!--
The table sums up the deck. The three looking tools describe one forward pass: what the stream would predict at each layer, which components write the answer, and where heads read from. All three are descriptions; in the terms of CHECKLIST.md, their evidence is associational. DLA is a little special because it is an exact decomposition of the output, but it still says nothing about what would happen if a component were missing.

The last row is the bridge to deck 05. Ablating a component is an intervention: it changes the computation and observes the effect. Even then, a small effect does not prove that the component is unused, because other components may compensate, a topic deck 05 returns to under the name of backup routes.

The core notebook runs every tool on GPT-2 small and recomputes the numbers on these slides. The exercises ask you to apply the logit lens to a prompt of your own, to run DLA for Paris against London, and to find a head whose ablation effect differs from its direct attribution.

Read more: Learn Mechanistic Interpretability has articles on the logit lens and on direct logit attribution (learnmechinterp.com).
-->
