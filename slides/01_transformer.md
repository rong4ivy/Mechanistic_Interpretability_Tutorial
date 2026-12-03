---
marp: true
theme: mi-tutorial
paginate: true
size: 16:9
html: true
math: katex
title: "01 · The Transformer"
description: How a Transformer turns tokens into a next-token probability, and where its activations live
header: The Transformer
---

<!-- _class: title -->

# The Transformer

## From tokens to a next-token probability

Deck 01 · Looking Inside a Language Model
<br>
Notebook: `notebooks/01_transformer/`

<!--
Before we can look inside a language model, we need a map of what is inside. This deck builds that map for the Transformer, the architecture behind GPT-2, Llama, Qwen and essentially every current language model.

We follow one sentence on its way through GPT-2 small: from raw text to token IDs, from IDs to vectors, through twelve blocks of attention and MLP layers, and finally to a probability for every possible next token. At each step we name the pieces and their sizes, because later decks refer to them constantly: "layer 6", "the residual stream", "attention head 9.8", "the unembedding".

Two ideas matter most for the rest of the tutorial. First, the model keeps one running vector per token, the residual stream, and every layer reads from it and adds to it. Second, attention weights alone do not explain what the model does. The deck ends with both.

The notebook for this deck recomputes the model's steps by hand from its weights, compares them with the model's own output, and reproduces the GPT-2 numbers shown on the slides.
-->

---

# A language model predicts the next token

<div class="box">

A **causal language model** gives a probability distribution over the next token, given the preceding context:

$$P_\theta(x_t \mid x_{<t})$$

</div>

*The keys to the cabinet …*

<div class="bars" style="font-size:21px">
<div class="row"><span>GPT-2: <em>are</em></span><div class="track"><div class="fill" style="width:100%"></div></div><b>.330</b></div>
<div class="row"><span>GPT-2: <em>is</em></span><div class="track"><div class="fill" style="width:3.5%"></div></div><b>.012</b></div>
</div>

<!--
Everything in this tutorial rests on one sentence: a causal language model gives a probability distribution over the next token, given everything that came before.

In words, the formula reads "the probability of token x at position t, given all tokens before t". The letter theta stands for the model's parameters, the numbers it learned during training. "Causal" means the model only looks backwards: it predicts the next token from the left context alone.

The example is the agreement case from the introduction. After "The keys to the cabinet", GPT-2 gives "are" a probability of .330 and "is" only .012. The plural verb is about 29 times more likely, even though the noun right before the verb, "cabinet", is singular.

This is an observation about one model and one sentence. It is not yet evidence that the model has a syntactic rule like ours; simple co-occurrence patterns could produce the same preference. Finding out what the model actually does is what the later decks are about. This deck follows the path from the string of words to those two probabilities.
-->

---

<!-- _class: compact -->

# Tokenization: from text to integer IDs

<div class="flow" style="flex-wrap:nowrap; gap:6px; font-size:0.84em">
<div class="node">Raw text<br><span class="small"><em>Hello world</em></span></div><div class="arrow">→</div>
<div class="node">Normalize<br><span class="small">Unicode, case</span></div><div class="arrow">→</div>
<div class="node">Pre-tokenize<br><span class="small">spaces, punctuation</span></div><div class="arrow">→</div>
<div class="node dark">Tokenizer<br><span class="small">vocabulary lookup</span></div><div class="arrow">→</div>
<div class="node">Integer IDs<br><span class="small">15496 · 995</span></div>
</div>

- **Token:** one input unit (word, subword, character, byte); **vocabulary:** all units, fixed **before** training
- The network looks up one **vector** per ID; everything it knows about a token starts there

| GPT-2 | <span class="tok a">hello</span> | <span class="tok a">␣hello</span> | <span class="tok a">Hello</span> | <span class="tok a">HE</span><span class="tok b">LL</span><span class="tok c">O</span> |
|---|---:|---:|---:|---:|
| **IDs** | 31373 | 23748 | 15496 | 13909 · 3069 · 46 |

<!--
The model never sees letters or words. A tokenizer first cuts the text into pieces called tokens and replaces each piece by an integer, its position in a fixed vocabulary. For "Hello world", GPT-2's tokenizer produces 15496 and 995.

The network does not do arithmetic with these integers. It uses each ID to look up a learned vector of numbers, and everything the model knows about a token starts from that vector.

The table shows why this matters in practice. Lowercase "hello", "hello" with a space in front of it, and "Hello" with a capital letter get three completely different IDs, and "HELLO" in capitals is split into three tokens. For the model these are unrelated units until training has linked them.

Two consequences for experiments. A leading space or a capital letter changes which token you are scoring: in GPT-2, " Paris" with a space is a different token from "Paris". And the tokenizer must always be named, because two models with different tokenizers do not even see the same input units.
-->

---

<!-- _class: compact -->

# Tokens often do not match linguistic units

| Word | Morphemes | GPT-2 | Llama 3.1 |
|---|---|---|---|
| *rereading* | re · read · ing | <span class="tok a">re</span><span class="tok b">reading</span> | <span class="tok a">r</span><span class="tok b">ere</span><span class="tok c">ading</span> |
| *unsinkable* | un · sink · able | <span class="tok a">uns</span><span class="tok b">ink</span><span class="tok c">able</span> | <span class="tok a">uns</span><span class="tok b">ink</span><span class="tok c">able</span> |
| *talossamme* (Finnish, "in our house") | talo · ssa · mme | <span class="tok a">tal</span><span class="tok b">oss</span><span class="tok c">am</span><span class="tok a">me</span> | <span class="tok a">tal</span><span class="tok b">oss</span><span class="tok c">am</span><span class="tok a">me</span> |
| *kataba* (romanized Arabic, "he wrote") | root k-t-b + pattern | <span class="tok a">kat</span><span class="tok b">aba</span> | <span class="tok a">k</span><span class="tok b">atab</span><span class="tok c">a</span> |

<div class="contrast">

**Does it matter?** BERT read *superbizarre* as positive: it contains the token <span class="tok a">superb</span>.

</div>

<div class="cite"><p>Hofmann, V., Pierrehumbert, J., &amp; Schütze, H. (2021). Superbizarre Is Not Superb: Derivational Morphology Improves BERT's Interpretation of Complex Words. <em>ACL-IJCNLP 2021</em>, 3594–3608. <a href="https://doi.org/10.18653/v1/2021.acl-long.279">doi.org/10.18653/v1/2021.acl-long.279</a></p></div>

<!--
Tokens are chosen by a statistical procedure that merges frequent character sequences. They often do not line up with the units a linguist would use.

Compare the second column, the morphological analysis, with what GPT-2 and Llama actually do. "Rereading" is re, read, ing; GPT-2 splits it into re plus reading, Llama into r, ere, ading. "Unsinkable" is un, sink, able; both tokenizers give uns, ink, able. The Finnish word "talossamme", "in our house", has the morphemes talo, ssa, mme; the tokens are tal, oss, am, me. The romanized Arabic "kataba", "he wrote", is the hardest case: its root k-t-b is spread across the word, so no continuous piece of the word can isolate it.

Does it matter? Hofmann and colleagues showed that BERT read "superbizarre" as positive, because the word contains the token "superb". A piece that is not a morpheme changed the model's reading. Evidence on whether morphologically informed tokenizers help is mixed, so this is a reason to check tokenization in your own experiments, not a reason to blame every error on it.

For interpretability this has a direct consequence, which the next slide and deck 02 take up: many words are several tokens, so "the vector of a word" is not defined until we decide how to combine them.
-->

---

<!-- _class: compact -->

# How you score a multi-token word can flip a result

GPT-2, surprisal in bits. *Sie stellte die Milch zurück in den …*

| Word | Tokens | First token | Sum of tokens |
|---|---|---:|---:|
| *Kühlschrank* | <span class="tok a">K</span><span class="tok b">ü</span><span class="tok c">h</span><span class="tok a">ls</span><span class="tok b">ch</span><span class="tok c">rank</span> | **6.31** | 38.95 |
| *Keller* | <span class="tok a">Keller</span> | 14.04 | **14.04** |

Lower = less surprising. Different scoring, opposite conclusion.

<div class="warning">Word-level quantities must be defined over <strong>words</strong>, not tokens, and the choice must be reported.</div>

<div class="cite"><p>Giulianelli, M., Malagutti, L., Gastaldi, J. L., DuSell, B., Vieira, T., &amp; Cotterell, R. (2024). On the Proper Treatment of Tokenization in Psycholinguistics. <em>EMNLP 2024</em>, 18556–18572. <a href="https://doi.org/10.18653/v1/2024.emnlp-main.1032">doi.org/10.18653/v1/2024.emnlp-main.1032</a></p></div>

<!--
A small case shows how much the handling of multi-token words matters.

The context is German, "Sie stellte die Milch zurück in den ...", "She put the milk back into the ...", and we compare two continuations: Kühlschrank, fridge, and Keller, cellar. Surprisal is the negative log probability of a word in bits: lower means the model found it less surprising.

GPT-2 splits Kühlschrank into six pieces, while Keller is a single token. If we score only the first token, Kühlschrank wins clearly, 6.31 bits against 14.04. If we add up the surprisal of all its tokens, which is the correct probability of the whole word, Kühlschrank loses, 38.95 against 14.04. Same model, same sentence, opposite conclusion.

The first-token score answers "how expected is the beginning of this word"; the sum answers "how expected is this exact sequence of pieces". Neither is automatically what a study needs. Giulianelli and colleagues argue that word-level quantities should be defined over words, the units readers see, and computed carefully from the token probabilities.

The same problem returns for activations: deck 02 asks how to turn the several token vectors of one word into a single vector, and shows that the choice can change the result.
-->

---

<!-- _class: compact -->

# The problem a Transformer solves: long-distance information

> The **keys** to the cabinet **are** …

| Model | What it can use to predict the verb |
|---|---|
| **n-gram** (2 words) | <span class="tok c">The</span><span class="tok c">keys</span><span class="tok c">to</span><span class="tok n">the</span><span class="tok n">cabinet</span> |
| **Static word vector** | one fixed vector: *bank* identical in *river bank*, *bank account* |
| **Transformer** | <span class="tok n">The</span><span class="tok n">keys</span><span class="tok n">to</span><span class="tok n">the</span><span class="tok n">cabinet</span> and a vector that depends on them |

GPT-2: *are* **29×** more likely than *is*, despite the nearer noun *cabinet*.

<!--
Why do we need a Transformer at all? Because predicting language often needs information from far back in the sentence.

In "The keys to the cabinet are", the verb must agree with "keys", four tokens earlier, not with "cabinet", right next to it. The dark tokens in the table show what each kind of model can use. An n-gram model with a two-word window sees only "the cabinet" and has no way of knowing that the subject is plural. A static word vector, such as word2vec, gives "bank" the same vector in "river bank" and in "bank account": the meaning of a word cannot depend on its context.

A Transformer can use every earlier position, and it builds for each token a vector that depends on the whole context so far. That is how GPT-2 can make "are" 29 times more likely than "is", despite the nearer singular noun.

Two limits. Everything outside the context window is invisible; for GPT-2 that is 1,024 tokens. And this slide shows an ability, not a mechanism: we know that the information reaches the prediction, not how. The rest of the deck shows the machinery that makes it possible.
-->

---

<!-- _class: dense -->

# The whole model at a glance: GPT-2 small

<svg viewBox="0 0 1040 330" style="width:100%">
<defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#1f5f99"/></marker></defs>
<g font-size="15" text-anchor="middle" fill="#1f2933">
<rect x="10" y="130" width="120" height="66" rx="8" fill="#f4f6f9" stroke="#d9dee5"/><text x="70" y="156" font-weight="700">Token IDs</text><text x="70" y="178">5</text>
<rect x="165" y="60" width="150" height="66" rx="8" fill="#e8f1fa" stroke="#1f5f99"/><text x="240" y="86" font-weight="700">Token embedding</text><text x="240" y="108">50,257 × 768</text>
<rect x="165" y="200" width="150" height="66" rx="8" fill="#e8f1fa" stroke="#1f5f99"/><text x="240" y="226" font-weight="700">Position embedding</text><text x="240" y="248">1,024 × 768</text>
<circle cx="350" cy="163" r="17" fill="#fff" stroke="#1f5f99"/><text x="350" y="169" font-size="20">+</text>
<rect x="395" y="20" width="370" height="290" rx="12" fill="#f4f6f9" stroke="#0f2e4c" stroke-dasharray="6 4"/><text x="580" y="46" font-weight="700" fill="#0f2e4c">Transformer block × 12</text>
<rect x="415" y="62" width="165" height="54" rx="6" fill="#0f2e4c"/><text x="497" y="94" fill="#fff" font-weight="700">LayerNorm</text>
<rect x="415" y="128" width="165" height="66" rx="6" fill="#0f2e4c"/><text x="497" y="152" fill="#fff" font-weight="700">Masked attention</text><text x="497" y="172" fill="#fff" font-size="13">12 heads × 64 dims</text>
<rect x="415" y="206" width="165" height="40" rx="6" fill="#fff" stroke="#1f5f99"/><text x="497" y="232" font-weight="700">+ add residual</text>
<rect x="590" y="62" width="165" height="54" rx="6" fill="#0f2e4c"/><text x="672" y="94" fill="#fff" font-weight="700">LayerNorm</text>
<rect x="590" y="128" width="165" height="66" rx="6" fill="#0f2e4c"/><text x="672" y="152" fill="#fff" font-weight="700">MLP</text><text x="672" y="172" fill="#fff" font-size="13">768 → 3,072 → 768</text>
<rect x="590" y="206" width="165" height="40" rx="6" fill="#fff" stroke="#1f5f99"/><text x="672" y="232" font-weight="700">+ add residual</text>
<text x="580" y="284" font-size="14" fill="#6b7785">5 tokens × 768 numbers, throughout</text>
<rect x="800" y="130" width="110" height="66" rx="8" fill="#e8f1fa" stroke="#1f5f99"/><text x="855" y="156" font-weight="700">LayerNorm,</text><text x="855" y="178" font-weight="700">score tokens</text>
<rect x="935" y="130" width="96" height="66" rx="8" fill="#f4f6f9" stroke="#d9dee5"/><text x="983" y="156" font-weight="700">Logits</text><text x="983" y="178">5 × 50,257</text>
</g>
<g stroke="#1f5f99" stroke-width="2.2" fill="none" marker-end="url(#a)">
<path d="M130,150 L165,100"/><path d="M130,176 L165,226"/><path d="M315,100 L338,150"/><path d="M315,226 L338,176"/><path d="M367,163 L395,163"/><path d="M765,163 L800,163"/><path d="M910,163 L935,163"/>
<path d="M415,75 L405,75 L405,226 L415,226"/><path d="M755,75 L761,75 L761,226 L755,226"/><path d="M497,116 L497,128"/><path d="M497,194 L497,206"/><path d="M580,226 L586,226 L586,89 L590,89"/><path d="M672,116 L672,128"/><path d="M672,194 L672,206"/>
</g>
</svg>

**Three stages:** turn tokens into vectors → refine them 12 times → read out next-token scores

<p class="small muted">124,439,808 parameters, 12 layers, 12 heads per layer, context 1,024 tokens.</p>

<!--
This is the whole of GPT-2 small on one slide. Do not try to read every number; follow the path from left to right once.

Five token IDs come in, here for "The keys to the cabinet". Each ID picks a row from the token embedding table, and each position adds a position vector from a second table. Now there are five vectors of 768 numbers each.

Then twelve identical blocks update these vectors in turn. Each block has two parts, attention and an MLP, and each part is preceded by a normalisation step, LayerNorm, and followed by an "add" step that adds its result back to the vector. The shape never changes on the way: five tokens by 768 numbers, from the first block to the last.

At the end, a last LayerNorm is applied and each vector is turned into one score for every token in the vocabulary, all 50,257 of them. This final step is often called the unembedding. The scores are called logits.

So there are three stages: turn tokens into vectors, refine them twelve times, read out next-token scores. The model has about 124 million parameters. Larger models change many details but keep this path. The next slides open each box in this order.
-->

---

<!-- _class: compact -->

# Step 1: tokens and positions become vectors

$$x_i = \text{token embedding}(\text{ID}_i) + \text{position embedding}(i)$$

<div class="cols">
<div>

- **Token embedding:** table, 50,257 rows × 768 numbers
- **Position:** attention takes weighted sums, and sums ignore order

| Scheme | Model |
|---|---|
| fixed sine waves | original Transformer |
| learned table | GPT-2 (limit 1,024) |
| rotation in attention (RoPE) | Llama, Qwen |

</div>
<div>

<img class="fig" src="figures/fig01_position.png" style="width:96%">
<p class="small muted center">Each row: one position's vector. Smooth stripes: nearby positions get similar vectors</p>

</div>
</div>

<!--
Step 1 turns token IDs into vectors.

The token embedding is simply a table with 50,257 rows, one per token, each holding 768 numbers. The ID picks the row. This table alone is about a third of GPT-2's parameters, which is why a larger vocabulary makes a larger model.

Why add positions at all? Because attention, as the next slides show, combines information by taking weighted sums, and a sum does not care about order: "dog bites man" and "man bites dog" would look the same. So order has to be supplied separately.

GPT-2 learns one position vector per position, 1,024 of them, and adds it to the token vector. The heat map shows these position vectors, one row per position. The smooth stripes mean that nearby positions get similar vectors. Because there are only 1,024 rows, GPT-2 cannot process position 1,025.

Note that token and position vectors are added, not placed side by side, so both kinds of information share the same 768 numbers from the very start. This matters when we later read information out of the vectors: position is always mixed in. The original Transformer used fixed sine waves instead of a learned table; Llama and Qwen apply a rotation inside attention, called RoPE.
-->

---

<!-- _class: compact -->

# Step 2: self-attention — each position gathers from earlier ones

<div class="cols">
<div>

> The **keys** to the cabinet **are** …

To predict the verb, the last position needs information from *keys*, not from the nearest noun.

A position takes a **weighted mix** of earlier positions.

</div>
<div class="box">

**Three roles per position**
- **Query:** what am I looking for?
- **Key:** what do I offer?
- **Value:** what do I pass on?

Strong attention where **key matches query**; receive a mix of **values**.

</div>
</div>

<!--
Step 2 is self-attention, the heart of the Transformer and the only place where information moves between positions.

To predict the verb after "the cabinet", the last position needs information from "keys". Self-attention lets each position build a weighted mix of information from the positions before it, including itself.

Each position plays three roles at once. Its query says what it is looking for. Its key says what it offers to others. Its value is what it passes on if someone attends to it. A library search is a useful picture: the query is your search term, the keys are the labels on the books, and the values are the contents you take home.

A position attends strongly to the positions whose keys match its query, and it receives a mix of their values, weighted by how well they matched.

A warning, because the example sentence makes this confusing: the noun "keys" in the sentence has nothing to do with attention keys. Every position has its own query, key and value.

Each layer has several of these attention mechanisms working in parallel, called heads. GPT-2 small has twelve heads in each of its twelve layers, 144 in total, each free to learn its own way of matching queries and keys.
-->

---

<!-- _class: compact -->

# Self-attention in numbers

$$\text{Attention}(Q,K,V)=\text{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}+\text{mask}\Big)V$$

| Step | GPT-2 small | Shape (5 tokens) |
|---|---|---|
| 1. Project to Q, K, V | one matrix, 768 → 2,304 | 5 × 2,304 |
| 2. Split into 12 heads | 3 × 12 × 64 = 2,304 | 12 heads × 5 × 64, for Q, K, V |
| 3. Score: each query vs each key | $QK^\top/\sqrt{64}$, divide by 8 | 12 × 5 × 5 |
| 4. Mask future, softmax | each row sums to 1 | 12 × 5 × 5 |
| 5. Weighted sum of values | weights × V | 12 × 5 × 64 |
| 6. Concatenate, project | 12 × 64 = 768 | 5 × 768 |

<!--
The same idea in numbers. The formula at the top is the standard way to write it; the table shows what it means for five tokens in GPT-2 small. Follow the shapes rather than the algebra.

Step 1: each of the five token vectors is multiplied by one weight matrix that produces a query, a key and a value at once, 3 times 768 is 2,304 numbers. Step 2: these are split into twelve heads with 64 numbers each. Step 3: in every head, every query is compared with every key by a dot product, giving a five-by-five table of scores; the scores are divided by eight, the square root of 64, so that they do not become too extreme. Step 4: the scores above the diagonal, where a position would look at a later one, are masked out, and softmax turns each row into weights that add up to one. Step 5: these weights mix the value vectors. Step 6: the twelve heads' outputs are joined back to 768 numbers and passed through one more matrix.

Two things to notice. The score table grows with the square of the sequence length, which is why long texts are expensive. And at the end of attention we still have vectors, one per position, not word probabilities. The notebook recomputes all six steps by hand from GPT-2's weights and checks the result against the model.
-->

---

<!-- _class: compact -->

# The causal mask in real weights: only look back

<img class="fig" src="figures/fig01_attention.png" style="height:300px">

Row = position attending · column = attended to · blank above the diagonal = masked

<p class="small muted">Mean of 12 heads. The last block puts much weight on <em>The</em>: a pattern, not yet an explanation. BERT has no such mask.</p>

<!--
These are GPT-2's real attention weights for "The keys to the cabinet", averaged over the twelve heads of a layer.

Rows are the positions doing the looking; columns are the positions being looked at. Each row adds up to one. The upper triangle is blank: that is the causal mask. A token can never look at tokens that come after it, which is what makes the model a next-token predictor. Because of the mask, all positions of a training text can be processed at the same time without any position seeing its own future.

BERT and similar models have no such mask and see both sides of every token. That is why a sentence score from BERT is a different quantity from a sentence probability under a causal model, and why methods developed for one kind of model do not always transfer to the other.

In the last layer, much of the weight falls on the very first token, "The". This is a well-known pattern in these models: the first position often serves as a resting place for attention that has nowhere better to go. It is a pattern, not yet an explanation of anything, and the last slides of this deck return to that point. Remember also that this is one map per head per layer: 144 maps for this one sentence.
-->

---

<!-- _class: compact -->

# Step 3: one block — attention, then MLP, each with add and norm

<div class="cols" style="grid-template-columns:1fr 1.1fr">
<div>

$$x \leftarrow x + \text{Attn}(\text{LN}(x))$$
$$x \leftarrow x + \text{MLP}(\text{LN}(x))$$

- LN = LayerNorm
- **Pre-norm** (GPT-2, Llama, Qwen): norm before each sub-layer
- **"Add & Norm"** (original): norm after adding
- GPT-2: 12 such blocks stacked

</div>
<div>

<img class="fig" src="figures/transformer_architecture.png" style="height:420px">

</div>
</div>

<div class="cite"><p>Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &amp; Polosukhin, I. (2017). Attention Is All You Need. <em>NeurIPS 30</em>. Fig. 1, reproduced for teaching.</p></div>

<!--
Step 3 puts attention and the MLP together into one block.

The two equations on the left are the whole block. The current vector x is normalised, passed through attention, and the result is added back to x. Then the same again with the MLP: normalise, transform, add back. GPT-2 stacks twelve such blocks.

GPT-2, Llama and Qwen normalise before each sub-layer, which is called pre-norm. In the original Transformer, shown in the famous diagram on the right, the normalisation came after the adding step, which is why the diagram says "Add & Norm". The original model also had two stacks, an encoder on the left for the input sentence and a decoder on the right for the output, because it was built for translation. GPT models keep only a decoder-like stack and drop the cross-attention in its middle.

What matters for the rest of the tutorial is the "x plus" in both equations. Neither attention nor the MLP replaces the vector; each computes a correction and adds it. That is what makes it possible to record the vector after every block and compare what each part contributed, which is the subject of the next slide and of deck 02.
-->

---

<!-- _class: compact -->

# Residual connections and LayerNorm make depth trainable

<div class="cols">
<div class="box">

**Residual:** $x_{\text{new}}=x+f(x)$

- each layer adds a correction
- the learning signal reaches early layers
- GPT-2: 13 states per position: the **residual stream**

</div>
<div class="contrast">

**LayerNorm:** rescale each vector

- per position, across its 768 numbers
- keeps the scale stable between layers
- 1,536 parameters per norm

</div>
</div>

<div class="red">Most interpretability methods record, read or change the residual stream.</div>

<!--
Two small pieces make deep networks trainable, and one of them defines the main object of this tutorial.

The residual connection means that each layer keeps the old vector and only adds a correction to it: x new equals x plus f of x. Information can therefore flow straight through all the layers, and during training the learning signal can reach the early layers without fading away.

LayerNorm rescales each vector, separately at every position, so that its numbers stay in a workable range from layer to layer. It is tiny: two vectors of 768 numbers, 1,536 parameters per norm.

Because every block only adds to the vector, we can look at the state of every position after every block. In GPT-2 small there are thirteen states per position: the input embedding plus one after each of the twelve blocks. This running vector is called the residual stream. It is a shared workspace that every attention head and every MLP reads from and writes into.

The red box is the link to everything that follows: the logit lens, probes, steering and patching all work on these thirteen states. One caution from the start: the residual stream is a space of 768 numbers in which many kinds of information are mixed together, so we should not expect each of its numbers to have a neat linguistic label.
-->

---

<!-- _class: compact -->

# Step 4: the MLP computes at each position

$$\text{MLP}(x)=W_2\,f(W_1 x)\qquad 768\to 3{,}072\to 768\qquad f:\text{ a non-linearity}$$

<div class="cols" style="grid-template-columns:1fr 1.25fr">
<div>

- **Attention** moves information **between** positions
- **MLP** computes **within** a position; same weights everywhere
- MLPs: the largest share of parameters; attention under a quarter

</div>
<div>

<img class="fig" src="figures/fig01_parameters.png" style="width:100%">

</div>
</div>

<p class="small muted">Total: 124,439,808.</p>

<!--
Step 4 is the MLP, the second half of every block.

Attention moves information between positions. The MLP works within one position: it applies the same transformation to every vector separately, without looking at any other token. It expands the vector from 768 to 3,072 numbers, applies a non-linear function, and compresses it back to 768. The 3,072 intermediate units are what people usually mean by the "neurons" of a Transformer.

The chart shows where GPT-2's parameters are. Attention is the famous part, but it holds under a quarter of the parameters, 22.8 percent. The MLPs hold the largest share, 45.5 percent. The token embedding table holds 31 percent. Position embeddings and LayerNorms are tiny.

So when people speak of "the attention mechanism" as if it were the whole model, remember this chart: most of the computation per token happens in the MLPs.

A common summary says that attention moves information and the MLPs store knowledge, such as facts about entities. That is a useful sketch and has some evidence behind it, but it is not a complete theory of how these models work, and later decks test claims like it rather than assuming them.
-->

---

<!-- _class: compact -->

# Step 5: from the last vector to probabilities

<div class="flow">
<div class="node">final vector at<br>the last position</div><div class="arrow">→</div>
<div class="node dark">one score ("logit")<br>per vocabulary token</div><div class="arrow">→</div>
<div class="node">softmax: scores become<br>probabilities summing to 1</div>
</div>

| Token | Logit | Probability |
|---|---:|---:|
| *are* | −90.77 | .330 |
| *is* | −94.13 | .012 |

Only differences matter: 3.36 → odds $e^{3.36}\approx 29$. **Logit difference** = the standard behavioural measure in later decks.

<p class="small muted">Next token after <em>The keys to the cabinet</em>, GPT-2 small.</p>

<!--
Step 5 turns the final vector into probabilities.

After the last block, the vector at the last position goes through a final LayerNorm and is then multiplied by the unembedding matrix. That gives one score for every token in the vocabulary. These scores are called logits. The softmax function turns them into probabilities that are all positive and add up to one. In GPT-2 the unembedding matrix is the same as the token embedding table, used the other way round; the notebook checks this.

Look at the table. "are" has a logit of minus 90.77, "is" minus 94.13. The absolute values mean nothing, because softmax only cares about differences. The difference here is 3.36, and e to the power 3.36 is about 29: the 29-to-1 odds from the first slide.

This difference of two logits, the logit difference, is the measure used throughout the later decks. It compares exactly the two answers we care about, "are" against "is" or "happy" against "sad", and it is not affected by how the model spreads probability over the other 50,000 tokens. When a later deck says that an intervention "moved the score", it means this number.
-->

---

<!-- _class: compact -->

# Same blueprint, bigger numbers

| Model | Layers | Heads | Width | MLP | Vocabulary | Position |
|---|---:|---:|---:|---:|---:|---|
| Original Transformer, 2017 | 6 + 6 | 8 | 512 | 2,048 | by task | sine waves |
| GPT-2 small, 2019 | 12 | 12 | 768 | 3,072 | 50,257 | learned |
| Llama 3.1 8B, 2024 | 32 | 32 | 4,096 | 14,336 | 128,256 | RoPE |
| Llama 3.1 70B, 2024 | 80 | 64 | 8,192 | 28,672 | 128,256 | RoPE |
| Qwen3 8B, 2025 | 36 | 32 | 4,096 | 12,288 | 151,936 | RoPE |

<p class="small muted">Width: numbers per token. MLP: size of its hidden layer. RoPE: Rotary Position Embedding, rotates Q and K inside attention.</p>

<div class="warning">Closed models (GPT-4 and later): architecture and training data <strong>not disclosed</strong>.</div>

<div class="pointer">→ Notebook 01, section 6: read such numbers from the models' configuration files</div>

<!--
Newer models use the same blueprint with bigger numbers. All rows come from the public configuration files of the models.

The original Transformer of 2017 had six encoder and six decoder layers and a width of 512 numbers per token. GPT-2 small has twelve layers and a width of 768. Llama 3.1 with eight billion parameters has 32 layers and a width of 4,096; its 70-billion version has 80 layers. Qwen3 8B is similar to Llama 8B. The vocabularies keep growing, from about 50,000 tokens in GPT-2 to over 150,000 in Qwen.

What has changed over the years is depth, width, the position scheme, and some tricks that save memory. The basic path, embed, refine with attention and MLP blocks on a residual stream, unembed, has stayed remarkably stable. That is good news for interpretability: methods developed on GPT-2 small can be applied to much larger open models, which the extended notebooks do.

For closed models such as GPT-4 and its successors, architecture and training data are not disclosed. Interpretability methods of the kind taught here need access to the activations, so they can only be applied to open models, or by the companies themselves.
-->

---

<!-- _class: compact -->

# See it live: Transformer Explainer

<div class="activity">

[poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/) · GPT-2 small, running in your browser

1. Type *The keys to the cabinet*: how many tokens?
2. Find the token and position embeddings.
3. Open the attention block: find Q, K, V and the mask.
4. Move the temperature slider: what happens to *are*?

</div>

<div class="cite"><p>Cho, A., Kim, G. C., Karpekov, A., Helbling, A., Wang, Z. J., Lee, S., Hoover, B., &amp; Chau, D. H. (2025). Transformer Explainer: Interactive Learning of Text-Generative Models. <em>AAAI 2025</em>, 39(28), 29625–29627. <a href="https://doi.org/10.1609/aaai.v39i28.35347">doi.org/10.1609/aaai.v39i28.35347</a></p></div>

<!--
Transformer Explainer is an interactive web page that runs GPT-2 small in your browser and shows every step of this deck as an animated diagram. It is the quickest way to connect the slides with a working model, and it needs no installation.

Try the four tasks in the box. Type "The keys to the cabinet" and count the tokens. Find where the token embeddings and position embeddings are added. Open the attention block and find the queries, keys and values, and the mask that hides the future. Then move the temperature slider and watch the probability of "are".

The last task shows something worth remembering. Temperature divides the logits by a number before the softmax. The logits themselves do not change; only the distribution used for sampling becomes sharper or flatter. When a paper reports generated text, the decoding settings, such as temperature, are part of the method.

If the page does not load, the diagram on the "whole model at a glance" slide shows the same path, and the notebook for this deck walks through each step with real numbers.
-->

---

<!-- _class: compact -->

# Attention weights are not an explanation

Last position (*cabinet*), last block, mean of 12 heads:

| The | keys | to | the | cabinet |
|---:|---:|---:|---:|---:|
| **.70** | .13 | .06 | .07 | .04 |

- Most weight on *The*; one single head puts .61 on *keys*
- Many heads and layers mix information; which one counts?

<div class="warning">Whether a model <strong>uses</strong> information must be tested by <strong>changing</strong> it. Attention maps generate hypotheses. → Deck 05</div>

<!--
Attention maps are easy to draw and tempting to read as explanations. The numbers on this slide show why that is risky.

At the last position, "cabinet", in the last layer, averaged over the twelve heads, 70 percent of the attention goes to "The" and only 13 percent to "keys". Yet one single head in that layer puts 61 percent of its weight on "keys". Which of these is "the explanation" for the plural verb: the average, or that one head? And what about the eleven other layers, each with its own twelve heads?

That is the core problem. Information is mixed across many heads and layers, carried along in the residual stream and transformed by the MLPs. An attention weight tells you where a head looked; it does not tell you what was passed on, whether it mattered, or whether other routes would have delivered the same information anyway.

What would make a claim stronger is an intervention: change something and see whether the prediction changes. For example, switch off that one head, or copy the vector of "keys" from a sentence with a singular subject, and measure the logit difference between "are" and "is". Deck 05 teaches exactly these methods. Until then, treat attention maps as a source of hypotheses, not as evidence.
-->

---

<!-- _class: compact -->

# The residual stream: a shared workspace

<div class="flow" style="flex-wrap:nowrap; gap:4px; font-size:0.74em">
<div class="node">token<br><span class="small"><em>keys</em></span></div><div class="arrow">→</div>
<div class="node dark">embed<br><span class="small">768 numbers</span></div><div class="arrow">→</div>
<div class="node">+ attention<br><span class="small">from other tokens</span></div><div class="arrow">→</div>
<div class="node">+ MLP<br><span class="small">within this token</span></div><div class="arrow">→</div>
<div class="node">… × 12 blocks …</div><div class="arrow">→</div>
<div class="node dark">unembed<br><span class="small">50,257 scores</span></div>
</div>

- Each token's vector travels **up** the model: the running vector is the **residual stream**
- Every block **reads** the vector and **adds** its result back: nothing is overwritten
- **Attention** moves information **between** tokens; the **MLP** works **within** one token
- Every block leaves a vector behind: **13 states per token** to record, read and change

<div class="pointer">→ Notebook 01 rebuilds one block by hand · Deck 02: how to record these states</div>

<!--
This slide collects the picture that the rest of the tutorial relies on.

Imagine a highway running from the bottom of the model to the top, with one lane for each token. A token, here "keys", enters as its embedding, 768 numbers, and travels up the highway through twelve blocks.

At every block two things happen. First, attention: the vector pulls in information from earlier tokens. This is the only place where information moves between lanes. Second, the MLP: a small network transforms this one vector on its own. Both write their results by adding them to the vector, so nothing is ever overwritten; each block contributes something to the stream.

At the top, the unembedding turns the final vector into a score for every one of the 50,257 tokens in the vocabulary, and those scores become the probabilities for the next token.

The consequence for interpretability: every block leaves a vector behind, so for every token there are thirteen states we can record. Deck 02 explains exactly how to record them and which decisions that involves. Decks 03 to 05 then look at them, read information out of them, and change them while the model runs.
-->

---

# Summary

- A causal language model gives $P(x_t \mid x_{<t})$; text first becomes **tokens**, which need not match words
- GPT-2 small: **embed** (token + position) → **12 blocks** of attention + MLP → **unembed** to logits
- **Attention** moves information between positions under a **causal mask**; the **MLP** computes within a position
- Each block **adds** to the **residual stream**: 13 states per token
- **Logit difference** between two answers is the behavioural measure used throughout
- Attention maps suggest hypotheses; only **interventions** test them

<div class="pointer">→ Notebook 01: <code>core.ipynb</code> recomputes every step from GPT-2's weights; <code>exercises.ipynb</code> finds a previous-token head</div>

<!--
The deck in six lines.

A causal language model gives a probability for the next token given the tokens before it, and the tokens it works with are pieces produced by a tokenizer, which often do not match words or morphemes.

GPT-2 small embeds each token by adding a token vector and a position vector, refines these vectors in twelve blocks, and finally turns the last vector into a score for every vocabulary token.

Inside each block, attention moves information between positions, but only from earlier to later positions because of the causal mask, and the MLP transforms each position separately.

Every block adds its result to the residual stream, so each token has thirteen recorded states, the main object of the following decks.

The difference between the logits of two answers, such as "are" and "is", is the measure of behaviour we use throughout.

And attention maps can suggest where to look, but whether the model uses some information can only be tested by changing it.

The core notebook for this deck recomputes each of these steps by hand from GPT-2's weights and checks the GPT-2 numbers on these slides against the model; the exercises ask you to find an attention head with a simple job of its own.
-->
