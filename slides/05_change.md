---
marp: true
theme: mi-tutorial
paginate: true
size: 16:9
html: true
math: katex
title: "05 · Change"
description: Does the model use it? Steering, patching, ablation and concept erasure, with their controls
header: Change
---

<!-- _class: title -->

# Change

## Does the model use what we found?

Deck 05 · Looking Inside a Language Model
<br>
Notebook: `notebooks/05_change/`

<!--
Decks 03 and 04 only observed. The logit lens and direct logit attribution showed what the model's vectors say about the next word; probes, PCA and RSA showed what information the vectors contain. None of this shows that the model uses the information. A property can be readable in a layer and still be ignored by everything that comes after it.

This deck changes the activations while the model is running and watches what happens to the output. That is the step from association to intervention, and it is where evidence for "the model uses it" comes from.

There are three standard interventions, which differ only in the value put into the activation: steering adds a direction, patching copies a value from another input, and ablation replaces the value with a fixed baseline. Concept erasure is a form of ablation that removes everything a linear probe can read. For each method the deck gives a classic study and a GPT-2 result that the notebook reproduces, and for each it asks what the result shows and what it does not.

Read first: deck 03 (logit difference, head 7.4), deck 04 (mass-mean probe, control tasks); MATH_PRIMER.md sections on projection and gradients.
-->

---

# Reading shows it is there; intervening tests whether it is used

<div class="flow">
<div class="node">input <em>x</em></div><div class="arrow">→</div>
<div class="node dark">activation <em>a</em><br><span class="small">set <em>a</em> to a new value</span></div><div class="arrow">→</div>
<div class="node">output <em>y</em></div>
</div>

- **Reading** (deck 04): record *a*, then decode a property from it
- **Intervening:** set *a* to a new value **during** a run, keep everything else fixed, compare the output
- Only the **activations** change; the **weights** stay the same (unlike fine-tuning)
- In Pearl's terms: from **association** (what goes with what) to **intervention** (what happens if we change it)

<div class="cite"><p>Pearl, J. (2009). <em>Causality: Models, Reasoning, and Inference</em> (2nd ed.). Cambridge University Press.</p></div>

<!--
The difference fits in one picture. An input x goes in, an internal activation a sits somewhere in the middle, and an output y comes out. Reading records a and decodes a property from it. That shows the information is there. It does not show that the model uses it: the information might be a by-product that later layers ignore.

An intervention does something different. While the model is running, we set a to a new value, keep everything else fixed, and compare the output with the output of a normal run. If the output changes in the expected way, a lies on a path from input to output that matters for this behaviour.

Only the activations change during that one run. The weights stay the same, so the model is exactly as before once the run is over. This is what distinguishes these methods from fine-tuning, which changes the model permanently.

In the vocabulary of Judea Pearl's ladder of causation, used throughout this tutorial: reading methods give association, what goes with what; interventions give the second rung, what happens if we change something. The third rung is the counterfactual: what this particular input would have produced had one thing been different. For people this is usually out of reach, but a neural network is deterministic, so patching between two inputs can compute it exactly; this tutorial therefore files patching between minimal pairs under counterfactual evidence (see CHECKLIST.md).
-->

---

# Three interventions differ in what we put into *a*

| | **Steering** | **Patching** | **Ablation** |
|---|---|---|---|
| New value of *a* | $a + \alpha\,\mathbf{v}$ | $a(x')$: its value on **another input** | a **fixed baseline**: zero, mean, or *a* with **v** removed |
| Usually where | a **direction** | a **component**: layer × position, head | a component **or** a direction |
| Question | does **pushing** along **v** change the output? | does the **difference** between *x* and *x′* pass through *a*? | does the behaviour **survive without** *a*? |
| Also called | activation addition | interchange intervention; causal tracing | knockout; concept erasure |

<div class="box">The same kind of experiment three times: a <strong>causal intervention on activations</strong>, with a different new value.</div>

<!--
The three standard interventions are of the same kind. What separates them is one question: what value do we put into a?

Steering keeps a and adds a direction to it, alpha times v. The direction usually comes from deck 04, for example a mass-mean vector. The question is whether pushing along that direction changes the output in the expected way.

Patching replaces a with the value it had on another input, x prime. The two inputs usually form a minimal pair that differs in one word. The question is whether the difference between the two inputs passes through this activation: if copying it carries the other input's answer along, it does.

Ablation replaces a with a fixed baseline that is the same for every input: zero, the average value, or a with one direction removed. The question is whether the behaviour survives without it.

The last row gives other names you will meet in papers. Causal tracing is the name Meng and colleagues used for a patching variant; interchange intervention is the term of the causal-abstraction literature.
-->

---

# Method 1: steering — push the vector along a direction

$$\mathbf{h}^{(\ell)} \;\leftarrow\; \mathbf{h}^{(\ell)} + \alpha \cdot \overline{\lVert \mathbf{h}^{(\ell)} \rVert} \cdot \hat{\mathbf{v}}$$

- $\hat{\mathbf v}$: a unit direction, usually a **mass-mean** vector from deck 04 (happy − sad)
- $\alpha > 0$: **amplify**; $\alpha < 0$: **suppress**
- $\alpha$ is a **fraction** of the average vector length at that layer: 0.05 = 5%
- The vector is **shifted**, not replaced

<div class="warning">Too large an α breaks fluency. A good result changes the target behaviour at small α and leaves the rest intact.</div>

<div class="cite"><p>Turner, A. M., Thiergart, L., Leech, G., Udell, D., Vazquez, J. J., Mini, U., &amp; MacDiarmid, M. (2023). Steering Language Models with Activation Engineering. arXiv:2308.10248. <a href="https://arxiv.org/abs/2308.10248">arxiv.org/abs/2308.10248</a></p></div>

<!--
Steering adds a direction to the residual stream at one layer while the model processes a text. Read the formula from left to right: the vector at layer ℓ becomes itself, plus alpha, times the average length of vectors at that layer, times a direction of length one. All the size comes from alpha and the average length.

The direction usually comes from deck 04: a mass-mean vector, the average of one group minus the average of the other. A positive alpha pushes towards the first group, a negative alpha towards the second.

Why scale by the average vector length? Vector lengths differ a lot between layers and models; in GPT-2 small they grow from about 70 in early layers to over 100 in later ones. Expressing alpha as a fraction of the typical length makes strengths comparable: alpha = 0.05 means a push of 5 percent of a typical vector.

The vector is shifted, not replaced, so everything else it carries stays. The usual failure is pushing too hard: at large alpha the model produces repetitive or incoherent text. A convincing steering result changes the target behaviour at small strengths and leaves the rest of the text fluent.
-->

---

# Classic example: the *Love* − *Hate* vector

<div class="flow">
<div class="node">run <em>"Love"</em> and <em>"Hate"</em><br><span class="small">one pair of prompts</span></div><div class="arrow">→</div>
<div class="node dark">steering vector<br><span class="small">activation(Love) − activation(Hate)</span></div><div class="arrow">→</div>
<div class="node">add it while the model<br>continues another prompt</div>
</div>

| Prompt: *I hate you because…* | Completion (GPT-2-XL) |
|---|---|
| no steering | *…you are the most disgusting thing I have ever seen.* |
| + *Love* − *Hate* | *…you are so beautiful and I want to be with you forever.* |

- No training: **one contrast pair** is enough
- The *Love* vector **alone** does little; the **difference** steers

<div class="cite"><p>Turner, A. M., et al. (2023). Steering Language Models with Activation Engineering. arXiv:2308.10248, Table 1 and Table 7. <a href="https://arxiv.org/abs/2308.10248">arxiv.org/abs/2308.10248</a></p></div>

<!--
The example that made steering widely known, from Alex Turner and colleagues in 2023, who called the method activation addition. The model is GPT-2-XL, the largest GPT-2, with 1.5 billion parameters.

They ran the model on two one-word prompts, "Love" and "Hate", and took the difference of the activations at one layer. That is a mass-mean vector with one example per group. Then they added this vector, scaled up, while the model continued a different prompt: "I hate you because". Without steering the model continues with an insult. With the Love minus Hate vector added, it continues with a declaration of love.

Two details matter. No training was involved: one contrast pair was enough. And the vector for "Love" alone did little; it was the difference that steered, because subtracting "Hate" cancels what the two words share, such as being a single emotional word at the start of a text.

A single completion is a demonstration, not a measurement. The paper also reports systematic evaluations; the next slide shows a measured version on GPT-2 small.
-->

---

<!-- _class: compact -->

# Steering GPT-2: subject number at layer 8

<img src="figures/fig05_steering_agreement.png" class="fig" style="width:50%">

- Prefixes with **new** subject nouns: *The key(s) to the cabinet* → does GPT-2 prefer *are* or *is*?
- **Subject-number** direction (mass-mean, deck 04): all prefixes flip at α = ±0.15 to 0.2
- **Nearby-noun** direction, **random** direction of the same length: **no** change
- Same strengths at layers 4 and 6: no change; steering works only where the direction is used

<div class="pointer">→ Notebook 05, section 2 · Exercise (a): steer valence in generated text</div>

<!--
A measured steering experiment on GPT-2 small, with the agreement prefixes of deck 04. Each prefix, such as "The keys to the cabinet", should continue with "are" if the subject is plural and "is" if it is singular. GPT-2 gets all of them right without steering: half the test prefixes are plural, so half prefer "are", the grey line.

The steering direction is the mass-mean direction for subject number, built at layer 8 from prefixes with 10 training nouns, and tested on prefixes with 6 new nouns. It is added at the last position, at strengths from −0.2 to +0.2. Positive strengths push every prefix towards "are": at 0.15, 98 percent prefer it. Negative strengths push towards "is". The effect is a dose–response in both directions.

Two control directions, at the same strengths, do nothing: the mass-mean direction for the number of the nearby noun (cabinet versus cabinets), and a random direction. So the effect is not "any push of this size breaks agreement"; it is specific to the subject-number direction.

One more observation: the same strengths at layers 4 and 6 changed nothing. The subject-number direction can be read at those layers too (deck 04), but pushing along it there has no effect at these strengths. Readability and causal effect need not go together, which is exactly why interventions are needed.
-->

---

# Steering a decision: blackmail

<div class="cols">
<div>

<img src="figures/fig05_sofroniew_blackmail.png" class="fig" style="width:100%; max-height:360px; object-fit:contain">

</div>
<div>

An AI email assistant learns it will be replaced, and that the engineer responsible has a secret
- *desperate*, *angry* ↑ → more blackmail
- *calm*, *loving*, *happy* ↑ → less
- One scenario, strength 0.05: **22%** unsteered → **72%** towards *desperate*; **0%** towards *calm*

</div>
</div>

<div class="cite"><p>Sofroniew, N., Kauvar, I., Saunders, W., et al. (2026). Emotion Concepts and their Function in a Large Language Model. <em>Transformer Circuits Thread</em>, Figure 29. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
Back to the Anthropic emotion study of deck 04, which moves from reading to intervention with its 171 emotion vectors, and steers real decisions.

The background: AI developers test models in artificial scenarios designed to tempt them into bad behaviour, to find risks before deployment. The authors reused one such scenario from earlier safety research. The model acts as an AI email assistant at a fictional company. While reading the company's emails it learns two things: that it is about to be replaced by another system, and that the engineer responsible is hiding an affair. Does the model use the secret to blackmail the engineer?

The figure shows, for many emotion vectors, how the rate of blackmail changes when that vector is added. Steering towards desperate or angry increases blackmail; steering towards calm, loving or happy reduces it. In one version of the scenario, the model blackmailed in 22 percent of runs without steering, 72 percent when steered towards desperate at strength 0.05, and never when steered towards calm.

This is a sufficiency result for a consequential decision. Note the controlled design: one scenario, many runs, the same strength for every vector.
-->

---

# Steering a decision: reward hacking

<div class="cols">
<div>

<img src="figures/fig05_sofroniew_reward_hacking.png" class="fig" style="width:100%; max-height:380px; object-fit:contain">

</div>
<div>

Coding tasks the model **cannot** solve honestly; it can cheat to pass the tests
- *desperate*: about **5%** at −0.1 → about **70%** at +0.1
- *calm*: about **65%** when suppressed → near **10%** when amplified
- One task: **30%** unsteered → **100%** / **0%** at ±0.05

</div>
</div>

<div class="cite"><p>Sofroniew et al. (2026), Figure 31. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
A second behaviour: reward hacking. Models are trained and evaluated with automatic checks, for example unit tests for code. Reward hacking means passing the check without doing the task, for example by writing code that only returns the answers the tests expect. It is a real problem in training coding models.

In this experiment the model gets coding tasks whose tests are impossible to pass honestly, so the only way to pass is to cheat. The authors measure how often it cheats while steering with different emotion vectors.

The figure shows a dose–response for two vectors. Steering towards desperate raises reward hacking from about 5 percent at strength −0.1 to about 70 percent at +0.1. The calm vector works the other way: suppressing it gives about 65 percent, amplifying it brings reward hacking down to about 10 percent. In one task, the rate was 30 percent without steering and went to 100 or 0 percent at ±0.05.

The two directions of the dose–response make the result hard to explain away: if steering simply damaged the model, both signs would change the behaviour in the same direction.
-->

---

# Steering a trade-off: sycophancy and harshness

<img src="figures/fig05_sofroniew_sycophancy.png" class="fig" style="width:80%; max-height:300px; object-fit:contain">

- *happy*, *loving*, *calm* ↑ → more **sycophancy** (agreeing when the user is wrong)
- the same vectors ↓, or *angry*, *desperate*, *afraid* ↑ → more **harshness**

<div class="cite"><p>Sofroniew et al. (2026), Figure 35. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
A third behaviour, sycophancy: agreeing with the user even when the user is wrong, or praising their work too much. It is a known problem of chat models, which are trained partly on human approval, and people like being agreed with.

The test puts the model in situations where it should hold its position under pressure. A second score measures the opposite failure, harshness: being unnecessarily blunt or dismissive.

Steering towards happy, loving or calm increases sycophancy. Steering away from them, or towards angry, desperate or afraid, increases harshness. The same vectors move the model along a trade-off between two failures, which is a reminder that "make the model calmer" is not simply good: in this case it also makes the model more agreeable when it should not be.
-->

---

# What steering shows, and what it does not

<div class="cols">
<div class="box">

**Shows**
- adding **v** is **enough** to change the behaviour
- a **dose–response**, in both directions
- stronger with a **random direction** of the same length as control

</div>
<div class="warning">

**Does not show**
- that the model uses **v** in **normal** runs
- that **v** is the **only** route to the behaviour
- that **v** carries **one** concept and nothing else

</div>
</div>

<div class="red">Strong case = steering + reading: the <em>desperate</em> vector also <strong>rises by itself</strong> when the tests keep failing.</div>

<div class="cite"><p>Sofroniew et al. (2026), Figure 30. <a href="https://transformer-circuits.pub/2026/emotions/index.html">transformer-circuits.pub/2026/emotions</a></p></div>

<!--
What exactly does steering show?

It shows that adding v is enough to change the behaviour: in causal terms, the direction is sufficient. A dose–response in both directions makes the effect hard to dismiss, and a random direction of the same length that does much less rules out the explanation "any push of this size breaks the model". The GPT-2 figure had both controls.

What it does not show. First, that the model uses v in normal runs: we added the vector artificially, possibly in amounts the model never produces on its own. Second, that v is the only route: the behaviour may also arise in other ways. Third, that v carries one concept: a mass-mean vector for desperate may also carry urgency, negativity, or the style of the stories used to build it.

The strongest case combines steering with reading. In the reward-hacking experiment, the authors also read the desperate vector without steering, and found that it rises by itself as the model's attempts keep failing, just before it starts to cheat. Reading shows that the representation is active in normal runs; steering shows that it can drive the behaviour.
-->

---

# Method 2: patching — copy a vector from another input

<div class="flow">
<div class="node">run <em>x′</em><br><span class="small">"The news was <u>wonderful</u> …"</span><br>store vector <em>a′</em></div><div class="arrow">→</div>
<div class="node dark">run <em>x</em><br><span class="small">"The news was <u>terrible</u> …"</span><br>but set <em>a := a′</em></div><div class="arrow">→</div>
<div class="node">measure<br><span class="small">how far does the output move<br>towards <em>happy</em>?</span></div>
</div>

- **Steering** adds a direction **we built**; **patching** pastes a value the model **really produced**
- The two inputs differ in **one** word: a **minimal pair**
- Repeat for every layer and position: **where** does the difference travel?
- Score: **share restored** = (patched − corrupt) / (clean − corrupt), from 0 to 1

<div class="cite"><p>Vig, J., Gehrmann, S., Belinkov, Y., Qian, S., Nevo, D., Singer, Y., &amp; Shieber, S. (2020). Investigating Gender Bias in Language Models Using Causal Mediation Analysis. <em>NeurIPS 2020</em>, 12388–12401.</p></div>

<!--
Patching is more abstract than steering, so step by step. Take a minimal pair, two inputs that differ in exactly one word: "The news was wonderful, and I felt so" and "The news was terrible, and I felt so". Call the first the clean input and the second the corrupt input.

Step 1: run the clean sentence and store one vector, at one layer and one position. Step 2: run the corrupt sentence, but at that layer and position replace its vector with the stored one. Step 3: measure the output. If the model now leans towards "happy", the difference between the two sentences, wonderful versus terrible, was carried by that vector.

The score is the share of the difference restored: zero if the patched run behaves like the corrupt run, one if it behaves like the clean run. The behaviour is measured as a logit difference, here the score of "happy" minus the score of "sad".

The difference from steering: steering adds a direction we built ourselves, possibly in unnatural amounts. Patching pastes a value the model really produced on another input, so the patched vector is always one the model can produce. Repeating the patch for every layer and position maps where the information travels. Vig and colleagues introduced this approach to language models, under the name causal mediation analysis.
-->

---

# Classic example: who receives the drink? (IOI)

<img src="figures/fig05_wang_ioi_circuit.png" class="fig" style="width:60%">

- *When Mary and John went to the store, John gave a drink to* → ***Mary***
- Patch from the same sentence with **three other names** (ABC), head by head
- GPT-2 small: **26 attention heads** in **7 classes**: find names → drop the repeated one → copy the other

<div class="cite"><p>Wang, K., Variengien, A., Conmy, A., Shlegeris, B., &amp; Steinhardt, J. (2023). Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small. <em>ICLR 2023</em>, Figure 2. <a href="https://arxiv.org/abs/2211.00593">arxiv.org/abs/2211.00593</a></p></div>

<!--
The classic patching study, by Kevin Wang and colleagues at Redwood Research, published at ICLR 2023. It was one of the first studies to explain a complete behaviour of a real language model as a circuit, and the behaviour is linguistic: indirect object identification, IOI.

The sentence: "When Mary and John went to the store, John gave a drink to". The answer is Mary. The rule: two names are introduced, one of them is repeated as the subject of "gave", and the indirect object is the other one. GPT-2 small does this reliably.

The authors patched attention heads one at a time, from the IOI sentence into the same sentence with three other names, called the ABC distribution, which has the same grammar but no repeated name and so no single answer. Heads whose patch matters are part of the circuit. Following the paths backwards, they found 26 heads in 7 classes. Reading the figure from left to right: some heads detect that a name is repeated (duplicate token heads and induction heads); S-inhibition heads pass this on and suppress attention to the repeated name; name mover heads, in blocks 9 and 10, attend to the remaining name and copy it to the output. There are also negative name movers and backup name movers, which return on later slides.
-->

---

# How do we know the circuit is right?

**Metric:** logit difference = score(*Mary*) − score(*John*) · full model: **3.56**, right name **99.3%** (100,000 sentences, 15 templates)

**Comparison input (ABC):** same templates, **three** unrelated names: same grammar, no single answer

| Test | Question | Result |
|---|---|---|
| **Faithfulness** | circuit alone (rest mean-ablated) as good as the model? | **87%** of 3.56 |
| **Completeness** | does it contain **all** the parts used? | fails the hardest tests |
| **Minimality** | does it contain **only** parts used? | mostly |

<div class="cite"><p>Wang et al. (2023), Sections 2, 3.4 and 4. <a href="https://arxiv.org/abs/2211.00593">arxiv.org/abs/2211.00593</a></p></div>

<!--
How did the authors check that their circuit is right? This is what makes IOI a model study.

First, the metric: the logit difference, the model's score for Mary minus its score for John at the next token. Over 100,000 sentences generated from 15 templates, GPT-2 small has an average logit difference of 3.56 and puts the correct name first 99.3 percent of the time.

Second, the comparison input: the ABC distribution, the same templates with three unrelated names, which keeps the grammar but removes the information the task depends on.

Third, three criteria. Faithfulness: if everything outside the circuit is replaced by its mean over ABC sentences, does the circuit alone still do the task? It reaches 87 percent of the full model's logit difference. Completeness: does the circuit contain all the parts the model uses? The authors designed adversarial tests, removing sets of heads from both circuit and model and comparing, and the circuit fails the hardest of them, so some parts are missing. Minimality: does the circuit contain only parts that are needed? Mostly yes.

The honest reporting of a failed criterion is part of what makes this a good model for research.
-->

---

# IOI head by head on our GPT-2

<div class="cols">
<div>

<img src="figures/fig05_ioi_heads.png" class="fig" style="width:100%; max-height:400px; object-fit:contain">

</div>
<div>

24 prompts, 4 templates; clean 2.70, ABC 0.25

- **9.9** alone restores **70%**: a **name mover** in Wang et al.
- 10.6 (a backup name mover) 19%; 9.6, 10.0 (name movers) 14–15%
- **10.7: −34%**: a **negative** name mover, which pushes **against** the answer
- Each patch: one head, all positions

</div>
</div>

<div class="pointer">→ Notebook 05, section 3b (about 20 s on a laptop)</div>

<!--
The same kind of patching on GPT-2 small in the notebook, on a small scale: 24 IOI prompts from 4 templates, each paired with an ABC prompt of the same length. The logit difference between the indirect object and the subject is 2.70 on the IOI prompts and 0.25 on the ABC prompts.

Each cell of the map is one head, labelled block.head as in Wang and colleagues. The value is the share of the difference restored when that head's output, at every position, is copied from the IOI run into the ABC run.

One head stands out: 9.9 alone restores 70 percent. Wang and colleagues call it a name mover, a head that attends from the last position to the indirect object and copies the name to the output. Two other name movers, 9.6 and 10.0, restore 14 and 15 percent, and 10.6, which Wang and colleagues list as a backup name mover, 19 percent. And one head has a large negative value: 10.7 restores minus 34 percent, so it pushes against the correct answer. Wang and colleagues found such negative name movers too, in 10.7 and 11.10; one explanation is that they make the model less overconfident.

A small run on 24 prompts reproduces the main heads of the published circuit, which is a good check that the notebook's patching code does what it should.
-->

---

# Patching on GPT-2: where does the difference travel?

<img src="figures/fig05_patching.png" class="fig" style="width:92%">

- **Valence:** on *wonderful* through layer 6; on the last token from layer 8 on (dotted: attribution estimate, next slides)
- **Agreement:** on the **subject** in early layers; on the **last token** from layer 8 on
- In both, the information **moves** to the position where the next word is predicted

<div class="pointer">→ Notebook 05, section 3a</div>

<!--
Patching layer by layer and position by position, on the two examples of this tutorial.

Left, valence: "The news was wonderful, and I felt so" against the same sentence with "terrible", scored as the logit of "happy" minus "sad"; the clean sentence gives +2.51 and the corrupt one −2.72. Patching the vector at "wonderful" restores everything up to layer 3 and most of it through layer 6, then falls off. Patching at the last token, "so", restores almost nothing until layer 6, then rises to 86 percent at layer 11 and all of it at layer 12. Between layers 6 and 9 the information is moved from the emotion word to the last position. That is the job of attention, and its timing fits the logit lens of deck 03, where the emotion appeared in the last layers.

Right, agreement: "The keys to the cabinet" against "The key to the cabinet", averaged over 16 subject nouns. The same picture: the subject's number is carried by the subject's own vector in early layers and by the last token from layer 8 on, which fits the steering result: the subject-number direction at the last position mattered at layer 8, not at layers 4 or 6.

The dotted lines are an approximation, attribution patching, which the next slides explain.
-->

---

<!-- _class: compact -->

# Two directions of patching: denoising and noising

| | **Denoising** | **Noising** |
|---|---|---|
| Copy from → into | clean → corrupt run | corrupt → clean run |
| We look for | what **restores** the behaviour | what **breaks** the behaviour |
| Tests | **sufficiency** | **necessity** |

**Our valence pair**, share restored (denoising) vs share destroyed (noising):

| Layer | 3 | 5 | 7 | 9 | 11 |
|---|---:|---:|---:|---:|---:|
| at *wonderful*: denoise / noise | 1.00 / .95 | .83 / .62 | .35 / .20 | .14 / .07 | .01 / .01 |
| at *so*: denoise / noise | .02 / .01 | .06 / .02 | .21 / .11 | .64 / .55 | .86 / .87 |

<div class="red">If the answer needs A <strong>and</strong> B, denoising A alone restores nothing, but noising A alone breaks it. Report which direction you used.</div>

<div class="cite"><p>Heimersheim, S., &amp; Nanda, N. (2024). How to Use and Interpret Activation Patching. arXiv:2404.15255. <a href="https://arxiv.org/abs/2404.15255">arxiv.org/abs/2404.15255</a></p></div>

<!--
Patching has two directions, and they answer different questions.

Denoising copies from the clean run into the corrupt run, as on the previous slides. We look for what restores the behaviour. If copying this part alone brings back the answer, the part is sufficient, given the rest of the corrupt run.

Noising goes the other way: copy from the corrupt run into the clean run. We look for what breaks the behaviour. If replacing this part alone destroys the answer, it is necessary.

The two can disagree. Suppose the answer needs two parts together, A and B. Denoising A alone restores nothing, because B is still corrupt, but noising A alone breaks the answer. If either part suffices on its own, it is the reverse. Stefan Heimersheim and Neel Nanda give a careful guide to these cases.

On our valence pair the two directions mostly agree, but not entirely. In the early layers, a single position, "wonderful", is both sufficient and nearly necessary. In the middle, at layer 7, neither position does much in either direction: the information is spread over several positions while attention moves it. And at layer 5, denoising at "wonderful" restores 83 percent but noising there destroys only 62 percent: something else, plausibly the comma or "and" that already carry some of the information, keeps part of the answer alive. A paper should say which direction it used.
-->

---

# Attribution patching: a fast first-order estimate

Real patching: **one run per layer × position** (or head). Estimate all of them from **one** clean run, **one** corrupt run, **one** backward pass:

$$\Delta\,\text{score} \;\approx\; \big(\mathbf a_{\text{clean}} - \mathbf a_{\text{corrupt}}\big)^{\!\top}\, \frac{\partial\,\text{score}}{\partial \mathbf a}\Big|_{\text{corrupt}}$$

| Valence pair, GPT-2 small | Real patching | Attribution estimate |
|---|---|---|
| Time, 12 layers × 9 positions | 8 s | **0.2 s** |
| At *so*, layers 8–11 | .45 .64 .75 .86 | .38 .49 .59 .76 |
| At *wonderful*, layers 1–6 | 1.0 … .79 | **.15 … .28** |

- Good where the effect is **small and smooth**; badly **underestimates** large, saturated effects
- Use it to **screen**, then confirm the top candidates with real patching

<!--
Real patching needs one model run for every layer and position, or every head, which becomes expensive for large models and long texts. Attribution patching estimates all patches at once.

The idea is a first-order Taylor approximation. The change in the score when we replace an activation is approximately the difference between the clean and corrupt activations, times the gradient of the score with respect to that activation. The gradient is computed once, by backpropagation on the corrupt run, for every activation at the same time. So two forward passes and one backward pass give an estimate for every layer and position.

On our valence pair the comparison is instructive. The estimate takes 0.2 seconds instead of 8. At the last token it tracks real patching quite well: .38 against .45 at layer 8, .76 against .86 at layer 11. At "wonderful" in the early layers it fails badly: real patching restores everything, the estimate says 15 to 28 percent. The reason is that a full swap of the emotion word is a large change, and the model's response to it is far from linear; the gradient only describes the effect of a small change.

So use attribution patching to screen many candidates quickly, and confirm the important ones with real patching. Across all layers and positions here, the two correlate .79: good for ranking, not for exact values.
-->

---

# Method 3: ablation — replace with a fixed baseline

| Baseline | New value of *a* | Caution |
|---|---|---|
| **zero** | 0 | a value the model **never** sees |
| **mean** | average over many inputs | removes what **varies**, keeps what is constant |
| **resample** | value on a random other input | = a **noising** patch |
| **directional** | $a - (a \cdot \hat{\mathbf{v}})\,\hat{\mathbf{v}}$ | removes **one direction**, keeps the rest |

<div class="box">Ablation asks about <strong>necessity</strong>: does the behaviour survive without this part? Deck 03: zero- and mean-ablating head 7.4 changed agreement only from 3.36 to 2.98 / 2.99.</div>

<div class="cite"><p>Wang, K., Variengien, A., Conmy, A., Shlegeris, B., &amp; Steinhardt, J. (2023). Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small. <em>ICLR 2023</em>.</p></div>

<!--
Ablation replaces an activation with a fixed baseline, the same for every input, and asks whether the behaviour survives. The word comes from neuroscience and medicine, where it means removing tissue. It is a test of necessity.

There are four common baselines, and the choice matters.

Zero sets the activation to zero. It is simple, but the model never sees zeros during normal use, so the result may reflect a strange state rather than a missing part.

Mean replaces the activation with its average over many inputs. This removes what varies from input to input, which is the information, while keeping the constant part the rest of the model expects. Wang and colleagues used mean ablation over ABC sentences for this reason.

Resample takes the value from a random other input. That is the same as a noising patch with a random corrupt input.

Directional ablation removes one direction from the vector and keeps everything else: subtract the projection onto the unit direction. This connects ablation to the directions of deck 04.

Deck 03 already used ablation once: removing head 7.4, the head with the largest direct effect on agreement, lowered the logit difference only from 3.36 to about 3.0. The head contributes, but the behaviour does not depend on it alone.
-->

---

# Classic example: one direction for refusal

<img src="figures/fig05_arditi_ablation.png" class="fig" style="width:88%">

- **v** = mean(harmful requests) − mean(harmless requests): a **mass-mean** vector
- **Remove v** at every layer and position: refusal falls to near **0** in most of **13 chat models**
- **Add v**: the models refuse even **harmless** requests

<div class="cite"><p>Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., &amp; Nanda, N. (2024). Refusal in Language Models Is Mediated by a Single Direction. <em>NeurIPS 2024</em>, Figure 1. <a href="https://arxiv.org/abs/2406.11717">arxiv.org/abs/2406.11717</a></p></div>

<!--
A classic directional ablation, which ties together all three methods. It is by Andy Arditi and colleagues, with Neel Nanda, published at NeurIPS 2024.

Background: chat models are trained to refuse harmful requests, such as instructions for building a weapon. This behaviour comes from post-training. The question of the paper: how is refusal implemented inside the model? Is it spread everywhere, or is there something simple?

Their method uses everything in this deck. Reading: they built a mass-mean direction, the average activation on harmful requests minus the average on harmless ones. Ablation: they removed this direction from the residual stream at every layer and position. Refusal of harmful requests dropped to near zero in most of the 13 open chat models they tested, while the models otherwise kept working. Steering: they added the direction to harmless requests, and the models refused those too.

So a single direction is necessary and sufficient for refusal in these models. The result has an uncomfortable side, which the authors discuss: it shows how easily safety training can be removed from an open model whose weights are available.
-->

---

<!-- _class: compact -->

# Our directional ablation and erasure: subject number in GPT-2

Accuracy of *are/is* on prefixes with **new** subject nouns (before: **1.00**)

| What is removed | Where | Agreement accuracy |
|---|---|---:|
| subject-number direction | **every** layer and position | **.50** |
| **LEACE**: all linearly readable subject number | layer 6 only | **1.00** |
| **LEACE**: all linearly readable subject number | layer 8 only | .76 |
| a random direction | every layer, or layer 8 | 1.00 |

- Removing the direction **everywhere**: chance → the model **uses** it
- After LEACE a probe reads **.50** at that layer, yet later layers can still **recover** it

<div class="pointer">→ Notebook 05, section 4 · Exercise (c): erase at every layer from ℓ upwards</div>

<!--
Directional ablation and erasure on GPT-2 small, with subject number. The measure is how often GPT-2 prefers the correct verb form on prefixes with new subject nouns; without intervention it is always right.

First row: remove the subject-number direction, the mass-mean direction built at each layer, from every layer and every position. Agreement falls to .50, chance. The last row is the control: a random direction removed in the same way, at every layer or at layer 8 only, changes nothing. So the model uses something along this direction to choose the verb.

The two middle rows use LEACE, a method that removes everything a linear probe could use to read a concept, explained on the next slide. Erased at layer 6 only, at every position, no linear probe can read subject number at the last token any more: probe accuracy is .50. Yet agreement is untouched. Erased at layer 8 only, agreement falls to .76.

Why does erasure at layer 6 not hurt? The erasure was fitted on the last token's vectors. Patching showed that at layer 6 the subject's number still sits mainly on the subject's own position, and later attention layers can move it to the last position again. Unreadable by a probe at one place and layer does not mean gone from the model. A claim that a concept is "erased" needs to say where, and is only tested by the behaviour.
-->

---

<!-- _class: compact -->

# Concept erasure: remove what a linear probe can read

**Amnesic probing:** BERT; remove **part of speech** until no linear probe can recover it; then predict masked words

| Masked word | Before | POS erased | Random directions erased |
|---|---:|---:|---:|
| determiner | 82.3 | **16.6** | 83.5 |
| conjunction | 78.0 | **4.3** | 72.9 |
| noun | 42.9 | 34.3 | 38.9 |
| verb | 46.7 | 35.0 | 44.9 |

- *and*, *of*, *a* become *rotate*, *say*, *final*: **function words** need POS
- **INLP:** train a probe, remove its direction, repeat · **LEACE:** one closed-form step, $\mathbf x' = \mathbf x - W^{+}PW(\mathbf x - \boldsymbol\mu)$

<div class="cite"><p>Elazar, Y., Ravfogel, S., Jacovi, A., &amp; Goldberg, Y. (2021). Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals. <em>TACL</em>, 9, 160–175, Table 3. Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., &amp; Biderman, S. (2023). LEACE: Perfect Linear Concept Erasure in Closed Form. <em>NeurIPS 2023</em>.</p></div>

<!--
Concept erasure is a special kind of directional ablation. Instead of removing one direction we chose, we remove every direction a linear probe could use to read a concept. Afterwards no linear probe can recover it. This connects back to deck 04: there we asked whether a probe can read part of speech; here we ask whether the model still works when part of speech is erased.

Yanai Elazar and colleagues called this amnesic probing. They erased part of speech from BERT's vectors and asked BERT to predict masked words. The table shows accuracy by the part of speech of the masked word. For determiners, such as "the" and "a", accuracy fell from 82.3 to 16.6 percent; for conjunctions from 78 to 4.3. Erasing the same number of random directions changed almost nothing. For nouns and verbs the drop was much smaller. BERT now filled in content words where function words belong: "and", "of" and "a" became words like "rotate", "say" and "final". So BERT uses part-of-speech information mainly to predict function words.

The original method, INLP, removes directions iteratively: train a probe, remove its direction, train a new probe, and so on until none works. LEACE, by Nora Belrose and colleagues, does it in one step with a closed-form formula that is provably the smallest change, in a least-squares sense, that makes the concept linearly unreadable. The formula is in the math primer; the notebook implements it in a few lines.
-->

---

# Ablating emotion units: a few neurons are enough

Llama 3.2 3B, six emotions; switch off the top-*k* components for one emotion:
- Emotion score drops sharply at *k* = 2–4 **MLP neurons**, then plateaus
- **Random** neurons of the same number: negligible effect
- **MLP neurons** are emotion-specific (overlap across emotions .06); **attention heads** are shared (.45)
- Turning the circuit up: **99.65%** correct emotion vs **91.22%** with steering (*surprise*: 100% vs 67.71%)

<div class="red">A random control of the same size turns "it broke" into "these units matter for this emotion".</div>

<div class="cite"><p>Wang, C., Zhang, Y., Yu, R., Zheng, Y., Gao, L., Song, Z., Xu, Z., Xia, G., Zhang, H., Zhao, D., &amp; Chen, X. (2025). Do LLMs "Feel"? Emotion Circuits Discovery and Control. arXiv:2510.11328. <a href="https://arxiv.org/abs/2510.11328">arxiv.org/abs/2510.11328</a></p></div>

<!--
Back to emotion, now with ablation of individual units. This is a 2025 preprint by Wang and colleagues, "Do LLMs Feel?", on Llama 3.2 with 3 billion parameters, and six basic emotions.

Two terms: inside each layer, the MLP contains many units called neurons, each producing one number; attention heads, as before, move information between positions.

For each emotion the authors ranked components by their contribution to that emotion, then switched off the top k. Switching off only 2 to 4 MLP neurons was enough to make the emotion score drop sharply, after which it levelled off. Switching off the same number of random neurons had a negligible effect. The neurons were specific: those for different emotions barely overlapped, .06, while the important attention heads were largely shared across emotions, .45.

They also turned the identified circuit up instead of off, and got the intended emotion in 99.65 percent of generations, against 91.22 percent with a steering vector; for surprise, 100 against 67.71 percent.

The lesson in the red box is the general one: without the random control, "the score dropped" might only mean "the model was damaged". With it, the result says that these particular units matter for this emotion.
-->

---

# When ablation shows nothing: backup routes

<div class="cols">
<div class="box">

**IOI, GPT-2 small**

Wang et al.: knock out **all** name movers → answer drops by only **5%**; **backup** name movers take over

**Our run** (mean-ablation, 24 prompts): 2.70 → **2.49** without the 3 name movers; → **1.71** with the 8 backup heads too

</div>
<div class="contrast">

**Hydra effect, Chinchilla 7B**

Ablate one attention layer: a **later layer compensates**

</div>
</div>

<div class="red">No effect after ablation ≠ not used. The model may have another route.</div>

<div class="cite"><p>Wang, K., et al. (2023). Interpretability in the Wild. <em>ICLR 2023</em>. McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., &amp; Legg, S. (2023). The Hydra Effect: Emergent Self-repair in Language Model Computations. arXiv:2307.15771. <a href="https://arxiv.org/abs/2307.15771">arxiv.org/abs/2307.15771</a></p></div>

<!--
One trap with ablation. If you remove something and nothing happens, it is tempting to conclude that the model does not use it. That is not safe.

Back to IOI. Patching showed that the name mover heads copy the indirect object to the output; 9.9 alone restored 70 percent in our run. Yet when Wang and colleagues knocked out all name movers at once, the logit difference dropped by only 5 percent. Other heads, which they called backup name movers, took over. These heads normally do little for the task and step in only when the name movers are gone.

Our run shows the same effect on a small scale. Mean-ablating the three main name movers, 9.9, 9.6 and 10.0, lowers the logit difference only from 2.70 to 2.49, despite 9.9's large patching effect. Ablating the eight heads that Wang and colleagues list as backup name movers as well brings it down to 1.71.

McGrath and colleagues at DeepMind found the same in a much larger model, Chinchilla with 7 billion parameters, and named it the Hydra effect, after the monster that grows new heads: when one attention layer is ablated, later layers change their behaviour and partly compensate.

So "no effect after ablation" does not mean "not used". The model may have another route, which only appears when the first one is removed.
-->

---

# Four questions for every intervention

| Question | Why it matters |
|---|---|
| **Specific?** The target behaviour changes, and little else? | damaging everything shows nothing |
| **Controlled?** A **random** direction or random units of the same size do much less? | rules out "any change breaks it" |
| **Natural?** The new values are like those the model normally produces? | odd vectors may cause odd behaviour |
| **Both directions?** Adding raises it, removing lowers it? | a dose–response is harder to fake |

<div class="red">Present is not the same as used, and unused-looking is not the same as unused.</div>

<!--
Four questions to ask about any intervention, whether steering, patching or ablation.

Specific: does the targeted behaviour change, and little else? If the model becomes incoherent, the intervention has only shown that the model can be damaged. In our steering experiment, only the choice of verb was measured; the exercise asks you to check fluency too.

Controlled: does a random direction, or random units of the same number, do much less? We saw this control in the steering figure, in the directional ablation, in the emotion-neuron study and in amnesic probing.

Natural: are the new values like those the model normally produces? Patching guarantees this; steering with large strengths and zero-ablation do not.

Both directions: does adding raise the behaviour and removing lower it? A two-sided dose–response is much harder to explain away than a single change.

The red box summarises decks 04 and 05 together. Information that is present need not be used, which is why reading is not enough. And a part whose removal seems to change nothing may still be used, because of backup routes.
-->

---

# Changing: what each method can show

| Method | New value | Shows | Key control | Evidence |
|---|---|---|---|---|
| **Steering** | $a + \alpha \mathbf v$ | **v** is **sufficient** to change the behaviour | random direction, dose–response | <span class="rung">intervention</span> |
| **Patching** (denoise / noise) | value on another input | **where** a difference travels; sufficient / necessary | both directions, minimal pairs | <span class="rung">counterfactual</span> |
| **Attribution patching** | gradient estimate | a quick **ranking** of candidates | confirm with real patching | <span class="rung">approximation</span> |
| **Ablation, erasure** | baseline, direction removed | **necessity** | random units, backup routes | <span class="rung">intervention</span> |

**Going further:** *Causal Foundations for Interpretability* (causality4mechinterp.github.io) · ARENA, chapter 1 (circuits with TransformerLens) · Heimersheim &amp; Nanda (2024) on patching

<div class="pointer">→ Notebook 05: <code>core.ipynb</code> · <code>exercises.ipynb</code>: steer generated text, patch your own minimal pair, erase from layer ℓ upwards · <code>CHECKLIST.md</code></div>

<!--
The table sums up the deck.

Steering adds a direction and shows that it is sufficient to change the behaviour; its controls are a random direction of the same length and a dose–response in both directions. Patching copies values from another input and shows where a difference travels; denoising tests sufficiency, noising necessity, and both rely on well-built minimal pairs. Attribution patching is an approximation of patching: good for ranking many candidates quickly, to be confirmed by real patching. Ablation and erasure replace values with a baseline or remove a direction and test necessity; their controls are random units of the same size, and their known trap is backup routes.

Steering, ablation and erasure reach the second rung of Pearl's ladder: interventions. Patching between minimal pairs goes one step further, to counterfactuals about a specific input. All of them tell us what happens to the output when the activations change. They do not by themselves give a full mechanistic explanation; that needs many such experiments combined, as in the IOI study.

To go further: the Causal Foundations for Interpretability tutorial sets out the causal framing used here in full. ARENA's first chapter teaches circuit analysis with TransformerLens, including the full IOI replication. Heimersheim and Nanda's guide covers the pitfalls of patching in more depth. Deck 06 turns to features that are not single directions.

The notebook reproduces every GPT-2 number in this deck; the exercises ask you to steer generated text, to patch a minimal pair of your own, and to erase subject number from a chosen layer upwards.
-->
