# Checklist: before you write a conclusion

Interpretability results are easy to over-read. Go through these questions before writing any claim about what a model represents or does. Every notebook ends with a table that answers the most important of them.

## 1. What exactly is claimed, and what kind of evidence supports it?

Sort the claim by the strongest kind of evidence behind it:

| Kind of evidence | What it shows | Typical methods |
|---|---|---|
| **Association** | information can be found in the activations; two things go together | probes, PCA, RSA, correlations with behaviour |
| **Intervention** | changing the activations changes the output | steering, ablation, concept erasure |
| **Counterfactual** | what *this* input would have produced had one specific thing been different | activation patching between minimal pairs |

- [ ] Is the claim worded no stronger than its evidence? ("can be read from" ≠ "the model uses" ≠ "the model computes it this way")
- [ ] For an intervention: is the change specific (a random direction or a random component of the same size does not do the same)?
- [ ] Is the rung of **each** intervention stated: steering, ablation and erasure = intervention; patching between minimal pairs = counterfactual?
- [ ] For patching: is it stated whether **denoising** (clean → corrupt, sufficiency) or **noising** (corrupt → clean, necessity) was used?
- [ ] For steering or directional ablation: is there a **random-direction control of the same norm**, at the same layer and strengths?
- [ ] For a null result after ablation: could a **backup route** have compensated?

## 2. Stimuli

- [ ] What is the **minimal difference** between the conditions? Is everything else matched: length, token count, frequency, template?
- [ ] Do any words before the measured position give the answer away (frames that leak the feature)?
- [ ] How many items? Is the result about these items or about a population of items?

## 3. Where and how the activations were measured

- [ ] Model and version
- [ ] Place in the block (residual stream, attention output, MLP output, …)
- [ ] Layer — chosen **before** looking at the results, or all layers reported
- [ ] Position — last token, the word's tokens, mean over the sentence
- [ ] Pooling of multi-token words — and does the result survive the other choice?
- [ ] Centring — which mean (training data only)?

## 4. The measure

- [ ] What is the main measure (accuracy, logit difference, RSA correlation, recovery rate)? Was it fixed in advance?
- [ ] Is it the measure the question needs? (e.g. first-token vs whole-word probability)

## 5. Controls

- [ ] **Positive control:** does the method find something where it should?
- [ ] **Negative control:** what does it find with random labels, random directions, an untrained model, or an unrelated target?
- [ ] **Baseline:** how does a simpler explanation do (word identity, frequency, position, a static word vector)?

## 6. Generalisation

- [ ] Tested on held-out data? Held out by item, by template, by word, by speaker?
- [ ] Does the result hold for another prompt template, another layer, another model?
- [ ] Variation reported: confidence intervals, several random seeds?

## 7. The ceiling of the claim

- [ ] Written as a careful sentence that names the model, the data, the method and the kind of evidence, e.g. *"In GPT-2 small, a direction found by a mass-mean probe at layer 6 orders positive above negative events in *k* of *n* held-out pairs (association)."*
- [ ] What would make the claim false? Was that tested?

---

The kinds of evidence follow the causal framing of the EMNLP 2026 tutorial *Causal Foundations for Interpretability* (Joshi, Mueller, Reizinger & Sridhar; [causality4mechinterp.github.io](https://causality4mechinterp.github.io/)) and Joshi et al. (2026), *Position: Causality is Key for Interpretability Claims to Generalise*, ICML 2026.
