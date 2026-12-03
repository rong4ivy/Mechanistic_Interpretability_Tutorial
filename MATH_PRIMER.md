# Math primer

The tutorial needs only a handful of ideas from linear algebra and probability. Each section below fits on one screen, has a tiny worked example, and says where the idea is used. Run the examples in any Python session with `import torch`.

## 1. Vectors

A **vector** is a list of numbers. In GPT-2 small, every token at every layer is represented by a vector of 768 numbers. We picture a vector as an arrow from the origin to a point; with 768 numbers the space has 768 directions, which we cannot draw but can compute with exactly as with 2 or 3.

```python
v = torch.tensor([3.0, 4.0])
v.norm()          # length: sqrt(3² + 4²) = 5.0
```

Adding two vectors adds them number by number; multiplying by a number scales the arrow. Both operations are everywhere in a Transformer: the residual stream is a running **sum** of vectors (unit 01).

*Used in:* [notebook 01](notebooks/01_transformer/core.ipynb), section 2 (token + position embedding).

## 2. Dot product

The **dot product** multiplies two vectors number by number and adds the results. It is large when the vectors point the same way, zero when they are at right angles, and negative when they point in opposite directions.

```python
a, b = torch.tensor([1.0, 2.0]), torch.tensor([3.0, -1.0])
a @ b             # 1·3 + 2·(−1) = 1.0
```

Attention scores are dot products between a query and each key (unit 01). Reading a value along a direction, as probes and the logit lens do, is a dot product with that direction (units 03–04).

*Used in:* [notebook 01](notebooks/01_transformer/core.ipynb), section 3 (`q @ k.T`).

## 3. Cosine similarity

The dot product also grows with the vectors' lengths. **Cosine similarity** divides the lengths out, so it measures only direction: 1 = same direction, 0 = unrelated, −1 = opposite.

```python
a, b = torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])
(a @ b) / (a.norm() * b.norm())      # 1 / √2 ≈ 0.71 (45 degrees apart)
```

*Used in:* [notebook 02](notebooks/02_activations/core.ipynb), sections 4–5 (`cosine_matrix`).

## 4. Matrix product

A **matrix** is a table of numbers. Multiplying a vector by a matrix produces a new vector: each output number is the dot product of the input with one column of the matrix. This is how every layer of a Transformer transforms vectors; a matrix with 768 rows and 2,304 columns turns a 768-number vector into a 2,304-number vector.

```python
x = torch.tensor([1.0, 2.0])                  # 2 numbers
W = torch.tensor([[1.0, 0.0, 2.0],
                  [0.0, 1.0, 1.0]])           # 2 × 3
x @ W                                          # [1, 2, 4]: 3 numbers
```

The **shape** rule: `[n] @ [n, m] → [m]`. Most bugs in interpretability code are shape mismatches, so print shapes often.

*Used in:* [notebook 01](notebooks/01_transformer/core.ipynb), sections 3 and 5 (`c_attn`, unembedding).

## 5. Softmax, logits and probabilities

A model outputs one score per vocabulary token, called a **logit**. **Softmax** turns scores into probabilities: exponentiate each score, then divide by the sum, so all are positive and add up to 1.

```python
logits = torch.tensor([2.0, 1.0, 0.0])
logits.softmax(-1)      # [0.665, 0.245, 0.090]
```

Adding the same number to every logit does not change the probabilities: only **differences** between logits matter.

*Used in:* [notebook 01](notebooks/01_transformer/core.ipynb), section 5; attention weights (section 3) are also a softmax.

## 6. Log-probabilities and the logit difference

Probabilities of single words are often tiny, so we work with their logarithms. The **log-probability** of a token is `log p`; **surprisal** is `−log₂ p`, in bits. The **logit difference** between two answers *a* and *b* equals the log of their probability ratio:

  logit(a) − logit(b) = log( p(a) / p(b) )

In unit 01, *are* has a logit 3.36 higher than *is*, so *are* is e^3.36 ≈ 29 times more likely. The logit difference is the behavioural measure in all later units: it compares exactly two answers and ignores the rest of the vocabulary.

*Used in:* [notebook 01](notebooks/01_transformer/core.ipynb), section 5 (`logit_diff`).

## 7. Mean-centring

Subtracting the **mean vector** of a set of vectors from each of them removes what they all share and leaves what differs between them. Language-model vectors share a large common direction, so cosine similarities between raw vectors are all high; after centring they spread out.

```python
X = torch.tensor([[10.0, 1.0], [10.0, -1.0]])
X - X.mean(0)           # [[0, 1], [0, -1]]: the shared 10 is gone, the vectors are now opposite
```

Which mean is subtracted matters: in probing (unit 04) it must come from the training data only.

*Used in:* [notebook 02](notebooks/02_activations/core.ipynb), section 5 (`center`).
