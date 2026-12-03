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

## 8. Projection onto a direction, and removing it

For a unit vector $\hat{\mathbf v}$ (length 1), the **projection** of $\mathbf h$ onto it is the dot product $\hat{\mathbf v}^{\top}\mathbf h$: how far $\mathbf h$ points along $\hat{\mathbf v}$. A probe's score and a mass-mean "concept reading" are projections. **Removing** the direction subtracts that component and keeps everything at right angles to it:

$$\mathbf h' = \mathbf h - (\hat{\mathbf v}^{\top}\mathbf h)\,\hat{\mathbf v}$$

```python
v = torch.tensor([1.0, 0.0])            # unit direction
h = torch.tensor([3.0, 4.0])
h @ v                                   # 3.0: the projection
h - (h @ v) * v                         # [0, 4]: the direction removed, the rest kept
```

**Steering** adds a multiple of $\hat{\mathbf v}$ instead: $\mathbf h + \alpha\,s\,\hat{\mathbf v}$, with $s$ the typical vector length at that layer. **LEACE** generalises removal to every direction a linear classifier could use, after whitening the data: $\mathbf x' = \mathbf x - W^{+}PW(\mathbf x - \boldsymbol\mu)$, where $W$ whitens, $P$ projects onto the whitened class-mean differences and $W^{+}$ maps back.

*Used in:* [notebook 04](notebooks/04_read/core.ipynb), section 4 (mass-mean probe); [notebook 05](notebooks/05_change/core.ipynb), sections 1 (`add_direction`), 3b (`project_out`) and 4 (`fit_leace`).

## 9. The logistic function and a linear classifier

The **logistic function** $\sigma(z) = 1/(1+e^{-z})$ squeezes any number into the range 0 to 1. A **logistic probe** computes a weighted sum of the activation's numbers and passes it through $\sigma$:

$$P(\text{class 1} \mid \mathbf h) = \sigma(\mathbf w^{\top}\mathbf h + b)$$

Training finds $\mathbf w$ and $b$ that make these probabilities match the labels. The boundary $\mathbf w^{\top}\mathbf h + b = 0$ is a straight line (in 768 dimensions, a flat hyperplane), so the probe can only use information that is **linearly** arranged.

```python
import math
sigma = lambda z: 1 / (1 + math.exp(-z))
sigma(0), sigma(2), sigma(-2)           # 0.5, 0.88, 0.12
```

*Used in:* [notebook 04](notebooks/04_read/core.ipynb), sections 2–3 (`probe_accuracy`).

## 10. Variance and PCA

The **variance** of a set of numbers is the mean squared distance from their mean: how spread out they are. For vectors, the spread differs by direction. **PCA** finds the direction with the largest spread (PC1), then the largest spread at right angles to it (PC2), and so on; each component's *explained variance ratio* is its share of the total spread.

```python
from sklearn.decomposition import PCA
X = np.array([[0, 0], [2, 0.1], [4, -0.1], [6, 0]])     # spread mostly along x
pca = PCA(2).fit(X)
pca.components_[0], pca.explained_variance_ratio_     # ≈ [1, 0], [0.999, 0.001]
```

PCA uses no labels: what a component *means* is found afterwards, by correlating it with known variables, including boring ones such as length.

*Used in:* [notebook 04](notebooks/04_read/core.ipynb), section 5.

## 11. Rank correlation and permutation tests

**Spearman's rank correlation** replaces each value by its rank and computes the ordinary correlation of the ranks. It asks whether two measures put items in the same *order*, which suits distances on different scales (model cosine distance vs perceptual colour distance).

A **permutation test** asks how often chance alone gives a result as large as the real one: shuffle the labels many times and recompute. For two distance matrices over the same items, the **Mantel test** shuffles the item labels of one matrix (rows and columns together), because the pairs are not independent: each item appears in many of them.

```python
from scipy.stats import spearmanr
spearmanr([1, 2, 3, 4], [10, 20, 40, 30]).correlation      # 0.8: one pair out of order
# p-value of a permutation test = (1 + number of shuffles with r >= r_real) / (1 + number of shuffles)
```

*Used in:* [notebook 04](notebooks/04_read/core.ipynb), section 6 (`rsa_score`, `mantel_test`).
