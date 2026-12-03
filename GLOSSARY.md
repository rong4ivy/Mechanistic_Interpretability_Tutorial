# Glossary

Short definitions of the terms used in the tutorial, with the unit where each first appears. Later units add their own terms here.

**Activation** — a number the model computes for one particular input while it runs, as opposed to a weight, which is fixed after training. *(00)*

**Anisotropy** — the tendency of a language model's vectors to share a large common direction, so that raw cosine similarities are all high. Removed by mean-centring. *(02)*

**Attention** — the part of each Transformer block that lets a position gather information from earlier positions, by comparing its query with their keys and mixing their values. *(01)*

**Attention head** — one of several attention mechanisms working in parallel in a layer, each with its own query, key and value matrices. GPT-2 small has 12 per layer, 144 in total. *(01)*

**Attention pattern** — the table of attention weights of one head: for each position, how much it attends to each earlier position. Each row sums to 1. *(01)*

**Batch, padding** — running several texts at once; shorter texts are filled up with filler tokens (padding), marked by the attention mask. *(02)*

**Behaviour** — what the model outputs: logits, probabilities or text. In this tutorial usually summarised by a logit difference. *(02)*

**Carrier sentence (frame)** — a sentence with a slot, such as *This is my ___*, into which a word is placed to obtain its vector in context. *(02)*

**Causal language model** — a model that predicts each token from the tokens before it only. GPT-2, Llama and Qwen are causal; BERT is not. *(01)*

**Causal mask** — the part of attention that stops a position from attending to later positions. *(01)*

**Circuit** — a chain of model components that together compute something specific, like a small algorithm inside the model. *(00)*

**Component** — a part of the network that computes activations: a layer, an attention head, an MLP, a neuron. *(00)*

**Cosine similarity** — the dot product of two vectors divided by their lengths; 1 = same direction, 0 = unrelated, −1 = opposite. See [MATH_PRIMER.md](MATH_PRIMER.md#3-cosine-similarity). *(02)*

**Embedding** — the vector the model looks up for a token ID (token embedding) or a position (position embedding). Their sum is the first state of the residual stream. *(01)*

**Feature** — a meaningful pattern in the activations, for example a direction that is strong whenever the text is about something frightening. *(00)*

**Forward pass** — one run of the model on an input, from tokens to logits. *(02)*

**Hidden states** — Hugging Face's name for the residual-stream states; GPT-2 small returns 13 per token. The last one already includes the final LayerNorm. *(02)*

**Hook** — a small function attached to a module that is called every time the module finishes; used to record or change its output. *(02)*

**Intervention** — changing activations while the model runs and observing the effect on its output; the kind of evidence that can show the model *uses* some information. *(00)*

**Layer, block** — one of the repeated units of a Transformer, containing attention and an MLP. GPT-2 small has 12. In code the blocks are numbered from 0 (`h[0]` … `h[11]`). "Layer ℓ" in this tutorial means the residual stream after the first ℓ blocks, `hidden_states[ℓ]`: layer 0 is the embedding, layer 12 the final state. *(01)*

**LayerNorm** — a step that rescales each vector so that its numbers stay in a workable range; applied before attention and the MLP in each block, and once at the end. *(01)*

**Logit** — the score the model gives one vocabulary token before softmax turns scores into probabilities. *(01)*

**Logit difference** — the logit of one answer minus the logit of another, e.g. *are* minus *is*; equals the log of their probability ratio. The main behavioural measure. *(01)*

**Logit lens** — reading a middle layer's state as if it were the last one: apply the final LayerNorm and the unembedding, and see which token it would predict. *(02, developed in 03)*

**Mean-centring** — subtracting the mean vector of a set of vectors from each of them. *(02)*

**Mechanistic interpretability** — explaining how a neural network produces its output by studying the computations inside it. *(00)*

**MLP** — the second half of each block: a small network applied to every position separately (768 → 3,072 → 768 in GPT-2 small). Its 3,072 intermediate units are the "neurons". *(01)*

**Parameters, weights** — the numbers learned during training; fixed afterwards. GPT-2 small has 124,439,808. *(01)*

**Pooling** — combining the vectors of a word's several tokens into one vector, e.g. their mean or the last one. *(02)*

**Position embedding** — the vector added to a token's embedding to tell the model its position. GPT-2 learns one per position, up to 1,024. *(01)*

**Query, key, value** — the three vectors each position computes in attention: what it looks for, what it offers, and what it passes on. *(01)*

**Residual stream** — the running vector of each token that every block reads from and adds to; the main object of interpretability methods. *(01)*

**Softmax** — the function that turns scores into probabilities that are positive and sum to 1. See [MATH_PRIMER.md](MATH_PRIMER.md#5-softmax-logits-and-probabilities). *(01)*

**Surprisal** — the negative log probability of a token or word, in bits; lower means less surprising. *(01)*

**Token, tokenizer, vocabulary** — the input units of a model (words, pieces of words, bytes), the program that cuts text into them, and the fixed set of all units. *(01)*

**Unembedding** — the final matrix that turns the last vector into one logit per vocabulary token. In GPT-2 it is the token-embedding table used the other way round. *(01)*
