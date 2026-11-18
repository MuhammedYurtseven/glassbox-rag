Week 1 - Transformers and Attention

The transformer (Vaswani et al., 2017, "Attention Is All You Need") replaced recurrence with attention. Every token can look at every other token in a single step, so training parallelizes across the sequence and long-range dependencies no longer have to pass through many recurrent steps.

Self-attention: each token is projected into a query (Q), a key (K) and a value (V) vector. The attention weights are softmax(QK^T / sqrt(d_k)), and the output is the weighted sum of the values. Dividing by sqrt(d_k) keeps the dot products from growing with the dimension; large dot products would push the softmax into regions with tiny gradients.

Multi-head attention runs several attention operations in parallel with different learned projections, so different heads can specialize, for example in syntax or in coreference.

Attention by itself ignores word order, so positional information is added to the token embeddings: sinusoidal encodings in the original paper, learned or rotary position embeddings (RoPE) in most modern models.

A transformer block combines attention with a position-wise feed-forward network, residual connections and layer normalization.

Three families:
- Encoder-only models (BERT) see the whole input at once and suit classification and embeddings.
- Decoder-only models (GPT) use a causal mask, so each token can only attend to earlier tokens. This makes them natural text generators.
- Encoder-decoder models (T5, BART) suit translation and summarization.

Cost: self-attention is quadratic in sequence length, O(n^2) in time and memory. This is the main obstacle to very long contexts.
