Week 2 - Large Language Models

Pretraining: a decoder-only transformer is trained to predict the next token on a very large text corpus. The loss is the cross-entropy of the next token. No labels are needed, which is why this is called self-supervised learning.

Tokenization: text is split into subword units, typically with byte-pair encoding (BPE). Frequent words become single tokens and rare words are split into pieces, so the vocabulary stays fixed while any string can still be encoded.

Scaling laws (Kaplan et al., 2020): test loss falls as a smooth power law in model size, dataset size and compute. The Chinchilla study (Hoffmann et al., 2022) showed that for a fixed compute budget, parameters and training tokens should grow roughly in proportion, at about 20 tokens per parameter. Many earlier large models were undertrained.

In-context learning: GPT-3 (Brown et al., 2020) showed that a large model can perform a new task from a few examples written in the prompt, without any gradient update. Zero-shot, one-shot and few-shot refer to the number of examples given.

Chain-of-thought prompting (Wei et al., 2022) asks the model to write intermediate reasoning steps before the final answer. It substantially improves multi-step arithmetic and reasoning in sufficiently large models.

Decoding:
- Greedy decoding always picks the most likely next token.
- Temperature rescales the distribution; a lower temperature makes the output more deterministic.
- Top-k and nucleus (top-p) sampling restrict sampling to the most probable tokens.

Limitations: the model's knowledge is frozen at training time, it cannot say where a fact came from, and it can produce fluent but false statements, known as hallucinations.
