---
title: "Micro-Transformer from Scratch"
summary: "Starter project template: implementing tokenization, causal self-attention, and a small GPT-style training loop in PyTorch."
date: 2026-12-12
status: "learning"
tags: ["pytorch", "transformers", "nlp"]
highlight: "Goal: minimal decoder-only LM with clear ablations"
featured: true
---

> **Starter Template:** Replace or expand this file at `src/content/projects/micro-transformer.md` as you build the project, and add `repoUrl` / `demoUrl` in the frontmatter when ready.

## Motivation

Implementing a decoder-only transformer from scratch—without hiding the core mechanics behind high-level wrappers—is one of the fastest ways to build real intuition for modern LLMs.

## Planned Milestones

- [ ] Byte-pair encoding (BPE) tokenizer from scratch
- [ ] Multi-head causal self-attention + RoPE positional embeddings
- [ ] Training loop with AdamW, cosine learning-rate schedule, and gradient clipping
- [ ] Loss curve tracking & qualitative text generation checkpoints

## Key Equations to Verify

Cross-entropy loss over a sequence of length $T$ with vocabulary size $V$:

$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
$$

Perplexity is simply $\text{PPL} = \exp(\mathcal{L})$, which gives an intuitive measure of how many equally likely next tokens the model is choosing between.
