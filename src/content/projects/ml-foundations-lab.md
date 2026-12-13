---
title: "Autograd & Optimization Lab"
summary: "Starter project template: exploring backpropagation, gradient descent variants, and loss landscapes on toy datasets."
date: 2026-12-12
status: "in-progress"
tags: ["autograd", "optimization", "python"]
highlight: "Focus: backprop internals, SGD vs. AdamW, regularization"
featured: true
---

> **Starter Template:** Edit this writeup at `src/content/projects/ml-foundations-lab.md`, or drop a new `.md` / `.mdx` file into `src/content/projects/` to add another project.

## Overview

A set of small, self-contained notebooks and scripts verifying how reverse-mode automatic differentiation and modern optimizers behave on simple nonlinear problems.

## Experiments

1. **Scalar & Tensor Autograd:** Build topological reverse-mode differentiation and validate gradients numerically via finite differences:

   $$
   \frac{\partial f}{\partial x_i} \approx \frac{f(x + \epsilon e_i) - f(x - \epsilon e_i)}{2\epsilon}
   $$

2. **Optimizer Trajectories:** Compare SGD, Momentum, RMSProp, and AdamW on ill-conditioned bowls and saddle points.
3. **Initialization & Normalization:** Visualize activation and gradient variance across depth with and without Kaiming init and LayerNorm.
