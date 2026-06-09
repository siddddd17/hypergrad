# OmniGrad — Feature Roadmap

> A zero-dependency, dual-mode automatic differentiation engine and miniature tensor runtime engineered from first principles. Moving beyond basic scalar implementations, OmniGrad features a unified graph architecture supporting both **Reverse-Mode AD** (Backpropagation) and **Forward-Mode AD** (via Dual Numbers), verified with a 10,000-trial property-based differential fuzzer against PyTorch.

---

## How OmniGrad Graduates from Standard Clones

| Feature | Description |
|---|---|
| **Gradient Accumulation Fix** | Resolves the silent gradient-clobbering bug present in typical toy implementations during non-linear node branching by strictly enforcing additive accumulation (`+=`) across all operators. |
| **Dual-Mode Architecture** | Implements Forward-Mode AD using Dual Numbers alongside Reverse-Mode AD to evaluate both Jacobian-Vector Products (JVPs) and Vector-Jacobian Products (VJPs). |
| **Higher-Order Gradients** | Records the operations of the backward pass directly onto the computational tape, unlocking native computation of arbitrary higher-order derivatives (Hessians). |
| **Vectorized Tensor Runtime** | Extends raw scalar math into multidimensional spaces with automated, broadcasting-aware shape reduction and a dedicated `einsum` primitive operator. |
| **Production-Grade Rigor** | Replaces basic testing with a 10k-run randomized differential fuzzer and memory-conscious gradient checkpointing. |

---

## Core Architecture & Feature Roadmap

### Phase 1 — Foundations, Correction & Absolute Rigor

#### 1.1 Mathematical Robustness & API Guardrails

- [ ] Correct the `_backward` routine of non-linear primitives (e.g., `tanh`, `relu`) from absolute assignment (`=`) to additive accumulation (`+=`) to maintain chain-rule integrity across multi-branched nodes.
- [ ] Implement complete magic methods for right-hand operations and division signatures: `__rsub__`, `__rtruediv__`, and `__neg__`.
- [ ] Introduce rigorous API validation to catch runtime mathematical violations (e.g., division by zero or fractional powers applied to negative bases) with explicit exception mapping.

#### 1.2 10k-Trial Differential Fuzzing Pipeline

- [ ] Build an automated verification harness (`gradcheck`) that dynamically compiles random computational expression trees with varying arity and depths ranging from 5 to 15 layers.
- [ ] Execute concurrent forward and backward evaluations across both `omnigrad` and `torch.autograd`.
- [ ] Assert that all final forward values and leaf gradients match PyTorch thresholds to a numerical tolerance of `1e-6` across 10,000 continuous random trials.

---

### Phase 2 — Vectorization & Advanced Optimization

#### 2.1 Broadcasting-Aware Tensor Engine

- [ ] Construct a multidimensional `Tensor` abstraction wrapping underlying NumPy arrays while seamlessly preserving graph tracking tape capabilities.
- [ ] Architect a broadcasting-aware backward pass that calculates axis dimension expansions and automatically reduces gradients using `.sum()` operations across expanded dimensions to match original input matrix footprints.
- [ ] Implement optimized vectorized implementations for element-wise addition, subtraction, powers, and true matrix multiplication (`matmul`).

#### 2.2 Advanced Optimizer Suite

- [ ] Implement a decoupled `Optimizer` tracking system keeping state across iterative updates.
- [ ] **Supported Algorithms:**
  - [ ] **SGD** with custom momentum coefficients.
  - [ ] **Adam** tracking moving averages of first moments (momentum) and second moments (unbiased variance).
  - [ ] **AdamW** featuring completely decoupled weight decay regularization (avoiding standard L2 regularization applied directly to gradients).
- [ ] Integrate training utilities including a cosine learning rate scheduler with linear warmup steps and explicit gradient clipping bounds.

---

### Phase 3 — Modern Deep Learning Runtime

#### 3.1 The Primitive `einsum` Operator

- [ ] Implement Einstein Summation (`einsum`) as a primary differentiable graph node.
- [ ] Utilize string index notation (e.g., `"bij,bjk->bik"`) to gracefully handle transposes, batch matrix multiplications, and inner/outer tensor products within a single unified backward rule.
- [ ] Eliminate loop overhead during attention weight calculations by computing gradients directly from specified index strings.

#### 3.2 2-Layer Self-Attention Block Training

- [ ] Combine the Tensor engine, `einsum` operator, and AdamW optimizer to construct a fully functional Scaled Dot-Product Self-Attention mechanism from scratch.
- [ ] Build custom primitives for `LayerNormalization` and `GeLU` activation layers.
- [ ] Train the entire block to convergence on a character-level sequence classification or string-reversal task, verifying that the loss trajectory exactly traces an identical PyTorch baseline model.

---

### Phase 4 — Frontier Research & Systems Flair

#### 4.1 Forward-Mode AD (Dual Numbers)

- [ ] Implement a standalone `Dual` class modeling numbers as `a + bε` where `ε² = 0`.
- [ ] Evaluate Jacobian-Vector Products (JVPs) instantly during a single forward pass, carrying exact derivative tracks directly alongside the value evaluations.
- [ ] Provide an extensive architectural analysis contrasting the efficiency spaces of Forward-mode (optimal for functions where outputs outnumber inputs) and Reverse-mode (optimal for standard neural network scalar loss optimizations).

#### 4.2 Higher-Order Gradient Tracking (Hessians)

- [ ] Upgrade internal backward mechanics so that gradient updates produce dynamic graph nodes rather than static float values.
- [ ] Record the backward tracking execution itself directly onto the computational tape to enable recursive derivation loops.
- [ ] Compute exact second-order derivative profiles (Hessians) and cross-verify values against `torch.autograd.functional.hessian`.

#### 4.3 Memory Optimization: Gradient Checkpointing

- [ ] Design a context-managed `checkpoint()` wrapper that purposely drops intermediate activation states across chosen computational sub-graphs during forward execution.
- [ ] Intercept the backward pass to dynamically recompute dropped states on-the-fly right before their respective local derivative blocks run.
- [ ] Document and profile metrics mapping peak memory savings against the slight computational time overhead.

---

## Suggested Repository Layout

```
omnigrad/
│
├── omnigrad/
│   ├── __init__.py
│   ├── engine.py          # Core Value class, Reverse-Mode & Forward-Mode (Dual) logic
│   ├── tensor.py          # Vectorized Tensor implementation with broadcasting & einsum
│   ├── nn.py              # LayerNorm, GeLU, Linear, and Self-Attention modules
│   └── optim.py           # AdamW, SGD, and Learning Rate Schedulers
│
├── tests/
│   ├── __init__.py
│   ├── test_bugfix.py     # Specific tests for node branching gradient accumulation
│   └── test_fuzzer.py     # 10k random differential fuzzing harness against PyTorch
│
├── examples/
│   └── train_attention.py # Training loop for the 2-layer self-attention task
│
├── .github/workflows/
│   └── ci.yml             # Automated GitHub Actions running test suites on every push
│
├── README.md
└── pyproject.toml         # Modern packaging configuration
```
