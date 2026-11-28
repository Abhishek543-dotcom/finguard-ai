# Chapter 02: Small LLM Creation (Mini-GPT) from Scratch & Decoding Mechanics

> **Companion Notebook:** `notebooks/02_small_llm_from_scratch_and_decoding.ipynb`  
> **Primary Stack:** PyTorch (`torch.nn`, Apple Silicon `mps` / `cpu`), MLflow

## 1. Executive Overview
Modern generative AI systems—from compact 0.5B edge models to frontier reasoning models—share the exact same architectural DNA: an **autoregressive decoder-only Transformer** trained via next-token cross-entropy prediction. Building `MiniGPT` from scratch demystifies how attention masks, Pre-LayerNorm residuals, perplexity, and decoding hyperparameters (`temperature`, `top_k`, `top_p`) directly impact hallucination rates and JSON reliability.

## 2. Mathematical Foundations

### 2.1 Scaled Dot-Product Causal Self-Attention
Given hidden states $X \in \mathbb{R}^{T \times d_{\text{model}}}$, each head $h$ projects $Q_h = X W_Q^h$, $K_h = X W_K^h$, $V_h = X W_V^h$:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V, \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}$$
Dividing by $\sqrt{d_k}$ keeps dot-product variance near $1.0$, preventing softmax saturation and vanishing gradients.

### 2.2 Pre-LayerNorm Residual Block (GPT-2 / Llama / DeepSeek Standard)
$$x' = x + \text{MultiHeadAttn}(\text{LN}_1(x)), \qquad x'' = x' + \text{MLP}(\text{LN}_2(x'))$$
Pre-LN places normalization *inside* the residual branch, creating an unobstructed gradient highway from output logits straight back to early embeddings.

### 2.3 Cross-Entropy Loss & Perplexity
$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t}), \qquad \text{Perplexity (PPL)} = \exp(\mathcal{L})$$
Perplexity represents the effective branching factor—the average number of equally likely next tokens the model is choosing among.

### 2.4 Decoding Mathematics: Temperature, Top-K & Top-P (Nucleus)
Given raw logits $z \in \mathbb{R}^{|V|}$:
$$P_T(x_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}, \qquad H(P_T) = -\sum_i P_T(x_i) \log_2 P_T(x_i)$$
- **Temperature $T \to 0^+$:** Converges to greedy argmax (minimum entropy $H$).
- **Top-K:** Retains strictly the $K$ highest-logit tokens. Fails when distributions are very flat (cuts valid options) or very peaked (keeps junk tail tokens).
- **Top-P (Nucleus Sampling):** Retains the smallest set $V^{(p)}$ such that $\sum_{x \in V^{(p)}} P_T(x) \ge p$ (e.g., $0.90$), adapting dynamically to model certainty.

## 3. Decoding Parameter Playbook for Enterprise AI
| Use Case | Recommended `temperature` | `top_p` | Rationale |
| :--- | :--- | :--- | :--- |
| SQL / JSON / MCP Tool Calling | `0.0 – 0.1` | `1.0` | Maximizes schema determinism and citation exactness |
| RAG Compliance Q&A | `0.1 – 0.3` | `0.90` | Grounded answers with minimal creative drift |
| Synthetic Training Data Distillation | `0.6 – 0.8` | `0.92` | Introduces linguistic phrasing diversity without incoherence |
| Red-Team Adversarial Brainstorming | `0.9 – 1.2` | `0.95` | Explores long-tail phrasing |

## 4. Production Failure Modes
- **Setting both low $T$ and aggressive `top_k`:** Usually harmless, but setting `temperature = 0` without handling division-by-zero crashes custom samplers (`max(T, 1e-5)` required).
- **Context Length Extrapolation:** Learned absolute positional embeddings (`nn.Embedding(block_size, d_model)`) strictly cannot generalize past `block_size`; modern LLMs use **RoPE (Rotary Position Embeddings)** for long contexts.

## 5. Staff / Principal Interview Q&A
- **Q: Why is causal self-attention $O(T^2)$ during prefill, and why does that matter for Context Engineering?**  
  *A:* Computing $QK^T$ produces a $T \times T$ matrix per head. Doubling prompt length quadruples attention FLOPs during prefill and stretches softmax attention thinner ("lost in the middle" / context rot).
