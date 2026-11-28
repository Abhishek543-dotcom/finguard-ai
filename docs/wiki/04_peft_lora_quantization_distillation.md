# Chapter 04: PEFT / LoRA Fine-Tuning, Knowledge Distillation & Quantization

> **Companion Notebook:** `notebooks/04_peft_lora_quantization_distillation.ipynb`  
> **Primary Stack:** Hugging Face `transformers`, `peft`, `trl` (`SFTTrainer`), PyTorch Dynamic INT8 Quantization, DeepSeek Teacher

## 1. Executive Overview
Fine-tuning every parameter of a 7B–70B LLM requires massive VRAM, risks **catastrophic forgetting**, and creates multi-gigabyte model silos per task. In 2026, enterprise teams combine **Teacher-Student Distillation** (frontier teacher generates crisp domain traces), **PEFT / LoRA** (training <1% adapter weights), and **Quantization** (FP16 / INT8 / NF4) to deploy specialized small language models (SLMs) at **5x–10x lower latency and near-zero marginal cost**.

## 2. Mathematical Foundations

### 2.1 Low-Rank Adaptation (LoRA)
Instead of updating dense weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA freezes $W_0$ and learns low-rank update $\Delta W = B A$ where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, and $r \ll \min(d, k)$:
$$h = W_0 x + \frac{\alpha}{r} B A x$$
- **$A$ is initialized randomly** (Gaussian/Kaiming); **$B$ is initialized to zeros**, guaranteeing $\Delta W = 0$ at step 0 so training starts cleanly from the pretrained manifold.
- **Zero Inference Latency Overhead:** Once trained, weights merge offline via $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$.

### 2.2 Post-Training Quantization (Affine / Symmetric INT8)
Maps 32-bit floating point weights $W \in \mathbb{R}$ to 8-bit integers using scale factor $s = \frac{\max(|W|)}{127}$:
$$W_{\text{INT8}} = \text{clip}\left(\text{round}\left(\frac{W}{s}\right), -128, 127\right), \qquad \hat{W} = s \cdot W_{\text{INT8}}$$
Achieves **~4x memory reduction** over FP32 and accelerates memory-bandwidth-bound autoregressive token generation on CPUs and Apple Silicon.

## 3. Hyperparameter & Fine-Tuning Selection Guide
| Hyperparameter / Choice | Typical Value | Engineering Impact |
| :--- | :--- | :--- |
| Rank `r` | `8` or `16` | Higher `r` adds capacity for complex formatting/domains; `r=8` suffices for compliance style pinning |
| Scaling `lora_alpha` | `2 * r` (e.g., `16`) | Controls effective update magnitude ($\alpha/r = 2$); keeps learning rate portable across rank sweeps |
| `target_modules` | `q_proj, k_proj, v_proj, o_proj` (+ MLP `gate/up/down_proj`) | Targeting all linear layers approaches full fine-tuning quality |
| QLoRA (4-bit NF4) | `bitsandbytes` / `unsloth` | Cuts VRAM by ~65% on CUDA GPUs; on macOS Apple Silicon, FP16/BF16 LoRA or MLX-LoRA runs natively on unified memory |

## 4. When to Fine-Tune vs. RAG (2026 Golden Rule)
- **Use RAG** for *dynamic factual knowledge* (policy thresholds that change quarterly, customer account balances).
- **Use LoRA Fine-Tuning** for *behavior, output format pinning, domain tone, tool-call reliability, and distilling a 70B teacher into a fast local 0.5B–7B student*.

## 5. Staff / Principal Interview Q&A
- **Q: Why is $B$ initialized to zero while $A$ uses random initialization in LoRA?**  
  *A:* If both were zero, gradients with respect to both $A$ and $B$ would be zero (symmetry trap). Setting $B=0, A \sim \mathcal{N}(0, \sigma^2)$ ensures initial output equals the pretrained model while giving non-zero initial gradient $\frac{\partial \mathcal{L}}{\partial B} \propto (Ax)^T$.
