# Chapter 15: Programmatic Prompt Compilation (DSPy), OpenTelemetry GenAI & Inference Physics

> **Companion Notebook:** `notebooks/15_dspy_prompt_optimization_otel_and_inference_opt.ipynb`  
> **Primary Stack:** DSPy-style Signature Optimization, OpenTelemetry (`gen_ai.*`), KV-Cache Math, Speculative Decoding, MLflow

## 1. Executive Overview
This capstone chapter bridges **declarative AI programming (DSPy)**, **vendor-neutral observability (OpenTelemetry GenAI)**, and **low-level LLM serving physics (KV-Cache GQA & Speculative Decoding)**—the exact systems literacy expected of Principal AI Engineers and AI Architects.

## 2. Programmatic Prompt Optimization (DSPy Paradigm)
Hand-tuning brittle prompt templates breaks every time you switch base models (e.g., migrating from GPT-4o to DeepSeek or local Qwen2.5). **DSPy** separates:
1. **Signature (What):** Declarative input/output contract (`context, question -> policy_code, decision`).
2. **Metric (Objective):** Executable scoring function (`0.5 * citation_hit + 0.5 * grounded_term_recall`).
3. **Optimizer / Compiler (How — MIPROv2 / BootstrapFewShot):** Automatically searches instruction candidates and bootstrapped few-shot demonstrations on a training split to maximize validation metric while minimizing prompt token cost.

## 3. OpenTelemetry GenAI Semantic Conventions (`gen_ai.*`)
Vendor-locked tracing SDKs fail in large enterprises that already standardize on Grafana Tempo, Jaeger, or Datadog. Emitting standardized OTel span attributes (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`) alongside MLflow Traces guarantees unified end-to-end correlation from API gateway $\rightarrow$ A2A hops $\rightarrow$ MCP tools $\rightarrow$ LLM inference.

## 4. LLM Inference Serving Physics

### 4.1 KV-Cache Memory Footprint & Grouped-Query Attention (GQA)
During autoregressive decoding, previously computed Key and Value vectors are cached in VRAM/unified memory to avoid recomputing $O(T^2)$ attention on every token:
$$\text{KV}_{\text{bytes}} = 2 \times L \times n_{\text{kv\_heads}} \times d_{\text{head}} \times S \times B \times \text{bytes\_per\_param}$$
- **MHA ($n_{\text{kv}} = 32$):** At 128k context and batch size 8 (FP16), a 7B model's KV cache consumes **512 GB**—dwarfing the 14 GB model weights!
- **GQA ($n_{\text{kv}} = 8$ or $4$):** Shares KV heads across query groups, shrinking KV-cache RAM by **4x–8x** with negligible quality loss (and DeepSeek's **MLA** compresses KV into an even smaller low-rank latent vector!).

### 4.2 Speculative Decoding (Lossless 2x–3x Acceleration)
Autoregressive decoding is **memory-bandwidth bound** (loading billions of weights to emit 1 token). **Speculative Decoding** pairs a tiny draft model (e.g., 0.5B) that rapidly proposes $\gamma$ tokens with the large target model verifying all $\gamma + 1$ positions in **one parallel forward pass**. Using rejection sampling guarantees the **exact** mathematical output distribution of the target model!
$$\text{Expected Accepted Tokens} = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, \qquad \text{Speedup} \approx \frac{E[\text{accepted}]}{\gamma \cdot c_{\text{draft}} + 1}$$
Where $\alpha \in [0, 1]$ is the draft-target token acceptance rate and $c_{\text{draft}} \ll 1$ is the relative draft forward-pass latency.

## 5. Staff / Principal Interview Q&A
- **Q: Why is LLM prefill compute-bound while autoregressive token decoding is memory-bandwidth-bound?**  
  *A:* Prefill multiplies large matrices ($S \times d$) simultaneously, achieving high arithmetic intensity (FLOPs per byte loaded). Decoding generates 1 token at a time (vector-matrix multiply), forcing the GPU/Apple Silicon SoC to stream all model weights from memory just for a single token—making KV-cache compression (GQA), INT8/FP8 weight quantization, continuous batching (vLLM/SGLang), and speculative decoding the primary levers for decoding throughput.
