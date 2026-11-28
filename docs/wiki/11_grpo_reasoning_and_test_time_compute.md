# Chapter 11: GRPO Reasoning RL, Post-DPO Alignment & Test-Time Compute Scaling

> **Companion Notebook:** `notebooks/11_grpo_reasoning_and_test_time_compute.ipynb`  
> **Primary Stack:** PyTorch, MLflow, Verifiable Reward Functions, Hugging Face `trl` (`GRPOTrainer`)

## 1. Executive Overview (2025–2026 Paradigm Shift)
**GRPO (Group Relative Policy Optimization)**—pioneered in *DeepSeekMath* and popularized by *DeepSeek-R1*—demonstrated that strong multi-step reasoning emerges directly from Reinforcement Learning over **verifiable rewards** (math, code, SQL, structured compliance rules) without training an expensive separate Critic / Value network.

## 2. Mathematical Foundations

### 2.1 Why GRPO Eliminates the PPO Critic Network
Standard PPO requires loading **four** large models in memory: Policy $\pi_\theta$, Reference $\pi_{\text{ref}}$, Reward Model $r_\phi$, and Critic $V_\psi$. GRPO drops *both* the learned Critic and (for verifiable domains) the neural Reward Model! For each prompt $q$, GRPO samples a group of $G$ rollouts $\{o_1, \dots, o_G\}$ and normalizes rewards relative to the group baseline:
$$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$
$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G}\sum_{i=1}^{G}\left[\min\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\text{old}}(o_i \mid q)} A_i, \; \text{clip}\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\text{old}}(o_i \mid q)}, 1-\varepsilon, 1+\varepsilon\right) A_i\right) - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})\right]$$
Using Schulman's unbiased non-negative KL estimator: $D_{\text{KL}} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$.

### 2.2 2026 Alignment Methods Comparison
| Method | Data Required | Separate Critic / RM? | Best Use Case |
| :--- | :--- | :--- | :--- |
| **DPO** | Paired `(chosen, rejected)` | No | General tone, refusal & policy preference alignment |
| **IPO** | Paired `(chosen, rejected)` | No | Prevents DPO overfitting when Bradley-Terry assumption breaks |
| **KTO** | Unary thumbs-up / thumbs-down | No | Production logs where you have single-response user feedback, not pairs |
| **SimPO** | Paired `(chosen, rejected)` | No (even drops $\pi_{\text{ref}}$!) | Length-normalized preference alignment with minimal VRAM |
| **GRPO** | Prompts + Verifiable Rule/Code | No | Reasoning (`<think>...</think>`), SQL/code accuracy, strict compliance verdicts |

### 2.3 Test-Time Compute Scaling
When a compact model has single-sample accuracy $p > 0.5$, **Self-Consistency (Majority Voting)** over $N$ independent reasoning chains scales accuracy by the binomial tail $\sum_{k > N/2} \binom{N}{k} p^k (1-p)^{N-k}$. If a deterministic verifier exists (**Best-of-N**), success scales even faster: $1 - (1 - p)^N$.

## 3. Staff / Principal Interview Q&A
- **Q: What is reward hacking in GRPO and how do you guard against it?**  
  *A:* If a format reward is too large relative to correctness, the model learns to output empty `<think></think>` tags or spam policy codes (`FIN-402 PCI-3.5.1 SR-11-7`) to farm partial credit. Always combine strict schema checks, negative penalties for irrelevant citations, and a non-zero KL penalty $\beta$ against $\pi_{\text{ref}}$.
