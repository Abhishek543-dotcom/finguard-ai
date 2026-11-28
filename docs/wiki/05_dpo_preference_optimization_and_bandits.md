# Chapter 05: Direct Preference Optimization (DPO) & Contextual Bandits

> **Companion Notebook:** `notebooks/05_dpo_preference_optimization_and_bandits.ipynb`  
> **Primary Stack:** Hugging Face `trl` (`DPOTrainer`), PyTorch, NumPy Thompson Sampling Bandit, MLflow

## 1. Executive Overview
Supervised Fine-Tuning (SFT) teaches a model what *good* answers look like, but it does not explicitly penalize subtle, dangerous mistakes (e.g., politely agreeing to split a $75,000 wire transfer into two $37,500 transfers to bypass compliance). **Preference Optimization (DPO)** directly widens the probability margin between compliant (`chosen`) and non-compliant (`rejected`) responses. Paired with a **Contextual Multi-Armed Bandit**, the platform learns online when a zero-cost local DPO model is safe versus when to escalate to a frontier API.

## 2. Mathematical Foundations

### 2.1 Direct Preference Optimization (DPO)
Traditional RLHF requires fitting a separate Bradley-Terry reward model $r_\phi(x, y)$ and optimizing with unstable 4-model PPO. Rafailov et al. showed the optimal KL-constrained RLHF policy admits a closed-form mapping between reward and policy log-ratios:
$$r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$
Substituting into the Bradley-Terry preference likelihood cancels the intractable partition function $Z(x)$, yielding the pure supervised DPO loss:
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

### 2.2 Contextual Thompson Sampling Bandit (Cost-Aware Model Routing)
For each context bucket $c \in \{\text{simple}, \text{complex}\}$ and model arm $a \in \{\text{local\_lora\_dpo}, \text{deepseek\_api}\}$, we maintain a Beta posterior $\text{Beta}(\alpha_{c,a}, \beta_{c,a})$. At each request:
1. Sample $\hat{\theta}_{c,a} \sim \text{Beta}(\alpha_{c,a}, \beta_{c,a})$ for each arm.
2. Select $a^* = \arg\max_a \hat{\theta}_{c,a}$ (automatically balances exploration vs. exploitation).
3. Observe composite reward $R = \mathbb{I}[\text{quality} - \lambda \cdot \text{cost} \ge \tau]$ and update $\alpha_{c,a^*} \leftarrow \alpha_{c,a^*} + R$, $\beta_{c,a^*} \leftarrow \beta_{c,a^*} + (1 - R)$.

## 3. DPO Hyperparameter Sensitivity
| Parameter | Typical Range | Trade-Off |
| :--- | :--- | :--- |
| KL Penalty $\beta$ | `0.05 – 0.20` | Too small ($\le 0.01$) causes reward hacking/gibberish drift; too large ($\ge 0.5$) prevents learning preferences |
| Learning Rate | `1e-6 – 5e-5` | Much smaller than SFT LR; preference pairs have higher gradient variance |
| Preference Quality | Margin clarity | Pairwise contrast must isolate the exact behavioral boundary (e.g., refusal vs. compliance bypass) |

## 4. Production Failure Modes
- **Log-Probability Collapse:** Vanilla DPO can push *both* chosen and rejected log-probabilities downward as long as rejected drops faster. Monitor `chosen_rewards` in MLflow; if both trend negative, add an SFT anchor loss (CPO/ORPO) or switch to **IPO / SimPO**.
- **Bandit Cold-Start Regret:** Always seed enterprise routers with conservative priors or shadow-mode logging before letting bandits route live regulated traffic.

## 5. Staff / Principal Interview Q&A
- **Q: Why does a Contextual Bandit outperform static rule-based LLM routing?**  
  *A:* Static heuristics don't adapt when a newly fine-tuned local LoRA adapter improves or when an API provider degrades. Thompson Sampling continuously tracks quality-adjusted cost posteriors per query complexity tier and shifts traffic dynamically.
