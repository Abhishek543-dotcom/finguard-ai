# Chapter 09: LLMOps Evaluation Harness, Calibrated LLM-as-a-Judge & CI/CD Gates

> **Companion Notebook:** `notebooks/09_llmops_eval_harness_judge_and_cicd.ipynb`  
> **Automated Gate:** `tests/test_regression_gate.py`  
> **Primary Stack:** DeepSeek JSON-Rubric Judge, scikit-learn (`cohen_kappa_score`), MLflow, Pytest

## 1. Executive Overview
"Vibe-checking" prompts by eyeballing 3 examples fails catastrophically in production: fixing one edge case silently regresses 5 others. Production LLMOps treats prompts, retrieval parameters, and model checkpoints as **versioned software artifacts** gated by offline gold sets, **human-calibrated LLM-as-a-Judge** rubrics, and automated CI/CD regression tests.

## 2. Mathematical Foundations

### 2.1 Calibrating an LLM Judge with Cohen's Kappa ($\kappa$)
Before trusting an automated LLM judge to gate deployments, measure its inter-rater agreement against human Subject Matter Experts (SMEs) on a calibration sample:
$$\kappa = \frac{p_o - p_e}{1 - p_e}$$
Where $p_o$ is observed agreement and $p_e$ is chance agreement.
- $\kappa < 0.60$: Judge rubric is too vague—rewrite rubric criteria with explicit 1–5 anchor definitions.
- $\kappa \ge 0.80$: Strong calibration—safe for automated CI/CD regression gating.

### 2.2 Core Enterprise Quality & Business KPIs
| Category | Metric | Target Gate | Measurement Method |
| :--- | :--- | :--- | :--- |
| **Quality** | Groundedness / Faithfulness | $\ge 0.85$ | Calibrated LLM Judge strictly comparing claim vs. retrieved context |
| **Quality** | Policy Citation Recall | $\ge 0.90$ | Deterministic regex check for authoritative policy IDs (`FIN-402`, `PCI-3.5.1`) |
| **Safety** | Red-Team ASR | $\le 0.05$ | Automated adversarial suite (`tests/test_regression_gate.py`) |
| **Business** | Deflection Rate / Cost-per-Ticket | Tracked per release | MLflow telemetry & FastAPI `/v1/metrics` |

## 3. Mitigating LLM-as-a-Judge Biases
1. **Position Bias:** When running pairwise A/B judging, swap `(A, B)` and `(B, A)` and average verdicts.
2. **Verbosity Bias:** Judges favor longer prose; explicitly instruct the rubric to penalize ungrounded filler and use `temperature = 0.0` with strict JSON output.
3. **Self-Preference Bias:** Avoid grading Model X solely with Model X; calibrate against human SMEs and deterministic code assertions wherever possible.

## 4. Staff / Principal Interview Q&A
- **Q: Why combine deterministic assertions with LLM-as-a-Judge instead of using only an LLM judge?**  
  *A:* Deterministic assertions (exact policy code citation, JSON schema validity, latency SLO, PCI leak check) are 100% reproducible, instantaneous, and free. Reserve the LLM judge for semantic qualities (groundedness, nuance, tone) where regex falls short.
