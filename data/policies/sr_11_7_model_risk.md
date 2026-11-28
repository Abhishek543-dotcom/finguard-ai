# Policy SR-11-7: Model Risk Management & Independent Validation
- **Policy Code:** SR-11-7
- **Owner:** Model Risk Management (MRM)
- **Requirement:** All production predictive and generative AI models must maintain complete lineage: training dataset version, hyperparameters, baseline vs. challenger metrics, and human-calibrated evaluation results.
- **Lifecycle Controls:** Production promotions require explicit `@champion` alias promotion in the Model Registry after passing automated CI/CD regression gates.
- **Audit Logging:** All high-risk model decisions and Tier-2 Compliance approvals must be recorded in the SR 11-7 Immutable Audit Log with `trace_id`, `model_version`, and `prompt_version`.
