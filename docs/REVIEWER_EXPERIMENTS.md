# Reviewer-alignment experiments (M5 only)

This extension addresses the remaining experimental concerns without adding a second dataset.

## How to run

1. Open and run `notebooks/CoRAL_RF.ipynb` completely in Google Colab.
2. Keep the same runtime active.
3. Run the code cell in `notebooks/CoRAL_RF_reviewer_experiments.ipynb`.
4. Collect the generated files from `/content/paper_outputs`.

The extension requires the trained models, predictions, Qwen embeddings, validation data, and test data already created by the main notebook.

## Experiments added

### 1. LLM/context ablation

The controlled RF–LSTM routing audit compares:

- full CoRAL-RF;
- native no-LLM CoRAL-RF when available;
- Random Forest anchor;
- LSTM expert;
- no semantic context;
- standard tabular context;
- aligned Qwen embeddings;
- shuffled Qwen embeddings.

All controlled routing variants use the same RF anchor, LSTM correction, training target, regularization grid, and validation-only selection rule. Only the contextual representation changes.

### 2. Dependence-aware statistical testing

The extension aggregates absolute-error gains by day and reports:

- mean daily error gain;
- moving-block bootstrap confidence interval;
- one-sided daily paired test;
- Holm-adjusted p-value;
- daily effect size.

This prevents the manuscript from relying only on an uncorrected observation-level paired test.

### 3. Conformalized strong baselines

The same split-conformal wrapper is applied to CoRAL-RF and available strong baselines, including Random Forest, LSTM, XGBoost, LightGBM, and successful SOTA models. The output reports:

- empirical 90% coverage;
- average interval width;
- 90% interval score;
- residual-bootstrap CRPS;
- point MAE.

This separates the contribution of conformal calibration from the contribution of the hybrid point forecaster.

### 4. Gate diagnostics

The extension reports:

- mean, median, and upper gate quantiles;
- activation shares above 0.05, 0.10, and 0.25;
- active versus inactive performance;
- gate behavior during promotions and events;
- gate behavior by demand-volatility quartile;
- error gain relative to Random Forest.

### 5. Inventory sensitivity

The inventory analysis is repeated over a grid of:

- holding-cost rates: 0.02, 0.05, and 0.10;
- shortage-cost rates: 0.20, 0.35, 0.50, and 0.75;
- target service levels: 0.80, 0.90, and 0.95;
- lead times: 1, 3, and 7 days.

The summary reports mean, median, worst, and best cost savings and the share of scenarios in which CoRAL-RF has lower cost than Random Forest and LSTM.

## Main outputs

- `reviewer_llm_context_ablation.csv`
- `reviewer_llm_gate_validation_tuning.csv`
- `reviewer_dependence_aware_statistics.csv`
- `reviewer_conformalized_strong_baselines.csv`
- `reviewer_gate_activation_summary.csv`
- `reviewer_gate_regime_diagnostics.csv`
- `reviewer_inventory_sensitivity_grid.csv`
- `reviewer_inventory_sensitivity_summary.csv`
- `reviewer_safe_interpretation.txt`
- `reviewer_experiment_output_index.csv`

## Interpretation rule

The extension does not force a positive result. The manuscript must report the generated evidence accurately. In particular, Qwen should be described as useful only when aligned Qwen context clearly outperforms shuffled and conventional-context controls. Statistical superiority should be claimed only when the adjusted test and dependence-aware confidence interval support it.
