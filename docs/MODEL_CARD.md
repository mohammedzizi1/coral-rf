# Model Card: CoRAL-RF

## Model name

CoRAL-RF: Conformal LLM-Guided Random-Forest–LSTM Retail Forecaster

## Intended use

Retail demand forecasting with uncertainty-aware inventory decision support.

## Model type

Hybrid forecasting model combining:

- Random Forest anchor,
- LSTM temporal expert,
- frozen LLM/Qwen-style semantic context encoder,
- adaptive correction gate,
- conformal Bayesian/validation-residual prediction intervals.

## Inputs

Structured retail forecasting features, including:

- historical sales,
- lag features,
- rolling statistics,
- price and price-change features,
- promotion proxy,
- calendar and event indicators,
- item, department, category, store, and state identifiers.

## Outputs

- Point demand forecast,
- 90% prediction interval,
- LLM-guided correction/gating signal,
- inventory-cost and stockout/overstock diagnostics,
- price-impact scenario outputs.

## Evaluation

The notebook compares CoRAL-RF against classical, machine-learning, deep-learning, SOTA time-series, Bayesian/uncertainty, and foundation-model/text-serialization baselines.

Representative saved test results:

| Model | MAE | RMSE | WAPE | R² |
|---|---:|---:|---:|---:|
| CoRAL-RF | 8.603315 | 12.506135 | 22.900443 | 0.720794 |
| Random Forest | 8.812365 | 12.756337 | 23.456897 | 0.709510 |
| LSTM | 8.955341 | 12.957667 | 23.837473 | 0.700269 |

## Limitations

- Results depend on dataset preprocessing choices and selected M5 item/store/category subset.
- The price-impact simulation is scenario-based, not a causal pricing experiment.
- LLM semantic embeddings/context are used as routing/correction signals, not as a standalone demand forecaster.
- Operational cost assumptions should be replaced with business-specific costs before production use.
- Repeated runs may differ slightly due to random initialization and nondeterministic GPU kernels.

## Ethical and practical considerations

Forecasting models can affect inventory allocation, stockout rates, and operational planning. Validate model behavior across categories/stores and avoid using simulated cost outputs as final business decisions without domain review.
