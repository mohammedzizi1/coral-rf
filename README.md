# CoRAL-RF: Conformal LLM-Guided Random-Forest–LSTM Retail Forecaster

**CoRAL-RF** is a research implementation for retail demand forecasting with uncertainty-aware inventory decision support. The method combines a Random Forest anchor, an LSTM temporal expert, frozen LLM/Qwen-style semantic context signals, an adaptive correction gate, and conformal calibration for 90% prediction intervals.

This repository is prepared to support a scientific paper and to provide a permanent code link for reproducibility.

## Repository contents

```text
.
├── notebooks/
│   ├── CoRAL_RF.ipynb
│   ├── CoRAL_RF_clean.ipynb
│   └── CoRAL_RF_reviewer_experiments.ipynb
├── scripts/
│   ├── coral_rf_notebook_export.py
│   └── reviewer_alignment_experiments.py
├── docs/
│   ├── MODEL_CARD.md
│   ├── REPRODUCIBILITY_CHECKLIST.md
│   ├── REVIEWER_EXPERIMENTS.md
│   └── paper_github_link.txt
├── figures/
│   └── .gitkeep
├── results/
│   └── .gitkeep
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── environment.yml
└── README.md
```

## Method overview

The hybrid forecast is based on an RF-anchored correction structure:

```text
ŷ = RF(x) + g(x, e_LLM) × [LSTM(x_seq) − RF(x)] + residual(x, e_LLM)
```

where:

- `RF(x)` is the Random Forest anchor forecast.
- `LSTM(x_seq)` is the temporal expert forecast.
- `e_LLM` is the frozen LLM semantic embedding/context representation.
- `g(x, e_LLM)` is a learned/adaptive gate controlling how strongly temporal correction modifies the anchor.
- Conformal calibration produces operational 90% prediction intervals from validation residuals.

## Dataset

The notebook is designed for the **M5 retail forecasting dataset**. It automatically downloads/locates the M5 files in the Colab workflow and constructs a daily retail panel with sales, price, calendar, event, lag, rolling, promotion-proxy, and interaction features.

## Main reported notebook results

From the saved notebook outputs:

| Model | Family | MAE | RMSE | WAPE | R² |
|---|---:|---:|---:|---:|---:|
| CoRAL-RF | Proposed Hybrid | 8.603315 | 12.506135 | 22.900443 | 0.720794 |
| Random Forest | Machine Learning | 8.812365 | 12.756337 | 23.456897 | 0.709510 |
| LSTM | Deep Learning | 8.955341 | 12.957667 | 23.837473 | 0.700269 |
| XGBoost | Machine Learning | 9.160189 | 12.909891 | 24.382738 | 0.702475 |
| PatchTST | SOTA Time-Series | 9.174831 | 13.256732 | 24.421713 | 0.686273 |

Additional notebook outputs include uncertainty diagnostics, feature importance, inventory-cost analysis, price-impact scenarios, statistical tests, and paper-ready figures.

## Quick start

### Option 1: Run in Google Colab

1. Open `notebooks/CoRAL_RF_clean.ipynb` for a clean rerun, or `notebooks/CoRAL_RF.ipynb` to inspect saved outputs.
2. Run the first dependency-installation cell.
3. Restart the runtime when prompted.
4. Run the dependency cell again, then run the notebook from top to bottom.

### Reviewer-alignment experiment extension

The M5-only reviewer experiment extension adds controlled Qwen and shuffled-Qwen ablations, dependence-aware statistical tests with Holm correction, conformalized strong baselines, detailed gate diagnostics, and inventory sensitivity analysis.

1. Run the complete `notebooks/CoRAL_RF.ipynb` in Colab.
2. Keep the same runtime active.
3. Run the code cell in `notebooks/CoRAL_RF_reviewer_experiments.ipynb`.
4. Collect the new outputs from `/content/paper_outputs`.

See `docs/REVIEWER_EXPERIMENTS.md` for the complete experiment specification and output list.

### Option 2: Run locally

Python 3.10+ is recommended.

```bash
git clone https://github.com/mohammedzizi1/coral-rf.git
cd coral-rf
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/CoRAL_RF.ipynb
```

## Outputs

When executed, the notebook writes paper-support artifacts such as:

- model comparison tables,
- EDA figures,
- final benchmark figures,
- feature-importance plots,
- uncertainty interval diagnostics,
- inventory-cost analysis,
- price-impact scenario analysis,
- architecture diagram,
- `MODEL_CARD.md`,
- `CITATION.cff`,
- `requirements.txt`,
- final ZIP export.

The reviewer extension additionally writes LLM/context ablations, dependence-aware statistical results, conformalized-baseline comparisons, gate-regime diagnostics, inventory-sensitivity tables, and a cautious automated interpretation.

## How to cite

Use the citation metadata in [`CITATION.cff`](CITATION.cff). After publishing the paper, update the citation file with the DOI, paper title, venue, year, and final repository URL.

## Suggested sentence for the paper

> The source code and reproducibility notebook for CoRAL-RF are available at: `https://github.com/mohammedzizi1/coral-rf`.

## Reproducibility note

The notebook includes stochastic ML/DL components. Set seeds where possible and report hardware/runtime details when generating final paper tables.

## License

This prepared repository uses the MIT License. Change `LICENSE` and `CITATION.cff` before publication if a different license is required by your institution or journal.
