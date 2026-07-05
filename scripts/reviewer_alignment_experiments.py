"""
Reviewer-alignment experiments for CoRAL-RF.

Run this file at the end of notebooks/CoRAL_RF.ipynb or
notebooks/CoRAL_RF_clean.ipynb after all forecasting models have been trained.

Scope:
1. Controlled semantic-routing ablations (Qwen, shuffled Qwen, standard context, no semantic context).
2. Dependence-aware statistical tests with Holm correction.
3. Fair conformal calibration of strong non-LLM baselines.
4. Gate activation diagnostics by retail regime.
5. Inventory-cost sensitivity across cost, service-level, and lead-time assumptions.

No second dataset is added.
"""

from pathlib import Path
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 0. Runtime checks and helpers
# ---------------------------------------------------------------------
_REQUIRED = [
    "y_train", "y_val", "y_test",
    "train_df", "val_df", "test_df",
    "rf", "X_train", "X_val", "X_test",
    "pred_rf_val", "pred_rf_test",
    "pred_lstm_val", "pred_lstm_test",
    "pred_retailqfusion_val", "pred_retailqfusion_test",
]
_missing = [name for name in _REQUIRED if name not in globals()]
if _missing:
    raise RuntimeError(
        "Run the full CoRAL-RF notebook first. Missing variables: "
        + ", ".join(_missing)
    )

SEED_LOCAL = int(globals().get("SEED", 42))
MODEL_NAME_LOCAL = str(globals().get("MODEL_NAME", "CoRAL-RF"))
OUTPUT_DIR_LOCAL = Path(globals().get("OUTPUT_DIR", "/content/paper_outputs"))
FIG_DIR_LOCAL = Path(globals().get("FIG_DIR", OUTPUT_DIR_LOCAL / "figures"))
OUTPUT_DIR_LOCAL.mkdir(parents=True, exist_ok=True)
FIG_DIR_LOCAL.mkdir(parents=True, exist_ok=True)

rng_global = np.random.default_rng(SEED_LOCAL)

def _clip(x):
    return np.clip(np.asarray(x, dtype=float).reshape(-1), 0.0, None)

def _rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(np.asarray(y_true), np.asarray(y_pred))))

def _smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    return float(np.mean(np.where(denom > 1e-12, 200.0 * np.abs(y_true-y_pred) / denom, 0.0)))

def _wape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(100.0 * np.abs(y_true-y_pred).sum() / max(np.abs(y_true).sum(), 1e-12))

def _metrics(name, y_true, y_pred):
    y_pred = _clip(y_pred)
    return {
        "Variant": name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": _rmse(y_true, y_pred),
        "sMAPE": _smape(y_true, y_pred),
        "WAPE": _wape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }

def _savefig(filename):
    path = FIG_DIR_LOCAL / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    print("Saved:", path)

def _ordered_lstm_prediction(dataset_name, fallback):
    """Get LSTM predictions in dataframe row order, avoiding shuffled train loaders."""
    if dataset_name == "train":
        ds = globals().get("lstm_train_ds")
    elif dataset_name == "val":
        ds = globals().get("lstm_val_ds")
    else:
        ds = globals().get("lstm_test_ds")

    model = globals().get("lstm_model")
    predict_fn = globals().get("predict_lstm")
    batch_size = int(globals().get("BATCH_SIZE", 128))

    if ds is None or model is None or predict_fn is None:
        return _clip(fallback)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return _clip(predict_fn(model, loader))

pred_rf_train_audit = _clip(rf.predict(X_train))
pred_rf_val_audit = _clip(pred_rf_val)
pred_rf_test_audit = _clip(pred_rf_test)

pred_lstm_train_audit = _ordered_lstm_prediction("train", pred_rf_train_audit)
pred_lstm_val_audit = _clip(pred_lstm_val)
pred_lstm_test_audit = _clip(pred_lstm_test)

# ---------------------------------------------------------------------
# 1. Controlled semantic-routing ablation
# ---------------------------------------------------------------------
# This audit isolates the routing signal. All variants use the same RF anchor,
# LSTM correction, training target, regularization grid, and validation rule.
# Only the contextual representation changes.

def _meta_matrix(df, rf_pred, lstm_pred):
    wanted = [
        "sell_price", "promotion_proxy", "is_event", "snap", "price_change",
        "roll_mean_7", "roll_std_7", "roll_mean_28", "roll_std_28",
        "day_of_week", "month", "is_weekend",
    ]
    cols = [c for c in wanted if c in df.columns]
    base = [
        np.asarray(rf_pred, dtype=float),
        np.asarray(lstm_pred, dtype=float),
        np.asarray(lstm_pred, dtype=float) - np.asarray(rf_pred, dtype=float),
        np.abs(np.asarray(lstm_pred, dtype=float) - np.asarray(rf_pred, dtype=float)),
    ]
    if cols:
        base.append(df[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float))
    pieces = []
    for item in base:
        arr = np.asarray(item, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        pieces.append(arr)
    return np.hstack(pieces)

meta_train = _meta_matrix(train_df, pred_rf_train_audit, pred_lstm_train_audit)
meta_val = _meta_matrix(val_df, pred_rf_val_audit, pred_lstm_val_audit)
meta_test = _meta_matrix(test_df, pred_rf_test_audit, pred_lstm_test_audit)

# Optimal bounded gate target under y = RF + g(LSTM-RF).
def _gate_target(y, rf_pred, lstm_pred, eps=1e-3):
    delta = np.asarray(lstm_pred, dtype=float) - np.asarray(rf_pred, dtype=float)
    target = np.zeros_like(delta)
    mask = np.abs(delta) > eps
    target[mask] = (np.asarray(y, dtype=float)[mask] - np.asarray(rf_pred, dtype=float)[mask]) / delta[mask]
    return np.clip(target, 0.0, 1.0)

g_target_train = _gate_target(y_train, pred_rf_train_audit, pred_lstm_train_audit)

def _fit_gate_variant(label, ctx_train, ctx_val, ctx_test):
    Xtr = np.hstack([meta_train, np.asarray(ctx_train, dtype=float)])
    Xva = np.hstack([meta_val, np.asarray(ctx_val, dtype=float)])
    Xte = np.hstack([meta_test, np.asarray(ctx_test, dtype=float)])

    best = None
    rows = []
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        model = Pipeline([
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])
        model.fit(Xtr, g_target_train)
        g_val = np.clip(model.predict(Xva), 0.0, 1.0)
        pred_val = _clip(pred_rf_val_audit + g_val * (pred_lstm_val_audit - pred_rf_val_audit))
        val_mae = float(mean_absolute_error(y_val, pred_val))
        rows.append({"Variant": label, "Alpha": alpha, "Validation_MAE": val_mae})
        if best is None or val_mae < best["Validation_MAE"]:
            best = {
                "Model": model,
                "Alpha": alpha,
                "Validation_MAE": val_mae,
                "Gate_Val": g_val,
                "Pred_Val": pred_val,
            }

    g_test = np.clip(best["Model"].predict(Xte), 0.0, 1.0)
    pred_test = _clip(pred_rf_test_audit + g_test * (pred_lstm_test_audit - pred_rf_test_audit))
    best["Gate_Test"] = g_test
    best["Pred_Test"] = pred_test
    return best, rows

zero_train = np.zeros((len(train_df), 1), dtype=float)
zero_val = np.zeros((len(val_df), 1), dtype=float)
zero_test = np.zeros((len(test_df), 1), dtype=float)

audit_variants = {}
audit_tuning_rows = []

# No semantic context: meta information only.
audit_variants["No semantic context"], rows = _fit_gate_variant(
    "No semantic context", zero_train, zero_val, zero_test
)
audit_tuning_rows.extend(rows)

# Standard numerical/categorical context from the same preprocessed matrix.
audit_variants["Standard tabular context"], rows = _fit_gate_variant(
    "Standard tabular context", X_train, X_val, X_test
)
audit_tuning_rows.extend(rows)

qwen_available = all(
    name in globals() for name in ["qwen_train_emb", "qwen_val_emb", "qwen_test_emb"]
)
if qwen_available:
    qtr = np.asarray(qwen_train_emb, dtype=float)
    qva = np.asarray(qwen_val_emb, dtype=float)
    qte = np.asarray(qwen_test_emb, dtype=float)

    audit_variants["Aligned Qwen context"], rows = _fit_gate_variant(
        "Aligned Qwen context", qtr, qva, qte
    )
    audit_tuning_rows.extend(rows)

    # Independent permutations preserve marginal embedding distribution while
    # breaking row-level semantic alignment in every split.
    shuf_rng = np.random.default_rng(SEED_LOCAL + 991)
    qtr_s = qtr[shuf_rng.permutation(len(qtr))]
    qva_s = qva[shuf_rng.permutation(len(qva))]
    qte_s = qte[shuf_rng.permutation(len(qte))]
    audit_variants["Shuffled Qwen context"], rows = _fit_gate_variant(
        "Shuffled Qwen context", qtr_s, qva_s, qte_s
    )
    audit_tuning_rows.extend(rows)
else:
    print("Qwen embeddings were not found; aligned/shuffled Qwen audit variants were skipped.")

llm_ablation_rows = [
    _metrics(MODEL_NAME_LOCAL + " full", y_test, pred_retailqfusion_test),
    _metrics("Random Forest anchor", y_test, pred_rf_test_audit),
    _metrics("LSTM expert", y_test, pred_lstm_test_audit),
]
for name, obj in audit_variants.items():
    llm_ablation_rows.append(_metrics(name, y_test, obj["Pred_Test"]))

# Existing model-native no-LLM result, when available.
if "pred_retailqfusion_noqwen_test" in globals():
    llm_ablation_rows.append(
        _metrics(MODEL_NAME_LOCAL + " without LLM (native)", y_test, pred_retailqfusion_noqwen_test)
    )

llm_ablation_df = pd.DataFrame(llm_ablation_rows)
llm_ablation_df["Delta_MAE_vs_Full"] = (
    llm_ablation_df["MAE"]
    - float(mean_absolute_error(y_test, _clip(pred_retailqfusion_test)))
)
llm_ablation_df["Delta_RMSE_vs_Full"] = (
    llm_ablation_df["RMSE"]
    - _rmse(y_test, _clip(pred_retailqfusion_test))
)
llm_ablation_df = llm_ablation_df.sort_values("MAE").reset_index(drop=True)

llm_gate_tuning_df = pd.DataFrame(audit_tuning_rows).sort_values(
    ["Variant", "Validation_MAE"]
)

display(llm_ablation_df)
llm_ablation_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_llm_context_ablation.csv", index=False
)
llm_gate_tuning_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_llm_gate_validation_tuning.csv", index=False
)

plt.figure(figsize=(11, 5))
plot_ab = llm_ablation_df.sort_values("MAE", ascending=False)
plt.barh(plot_ab["Variant"], plot_ab["MAE"])
plt.xlabel("Test MAE")
plt.title("Controlled Context Ablation for the RF–LSTM Correction Gate")
_savefig("fig_reviewer_llm_context_ablation.png")

# ---------------------------------------------------------------------
# 2. Dependence-aware tests and Holm multiple-comparison correction
# ---------------------------------------------------------------------
def _holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    adjusted = np.full(m, np.nan)
    running = 0.0
    for rank, idx in enumerate(order):
        if not np.isfinite(p[idx]):
            continue
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted

def _daily_loss_difference(test_frame, y_true, proposed, baseline):
    tmp = pd.DataFrame({
        "date": pd.to_datetime(test_frame["date"]).to_numpy(),
        "gain": np.abs(np.asarray(y_true) - np.asarray(baseline))
                - np.abs(np.asarray(y_true) - np.asarray(proposed)),
    })
    return tmp.groupby("date", as_index=False)["gain"].mean()["gain"].to_numpy(dtype=float)

def _moving_block_ci(values, block_length=7, n_boot=3000, seed=SEED_LOCAL):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    block_length = int(max(1, min(block_length, n)))
    starts = np.arange(0, max(1, n - block_length + 1))
    rng = np.random.default_rng(seed)
    boot = []
    n_blocks = int(math.ceil(n / block_length))
    for _ in range(n_boot):
        sampled = []
        for _b in range(n_blocks):
            s = int(rng.choice(starts))
            sampled.extend(x[s:s + block_length])
        boot.append(np.mean(sampled[:n]))
    return tuple(np.percentile(boot, [2.5, 97.5]))

proposed_test = _clip(pred_retailqfusion_test)
baseline_predictions = {
    "Random Forest": pred_rf_test_audit,
    "LSTM": pred_lstm_test_audit,
}
if "pred_xgb_test" in globals():
    baseline_predictions["XGBoost"] = _clip(pred_xgb_test)
if "pred_lgbm_test" in globals():
    baseline_predictions["LightGBM"] = _clip(pred_lgbm_test)
if "pred_ftr_test" in globals():
    baseline_predictions["Forecast Transformer"] = _clip(pred_ftr_test)
if "sota_test_predictions" in globals():
    for k, v in sota_test_predictions.items():
        baseline_predictions[str(k)] = _clip(v)

stat_rows = []
for name, baseline in baseline_predictions.items():
    daily_gain = _daily_loss_difference(test_df, y_test, proposed_test, baseline)
    mean_gain = float(np.mean(daily_gain))
    if len(daily_gain) > 1 and np.std(daily_gain, ddof=1) > 0:
        t_stat, p_two = stats.ttest_1samp(daily_gain, popmean=0.0)
        p_one = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
        effect = float(mean_gain / (np.std(daily_gain, ddof=1) + 1e-12))
    else:
        t_stat, p_one, effect = np.nan, np.nan, np.nan
    ci_low, ci_high = _moving_block_ci(
        daily_gain,
        block_length=min(7, max(2, len(daily_gain) // 4)),
        n_boot=3000,
        seed=SEED_LOCAL + len(stat_rows),
    )
    stat_rows.append({
        "Comparison": f"{MODEL_NAME_LOCAL} vs {name}",
        "Baseline_MAE": float(mean_absolute_error(y_test, baseline)),
        "Proposed_MAE": float(mean_absolute_error(y_test, proposed_test)),
        "MAE_Difference": float(mean_absolute_error(y_test, baseline)
                                - mean_absolute_error(y_test, proposed_test)),
        "Mean_Daily_Absolute_Error_Gain": mean_gain,
        "Block_Bootstrap_CI_Low": ci_low,
        "Block_Bootstrap_CI_High": ci_high,
        "Daily_t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "Raw_One_Sided_p": p_one,
        "Daily_Effect_Size": effect,
    })

reviewer_stats_df = pd.DataFrame(stat_rows)
reviewer_stats_df["Holm_Adjusted_p"] = _holm_adjust(
    reviewer_stats_df["Raw_One_Sided_p"].to_numpy()
)
reviewer_stats_df["Significant_After_Holm_0.05"] = (
    reviewer_stats_df["Holm_Adjusted_p"] < 0.05
)
reviewer_stats_df = reviewer_stats_df.sort_values(
    ["Holm_Adjusted_p", "MAE_Difference"], ascending=[True, False]
).reset_index(drop=True)

display(reviewer_stats_df)
reviewer_stats_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_dependence_aware_statistics.csv", index=False
)

# ---------------------------------------------------------------------
# 3. Fair conformal calibration for CoRAL-RF and strong baselines
# ---------------------------------------------------------------------
def _finite_q(residuals, alpha=0.10):
    r = np.sort(np.abs(np.asarray(residuals, dtype=float)))
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return np.nan
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float(r[min(max(k, 1), n) - 1])

def _interval_score(y, lo, hi, alpha=0.10):
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    width = hi - lo
    return float(np.mean(
        width
        + (2.0 / alpha) * (lo - y) * (y < lo)
        + (2.0 / alpha) * (y - hi) * (y > hi)
    ))

def _residual_sample_crps(y_true, point_pred, calibration_residuals, n_samples=200, seed=0):
    rng = np.random.default_rng(seed)
    resid = np.asarray(calibration_residuals, dtype=float)
    resid = resid[np.isfinite(resid)]
    if len(resid) == 0:
        return np.nan
    samples = _clip(point_pred)[None, :] + rng.choice(
        resid, size=(n_samples, len(point_pred)), replace=True
    )
    samples = np.clip(samples, 0.0, None)
    y = np.asarray(y_true, dtype=float)[None, :]
    term1 = np.mean(np.abs(samples - y), axis=0)
    # Efficient Monte Carlo approximation to the pairwise sample term.
    perm = rng.permutation(n_samples)
    term2 = 0.5 * np.mean(np.abs(samples - samples[perm]), axis=0)
    return float(np.mean(term1 - term2))

conformal_models = {
    MODEL_NAME_LOCAL: (_clip(pred_retailqfusion_val), proposed_test),
    "Random Forest": (pred_rf_val_audit, pred_rf_test_audit),
    "LSTM": (pred_lstm_val_audit, pred_lstm_test_audit),
}
if "pred_xgb_val" in globals() and "pred_xgb_test" in globals():
    conformal_models["XGBoost"] = (_clip(pred_xgb_val), _clip(pred_xgb_test))
if "pred_lgbm_val" in globals() and "pred_lgbm_test" in globals():
    conformal_models["LightGBM"] = (_clip(pred_lgbm_val), _clip(pred_lgbm_test))
if "sota_val_predictions" in globals() and "sota_test_predictions" in globals():
    for name in sorted(set(sota_val_predictions) & set(sota_test_predictions)):
        conformal_models[str(name)] = (
            _clip(sota_val_predictions[name]),
            _clip(sota_test_predictions[name]),
        )

conformal_rows = []
conformal_bounds = {}
for i, (name, (pv, pt)) in enumerate(conformal_models.items()):
    residuals = np.asarray(y_val, dtype=float) - np.asarray(pv, dtype=float)
    q = _finite_q(residuals, alpha=0.10)
    lo = np.clip(np.asarray(pt) - q, 0.0, None)
    hi = np.asarray(pt) + q
    conformal_bounds[name] = (lo, hi)
    conformal_rows.append({
        "Model": name,
        "MAE": float(mean_absolute_error(y_test, pt)),
        "Conformal_Q90": q,
        "Coverage90": float(np.mean((np.asarray(y_test) >= lo) & (np.asarray(y_test) <= hi))),
        "AvgWidth90": float(np.mean(hi - lo)),
        "IntervalScore90": _interval_score(y_test, lo, hi, alpha=0.10),
        "ResidualBootstrap_CRPS": _residual_sample_crps(
            y_test, pt, residuals, n_samples=200, seed=SEED_LOCAL + i
        ),
    })

reviewer_conformal_df = pd.DataFrame(conformal_rows).sort_values(
    ["IntervalScore90", "MAE"]
).reset_index(drop=True)
display(reviewer_conformal_df)
reviewer_conformal_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_conformalized_strong_baselines.csv", index=False
)

plt.figure(figsize=(10, 5))
plt.bar(reviewer_conformal_df["Model"], reviewer_conformal_df["Coverage90"])
plt.axhline(0.90, linestyle="--", label="Nominal 90%")
plt.xticks(rotation=30, ha="right")
plt.ylabel("Empirical coverage")
plt.title("Fair Conformal Calibration of Strong Forecasting Baselines")
plt.legend()
_savefig("fig_reviewer_conformal_baseline_coverage.png")

# ---------------------------------------------------------------------
# 4. Gate diagnostics
# ---------------------------------------------------------------------
if "test_gates" in globals():
    gate_values = np.asarray(test_gates, dtype=float).reshape(-1)
elif "Aligned Qwen context" in audit_variants:
    gate_values = np.asarray(
        audit_variants["Aligned Qwen context"]["Gate_Test"], dtype=float
    ).reshape(-1)
else:
    gate_values = np.asarray(
        audit_variants["No semantic context"]["Gate_Test"], dtype=float
    ).reshape(-1)

if len(gate_values) != len(test_df):
    raise RuntimeError(
        f"Gate length ({len(gate_values)}) does not match test rows ({len(test_df)})."
    )

rf_abs = np.abs(np.asarray(y_test) - pred_rf_test_audit)
hybrid_abs = np.abs(np.asarray(y_test) - proposed_test)
gain_vs_rf = rf_abs - hybrid_abs

gate_summary_df = pd.DataFrame([{
    "N": len(gate_values),
    "Mean_Gate": float(np.mean(gate_values)),
    "Median_Gate": float(np.median(gate_values)),
    "P75_Gate": float(np.quantile(gate_values, 0.75)),
    "P90_Gate": float(np.quantile(gate_values, 0.90)),
    "P95_Gate": float(np.quantile(gate_values, 0.95)),
    "Share_Gate_gt_0.05": float(np.mean(gate_values > 0.05)),
    "Share_Gate_gt_0.10": float(np.mean(gate_values > 0.10)),
    "Share_Gate_gt_0.25": float(np.mean(gate_values > 0.25)),
    "Mean_Gain_vs_RF": float(np.mean(gain_vs_rf)),
}])

diag = test_df.reset_index(drop=True).copy()
diag["Gate"] = gate_values
diag["Gain_vs_RF"] = gain_vs_rf
diag["Active_0.10"] = diag["Gate"] > 0.10
if "roll_std_28" in diag.columns:
    diag["Volatility_Quartile"] = pd.qcut(
        diag["roll_std_28"].rank(method="first"),
        4,
        labels=["Q1 low", "Q2", "Q3", "Q4 high"],
    )

regime_rows = []
regime_specs = [
    ("All", np.ones(len(diag), dtype=bool)),
    ("Gate inactive <=0.10", ~diag["Active_0.10"].to_numpy()),
    ("Gate active >0.10", diag["Active_0.10"].to_numpy()),
]
if "promotion_proxy" in diag.columns:
    regime_specs.extend([
        ("No promotion", diag["promotion_proxy"].to_numpy() == 0),
        ("Promotion", diag["promotion_proxy"].to_numpy() == 1),
    ])
if "is_event" in diag.columns:
    regime_specs.extend([
        ("No event", diag["is_event"].to_numpy() == 0),
        ("Event", diag["is_event"].to_numpy() == 1),
    ])
if "Volatility_Quartile" in diag.columns:
    for q in ["Q1 low", "Q2", "Q3", "Q4 high"]:
        regime_specs.append(
            (f"Volatility {q}", diag["Volatility_Quartile"].astype(str).to_numpy() == q)
        )

for label, mask in regime_specs:
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        continue
    regime_rows.append({
        "Regime": label,
        "N": int(mask.sum()),
        "Mean_Gate": float(np.mean(gate_values[mask])),
        "Gate_Active_Rate_gt_0.10": float(np.mean(gate_values[mask] > 0.10)),
        "RF_MAE": float(np.mean(rf_abs[mask])),
        "Hybrid_MAE": float(np.mean(hybrid_abs[mask])),
        "Mean_Error_Gain_vs_RF": float(np.mean(gain_vs_rf[mask])),
        "Share_Hybrid_Better_than_RF": float(np.mean(gain_vs_rf[mask] > 0)),
    })

gate_regime_df = pd.DataFrame(regime_rows)
display(gate_summary_df)
display(gate_regime_df)

gate_summary_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_gate_activation_summary.csv", index=False
)
gate_regime_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_gate_regime_diagnostics.csv", index=False
)

plt.figure(figsize=(9, 5))
plt.hist(gate_values, bins=30)
plt.axvline(0.10, linestyle="--", label="Active threshold = 0.10")
plt.xlabel("Correction-gate value")
plt.ylabel("Observations")
plt.title("Distribution of CoRAL-RF Correction-Gate Activation")
plt.legend()
_savefig("fig_reviewer_gate_activation_distribution.png")

# ---------------------------------------------------------------------
# 5. Inventory sensitivity analysis
# ---------------------------------------------------------------------
price = (
    test_df["sell_price"].replace([np.inf, -np.inf], np.nan).fillna(
        test_df["sell_price"].median()
    ).to_numpy(dtype=float)
    if "sell_price" in test_df.columns
    else np.ones(len(test_df), dtype=float)
)

def _inventory_scenario(y_true, point_pred, sigma, price, holding_rate,
                        shortage_rate, service_level, lead_time):
    y_true = np.asarray(y_true, dtype=float)
    point_pred = _clip(point_pred)
    sigma = float(max(sigma, 1e-8))
    L = int(lead_time)
    z = float(norm.ppf(service_level))
    planned = np.clip(
        L * point_pred + z * math.sqrt(L) * sigma,
        0.0,
        None,
    )
    realized = L * y_true
    over = np.maximum(planned - realized, 0.0)
    short = np.maximum(realized - planned, 0.0)
    cost = holding_rate * price * over + shortage_rate * price * short
    fill = 1.0 - short.sum() / max(realized.sum(), 1e-12)
    return {
        "Total_Cost": float(cost.sum()),
        "Overstock_Units": float(over.sum()),
        "Stockout_Units": float(short.sum()),
        "Fill_Rate": float(fill),
    }

inventory_models = {
    MODEL_NAME_LOCAL: (
        proposed_test,
        float(np.std(np.asarray(y_val) - _clip(pred_retailqfusion_val))),
    ),
    "Random Forest": (
        pred_rf_test_audit,
        float(np.std(np.asarray(y_val) - pred_rf_val_audit)),
    ),
    "LSTM": (
        pred_lstm_test_audit,
        float(np.std(np.asarray(y_val) - pred_lstm_val_audit)),
    ),
}

sensitivity_rows = []
scenario_id = 0
for holding_rate in [0.02, 0.05, 0.10]:
    for shortage_rate in [0.20, 0.35, 0.50, 0.75]:
        for service_level in [0.80, 0.90, 0.95]:
            for lead_time in [1, 3, 7]:
                scenario_id += 1
                scenario_costs = {}
                for model_name, (pred, sigma) in inventory_models.items():
                    row = _inventory_scenario(
                        y_test, pred, sigma, price,
                        holding_rate, shortage_rate,
                        service_level, lead_time,
                    )
                    row.update({
                        "Scenario_ID": scenario_id,
                        "Model": model_name,
                        "Holding_Rate": holding_rate,
                        "Shortage_Rate": shortage_rate,
                        "Target_Service_Level": service_level,
                        "Lead_Time_Days": lead_time,
                    })
                    sensitivity_rows.append(row)
                    scenario_costs[model_name] = row["Total_Cost"]

reviewer_inventory_sensitivity_df = pd.DataFrame(sensitivity_rows)
pivot_cost = reviewer_inventory_sensitivity_df.pivot(
    index="Scenario_ID", columns="Model", values="Total_Cost"
)
summary_rows = []
for baseline in ["Random Forest", "LSTM"]:
    savings = 100.0 * (
        pivot_cost[baseline] - pivot_cost[MODEL_NAME_LOCAL]
    ) / pivot_cost[baseline].replace(0, np.nan)
    summary_rows.append({
        "Comparison": f"{MODEL_NAME_LOCAL} vs {baseline}",
        "Scenarios": int(savings.notna().sum()),
        "Median_Cost_Saving_%": float(savings.median()),
        "Mean_Cost_Saving_%": float(savings.mean()),
        "Worst_Cost_Saving_%": float(savings.min()),
        "Best_Cost_Saving_%": float(savings.max()),
        "Share_Scenarios_Lower_Cost": float(np.mean(savings > 0)),
    })

reviewer_inventory_sensitivity_summary_df = pd.DataFrame(summary_rows)
display(reviewer_inventory_sensitivity_summary_df)

reviewer_inventory_sensitivity_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_inventory_sensitivity_grid.csv", index=False
)
reviewer_inventory_sensitivity_summary_df.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_inventory_sensitivity_summary.csv", index=False
)

# Plot savings against RF over all scenarios.
rf_savings = 100.0 * (
    pivot_cost["Random Forest"] - pivot_cost[MODEL_NAME_LOCAL]
) / pivot_cost["Random Forest"].replace(0, np.nan)
plt.figure(figsize=(9, 5))
plt.hist(rf_savings.dropna(), bins=25)
plt.axvline(0, linestyle="--")
plt.xlabel("CoRAL-RF inventory-cost saving vs Random Forest (%)")
plt.ylabel("Sensitivity scenarios")
plt.title("Robustness of Inventory-Cost Savings Across Assumptions")
_savefig("fig_reviewer_inventory_sensitivity_vs_rf.png")

# ---------------------------------------------------------------------
# 6. Reviewer-safe automated interpretation
# ---------------------------------------------------------------------
best_smape_row = None
if "results_df" in globals() and "sMAPE" in results_df.columns:
    best_smape_row = results_df.sort_values("sMAPE").iloc[0]

native_no_llm = llm_ablation_df[
    llm_ablation_df["Variant"].str.contains("without LLM", regex=False)
]
llm_sentence = (
    "The native no-LLM variant was not available in this runtime."
    if native_no_llm.empty
    else (
        f"Removing the LLM changed MAE by "
        f"{float(native_no_llm.iloc[0]['Delta_MAE_vs_Full']):.4f} and RMSE by "
        f"{float(native_no_llm.iloc[0]['Delta_RMSE_vs_Full']):.4f} relative to the full model."
    )
)

rf_stat = reviewer_stats_df[
    reviewer_stats_df["Comparison"].eq(f"{MODEL_NAME_LOCAL} vs Random Forest")
]
rf_stat_sentence = ""
if not rf_stat.empty:
    r = rf_stat.iloc[0]
    rf_stat_sentence = (
        f"The Random Forest comparison has Holm-adjusted p={r['Holm_Adjusted_p']:.4g}, "
        f"a block-bootstrap gain interval of "
        f"[{r['Block_Bootstrap_CI_Low']:.4f}, {r['Block_Bootstrap_CI_High']:.4f}], "
        f"and daily effect size {r['Daily_Effect_Size']:.4f}."
    )

smape_sentence = ""
if best_smape_row is not None:
    smape_sentence = (
        f"The lowest sMAPE is achieved by {best_smape_row['Model']} "
        f"({best_smape_row['sMAPE']:.3f}), so CoRAL-RF should not be described "
        f"as uniformly best across every point metric."
    )

safe_text = "\n".join([
    "Reviewer-aligned interpretation",
    "================================",
    llm_sentence,
    rf_stat_sentence,
    smape_sentence,
    (
        "The gate should be described as selective when activation is concentrated "
        "in a minority of observations; use reviewer_gate_activation_summary.csv "
        "and reviewer_gate_regime_diagnostics.csv for the exact statement."
    ),
    (
        "Coverage improvements should be attributed to the conformal calibration layer. "
        "Use reviewer_conformalized_strong_baselines.csv to compare interval coverage, "
        "width, interval score, and residual-bootstrap CRPS under the same wrapper."
    ),
    (
        "Inventory conclusions are conditional on the tested holding-cost, shortage-cost, "
        "service-level, and lead-time assumptions. Use reviewer_inventory_sensitivity_summary.csv "
        "to report how often CoRAL-RF remains lower-cost than Random Forest and LSTM."
    ),
])
(OUTPUT_DIR_LOCAL / "reviewer_safe_interpretation.txt").write_text(
    safe_text, encoding="utf-8"
)
print(safe_text)

# Compact output index
reviewer_output_index = pd.DataFrame([
    ["reviewer_llm_context_ablation.csv", "Controlled Qwen, shuffled-Qwen, tabular, and no-context routing audit"],
    ["reviewer_dependence_aware_statistics.csv", "Daily dependence-aware tests, block-bootstrap intervals, and Holm correction"],
    ["reviewer_conformalized_strong_baselines.csv", "Same conformal calibration applied to CoRAL-RF and strong baselines"],
    ["reviewer_gate_activation_summary.csv", "Gate sparsity and activation thresholds"],
    ["reviewer_gate_regime_diagnostics.csv", "Gate behavior by promotion, event, and volatility regime"],
    ["reviewer_inventory_sensitivity_grid.csv", "Full inventory assumption sensitivity grid"],
    ["reviewer_inventory_sensitivity_summary.csv", "Cost-saving robustness summary"],
    ["reviewer_safe_interpretation.txt", "Cautious manuscript-ready interpretation"],
], columns=["File", "Purpose"])
reviewer_output_index.to_csv(
    OUTPUT_DIR_LOCAL / "reviewer_experiment_output_index.csv", index=False
)
display(reviewer_output_index)

print("\nReviewer-alignment experiment extension completed.")
print("Outputs:", OUTPUT_DIR_LOCAL)
