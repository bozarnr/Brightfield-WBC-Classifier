"""CPU-only modeling: Dual-anchor domain alignment, nested OOF stacking, and test OOD/MLLS audit.

Implements:
  - Feature-set domain-shift ablation: raw82 vs pure_rz_inv vs uq_v1_large_q85 vs dual_anchor_uq_inv
  - Ablation ladder (A0 Starter -> A1 Joint EM -> A2 Raw82 -> A3a Med-RZ -> A3b UQ-v1 -> A3c Dual-Anchor UQ ->
    A4a..d Base Models -> A5 Nested OOF Stacking -> A6 Calibrated RBC-Safe Bayes)
  - Multi-axis validation: LORO (v2 & Z_in_anchor & pure_fl_recall), LIO (A<->B), Temporal (R1<->R4), bg-poison
  - Unsupervised Test R5-R8 Audit: mean entropy, low-conf rate, Mahalanobis OOD rate, Saerens MLLS-EM priors
  - Outputs: sub1..3, root predictions.csv, class_map.json, oof_predictions.parquet, metrics_and_ablation.json
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
SUB_DIR = ROOT / "submissions"

CLASSES = ["neutrophil", "granulocyte_dim", "lymphocyte", "monocyte", "rbc"]
MACRO_MAP = {
    "neutrophil": "granulocyte",
    "granulocyte_dim": "granulocyte",
    "lymphocyte": "lymphocyte",
    "monocyte": "monocyte",
    "rbc": "rbc",
}
WBC_MACROS = ["granulocyte", "lymphocyte", "monocyte"]

STARTER_COLS = [
    "area_px", "diam_um", "eccentricity", "rel_mean", "rel_std",
    "rel_p10", "rel_p90", "gran_k5", "dark_frac_15", "bright_frac_10",
]


def clean_mat(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.nan_to_num(df[cols].to_numpy(dtype=np.float64), copy=True, nan=0.0, posinf=6.0, neginf=-6.0)


def compute_competition_macro_f1(y_true_macro: np.ndarray, y_pred_macro: np.ndarray) -> dict:
    wbc_mask = y_true_macro != "rbc"
    yt = y_true_macro[wbc_mask]
    yp = y_pred_macro[wbc_mask]
    f1s = {}
    for cls in WBC_MACROS:
        tp = float(np.sum((yt == cls) & (yp == cls)))
        fp = float(np.sum((yt != cls) & (yp == cls)))
        fn = float(np.sum((yt == cls) & (yp != cls)))
        denom = 2.0 * tp + fp + fn
        f1s[cls] = (2.0 * tp / denom) if denom > 0 else 0.0
    macro_f1 = float(np.mean(list(f1s.values())))
    acc_wbc = float(np.mean(yt == yp)) if len(yt) else 0.0
    wbc_to_rbc = int(np.sum(yp == "rbc"))
    rbc_recall = float(np.mean(y_pred_macro[~wbc_mask] == "rbc")) if (~wbc_mask).any() else 1.0
    return {
        "macro_f1": round(macro_f1, 4),
        "wbc_acc": round(acc_wbc, 4),
        "f1_granulocyte": round(f1s["granulocyte"], 4),
        "f1_lymphocyte": round(f1s["lymphocyte"], 4),
        "f1_monocyte": round(f1s["monocyte"], 4),
        "wbc_to_rbc_errors": wbc_to_rbc,
        "rbc_ghost_recall": round(rbc_recall, 4),
        "n_wbc": int(wbc_mask.sum()),
    }


def add_domain_feature_sets(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], list[str], list[str]]:
    """Build raw82, pure_rz_inv, uq_v1_large_q85, and dual_anchor_uq_inv feature sets."""
    meta_cols = {"cell_id", "split", "run_code", "instrument", "n_valid_frames", "bg_clean", "bg_std_clean"}
    raw_cols = sorted([c for c in df.columns if c not in meta_cols and not c.startswith("rz_")])
    out = df.copy()

    # Inherently monotonic / illumination-invariant shape, LBP, nuclear morphology, FFT & 6-frame dynamics
    geom_inv = [
        "circularity", "solidity", "eccentricity", "aspect_ratio",
        "hu0", "hu1", "area_ratio_6f", "diam_cv_6f", "ecc_std_6f",
        "ecc_max_6f", "focus_cv_6f", "theta_vel_mean_6f", "theta_vel_max_6f",
        "fft_low", "fft_mid", "fft_high", "fft_entropy",
        "glcm_homog", "glcm_energy", "glcm_entropy", "od_skew", "od_com_offset",
        "lbp_flat_frac", "lbp_edge_frac", "lbp_spot_frac", "lbp_nonunif_frac", "lbp_entropy",
        "nuc_area_ratio", "nuc_solidity", "best_nuc_solidity", "nuc_n_lobes",
        "nuc_eccentricity", "nuc_com_offset", "granulom_fine_to_coarse",
    ]

    # 1) Pure median-IQR robust-z per run
    new_cols: dict[str, np.ndarray] = {}
    rz_all = []
    for c in raw_cols:
        rz_col = f"rz_{c}"
        rz_all.append(rz_col)
        if rz_col not in out.columns:
            vals = np.zeros(len(out), dtype=np.float64)
            for _run, idx in out.groupby("run_code").groups.items():
                arr = out.loc[idx, c].to_numpy(dtype=np.float64)
                med = float(np.nanmedian(arr))
                q25, q75 = np.nanpercentile(arr, [25, 75])
                iqr = max(float(q75 - q25), 1e-4)
                vals[idx] = np.clip((arr - med) / iqr, -6.0, 6.0)
            new_cols[rz_col] = vals

    # 2) v1 Large-cell q85 multiplicative alignment
    tex_cols = [
        "gran_k3", "gran_k5", "gran_k9", "gran_erode_k5", "gran_erode_p90_k5", "best_gran_erode_k5",
        "sobel_erode_mean", "sobel_erode_p90", "lap_erode_std", "lap_erode_abs_mean", "best_lap_std",
        "glcm_contrast", "best_glcm_contrast", "granulom_r1", "granulom_r2", "granulom_r3", "granulom_r5",
        "nuc_od_contrast",
    ]
    od_cols = [
        "od_mean", "od_std", "od_p50", "od_p90", "od_iqr",
        "od_erode_mean", "od_erode_std", "od_erode_p90", "best_od_erode_mean",
        "od_integrated", "od_core", "od_mid", "od_rim", "dark_frac_15",
    ]
    scale_cols = tex_cols + od_cols
    tr_large = out[(out["split"] == "train") & (out["diam_um"] > 9.5)]

    uq_v1_cols = []
    for c in scale_cols:
        ref_q85 = max(float(np.percentile(tr_large[c], 85)), 1e-4)
        vals = np.zeros(len(out), dtype=np.float64)
        for _r, idx in out.groupby("run_code").groups.items():
            sub = out.loc[idx]
            lg = sub[sub["diam_um"] > 9.5]
            rq85 = max(float(np.percentile(lg[c] if len(lg) > 50 else sub[c], 85)), 1e-4)
            vals[idx] = np.clip(out.loc[idx, c].to_numpy(dtype=np.float64) * (ref_q85 / rq85), -2.0, 8.0 * ref_q85)
        new_cols[f"uq_{c}"] = vals
        uq_v1_cols.append(f"uq_{c}")

    # 3) v2 Dual-Anchor Alignment: anchor smooth floor (q20) AND large-cell ceiling (q85) for texture
    #    + damped q85**0.90 for OD (preserving zero-anchored RBC ghosts near 0.0!)
    tr_all = out[out["split"] == "train"]
    da_cols = []
    for c in tex_cols:
        ref_q20 = float(np.percentile(tr_all[c], 20))
        ref_q85 = max(float(np.percentile(tr_large[c], 85)), ref_q20 + 1e-4)
        vals = np.zeros(len(out), dtype=np.float64)
        for _r, idx in out.groupby("run_code").groups.items():
            sub = out.loc[idx]
            lg = sub[sub["diam_um"] > 9.5]
            rq20 = float(np.percentile(sub[c], 20))
            rq85 = max(float(np.percentile(lg[c] if len(lg) > 50 else sub[c], 85)), rq20 + 1e-4)
            gain = np.clip((ref_q85 - ref_q20) / (rq85 - rq20), 0.72, 1.38) ** 0.88
            arr = out.loc[idx, c].to_numpy(dtype=np.float64)
            vals[idx] = np.clip((arr - rq20) * gain + ref_q20, -2.0, 8.0 * ref_q85)
        new_cols[f"da_{c}"] = vals
        da_cols.append(f"da_{c}")

    for c in od_cols:
        ref_q85 = max(float(np.percentile(tr_large[c], 85)), 1e-4)
        vals = np.zeros(len(out), dtype=np.float64)
        for _r, idx in out.groupby("run_code").groups.items():
            sub = out.loc[idx]
            lg = sub[sub["diam_um"] > 9.5]
            rq85 = max(float(np.percentile(lg[c] if len(lg) > 50 else sub[c], 85)), 1e-4)
            gain = np.clip(ref_q85 / rq85, 0.72, 1.38) ** 0.90
            vals[idx] = np.clip(out.loc[idx, c].to_numpy(dtype=np.float64) * gain, -2.0, 8.0 * ref_q85)
        new_cols[f"da_{c}"] = vals
        da_cols.append(f"da_{c}")

    # Calibrate mask-width segmentation shift across instruments (q75 of WBCs > 9.0 um)
    tr_wbc = out[(out["split"] == "train") & (out["diam_um"] > 9.0)]
    for c, new_c in [("diam_um", "uq_diam_um"), ("major_um", "uq_major_um"), ("minor_um", "uq_minor_um")]:
        ref_q75 = max(float(np.percentile(tr_wbc[c], 75)), 1e-4)
        vals = np.zeros(len(out), dtype=np.float64)
        for _r, idx in out.groupby("run_code").groups.items():
            sub = out.loc[idx]
            lg = sub[sub["diam_um"] > 9.0]
            rq75 = max(float(np.percentile(lg[c] if len(lg) > 50 else sub[c], 75)), 1e-4)
            vals[idx] = out.loc[idx, c].to_numpy(dtype=np.float64) * (ref_q75 / rq75)
        new_cols[new_c] = vals
        uq_v1_cols.append(new_c)
        da_cols.append(new_c)

    # Dimensionless within-cell contrast ratios
    new_cols["ratio_gran_to_od"] = np.clip(out["gran_erode_k5"] / np.clip(out["od_erode_mean"], 0.03, None), 0.0, 200.0)
    new_cols["ratio_core_to_rim_od"] = np.clip(out["od_core"] / np.clip(out["od_rim"], 0.03, None), -1.0, 10.0)
    new_cols["ratio_best_to_med_gran"] = np.clip(out["best_gran_erode_k5"] / np.clip(out["gran_erode_k5"], 0.2, None), 0.2, 4.0)
    new_cols["ratio_nuc_to_cell_od"] = np.clip(out["nuc_od_contrast"] / np.clip(out["od_mean"], 0.03, None), -2.0, 15.0)
    within_ratios = ["ratio_gran_to_od", "ratio_core_to_rim_od", "ratio_best_to_med_gran", "ratio_nuc_to_cell_od"]

    rel_cols = []
    for new_c, src_c in [("rel_run_diam", "diam_um"), ("rel_run_od", "od_mean"), ("rel_run_od_er", "od_erode_mean"),
                         ("rel_run_gran", "gran_k5"), ("rel_run_gran_er", "gran_erode_k5")]:
        rel_cols.append(new_c)
        vals = np.zeros(len(out), dtype=np.float64)
        for _r, idx in out.groupby("run_code").groups.items():
            arr = out.loc[idx, src_c].to_numpy(dtype=np.float64)
            med = max(float(np.nanmedian(arr)), 1e-3)
            vals[idx] = np.clip(arr / med, -2.0, 6.0)
        new_cols[new_c] = vals

    if new_cols:
        out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)

    pure_rz_inv_cols = sorted(list(set([c for c in geom_inv if c != "od_com_offset"] + rz_all + rel_cols)))
    uq_v1_domain_cols = sorted(list(set(uq_v1_cols + geom_inv + within_ratios + rel_cols)))
    dual_anchor_cols = sorted(list(set(da_cols + geom_inv + within_ratios + rel_cols)))
    return out, raw_cols, pure_rz_inv_cols, uq_v1_domain_cols, dual_anchor_cols


def fit_ts_temperature(probs: np.ndarray, y_true_idx: np.ndarray) -> float:
    """1-parameter Temperature Scaling (bounds T >= 1.0 to avoid sharpening overfit across runs)."""
    eps = 1e-6
    logits = np.log(np.clip(probs, eps, 1.0 - eps))

    def nll(log_t: float) -> float:
        T = float(np.exp(log_t))
        scaled = logits / T
        scaled -= scaled.max(axis=1, keepdims=True)
        e = np.exp(scaled)
        p = e / e.sum(axis=1, keepdims=True)
        return -float(np.mean(np.log(np.clip(p[np.arange(len(y_true_idx)), y_true_idx], eps, 1.0))))

    res = minimize_scalar(nll, bounds=(0.0, 0.08), method="bounded")
    return float(np.exp(res.x))


def apply_ts(probs: np.ndarray, T: float) -> np.ndarray:
    eps = 1e-6
    logits = np.log(np.clip(probs, eps, 1.0 - eps))
    scaled = logits / T
    scaled -= scaled.max(axis=1, keepdims=True)
    e = np.exp(scaled)
    return e / e.sum(axis=1, keepdims=True)


def probs_to_macro_probs(p5: np.ndarray) -> np.ndarray:
    return np.column_stack([p5[:, 0] + p5[:, 1], p5[:, 2], p5[:, 3], p5[:, 4]])


def tune_asymmetric_rbc_tau(macro_probs: np.ndarray, y_true_macro: np.ndarray) -> float:
    best_score = -1.0
    best_tau = 0.85
    idx = np.argmax(macro_probs[:, :3], axis=1)
    for tau_rbc in [0.65, 0.75, 0.85, 0.90, 0.95]:
        is_rbc = macro_probs[:, 3] >= tau_rbc
        pred = np.array([WBC_MACROS[i] for i in idx], dtype=object)
        pred[is_rbc] = "rbc"
        met = compute_competition_macro_f1(y_true_macro, pred)
        obj = met["macro_f1"] - 0.0005 * met["wbc_to_rbc_errors"]
        if obj > best_score:
            best_score = obj
            best_tau = tau_rbc
    return float(best_tau)


def decode_predictions(p5: np.ndarray, tau_rbc: float) -> tuple[np.ndarray, np.ndarray]:
    mp = probs_to_macro_probs(p5)
    wbc_choice = np.argmax(mp[:, :3], axis=1)
    is_rbc = mp[:, 3] >= tau_rbc

    fine_pred = np.empty(len(p5), dtype=object)
    macro_pred = np.empty(len(p5), dtype=object)
    for i in range(len(p5)):
        if is_rbc[i]:
            fine_pred[i] = "rbc"
            macro_pred[i] = "rbc"
        elif wbc_choice[i] == 0:
            fine_pred[i] = "neutrophil" if p5[i, 0] >= p5[i, 1] else "granulocyte_dim"
            macro_pred[i] = "granulocyte"
        elif wbc_choice[i] == 1:
            fine_pred[i] = "lymphocyte"
            macro_pred[i] = "lymphocyte"
        else:
            fine_pred[i] = "monocyte"
            macro_pred[i] = "monocyte"
    return fine_pred, macro_pred


def make_model_factory(name: str, seed: int = 42):
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=1.0, random_state=seed
        )
    if name == "lgb":
        return lgb.LGBMClassifier(
            n_estimators=260, learning_rate=0.055, num_leaves=31, min_child_samples=20,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_alpha=0.3,
            reg_lambda=1.5, n_jobs=1, random_state=seed, verbose=-1
        )
    if name == "et":
        return ExtraTreesClassifier(
            n_estimators=260, max_features="sqrt", min_samples_leaf=3, n_jobs=1, random_state=seed
        )
    if name == "lr":
        return Pipeline([
            ("rs", RobustScaler()),
            ("ss", StandardScaler()),
            ("clf", LogisticRegression(C=0.6, max_iter=1500, random_state=seed)),
        ])
    if name == "mlp":
        return Pipeline([
            ("rs", RobustScaler()),
            ("ss", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.06, max_iter=400, early_stopping=True, random_state=seed)),
        ])
    raise ValueError(name)


def fit_estimator(clf, model_name: str, X: np.ndarray, y: np.ndarray, weights: np.ndarray | None):
    if weights is None:
        return clf.fit(X, y)
    if model_name in ("hgb", "lgb", "et"):
        return clf.fit(X, y, sample_weight=weights)
    if model_name == "lr":
        return clf.fit(X, y, clf__sample_weight=weights)
    return clf.fit(X, y)


def fit_predict_oof_split(
    df_tr: pd.DataFrame,
    cols: list[str],
    y_col: str,
    groups: np.ndarray,
    model_name: str,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    X = clean_mat(df_tr, cols)
    y_str = df_tr[y_col].to_numpy()
    cls_to_i = {c: i for i, c in enumerate(CLASSES)}
    y = np.array([cls_to_i[s] for s in y_str], dtype=int)

    oof = np.zeros((len(df_tr), len(CLASSES)), dtype=np.float64)
    for g in np.unique(groups):
        va_mask = groups == g
        tr_mask = ~va_mask
        clf = make_model_factory(model_name)
        fit_estimator(clf, model_name, X[tr_mask], y[tr_mask], weights[tr_mask] if weights is not None else None)
        p = clf.predict_proba(X[va_mask])
        full_p = np.zeros((va_mask.sum(), len(CLASSES)), dtype=np.float64)
        for j, c_idx in enumerate(clf.classes_):
            full_p[:, int(c_idx)] = p[:, j]
        oof[va_mask] = full_p
    return oof, time.perf_counter() - t0


def fit_simplex_stack_weights(prob_list: list[np.ndarray], y_true_idx: np.ndarray) -> np.ndarray:
    """Fit non-negative convex simplex weights across base models by regularized OOF NLL."""
    m = len(prob_list)
    n = len(y_true_idx)
    idx_ar = np.arange(n)
    p_stack = np.stack(prob_list, axis=0)  # (M, N, K)

    def obj(w: np.ndarray) -> float:
        mix = np.tensordot(w, p_stack, axes=(0, 0))
        p_y = np.clip(mix[idx_ar, y_true_idx], 1e-6, 1.0)
        # Gentle L2 shrinkage toward balanced ensemble prevents 1-model collapse
        return -float(np.mean(np.log(p_y))) + 0.015 * float(np.sum((w - 1.0 / m) ** 2))

    res = minimize(
        obj,
        np.full(m, 1.0 / m),
        method="SLSQP",
        bounds=[(0.05, 0.50)] * m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w = np.clip(res.x, 0.05, 0.50)
    return w / w.sum()


def build_stack_features(prob_list: list[np.ndarray]) -> np.ndarray:
    """Log-odds feature matrix across base learners for stacking."""
    blocks = [np.log(np.clip(p, 1e-4, 1.0)) for p in prob_list]
    return np.hstack(blocks)


def adversarial_auc_check(df: pd.DataFrame, cols: list[str]) -> dict:
    tr = df[df["split"] == "train"]
    X_tr = StandardScaler().fit_transform(clean_mat(tr, cols))
    y_inst = (tr["instrument"] == "B").astype(int).to_numpy()
    p_inst = cross_val_predict(LogisticRegression(C=0.5, max_iter=1000), X_tr, y_inst, cv=4, method="predict_proba")[:, 1]
    max_single_auc, max_feat = 0.5, ""
    for j, c in enumerate(cols):
        auc = roc_auc_score(y_inst, X_tr[:, j])
        auc = max(auc, 1.0 - auc)
        if auc > max_single_auc:
            max_single_auc, max_feat = auc, c
    return {
        "auc_inst_a_vs_b_multivariate": round(float(roc_auc_score(y_inst, p_inst)), 4),
        "max_single_feature_inst_auc": round(float(max_single_auc), 4),
        "max_single_feature_name": max_feat,
    }


def saerens_mlls_em(macro_probs: np.ndarray, train_priors: np.ndarray, n_iter: int = 50) -> np.ndarray:
    """Unsupervised Saerens et al. (2002) EM prior estimation on an unlabeled run."""
    pi_hat = train_priors.copy()
    p_clip = np.clip(macro_probs, 1e-6, 1.0)
    for _ in range(n_iter):
        ratio = pi_hat / np.clip(train_priors, 1e-6, None)
        q = p_clip * ratio[None, :]
        q /= q.sum(axis=1, keepdims=True)
        pi_hat = q.mean(axis=0)
    return pi_hat


def compute_test_ood_and_mlls_audit(
    X_tr: np.ndarray, X_te: np.ndarray, p_te_cal: np.ndarray, te_runs: np.ndarray, train_macro_priors: np.ndarray
) -> dict:
    """Compute Mahalanobis OOD exceedance, prediction entropy, low-conf fraction, and MLLS priors per R5-R8."""
    scaler = StandardScaler().fit(X_tr)
    Z_tr = scaler.transform(X_tr)
    Z_te = scaler.transform(X_te)
    cov = np.cov(Z_tr, rowvar=False)
    # Regularized shrinkage covariance for numerical stability
    d = cov.shape[0]
    cov_reg = 0.85 * cov + 0.15 * np.eye(d)
    prec = np.linalg.inv(cov_reg)
    mu = Z_tr.mean(axis=0)

    def maha_sq(Z: np.ndarray) -> np.ndarray:
        diff = Z - mu[None, :]
        return np.sum((diff @ prec) * diff, axis=1)

    d2_tr = maha_sq(Z_tr)
    d2_te = maha_sq(Z_te)
    ood_thr_95 = float(np.percentile(d2_tr, 95))

    mp_te = probs_to_macro_probs(p_te_cal)
    ent = -np.sum(np.clip(p_te_cal, 1e-9, 1.0) * np.log(np.clip(p_te_cal, 1e-9, 1.0)), axis=1)
    max_p = p_te_cal.max(axis=1)

    out = {}
    macro_names = ["granulocyte", "lymphocyte", "monocyte", "rbc"]
    for r in ["R5", "R6", "R7", "R8"]:
        m = te_runs == r
        pi_mlls = saerens_mlls_em(mp_te[m], train_macro_priors)
        out[r] = {
            "n": int(m.sum()),
            "mean_entropy": round(float(ent[m].mean()), 4),
            "low_conf_lt075_pct": round(float(100.0 * np.mean(max_p[m] < 0.75)), 2),
            "mahalanobis_ood_p95_pct": round(float(100.0 * np.mean(d2_te[m] > ood_thr_95)), 2),
            "mlls_estimated_macro_priors": {k: round(float(v), 4) for k, v in zip(macro_names, pi_mlls)},
        }
    return out


def run_ablation_and_submissions():
    t_total_start = time.perf_counter()
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    feat_raw = pd.read_parquet(OUT_DIR / "features_all.parquet")
    v1_lbl = pd.read_csv(OUT_DIR / "train_labels_v1_fl_only.csv", dtype={"cell_id": str})
    v2_lbl = pd.read_csv(OUT_DIR / "train_labels_v2_joint_em.csv", dtype={"cell_id": str})

    df_full, raw_cols, pure_rz_cols, uq_v1_cols, dual_cols = add_domain_feature_sets(feat_raw)
    tr_df = df_full[df_full["split"] == "train"].reset_index(drop=True)
    te_df = df_full[df_full["split"] == "test"].reset_index(drop=True)

    tr_df = tr_df.merge(v1_lbl[["cell_id", "label", "macro_label"]].rename(
        columns={"label": "y_v1", "macro_label": "y_v1_macro"}), on="cell_id", how="left")
    tr_df = tr_df.merge(v2_lbl[[
        "cell_id", "label", "macro_label", "sample_weight", "trust_zone", "is_pure_fl_anchor"
    ]].rename(columns={"label": "y_v2", "macro_label": "y_v2_macro"}), on="cell_id", how="left")

    runs = tr_df["run_code"].to_numpy()
    insts = tr_df["instrument"].to_numpy()
    y_v2_macro = tr_df["y_v2_macro"].to_numpy()
    y_tr_idx = np.array([CLASSES.index(s) for s in tr_df["y_v2"]], dtype=int)
    z_in_mask = (tr_df["trust_zone"] == "Z_in_anchor").to_numpy()
    pure_fl_mask = tr_df["is_pure_fl_anchor"].to_numpy().astype(bool)
    sw = tr_df["sample_weight"].to_numpy(dtype=np.float64)

    ablation_rows = []

    def eval_oof(step_name: str, p5: np.ndarray, train_sec: float, tau_rbc: float | None = None):
        if tau_rbc is None:
            idx = np.argmax(p5, axis=1)
            fine = np.array([CLASSES[i] for i in idx], dtype=object)
            macro = np.array([MACRO_MAP[c] for c in fine], dtype=object)
        else:
            fine, macro = decode_predictions(p5, tau_rbc)
        res_all = compute_competition_macro_f1(y_v2_macro, macro)
        res_zin = compute_competition_macro_f1(y_v2_macro[z_in_mask], macro[z_in_mask])
        pure_fl_recall = float(np.mean(y_v2_macro[pure_fl_mask] == macro[pure_fl_mask]))
        per_run_f1 = {
            r: compute_competition_macro_f1(y_v2_macro[runs == r], macro[runs == r])["macro_f1"]
            for r in ["R1", "R2", "R3", "R4"]
        }
        entry = {
            "step": step_name,
            "train_sec": round(train_sec, 2),
            "loro_v2_macro_f1": res_all["macro_f1"],
            "loro_zin_anchor_f1": res_zin["macro_f1"],
            "pure_fl_anchor_recall": round(pure_fl_recall, 4),
            "wbc_acc": res_all["wbc_acc"],
            "f1_gran": res_all["f1_granulocyte"],
            "f1_lym": res_all["f1_lymphocyte"],
            "f1_mono": res_all["f1_monocyte"],
            "wbc_to_rbc": res_all["wbc_to_rbc_errors"],
            "rbc_recall": res_all["rbc_ghost_recall"],
            **{f"f1_{r}": v for r, v in per_run_f1.items()},
        }
        ablation_rows.append(entry)
        print(f"  [done {step_name}] LORO={entry['loro_v2_macro_f1']:.4f} mono={entry['f1_mono']:.4f} Z_in={entry['loro_zin_anchor_f1']:.4f} ({train_sec:.1f}s)", flush=True)
        return fine, macro, entry

    # --- A0..A3c: Apples-to-apples LightGBM feature & label progression ---
    p_a0, t_a0 = fit_predict_oof_split(tr_df, STARTER_COLS, "y_v1", runs, "lgb")
    eval_oof("A0_starter_v1_fl_only_lgbm", p_a0, t_a0)
    clf_sub1 = make_model_factory("lgb").fit(clean_mat(tr_df, STARTER_COLS), np.array([CLASSES.index(s) for s in tr_df["y_v1"]], dtype=int))
    pd.DataFrame({
        "cell_id": te_df["cell_id"],
        "label": np.array([CLASSES[i] for i in clf_sub1.predict(clean_mat(te_df, STARTER_COLS))], dtype=object),
    }).to_csv(SUB_DIR / "sub1_baseline.csv", index=False)

    p_a1, t_a1 = fit_predict_oof_split(tr_df, STARTER_COLS, "y_v2", runs, "lgb", sw)
    eval_oof("A1_joint_em_v2_starter10_lgbm", p_a1, t_a1)

    p_a2, t_a2 = fit_predict_oof_split(tr_df, raw_cols, "y_v2", runs, "lgb", sw)
    eval_oof("A2_joint_em_raw82_lgbm", p_a2, t_a2)

    p_a3rz, t_a3rz = fit_predict_oof_split(tr_df, pure_rz_cols, "y_v2", runs, "lgb", sw)
    eval_oof("A3a_pure_rz_inv_lgbm", p_a3rz, t_a3rz)

    p_a3v1, t_a3v1 = fit_predict_oof_split(tr_df, uq_v1_cols, "y_v2", runs, "lgb", sw)
    eval_oof("A3b_uq_v1_q85_inv_lgbm", p_a3v1, t_a3v1)

    p_lgb, t_lgb = fit_predict_oof_split(tr_df, dual_cols, "y_v2", runs, "lgb", sw)
    eval_oof("A3c_dual_anchor_uq_inv_lgbm", p_lgb, t_lgb)

    # Feature-set adversarial AUC audit
    adv_raw = adversarial_auc_check(df_full, raw_cols)
    adv_rz = adversarial_auc_check(df_full, pure_rz_cols)
    adv_dual = adversarial_auc_check(df_full, dual_cols)

    # Test R5-R8 check across raw82 vs pure_rz vs dual_anchor (sub2)
    clf_raw_lgb = make_model_factory("lgb").fit(clean_mat(tr_df, raw_cols), y_tr_idx, sample_weight=sw)
    te_raw_pred = np.array([MACRO_MAP[CLASSES[i]] for i in clf_raw_lgb.predict(clean_mat(te_df, raw_cols))], dtype=object)

    clf_rz_lgb = make_model_factory("lgb").fit(clean_mat(tr_df, pure_rz_cols), y_tr_idx, sample_weight=sw)
    te_rz_pred = np.array([MACRO_MAP[CLASSES[i]] for i in clf_rz_lgb.predict(clean_mat(te_df, pure_rz_cols))], dtype=object)

    X_tr_da = clean_mat(tr_df, dual_cols)
    X_te_da = clean_mat(te_df, dual_cols)
    clf_sub2 = make_model_factory("lgb").fit(X_tr_da, y_tr_idx, sample_weight=sw)
    sub2_pred = np.array([CLASSES[i] for i in clf_sub2.predict(X_te_da)], dtype=object)
    te_da_macro = np.array([MACRO_MAP[c] for c in sub2_pred], dtype=object)
    pd.DataFrame({"cell_id": te_df["cell_id"], "label": sub2_pred}).to_csv(SUB_DIR / "sub2_joint_em_domain_inv.csv", index=False)

    # --- A4: Diverse Base Learners on dual_anchor_uq_inv ---
    p_hgb, t_hgb = fit_predict_oof_split(tr_df, dual_cols, "y_v2", runs, "hgb", sw)
    eval_oof("A4a_dual_inv_hgb", p_hgb, t_hgb)

    p_et, t_et = fit_predict_oof_split(tr_df, dual_cols, "y_v2", runs, "et", sw)
    eval_oof("A4b_dual_inv_extratrees", p_et, t_et)

    p_lr, t_lr = fit_predict_oof_split(tr_df, dual_cols, "y_v2", runs, "lr", sw)
    eval_oof("A4c_dual_inv_logreg", p_lr, t_lr)

    p_mlp, t_mlp = fit_predict_oof_split(tr_df, dual_cols, "y_v2", runs, "mlp", sw)
    eval_oof("A4d_dual_inv_mlp_128_64", p_mlp, t_mlp)

    # --- A5: Strictly Nested LORO Convex Simplex Stacking over 5 Diverse Base Learners ---
    base_oofs = [p_lgb, p_mlp, p_hgb, p_et, p_lr]
    p_ens = np.zeros_like(p_lgb)
    fold_stack_weights = {}
    for r in ["R1", "R2", "R3", "R4"]:
        va = runs == r
        tr_m = ~va
        w_fold = fit_simplex_stack_weights([p[tr_m] for p in base_oofs], y_tr_idx[tr_m])
        fold_stack_weights[r] = [round(float(x), 3) for x in w_fold]
        mix_va = sum(float(wt) * p[va] for wt, p in zip(w_fold, base_oofs))
        p_ens[va] = mix_va / mix_va.sum(axis=1, keepdims=True)
    w_stack_glob = fit_simplex_stack_weights(base_oofs, y_tr_idx)
    t_ens = t_lgb + t_hgb + t_et + t_lr + t_mlp
    eval_oof("A5_nested_oof_stacking_ensemble", p_ens, t_ens)
    print(f"  [Stack Weights LGBM/MLP/HGB/ET/LR] global={[round(float(x), 3) for x in w_stack_glob]}", flush=True)

    # --- A6: Nested 1-Param Temperature Scaling + Asymmetric RBC Safety Rule ---
    p_ens_cal = np.zeros_like(p_ens)
    pred_a6_fine = np.empty(len(tr_df), dtype=object)
    pred_a6_macro = np.empty(len(tr_df), dtype=object)
    nested_params = {}
    for r in ["R1", "R2", "R3", "R4"]:
        va = runs == r
        tr_m = ~va
        T_r = fit_ts_temperature(p_ens[tr_m], y_tr_idx[tr_m])
        cal_tr = apply_ts(p_ens[tr_m], T_r)
        cal_va = apply_ts(p_ens[va], T_r)
        tau_r = tune_asymmetric_rbc_tau(probs_to_macro_probs(cal_tr), y_v2_macro[tr_m])
        f_va, m_va = decode_predictions(cal_va, tau_r)
        p_ens_cal[va] = cal_va
        pred_a6_fine[va] = f_va
        pred_a6_macro[va] = m_va
        nested_params[r] = {"T": round(T_r, 4), "tau_rbc": round(tau_r, 3)}

    res_a6_all = compute_competition_macro_f1(y_v2_macro, pred_a6_macro)
    res_a6_zin = compute_competition_macro_f1(y_v2_macro[z_in_mask], pred_a6_macro[z_in_mask])
    pure_fl_rec_a6 = round(float(np.mean(y_v2_macro[pure_fl_mask] == pred_a6_macro[pure_fl_mask])), 4)
    per_run_a6 = {r: compute_competition_macro_f1(y_v2_macro[runs == r], pred_a6_macro[runs == r])["macro_f1"] for r in ["R1", "R2", "R3", "R4"]}
    ablation_rows.append({
        "step": "A6_calibrated_stack_rbc_safe",
        "train_sec": round(t_ens, 2),
        "loro_v2_macro_f1": res_a6_all["macro_f1"],
        "loro_zin_anchor_f1": res_a6_zin["macro_f1"],
        "pure_fl_anchor_recall": pure_fl_rec_a6,
        "wbc_acc": res_a6_all["wbc_acc"],
        "f1_gran": res_a6_all["f1_granulocyte"],
        "f1_lym": res_a6_all["f1_lymphocyte"],
        "f1_mono": res_a6_all["f1_monocyte"],
        "wbc_to_rbc": res_a6_all["wbc_to_rbc_errors"],
        "rbc_recall": res_a6_all["rbc_ghost_recall"],
        **{f"f1_{r}": v for r, v in per_run_a6.items()},
    })
    print(f"  [done A6_calibrated_stack_rbc_safe] LORO={res_a6_all['macro_f1']:.4f} mono={res_a6_all['f1_monocyte']:.4f} Z_in={res_a6_zin['macro_f1']:.4f}", flush=True)

    T_glob = fit_ts_temperature(p_ens, y_tr_idx)
    cal_glob = apply_ts(p_ens, T_glob)
    tau_glob = tune_asymmetric_rbc_tau(probs_to_macro_probs(cal_glob), y_v2_macro)

    tau_sweep = []
    for tau in [0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 1.01]:
        _, m_sw = decode_predictions(p_ens_cal, tau)
        met = compute_competition_macro_f1(y_v2_macro, m_sw)
        tau_sweep.append({
            "tau_rbc": tau,
            "macro_f1": met["macro_f1"],
            "wbc_to_rbc_errors": met["wbc_to_rbc_errors"],
            "rbc_ghost_recall": met["rbc_ghost_recall"],
            "f1_lymphocyte": met["f1_lymphocyte"],
        })

    nll_before = float(log_loss(y_tr_idx, p_ens / p_ens.sum(axis=1, keepdims=True)))
    nll_after = float(log_loss(y_tr_idx, cal_glob / cal_glob.sum(axis=1, keepdims=True)))
    nll_nested = float(log_loss(y_tr_idx, p_ens_cal / p_ens_cal.sum(axis=1, keepdims=True)))

    # --- Leave-One-Instrument-Out (Inst A <-> Inst B): raw82 vs pure_rz vs uq_v1 vs dual_anchor ---
    lio_results = {}
    for feat_label, cols in [("raw82", raw_cols), ("pure_rz_inv", pure_rz_cols),
                             ("uq_v1_large_q85", uq_v1_cols), ("dual_anchor_uq_inv", dual_cols)]:
        p_lio, _ = fit_predict_oof_split(tr_df, cols, "y_v2", insts, "lgb", sw)
        m_lio = np.array([MACRO_MAP[CLASSES[i]] for i in np.argmax(p_lio, axis=1)], dtype=object)
        lio_results[feat_label] = {
            "overall_f1": compute_competition_macro_f1(y_v2_macro, m_lio)["macro_f1"],
            "train_A_test_B_f1": compute_competition_macro_f1(y_v2_macro[insts == "B"], m_lio[insts == "B"])["macro_f1"],
            "train_B_test_A_f1": compute_competition_macro_f1(y_v2_macro[insts == "A"], m_lio[insts == "A"])["macro_f1"],
        }

    # --- OOS-Poison Check (`bg_clean` added) ---
    p_bg_poison, _ = fit_predict_oof_split(tr_df, raw_cols + ["bg_clean", "bg_std_clean"], "y_v2", insts, "lgb", sw)
    m_bg_poison = np.array([MACRO_MAP[CLASSES[i]] for i in np.argmax(p_bg_poison, axis=1)], dtype=object)
    lio_results["raw_plus_bg_poison"] = {
        "overall_f1": compute_competition_macro_f1(y_v2_macro, m_bg_poison)["macro_f1"],
        "train_A_test_B_f1": compute_competition_macro_f1(y_v2_macro[insts == "B"], m_bg_poison[insts == "B"])["macro_f1"],
        "train_B_test_A_f1": compute_competition_macro_f1(y_v2_macro[insts == "A"], m_bg_poison[insts == "A"])["macro_f1"],
    }

    # --- Pure Temporal Shift on Instrument B: R1 (202608) <-> R4 (202609) ---
    b_df = tr_df[insts == "B"].reset_index(drop=True)
    p_temp, _ = fit_predict_oof_split(
        b_df, dual_cols, "y_v2", b_df["run_code"].to_numpy(), "lgb", b_df["sample_weight"].to_numpy()
    )
    m_temp = np.array([MACRO_MAP[CLASSES[i]] for i in np.argmax(p_temp, axis=1)], dtype=object)
    y_b = b_df["y_v2_macro"].to_numpy()
    r_b = b_df["run_code"].to_numpy()
    temporal_shift = {
        "train_R1_202608_test_R4_202609_f1": compute_competition_macro_f1(y_b[r_b == "R4"], m_temp[r_b == "R4"])["macro_f1"],
        "train_R4_202609_test_R1_202608_f1": compute_competition_macro_f1(y_b[r_b == "R1"], m_temp[r_b == "R1"])["macro_f1"],
    }

    # --- Fit Final Full-Train 5-Model Stacking Ensemble & Predict Test ---
    t_final_fit = time.perf_counter()
    te_p_list = []
    final_models = {}
    for m_name in ["lgb", "mlp", "hgb", "et", "lr"]:
        clf = make_model_factory(m_name)
        fit_estimator(clf, m_name, X_tr_da, y_tr_idx, sw)
        te_p_list.append(clf.predict_proba(X_te_da))
        final_models[m_name] = clf

    p_te_ens = sum(float(wt) * p for wt, p in zip(w_stack_glob, te_p_list))
    p_te_ens /= p_te_ens.sum(axis=1, keepdims=True)
    final_fit_sec = round(time.perf_counter() - t_final_fit, 2)

    p_te_cal = apply_ts(p_te_ens, T_glob)
    te_fine, te_macro = decode_predictions(p_te_cal, tau_glob)

    sub3_df = pd.DataFrame({"cell_id": te_df["cell_id"], "label": te_fine})
    sub3_df.to_csv(SUB_DIR / "sub3_final_calibrated.csv", index=False)
    sub3_df.to_csv(ROOT / "predictions.csv", index=False)
    (ROOT / "class_map.json").write_text(json.dumps(MACRO_MAP, ensure_ascii=False, indent=2), encoding="utf-8")

    lgb_imp = sorted(
        zip(dual_cols, final_models["lgb"].feature_importances_.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )[:20]

    # Save OOF predictions (for error autopsy & fig5/fig7)
    oof_save = pd.DataFrame({
        "cell_id": tr_df["cell_id"],
        "run_code": tr_df["run_code"],
        "instrument": tr_df["instrument"],
        "y_v2": tr_df["y_v2"],
        "y_v2_macro": y_v2_macro,
        "trust_zone": tr_df["trust_zone"],
        "is_pure_fl_anchor": pure_fl_mask,
        "pred_a6_fine": pred_a6_fine,
        "pred_a6_macro": pred_a6_macro,
    })
    for j, c in enumerate(CLASSES):
        oof_save[f"prob_ens_{c}"] = p_ens[:, j]
        oof_save[f"prob_cal_{c}"] = p_ens_cal[:, j]
    oof_save.to_parquet(OUT_DIR / "oof_predictions.parquet", index=False)

    # Test OOD & Saerens MLLS-EM Audit
    train_macro_priors = np.array([np.mean(y_v2_macro == m) for m in ["granulocyte", "lymphocyte", "monocyte", "rbc"]])
    test_ood_mlls = compute_test_ood_and_mlls_audit(X_tr_da, X_te_da, p_te_cal, te_df["run_code"].to_numpy(), train_macro_priors)

    macro_labels_order = ["granulocyte", "lymphocyte", "monocyte", "rbc"]
    cm_macro = confusion_matrix(y_v2_macro, pred_a6_macro, labels=macro_labels_order).tolist()

    te_check = te_df[["cell_id", "run_code", "instrument", "diam_um", "od_mean", "gran_k5"]].copy()
    te_check["pred_raw82"] = te_raw_pred
    te_check["pred_rz"] = te_rz_pred
    te_check["pred_da_lgb"] = te_da_macro
    te_check["pred_label"] = te_fine
    te_check["pred_macro"] = te_macro

    r8_comparison = {
        "raw82_lgb": pd.Series(te_raw_pred[te_check["run_code"] == "R8"]).value_counts().to_dict(),
        "pure_rz_lgb": pd.Series(te_rz_pred[te_check["run_code"] == "R8"]).value_counts().to_dict(),
        "dual_anchor_lgb": pd.Series(te_da_macro[te_check["run_code"] == "R8"]).value_counts().to_dict(),
        "final_sub3_calibrated": pd.Series(te_macro[te_check["run_code"] == "R8"]).value_counts().to_dict(),
    }

    te_morph = {}
    for cls, grp in te_check.groupby("pred_label"):
        te_morph[cls] = {
            "n": int(len(grp)),
            "pct": round(100.0 * len(grp) / len(te_check), 2),
            "diam_um_med": round(float(grp["diam_um"].median()), 3),
            "od_mean_med": round(float(grp["od_mean"].median()), 4),
            "gran_med": round(float(grp["gran_k5"].median()), 3),
        }

    summary = {
        "version": "1.0",
        "total_pipeline_sec": round(time.perf_counter() - t_total_start, 2),
        "final_5model_fit_sec": final_fit_sec,
        "uq_inv_feature_cols": dual_cols,
        "n_dual_inv_features": len(dual_cols),
        "feature_set_shift_aucs": {
            "raw82": adv_raw,
            "pure_rz_inv": adv_rz,
            "dual_anchor_uq_inv": adv_dual,
        },
        "ablation_ladder": ablation_rows,
        "leave_one_instrument_out": lio_results,
        "temporal_shift_inst_B": temporal_shift,
        "r8_defocus_comparison": r8_comparison,
        "test_ood_and_mlls_audit": test_ood_mlls,
        "bcts_calibration": {
            "oof_nll_before": round(nll_before, 4),
            "oof_nll_after": round(nll_after, 4),
            "oof_nll_nested_loro": round(nll_nested, 4),
            "global_T": round(T_glob, 4),
            "global_tau_rbc": round(tau_glob, 3),
            "stack_weights_global": {k: round(float(v), 3) for k, v in zip(["lgb", "mlp", "hgb", "et", "lr"], w_stack_glob)},
            "nested_fold_params": nested_params,
            "tau_rbc_sweep": tau_sweep,
        },
        "confusion_matrix_macro_order": macro_labels_order,
        "confusion_matrix_macro_a6": cm_macro,
        "top20_lgbm_features": [{"feature": f, "importance": int(v)} for f, v in lgb_imp],
        "test_counts_by_run_fine": pd.crosstab(te_check["run_code"], te_check["pred_label"]).to_dict(),
        "test_counts_by_run_macro": pd.crosstab(te_check["run_code"], te_check["pred_macro"]).to_dict(),
        "test_counts_by_run_raw82": pd.crosstab(te_check["run_code"], te_check["pred_raw82"]).to_dict(),
        "test_pred_morph_summary": te_morph,
    }
    (OUT_DIR / "metrics_and_ablation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== ABLATION LADDER (LORO 4-FOLD) ===")
    print(pd.DataFrame(ablation_rows)[["step", "train_sec", "loro_v2_macro_f1", "loro_zin_anchor_f1", "f1_mono", "wbc_to_rbc", "rbc_recall"]].to_string(index=False))
    print("\n=== LEAVE-ONE-INSTRUMENT-OUT (A <-> B) ===")
    print(json.dumps(lio_results, indent=2))
    print("\n=== TEST OOD & SAERENS MLLS-EM AUDIT ===")
    print(json.dumps(test_ood_mlls, indent=2))
    print("\n=== R8 DEFOCUS RESCUE COMPARISON ===")
    print(json.dumps(r8_comparison, indent=2))
    print("\n=== FINAL SUB3 TEST PREDICTIONS BY RUN (R5-R8) ===")
    print(pd.crosstab(te_check["run_code"], te_check["pred_label"]))
    print(f"\nCalibration NLL: {nll_before:.4f} -> {nll_after:.4f} (nested={nll_nested:.4f}) | Global tau_rbc={tau_glob:.3f}")
    print(f"Final 5-model CPU fit time: {final_fit_sec}s | Total script time: {summary['total_pipeline_sec']}s")


if __name__ == "__main__":
    run_ablation_and_submissions()
