"""Self-contained synthetic demo for Brightfield-WBC-Classifier (CPU-only, zero external data).

Generates deterministic 6-frame 96x96 brightfield + 3-channel fluorescence cell tensors
across 4 training runs (R1-R4, Instruments A & B) and 4 test runs (R5-R8, including
cross-instrument contour shift and R8 optical defocus), then runs:
  1. Two-stage crosstalk-cleaned fluorescence + morphology joint EM labeling
  2. 82-feature 6-frame biophysical / nuclear-morphology / LBP / FFT extraction
  3. 78-feature dual-anchor domain alignment + 5-model CPU ensemble (LGBM, MLP, HGB, ET, LR)
  4. Nested LORO validation, Leave-One-Instrument-Out (A <-> B) audit, and test OOD/MLLS check
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import add_unsupervised_run_alignment, extract_cell_6frame_features
from src.labeling_engine import (
    CLASSES,
    MACRO_MAP,
    build_v1_fl_only_labels,
    build_v2_joint_em_labels,
    extract_clean_fl_and_bf_anchors,
)
from src.modeling_and_validation import (
    add_domain_feature_sets,
    apply_ts,
    clean_mat,
    compute_competition_macro_f1,
    compute_test_ood_and_mlls_audit,
    decode_predictions,
    fit_estimator,
    fit_predict_oof_split,
    fit_simplex_stack_weights,
    fit_ts_temperature,
    make_model_factory,
    probs_to_macro_probs,
    tune_asymmetric_rbc_tau,
)

PIXEL_UM = 0.1625

RUN_META = {
    "R1": ("train", "B", ("CD14", "CD56", "CD16")),
    "R2": ("train", "A", ("CD16", "FceRIa", "CD14")),
    "R3": ("train", "A", ("CD16", "CCR3", "CD14")),
    "R4": ("train", "B", ("CD16", "CD56", "CD14")),
    "R5": ("test", "A", None),
    "R6": ("test", "B", None),
    "R7": ("test", "B", None),
    "R8": ("test", "A", None),
}


def _make_cell_bf_and_fl(
    rng: np.random.Generator,
    true_cls: str,
    run_code: str,
    instrument: str,
    is_nk: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Synthesize a physically grounded 6-frame 96x96 brightfield cell + optional 3ch FL."""
    h, w = 96, 96
    yy, xx = np.indices((h, w), dtype=np.float32)

    base_diam = {
        "neutrophil": 10.75,
        "granulocyte_dim": 11.20,
        "lymphocyte": 9.15,
        "monocyte": 11.25,
        "rbc": 8.05,
    }[true_cls]
    diam_um = float(base_diam + rng.normal(0.0, 0.28))
    r_px = (diam_um / 2.0) / PIXEL_UM

    bg_level = 152.0 if instrument == "A" else 140.0
    bg_noise = 2.0 if instrument == "A" else 2.8
    contrast_scale = 0.86 if instrument == "A" else 1.0
    is_defocus = run_code == "R8"

    bf6 = np.zeros((6, h, w), dtype=np.uint8)
    bfm6 = np.zeros((6, h, w), dtype=np.uint8)

    theta0 = float(rng.uniform(0.0, np.pi))
    omega = float(rng.normal(0.18 if true_cls == "rbc" else 0.08, 0.03))
    ecc_amp = 0.20 if true_cls == "rbc" else 0.07

    for f in range(6):
        cy = 47.5 + float(rng.normal(0.0, 0.8))
        cx = 47.5 + float(rng.normal(0.0, 0.8))
        th = theta0 + f * omega
        cos_t, sin_t = np.cos(th), np.sin(th)
        dy = yy - cy
        dx = xx - cx
        u = dy * cos_t + dx * sin_t
        v = -dy * sin_t + dx * cos_t
        aspect = 1.0 + ecc_amp * (0.5 + 0.5 * np.sin(f * 0.9))
        rad = np.hypot(u / aspect, v * np.sqrt(aspect))
        mask = rad <= r_px

        img = np.full((h, w), bg_level, dtype=np.float32)

        if true_cls == "rbc":
            # Ultra-smooth, near-zero OD ghost with subtle biconcave central pallor
            pallor = np.exp(-((rad / max(r_px * 0.45, 1.0)) ** 2)) * 3.0
            rim = np.exp(-(((rad - r_px * 0.78) / 3.0) ** 2)) * 2.5
            img[mask] = bg_level + pallor[mask] - rim[mask]
        elif true_cls == "lymphocyte":
            # Smooth round central nucleus, moderate OD, low cytoplasmic granularity
            nuc = rad <= (r_px * 0.66)
            img[mask] -= 16.0 * contrast_scale
            img[nuc] -= 18.0 * contrast_scale
            img[mask] += rng.normal(0.0, 3.0 * contrast_scale, size=int(mask.sum())).astype(np.float32)
        elif true_cls == "monocyte":
            # Kidney-bean indented nucleus (circle minus off-center indentation) + moderate texture
            nc_y = cy + r_px * 0.14 * np.sin(th)
            nc_x = cx + r_px * 0.14 * np.cos(th)
            notch_y = nc_y - r_px * 0.36 * np.cos(th)
            notch_x = nc_x + r_px * 0.36 * np.sin(th)
            d_nuc = np.hypot(yy - nc_y, xx - nc_x)
            d_notch = np.hypot(yy - notch_y, xx - notch_x)
            nuc = mask & (d_nuc <= r_px * 0.60) & (d_notch > r_px * 0.28)
            img[mask] -= 18.0 * contrast_scale
            img[nuc] -= 26.0 * contrast_scale
            tex = rng.normal(0.0, 5.2 * contrast_scale, size=(h, w)).astype(np.float32)
            tex = cv2.GaussianBlur(tex, (3, 3), 0.7)
            img[mask] += tex[mask]
        elif true_cls == "neutrophil":
            # Multi-lobed (3-lobe) dark nucleus + 2px-scale cytoplasmic granules
            img[mask] -= 30.0 * contrast_scale
            nuc = np.zeros_like(mask)
            for k in range(3):
                ang = th + k * (2.0 * np.pi / 3.0)
                ly = cy + r_px * 0.34 * np.sin(ang)
                lx = cx + r_px * 0.34 * np.cos(ang)
                nuc |= mask & (np.hypot(yy - ly, xx - lx) <= r_px * 0.24)
            img[nuc] -= 34.0 * contrast_scale
            gran = rng.normal(0.0, 26.0 * contrast_scale, size=(h, w)).astype(np.float32)
            gran = cv2.GaussianBlur(gran, (3, 3), 0.55)
            img[mask] += gran[mask]
        elif true_cls == "granulocyte_dim":
            # Dense dark-granular cytoplasm + heavy OD
            img[mask] -= 58.0 * contrast_scale
            nuc = np.zeros_like(mask)
            for k in range(2):
                ang = th + k * np.pi
                ly = cy + r_px * 0.28 * np.sin(ang)
                lx = cx + r_px * 0.28 * np.cos(ang)
                nuc |= mask & (np.hypot(yy - ly, xx - lx) <= r_px * 0.30)
            img[nuc] -= 28.0 * contrast_scale
            gran = rng.normal(0.0, 32.0 * contrast_scale, size=(h, w)).astype(np.float32)
            gran = cv2.GaussianBlur(gran, (3, 3), 0.55)
            img[mask] += gran[mask]

        img += rng.normal(0.0, bg_noise, size=(h, w)).astype(np.float32)
        if is_defocus:
            # Mild optical defocus (~0.72x granularity retention, matching R8 physics)
            img = cv2.GaussianBlur(img, (3, 3), 0.65)
        bf6[f] = np.clip(np.rint(img), 0, 255).astype(np.uint8)

        # Instrument A segmentation mask is ~1 px wider than Instrument B
        if instrument == "A":
            m_dil = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
            bfm6[f] = m_dil * 255
        else:
            bfm6[f] = mask.astype(np.uint8) * 255

    if RUN_META[run_code][0] == "test":
        return bf6, bfm6, None, None

    # Synthesize 3 fluorescence channels matching run panel & spectral crosstalk physics
    markers = RUN_META[run_code][2]
    fl3 = np.zeros((3, h, w), dtype=np.uint8)
    flm3 = np.zeros((3, h, w), dtype=np.uint8)

    base_mask = (np.hypot(yy - 49.5, xx - 48.0) <= r_px * 0.95)
    cd14_sig = {
        "monocyte": float(rng.uniform(95.0, 145.0)),
        "neutrophil": float(rng.uniform(12.0, 26.0)),
        "granulocyte_dim": float(rng.uniform(5.0, 11.0)),
        "lymphocyte": float(rng.uniform(0.5, 3.0)),
        "rbc": float(rng.uniform(0.0, 1.5)),
    }[true_cls]
    if true_cls == "neutrophil":
        cd16_sig = float(rng.uniform(65.0, 125.0))
    elif true_cls == "granulocyte_dim":
        cd16_sig = float(rng.uniform(5.0, 11.0))
    elif true_cls == "lymphocyte" and is_nk:
        cd16_sig = float(rng.uniform(32.0, 62.0))
    else:
        cd16_sig = float(rng.uniform(0.5, 4.0))

    # Channel 1 drop-in marker with realistic spectral bleed-through from CD14 & CD16
    mid_mk = markers[1]
    if mid_mk == "CCR3":
        mid_sig = 0.415 * cd14_sig + 0.125 * cd16_sig + 1.2 + float(rng.normal(0.0, 1.8))
    elif mid_mk == "CD56":
        nk_boost = float(rng.uniform(28.0, 48.0)) if is_nk else 0.0
        mid_sig = 0.45 * cd14_sig + 0.18 * cd16_sig + nk_boost + 1.5 + float(rng.normal(0.0, 2.0))
    else:  # FceRIa
        mid_sig = 0.05 * cd16_sig + 0.01 * cd14_sig + float(rng.normal(0.0, 1.0))

    sig_by_marker = {"CD14": cd14_sig, "CD16": cd16_sig, mid_mk: max(0.0, mid_sig)}
    for ch, mk in enumerate(markers):
        fl_bg = 35.0
        canvas = np.full((h, w), fl_bg, dtype=np.float32)
        canvas[base_mask] += sig_by_marker[mk]
        # Inject bright far-field neighbor contamination on ~35% of R1 ch2 crops
        if run_code == "R1" and ch == 2 and rng.random() < 0.35:
            nbr = np.hypot(yy - 6.0, xx - 6.0) <= 18.0
            canvas[nbr] += 90.0
        canvas += rng.normal(0.0, 2.5, size=(h, w)).astype(np.float32)
        fl3[ch] = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
        flm3[ch] = base_mask.astype(np.uint8) * 255

    return bf6, bfm6, fl3, flm3


def generate_synthetic_cohort(
    seed: int = 42,
    n_train_per_run: int = 80,
    n_test_per_run: int = 60,
) -> dict:
    """Create a deterministic synthetic 8-run cohort matching the full pipeline schema."""
    rng = np.random.default_rng(seed)

    train_bf, train_bfm, train_fl, train_flm = [], [], [], []
    test_bf, test_bfm = [], []
    train_meta, test_meta = [], []
    train_true, test_true = [], []

    def build_run_labels(run_code: str, n_cells: int) -> list[tuple[str, bool]]:
        if run_code == "R4":
            fracs = [("neutrophil", 0.35), ("granulocyte_dim", 0.125), ("lymphocyte", 0.3125), ("monocyte", 0.1625)]
        else:
            fracs = [("neutrophil", 0.45), ("granulocyte_dim", 0.025), ("lymphocyte", 0.3125), ("monocyte", 0.1625)]
        seq: list[tuple[str, bool]] = []
        for cls_name, frac in fracs:
            cnt = max(1, int(round(n_cells * frac)))
            for k in range(cnt):
                is_nk = (cls_name == "lymphocyte") and (run_code in ("R1", "R4")) and (k < 2)
                seq.append((cls_name, is_nk))
        while len(seq) < n_cells:
            seq.append(("rbc", False))
        seq = seq[:n_cells]
        rng.shuffle(seq)
        return seq

    for run_code, (split, inst, markers) in RUN_META.items():
        n_cells = n_train_per_run if split == "train" else n_test_per_run
        plan = build_run_labels(run_code, n_cells)
        for idx, (cls_name, is_nk) in enumerate(plan):
            cid = f"{run_code}_{idx:04d}"
            bf6, bfm6, fl3, flm3 = _make_cell_bf_and_fl(rng, cls_name, run_code, inst, is_nk=is_nk)
            if split == "train":
                train_bf.append(bf6)
                train_bfm.append(bfm6)
                train_fl.append(fl3)
                train_flm.append(flm3)
                train_meta.append({
                    "cell_id": cid,
                    "run_code": run_code,
                    "instrument": inst,
                    "fl_0_marker": markers[0],
                    "fl_1_marker": markers[1],
                    "fl_2_marker": markers[2],
                })
                train_true.append(cls_name)
            else:
                test_bf.append(bf6)
                test_bfm.append(bfm6)
                test_meta.append({
                    "cell_id": cid,
                    "run_code": run_code,
                    "instrument": inst,
                })
                test_true.append(cls_name)

    return {
        "train_npz": {
            "cell_id": np.array([r["cell_id"] for r in train_meta]),
            "bf": np.stack(train_bf, axis=0),
            "bf_mask": np.stack(train_bfm, axis=0),
            "fl": np.stack(train_fl, axis=0),
            "fl_mask": np.stack(train_flm, axis=0),
        },
        "train_csv": pd.DataFrame(train_meta),
        "train_true_fine": np.array(train_true, dtype=object),
        "test_npz": {
            "cell_id": np.array([r["cell_id"] for r in test_meta]),
            "bf": np.stack(test_bf, axis=0),
            "bf_mask": np.stack(test_bfm, axis=0),
        },
        "test_csv": pd.DataFrame(test_meta),
        "test_true_fine": np.array(test_true, dtype=object),
    }


def run_synthetic_pipeline(seed: int = 42, n_train_per_run: int = 80, n_test_per_run: int = 60) -> dict:
    """Execute labeling, 6-frame feature extraction, dual-anchor alignment, and 5-model CPU ensemble."""
    t0 = time.perf_counter()
    cohort = generate_synthetic_cohort(seed=seed, n_train_per_run=n_train_per_run, n_test_per_run=n_test_per_run)

    # 1. Two-stage crosstalk-cleaned FL + BF joint EM labeling
    anchor_df = extract_clean_fl_and_bf_anchors(cohort["train_npz"], cohort["train_csv"])
    v1_df = build_v1_fl_only_labels(anchor_df)
    v2_df, label_meta = build_v2_joint_em_labels(anchor_df)
    v1_to_v2_flips = int((v1_df["macro_label"] != v2_df["macro_label"]).sum())

    # 2. 6-frame brightfield feature extraction (train + test, label-free)
    all_rows = []
    for split, npz_key, csv_key in [("train", "train_npz", "train_csv"), ("test", "test_npz", "test_csv")]:
        z = cohort[npz_key]
        meta = cohort[csv_key]
        for i in range(len(meta)):
            f = extract_cell_6frame_features(z["bf"][i], z["bf_mask"][i])
            f["cell_id"] = str(meta["cell_id"].iloc[i])
            f["split"] = split
            f["run_code"] = str(meta["run_code"].iloc[i])
            f["instrument"] = str(meta["instrument"].iloc[i])
            all_rows.append(f)

    feat_df = pd.DataFrame(all_rows)
    meta_cols = {"cell_id", "split", "run_code", "instrument", "n_valid_frames"}
    raw_cols_all = [c for c in feat_df.columns if c not in meta_cols]
    feat_df, _ = add_unsupervised_run_alignment(feat_df)

    # 3. Dual-anchor domain-invariant features + strict LORO 5-model CPU ensemble
    df_full, raw_cols, _rz_cols, _uq_cols, dual_cols = add_domain_feature_sets(feat_df)
    tr_df = df_full[df_full["split"] == "train"].reset_index(drop=True)
    te_df = df_full[df_full["split"] == "test"].reset_index(drop=True)
    tr_df = tr_df.merge(
        v2_df[["cell_id", "label", "macro_label", "sample_weight", "trust_zone"]].rename(
            columns={"label": "y_v2", "macro_label": "y_v2_macro"}
        ),
        on="cell_id",
        how="left",
    )

    runs = tr_df["run_code"].to_numpy()
    insts = tr_df["instrument"].to_numpy()
    y_v2_macro = tr_df["y_v2_macro"].to_numpy()
    y_tr_idx = np.array([CLASSES.index(s) for s in tr_df["y_v2"]], dtype=int)
    sw = tr_df["sample_weight"].to_numpy(dtype=np.float64)

    model_names = ["lgb", "mlp", "hgb", "et", "lr"]
    base_oofs = []
    for m_name in model_names:
        oof_m, _ = fit_predict_oof_split(tr_df, dual_cols, "y_v2", runs, m_name, sw)
        base_oofs.append(oof_m)

    p_ens = np.zeros_like(base_oofs[0])
    for r in ["R1", "R2", "R3", "R4"]:
        va = runs == r
        tr_m = ~va
        w_fold = fit_simplex_stack_weights([p[tr_m] for p in base_oofs], y_tr_idx[tr_m])
        mix_va = sum(float(wt) * p[va] for wt, p in zip(w_fold, base_oofs))
        p_ens[va] = mix_va / mix_va.sum(axis=1, keepdims=True)

    w_stack_glob = fit_simplex_stack_weights(base_oofs, y_tr_idx)
    T_glob = fit_ts_temperature(p_ens, y_tr_idx)
    p_ens_cal = apply_ts(p_ens, T_glob)
    tau_glob = tune_asymmetric_rbc_tau(probs_to_macro_probs(p_ens_cal), y_v2_macro)
    _, oof_macro = decode_predictions(p_ens_cal, tau_glob)
    loro_metrics = compute_competition_macro_f1(y_v2_macro, oof_macro)

    # Leave-One-Instrument-Out (A <-> B)
    p_lio_raw, _ = fit_predict_oof_split(tr_df, raw_cols, "y_v2", insts, "lgb", sw)
    m_lio_raw = np.array([MACRO_MAP[CLASSES[i]] for i in np.argmax(p_lio_raw, axis=1)], dtype=object)
    lio_raw_f1 = compute_competition_macro_f1(y_v2_macro, m_lio_raw)["macro_f1"]

    p_lio_da, _ = fit_predict_oof_split(tr_df, dual_cols, "y_v2", insts, "lgb", sw)
    m_lio_da = np.array([MACRO_MAP[CLASSES[i]] for i in np.argmax(p_lio_da, axis=1)], dtype=object)
    lio_da_f1 = compute_competition_macro_f1(y_v2_macro, m_lio_da)["macro_f1"]

    # Fit final 5-model ensemble & evaluate on unseen synthetic test runs R5-R8
    X_tr_da = clean_mat(tr_df, dual_cols)
    X_te_da = clean_mat(te_df, dual_cols)
    t_fit0 = time.perf_counter()
    te_p_list = []
    for m_name in model_names:
        clf = make_model_factory(m_name)
        fit_estimator(clf, m_name, X_tr_da, y_tr_idx, sw)
        te_p_list.append(clf.predict_proba(X_te_da))
    fit_sec = round(time.perf_counter() - t_fit0, 2)

    p_te_ens = sum(float(wt) * p for wt, p in zip(w_stack_glob, te_p_list))
    p_te_ens /= p_te_ens.sum(axis=1, keepdims=True)
    p_te_cal = apply_ts(p_te_ens, T_glob)
    te_fine, te_macro = decode_predictions(p_te_cal, tau_glob)

    test_true_macro = np.array([MACRO_MAP[c] for c in cohort["test_true_fine"]], dtype=object)
    test_metrics = compute_competition_macro_f1(test_true_macro, te_macro)
    train_macro_priors = np.array([np.mean(y_v2_macro == m) for m in ["granulocyte", "lymphocyte", "monocyte", "rbc"]])
    test_ood_mlls = compute_test_ood_and_mlls_audit(
        X_tr_da, X_te_da, p_te_cal, te_df["run_code"].to_numpy(), train_macro_priors
    )

    return {
        "n_train": int(len(tr_df)),
        "n_test": int(len(te_df)),
        "n_raw_features": int(len(raw_cols_all) - 2),
        "n_dual_inv_features": int(len(dual_cols)),
        "v1_to_v2_macro_flips": v1_to_v2_flips,
        "em_trust_zones": v2_df["trust_zone"].value_counts().to_dict(),
        "loro_5model_metrics": loro_metrics,
        "lio_raw82_macro_f1": lio_raw_f1,
        "lio_dual_anchor_macro_f1": lio_da_f1,
        "test_r5_r8_metrics": test_metrics,
        "stack_weights": {k: round(float(v), 3) for k, v in zip(model_names, w_stack_glob)},
        "temperature_T": round(T_glob, 4),
        "tau_rbc": round(tau_glob, 3),
        "fit_5model_sec": fit_sec,
        "total_sec": round(time.perf_counter() - t0, 2),
        "test_ood_and_mlls_audit": test_ood_mlls,
        "r3_crosstalk_coef_cd14": round(float(label_meta["crosstalk_coefs"]["R3"]["coef_cd14"]), 4),
        "sample_test_predictions": pd.DataFrame({"cell_id": te_df["cell_id"], "label": te_fine}).head(5).to_dict(orient="records"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run self-contained synthetic Brightfield-WBC-Classifier demo.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train-per-run", type=int, default=80)
    parser.add_argument("--n-test-per-run", type=int, default=60)
    args = parser.parse_args()

    res = run_synthetic_pipeline(
        seed=args.seed,
        n_train_per_run=args.n_train_per_run,
        n_test_per_run=args.n_test_per_run,
    )
    print("=== Brightfield-WBC-Classifier: Self-Contained Synthetic CPU Demo ===")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
