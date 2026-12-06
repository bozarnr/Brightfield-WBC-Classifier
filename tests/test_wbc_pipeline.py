"""Self-contained automated verification suite for Brightfield-WBC-Classifier (zero external data)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo_synthetic import generate_synthetic_cohort, run_synthetic_pipeline
from src.feature_engineering import add_unsupervised_run_alignment, extract_cell_6frame_features
from src.labeling_engine import (
    CLASSES,
    MACRO_MAP,
    build_v1_fl_only_labels,
    build_v2_joint_em_labels,
    extract_clean_fl_and_bf_anchors,
    mad_clean_bg,
)
from src.modeling_and_validation import (
    add_domain_feature_sets,
    apply_ts,
    compute_competition_macro_f1,
    decode_predictions,
    fit_ts_temperature,
    probs_to_macro_probs,
    saerens_mlls_em,
)

VALID_MACRO_CLASSES = {"granulocyte", "lymphocyte", "monocyte", "rbc"}
FORBIDDEN_LEAKY_FEATURES = {"bg", "bg_clean", "bg_std_clean", "run_code", "instrument", "split", "cell_id"}


def test_class_map_contract():
    class_map = json.loads((ROOT / "class_map.json").read_text(encoding="utf-8"))
    assert set(class_map.keys()) == set(CLASSES)
    assert set(class_map.values()) == VALID_MACRO_CLASSES
    assert class_map["neutrophil"] == "granulocyte"
    assert class_map["granulocyte_dim"] == "granulocyte"


def test_mad_clean_bg_rejects_bright_neighbor():
    rng = np.random.default_rng(7)
    img = np.full((96, 96), 35.0, dtype=np.float32) + rng.normal(0.0, 1.5, size=(96, 96)).astype(np.float32)
    yy, xx = np.indices((96, 96))
    mask = np.hypot(yy - 48.0, xx - 48.0) <= 22.0
    # Inject bright far-field neighbor occupying corner outside edt >= 5px
    nbr = np.hypot(yy - 8.0, xx - 8.0) <= 18.0
    img[nbr] += 110.0

    bg_clean, bg_std, far_p99 = mad_clean_bg(img, mask, min_edt=5.0)
    assert abs(bg_clean - 35.0) < 2.0
    assert bg_std > 0.5
    assert far_p99 > 60.0


def test_labeling_engine_crosstalk_and_joint_em():
    cohort = generate_synthetic_cohort(seed=11, n_train_per_run=50, n_test_per_run=10)
    anchor_df = extract_clean_fl_and_bf_anchors(cohort["train_npz"], cohort["train_csv"])
    v1_df = build_v1_fl_only_labels(anchor_df)
    v2_df, meta_info = build_v2_joint_em_labels(anchor_df)

    assert len(v2_df) == 200
    assert set(v2_df["label"].unique()).issubset(set(CLASSES))
    assert set(v2_df["macro_label"].unique()).issubset(VALID_MACRO_CLASSES)
    assert (v1_df["macro_label"] != v2_df["macro_label"]).sum() > 0

    r3_coef = meta_info["crosstalk_coefs"]["R3"]["coef_cd14"]
    assert 0.25 <= r3_coef <= 0.60, f"Unexpected R3 CD14->CCR3 crosstalk slope: {r3_coef}"

    # Verify RBCs have lowest OD & lowest granularity
    rbc_rows = v2_df[v2_df["label"] == "rbc"]
    neut_rows = v2_df[v2_df["label"] == "neutrophil"]
    assert len(rbc_rows) >= 4
    assert rbc_rows["bf_od_mean"].median() < 0.03
    assert rbc_rows["bf_gran"].median() < neut_rows["bf_gran"].median()


def test_feature_engineering_and_no_leakage():
    cohort = generate_synthetic_cohort(seed=19, n_train_per_run=25, n_test_per_run=15)
    rows = []
    for split, npz_k, csv_k in [("train", "train_npz", "train_csv"), ("test", "test_npz", "test_csv")]:
        z = cohort[npz_k]
        meta = cohort[csv_k]
        for i in range(len(meta)):
            feat = extract_cell_6frame_features(z["bf"][i], z["bf_mask"][i])
            assert feat["n_valid_frames"] == 6
            feat["cell_id"] = str(meta["cell_id"].iloc[i])
            feat["split"] = split
            feat["run_code"] = str(meta["run_code"].iloc[i])
            feat["instrument"] = str(meta["instrument"].iloc[i])
            rows.append(feat)

    df = pd.DataFrame(rows)
    df, rz_cols = add_unsupervised_run_alignment(df)
    assert len(rz_cols) == 15

    df_dom, raw_cols, pure_rz_cols, uq_v1_cols, dual_cols = add_domain_feature_sets(df)
    assert len(raw_cols) == 82
    assert len(dual_cols) == 78
    assert "lbp_entropy" in dual_cols and "nuc_solidity" in dual_cols
    for feat_set in (raw_cols, pure_rz_cols, uq_v1_cols, dual_cols):
        assert not (set(feat_set) & FORBIDDEN_LEAKY_FEATURES)
    assert np.isfinite(df_dom[dual_cols].to_numpy()).all()


def test_calibration_rbc_safety_and_saerens_mlls():
    rng = np.random.default_rng(123)
    y_idx = np.array([0] * 40 + [2] * 30 + [3] * 20 + [4] * 10, dtype=int)
    p5 = np.full((100, 5), 0.01)
    for i, yi in enumerate(y_idx):
        p5[i, yi] = 0.96
    p5 /= p5.sum(axis=1, keepdims=True)

    T = fit_ts_temperature(p5, y_idx)
    assert 1.0 <= T <= 1.2
    p_cal = apply_ts(p5, T)
    assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-6)

    fine, macro = decode_predictions(p_cal, tau_rbc=0.90)
    y_true_macro = np.array([MACRO_MAP[CLASSES[i]] for i in y_idx], dtype=object)
    met = compute_competition_macro_f1(y_true_macro, macro)
    assert met["macro_f1"] == 1.0
    assert met["wbc_to_rbc_errors"] == 0
    assert fine[-1] == "rbc"

    # Saerens MLLS-EM tracks shifted target priors
    train_priors = np.array([0.45, 0.30, 0.15, 0.10])
    target_probs = np.vstack([
        np.tile([0.88, 0.05, 0.05, 0.02], (60, 1)),
        np.tile([0.04, 0.88, 0.06, 0.02], (20, 1)),
        np.tile([0.05, 0.05, 0.88, 0.02], (15, 1)),
        np.tile([0.02, 0.03, 0.02, 0.93], (5, 1)),
    ])
    est_priors = saerens_mlls_em(target_probs, train_priors, n_iter=40)
    assert np.isclose(est_priors.sum(), 1.0, atol=1e-6)
    assert est_priors[0] > 0.55


def test_end_to_end_synthetic_5model_ensemble():
    res = run_synthetic_pipeline(seed=42, n_train_per_run=50, n_test_per_run=30)
    assert res["n_train"] == 200
    assert res["n_test"] == 120
    assert res["n_raw_features"] == 82
    assert res["n_dual_inv_features"] == 78

    weights = res["stack_weights"]
    assert set(weights.keys()) == {"lgb", "mlp", "hgb", "et", "lr"}
    assert abs(sum(weights.values()) - 1.0) <= 0.01
    for w in weights.values():
        assert 0.05 <= w <= 0.50

    assert res["loro_5model_metrics"]["macro_f1"] >= 0.90
    assert res["lio_dual_anchor_macro_f1"] >= 0.90
    assert res["test_r5_r8_metrics"]["macro_f1"] >= 0.85
    assert res["test_r5_r8_metrics"]["wbc_to_rbc_errors"] <= 2
    assert set(res["test_ood_and_mlls_audit"].keys()) == {"R5", "R6", "R7", "R8"}


def test_no_sensitive_tokens_or_local_paths():
    bad_markers = (
        "zhix" + "ing",
        "inter" + "viewer",
        "Huaifeng" + "Gao",
        "Admin" + "istrator",
        ":" + "\\Users\\",
        ":" + "/Users/",
        "D:" + "\\",
        ".gem" + "ini",
        "antigrav" + "ity",
    )
    scan_targets = [
        ROOT / "run_pipeline.py",
        ROOT / "demo_synthetic.py",
        ROOT / "class_map.json",
    ]
    for folder in (ROOT / "src", ROOT / "tests", ROOT / "docs"):
        if folder.exists():
            scan_targets.extend(sorted(folder.glob("*")))
    readme = ROOT / "README.md"
    if readme.exists():
        scan_targets.append(readme)

    for p in scan_targets:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        for marker in bad_markers:
            assert marker.lower() not in txt.lower(), f"Forbidden token ({marker}) found in {p}"
