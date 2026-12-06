"""Two-stage crosstalk-cleaned fluorescence + morphology joint EM labeling engine.

Produces:
  - outputs/train_labels_v1_fl_only.csv   (naive FL-only baseline labels for ablation)
  - outputs/train_labels_v2_joint_em.csv  (crosstalk-removed + joint FL/BF EM labels, posteriors, Z-zones)
  - outputs/labeling_audit.json           (run-level stability, label-flip forensics, textbook sanity check)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from sklearn.linear_model import HuberRegressor
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
PIXEL_UM = 0.1625

CLASSES = ["neutrophil", "granulocyte_dim", "lymphocyte", "monocyte", "rbc"]
MACRO_MAP = {
    "neutrophil": "granulocyte",
    "granulocyte_dim": "granulocyte",
    "lymphocyte": "lymphocyte",
    "monocyte": "monocyte",
    "rbc": "rbc",
}


def mad_clean_bg(img: np.ndarray, mask: np.ndarray, min_edt: float = 5.0) -> tuple[float, float, float]:
    """Compute halo-free and neighbor-clipped background median, robust std, and far-field neighbor score."""
    m = mask > 0
    if not (~m).any():
        med = float(np.median(img))
        return med, 1.0, 0.0
    edt = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    outer = img[edt >= min_edt]
    if len(outer) < 30:
        outer = img[~m]
    med0 = float(np.median(outer))
    mad0 = max(float(np.median(np.abs(outer - med0))), 0.8)
    sigma0 = 1.4826 * mad0
    kept = outer[np.abs(outer - med0) <= 3.0 * sigma0]
    if len(kept) < 20:
        kept = outer
    bg_clean = float(np.median(kept))
    bg_std = max(1.4826 * float(np.median(np.abs(kept - bg_clean))), 0.5)
    far_p99 = float(np.percentile(outer, 99)) - bg_clean
    return bg_clean, bg_std, far_p99


def extract_clean_fl_and_bf_anchors(train_npz, train_csv: pd.DataFrame) -> pd.DataFrame:
    """Extract naive FL, clean MAD-clipped FL, and clean 6-frame BF anchor physics."""
    fl = train_npz["fl"]
    flm = train_npz["fl_mask"]
    bf = train_npz["bf"]
    bfm = train_npz["bf_mask"]
    n = len(train_csv)

    rows = []
    for i in range(n):
        row = {
            "cell_id": str(train_csv["cell_id"].iloc[i]),
            "run_code": str(train_csv["run_code"].iloc[i]),
            "instrument": str(train_csv["instrument"].iloc[i]),
        }
        # Map canonical markers + keep ch1 middle raw/clean
        for ch in range(3):
            mk = str(train_csv[f"fl_{ch}_marker"].iloc[i])
            img = fl[i, ch].astype(np.float32)
            m = flm[i, ch] > 0
            area = int(m.sum())
            if area >= 10:
                inside = img[m]
                outside = img[~m]
                naive_val = float(np.median(inside) - (np.median(outside) if len(outside) > 20 else np.median(img)))
                bg_c, bg_std, far_p99 = mad_clean_bg(img, m, min_edt=5.0)
                clean_med = float(np.median(inside) - bg_c)
                clean_p75 = float(np.percentile(inside, 75) - bg_c)
                edt = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
                ring_1_3 = (edt > 0) & (edt <= 3.0)
                ring_p90 = float(np.percentile(img[ring_1_3], 90) - bg_c) if ring_1_3.any() else 0.0
                contam = 1 if (far_p99 > 25.0 and ring_p90 > max(clean_med * 1.35, 18.0)) else 0
            else:
                naive_val, clean_med, clean_p75, bg_c, bg_std, far_p99, contam = 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0

            if ch == 1:
                row["mid_marker"] = mk
                row["mid_naive"] = naive_val
                row["mid_clean"] = clean_med
                row["mid_contam"] = contam
            if mk == "CD14":
                row["cd14_naive"] = naive_val
                row["cd14_clean"] = clean_med
                row["cd14_p75"] = clean_p75
                row["cd14_bg_std"] = bg_std
                row["cd14_contam"] = contam
            elif mk == "CD16":
                row["cd16_naive"] = naive_val
                row["cd16_clean"] = clean_med
                row["cd16_p75"] = clean_p75
                row["cd16_bg_std"] = bg_std
                row["cd16_contam"] = contam

        # BF anchor physics across 6 frames
        areas, ods, grans, grans_er, eccs = [], [], [], [], []
        kernel3 = np.ones((3, 3), np.uint8)
        for f in range(6):
            g = bf[i, f].astype(np.float32)
            m = bfm[i, f] > 0
            if m.sum() < 20:
                continue
            bg_bf, _, _ = mad_clean_bg(g, m, min_edt=5.0)
            areas.append(float(m.sum()))
            inside = g[m]
            ods.append(float(np.mean(np.log(np.clip(bg_bf, 10.0, 255.0) / np.clip(inside, 5.0, 255.0)))))
            hp = g - uniform_filter(g, 5)
            hp_m = hp[m]
            grans.append(float(np.median(np.abs(hp_m - np.median(hp_m)))))
            m_er = cv2.erode(m.astype(np.uint8), kernel3, iterations=1) > 0
            if m_er.sum() >= 15:
                hp_er = hp[m_er]
                grans_er.append(float(np.median(np.abs(hp_er - np.median(hp_er)))))
            else:
                grans_er.append(grans[-1])
            ys, xs = np.nonzero(m)
            cov = np.cov(np.vstack([ys - ys.mean(), xs - xs.mean()]))
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            eccs.append(float(np.sqrt(max(0.0, 1.0 - ev[1] / ev[0]))) if ev[0] > 0 else 0.0)

        med_area = float(np.median(areas)) if areas else 0.0
        row["bf_diam_um"] = float(2.0 * np.sqrt(med_area / np.pi) * PIXEL_UM)
        row["bf_area_ratio"] = float(max(areas) / min(areas)) if len(areas) >= 2 and min(areas) > 0 else 1.0
        row["bf_od_mean"] = float(np.median(ods)) if ods else 0.0
        row["bf_gran"] = float(np.median(grans)) if grans else 0.0
        row["bf_gran_erode"] = float(np.median(grans_er)) if grans_er else 0.0
        row["bf_ecc"] = float(np.median(eccs)) if eccs else 0.0
        rows.append(row)

    df = pd.DataFrame(rows)

    # Fit per-run Huber crosstalk regression: mid_clean ~ cd14_clean + cd16_clean
    mid_resid = np.zeros(len(df), dtype=np.float64)
    crosstalk_coefs = {}
    for run, idx in df.groupby("run_code").groups.items():
        sub = df.loc[idx]
        X_ct = sub[["cd14_clean", "cd16_clean"]].to_numpy()
        y_ct = sub["mid_clean"].to_numpy()
        hub = HuberRegressor(alpha=0.0, epsilon=1.35, max_iter=500).fit(X_ct, y_ct)
        pred = hub.predict(X_ct)
        res = y_ct - pred
        mid_resid[idx] = res
        crosstalk_coefs[run] = {
            "mid_marker": str(sub["mid_marker"].iloc[0]),
            "coef_cd14": float(hub.coef_[0]),
            "coef_cd16": float(hub.coef_[1]),
            "intercept": float(hub.intercept_),
            "resid_std": float(np.std(res)),
            "resid_mad_sigma": float(1.4826 * np.median(np.abs(res - np.median(res)))),
        }
    df["mid_resid"] = mid_resid
    df.attrs["crosstalk_coefs"] = crosstalk_coefs
    return df


def find_gmm_valley_threshold(
    vals: np.ndarray,
    n_components: int,
    low_bound: float,
    high_bound: float,
    default: float,
) -> float:
    """Estimate valley separating the highest positive mode from lower modes on arcsinh FL intensity."""
    x = np.arcsinh(np.clip(vals, 0.0, None) / 5.0).reshape(-1, 1)
    gmm = GaussianMixture(n_components=n_components, covariance_type="full", random_state=42, n_init=8).fit(x)
    order = np.argsort(gmm.means_.ravel())
    m_low = float(gmm.means_.ravel()[order[-2]])
    m_high = float(gmm.means_.ravel()[order[-1]])
    if m_high - m_low < 0.65:
        return default
    grid = np.linspace(m_low, m_high, 500).reshape(-1, 1)
    probs = gmm.predict_proba(grid)
    p_high = probs[:, order[-1]]
    p_low = probs[:, order[-2]]
    idx = int(np.argmin(np.abs(p_high - p_low)))
    thr = float(5.0 * np.sinh(grid[idx, 0]))
    return float(np.clip(thr, low_bound, high_bound))


def build_v1_fl_only_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Naive FL-only labeling (no crosstalk regression, no BF disambiguation for R4/RBC)."""
    labels = []
    for _, r in df.iterrows():
        c14 = r["cd14_naive"]
        c16 = r["cd16_naive"]
        mid = r["mid_naive"]
        mk = r["mid_marker"]
        if c14 >= 50.0:
            labels.append("monocyte")
        elif c16 >= 18.0:
            labels.append("neutrophil")
        elif mk == "CCR3" and mid >= 20.0:
            # Naive uncorrected CCR3 mistakenly catches cells with spillover if below c14 thr
            labels.append("granulocyte_dim")
        elif mk == "CD56" and mid >= 20.0:
            labels.append("lymphocyte")
        else:
            # Without BF separation, dark-granular CD16_dim and RBC ghosts fall into lymphocyte
            labels.append("lymphocyte")
    out = pd.DataFrame({
        "cell_id": df["cell_id"],
        "run_code": df["run_code"],
        "label": labels,
        "macro_label": [MACRO_MAP[x] for x in labels],
    })
    return out


def build_v2_joint_em_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build clean crosstalk-removed + per-run calibrated + joint FL/BF EM labels."""
    work = df.copy()

    # Per-run adaptive marker thresholds on clean MAD-subtracted intensities
    run_thrs = {}
    for run, idx in work.groupby("run_code").groups.items():
        sub = work.loc[idx]
        # CD14 has 3 biological modes: neg (~0-5), weak neutrophil (~10-35), strong monocyte (~75-140)
        t14 = find_gmm_valley_threshold(sub["cd14_clean"].to_numpy(), n_components=3, low_bound=42.0, high_bound=72.0, default=55.0)
        # CD16 separates CD16-neg/dim from CD16-pos neutrophils (and CD16_dim cluster in R4)
        t16 = find_gmm_valley_threshold(sub["cd16_clean"].to_numpy(), n_components=2, low_bound=12.0, high_bound=38.0, default=20.0)
        run_thrs[run] = {"thr_cd14": t14, "thr_cd16": t16}

        # Normalize per-run arcsinh FL & BF features for cross-run EM stability
        work.loc[idx, "z_cd14"] = np.arcsinh(sub["cd14_clean"] / max(t14, 1.0))
        work.loc[idx, "z_cd16"] = np.arcsinh(sub["cd16_clean"] / max(t16, 1.0))
        # Use healthy neutrophil subset (clean CD16 > 40 & clean CD14 < t14) to calibrate BF contrast
        neut_ref = sub[(sub["cd16_clean"] > max(t16 * 1.4, 32.0)) & (sub["cd14_clean"] < t14)]
        gran_ref_med = float(neut_ref["bf_gran_erode"].median()) if len(neut_ref) > 30 else 16.0
        gran_ref_iqr = max(float(neut_ref["bf_gran_erode"].quantile(0.75) - neut_ref["bf_gran_erode"].quantile(0.25)), 1.5)
        od_ref_med = float(neut_ref["bf_od_mean"].median()) if len(neut_ref) > 30 else 0.25
        od_ref_iqr = max(float(neut_ref["bf_od_mean"].quantile(0.75) - neut_ref["bf_od_mean"].quantile(0.25)), 0.1)

        work.loc[idx, "bf_gran_norm"] = (sub["bf_gran_erode"] - gran_ref_med) / gran_ref_iqr
        work.loc[idx, "bf_od_norm"] = (sub["bf_od_mean"] - od_ref_med) / od_ref_iqr
        work.loc[idx, "bf_diam_norm"] = (sub["bf_diam_um"] - 9.5) / 1.0
        work.loc[idx, "thr_cd14"] = t14
        work.loc[idx, "thr_cd16"] = t16

    n = len(work)
    k_cls = len(CLASSES)
    idx_map = {c: j for j, c in enumerate(CLASSES)}

    # Build hard/soft biological compatibility matrix C (n, 5) + initial anchor seeds
    compat = np.ones((n, k_cls), dtype=np.float64)
    anchor = np.full(n, -1, dtype=int)
    fl_sub_tag = np.array(["unassigned"] * n, dtype=object)

    for i in range(n):
        r = work.iloc[i]
        t14, t16 = r["thr_cd14"], r["thr_cd16"]
        c14, c16, mres = r["cd14_clean"], r["cd16_clean"], r["mid_resid"]
        mk = r["mid_marker"]
        gran_er, gran_raw, od, diam = r["bf_gran_erode"], r["bf_gran"], r["bf_od_mean"], r["bf_diam_um"]
        gran_n = r["bf_gran_norm"]

        is_nk = (mk == "CD56") and (mres >= 20.0) and (c14 < t14)
        is_cd14_strong = c14 >= t14 * 1.15
        is_cd14_pos = c14 >= t14
        is_cd16_strong = c16 >= max(t16 * 1.3, 28.0)
        is_cd16_pos = c16 >= t16
        # Dark-granular morphology (gran_erode calibrated against run neutrophil scale or raw >= 12.5)
        is_dark_gran = (gran_n >= -1.6) or (gran_raw >= 12.5)
        is_ultra_smooth = (gran_raw < 5.5) and (gran_er < 6.0)
        is_rbc_morph = ((od < 0.045) and is_ultra_smooth) or ((diam < 7.55) and (od < 0.065) and is_ultra_smooth)

        if is_nk:
            compat[i, :] = [0.01, 0.01, 1.0, 0.01, 0.01]
            anchor[i] = idx_map["lymphocyte"]
            fl_sub_tag[i] = "NK_CD56pos"
        elif is_cd14_strong:
            # True monocyte (CD14-bright well above neutrophil weak mode; even if CD16_intermediate)
            compat[i, :] = [0.01, 0.01, 0.01, 1.0, 0.0]
            anchor[i] = idx_map["monocyte"]
            fl_sub_tag[i] = "monocyte_CD14pos"
        elif is_cd16_strong and not is_cd14_pos:
            # Classical CD16-bright neutrophil
            compat[i, :] = [1.0, 0.05, 0.0, 0.01, 0.0]
            anchor[i] = idx_map["neutrophil"]
            fl_sub_tag[i] = "neutrophil_CD16hi"
        elif is_cd14_pos:
            # Borderline high CD14 (around thr_cd14)
            compat[i, :] = [0.20 if is_cd16_pos else 0.05, 0.05, 0.05, 1.0, 0.0]
            fl_sub_tag[i] = "monocyte_borderline"
        elif is_cd16_pos:
            # Borderline CD16+ (neutrophil vs CD16-dim or rare NK without CD56 fiber)
            compat[i, :] = [1.0, 0.30, 0.05, 0.05, 0.0]
            anchor[i] = idx_map["neutrophil"]
            fl_sub_tag[i] = "neutrophil_CD16pos"
        else:
            # CD14- CD16- (or CD16_dim < thr_cd16): separates granulocyte_dim vs lymphocyte vs rbc
            if is_rbc_morph:
                compat[i, :] = [0.0, 0.0, 0.35, 0.0, 1.0]
                if od < 0.032 and gran_raw < 4.5:
                    anchor[i] = idx_map["rbc"]
                    fl_sub_tag[i] = "rbc_ghost_anchor"
                else:
                    fl_sub_tag[i] = "rbc_candidate"
            elif is_dark_gran and diam >= 8.6:
                # Rescues R4 CD16_dim (n~122+) & R1-R3 eosinophil/basophil/hypo-CD16 granulocytes!
                compat[i, :] = [0.15, 1.0, 0.15, 0.05, 0.0]
                if gran_raw >= 14.0 and od >= 0.15:
                    anchor[i] = idx_map["granulocyte_dim"]
                fl_sub_tag[i] = "granulocyte_dim_dark"
            else:
                # Smooth/moderately textured WBC lymphocyte
                compat[i, :] = [0.02, 0.15, 1.0, 0.05, 0.10 if od < 0.06 else 0.0]
                if (not is_rbc_morph) and (od >= 0.06) and (gran_raw < 11.5):
                    anchor[i] = idx_map["lymphocyte"]
                    fl_sub_tag[i] = "lymphocyte_clean"
                else:
                    fl_sub_tag[i] = "triple_neg_borderline"

    # Joint FL+BF Feature matrix for Partial-Label Diagonal/Shrinkage Gaussian EM
    em_cols = ["z_cd14", "z_cd16", "bf_gran_norm", "bf_od_norm", "bf_diam_norm", "bf_ecc"]
    X = work[em_cols].to_numpy(dtype=np.float64)
    # Standardize global columns lightly while keeping discriminative ratios
    X = (X - X.mean(axis=0)) / np.clip(X.std(axis=0), 1e-6, None)

    # Initialize responsibilities from anchors + compat
    R = compat.copy()
    anchored_mask = anchor >= 0
    for i in np.where(anchored_mask)[0]:
        R[i, :] = 0.02 * compat[i, :]
        R[i, anchor[i]] = 1.0
    R /= R.sum(axis=1, keepdims=True)

    # 8 iterations of constrained Partial-Label Gaussian EM
    d_feat = X.shape[1]
    means = np.zeros((k_cls, d_feat))
    vars_ = np.ones((k_cls, d_feat))
    pis = np.full(k_cls, 1.0 / k_cls)

    for _it in range(8):
        # M-step
        nk = np.maximum(R.sum(axis=0), 1e-3)
        pis = nk / n
        for k in range(k_cls):
            w = R[:, k : k + 1]
            means[k] = (w * X).sum(axis=0) / nk[k]
            diff = X - means[k]
            # Ledoit-like variance floor to prevent collapse on small rbc/gran_dim classes
            vars_[k] = np.maximum((w * (diff ** 2)).sum(axis=0) / nk[k], 0.12)

        # E-step in log space + biological compatibility constraint + strong anchor pinning
        log_p = np.zeros((n, k_cls), dtype=np.float64)
        for k in range(k_cls):
            diff = X - means[k]
            ll = -0.5 * np.sum((diff ** 2) / vars_[k] + np.log(2.0 * np.pi * vars_[k]), axis=1)
            log_p[:, k] = np.log(max(pis[k], 1e-6)) + ll
        log_p += np.log(np.clip(compat, 1e-8, 1.0))
        log_p -= log_p.max(axis=1, keepdims=True)
        R_new = np.exp(log_p)
        R_new /= R_new.sum(axis=1, keepdims=True)
        # Keep unambiguous FL/ghost anchors lightly pinned (90% likelihood, 10% anchor safeguard)
        for i in np.where(anchored_mask)[0]:
            one_hot = np.zeros(k_cls)
            one_hot[anchor[i]] = 1.0
            R_new[i] = 0.85 * R_new[i] + 0.15 * one_hot
        R = R_new

    pred_idx = np.argmax(R, axis=1)
    sorted_r = np.sort(R, axis=1)[:, ::-1]
    conf = sorted_r[:, 0]
    margin = sorted_r[:, 0] - sorted_r[:, 1]
    labels = [CLASSES[j] for j in pred_idx]
    macro_labels = [MACRO_MAP[l] for l in labels]

    # Trust zone & sample weight
    zones = []
    sample_weights = np.ones(n, dtype=np.float64)
    for i in range(n):
        if anchor[i] >= 0 and conf[i] >= 0.90 and work["cd14_contam"].iloc[i] == 0 and work["cd16_contam"].iloc[i] == 0:
            zones.append("Z_in_anchor")
            sample_weights[i] = 1.0
        elif conf[i] >= 0.75:
            zones.append("Z_joint_rescued")
            sample_weights[i] = 0.85 if conf[i] < 0.88 else 1.0
        else:
            zones.append("Z_fail_ambiguous")
            sample_weights[i] = max(0.35, float(conf[i]))

    work["label"] = labels
    work["macro_label"] = macro_labels
    work["label_conf"] = conf
    work["label_margin"] = margin
    work["trust_zone"] = zones
    work["sample_weight"] = sample_weights
    work["fl_sub_tag"] = fl_sub_tag
    work["is_pure_fl_anchor"] = (
        (work["fl_sub_tag"].isin(["NK_CD56pos", "monocyte_CD14pos", "neutrophil_CD16hi", "rbc_ghost_anchor"]))
        & (work["label_conf"] >= 0.92)
    )
    for j, c in enumerate(CLASSES):
        work[f"prob_{c}"] = R[:, j]

    meta_info = {
        "crosstalk_coefs": df.attrs["crosstalk_coefs"],
        "run_thresholds": run_thrs,
        "em_priors": {c: float(pis[j]) for j, c in enumerate(CLASSES)},
    }
    return work, meta_info


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(DATA_DIR / "train" / "cells.npz")
    meta = pd.read_csv(DATA_DIR / "train" / "cells.csv", dtype={"cell_id": str})
    assert (meta["cell_id"].to_numpy() == z["cell_id"].astype(str)).all()

    feat_df = extract_clean_fl_and_bf_anchors(z, meta)
    v1_df = build_v1_fl_only_labels(feat_df)
    v2_df, meta_info = build_v2_joint_em_labels(feat_df)

    v1_path = OUT_DIR / "train_labels_v1_fl_only.csv"
    v2_path = OUT_DIR / "train_labels_v2_joint_em.csv"
    audit_path = OUT_DIR / "labeling_audit.json"

    v1_df.to_csv(v1_path, index=False)
    v2_df.to_csv(v2_path, index=False)

    # Audit cross-tab v1 vs v2, per-run proportions, textbook morphology stats
    ct_v1_v2 = pd.crosstab(v1_df["label"], v2_df["label"]).to_dict()
    ct_run = pd.crosstab(v2_df["run_code"], v2_df["label"]).to_dict()
    ct_zone = v2_df["trust_zone"].value_counts().to_dict()

    morph_summary = {}
    for cls, grp in v2_df.groupby("label"):
        morph_summary[cls] = {
            "n": int(len(grp)),
            "pct": round(100.0 * len(grp) / len(v2_df), 2),
            "diam_um_med": round(float(grp["bf_diam_um"].median()), 3),
            "od_mean_med": round(float(grp["bf_od_mean"].median()), 4),
            "gran_med": round(float(grp["bf_gran"].median()), 3),
            "ecc_med": round(float(grp["bf_ecc"].median()), 3),
            "cd14_clean_med": round(float(grp["cd14_clean"].median()), 2),
            "cd16_clean_med": round(float(grp["cd16_clean"].median()), 2),
            "conf_med": round(float(grp["label_conf"].median()), 4),
        }

    # Check flips from v1 -> v2
    flips = int((v1_df["macro_label"] != v2_df["macro_label"]).sum())
    audit = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_train": int(len(v2_df)),
        "v1_macro_counts": v1_df["macro_label"].value_counts().to_dict(),
        "v2_label_counts": v2_df["label"].value_counts().to_dict(),
        "v2_macro_counts": v2_df["macro_label"].value_counts().to_dict(),
        "v1_to_v2_macro_flips": flips,
        "v1_vs_v2_crosstab": ct_v1_v2,
        "v2_run_by_label": ct_run,
        "trust_zones": ct_zone,
        "n_pure_fl_anchor": int(v2_df["is_pure_fl_anchor"].sum()),
        "morph_summary": morph_summary,
        **meta_info,
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Done in {audit['elapsed_sec']}s -> saved {v1_path.name}, {v2_path.name}")
    print("v2 counts by run:")
    print(pd.crosstab(v2_df["run_code"], v2_df["label"]))
    print("\nv2 morphological validation (textbook check):")
    print(pd.DataFrame(morph_summary).T[["n", "pct", "diam_um_med", "od_mean_med", "gran_med", "cd14_clean_med", "cd16_clean_med", "conf_med"]])
    print(f"\nTrust zones: {ct_zone} | pure_fl_anchors={audit['n_pure_fl_anchor']} | v1->v2 macro flips={flips}")


if __name__ == "__main__":
    main()
