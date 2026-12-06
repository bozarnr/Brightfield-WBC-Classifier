"""Domain-invariant 6-frame brightfield feature engineering and adversarial shift audit.

Extracts ~75 biophysical, morphological, concentric-ring, GLCM, FFT, focus-peak,
and 6-frame tumbling features across all 4,800 train + 3,000 test cells.
Also builds unsupervised per-run robust-z alignment to suppress Instrument A vs B
optical contrast shifts, and runs an adversarial run/instrument classifier AUC audit.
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

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
PIXEL_UM = 0.1625
KERNEL3 = np.ones((3, 3), np.uint8)
SE_DISK = {r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)) for r in (1, 2, 3, 5)}

# Precompute exact 8-neighbor Rotation-Invariant Uniform LBP lookup table (codes 0..8 uniform; 9 non-uniform)
def _build_riu2_lut() -> np.ndarray:
    lut = np.full(256, 9, dtype=np.uint8)
    for code in range(256):
        bits = [(code >> b) & 1 for b in range(8)]
        transitions = sum(bits[b] != bits[(b + 1) % 8] for b in range(8))
        if transitions <= 2:
            lut[code] = sum(bits)
    return lut

RIU2_LUT = _build_riu2_lut()


def lbp_riu2_features(od_img: np.ndarray, m_er: np.ndarray) -> tuple[float, float, float, float, float]:
    """Fast vectorized 8-neighbor rotation-invariant uniform LBP inside eroded cell interior."""
    ys, xs = np.nonzero(m_er)
    if len(ys) < 16:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    y0, y1 = max(1, int(ys.min())), min(od_img.shape[0] - 1, int(ys.max()) + 1)
    x0, x1 = max(1, int(xs.min())), min(od_img.shape[1] - 1, int(xs.max()) + 1)
    if y1 <= y0 or x1 <= x0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    c = od_img[y0:y1, x0:x1]
    sub_m = m_er[y0:y1, x0:x1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros(c.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        nb = od_img[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        code |= ((nb >= c).astype(np.uint8) << bit)
    riu = RIU2_LUT[code][sub_m]
    hist = np.bincount(riu, minlength=10).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    nz = p[p > 0]
    ent = float(-np.sum(nz * np.log2(nz)))
    flat = float(p[0] + p[1] + p[7] + p[8])
    edge = float(p[3] + p[4] + p[5])
    spot = float(p[2] + p[6])
    nonunif = float(p[9])
    return flat, edge, spot, nonunif, ent


def nuclear_and_granulometry_features(od_img: np.ndarray, m: np.ndarray, cy: float, cx: float, area: int) -> dict:
    """Dark-core nuclear shape (kidney monocyte vs round lymph vs lobed neut) + Vincent granulometry."""
    inside_od = od_img[m]
    nuc_thr = max(0.06, float(np.percentile(inside_od, 65)))
    nuc_m = m & (od_img >= nuc_thr)
    nuc_area = int(nuc_m.sum())
    nuc_area_ratio = float(nuc_area / max(area, 1))

    if nuc_area >= 12 and (area - nuc_area) >= 6:
        nuc_od_contrast = float(np.mean(od_img[nuc_m]) - np.mean(od_img[m & (~nuc_m)]))
    else:
        nuc_od_contrast = 0.0

    if nuc_area >= 12:
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(nuc_m.astype(np.uint8), connectivity=8)
        nuc_n_lobes = int(sum(1 for cid in range(1, n_cc) if stats[cid, cv2.CC_STAT_AREA] >= 12))
        nuc_n_lobes = max(nuc_n_lobes, 1)
        # Largest connected nuclear component shape
        best_cid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        nc_mask = (nuc_m & (cv2.connectedComponents(nuc_m.astype(np.uint8))[1] == best_cid)) if nuc_n_lobes > 1 else nuc_m
        cnts, _ = cv2.findContours(nc_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            hull = cv2.convexHull(cnt)
            h_area = max(float(cv2.contourArea(hull)), 1.0)
            nuc_solidity = float(cv2.contourArea(cnt) / h_area)
        else:
            nuc_solidity = 1.0
        nys, nxs = np.nonzero(nuc_m)
        ncy, ncx = float(nys.mean()), float(nxs.mean())
        ncov = np.cov(np.vstack([nys - ncy, nxs - ncx]))
        nev = np.sort(np.linalg.eigvalsh(ncov))[::-1]
        nuc_ecc = float(np.sqrt(max(0.0, 1.0 - nev[1] / nev[0]))) if nev[0] > 0 else 0.0
        r_eq = max(np.sqrt(area / np.pi), 1.0)
        nuc_com_offset = float(np.hypot(ncy - cy, ncx - cx) / r_eq)
    else:
        nuc_n_lobes, nuc_solidity, nuc_ecc, nuc_com_offset = 0, 1.0, 0.0, 0.0

    # Vincent morphological granulometry spectrum on positive OD bounding patch
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, int(ys.min()) - 5), min(od_img.shape[0], int(ys.max()) + 6)
    x0, x1 = max(0, int(xs.min()) - 5), min(od_img.shape[1], int(xs.max()) + 6)
    od_pos = np.clip(od_img[y0:y1, x0:x1], 0.0, 2.5).astype(np.float32)
    sub_m = m[y0:y1, x0:x1]
    base_vol = max(float(od_pos[sub_m].mean()), 1e-4)
    vols = {}
    for r, se in SE_DISK.items():
        opened = cv2.morphologyEx(od_pos, cv2.MORPH_OPEN, se)
        vols[r] = float(max(0.0, base_vol - float(opened[sub_m].mean())) / base_vol)

    return {
        "nuc_area_ratio": nuc_area_ratio,
        "nuc_solidity": nuc_solidity,
        "nuc_n_lobes": float(nuc_n_lobes),
        "nuc_eccentricity": nuc_ecc,
        "nuc_com_offset": nuc_com_offset,
        "nuc_od_contrast": nuc_od_contrast,
        "granulom_r1": vols[1],
        "granulom_r2": vols[2],
        "granulom_r3": vols[3],
        "granulom_r5": vols[5],
        "granulom_fine_to_coarse": float(vols[1] / max(vols[5], 1e-3)),
    }


def mad_clean_bg(img: np.ndarray, mask: np.ndarray, min_edt: float = 5.0) -> tuple[float, float]:
    """Halo-free & neighbor-clipped background median and robust std."""
    m = mask > 0
    if not (~m).any():
        return float(np.median(img)), 1.0
    edt = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    outer = img[edt >= min_edt]
    if len(outer) < 30:
        outer = img[~m]
    med0 = float(np.median(outer))
    mad0 = max(float(np.median(np.abs(outer - med0))), 0.8)
    kept = outer[np.abs(outer - med0) <= 3.0 * 1.4826 * mad0]
    if len(kept) < 20:
        kept = outer
    bg = float(np.median(kept))
    bg_std = max(1.4826 * float(np.median(np.abs(kept - bg))), 0.5)
    return bg, bg_std


def glcm_16_features(od_img: np.ndarray, m: np.ndarray) -> tuple[float, float, float, float]:
    """Fast vectorized 16-level GLCM texture inside mask bounding box (0 & 90 deg, d=1)."""
    ys, xs = np.nonzero(m)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub_od = od_img[y0:y1, x0:x1]
    sub_m = m[y0:y1, x0:x1]
    # Quantize OD cleanly in fixed physical range [-0.2, 1.8] -> 16 bins (domain-invariant!)
    q = np.clip(((sub_od + 0.2) / 2.0 * 15.0).astype(np.int32), 0, 15)

    # Horizontal & vertical valid pairs strictly inside cell mask
    a_h, b_h = q[:, :-1][sub_m[:, :-1] & sub_m[:, 1:]], q[:, 1:][sub_m[:, :-1] & sub_m[:, 1:]]
    a_v, b_v = q[:-1, :][sub_m[:-1, :] & sub_m[1:, :]], q[1:, :][sub_m[:-1, :] & sub_m[1:, :]]
    a = np.concatenate([a_h, a_v])
    b = np.concatenate([b_h, b_v])
    if len(a) < 10:
        return 0.0, 1.0, 0.25, 0.0
    idx = np.concatenate([a * 16 + b, b * 16 + a])
    mat = np.bincount(idx, minlength=256).reshape(16, 16).astype(np.float64)
    p = mat / mat.sum()
    i_idx, j_idx = np.indices((16, 16))
    contrast = float(np.sum(p * ((i_idx - j_idx) ** 2)))
    homog = float(np.sum(p / (1.0 + np.abs(i_idx - j_idx))))
    energy = float(np.sum(p ** 2))
    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return contrast, homog, energy, entropy


def fft_radial_features(od_img: np.ndarray, m: np.ndarray) -> tuple[float, float, float, float]:
    """Radial spatial frequency energy bands on masked 32x32 centered OD crop."""
    ys, xs = np.nonzero(m)
    cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    pad_od = np.pad(od_img * m, 16, mode="constant")
    cy_p, cx_p = cy + 16, cx + 16
    patch = pad_od[cy_p - 16 : cy_p + 16, cx_p - 16 : cx_p + 16]
    patch = patch - patch.mean()
    spec = np.abs(np.fft.fftshift(np.fft.fft2(patch))) ** 2
    yy, xx = np.indices((32, 32))
    rr = np.hypot(yy - 16.0, xx - 16.0)
    tot = float(spec[rr >= 1.0].sum()) + 1e-9
    low = float(spec[(rr >= 1.0) & (rr < 4.0)].sum() / tot)
    mid = float(spec[(rr >= 4.0) & (rr < 9.0)].sum() / tot)
    high = float(spec[rr >= 9.0].sum() / tot)
    ps = spec[rr >= 1.0] / tot
    ps = ps[ps > 1e-12]
    ent = float(-np.sum(ps * np.log2(ps)))
    return low, mid, high, ent


def extract_single_frame_features(g: np.ndarray, m_raw: np.ndarray) -> dict | None:
    """Compute biophysical features for one 96x96 BF frame."""
    m = m_raw > 0
    area = int(m.sum())
    if area < 20:
        return None

    bg, bg_std = mad_clean_bg(g, m, min_edt=5.0)
    od_img = np.log(np.clip(np.float32(bg), 10.0, 255.0) / np.clip(g, 5.0, 255.0)).astype(np.float32)
    inside_g = g[m]
    inside_od = od_img[m]
    rel = inside_g - bg

    # Eroded interior (removes ~1 px Instrument A vs B contour-width bias)
    m_er = cv2.erode(m.astype(np.uint8), KERNEL3, iterations=1) > 0
    if m_er.sum() < 12:
        m_er = m
    od_er = od_img[m_er]

    # Multi-scale high-pass granularity
    hp3 = g - uniform_filter(g, 3)
    hp5 = g - uniform_filter(g, 5)
    hp9 = g - uniform_filter(g, 9)

    def mad(arr):
        med = np.median(arr)
        return float(np.median(np.abs(arr - med)))

    # Gradient & Laplacian sharpness inside eroded interior
    gx = cv2.Sobel(od_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(od_img, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)[m_er]
    lap = cv2.Laplacian(od_img, cv2.CV_32F, ksize=3)[m_er]

    # Concentric radial profile via normalized distance to boundary
    edt_in = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    rmax = max(float(edt_in.max()), 1e-3)
    rn = edt_in / rmax
    m_core = m & (rn >= 0.60)
    m_mid = m & (rn >= 0.30) & (rn < 0.60)
    m_rim = m & (rn < 0.30)
    od_core = float(np.mean(od_img[m_core])) if m_core.any() else float(inside_od.mean())
    od_mid = float(np.mean(od_img[m_mid])) if m_mid.any() else float(inside_od.mean())
    od_rim = float(np.mean(od_img[m_rim])) if m_rim.any() else float(inside_od.mean())
    gran_core = mad(hp5[m_core]) if m_core.sum() >= 6 else mad(hp5[m])
    gran_rim = mad(hp5[m_rim]) if m_rim.sum() >= 6 else mad(hp5[m])

    # Geometry & Hu moments
    ys, xs = np.nonzero(m)
    cy, cx = float(ys.mean()), float(xs.mean())
    cov = np.cov(np.vstack([ys - cy, xs - cx]))
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    ecc = float(np.sqrt(max(0.0, 1.0 - ev[1] / ev[0]))) if ev[0] > 0 else 0.0
    theta_rad = float((0.5 * np.arctan2(2.0 * cov[0, 1], cov[1, 1] - cov[0, 0])) % np.pi)
    maj_um = float(4.0 * np.sqrt(max(ev[0], 0.0)) * PIXEL_UM)
    min_um = float(4.0 * np.sqrt(max(ev[1], 0.0)) * PIXEL_UM)

    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        perim = max(float(cv2.arcLength(cnt, True)), 1.0)
        hull = cv2.convexHull(cnt)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        solidity = float(area / hull_area)
        circularity = float(min(1.2, 4.0 * np.pi * area / (perim ** 2)))
        mom = cv2.moments(cnt)
        hu = cv2.HuMoments(mom).ravel()
        hu0 = float(-np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-12))
        hu1 = float(-np.sign(hu[1]) * np.log10(abs(hu[1]) + 1e-12))
    else:
        perim, solidity, circularity, hu0, hu1 = 1.0, 1.0, 1.0, 0.0, 0.0

    # Optical-vs-geometric center-of-mass asymmetry
    w_od = np.clip(inside_od, 0.0, None)
    w_sum = float(w_od.sum())
    if w_sum > 1e-3:
        cy_od = float((ys * w_od).sum() / w_sum)
        cx_od = float((xs * w_od).sum() / w_sum)
        r_eq = max(np.sqrt(area / np.pi), 1.0)
        od_com_offset = float(np.hypot(cy_od - cy, cx_od - cx) / r_eq)
    else:
        od_com_offset = 0.0

    glcm_c, glcm_h, glcm_e, glcm_ent = glcm_16_features(od_img, m)
    fft_l, fft_m, fft_h, fft_ent = fft_radial_features(od_img, m)
    lbp_flat, lbp_edge, lbp_spot, lbp_nonunif, lbp_ent = lbp_riu2_features(od_img, m_er)
    nuc_gran = nuclear_and_granulometry_features(od_img, m, cy, cx, area)

    # Skewness of OD inside cell
    od_m = float(inside_od.mean())
    od_s = max(float(inside_od.std()), 1e-6)
    od_skew = float(np.mean(((inside_od - od_m) / od_s) ** 3))

    return {
        "bg_clean": bg,
        "bg_std_clean": bg_std,
        "area_px": float(area),
        "diam_um": float(2.0 * np.sqrt(area / np.pi) * PIXEL_UM),
        "perim_um": float(perim * PIXEL_UM),
        "circularity": circularity,
        "solidity": solidity,
        "eccentricity": ecc,
        "theta_rad": theta_rad,
        "major_um": maj_um,
        "minor_um": min_um,
        "aspect_ratio": float(maj_um / max(min_um, 1e-3)),
        "hu0": hu0,
        "hu1": hu1,
        "od_mean": od_m,
        "od_std": float(inside_od.std()),
        "od_p10": float(np.percentile(inside_od, 10)),
        "od_p50": float(np.median(inside_od)),
        "od_p90": float(np.percentile(inside_od, 90)),
        "od_iqr": float(np.percentile(inside_od, 75) - np.percentile(inside_od, 25)),
        "od_skew": od_skew,
        "od_integrated": float(inside_od.sum()),
        "od_erode_mean": float(od_er.mean()),
        "od_erode_std": float(od_er.std()),
        "od_erode_p90": float(np.percentile(od_er, 90)),
        "rel_mean": float(rel.mean()),
        "rel_std": float(rel.std()),
        "rel_p10": float(np.percentile(rel, 10)),
        "rel_p90": float(np.percentile(rel, 90)),
        "dark_frac_15": float((rel < -15.0).mean()),
        "dark_frac_30": float((rel < -30.0).mean()),
        "bright_frac_10": float((rel > 10.0).mean()),
        "gran_k3": mad(hp3[m]),
        "gran_k5": mad(hp5[m]),
        "gran_k9": mad(hp9[m]),
        "gran_erode_k5": mad(hp5[m_er]),
        "gran_erode_p90_k5": float(np.percentile(np.abs(hp5[m_er] - np.median(hp5[m_er])), 90)),
        "sobel_erode_mean": float(grad_mag.mean()),
        "sobel_erode_p90": float(np.percentile(grad_mag, 90)),
        "lap_erode_std": float(lap.std()),
        "lap_erode_abs_mean": float(np.abs(lap).mean()),
        "od_core": od_core,
        "od_mid": od_mid,
        "od_rim": od_rim,
        "od_core_minus_rim": float(od_core - od_rim),
        "od_mid_minus_rim": float(od_mid - od_rim),
        "gran_core_minus_rim": float(gran_core - gran_rim),
        "od_com_offset": od_com_offset,
        "glcm_contrast": glcm_c,
        "glcm_homog": glcm_h,
        "glcm_energy": glcm_e,
        "glcm_entropy": glcm_ent,
        "fft_low": fft_l,
        "fft_mid": fft_m,
        "fft_high": fft_h,
        "fft_entropy": fft_ent,
        "lbp_flat_frac": lbp_flat,
        "lbp_edge_frac": lbp_edge,
        "lbp_spot_frac": lbp_spot,
        "lbp_nonunif_frac": lbp_nonunif,
        "lbp_entropy": lbp_ent,
        **nuc_gran,
    }


def extract_cell_6frame_features(bf_i: np.ndarray, mask_i: np.ndarray) -> dict:
    """Aggregate 6 frames into medians, focus-peak descriptors, and tumbling dynamics."""
    frames = []
    for f in range(6):
        res = extract_single_frame_features(bf_i[f].astype(np.float32), mask_i[f])
        if res is not None:
            frames.append(res)
    if not frames:
        return {"n_valid_frames": 0}

    fdf = pd.DataFrame(frames)
    med = fdf.median().to_dict()

    # Best-focus frame (sharpest eroded interior OD Laplacian)
    best_idx = int(fdf["lap_erode_std"].idxmax())
    best = fdf.iloc[best_idx]
    med.pop("theta_rad", None)
    med["n_valid_frames"] = int(len(frames))
    med["best_od_erode_mean"] = float(best["od_erode_mean"])
    med["best_gran_erode_k5"] = float(best["gran_erode_k5"])
    med["best_lap_std"] = float(best["lap_erode_std"])
    med["best_glcm_contrast"] = float(best["glcm_contrast"])
    med["best_nuc_solidity"] = float(best["nuc_solidity"])

    # 6-frame trajectory dynamics (tumbling / focus consistency / angular velocity)
    areas = fdf["area_px"].to_numpy()
    laps = fdf["lap_erode_std"].to_numpy()
    thetas = fdf["theta_rad"].to_numpy()
    if len(thetas) >= 2:
        dth = np.abs(np.diff(thetas))
        dth = np.minimum(dth, np.pi - dth)
        med["theta_vel_mean_6f"] = float(dth.mean())
        med["theta_vel_max_6f"] = float(dth.max())
    else:
        med["theta_vel_mean_6f"] = 0.0
        med["theta_vel_max_6f"] = 0.0
    med["area_ratio_6f"] = float(areas.max() / max(areas.min(), 1.0)) if len(areas) >= 2 else 1.0
    med["diam_cv_6f"] = float(fdf["diam_um"].std() / max(fdf["diam_um"].mean(), 1e-3)) if len(areas) >= 2 else 0.0
    med["ecc_std_6f"] = float(fdf["eccentricity"].std()) if len(areas) >= 2 else 0.0
    med["ecc_max_6f"] = float(fdf["eccentricity"].max())
    med["od_range_6f"] = float(fdf["od_mean"].max() - fdf["od_mean"].min())
    med["focus_cv_6f"] = float(laps.std() / max(laps.mean(), 1e-3)) if len(laps) >= 2 else 0.0
    return med


def add_unsupervised_run_alignment(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute unsupervised per-run robust z-scores for contrast-sensitive features."""
    align_cols = [
        "diam_um",
        "od_mean",
        "od_erode_mean",
        "od_erode_p90",
        "od_integrated",
        "gran_erode_k5",
        "gran_k5",
        "sobel_erode_mean",
        "lap_erode_std",
        "glcm_contrast",
        "glcm_entropy",
        "od_core_minus_rim",
        "dark_frac_15",
        "best_gran_erode_k5",
        "best_od_erode_mean",
    ]
    rz_cols = []
    out = df.copy()
    for c in align_cols:
        rz_name = f"rz_{c}"
        rz_cols.append(rz_name)
        vals = np.zeros(len(out), dtype=np.float64)
        for _run, idx in out.groupby("run_code").groups.items():
            arr = out.loc[idx, c].to_numpy(dtype=np.float64)
            med = float(np.nanmedian(arr))
            q25, q75 = np.nanpercentile(arr, [25, 75])
            iqr = max(float(q75 - q25), 1e-4)
            vals[idx] = np.clip((arr - med) / iqr, -6.0, 6.0)
        out[rz_name] = vals
    return out, rz_cols


def adversarial_shift_audit(df: pd.DataFrame, raw_cols: list[str], rz_cols: list[str]) -> dict:
    """Measure Instrument A vs B and Train vs Test predictability with vs without alignment."""
    tr = df[df["split"] == "train"].copy()
    y_inst = (tr["instrument"] == "B").astype(int).to_numpy()
    y_split = (df["split"] == "test").astype(int).to_numpy()
    cv_tr = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    cv_all = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

    def lr_auc(X: np.ndarray, y: np.ndarray, cv) -> float:
        Xs = StandardScaler().fit_transform(np.nan_to_num(X))
        clf = LogisticRegression(C=0.5, max_iter=1000)
        p = cross_val_predict(clf, Xs, y, cv=cv, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, p))

    # Individual raw feature AUC for top leaky features
    single_aucs = {}
    for c in raw_cols:
        if c in ("bg_clean", "bg_std_clean"):
            continue
        x = tr[c].to_numpy()
        if np.std(x) < 1e-9:
            continue
        auc = roc_auc_score(y_inst, x)
        single_aucs[c] = round(float(max(auc, 1.0 - auc)), 4)
    top_leaky = dict(sorted(single_aucs.items(), key=lambda kv: kv[1], reverse=True)[:10])

    # Subset of geometry + aligned domain-invariant features
    inv_geom = ["circularity", "solidity", "eccentricity", "aspect_ratio", "hu0", "hu1",
                "fft_low", "fft_mid", "fft_high", "fft_entropy", "od_com_offset", "area_ratio_6f", "ecc_std_6f"]
    pure_raw_no_bg = [c for c in raw_cols if c not in ("bg_clean", "bg_std_clean", "n_valid_frames")]

    auc_inst_with_bg = lr_auc(tr[pure_raw_no_bg + ["bg_clean", "bg_std_clean"]].to_numpy(), y_inst, cv_tr)
    auc_inst_raw = lr_auc(tr[pure_raw_no_bg].to_numpy(), y_inst, cv_tr)
    auc_inst_aligned = lr_auc(tr[rz_cols + inv_geom].to_numpy(), y_inst, cv_tr)
    auc_split_raw = lr_auc(df[pure_raw_no_bg].to_numpy(), y_split, cv_all)
    auc_split_aligned = lr_auc(df[rz_cols + inv_geom].to_numpy(), y_split, cv_all)

    return {
        "auc_inst_with_bg": round(auc_inst_with_bg, 4),
        "auc_inst_raw_no_bg": round(auc_inst_raw, 4),
        "auc_inst_aligned_rz_geom": round(auc_inst_aligned, 4),
        "auc_train_vs_test_raw": round(auc_split_raw, 4),
        "auc_train_vs_test_aligned": round(auc_split_aligned, 4),
        "top_inst_leaky_raw_features": top_leaky,
    }


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for split in ("train", "test"):
        z = np.load(DATA_DIR / split / "cells.npz")
        meta = pd.read_csv(DATA_DIR / split / "cells.csv", dtype={"cell_id": str})
        ids, bf, bfm = z["cell_id"], z["bf"], z["bf_mask"]
        assert (meta["cell_id"].to_numpy() == ids.astype(str)).all()
        for i in range(len(ids)):
            f = extract_cell_6frame_features(bf[i], bfm[i])
            f["cell_id"] = str(ids[i])
            f["split"] = split
            f["run_code"] = str(meta["run_code"].iloc[i])
            f["instrument"] = str(meta["instrument"].iloc[i])
            all_rows.append(f)
            if (i + 1) % 1500 == 0:
                print(f"  {split}: {i + 1}/{len(ids)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    meta_cols = {"cell_id", "split", "run_code", "instrument", "n_valid_frames"}
    raw_cols = [c for c in df.columns if c not in meta_cols]
    df, rz_cols = add_unsupervised_run_alignment(df)

    audit = adversarial_shift_audit(df, raw_cols, rz_cols)
    audit["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    audit["n_rows"] = int(len(df))
    audit["n_raw_features"] = int(len(raw_cols) - 2)
    audit["n_rz_features"] = int(len(rz_cols))

    out_pq = OUT_DIR / "features_all.parquet"
    df.to_parquet(out_pq, index=False)
    (OUT_DIR / "feature_shift_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Saved {out_pq.name} ({df.shape}) in {audit['elapsed_sec']}s")
    print("Adversarial shift audit:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
