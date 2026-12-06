"""Read-only deep physics EDA across all 4,800 train + 3,000 test cells."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.stats import ks_2samp
from sklearn.linear_model import HuberRegressor
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_JSON = ROOT / "docs" / "eda_physics_findings.json"
OUT_MD = ROOT / "docs" / "eda_physics_findings.md"

QUANTILES = [5, 10, 25, 50, 75, 85, 90, 95, 97, 98, 99, 99.5, 99.8, 100]
PIXEL_UM = 0.1625


def summarize_array(arr):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0}
    q25, q50, q75 = np.percentile(a, [25, 50, 75])
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "median": float(q50),
        "iqr": float(q75 - q25),
        "p5": float(np.percentile(a, 5)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(q25),
        "p75": float(q75),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
    }


def quantile_dict(arr, qs=QUANTILES):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {}
    vals = np.percentile(a, qs)
    return {str(q): float(v) for q, v in zip(qs, vals)}


def analyze_fl(train_npz, train_csv):
    """Analyze BF-FL registration, radial PSF halo, neighbor contamination, and marker tails."""
    fl = train_npz["fl"]          # (4800, 3, 96, 96)
    fl_mask = train_npz["fl_mask"]  # (4800, 3, 96, 96)
    n_cells = len(train_csv)

    records = []
    for i in range(n_cells):
        cid = str(train_csv["cell_id"].iloc[i])
        run = str(train_csv["run_code"].iloc[i])
        inst = str(train_csv["instrument"].iloc[i])
        for ch in range(3):
            marker = str(train_csv[f"fl_{ch}_marker"].iloc[i])
            region = str(train_csv[f"fl_{ch}_region"].iloc[i])
            img = fl[i, ch].astype(np.float32)
            m = fl_mask[i, ch] > 0
            area = int(m.sum())
            touches_border = bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any()) if area > 0 else False

            if area < 10:
                records.append({
                    "cell_idx": i, "cell_id": cid, "run_code": run, "instrument": inst,
                    "ch": ch, "marker": marker, "region": region,
                    "fl_area": area, "touches_border": touches_border, "valid": False,
                })
                continue

            ys, xs = np.nonzero(m)
            my, mx = float(ys.mean()), float(xs.mean())

            edt_out = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
            r1_3 = (edt_out > 0.0) & (edt_out <= 3.0)
            r4_6 = (edt_out > 3.0) & (edt_out <= 6.0)
            r7_12 = (edt_out > 6.0) & (edt_out <= 12.0)
            r_gt12 = edt_out > 12.0
            r5_8 = (edt_out >= 5.0) & (edt_out <= 8.0)
            r_outer = edt_out >= 5.0

            inside = img[m]
            outside = img[~m]
            bg_naive = float(np.median(outside))

            # Robust clean local background:
            # 1) 5-8px ring median (and MAD-clipped 5-8px)
            vals_5_8 = img[r5_8] if r5_8.any() else outside
            m58 = float(np.median(vals_5_8))
            mad58 = float(np.median(np.abs(vals_5_8 - m58)))
            thr58 = m58 + 3.0 * max(1.4826 * mad58, 1.0)
            clean_5_8 = vals_5_8[vals_5_8 <= thr58]
            bg_5_8_med = m58
            bg_5_8_trim = float(np.median(clean_5_8)) if len(clean_5_8) > 0 else m58

            # 2) Outer >=5px MAD-clipped (removes far-field bright neighbors & PSF halo)
            vals_out = img[r_outer] if r_outer.any() else outside
            mo = float(np.median(vals_out))
            mado = float(np.median(np.abs(vals_out - mo)))
            thro = mo + 3.0 * max(1.4826 * mado, 1.0)
            clean_out = vals_out[vals_out <= thro]
            bg_clean = float(np.median(clean_out)) if len(clean_out) > 0 else mo
            bg_clean_std = float(np.std(clean_out)) if len(clean_out) > 0 else float(np.std(vals_out))

            # Ring stats (raw medians & p95/max)
            in_med = float(np.median(inside))
            in_mean = float(np.mean(inside))
            in_p75 = float(np.percentile(inside, 75))
            in_p90 = float(np.percentile(inside, 90))
            in_p95 = float(np.percentile(inside, 95))
            in_max = float(np.max(inside))

            v13 = img[r1_3]
            v46 = img[r4_6]
            v712 = img[r7_12]
            vgt12 = img[r_gt12]

            r1_3_med = float(np.median(v13)) if len(v13) else np.nan
            r1_3_p90 = float(np.percentile(v13, 90)) if len(v13) else np.nan
            r4_6_med = float(np.median(v46)) if len(v46) else np.nan
            r4_6_p25 = float(np.percentile(v46, 25)) if len(v46) else np.nan
            r4_6_p95 = float(np.percentile(v46, 95)) if len(v46) else np.nan
            r7_12_med = float(np.median(v712)) if len(v712) else np.nan
            r7_12_p95 = float(np.percentile(v712, 95)) if len(v712) else np.nan
            rgt12_med = float(np.median(vgt12)) if len(vgt12) else np.nan
            rgt12_p99 = float(np.percentile(vgt12, 99)) if len(vgt12) else np.nan
            rgt12_max = float(np.max(vgt12)) if len(vgt12) else np.nan

            out_gt6 = img[edt_out > 6.0]
            far_p99 = float(np.percentile(out_gt6, 99)) if len(out_gt6) else np.nan
            far_max = float(np.max(out_gt6)) if len(out_gt6) else np.nan
            out_gt3 = img[edt_out > 3.0]
            out3_p99 = float(np.percentile(out_gt3, 99)) if len(out_gt3) else np.nan
            out3_max = float(np.max(out_gt3)) if len(out_gt3) else np.nan

            # Registration: weighted centroid and smoothed peak inside d <= 6px ROI
            roi = edt_out <= 6.0
            ry, rx = np.nonzero(roi)
            w = np.maximum(0.0, img[roi] - bg_clean - 3.0)
            w_sum = float(w.sum())
            if w_sum > 0:
                fy = float((ry * w).sum() / w_sum)
                fx = float((rx * w).sum() / w_sum)
                dy = fy - my
                dx = fx - mx
            else:
                dy = np.nan
                dx = np.nan

            # High-threshold weighted centroid (above 40% of peak inside+halo)
            sig_peak = max(in_p95 - bg_clean, 0.0)
            if sig_peak > 10.0:
                w2 = np.where((img[roi] - bg_clean) > 0.4 * sig_peak, img[roi] - bg_clean, 0.0)
                w2s = float(w2.sum())
                if w2s > 0:
                    dy_core = float((ry * w2).sum() / w2s) - my
                    dx_core = float((rx * w2).sum() / w2s) - mx
                else:
                    dy_core, dx_core = np.nan, np.nan
            else:
                dy_core, dx_core = np.nan, np.nan

            # Smoothed peak inside d <= 6px
            sm = cv2.GaussianBlur(img, (5, 5), 1.0)
            sm_roi = np.where(roi, sm, -1e9)
            py, px = np.unravel_index(np.argmax(sm_roi), sm_roi.shape)
            peak_dy = float(py) - my
            peak_dx = float(px) - mx

            records.append({
                "cell_idx": i, "cell_id": cid, "run_code": run, "instrument": inst,
                "ch": ch, "marker": marker, "region": region,
                "fl_area": area, "touches_border": touches_border, "valid": True,
                "mask_cy": my, "mask_cx": mx,
                "mask_offset_y": my - 47.5, "mask_offset_x": mx - 47.5,
                "bg_naive": bg_naive, "bg_5_8_med": bg_5_8_med, "bg_5_8_trim": bg_5_8_trim,
                "bg_clean": bg_clean, "bg_clean_std": bg_clean_std,
                "bg_naive_minus_clean": bg_naive - bg_clean,
                "in_med": in_med, "in_mean": in_mean, "in_p75": in_p75,
                "in_p90": in_p90, "in_p95": in_p95, "in_max": in_max,
                "fl_med_naive": in_med - bg_naive,
                "fl_med_clean": in_med - bg_clean,
                "fl_p75_clean": in_p75 - bg_clean,
                "fl_p90_clean": in_p90 - bg_clean,
                "fl_med_5_8trim": in_med - bg_5_8_trim,
                "r0_med_rel": in_med - bg_clean,
                "r1_3_med_rel": r1_3_med - bg_clean,
                "r1_3_p90_rel": r1_3_p90 - bg_clean,
                "r4_6_med_rel": r4_6_med - bg_clean,
                "r4_6_p25_rel": r4_6_p25 - bg_clean,
                "r4_6_p95_rel": r4_6_p95 - bg_clean,
                "r4_6_asym": r4_6_p95 - r4_6_p25,
                "r7_12_med_rel": r7_12_med - bg_clean,
                "r7_12_p95_rel": r7_12_p95 - bg_clean,
                "rgt12_med_rel": rgt12_med - bg_clean,
                "rgt12_p99_rel": rgt12_p99 - bg_clean,
                "rgt12_max_rel": rgt12_max - bg_clean,
                "far_p99_rel": far_p99 - bg_clean,
                "far_max_rel": far_max - bg_clean,
                "out3_p99_rel": out3_p99 - bg_clean,
                "out3_max_rel": out3_max - bg_clean,
                "dy": dy, "dx": dx,
                "dy_core": dy_core, "dx_core": dx_core,
                "peak_dy": peak_dy, "peak_dx": peak_dx,
            })

    df = pd.DataFrame(records)
    # Contamination flags
    df["has_far_neighbor_15"] = df["far_p99_rel"] > 15.0
    df["has_far_neighbor_25"] = df["far_p99_rel"] > 25.0
    df["has_far_neighbor_40"] = df["far_p99_rel"] > 40.0
    df["has_near_intrusion"] = (df["r4_6_asym"] > 20.0) | (df["r1_3_p90_rel"] > df["fl_p90_clean"] + 8.0)
    df["is_clean_crop"] = df["valid"] & (~df["has_far_neighbor_25"]) & (~df["has_near_intrusion"])
    return df


def analyze_bf(npz_data, csv_data, split_name):
    """Extract per-frame trajectory quality and per-cell BF morphological/optical features."""
    bf = npz_data["bf"]
    bf_mask = npz_data["bf_mask"]
    bf_frame = npz_data["bf_frame"]
    n_cells = len(csv_data)

    frame_records = []
    cell_records = []

    for i in range(n_cells):
        cid = str(csv_data["cell_id"].iloc[i])
        run = str(csv_data["run_code"].iloc[i])
        inst = str(csv_data["instrument"].iloc[i])
        frames_idx = bf_frame[i]
        dt_frames = np.diff(frames_idx)

        valid_rows = []
        n_lt20 = 0
        n_zero = 0
        n_border = 0
        all_areas = []

        for f in range(6):
            g = bf[i, f].astype(np.float32)
            m = bf_mask[i, f] > 0
            area = int(m.sum())
            all_areas.append(area)
            touches_border = bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any()) if area > 0 else False
            if area == 0:
                n_zero += 1
            if area < 20:
                n_lt20 += 1
            if touches_border:
                n_border += 1

            frame_records.append({
                "split": split_name, "cell_id": cid, "run_code": run, "instrument": inst,
                "frame_slot": f, "area_px": area, "touches_border": touches_border,
                "valid_ge20": area >= 20,
            })

            if area < 20:
                continue

            bg_mask = ~m
            bg = float(np.median(g[bg_mask])) if bg_mask.sum() > 50 else float(np.median(g))
            bg_std = float(np.std(g[bg_mask])) if bg_mask.sum() > 50 else float(np.std(g))
            inside = g[m]

            ys, xs = np.nonzero(m)
            cy, cx = float(ys.mean()), float(xs.mean())
            cov = np.cov(np.vstack([ys - cy, xs - cx]))
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            ecc = float(np.sqrt(max(0.0, 1.0 - ev[1] / ev[0]))) if ev[0] > 0 else 0.0

            # Contour solidity and circularity via OpenCV
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                c_area = float(cv2.contourArea(cnt))
                perim = float(cv2.arcLength(cnt, True))
                hull = cv2.convexHull(cnt)
                hull_area = float(cv2.contourArea(hull))
                solidity = float(c_area / hull_area) if hull_area > 0 else 1.0
                circularity = float(4.0 * np.pi * c_area / (perim * perim)) if perim > 0 else 0.0
                solidity = min(1.0, max(0.0, solidity))
                circularity = min(1.0, max(0.0, circularity))
            else:
                solidity = np.nan
                circularity = np.nan

            # Optical density & contrast
            od = -np.log((inside + 1.0) / (bg + 1.0))
            od_mean = float(np.mean(od))
            od_med = float(np.median(od))
            od_p90 = float(np.percentile(od, 90))

            p10_in = float(np.percentile(inside, 10))
            p90_in = float(np.percentile(inside, 90))
            bg_minus_p10 = bg - p10_in
            p90_minus_bg = p90_in - bg
            mean_rel = float(np.mean(inside) - bg)
            std_in = float(np.std(inside))

            # Granularity (5x5 high-pass residual)
            hp = (g - uniform_filter(g, 5))[m]
            granularity = float(np.median(np.abs(hp - np.median(hp))))
            hp_std = float(np.std(hp))

            # Center vs rim contrast inside contour
            edt_in = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
            max_r = float(edt_in.max())
            center_m = m & (edt_in >= 0.55 * max_r)
            rim_m = m & (edt_in <= 0.35 * max_r)
            if center_m.any() and rim_m.any():
                c_med = float(np.median(g[center_m]))
                r_med = float(np.median(g[rim_m]))
                center_vs_rim = c_med - r_med
                center_rel_bg = c_med - bg
                rim_rel_bg = r_med - bg
            else:
                center_vs_rim = np.nan
                center_rel_bg = np.nan
                rim_rel_bg = np.nan

            # Boundary profile (check mask dilation / defocus)
            edt_out = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
            in_edge = m & (edt_in <= 1.5)
            out_edge = (~m) & (edt_out <= 1.5)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)

            in_edge_rel = float(np.median(g[in_edge]) - bg) if in_edge.any() else np.nan
            out_edge_rel = float(np.median(g[out_edge]) - bg) if out_edge.any() else np.nan
            in_edge_grad = float(np.median(gmag[in_edge])) if in_edge.any() else np.nan
            out_edge_grad = float(np.median(gmag[out_edge])) if out_edge.any() else np.nan
            inner_core_grad = float(np.median(gmag[m & (edt_in > 2.0)])) if (m & (edt_in > 2.0)).any() else np.nan

            valid_rows.append({
                "area_px": float(area),
                "diam_um": float(2.0 * np.sqrt(area / np.pi) * PIXEL_UM),
                "eccentricity": ecc,
                "solidity": solidity,
                "circularity": circularity,
                "bg": bg,
                "bg_std": bg_std,
                "od_mean": od_mean,
                "od_med": od_med,
                "od_p90": od_p90,
                "bg_minus_p10": bg_minus_p10,
                "p90_minus_bg": p90_minus_bg,
                "mean_rel": mean_rel,
                "std_in": std_in,
                "granularity": granularity,
                "hp_std": hp_std,
                "dark_frac": float((inside < bg - 20.0).mean()),
                "bright_frac": float((inside > bg + 20.0).mean()),
                "center_vs_rim": center_vs_rim,
                "center_rel_bg": center_rel_bg,
                "rim_rel_bg": rim_rel_bg,
                "in_edge_rel": in_edge_rel,
                "out_edge_rel": out_edge_rel,
                "in_edge_grad": in_edge_grad,
                "out_edge_grad": out_edge_grad,
                "inner_core_grad": inner_core_grad,
                "cy_off": cy - 47.5,
                "cx_off": cx - 47.5,
            })

        n_valid = len(valid_rows)
        cell_row = {
            "split": split_name, "cell_idx": i, "cell_id": cid, "run_code": run, "instrument": inst,
            "n_valid_frames": n_valid, "n_lt20": n_lt20, "n_zero": n_zero, "n_border": n_border,
            "dt_frame_mean": float(np.mean(dt_frames)),
            "dt_frame_min": int(np.min(dt_frames)),
            "dt_frame_max": int(np.max(dt_frames)),
            "dt_frame_std": float(np.std(dt_frames)),
            "raw_area_min": int(min(all_areas)),
            "raw_area_max": int(max(all_areas)),
        }
        if n_valid > 0:
            vdf = pd.DataFrame(valid_rows)
            med = vdf.median(numeric_only=True).to_dict()
            cell_row.update(med)
            areas_v = vdf["area_px"].to_numpy()
            eccs_v = vdf["eccentricity"].to_numpy()
            cell_row["area_max_min_ratio"] = float(areas_v.max() / areas_v.min()) if areas_v.min() > 0 else np.nan
            cell_row["area_cv"] = float(areas_v.std() / areas_v.mean()) if areas_v.mean() > 0 else np.nan
            cell_row["ecc_std"] = float(eccs_v.std())
            cell_row["ecc_range"] = float(eccs_v.max() - eccs_v.min())
            cell_row["diam_std"] = float(vdf["diam_um"].std())
        else:
            cell_row["area_max_min_ratio"] = np.nan
            cell_row["area_cv"] = np.nan
            cell_row["ecc_std"] = np.nan
            cell_row["ecc_range"] = np.nan
            cell_row["diam_std"] = np.nan

        cell_records.append(cell_row)

    return pd.DataFrame(cell_records), pd.DataFrame(frame_records)


def test_shifted_mask_signal(train_npz, fl_df, reg_summary):
    """Test whether shifting fl_mask by the observed median (dy, dx) increases signal."""
    fl = train_npz["fl"]
    fl_mask = train_npz["fl_mask"]
    res = {}
    for (run, ch), g in fl_df[fl_df["valid"]].groupby(["run_code", "ch"]):
        bright = g[(g["fl_p90_clean"] > 20.0) & (~g["has_far_neighbor_25"])]
        if len(bright) < 10:
            continue
        dy_med = float(bright["dy_core"].median())
        dx_med = float(bright["dx_core"].median())
        dy_int = int(np.round(dy_med))
        dx_int = int(np.round(dx_med))

        orig_vals = []
        shift_vals = []
        dil1_vals = []
        kernel3 = np.ones((3, 3), np.uint8)
        for _, row in bright.iterrows():
            i = int(row["cell_idx"])
            img = fl[i, ch].astype(np.float32)
            m = (fl_mask[i, ch] > 0).astype(np.uint8)
            bg = row["bg_clean"]
            orig_vals.append(float(np.median(img[m > 0]) - bg))
            # Shift mask by (dy_int, dx_int)
            M = np.float32([[1, 0, dx_int], [0, 1, dy_int]])
            ms = cv2.warpAffine(m, M, (96, 96), flags=cv2.INTER_NEAREST) > 0
            shift_vals.append(float(np.median(img[ms]) - bg) if ms.any() else np.nan)
            md = cv2.dilate(m, kernel3, iterations=1) > 0
            dil1_vals.append(float(np.median(img[md]) - bg))
        res[f"{run}_ch{ch}_{bright['marker'].iloc[0]}"] = {
            "n_bright": int(len(bright)),
            "median_dy_core": dy_med,
            "median_dx_core": dx_med,
            "rounded_shift_yx": [dy_int, dx_int],
            "median_inside_orig": float(np.nanmedian(orig_vals)),
            "median_inside_shifted": float(np.nanmedian(shift_vals)),
            "median_inside_dil1": float(np.nanmedian(dil1_vals)),
        }
    return res


def main():
    t0 = time.time()
    print("Loading data...", flush=True)
    runs = json.load(open(DATA_DIR / "runs.json", encoding="utf-8"))
    train_csv = pd.read_csv(DATA_DIR / "train" / "cells.csv")
    test_csv = pd.read_csv(DATA_DIR / "test" / "cells.csv")
    train_npz = np.load(DATA_DIR / "train" / "cells.npz")
    test_npz = np.load(DATA_DIR / "test" / "cells.npz")

    assert (train_csv["cell_id"].astype(str).to_numpy() == train_npz["cell_id"].astype(str)).all()
    assert (test_csv["cell_id"].astype(str).to_numpy() == test_npz["cell_id"].astype(str)).all()

    print("1/3 Analyzing train FL (14,400 crops)...", flush=True)
    fl_df = analyze_fl(train_npz, train_csv)

    print("2/3 Analyzing train BF (28,800 frames)...", flush=True)
    tr_bf_df, tr_fr_df = analyze_bf(train_npz, train_csv, "train")

    print("3/3 Analyzing test BF (18,000 frames)...", flush=True)
    te_bf_df, te_fr_df = analyze_bf(test_npz, test_csv, "test")

    all_bf_df = pd.concat([tr_bf_df, te_bf_df], ignore_index=True)
    all_fr_df = pd.concat([tr_fr_df, te_fr_df], ignore_index=True)

    # Pivot FL clean values per train cell so we can cross-reference markers and BF
    fl_piv = fl_df.pivot(index="cell_idx", columns="ch", values="fl_med_clean")
    fl_piv.columns = [f"ch{c}_clean" for c in fl_piv.columns]
    fl_piv_p75 = fl_df.pivot(index="cell_idx", columns="ch", values="fl_p75_clean")
    fl_piv_p75.columns = [f"ch{c}_p75_clean" for c in fl_piv_p75.columns]
    fl_piv_naive = fl_df.pivot(index="cell_idx", columns="ch", values="fl_med_naive")
    fl_piv_naive.columns = [f"ch{c}_naive" for c in fl_piv_naive.columns]
    fl_piv_clean_flag = fl_df.pivot(index="cell_idx", columns="ch", values="is_clean_crop")
    fl_piv_clean_flag.columns = [f"ch{c}_crop_clean" for c in fl_piv_clean_flag.columns]
    fl_piv_far = fl_df.pivot(index="cell_idx", columns="ch", values="far_p99_rel")
    fl_piv_far.columns = [f"ch{c}_far_p99_rel" for c in fl_piv_far.columns]
    fl_piv_marker = fl_df.pivot(index="cell_idx", columns="ch", values="marker")
    fl_piv_marker.columns = [f"ch{c}_marker" for c in fl_piv_marker.columns]

    tr_full = tr_bf_df.set_index("cell_idx").join([
        fl_piv, fl_piv_p75, fl_piv_naive, fl_piv_clean_flag, fl_piv_far, fl_piv_marker
    ]).reset_index()

    # Map canonical marker columns (CD14, CD16, middle_marker)
    cd14_vals = np.full(len(tr_full), np.nan)
    cd16_vals = np.full(len(tr_full), np.nan)
    mid_vals = np.full(len(tr_full), np.nan)
    cd14_clean_flag = np.zeros(len(tr_full), dtype=bool)
    cd16_clean_flag = np.zeros(len(tr_full), dtype=bool)
    mid_clean_flag = np.zeros(len(tr_full), dtype=bool)

    for ch in range(3):
        m_col = tr_full[f"ch{ch}_marker"]
        is_14 = m_col == "CD14"
        is_16 = m_col == "CD16"
        cd14_vals[is_14] = tr_full.loc[is_14, f"ch{ch}_clean"]
        cd14_clean_flag[is_14] = tr_full.loc[is_14, f"ch{ch}_crop_clean"].astype(bool)
        cd16_vals[is_16] = tr_full.loc[is_16, f"ch{ch}_clean"]
        cd16_clean_flag[is_16] = tr_full.loc[is_16, f"ch{ch}_crop_clean"].astype(bool)
        if ch == 1:
            mid_vals[:] = tr_full["ch1_clean"]
            mid_clean_flag[:] = tr_full["ch1_crop_clean"].astype(bool)

    tr_full["CD14_clean"] = cd14_vals
    tr_full["CD16_clean"] = cd16_vals
    tr_full["MID_clean"] = mid_vals
    tr_full["CD14_crop_clean"] = cd14_clean_flag
    tr_full["CD16_crop_clean"] = cd16_clean_flag
    tr_full["MID_crop_clean"] = mid_clean_flag

    findings = {
        "dataset_summary": {
            "train_cells": int(len(train_csv)),
            "test_cells": int(len(test_csv)),
            "runs": runs,
            "fl_invalid_area_lt10": int((~fl_df["valid"]).sum()),
            "fl_touches_border": int(fl_df["touches_border"].sum()),
        }
    }

    # --- SECTION 1: BF-FL Spatial Registration ---
    reg_summary = {}
    for (run, ch), g in fl_df[fl_df["valid"]].groupby(["run_code", "ch"]):
        marker = str(g["marker"].iloc[0])
        region = str(g["region"].iloc[0])
        # Bright uncontaminated subset (p90 > 20 and no far neighbor >= 25)
        b20 = g[(g["fl_p90_clean"] > 20.0) & (~g["has_far_neighbor_25"])]
        b35 = g[(g["fl_p90_clean"] > 35.0) & (~g["has_far_neighbor_25"])]
        key = f"{run}_ch{ch}_{marker}"
        reg_summary[key] = {
            "run": run, "ch": int(ch), "marker": marker, "region": region,
            "n_total": int(len(g)),
            "fl_mask_area_median": float(g["fl_area"].median()),
            "fl_mask_offset_from_center_y": summarize_array(g["mask_offset_y"]),
            "fl_mask_offset_from_center_x": summarize_array(g["mask_offset_x"]),
            "bright_p90_gt20_clean": {
                "n": int(len(b20)),
                "dy_weighted": summarize_array(b20["dy"]),
                "dx_weighted": summarize_array(b20["dx"]),
                "dy_core40": summarize_array(b20["dy_core"]),
                "dx_core40": summarize_array(b20["dx_core"]),
                "peak_dy": summarize_array(b20["peak_dy"]),
                "peak_dx": summarize_array(b20["peak_dx"]),
            },
            "bright_p90_gt35_clean": {
                "n": int(len(b35)),
                "dy_core40": summarize_array(b35["dy_core"]),
                "dx_core40": summarize_array(b35["dx_core"]),
                "peak_dy": summarize_array(b35["peak_dy"]),
                "peak_dx": summarize_array(b35["peak_dx"]),
            },
        }
    shift_test = test_shifted_mask_signal(train_npz, fl_df, reg_summary)
    findings["section1_registration"] = {
        "per_run_channel": reg_summary,
        "mask_shift_vs_dilate_experiment": shift_test,
    }

    # --- SECTION 2: PSF Halo vs Far-Field Bright Neighbor Contamination ---
    halo_summary = {}
    for (run, ch), g in fl_df[fl_df["valid"]].groupby(["run_code", "ch"]):
        marker = str(g["marker"].iloc[0])
        key = f"{run}_ch{ch}_{marker}"
        iso_bright = g[(g["fl_med_clean"] > 30.0) & (~g["has_far_neighbor_15"])]
        iso_neg = g[(g["fl_med_clean"].abs() < 4.0) & (~g["has_far_neighbor_15"])]
        # Negative subset including contaminated crops to measure naive vs clean bg noise
        all_neg_clean_est = g[g["fl_med_clean"] < 6.0]

        halo_summary[key] = {
            "n_valid": int(len(g)),
            "bg_clean_median": float(g["bg_clean"].median()),
            "bg_clean_std_pixel_noise": float(g["bg_clean_std"].median()),
            "bg_naive_minus_clean_p50_p90_p99": {
                "p50": float(g["bg_naive_minus_clean"].median()),
                "p90": float(np.percentile(g["bg_naive_minus_clean"], 90)),
                "p99": float(np.percentile(g["bg_naive_minus_clean"], 99)),
                "max": float(g["bg_naive_minus_clean"].max()),
            },
            "far_neighbor_rate": {
                "far_p99_gt15": float(g["has_far_neighbor_15"].mean()),
                "far_p99_gt25": float(g["has_far_neighbor_25"].mean()),
                "far_p99_gt40": float(g["has_far_neighbor_40"].mean()),
                "far_max_gt25": float((g["far_max_rel"] > 25.0).mean()),
                "near_intrusion": float(g["has_near_intrusion"].mean()),
                "clean_crop_rate": float(g["is_clean_crop"].mean()),
            },
            "radial_profile_isolated_bright_med_gt30": {
                "n": int(len(iso_bright)),
                "d0_inside_med": float(iso_bright["r0_med_rel"].median()) if len(iso_bright) else np.nan,
                "d1_3_med": float(iso_bright["r1_3_med_rel"].median()) if len(iso_bright) else np.nan,
                "d4_6_med": float(iso_bright["r4_6_med_rel"].median()) if len(iso_bright) else np.nan,
                "d7_12_med": float(iso_bright["r7_12_med_rel"].median()) if len(iso_bright) else np.nan,
                "d_gt12_med": float(iso_bright["rgt12_med_rel"].median()) if len(iso_bright) else np.nan,
                "halo_ratio_1_3_to_inside": float(iso_bright["r1_3_med_rel"].median() / max(iso_bright["r0_med_rel"].median(), 1e-6)) if len(iso_bright) else np.nan,
                "halo_ratio_4_6_to_inside": float(iso_bright["r4_6_med_rel"].median() / max(iso_bright["r0_med_rel"].median(), 1e-6)) if len(iso_bright) else np.nan,
            },
            "radial_profile_isolated_negative": {
                "n": int(len(iso_neg)),
                "d0_inside_med": float(iso_neg["r0_med_rel"].median()) if len(iso_neg) else np.nan,
                "d1_3_med": float(iso_neg["r1_3_med_rel"].median()) if len(iso_neg) else np.nan,
                "d4_6_med": float(iso_neg["r4_6_med_rel"].median()) if len(iso_neg) else np.nan,
                "d7_12_med": float(iso_neg["r7_12_med_rel"].median()) if len(iso_neg) else np.nan,
                "d_gt12_med": float(iso_neg["rgt12_med_rel"].median()) if len(iso_neg) else np.nan,
            },
            "naive_vs_clean_on_neg_subset": {
                "n": int(len(all_neg_clean_est)),
                "clean_std": float(all_neg_clean_est["fl_med_clean"].std()),
                "naive_std": float(all_neg_clean_est["fl_med_naive"].std()),
                "clean_iqr": float(np.subtract(*np.percentile(all_neg_clean_est["fl_med_clean"], [75, 25]))),
                "naive_iqr": float(np.subtract(*np.percentile(all_neg_clean_est["fl_med_naive"], [75, 25]))),
                "clean_p5_p95": [float(np.percentile(all_neg_clean_est["fl_med_clean"], 5)), float(np.percentile(all_neg_clean_est["fl_med_clean"], 95))],
                "naive_p5_p95": [float(np.percentile(all_neg_clean_est["fl_med_naive"], 5)), float(np.percentile(all_neg_clean_est["fl_med_naive"], 95))],
                "naive_lt_minus5_rate": float((all_neg_clean_est["fl_med_naive"] < -5.0).mean()),
                "clean_lt_minus5_rate": float((all_neg_clean_est["fl_med_clean"] < -5.0).mean()),
                "ring5_8_med_minus_clean_p95": float(np.percentile(all_neg_clean_est["bg_5_8_med"] - all_neg_clean_est["bg_clean"], 95)),
            },
        }
    findings["section2_psf_and_contamination"] = halo_summary

    # --- SECTION 3: Extreme-Tail & Rare Subtype Discovery ---
    tails_summary = {}
    for (run, ch), g in fl_df[fl_df["valid"]].groupby(["run_code", "ch"]):
        marker = str(g["marker"].iloc[0])
        key = f"{run}_ch{ch}_{marker}"
        gc = g[g["is_clean_crop"]]
        thrs = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100]
        tails_summary[key] = {
            "n_all": int(len(g)),
            "n_clean": int(len(gc)),
            "quantiles_med_clean_all": quantile_dict(g["fl_med_clean"]),
            "quantiles_med_clean_only_clean_crops": quantile_dict(gc["fl_med_clean"]),
            "quantiles_p75_clean_only_clean_crops": quantile_dict(gc["fl_p75_clean"]),
            "counts_med_clean_gt_all": {str(t): int((g["fl_med_clean"] > t).sum()) for t in thrs},
            "counts_med_clean_gt_clean_crops": {str(t): int((gc["fl_med_clean"] > t).sum()) for t in thrs},
            "counts_p75_clean_gt_clean_crops": {str(t): int((gc["fl_p75_clean"] > t).sum()) for t in thrs},
        }

    # Rare subtype cross-marker & BF correlation analyses
    rare_subtypes = {}

    # 3a. R1 vs R4 CD56
    for r in ["R1", "R4"]:
        sub = tr_full[tr_full["run_code"] == r]
        cd56_hi20 = sub[sub["MID_clean"] > 20.0]
        cd56_hi30 = sub[sub["MID_clean"] > 30.0]
        cd56_hi40 = sub[sub["MID_clean"] > 40.0]
        cd56_neg = sub[(sub["MID_clean"] < 5.0) & (sub["CD14_clean"] < 10.0) & (sub["CD16_clean"] < 10.0)]
        # Also look at top 30 CD56 cells in clean crops
        clean_sub = sub[sub["MID_crop_clean"]]
        top30 = clean_sub.nlargest(30, "MID_clean")
        # Compare NK-like (CD56 > 20, CD16 > 10, CD14 < 15) vs CD56+ CD16-
        rare_subtypes[f"{r}_CD56"] = {
            "n_gt15": int((sub["MID_clean"] > 15).sum()),
            "n_gt20": int(len(cd56_hi20)),
            "n_gt30": int(len(cd56_hi30)),
            "n_gt40": int(len(cd56_hi40)),
            "n_clean_gt20": int((clean_sub["MID_clean"] > 20).sum()),
            "n_clean_gt30": int((clean_sub["MID_clean"] > 30).sum()),
            "n_clean_gt40": int((clean_sub["MID_clean"] > 40).sum()),
            "gt20_profile": {
                "n": int(len(cd56_hi20)),
                "diam_um": summarize_array(cd56_hi20["diam_um"]),
                "CD16_clean": summarize_array(cd56_hi20["CD16_clean"]),
                "CD14_clean": summarize_array(cd56_hi20["CD14_clean"]),
                "granularity": summarize_array(cd56_hi20["granularity"]),
                "frac_CD16_gt10": float((cd56_hi20["CD16_clean"] > 10).mean()) if len(cd56_hi20) else np.nan,
                "frac_CD16_gt15": float((cd56_hi20["CD16_clean"] > 15).mean()) if len(cd56_hi20) else np.nan,
                "frac_CD14_gt15": float((cd56_hi20["CD14_clean"] > 15).mean()) if len(cd56_hi20) else np.nan,
            },
            "gt30_profile": {
                "n": int(len(cd56_hi30)),
                "diam_um": summarize_array(cd56_hi30["diam_um"]),
                "CD16_clean": summarize_array(cd56_hi30["CD16_clean"]),
                "CD14_clean": summarize_array(cd56_hi30["CD14_clean"]),
                "frac_CD16_gt10": float((cd56_hi30["CD16_clean"] > 10).mean()) if len(cd56_hi30) else np.nan,
            },
            "top30_clean_CD56_summary": {
                "min_CD56": float(top30["MID_clean"].min()),
                "max_CD56": float(top30["MID_clean"].max()),
                "diam_um": summarize_array(top30["diam_um"]),
                "CD16_clean": summarize_array(top30["CD16_clean"]),
                "CD14_clean": summarize_array(top30["CD14_clean"]),
                "frac_CD16_gt10": float((top30["CD16_clean"] > 10).mean()),
                "frac_CD14_lt15": float((top30["CD14_clean"] < 15).mean()),
            },
            "ref_triple_neg_diam_um": summarize_array(cd56_neg["diam_um"]),
        }

    # 3b. R2 FcεRIα
    r2 = tr_full[tr_full["run_code"] == "R2"]
    r2_clean = r2[r2["MID_crop_clean"]]
    fceri_gt15 = r2[r2["MID_clean"] > 15.0]
    fceri_gt25 = r2[r2["MID_clean"] > 25.0]
    fceri_gt40 = r2[r2["MID_clean"] > 40.0]
    r2_mono = r2[r2["CD14_clean"] > 30.0]
    r2_non_mono_hi = r2[(r2["MID_clean"] > 15.0) & (r2["CD14_clean"] < 15.0)]
    rare_subtypes["R2_FceRIa"] = {
        "n_gt10": int((r2["MID_clean"] > 10).sum()),
        "n_gt15": int(len(fceri_gt15)),
        "n_gt25": int(len(fceri_gt25)),
        "n_gt40": int(len(fceri_gt40)),
        "n_clean_gt15": int((r2_clean["MID_clean"] > 15).sum()),
        "n_clean_gt25": int((r2_clean["MID_clean"] > 25).sum()),
        "n_clean_gt40": int((r2_clean["MID_clean"] > 40).sum()),
        "top20_clean_cells": [
            {
                "cell_id": str(row["cell_id"]),
                "FceRIa_clean": round(float(row["MID_clean"]), 2),
                "CD14_clean": round(float(row["CD14_clean"]), 2),
                "CD16_clean": round(float(row["CD16_clean"]), 2),
                "diam_um": round(float(row["diam_um"]), 2),
                "granularity": round(float(row["granularity"]), 2),
                "crop_clean_14_16_mid": [bool(row["CD14_crop_clean"]), bool(row["CD16_crop_clean"]), bool(row["MID_crop_clean"])],
            }
            for _, row in r2_clean.nlargest(20, "MID_clean").iterrows()
        ],
        "monocytes_CD14_gt30_FceRIa": summarize_array(r2_mono["MID_clean"]),
        "non_mono_FceRIa_gt15": {
            "n": int(len(r2_non_mono_hi)),
            "cells": [
                {
                    "cell_id": str(row["cell_id"]),
                    "FceRIa_clean": round(float(row["MID_clean"]), 2),
                    "CD14_clean": round(float(row["CD14_clean"]), 2),
                    "CD16_clean": round(float(row["CD16_clean"]), 2),
                    "diam_um": round(float(row["diam_um"]), 2),
                    "granularity": round(float(row["granularity"]), 2),
                    "mid_crop_clean": bool(row["MID_crop_clean"]),
                }
                for _, row in r2_non_mono_hi.sort_values("MID_clean", ascending=False).head(25).iterrows()
            ],
        },
    }

    # 3c. R3 CCR3
    r3 = tr_full[tr_full["run_code"] == "R3"]
    r3_clean = r3[r3["MID_crop_clean"]]
    ccr3_gt20 = r3[r3["MID_clean"] > 20.0]
    ccr3_gt40 = r3[r3["MID_clean"] > 40.0]
    rare_subtypes["R3_CCR3"] = {
        "n_gt15": int((r3["MID_clean"] > 15).sum()),
        "n_gt20": int(len(ccr3_gt20)),
        "n_gt30": int((r3["MID_clean"] > 30).sum()),
        "n_gt40": int(len(ccr3_gt40)),
        "n_gt60": int((r3["MID_clean"] > 60).sum()),
        "n_clean_gt20": int((r3_clean["MID_clean"] > 20).sum()),
        "n_clean_gt40": int((r3_clean["MID_clean"] > 40).sum()),
        "gt30_profile": {
            "n": int((r3["MID_clean"] > 30).sum()),
            "diam_um": summarize_array(r3[r3["MID_clean"] > 30]["diam_um"]),
            "CD14_clean": summarize_array(r3[r3["MID_clean"] > 30]["CD14_clean"]),
            "CD16_clean": summarize_array(r3[r3["MID_clean"] > 30]["CD16_clean"]),
            "granularity": summarize_array(r3[r3["MID_clean"] > 30]["granularity"]),
            "dark_frac": summarize_array(r3[r3["MID_clean"] > 30]["dark_frac"]),
            "od_mean": summarize_array(r3[r3["MID_clean"] > 30]["od_mean"]),
        },
        "mid_15_to_30_profile": {
            "n": int(((r3["MID_clean"] > 15) & (r3["MID_clean"] <= 30)).sum()),
            "diam_um": summarize_array(r3[(r3["MID_clean"] > 15) & (r3["MID_clean"] <= 30)]["diam_um"]),
            "CD14_clean": summarize_array(r3[(r3["MID_clean"] > 15) & (r3["MID_clean"] <= 30)]["CD14_clean"]),
            "CD16_clean": summarize_array(r3[(r3["MID_clean"] > 15) & (r3["MID_clean"] <= 30)]["CD16_clean"]),
            "granularity": summarize_array(r3[(r3["MID_clean"] > 15) & (r3["MID_clean"] <= 30)]["granularity"]),
        },
    }

    # Crosstalk regressions & residual rare-subtype analysis per run
    tr_full["MID_resid"] = np.nan
    crosstalk_summary = {}
    for run in ["R1", "R2", "R3", "R4"]:
        rmask = tr_full["run_code"] == run
        sub = tr_full[rmask]
        X = sub[["ch0_clean", "ch2_clean"]].to_numpy()
        y = sub["ch1_clean"].to_numpy()
        hub = HuberRegressor().fit(X, y)
        resid = y - hub.predict(X)
        tr_full.loc[rmask, "MID_resid"] = resid
        m0, m1, m2 = str(sub["ch0_marker"].iloc[0]), str(sub["ch1_marker"].iloc[0]), str(sub["ch2_marker"].iloc[0])
        corr_mat = sub[["ch0_clean", "ch1_clean", "ch2_clean"]].corr().round(4).to_dict()
        mr10 = sub[resid > 10.0]
        mr20 = sub[resid > 20.0]
        crosstalk_summary[f"{run}_{m1}"] = {
            "channels": [m0, m1, m2],
            "corr_ch0_ch1_ch2": corr_mat,
            "huber_formula": f"{m1} ~ {hub.coef_[0]:.4f}*{m0} + {hub.coef_[1]:.4f}*{m2} + {hub.intercept_:.2f}",
            "coef_ch0": float(hub.coef_[0]),
            "coef_ch2": float(hub.coef_[1]),
            "intercept": float(hub.intercept_),
            "resid_std": float(np.std(resid)),
            "resid_quantiles": quantile_dict(resid, [50, 75, 90, 95, 98, 99, 99.5, 100]),
            "n_resid_gt_8": int((resid > 8.0).sum()),
            "n_resid_gt_12": int((resid > 12.0).sum()),
            "n_resid_gt_20": int((resid > 20.0).sum()),
            "n_resid_gt_30": int((resid > 30.0).sum()),
            "resid_gt_10_profile": {
                "n": int(len(mr10)),
                "diam_um_med": float(mr10["diam_um"].median()) if len(mr10) else np.nan,
                "CD14_med": float(mr10["CD14_clean"].median()) if len(mr10) else np.nan,
                "CD16_med": float(mr10["CD16_clean"].median()) if len(mr10) else np.nan,
                "granularity_med": float(mr10["granularity"].median()) if len(mr10) else np.nan,
            },
            "resid_gt_20_profile": {
                "n": int(len(mr20)),
                "diam_um_med": float(mr20["diam_um"].median()) if len(mr20) else np.nan,
                "CD14_med": float(mr20["CD14_clean"].median()) if len(mr20) else np.nan,
                "CD16_med": float(mr20["CD16_clean"].median()) if len(mr20) else np.nan,
                "granularity_med": float(mr20["granularity"].median()) if len(mr20) else np.nan,
            },
        }

    # R4 CD16-dim dark granular population check
    r4_sub = tr_full[tr_full["run_code"] == "R4"]
    r4_c1 = r4_sub[(r4_sub["CD16_clean"] < 15.0) & (r4_sub["CD14_clean"] < 15.0) & (r4_sub["od_mean"] > 0.5) & (r4_sub["granularity"] > 16.0)]
    crosstalk_summary["R4_dark_granular_CD16dim"] = {
        "n": int(len(r4_c1)),
        "CD16_med": float(r4_c1["CD16_clean"].median()),
        "CD16_p10_p90": [float(np.percentile(r4_c1["CD16_clean"], 10)), float(np.percentile(r4_c1["CD16_clean"], 90))],
        "CD14_med": float(r4_c1["CD14_clean"].median()),
        "diam_um_med": float(r4_c1["diam_um"].median()),
        "granularity_med": float(r4_c1["granularity"].median()),
        "od_mean_med": float(r4_c1["od_mean"].median()),
    }

    findings["section3_tails_and_rare_subtypes"] = {
        "per_run_channel_quantiles": tails_summary,
        "rare_subtypes": rare_subtypes,
        "crosstalk_and_residuals": crosstalk_summary,
    }

    # --- SECTION 4: Instrument A vs B Domain Shift (Controlled Pure Neutrophils) ---
    # Note: Use far_p99_rel < 25 (avoiding r4_6_asym, which triggers on bright cells' own PSF halo)
    cd16_far = np.where(tr_full["ch0_marker"] == "CD16", tr_full["ch0_far_p99_rel"], tr_full["ch2_far_p99_rel"])
    cd14_far = np.where(tr_full["ch0_marker"] == "CD14", tr_full["ch0_far_p99_rel"], tr_full["ch2_far_p99_rel"])
    neut_gate_mask = (
        (tr_full["CD16_clean"] > 35.0)
        & (tr_full["CD14_clean"] < 25.0)
        & (cd16_far < 25.0)
        & (cd14_far < 25.0)
        & (tr_full["n_valid_frames"] >= 5)
        & (tr_full["n_border"] == 0)
    )
    neut = tr_full[neut_gate_mask].copy()

    # Also test an even stricter gate (CD16 > 45, CD14 < 10) for sensitivity check
    neut_strict = neut[(neut["CD16_clean"] > 45.0) & (neut["CD14_clean"] < 10.0)]

    metrics_inst = [
        "area_px", "diam_um", "bg", "bg_std",
        "od_mean", "od_med", "od_p90",
        "bg_minus_p10", "p90_minus_bg", "mean_rel", "std_in",
        "granularity", "hp_std", "dark_frac", "bright_frac",
        "eccentricity", "solidity", "circularity",
        "in_edge_rel", "out_edge_rel", "in_edge_grad", "out_edge_grad", "inner_core_grad",
        "center_vs_rim",
    ]

    inst_a = neut[neut["instrument"] == "A"]
    inst_b = neut[neut["instrument"] == "B"]
    inst_comp = {}
    for col in metrics_inst:
        va = inst_a[col].dropna().to_numpy()
        vb = inst_b[col].dropna().to_numpy()
        ks_stat, ks_p = ks_2samp(va, vb) if len(va) > 0 and len(vb) > 0 else (np.nan, np.nan)
        pooled_sd = np.sqrt(0.5 * (np.var(va) + np.var(vb))) if len(va) > 1 and len(vb) > 1 else np.nan
        cohens_d = (np.mean(va) - np.mean(vb)) / pooled_sd if pooled_sd and pooled_sd > 0 else np.nan
        inst_comp[col] = {
            "Inst_A": summarize_array(va),
            "Inst_B": summarize_array(vb),
            "diff_A_minus_B_mean": float(np.mean(va) - np.mean(vb)),
            "diff_A_minus_B_median": float(np.median(va) - np.median(vb)),
            "cohens_d_A_minus_B": float(cohens_d),
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
        }

    per_run_neut = {}
    for r in ["R1", "R2", "R3", "R4"]:
        nr = neut[neut["run_code"] == r]
        per_run_neut[r] = {
            "instrument": str(runs[r]["instrument"]),
            "month": str(runs[r]["acquisition_month"]),
            "n": int(len(nr)),
            **{col: float(nr[col].median()) for col in ["diam_um", "area_px", "bg", "od_mean", "bg_minus_p10", "granularity", "eccentricity", "solidity", "in_edge_rel", "out_edge_rel"]},
        }

    # Also summarize all train + test runs overall (for domain shift check across R1..R8)
    all_runs_bf = {}
    for r in sorted(all_bf_df["run_code"].unique()):
        gr = all_bf_df[all_bf_df["run_code"] == r]
        all_runs_bf[r] = {
            "split": str(gr["split"].iloc[0]),
            "instrument": str(gr["instrument"].iloc[0]),
            "n": int(len(gr)),
            **{f"{col}_med": float(gr[col].median()) for col in ["diam_um", "bg", "od_mean", "bg_minus_p10", "granularity", "eccentricity", "solidity", "in_edge_rel", "out_edge_rel"]},
        }

    findings["section4_instrument_domain_shift"] = {
        "neutrophil_gate": "CD16_clean > 35 & CD14_clean < 25 & far_p99_rel < 25 & n_valid>=5 & n_border==0",
        "n_neut_A": int(len(inst_a)),
        "n_neut_B": int(len(inst_b)),
        "n_neut_strict_A": int((neut_strict["instrument"] == "A").sum()),
        "n_neut_strict_B": int((neut_strict["instrument"] == "B").sum()),
        "strict_diam_A_med": float(neut_strict[neut_strict["instrument"] == "A"]["diam_um"].median()),
        "strict_diam_B_med": float(neut_strict[neut_strict["instrument"] == "B"]["diam_um"].median()),
        "strict_od_A_med": float(neut_strict[neut_strict["instrument"] == "A"]["od_mean"].median()),
        "strict_od_B_med": float(neut_strict[neut_strict["instrument"] == "B"]["od_mean"].median()),
        "InstA_vs_InstB_neutrophils": inst_comp,
        "per_run_neutrophil_medians": per_run_neut,
        "all_runs_overall_bf_medians": all_runs_bf,
    }

    # --- SECTION 5: 6-Frame Trajectory Quality & Triple-Negative Separation ---
    traj_summary = {}
    for sp in ["train", "test"]:
        sf = all_fr_df[all_fr_df["split"] == sp]
        sc = all_bf_df[all_bf_df["split"] == sp]
        traj_summary[sp] = {
            "total_frames": int(len(sf)),
            "frames_area_eq_0": int((sf["area_px"] == 0).sum()),
            "frames_area_lt_20": int((sf["area_px"] < 20).sum()),
            "frames_area_lt_50": int((sf["area_px"] < 50).sum()),
            "frames_touches_border": int(sf["touches_border"].sum()),
            "cells_with_any_lt20": int((sc["n_lt20"] > 0).sum()),
            "cells_with_all_invalid": int((sc["n_valid_frames"] == 0).sum()),
            "cells_with_any_border": int((sc["n_border"] > 0).sum()),
            "cells_per_valid_count": {str(k): int(v) for k, v in sc["n_valid_frames"].value_counts().sort_index().items()},
            "area_max_min_ratio_quantiles": quantile_dict(sc["area_max_min_ratio"], [5, 25, 50, 75, 90, 95, 98, 99, 100]),
            "cells_area_ratio_gt1_5": int((sc["area_max_min_ratio"] > 1.5).sum()),
            "cells_area_ratio_gt2_0": int((sc["area_max_min_ratio"] > 2.0).sum()),
            "per_run_dt_frame": {
                r: {
                    "dt_mean_median": float(sc[sc["run_code"] == r]["dt_frame_mean"].median()),
                    "dt_min": int(sc[sc["run_code"] == r]["dt_frame_min"].min()),
                    "dt_max": int(sc[sc["run_code"] == r]["dt_frame_max"].max()),
                    "dt_p10_mean": float(np.percentile(sc[sc["run_code"] == r]["dt_frame_mean"], 10)),
                    "dt_p90_mean": float(np.percentile(sc[sc["run_code"] == r]["dt_frame_mean"], 90)),
                    "n_border_frames": int(sf[sf["run_code"] == r]["touches_border"].sum()),
                    "n_lt20_frames": int((sf[sf["run_code"] == r]["area_px"] < 20).sum()),
                }
                for r in sorted(sc["run_code"].unique())
            },
        }

    # Triple-negative analysis in train (using crosstalk-corrected MID_resid < 10)
    tn_mask = (
        (tr_full["CD14_clean"] < 15.0)
        & (tr_full["CD16_clean"] < 15.0)
        & (tr_full["MID_resid"] < 10.0)
        & (tr_full["n_valid_frames"] >= 4)
    )
    tn = tr_full[tn_mask].copy()
    tn_clean = tn[tn["CD14_crop_clean"] & tn["CD16_crop_clean"] & tn["MID_crop_clean"]]

    tn_feats = ["diam_um", "area_px", "circularity", "solidity", "eccentricity", "area_max_min_ratio", "ecc_std", "center_vs_rim", "center_rel_bg", "rim_rel_bg", "granularity", "od_mean", "bg_minus_p10", "p90_minus_bg"]

    tn_by_run = {}
    for r in ["R1", "R2", "R3", "R4"]:
        tr_r = tn[tn["run_code"] == r]
        tn_by_run[r] = {
            "n_tn": int(len(tr_r)),
            "n_ghost_od_lt_0_03": int((tr_r["od_mean"] < 0.03).sum()),
            "n_diam_lt_7_6": int((tr_r["diam_um"] < 7.6).sum()),
            "n_tumbling_ratio_gt1_35_or_eccstd_gt0_12": int(((tr_r["area_max_min_ratio"] > 1.35) | (tr_r["ecc_std"] > 0.12)).sum()),
            "n_center_gt_rim_50": int((tr_r["center_vs_rim"] > 50.0).sum()),
            "n_dark_gran_diam_gt10_gran_gt15_od_gt0_4": int(((tr_r["diam_um"] > 10.0) & (tr_r["granularity"] > 15.0) & (tr_r["od_mean"] > 0.4)).sum()),
            "n_typical_lymph_diam_7_6_9_8_gran_6_15": int(((tr_r["diam_um"] >= 7.6) & (tr_r["diam_um"] <= 9.8) & (tr_r["granularity"] >= 6.0) & (tr_r["granularity"] <= 15.0) & (tr_r["od_mean"] >= 0.03)).sum()),
        }

    # Joint breakdown of triple-negatives by diam_um bins & phenotype
    bins = [
        ("diam_lt_7.0", tn["diam_um"] < 7.0),
        ("diam_7.0_7.8", (tn["diam_um"] >= 7.0) & (tn["diam_um"] < 7.8)),
        ("diam_7.8_9.2", (tn["diam_um"] >= 7.8) & (tn["diam_um"] < 9.2)),
        ("diam_9.2_10.5", (tn["diam_um"] >= 9.2) & (tn["diam_um"] < 10.5)),
        ("diam_ge_10.5", tn["diam_um"] >= 10.5),
    ]
    tn_bins_summary = {}
    for bname, bmask in bins:
        sub = tn[bmask]
        tn_bins_summary[bname] = {
            "n": int(len(sub)),
            "by_run": {r: int((sub["run_code"] == r).sum()) for r in ["R1", "R2", "R3", "R4"]},
            **{f: summarize_array(sub[f]) for f in ["diam_um", "circularity", "area_max_min_ratio", "ecc_std", "center_vs_rim", "granularity", "od_mean", "eccentricity"]},
        }

    # 5-cluster GMM in triple-negative space
    gmm_feats = ["diam_um", "circularity", "area_max_min_ratio", "ecc_std", "center_vs_rim", "granularity", "od_mean"]
    X_tn = StandardScaler().fit_transform(tn[gmm_feats].fillna(0.0))
    gmm = GaussianMixture(n_components=5, random_state=42, n_init=5).fit(X_tn)
    tn["gmm_cluster"] = gmm.predict(X_tn)
    gmm_summary = {}
    for c in range(5):
        sub = tn[tn["gmm_cluster"] == c]
        gmm_summary[f"cluster_{c}"] = {
            "n": int(len(sub)),
            "by_run": {r: int((sub["run_code"] == r).sum()) for r in ["R1", "R2", "R3", "R4"]},
            **{f"{f}_med": float(sub[f].median()) for f in gmm_feats + ["center_rel_bg", "rim_rel_bg", "bg_minus_p10", "p90_minus_bg"]},
        }

    # Physical sub-clusters inside triple-negative
    ghost_cand = tn[tn["od_mean"] < 0.03]
    small_cand = tn[(tn["diam_um"] < 7.6) & (tn["od_mean"] >= 0.03)]
    tumble_cand = tn[tn["area_max_min_ratio"] > 1.35]
    bright_center_cand = tn[(tn["center_vs_rim"] > 50.0) & (tn["od_mean"] >= 0.03)]
    flat_lymph_cand = tn[(tn["diam_um"].between(7.6, 9.8)) & (tn["center_vs_rim"].between(-15.0, 15.0)) & (tn["od_mean"] >= 0.03) & (tn["granularity"] < 14.0)]
    r4_dark_gran_cand = tn[(tn["run_code"] == "R4") & (tn["diam_um"] > 10.0) & (tn["granularity"] > 16.0) & (tn["od_mean"] > 0.5)]

    tn_clusters = {
        "ghost_low_od_lt_0_03": {"n": int(len(ghost_cand)), **{f: summarize_array(ghost_cand[f]) for f in tn_feats}},
        "small_diam_lt_7_6": {"n": int(len(small_cand)), **{f: summarize_array(small_cand[f]) for f in tn_feats}},
        "tumbling_area_ratio_gt_1_35": {"n": int(len(tumble_cand)), **{f: summarize_array(tumble_cand[f]) for f in tn_feats}},
        "bright_center_dark_rim_gt_50": {"n": int(len(bright_center_cand)), **{f: summarize_array(bright_center_cand[f]) for f in tn_feats}},
        "flat_lymph_7_6_9_8": {"n": int(len(flat_lymph_cand)), **{f: summarize_array(flat_lymph_cand[f]) for f in tn_feats}},
        "R4_dark_granular_gran_gt16_od_gt0_5": {"n": int(len(r4_dark_gran_cand)), **{f: summarize_array(r4_dark_gran_cand[f]) for f in tn_feats}},
    }

    # Per-run prevalence across train (R1-R4) and test (R5-R8)
    run_prevalence = {}
    for r in sorted(all_bf_df["run_code"].unique()):
        sr = all_bf_df[all_bf_df["run_code"] == r]
        run_prevalence[r] = {
            "split": str(sr["split"].iloc[0]),
            "instrument": str(sr["instrument"].iloc[0]),
            "n": int(len(sr)),
            "n_od_lt_0_03": int((sr["od_mean"] < 0.03).sum()),
            "n_diam_lt_7_6": int((sr["diam_um"] < 7.6).sum()),
            "n_area_ratio_gt_1_35": int((sr["area_max_min_ratio"] > 1.35).sum()),
            "n_dark_gran_od_gt0_5_gran_gt16": int(((sr["diam_um"] > 10.0) & (sr["granularity"] > 16.0) & (sr["od_mean"] > 0.5)).sum()),
            "n_center_vs_rim_gt_50": int((sr["center_vs_rim"] > 50.0).sum()),
        }

    findings["section5_trajectory_and_triple_negative"] = {
        "trajectory_quality": traj_summary,
        "triple_negative_filter": "CD14_clean<15 & CD16_clean<15 & MID_resid<10 & n_valid>=4",
        "n_triple_neg_total": int(len(tn)),
        "n_triple_neg_clean_crops": int(len(tn_clean)),
        "triple_neg_quantiles": {f: quantile_dict(tn[f]) for f in tn_feats},
        "triple_neg_by_run": tn_by_run,
        "triple_neg_by_diam_bins": tn_bins_summary,
        "triple_neg_gmm5": gmm_summary,
        "triple_neg_clusters": tn_clusters,
        "all_runs_cluster_prevalence": run_prevalence,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=2, ensure_ascii=False)

    print(f"Done in {time.time() - t0:.1f}s. Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
