# Deep Physics EDA Findings (`Brightfield-WBC-Classifier`)

**Scope**: All 4,800 training cells (`R1`–`R4`, 1,200/run; 28,800 BF frames, 14,400 FL crops) and 3,000 test cells (`R5`–`R8`, 750/run; 18,000 BF frames) from the full experimental benchmark.  
**Analysis script**: [eda_physics.py](../src/eda_physics.py) (generates `docs/eda_physics_findings.json` when executed against raw dataset files in `data/`).

---

## Executive Summary of Major Physics Discoveries

1. **Moderate Channel-Specific BF–FL Registration Offset (`1–4 px`)**: `fl_mask` itself sits at `(+2.2..+3.1, -0.1..+2.1)` px from the 96×96 crop center `(47.5, 47.5)`. Relative to `fl_mask`, bright fluorescence cores show systematic per-channel shifts—largest on `ch2 (right)` (`dy ≈ -2.0 to -2.7`, `dx ≈ -4.2 to +0.2` px) and `ch0 (left)` (`dx ≈ +0.7 to +3.4` px). Because cells span ~65–70 px in diameter (~10.5–11.2 µm), shifting `fl_mask` to the peak changes `inside_med` by only `0–1` count, while 1-px dilation *lowers* the median by `~1` count.
2. **PSF Halo + Severe Far-Field Bright Neighbor Contamination**: On isolated bright cells (`inside_med - bg > 30`), the cell's own PSF halo decays from `15–35%` of `inside_med` in `1–3 px` down to `5–13%` in `4–6 px`, `≤ 1` count in `7–12 px`, and `0` beyond `12 px`. Meanwhile, `7–52%` of crops (up to `51.8%` in `R1_ch2_CD16` and `45.9%` in `R2_ch0_CD16`) contain bright far-field neighbors (`far_p99 > bg + 25`), inflating naive `median(~mask)` background by up to `+5 to +11` counts (`p90–p99`). Using a MAD-clipped outer annulus (`edt >= 5 px`) eliminates neighbor bias cleanly.
3. **CRITICAL DISCOVERY — Optical/Spectral Crosstalk into `ch1 (middle)`**: In **all four training runs**, `ch1 (middle)` receives substantial linear bleed-through from `ch0 (left)` and `ch2 (right)`—most dramatically in `202609` runs **`R3`** (`CCR3 ~ 0.129*CD16 + 0.416*CD14 + 1.26`, `r = 0.971` with `CD14`) and **`R4`** (`CD56 ~ 0.199*CD16 + 0.494*CD14 + 2.59`, `r = 0.942` with `CD14`)!
   - **After crosstalk subtraction (`MID_resid`)**:
     - `R1` & `R4` `CD56` high residuals (`>20`) cleanly reveal **NK cells** (`diam ≈ 8.9–9.6 µm`, `CD14 ≈ 2–4`, `CD16 ≈ 35–75`).
     - `R2 FcεRIα` has **zero** basophils among `CD14-` cells and only **1 extreme outlier** (`R2_0884`: `FcεRIα = 44`, `CD14 = 84`, `CD16 = 10`, `diam = 10.77 µm`).
     - `R3 CCR3` raw `>30` (`n = 191`) is **100% `CD14+` monocyte bleed-through** (`CD14_med = 125`), with `0` cells having `CCR3_resid > 20`!
     - **`R4` Hidden Dark-Granular `CD16_dim` Cluster (`n = 122`)**: `R4` contains a sharp subpopulation (`CD16 ∈ [6, 12]`, `CD14 ≈ 8`, `diam ≈ 11.21 µm`, `granularity ≈ 21.6`, `od_mean ≈ 0.82`) that is absent from `R4`'s `CD16 > 35` neutrophil gate and represents unstained/dim-CD16 granulocytes (likely eosinophils or dim-stained neutrophils).
4. **Instrument A vs B Domain Shift (Controlled Neutrophils)**: Holding cell type fixed (`CD16 > 35, CD14 < 25, far_p99 < 25`), **Instrument A** (`R2, R3`) vs **Instrument B** (`R1, R4`) shows systematic optical/segmentation shift: Inst A has **lower optical density** (`od_mean = 0.223` vs `0.321`, `d = -0.49`; `od_med = 0.044` vs `0.054`, `d = -0.70`), **lower granularity** (`15.82` vs `16.90`, `d = -0.66`), **lower background noise** (`bg_std = 8.45` vs `14.19`, `d = -0.81`), and **more outward mask boundary** (`in_edge_rel = -0.50` vs `-3.00`, `d = +0.74`). Meanwhile **`eccentricity`** (`0.446` vs `0.457`) and **`solidity`** (`0.9761` vs `0.9769`) are invariant.
5. **6-Frame Trajectory Quality & Triple-Negative Structure**: Trajectory quality is high (`99.98%` of train frames and `100%` of test frames have `mask >= 20 px`; only 1 train frame has `area = 0`), with `237` train and `162` test cells touching borders on `>=1` frame. Within crosstalk-corrected triple-negatives (`n = 1,766`), we identify distinct physical phenotypes: **ghost/ultra-low-OD cells** (`od < 0.03`, `n = 112` train / `86` test, `diam ≈ 8.06 µm`, `gran ≈ 3.1`), **small cells** (`diam < 7.6 µm`, `n = 46`), **tumbling cells** (`area_max/min > 1.35`, `n = 68` train / `15` test), **phase-halo / bright-center cells** (`center_vs_rim > +50`, `n = 413`), **flat lymphocytes** (`n = 440`), and **`R4` dark-granular cells** (`n = 109` in triple-neg).

---

## 1. BF–FL Spatial Registration

Measured on valid FL crops (`fl_area >= 10`; 0 invalid crops across all 14,400 FL frames, 37 border-touching FL masks). Offset `(dy, dx)` is `(fl_centroid - mask_centroid)` inside `d <= 6 px` ROI using `> 40%` core weighting (`dy_core40, dx_core40`) on clean bright crops (`fl_p90_clean > 20`, `far_p99_rel < 25`).

| Run_Ch_Marker | Region | `fl_mask` Offset vs (47.5,47.5) `(y, x)` | `n` (`p90>20`) | Core Offset `(dy, dx)` Med | Intensity-Weighted `(dy, dx)` Med | `orig` Med | `shifted` Med | `dil1` Med |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `R1_ch0_CD14` | left | `(+2.54, +0.48)` | 508 | `(-0.62, +0.70)` | `(-0.58, +0.51)` | 16.0 | 16.0 | 15.0 |
| `R1_ch1_CD56` | middle | `(+2.18, +0.61)` | 683 | `(+0.09, +0.22)` | `(-0.12, +0.25)` | 14.0 | 14.0 | 13.0 |
| `R1_ch2_CD16` | right | `(+2.94, +1.83)` | 102 | `(-2.68, -2.45)` | `(-2.34, -2.06)` | 31.0 | 31.0 | 30.5 |
| `R2_ch0_CD16` | left | `(+2.67, +0.80)` | 280 | `(+0.60, +2.46)` | `(+0.52, +1.82)` | 33.0 | 33.0 | 33.0 |
| `R2_ch1_FcεRIα` | middle | `(+2.79, +0.94)` | 1 | `(-3.84, +2.35)` | `(-3.46, +2.01)` | — | — | — |
| `R2_ch2_CD14` | right | `(+2.81, +2.05)` | 523 | `(-2.02, -4.16)` | `(-1.83, -3.76)` | 23.0 | 23.0 | 22.0 |
| `R3_ch0_CD16` | left | `(+2.75, +0.74)` | 475 | `(-0.60, +3.40)` | `(-0.53, +2.93)` | 52.0 | 52.0 | 51.0 |
| `R3_ch1_CCR3` | middle | `(+2.94, +0.53)` | 702 | `(+0.08, +1.05)` | `(+0.02, +0.89)` | 14.0 | 14.0 | 13.0 |
| `R3_ch2_CD14` | right | `(+3.11, +1.87)` | 369 | `(-2.19, -2.01)` | `(-2.06, -1.95)` | 14.0 | 15.0 | 14.0 |
| `R4_ch0_CD16` | left | `(+2.76, -0.10)` | 354 | `(-0.58, +2.41)` | `(-0.38, +1.85)` | 50.0 | 50.5 | 49.5 |
| `R4_ch1_CD56` | middle | `(+2.93, +0.29)` | 826 | `(-1.03, +1.67)` | `(-0.97, +1.46)` | 20.5 | 21.0 | 19.0 |
| `R4_ch2_CD14` | right | `(+2.88, +1.52)` | 456 | `(-2.72, +0.17)` | `(-2.54, +0.19)` | 12.0 | 12.0 | 11.0 |

**Interpretation**: There is a reproducible lateral chromatic/fiber parallax pattern: `ch0 (left)` shifts right (`dx ≈ +0.7 to +3.4` px), `ch1 (middle)` is nearly centered (`dx ≈ +0.2 to +1.7` px), and `ch2 (right)` shifts up-left (`dy ≈ -2.0 to -2.7` px, `dx ≈ -4.2 to +0.2` px). Because cells are large (~65 px wide) and interior fluorescence is flat-topped, `inside_med` is robust to this 1–4 px shift (changing by `≤ 1` count after integer re-alignment).

---

## 2. PSF Halo vs Far-Field Bright Neighbor Contamination

Radial fluorescence relative to MAD-clipped outer background `bg_clean` (`edt >= 5 px`, keeping pixels `<= med + 3 * max(1.4826 * MAD, 1.0)`):

| Run_Ch_Marker | `bg_clean` (noise std) | `bg_naive - bg_clean` `(p50 / p90 / p99)` | `far_p99 > 25` Rate | `far_p99 > 40` Rate | Iso-Bright `d0 / 1-3 / 4-6 / 7-12 / >12` (`n`) | Halo `1-3 / d0` | Neg `clean_std` vs `naive_std` |
|---|---:|---:|---:|---:|---|---:|---:|
| `R1_ch0_CD14` | 36.0 (4.56) | 0.0 / 5.0 / 8.0 | 19.1% | 1.8% | `32.0 / 8.0 / 3.0 / 1.0 / 0.0` (11) | 0.25 | 0.86 vs 0.90 |
| `R1_ch1_CD56` | 35.0 (4.55) | 0.0 / 1.0 / 1.0 | 10.1% | 2.8% | `34.0 / 6.0 / 2.0 / 1.0 / 0.0` (5) | 0.18 | 0.83 vs 0.86 |
| `R1_ch2_CD16` | 39.0 (6.31) | 0.0 / 7.0 / 11.0 | 51.8% | 36.0% | `31.0 / 11.0 / 4.0 / 1.0 / -1.0` (1) | 0.35 | 1.65 vs 1.83 |
| `R2_ch0_CD16` | 35.0 (7.14) | 2.0 / 5.0 / 9.0 | 45.9% | 15.2% | `32.0 / 6.0 / 3.0 / 0.5 / 0.0` (12) | 0.19 | 1.06 vs 1.00 |
| `R2_ch1_FcεRIα` | 33.0 (4.97) | 0.0 / 0.0 / 1.0 | 0.1% | 0.1% | `44.0 / 8.0 / 3.0 / 0.0 / -1.0` (1) | 0.18 | 2.11 vs 2.11 |
| `R2_ch2_CD14` | 33.0 (5.08) | 0.0 / 5.0 / 10.0 | 22.6% | 8.2% | `32.0 / 6.0 / 2.0 / 0.0 / 0.0` (15) | 0.19 | 1.02 vs 1.04 |
| `R3_ch0_CD16` | 33.0 (5.48) | 0.0 / 2.0 / 3.0 | 11.4% | 7.6% | `42.0 / 7.0 / 3.0 / 0.0 / -1.0` (22) | 0.17 | 1.30 vs 1.33 |
| `R3_ch1_CCR3` | 37.0 (4.62) | 0.0 / 1.0 / 2.0 | 7.1% | 1.8% | `53.0 / 8.0 / 3.0 / 1.0 / 0.0` (115) | 0.15 | 1.01 vs 1.07 |
| `R3_ch2_CD14` | 33.0 (5.19) | 0.0 / 5.0 / 10.0 | 21.1% | 8.6% | `31.0 / 6.0 / 2.0 / 1.0 / 0.0` (3) | 0.19 | 1.30 vs 1.32 |
| `R4_ch0_CD16` | 36.0 (4.79) | 1.0 / 3.0 / 6.0 | 32.4% | 6.6% | `46.5 / 15.0 / 5.0 / 1.0 / -1.0` (14) | 0.32 | 1.40 vs 1.38 |
| `R4_ch1_CD56` | 35.0 (4.62) | 1.0 / 1.0 / 3.0 | 7.3% | 1.8% | `60.5 / 14.0 / 5.0 / 1.0 / -1.0` (28) | 0.23 | 1.06 vs 1.10 |
| `R4_ch2_CD14` | 35.0 (4.52) | 0.0 / 5.0 / 9.0 | 18.1% | 6.2% | `32.0 / 4.0 / 1.5 / 0.0 / 0.0` (9) | 0.12 | 1.53 vs 1.55 |

**Key Takeaways**:
- **PSF Halo**: `1–3 px` carries `12–35%` of `d0`; `4–6 px` carries `5–13%`; by `7–12 px` it drops to `≤ 1` count (`~1–3%`). Therefore a `5–8 px` ring alone can still sit in the tail of the cell's own halo (especially on `R4_ch0_CD16` where `4–6 px` is `+5` counts and `bg_5_8_med - bg_clean` reaches `+2..+5` on bright cells), whereas **MAD-clipped `edt >= 5 px`** removes both the inner halo and far-field bright neighbors.
- **Far-field contamination**: On high-density/bright channels (`R1_ch2_CD16`, `R2_ch0_CD16`, `R4_ch0_CD16`, `CD14` channels), `bg_naive = median(~mask)` overestimates background by `+5 to +11` counts in the upper `10%` of crops because bright neighboring cells + halos fill a large fraction of the `96×96` field.

---

## 3. Extreme-Tail & Rare Subtype Discovery per Run × Channel

### 3a. Clean Inside-Mask Fluorescence Quantiles (`fl_med_clean = inside_med - bg_clean`, all 1,200 cells/run)

| Run_Ch_Marker | p5 | p10 | p25 | p50 | p75 | p85 | p90 | p95 | p97 | p98 | p99 | p99.5 | p99.8 | p100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1_ch0_CD14` | 1.0 | 1.0 | 1.0 | 10.0 | 20.0 | 83.0 | 104.0 | 119.0 | 127.0 | 135.0 | 142.0 | 147.0 | 159.0 | 169.0 |
| `R1_ch1_CD56` | 1.0 | 1.0 | 2.0 | 12.0 | 15.0 | 17.0 | 18.0 | 21.0 | 22.0 | 25.0 | 27.0 | 30.0 | 33.6 | 46.0 |
| `R1_ch2_CD16` | 1.0 | 1.0 | 3.0 | 12.0 | 127.0 | 134.1 | 140.0 | 147.0 | 152.0 | 154.0 | 161.0 | 165.0 | 169.2 | 171.0 |
| `R2_ch0_CD16` | 0.0 | 1.0 | 1.0 | 32.0 | 87.0 | 92.0 | 95.0 | 100.0 | 103.0 | 104.0 | 107.0 | 109.0 | 112.0 | 117.0 |
| `R2_ch1_FcεRIα` | 0.0 | 0.0 | 0.0 | 2.0 | 5.0 | 5.0 | 5.0 | 5.0 | 6.0 | 6.0 | 6.0 | 6.0 | 6.6 | 44.0 |
| `R2_ch2_CD14` | 1.0 | 1.0 | 2.0 | 18.0 | 30.0 | 79.0 | 98.1 | 115.0 | 127.0 | 135.0 | 142.0 | 157.0 | 166.4 | 184.0 |
| `R3_ch0_CD16` | 0.0 | 0.0 | 1.0 | 4.0 | 51.0 | 56.0 | 59.0 | 64.0 | 67.0 | 69.0 | 72.0 | 76.0 | 76.6 | 78.0 |
| `R3_ch1_CCR3` | 1.0 | 1.0 | 2.0 | 11.0 | 15.0 | 37.0 | 50.0 | 60.0 | 63.0 | 66.0 | 74.0 | 80.0 | 85.6 | 92.0 |
| `R3_ch2_CD14` | 0.0 | 1.0 | 1.0 | 7.0 | 20.0 | 94.6 | 119.0 | 134.0 | 142.0 | 148.0 | 164.0 | 172.0 | 186.0 | 189.0 |
| `R4_ch0_CD16` | 1.0 | 1.0 | 3.0 | 10.5 | 59.0 | 64.0 | 67.0 | 72.0 | 74.0 | 76.0 | 79.0 | 81.0 | 84.2 | 95.0 |
| `R4_ch1_CD56` | 1.0 | 2.0 | 5.0 | 17.0 | 25.0 | 57.0 | 68.0 | 76.0 | 82.0 | 84.0 | 87.0 | 95.5 | 98.6 | 111.0 |
| `R4_ch2_CD14` | 1.0 | 1.0 | 2.0 | 8.0 | 16.2 | 112.1 | 131.0 | 146.0 | 154.0 | 160.0 | 170.0 | 176.0 | 186.0 | 194.0 |

### 3b. Strong-Positive Counts & Crosstalk Correction (`ch1 ~ a*ch0 + b*ch2 + c`)

Raw counts above threshold (`all` / `clean_crops`):
- **`CD14 > 40`**: `R1 = 190`, `R2 = 197` (`>50: 191`), `R3 = 191`, `R4 = 191`. Every run has almost exactly ~190–191 strong monocytes (~16%).
- **`CD16 > 30`**: `R1 = 556`, `R2 = 629`, `R3 = 545`, `R4 = 551`. (Note: in `R2`, `166/197` monocytes also have `CD16 ∈ [20, 45]`!)
- **Crucial Crosstalk Discovery on `ch1 (middle)`**:

| Run (`ch1`) | Huber Crosstalk Fit | `corr(ch0, ch1)` | `corr(ch2, ch1)` | `resid std` | `resid >8 / >12 / >20 / >30` | True Residual Subtype Signature |
|---|---|---:|---:|---:|---:|---|
| `R1 (CD56)` | `0.1394*CD14 + 0.0839*CD16 + 0.95` | 0.589 | 0.556 | 2.91 | `14 / 6 / 3 / 2` | `resid > 20` (`n=3`): `diam_med = 8.91 µm`, `CD14 = 4`, `CD16 = 75` (**NK cells!**). Raw `CD56 > 20` (`n=61`) was 79% monocyte crosstalk (`CD14_med = 127`). |
| `R2 (FcεRIα)` | `0.0506*CD16 + 0.0068*CD14 - 0.01` | 0.800 | 0.245 | 1.45 | `1 / 1 / 1 / 1` | Only **1** high-tail cell (`R2_0884`: `FcεRIα = 44`, `p90 = 62`, `CD14 = 84`, `CD16 = 10`, `diam = 10.77 µm`, `far_p99 = 14`). Zero `CD14-` basophils; monocytes sit at `FcεRIα = 1–6` (`med = 2`, `p95 = 6`). |
| `R3 (CCR3)` | `0.1286*CD16 + 0.4158*CD14 + 1.26` | -0.071 | **0.971** | 3.26 | `21 / 7 / 0 / 0` | All `191` cells with raw `CCR3 > 30` are **100% `CD14+` monocytes** (`CD14_med = 125`, `p5 = 94.3`, `CD16_med = 2`). Zero cells have `CCR3_resid > 20`; `resid > 12` (`n=7`) are small/low-gran cells (`diam_med = 8.63 µm`, `gran = 3.2`). |
| `R4 (CD56)` | `0.1988*CD16 + 0.4941*CD14 + 2.59` | -0.082 | **0.942** | 6.05 | `71 / 26 / 14 / 9` | `resid > 20` (`n=14`): `diam_med = 9.59 µm`, `CD14_med = 2`, `CD16_med = 35` (**NK cells!**). `resid ∈ (10, 20]` also includes `CD14- CD16~10` cells (`gran = 13.4`). |

- **Hidden `R4` Dark-Granular `CD16_dim` Population (`n = 122`)**: In `R4`, `CD16` has a sharp secondary peak in `[5, 15)` (`150` cells total vs `1` in `R3`), of which `122` cells have `CD16 ∈ [6, 12]`, `CD14 ≈ 8.0`, `diam_um = 11.21 µm`, `granularity = 21.57`, and `od_mean = 0.820`—much darker and more granular than `R4` neutrophils (`granularity = 17.30`, `od_mean = 0.297`). This is a distinct granulocyte/eosinophil-like population missing a `CCR3` channel in `R4`.

---

## 4. Instrument A vs B Domain Shift (Controlled Pure Neutrophils)

Controlled gate: `CD16_clean > 35 & CD14_clean < 25 & far_p99_rel < 25 & n_valid >= 5 & n_border == 0` (`Inst A`: `n = 389` [`R2=22, R3=367`]; `Inst B`: `n = 174` [`R1=31, R4=143`]).

| Feature | Inst A Med (IQR) | Inst B Med (IQR) | Cohen's `d` (A−B) | KS Stat | Physics Interpretation |
|---|---:|---:|---:|---:|---|
| `area_px` | 3741.0 (352.5) | 3352.5 (355.0) | +1.034 | 0.489 | Driven largely by `R3` (`11.22 µm`); `R2=10.86`, `R1=10.70`, `R4=10.57` |
| `diam_um` | 11.215 (0.531) | 10.617 (0.560) | +1.052 | 0.489 | `R3/R5/R8` (Inst A) tend larger (`10.89–11.40`) than Inst B (`10.10–10.79`) |
| `bg` | 154.5 (7.5) | 153.5 (5.5) | +0.802 | 0.298 | Run-dependent (`R1=132.5`, `R6=125.0`, `R8=135.5` vs `148–156`) |
| `bg_std` | 8.45 (5.75) | 14.19 (6.19) | **-0.806** | 0.450 | Inst B has ~1.7× higher background spatial/shot noise |
| `od_mean` | 0.2230 (0.094) | 0.3211 (0.180) | **-0.487** | 0.373 | Inst A has systematically lower optical density / contrast |
| `od_med` | 0.0439 (0.018) | 0.0539 (0.026) | **-0.703** | 0.359 | Consistent across both Inst A runs (`R2=0.285`, `R3=0.221`) |
| `bg_minus_p10` | 87.5 (15.0) | 98.0 (23.9) | -0.240 | 0.290 | Inst B dark structures reach deeper below `bg` |
| `granularity` | 15.82 (1.64) | 16.90 (2.26) | **-0.663** | 0.373 | Inst A is optically softer (`15.7–15.8` vs `16.1–17.3`) |
| `inner_core_grad` | 199.2 (18.0) | 212.0 (23.7) | **-0.671** | 0.363 | Higher internal sharpness on Inst B |
| `in_edge_rel` | -0.50 (3.00) | -3.00 (3.19) | **+0.737** | 0.462 | Inst A `bf_mask` boundary sits closer to `bg` (~1 px wider contour) |
| `out_edge_rel` | 0.00 (2.00) | -1.50 (2.00) | **+0.682** | 0.438 | Inst B outer edge retains slight negative diffraction fringe |
| `eccentricity` | 0.4456 (0.040) | 0.4574 (0.071) | -0.175 | 0.213 | **Invariant** shape descriptor |
| `solidity` | 0.9761 (0.002) | 0.9769 (0.002) | -0.128 | 0.218 | **Invariant** shape descriptor |
| `circularity` | 0.8226 (0.017) | 0.8318 (0.019) | -0.379 | 0.311 | Minor boundary-smoothness shift |

**Crucial Modeling Implication**: Raw `od_mean`, `granularity`, `bg_std`, and `bg_minus_p10` shift substantially between Instrument A (`R2, R3, R5, R8`) and Instrument B (`R1, R4, R6, R7`), whereas `eccentricity` and `solidity` are invariant. Furthermore, using an uncalibrated `od_mean > 0.50` threshold hits `80–290` cells/run on Inst B (`R1, R4, R6`) vs `0–22` cells/run on Inst A (`R2, R3, R5, R8`). Per-run or instrument-aware normalization (e.g., quantile/z-score normalization of contrast & granularity within each run or relative to run-level landmarks) will be critical for cross-instrument generalization.

---

## 5. 6-Frame Trajectory Quality & Triple-Negative Separation

### 5a. Trajectory Quality (`train` 28,800 frames / `test` 18,000 frames)
- **Bad frames (`mask.sum() < 20`)**: Only **1 frame** in `train` (`area = 0`, 1 cell with 5 valid frames, 4,799 with 6 valid frames) and **0 frames** in `test` (all 3,000 cells have 6 valid frames).
- **Border touching**: `515` frames (`237` cells) in `train` (highest in `R2`: `284`, `R4`: `146`) and `543` frames (`162` cells) in `test` (highest in `R8`: `364`, `R6`: `139`).
- **Frame-to-frame area jumps (`area_max / area_min`)**: `train` quantiles `[p50=1.065, p90=1.159, p95=1.236, p98=1.425, p99=1.600, max=2.517]` (`76` cells `>1.5`, `4` cells `>2.0`); `test` quantiles `[p50=1.069, p90=1.157, p95=1.191, p98=1.243, p99=1.298, max=1.879]` (`8` cells `>1.5`).
- **`bf_frame` velocity (`dt`)**: Uniform `~4.0–4.8` frames/step across all runs (`dt_min = 3`, `dt_max = 7` except `R2` `max = 10`).

### 5b. Triple-Negative Substructure (`CD14 < 15, CD16 < 15, MID_resid < 10`, `n = 1,766`)

Joint analysis reveals **5 distinct physical phenotypes** inside triple-negatives (plus cross-run test prevalence):

| Sub-cluster / Phenotype | `n` (Train) | `diam_um` Med | `od_mean` Med | `granularity` Med | `center_vs_rim` Med | `area_ratio` Med | `ecc_std` Med | Biological / Optical Identity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Ghost / Ultra-low OD** (`od < 0.03`) | 112 | 8.06 | 0.001 | 3.10 | +3.5 | 1.062 | 0.031 | Faint/lysed RBC ghosts (`I_core ≈ bg`, `edge ≈ -5.8`); `n=86` in test (`R5=41, R6=14, R7=12, R8=19`). |
| **Small Cells** (`diam < 7.6`, `od >= 0.03`) | 46 | 7.22 | 0.167 | 10.98 | +20.5 | 1.079 | 0.058 | Small micro-RBCs / small resting lymphocytes (`R1` enriched: `35/46`). |
| **Tumbling Discs** (`area_ratio > 1.35`) | 68 | 9.89 | 0.478 | 9.05 | -35.4 | 1.437 | 0.098 | Tumbling biconcave discs / deformed cells (`area` shifts smoothly across 6 frames, e.g., `4236→2348` or `1508→2151`). |
| **Bright-Center / Dark-Rim** (`c_vs_rim > 50`) | 413 | 9.28 | 0.170 | 8.29 | +102.0 | 1.076 | 0.050 | Phase-bright center (`+37..+62`) + dark rim (`-36..-47`), concentrated in Inst A (`R2=155, R3=171` vs `R1=68, R4=19`; test `R5=72, R6=100, R7=153, R8=212`)—focus-dependent optical signature on smooth round lymphocytes/RBCs. |
| **Flat Lymphocytes** (`diam 7.6–9.8`, `|c_vs_rim|<=15`) | 440 | 9.01 | 0.080 | 11.25 | -2.5 | 1.080 | 0.057 | Smooth, optically flat round lymphocytes (`circularity ≈ 0.87`). |
| **`R4` Dark-Granular** (`gran > 16, od > 0.5`) | 109 | 11.22 | 0.822 | 21.36 | -48.5 | 1.078 | 0.032 | Hidden `R4` granulocyte cluster (`CD16 ≈ 9`, `CD14 ≈ 8`)—must NOT be mislabeled as lymphocyte! |

**Critical Labeling Warning**: Because `R4` contains `122` dark-granular `CD16_dim` cells (`diam = 11.2 µm, gran = 21.6, od = 0.82`) that fall below `CD16 < 15`, naive fluorescence-only gating (`CD14 < 15 & CD16 < 15`) would wrongly label ~122 granulocytes in `R4` as `lymphocyte`! Similarly, `od < 0.03` ghost cells (`n = 126` total in train, `86` in test) have RBC-like diameter (`8.06 µm`) and near-zero optical density (`od = 0.001`) and must be carefully checked before assigning `rbc` vs `lymphocyte` (remembering that predicting `rbc` on any true WBC counts as an error!).
