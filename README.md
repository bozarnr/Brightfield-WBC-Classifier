# Brightfield-WBC-Classifier

**Label-free brightfield blood-cell computer vision on CPU** — zero external pretrained weights, zero external image datasets, **8.71s** 5-model CPU ensemble training, **LORO Macro-F1 = 0.9565**, and **cross-instrument LIO Macro-F1 = 0.9499**.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![CPU-Only](https://img.shields.io/badge/Compute-CPU%20Only-green.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Key Capabilities & Benchmark Highlights

| Metric / Property | Result | Notes |
|---|---|---|
| **Compute Budget** | **CPU-only**, `8.71s` (5-model fit) | Full ablation pipeline `87.87s` on `4,800` train + `3,000` test cells; zero GPU / zero pretrained weights |
| **LORO 4-Fold WBC Macro-F1** | **0.9565** (`Z_in_anchor`: **0.9584**) | Monocyte F1 = **0.9189**, Granulocyte F1 = **0.9880**, Lymphocyte F1 = **0.9627** |
| **Cross-Instrument LIO (A ↔ B)** | **0.9499** (raw82: `0.9295`) | `A→B` improved `0.9160 → 0.9296`; `B→A` = `0.9681` |
| **RBC Decoy Safety (`tau_rbc=0.90`)** | **1** `WBC→RBC` OOF error | Preserves **94.6%** physical RBC ghost recall |
| **Taxonomy Mapping** | **5 biological sub-classes → 4 targets** | `neutrophil` & `granulocyte_dim` → `granulocyte`; `lymphocyte`, `monocyte`, `rbc` via [class_map.json](class_map.json) |

---

## Architecture Overview

```text
  Training FL + BF (4 runs: R1–R4, Inst A/B)              Label-Free 6-Frame BF Inference (R5–R8)
  ┌─────────────────────────────────────────┐             ┌───────────────────────────────────────┐
  │ 1. MAD-Clipped Annulus (edt >= 5 px)    │             │ 1. 82 Biophysical Features (no bg)    │
  │    Removes far-field bright neighbors   │             │    Beer-Lambert OD, 1px-eroded grads, │
  │ 2. Per-Run Huber Crosstalk Regression   │             │    nuclear solidity/lobes, RIU2 LBP,  │
  │    ch1 ~ CD14 + CD16 (exposes CCR3 trap)│             │    Vincent granulometry, radial FFT,  │
  │ 3. 3-Mode Arcsinh GMM + Joint FL/BF EM  │             │    6-frame tumbling angular velocity  │
  │    Rescues R4 CD16_dim & RBC ghosts     │             │ 2. Dual-Anchor Domain Alignment (78D) │
  └────────────────────┬────────────────────┘             │    q20/q85 damped texture + q75 diam  │
                       │                                  └──────────────────┬────────────────────┘
                       └──────────────────────────┬──────────────────────────┘
                                                  ▼
                      ┌───────────────────────────────────────────────────────┐
                      │ 5-Model CPU Convex Simplex Ensemble (Nested LORO)     │
                      │ LGBM (0.271) · HGB (0.303) · MLP (0.228)              │
                      │ ExtraTrees (0.144) · LogisticRegression (0.054)       │
                      │ + 1-Param Temp Scaling (T=1.0722) + tau_rbc=0.90      │
                      └───────────────────────────────────────────────────────┘
```

### 1. Physics-First Weak Supervision (`src/labeling_engine.py`)
- **5 Biological Sub-Classes → 4 Macro Targets ([class_map.json](class_map.json)):** Separates `neutrophil` (`n=2,176`, CD16-bright) and `granulocyte_dim` (`n=165`, `141` in `R4` where `CCR3` is unmeasured, high granularity `20.54` & `OD=0.644`) before mapping both to `granulocyte`, alongside `lymphocyte` (`n=1,567`, including 17 crosstalk-rescued `CD56+` NK cells), `monocyte` (`n=763`, CD14-bright), and `rbc` (`n=129`, ultra-smooth near-zero OD ghosts).
- **Far-Field Neighbor & Spectral Bleed-Through Removal:** Uses two-round `3σ-MAD` clipping on `edt >= 5 px` outer rings (avoiding `+5..+11` intensity bias from bright neighbors) and per-run Huber regression (`ch1 ~ CD14 + CD16`), exposing `r = 0.971` `CCR3↔CD14` bleed-through in `R3` and correcting `319` labels relative to naive gating.

### 2. Label-Free 6-Frame Feature Engineering & Dual-Anchor Alignment (`src/feature_engineering.py`, `src/modeling_and_validation.py`)
- **82 Raw Biophysical Features (Zero Background Leakage):** Strictly excludes `bg_clean` and `bg_std_clean`. Combines Beer-Lambert optical density (`OD`), 1-px eroded interior sharpness (suppressing Instrument A vs. B `~0.8–1.0 µm` contour-width bias), dark-core nuclear morphometry (`nuc_solidity`, `nuc_n_lobes`, `nuc_area_ratio`, `nuc_od_contrast` to separate kidney-bean monocytes from lobed neutrophils), vectorized rotation-invariant uniform `LBP_{8,1}^{riu2}`, Vincent morphological granulometry, radial 2D FFT spectral bands, and 6-frame tumbling dynamics (`theta_vel_mean_6f`, `area_ratio_6f`, `focus_cv_6f`).
- **78-Feature Dual-Anchor Alignment (`dual_anchor_uq_inv`):** Anchors smooth floor (`q20`) and large-cell ceiling (`q85`, damped exponent `0.88`/`0.90`) plus `q75` WBC diameter normalization, avoiding the prior-shift collapse of naive per-run median z-scoring (`pure_rz` LORO = `0.9338`) while rescuing defocused test run `R8` (`192 → 122` monocytes, matching unsupervised Saerens MLLS-EM prior `16.11%`).

### 3. Nested Convex Simplex Stacking & Test OOD Audit
- Fits **5 diverse CPU learners** (`LightGBM`, `MLP (128, 64)`, `HistGradientBoosting`, `ExtraTrees`, `LogisticRegression`) via strict nested Leave-One-Run-Out OOF simplex optimization, followed by 1-parameter Temperature Scaling (`NLL 0.1957 → 0.1947`), asymmetric `rbc` safeguard (`tau_rbc = 0.90`), Mahalanobis OOD exceedance checks, and Saerens (2002) MLLS-EM prior auditing.

---

## Quick Start (Self-Contained Synthetic Demo & Tests)

No external dataset or pretrained weights are required to run the synthetic end-to-end demo and test suite:

```bash
pip install -r requirements.txt

# 1. Run self-contained synthetic 6-frame cell tensor generation + 5-model CPU pipeline
python demo_synthetic.py

# 2. Run automated verification suite (zero external data dependency)
pytest tests/test_wbc_pipeline.py -v
```

To run the full pipeline (`labeling_engine.py` → `feature_engineering.py` → `modeling_and_validation.py` → `generate_figures.py` → `build_pdfs.py`) on a compatible local `data/` directory containing `train/cells.{npz,csv}` and `test/cells.{npz,csv}`:

```bash
python run_pipeline.py
```

---

## Repository Layout

| Path | Purpose |
|---|---|
| [demo_synthetic.py](demo_synthetic.py) | Self-contained synthetic 6-frame BF + FL cohort generator and 5-model CPU demo (`exit 0`) |
| [run_pipeline.py](run_pipeline.py) | Full end-to-end CLI orchestrator for local `data/` runs |
| [class_map.json](class_map.json) | 5 biological sub-classes mapped to 4 target classes |
| [src/labeling_engine.py](src/labeling_engine.py) | MAD-clipped annulus, Huber crosstalk regression, 3-mode arcsinh GMM, and joint EM labeling |
| [src/feature_engineering.py](src/feature_engineering.py) | 82-dim 6-frame brightfield feature extractor and adversarial domain-shift audit |
| [src/modeling_and_validation.py](src/modeling_and_validation.py) | Dual-anchor alignment (78D), LORO/LIO/temporal ablation ladder, simplex stacking, TS, and MLLS-EM |
| [src/generate_figures.py](src/generate_figures.py) | Generates 7 diagnostic figures for analysis reports |
| [src/build_pdfs.py](src/build_pdfs.py) | Builds 2-page methodology note and comprehensive PDF report |
| [tests/test_wbc_pipeline.py](tests/test_wbc_pipeline.py) | Self-contained unit & integration test suite |
| [docs/eda_physics_findings.md](docs/eda_physics_findings.md) | Empirical physics findings (PSF halo, crosstalk, Instrument A/B shift, triple-negative phenotypes) |
| [docs/methodology_note.md](docs/methodology_note.md) | Concise methodology & ablation summary note |
| [docs/survey_ifc_literature.md](docs/survey_ifc_literature.md) | Imaging flow cytometry literature & open-source feature synthesis |
| [docs/survey_weak_sup_and_shift.md](docs/survey_weak_sup_and_shift.md) | Theory notes on partial-label EM, Macro-F1 Bayes optimality, and Saerens MLLS-EM |

---

## Claim Boundary

- **Real-Cohort vs. Synthetic Verification:** The benchmark metrics reported above (`LORO Macro-F1 = 0.9565`, `LIO = 0.9499`, `8.71s` 5-model fit on `4,800` train / `3,000` test cells) were measured on the original 8-run (`R1–R8`) imaging flow cytometry dataset via `run_pipeline.py`. Raw `.npz` cell image archives, `.parquet` intermediate tables, and generated `.csv`/`.pdf` prediction bundles are intentionally excluded from this public repository.
- **Self-Contained Synthetic Demo:** [demo_synthetic.py](demo_synthetic.py) and [tests/test_wbc_pipeline.py](tests/test_wbc_pipeline.py) synthesize deterministic 96×96 6-frame brightfield + fluorescence cell tensors in memory to verify all feature-engineering, joint-EM, dual-anchor alignment, calibration, and 5-model ensemble code paths without external files. Synthetic accuracy reflects the idealized physical generator and is **not** a substitute for clinical validation on real patient blood samples.
- **Inference Modality:** Test-time classification relies exclusively on label-free brightfield morphology and segmentation masks (`bf`, `bf_mask`) without using fluorescence channels or external pretrained neural weights.
