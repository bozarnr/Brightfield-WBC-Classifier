# Literature & Open-Source Methodology Survey: Label-Free Imaging Flow Cytometry & Brightfield WBC/RBC Classification

**Scope & Target Setup:** Algorithmic and feature-engineering synthesis (CPU-only, no external image datasets or pretrained neural weights) tailored to **96×96, 6-frame brightfield trajectories** with provided segmentation masks at **0.1625 µm/px** (15.6 µm × 15.6 µm FOV) under **cross-instrument / cross-run domain shift** (Instrument A vs. Instrument B, multi-month acquisitions).

---

## 1. Key Academic Literature

| Study | Venue & DOI | Target & Modalities | Core Algorithmic Findings | Relevance to Our Setup |
| :--- | :--- | :--- | :--- | :--- |
| **Blasi et al. (2016)** | *Nature Communications* (`10.1038/ncomms10256`) | Label-free cell cycle & mitotic phase prediction (ImageStream BF + DF) | Supervised ML on five morphological families: **size/shape, granularity, intensity, radial distribution, texture** (Haralick GLCM). | Establishes that brightfield-derived morphometry + texture + radial distribution encodes intracellular state without stains. |
| **Eulenberg et al. (2017)** | *Nature Communications*, 8:463 (`10.1038/s41467-017-00623-3`) | Cell cycle & disease progression reconstruction (BF + DF) | Deep CNN + nonlinear embedding achieved a **6× error reduction** on discrete cell cycle stages vs. GBDT on handcrafted features. | Highlights raw CNN strength *within* a fixed acquisition regime, motivating caution when instrument/month shifts exist. |
| **Nassar et al. (2019)** | *Cytometry Part A* (`10.1002/cyto.a.23794`), **BBBC045** | Human WBCs across 85 donors: neutrophils, eosinophils, monocytes, T-cells, B-cells (BF + DF) | Used brightfield **gradient RMS** for focus QC; tree-based ML achieved **~97% avg. F1** on major WBC classes and **~78% avg. F1** separating unstained B- vs. T-lymphocytes. | Proves fine brightfield texture/gradient features distinguish even morphologically close lymphocyte subtypes across many donors. |
| **Lippeveld et al. (2020)** | *Cytometry Part A* (`10.1002/cyto.a.23920`) | 8 human WBC subtypes + resting/active eosinophils (stain-free BF + DF) | Head-to-head benchmark of **Random Forest & Gradient Boosting** on engineered features vs. CNNs (**ResNet, DeepFlow**): classical ML achieved **~77.8% balanced accuracy vs. ~70.3%** for DL. | Crucial justification for CPU-only tabular physics/morphology + tree ensembles when sample diversity or domain shift favors inductive bias. |
| **Doan et al. (2020a, 2020b, 2021)** | *Cytometry A* (`10.1002/cyto.a.23987`); *PNAS* (`10.1073/pnas.2001227117`); *Nat. Protoc.* (`10.1038/s41596-021-00549-7`) | Leukemia monitoring, stored RBC quality, and **Deepometry** protocol | Demonstrated label-free brightfield assessment of stored RBC morphological degradation (discocyte → echinocyte/spherocyte) and end-to-end ResNet50 IFC workflows. | Confirms intrinsic brightfield morphology captures RBC vs. WBC phenotypes and storage/shape transitions without labels. |

### Label-Free RBC Morphology, Central Pallor & Microchannel Tumbling
* **Central Pallor Physics:** Healthy biconcave discocytes exhibit a thinner central region occupying roughly one-third of the cell diameter, producing lower optical attenuation (brighter center, higher transmission) surrounded by a denser hemoglobin rim. Loss of central pallor (spherocytes) or slit-like pallor (stomatocytes) shifts the radial optical density profile.
* **Microfluidic Tumbling & Multi-Frame Trajectories:** Under microfluidic shear flow, non-spherical cells (discoid RBCs, elongated/polarized cells) undergo **tumbling, swinging, and tank-treading**, causing apparent 2D projected area and aspect ratio to oscillate across sequential frames. Conversely, nearly spherical leukocytes exhibit low temporal variance in projected aspect ratio. Multi-frame acquisition turns tumbling from a nuisance into a discriminative 3D-geometry signature.

---

## 2. Open-Source IFC & Cell Morphology Frameworks

1. **CellProfiler** (Carpenter et al., *Genome Biology* 2006, `10.1186/gb-2006-7-10-r100`; Kamentsky et al., *Bioinformatics* 2011, `10.1093/bioinformatics/btr095`):
   * `MeasureObjectSizeShape`: area, perimeter, major/minor axes, eccentricity, solidity, extent, form factor ($4\pi A/P^2$), Zernike/Hu moments.
   * `MeasureTexture`: multi-scale **Haralick GLCM** statistics (contrast, correlation, energy, homogeneity, entropy).
   * `MeasureGranularity`: **Vincent (1992, 2000)** morphological granulometry via sequential grayscale openings with disk structuring elements of increasing radius to form a scale-size spectrum.
   * `MeasureObjectIntensityDistribution`: concentric radial binning from object center to edge, quantifying spatial mass distribution and asymmetry.
2. **scifAI** (Shetab Boushehri et al., *Nature Communications* 2023, `10.1038/s41467-023-43429-2`; `marrlab/scifAI`):
   * Modular Python IFC framework (`scikit-image` + `scikit-learn`) emphasizing **explainable AI (XAI)**.
   * Combines brightfield mask QC (area/height/width doublet & debris filtering), gradient RMS sharpness, GLCM texture, intensity/background statistics, and interpretable tree ensembles (Gini/post-hoc attributions) rather than opaque black-box CNNs alone.
3. **Deepometry** (Doan et al., *Nature Protocols* 2021, `10.1038/s41596-021-00549-7`; `broadinstitute/deepometry`):
   * Reference supervised/weakly-supervised ResNet50 pipeline for IFC; highlights the trade-off between raw-pixel CNN capacity and vulnerability to acquisition/instrument shift.
4. **CytoNorm & cyCombine (Batch Normalization):**
   * **CytoNorm** (Van Gassen et al., *Cytometry Part A* 2020, `10.1002/cyto.a.23904`): FlowSOM clustering + per-cluster monotone quantile splines, requiring **shared technical anchor controls** across batches.
   * **cyCombine** (Pedersen et al., *Nature Communications* 2022, `10.1038/s41467-022-29383-5`): **Anchor-free** (or optional-anchor) SOM micro-clustering followed by empirical Bayes (**ComBat**) location-and-scale correction across batches and instruments. Directly applicable when paired reference aliquots are unavailable across runs/months.

---

## 3. Actionable CPU-Only Techniques for 96×96, 6-Frame Trajectories (0.1625 µm/px)

At **0.1625 µm/px**, the 96×96 crop spans **15.6 µm × 15.6 µm**: a ~7 µm RBC spans ~43 px, a 10–14 µm WBC spans ~62–86 px, and sub-micron cytoplasmic granules (0.3–1.0 µm) span **2–6 px**. Every feature below runs fast in pure NumPy/SciPy/`scikit-image` on CPU.

### A. Optical Physics Dimensionless Transforms (First Line of Defense vs. Instrument Shift)
Raw brightfield pixel intensities depend on lamp power, exposure, camera offset/gain, and optical throughput (Instrument A vs. B). Always convert to dimensionless physical quantities per frame $t$ using background outside a dilated mask $M_{\text{dil}}$ (e.g., 4 px dilation to exclude diffraction halos):
* **Robust Background Estimation:** $I_0 = \text{median}(I_{\neg M_{\text{dil}}})$ and background noise $\sigma_{\text{bg}} = 1.4826 \cdot \text{MAD}(I_{\neg M_{\text{dil}}})$.
* **Beer-Lambert Optical Density (OD):**
  $$\text{OD}(x,y) = -\log_{10}\!\left(\frac{\max(I(x,y), \epsilon)}{I_0}\right)$$
  * **Dry-mass proxy:** Integrated positive OD $\sum_{M} \max(\text{OD}, 0)\cdot \Delta A$ ($\Delta A = 0.1625^2\ \mu\text{m}^2/\text{px}$), invariant to multiplicative illumination gain. Track negative OD ($\text{OD} < 0$, bright phase halos/central pallor) separately from positive absorption.
* **Relative Weber Contrast & SNR Contrast:** $C(x,y) = (I(x,y) - I_0)/I_0$ and $C_{\text{SNR}}(x,y) = (I(x,y) - I_0)/\sigma_{\text{bg}}$.
* **Radial Central-Pallor Profile:** Compute normalized Euclidean distance transform $d_{\text{norm}}(x,y) = d_{\text{in}}(x,y)/\max(d_{\text{in}})$ inside mask $M$ (0 at boundary, 1 at center) or normalized radius $r \in [0,1]$ from centroid. Partition into core ($r \in [0, 0.35]$), mid-ring ($[0.35, 0.70]$), and rim ($[0.70, 1.0]$):
  * Extract **pallor contrast** $(\text{OD}_{\text{rim}} - \text{OD}_{\text{core}})$, **pallor ratio** $\text{OD}_{\text{core}} / (\text{OD}_{\text{rim}} + \epsilon)$, radial slope, and central minimum/prominence to cleanly separate biconcave RBCs from dense nucleated WBCs.

### B. Granularity & Multi-Scale Texture (Calibrated to 0.1625 µm/px)
Compute interior texture features inside a slightly eroded mask ($M_{\text{erode}}$, e.g. 2 px erosion) to prevent strong cell-edge diffraction gradients from dominating cytoplasmic signal:
* **Scale-Normalized LoG / DoG Residuals:** Apply $\sigma^2 \nabla^2 G_\sigma * \text{OD}$ (or Difference-of-Gaussians) at $\sigma \in \{1.0, 2.0, 4.0, 8.0\}$ px ($\approx 0.16, 0.33, 0.65, 1.30\ \mu\text{m}$). Extract per-scale energy (mean squared response), p95 amplitude, and fine-to-coarse energy ratio ($\sigma=1..2$ vs. $\sigma=4..8$) to separate granulocytes (neutrophils/eosinophils) from agranular lymphocytes and smooth RBCs.
* **Morphological Granulometry (Vincent / CellProfiler):** Sequential grayscale openings on $\text{OD}$ (and inverted $\text{OD}$) with disk structuring elements of radius $r \in \{1, 2, 3, 5, 7\}$ px; record normalized volume-difference spectrum across scales.
* **Sobel Gradient RMS & Gradient Entropy:** Inside $M_{\text{erode}}$ (and full $M$ for focus QC), compute gradient magnitude $G = \sqrt{(\partial_x \text{OD})^2 + (\partial_y \text{OD})^2}$:
  * **Gradient RMS** $\sqrt{\text{mean}(G^2)}$ (Nassar et al. focus/sharpness metric) and contrast-normalized gradient RMS ($\text{RMS}(G)/\text{IQR}(\text{OD})$).
  * **Gradient Entropy:** Shannon entropy of the normalized histogram of $G$ within $M_{\text{erode}}$ (quantifies structural heterogeneity).
* **Rotation-Invariant GLCM (Haralick):** Quantize $\text{OD}$ inside $M$ into fixed physical/percentile bins (e.g., 16–32 levels over fixed OD bounds or per-cell percentiles to suppress contrast drift), average symmetric GLCMs over $\{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ at distances $d \in \{1, 2, 4\}$ px, and extract contrast, dissimilarity, homogeneity, ASM/energy, correlation, and entropy.
* **Rotation-Invariant Uniform LBP ($LBP_{P,R}^{riu2}$, Ojala et al. 2002):** Compute at $(P=8, R=1)$ and $(P=16, R=2\text{--}3)$ px inside $M$; normalize the $P+2$ bin histogram. Strictly invariant to rotation and monotonic grayscale shifts across cameras.
* **Radial FFT Power Spectrum:** Subtract within-mask mean $\text{OD}$, zero outside $M$ (with optional cosine-tapered mask window), compute 2D FFT power $|F(u,v)|^2$, and azimuthally average into radial frequency rings $k$ (cycles/$\mu\text{m}$). Summarize by **log-log spectral slope** (fractal chromatin/cytoplasm complexity) and normalized band-power ratios (low vs. mid vs. high spatial frequencies).

### C. 3D Tumbling Dynamics Across the 6-Frame Trajectory
Treat the 6 sequential frames ($t = 1 \dots 6$) as a short spatio-temporal trajectory rather than 6 independent images:
* **Frame-Wise Geometry & Temporal Dispersion:** Compute area $A(t)$, perimeter $P(t)$, major/minor axes $a(t), b(t)$, aspect ratio $AR(t) = b(t)/a(t)$, eccentricity $e(t)$, solidity $S(t)$, and circularity $4\pi A/P^2$. Aggregate across frames via **median, range ($\max - \min$), IQR, CV ($\sigma/\mu$), and mean step change** $\frac{1}{5}\sum_{t=1}^5 |x_{t+1} - x_t|$:
  * Tumbling discoid/ellipsoidal cells (e.g., RBCs flipping between face-on and edge-on) exhibit high $AR$ range/CV and projected area CV; near-spherical WBCs exhibit low $AR$ CV.
* **In-Plane Orientation Dynamics:** Track principal-axis orientation $\theta(t) \in [0, \pi)$ and compute unwrapped angular step $\Delta\theta_t = \min(|\theta_{t+1}-\theta_t|, \pi - |\theta_{t+1}-\theta_t|)$ (mean and max angular velocity).
* **Optical-vs.-Geometric Center-of-Mass (COM) Displacement:** Compute geometric mask centroid $\mathbf{c}_{\text{geom}}(t)$ and positive-OD weighted centroid $\mathbf{c}_{\text{opt}}(t) = \frac{\sum \mathbf{x}\,\text{OD}_+(x,y)}{\sum \text{OD}_+(x,y)}$. Define scale-normalized displacement:
  $$\delta_{\text{COM}}(t) = \frac{\|\mathbf{c}_{\text{opt}}(t) - \mathbf{c}_{\text{geom}}(t)\|_2}{\sqrt{A(t)/\pi}}$$
  Extract median, max, and CV of $\delta_{\text{COM}}(t)$ across frames to capture off-center nuclei (monocytes/lymphocytes), polarized granules, and 3D rotational asymmetry.
* **Best-Focus Frame Selection:** Because hydrodynamic positioning causes slight defocus across frames, compute texture/granularity features both as **across-frame medians** and at the **peak-focus frame** ($\arg\max_t \text{GradientRMS}(t)$) to prevent one blurry frame from washing out fine granule contrast.

### D. Cross-Instrument & Cross-Month Domain-Shift Mitigation
1. **Physics-First Invariance:** Dimensionless $\text{OD}$, scale-normalized $\delta_{\text{COM}}$, rotation-invariant LBP/radial-FFT, and physical pixel-to-micron area/scale conversion eliminate multiplicative gain, additive offset, and rotation nuisance before modeling.
2. **Adversarial Batch-Classifier Feature Pruning:**
   * Train a lightweight discriminator (e.g., L2 Logistic Regression or shallow LightGBM) on source features to predict `instrument` (A vs. B) or `acquisition_month` (using unlabeled features from target/validation runs if available, or cross-month splits within training).
   * Score each feature's **batch predictability** (univariate ROC-AUC or permutation importance for batch ID). Iteratively prune features with high batch leakage (e.g., $\text{AUC}_{\text{batch}} > 0.75\text{--}0.80$) that lack strong class signal, checking via class-balanced subsampling so prevalence shifts do not cause genuine biological size/granularity features to be mistakenly pruned.
3. **Unsupervised Per-Run Alignment (cyCombine / Moment Matching):**
   * When paired anchor controls are absent, avoid naive global per-run z-scoring if cell-type proportions vary across runs. Instead, follow **cyCombine** (Pedersen et al. 2022): cluster features per run into coarse morphological micro-clusters (k-means / SOM) or apply per-run **robust median/MAD centering** only on background/invariant reference quantities, or apply **CORAL / empirical Bayes (ComBat)** alignment across runs when class priors are approximately balanced.
4. **Model Families Under Domain Shift (GBDT vs. ExtraTrees vs. Linear):**
   * **Regularized Linear / Logistic Regression (L2 / ElasticNet on rank-Gauss or Winsorized standardized features):** Lowest variance under covariate shift; provides a clean diagnostic baseline to detect whether nonlinear models are exploiting batch shortcuts.
   * **ExtraTrees (Extremely Randomized Trees):** Random split thresholds act as implicit structural regularization against brittle, instrument-specific cutoffs while retaining nonlinear interactions on CPU.
   * **Regularized GBDT (LightGBM / HistGradientBoosting / XGBoost):** Typically strongest in-distribution accuracy (Blasi 2016; Lippeveld 2020), but deep trees overfit instrument-specific tail thresholds. Constrain with shallow `max_depth` (3–5), larger `min_samples_leaf`, feature subsampling (`colsample_bytree`), and rank/quantile-safe physical features; ensemble/blend regularized GBDT + ExtraTrees + Linear for calibrated cross-instrument generalization.

---

## 4. Recommended Implementation Priorities
1. **Stage 1 (Invariant Physics Core):** Per-frame $I_0$ & $\sigma_{\text{bg}}$ estimation $\rightarrow$ dimensionless $\text{OD}(x,y)$ & $C_{\text{SNR}}(x,y)$ $\rightarrow$ radial pallor profile + optical/geometric COM displacement + 6-frame tumbling dynamics ($AR$, $A$, $\delta_{\text{COM}}$ median/range/CV).
2. **Stage 2 (Multi-Scale Texture):** Interior ($M_{\text{erode}}$) Sobel gradient RMS/entropy, multi-$\sigma$ DoG/LoG energy, $LBP_{P,R}^{riu2}$, radial FFT slope/band ratios, and peak-focus frame aggregation.
3. **Stage 3 (Domain-Shift Validation & Pruning):** Leave-one-month-out and cross-instrument (A $\leftrightarrow$ B) validation; run adversarial batch-AUC diagnostics to prune leaky features; benchmark Linear vs. ExtraTrees vs. shallow regularized GBDT before considering any unsupervised per-run alignment.
