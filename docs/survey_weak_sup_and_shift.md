# Methodology Survey: Weakly-Labeled Cross-Run Flow & Imaging Cytometry WBC Classification under Missing Markers, Optical Artifacts, and Prior Shift

**Scope.** This document synthesizes the statistical, physical, and decision-theoretic foundations required for cross-run white blood cell (WBC) classification when training and deployment acquisitions exhibit:
1. **Partially overlapping antibody panels** (shared backbone markers such as `CD14`, `CD16` paired with run-specific drop-in markers such as `CD56`, `CCR3`, `FcεRIα`) and **weak/noisy gating supervision**;
2. **Nonlinear `uint8` fluorescence compression, batch intensity shifts, optical point-spread-function (PSF) halos, neighboring-cell bleed-through, doublets, and cross-expressing or marker-negative lineages** (including unlysed/contaminating red blood cells, `rbc`);
3. **Cross-run label-proportion (prior) shift** and **Macro-F1 optimization** in the presence of an **ungraded decoy class (`rbc`)** where `WBC -> rbc` constitutes a classification error.

---

## Executive Architecture Overview

| Pipeline Stage | Core Challenge | Principled Methodology | Primary References |
| :--- | :--- | :--- | :--- |
| **1. Fluorescence Calibration & Artifact Rejection** | Nonlinear `uint8` clamping (`0`/`255`), batch gain drift, PSF halo, neighbor bleed-through, myeloid doublets | Censored/Tobit per-run GMM + KDE bimodal valley (`mindensity`), negative-mode `1.4826 * MAD` z-scores, spatial core-vs-annulus & centroid-offset filtering | Parks et al. (2006); Finak et al. (`openCyto`); Mocking et al. (2023) |
| **2. Cross-Panel Integration & Weak Supervision** | Missing drop-in markers per run; ambiguous candidate sets; misgated/noisy labels | Missing-data GMM-EM (Ghahramani & Jordan); Partial-Label Learning (EM / PRODEN) over panel-induced candidate sets $S_i$; Cleanlab Confident Learning | Ghahramani & Jordan (1994); Jin & Ghahramani (2003); Lv et al. (2020); Northcutt et al. (2021) |
| **3. Prior Shift & Bayes-Optimal Macro-F1 Decision** | Stratified training vs. physiological test blood counts; non-decomposable Macro-F1; asymmetric ungraded `rbc` decoy | BCTS calibration + Saerens MLLS-EM prior estimation + Shift-Adapted Frank-Wolfe / affine plug-in thresholds with conservative `rbc` boundary $\eta_k(x) > F_{1,k}^*/2$ | Saerens et al. (2002); Lipton et al. (2014, 2018); Narasimhan et al. (2015, 2016); Alexandari et al. (2020) |

---

## 1. Multi-Panel Missing-Marker Cytometry Integration & Partial-Label Learning

### 1.1 Problem Formulation: Backbone vs. Drop-In Panels

Consider $R$ cytometry acquisitions (runs) $r \in \{1, \dots, R\}$. Every cell event $n$ in run $r$ possesses:
- **Always-observed features $\mathbf{x}_n^{\text{base}} = (\mathbf{x}_n^{\text{morph}}, \mathbf{x}_n^{\text{bb}})$**, combining label-free scatter/brightfield morphology ($\mathbf{x}_n^{\text{morph}}$) and shared **backbone fluorescence markers** $\mathbf{x}_n^{\text{bb}}$ (e.g., `CD14`, `CD16`).
- **Run-specific drop-in markers $\mathbf{x}_n^{\mathcal{O}_r \setminus \text{bb}}$**, where $\mathcal{O}_r \subseteq \{1, \dots, D\}$ is the observed marker set in run $r$ (e.g., run $r_1$ measures `CD56`, run $r_2$ measures `CCR3` and `FcεRIα`, run $r_3$ measures only backbone + morphology), leaving $\mathcal{M}_r = \{1, \dots, D\} \setminus \mathcal{O}_r$ **structurally missing** (Missing Completely At Random conditional on run ID $r$, i.e. block-missingness by design).

At the supervision level, gating on $\mathbf{x}_n^{\mathcal{O}_r}$ cannot uniquely isolate cell types whose defining markers lie in $\mathcal{M}_r$. Consequently, cross-run supervision naturally takes two imperfect forms:
1. **Partial labels (candidate supersets)** $S_n \subseteq \mathcal{Y}$ induced by missing drop-in gates;
2. **Noisy point labels** $\tilde{y}_n \in \mathcal{Y}$ induced by heuristic gating, fluorescence spillover, doublets, or PSF halo contamination.

---

### 1.2 Backbone-Based Cross-Panel Imputation (CytoBackBone, CyTOFmerge, cyCombine, Optimal Transport)

Existing cytometry panel-merging algorithms impute $\mathbf{x}_n^{\mathcal{M}_r}$ from a reference/donor acquisition $r'$ where $\mathcal{M}_r \subseteq \mathcal{O}_{r'}$ using the shared backbone space $\mathbf{x}^{\text{bb}}$:

1. **CytoBackBone (Mutual Nearest Neighbors; Tchitchek et al., 2019):**
   Imputes drop-in values from cell $m \in r'$ to cell $n \in r$ only if they satisfy both distance admissibility and **mutual (non-ambiguous) nearest-neighbor** symmetry in standardized backbone space:
   $$m = \arg\min_{j \in r'} \|\mathbf{x}_n^{\text{bb}} - \mathbf{x}_j^{\text{bb}}\|_2, \quad n = \arg\min_{i \in r} \|\mathbf{x}_i^{\text{bb}} - \mathbf{x}_m^{\text{bb}}\|_2, \quad \|\mathbf{x}_n^{\text{bb}} - \mathbf{x}_m^{\text{bb}}\|_2 \le \tau_{\text{dist}}.$$
   Unmatched cells are discarded. This reduces cross-lineage mismatching but can drop rare transitional subsets when sample sizes are unbalanced across runs.

2. **CyTOFmerge ($k$-NN Imputation; Abdelaal et al., 2019):**
   Avoids hard global clustering and imputes each unmeasured marker $d \in \mathcal{M}_r$ via the median/mean over the $k$ nearest neighbors in $r'$ under Euclidean or Manhattan backbone distance:
   $$\hat{x}_{n,d} = \operatorname{agg}_{j \in \mathcal{N}_k^{\text{bb}}(n; r')} \left( x_{j,d} \right).$$

3. **cyCombine (SOM + KDE Sampling; Pedersen et al., 2022):**
   First removes batch effects on $\mathbf{x}^{\text{bb}}$ via Self-Organizing Map (SOM) clustering + ComBat empirical Bayes location/scale adjustment, then co-clusters cells from $r$ and $r'$ on the aligned backbone SOM grid. Within each SOM node $c$, missing markers $\mathbf{x}^{\mathcal{M}_r}$ are drawn probabilistically from a multi-dimensional **Kernel Density Estimate (KDE)** fitted on donor cells $j \in r' \cap c$:
   $$\hat{p}(\mathbf{x}^{\mathcal{M}_r} \mid \mathbf{x}_n^{\text{bb}} \in c) = \frac{1}{|r' \cap c|} \sum_{j \in r' \cap c} K_{\mathbf{H}}\!\left(\mathbf{x}^{\mathcal{M}_r} - \mathbf{x}_j^{\mathcal{M}_r}\right).$$

4. **Entropic Optimal Transport (kNN-OT / Sinkhorn OT / FlowLOT):**
   Instead of greedy local matching (which violates marginal proportions under prior shift), entropic Optimal Transport computes a soft probabilistic coupling $\mathbf{T}^* \in \mathbb{R}_+^{N_r \times N_{r'}}$ between empirical distributions $\mathbf{a} = \frac{1}{N_r}\mathbf{1}$ and $\mathbf{b} = \frac{1}{N_{r'}}\mathbf{1}$ (or unbalanced OT with KL relaxation $\operatorname{KL}(\mathbf{T}\mathbf{1}\|\mathbf{a}) + \operatorname{KL}(\mathbf{T}^\top\mathbf{1}\|\mathbf{b})$ when cell proportions differ across runs):
   $$\mathbf{T}^* = \arg\min_{\mathbf{T} \ge 0} \sum_{i=1}^{N_r} \sum_{j=1}^{N_{r'}} T_{ij} \, c(\mathbf{x}_i^{\text{bb}}, \mathbf{x}_j^{\text{bb}}) - \varepsilon H(\mathbf{T}) + \lambda_{\text{unbal}} \left[\operatorname{KL}(\mathbf{T}\mathbf{1}\|\mathbf{a}) + \operatorname{KL}(\mathbf{T}^\top\mathbf{1}\|\mathbf{b})\right],$$
   where $c(\mathbf{x}_i^{\text{bb}}, \mathbf{x}_j^{\text{bb}}) = \|\mathbf{x}_i^{\text{bb}} - \mathbf{x}_j^{\text{bb}}\|_2^2$ (augmented with aligned morphology $\mathbf{x}^{\text{morph}}$!) and $H(\mathbf{T}) = -\sum_{ij} T_{ij}(\log T_{ij} - 1)$. Using generalized Sinkhorn iterations ($\mathbf{T}^* = \operatorname{diag}(\mathbf{u})\mathbf{K}\operatorname{diag}(\mathbf{v})$ with $K_{ij} = \exp(-c_{ij}/\varepsilon)$), barycentric imputation gives:
   $$\hat{\mathbf{x}}_i^{\mathcal{M}_r} = \frac{\sum_{j=1}^{N_{r'}} T_{ij}^* \mathbf{x}_j^{\mathcal{M}_r}}{\sum_{j=1}^{N_{r'}} T_{ij}^*}.$$
   **Critical Limitation for WBC Panels (Mocking et al., *Cytometry A*, 2023):** Benchmarking shows that nearest-neighbor and KDE panel-merging tools recover population-level frequencies accurately, **but single-cell imputation accuracy degrades whenever the backbone lacks identifiability** for a drop-in phenotype. In a minimal `(CD14, CD16)` backbone, `CD14- CD16-` lymphocytes, basophils (`FcεRIα+ CCR3+`), and eosinophils (`CCR3+`) overlap heavily in `(CD14, CD16)` alone; **morphological/scatter features $\mathbf{x}^{\text{morph}}$ MUST be included in the coupling distance $c(\cdot, \cdot)$**, and downstream classifiers should never treat imputed markers as ground-truth measurements without propagating imputation uncertainty.

---

### 1.3 Joint Generative Inference with Arbitrary Missingness: GMM-EM (Ghahramani & Jordan, 1994)

Rather than performing two-stage single-point imputation before modeling, **missing-data Gaussian Mixture Model EM** jointly learns the full $D$-dimensional distribution across all runs while marginalizing out missing channels exactly per acquisition.

Let each cell $n$ belong to latent cluster/subtype $z_n \in \{1, \dots, M\}$ (or supervised/semi-supervised class components) with parameters $\Theta = \{\alpha_j, \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j\}_{j=1}^M$. Partition the feature vector for event $n$ into observed and missing coordinates $\mathbf{x}_n = (\mathbf{x}_n^{(o)}, \mathbf{x}_n^{(m)})$ according to run $r$'s observed set $\mathcal{O}_r$, and partition $\boldsymbol{\mu}_j = (\boldsymbol{\mu}_j^{(o)}, \boldsymbol{\mu}_j^{(m)})$ and $\boldsymbol{\Sigma}_j = \begin{pmatrix} \boldsymbol{\Sigma}_{j,oo} & \boldsymbol{\Sigma}_{j,om} \\ \boldsymbol{\Sigma}_{j,mo} & \boldsymbol{\Sigma}_{j,mm} \end{pmatrix}$ accordingly.

- **E-step (Marginal Responsibility + Conditional Sufficient Statistics):**
  Because the marginal of a multivariate Gaussian is Gaussian on $\mathcal{O}_r$, the posterior responsibility is computed **exclusively on observed features** (zero imputation bias):
  $$h_{nj}^{(t)} = P(z_n = j \mid \mathbf{x}_n^{(o)}, \Theta^{(t)}) = \frac{\alpha_j^{(t)} \, \mathcal{N}\!\left(\mathbf{x}_n^{(o)} \;\middle|\; \boldsymbol{\mu}_j^{(o,t)}, \boldsymbol{\Sigma}_{j,oo}^{(t)}\right)}{\sum_{\ell=1}^{M} \alpha_\ell^{(t)} \, \mathcal{N}\!\left(\mathbf{x}_n^{(o)} \;\middle|\; \boldsymbol{\mu}_\ell^{(o,t)}, \boldsymbol{\Sigma}_{\ell,oo}^{(t)}\right)}.$$
  The conditional first and second moments of the missing markers given component $j$ are:
  $$\hat{\mathbf{x}}_{n,j}^{(m)} \equiv \mathbb{E}\!\left[\mathbf{x}_n^{(m)} \mid z_n=j, \mathbf{x}_n^{(o)}, \Theta^{(t)}\right] = \boldsymbol{\mu}_j^{(m,t)} + \boldsymbol{\Sigma}_{j,mo}^{(t)} \left(\boldsymbol{\Sigma}_{j,oo}^{(t)}\right)^{-1} \left(\mathbf{x}_n^{(o)} - \boldsymbol{\mu}_j^{(o,t)}\right),$$
  $$\mathbf{C}_{n,j}^{(mm)} \equiv \operatorname{Cov}\!\left(\mathbf{x}_n^{(m)} \mid z_n=j, \mathbf{x}_n^{(o)}, \Theta^{(t)}\right) = \boldsymbol{\Sigma}_{j,mm}^{(t)} - \boldsymbol{\Sigma}_{j,mo}^{(t)} \left(\boldsymbol{\Sigma}_{j,oo}^{(t)}\right)^{-1} \boldsymbol{\Sigma}_{j,om}^{(t)}.$$

- **M-step (Uncertainty-Preserving Updates):**
  Construct the completed vector $\tilde{\mathbf{x}}_{n,j} = (\mathbf{x}_n^{(o)}, \hat{\mathbf{x}}_{n,j}^{(m)})$ and block-zero variance correction matrix $\mathbf{V}_{n,j} = \begin{pmatrix} \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{C}_{n,j}^{(mm)} \end{pmatrix}$:
  $$\alpha_j^{(t+1)} = \frac{1}{N} \sum_{n=1}^N h_{nj}^{(t)}, \qquad \boldsymbol{\mu}_j^{(t+1)} = \frac{\sum_{n=1}^N h_{nj}^{(t)} \tilde{\mathbf{x}}_{n,j}}{\sum_{n=1}^N h_{nj}^{(t)}},$$
  $$\boldsymbol{\Sigma}_j^{(t+1)} = \frac{\sum_{n=1}^N h_{nj}^{(t)} \left[ (\tilde{\mathbf{x}}_{n,j} - \boldsymbol{\mu}_j^{(t+1)})(\tilde{\mathbf{x}}_{n,j} - \boldsymbol{\mu}_j^{(t+1)})^\top + \mathbf{V}_{n,j} \right]}{\sum_{n=1}^N h_{nj}^{(t)}}.$$

**Why $\mathbf{V}_{n,j}$ matters:** Naive single-imputation collapses $\boldsymbol{\Sigma}_{j,mm}$ toward zero variance around regression predictions, over-sharpening likelihoods. Retaining $\mathbf{C}_{n,j}^{(mm)}$ guarantees valid maximum-likelihood estimation across heterogeneous panels and allows direct Bayesian classification on any test panel $\mathcal{O}_{\text{test}}$ via $\mathcal{N}(\mathbf{x}^{(o)} \mid \boldsymbol{\mu}_j^{(o)}, \boldsymbol{\Sigma}_{j,oo})$—even on label-free test runs where $\mathcal{O}_{\text{test}}$ contains **only** morphology or backbone channels!

---

### 1.4 Partial-Label Learning (PLL) & Superset Disambiguation

When drop-in markers are missing during weakly-labeled gating, a biological gate produces a **candidate label set** $S_n \subseteq \mathcal{Y} = \{1, \dots, K\}$ containing the true label $y_n \in S_n$:
- *Example (run missing `CD56`):* `CD14- CD16+` gate $\implies S_n = \{\text{Neutrophil}, \text{NK}\}$.
- *Example (run missing `CCR3`, `FcεRIα`):* `CD14- CD16-` gate $\implies S_n = \{\text{Lymphocyte}, \text{Eosinophil}, \text{Basophil}, \text{RBC}\}$.
- *Example (run with full panel):* $|S_n| = 1$ (singleton weak label, possibly noisy).

1. **Maximum-Likelihood EM Formulation (Jin & Ghahramani, 2002/2003):**
   Treat the true label $y_n \in S_n$ as a latent variable and maximize the marginal candidate-set log-likelihood:
   $$\mathcal{L}_{\text{PLL}}(\theta) = \sum_{n=1}^N \log P(S_n \mid \mathbf{x}_n; \theta) = \sum_{n=1}^N \log \left( \sum_{y \in S_n} P(y \mid \mathbf{x}_n; \theta) \right).$$
   - **E-step (Candidate-Restricted Posterior Weights):**
     $$w_{n,y}^{(t)} = \begin{cases} \dfrac{P(y \mid \mathbf{x}_n; \theta^{(t)})}{\sum_{y' \in S_n} P(y' \mid \mathbf{x}_n; \theta^{(t)})} & \text{if } y \in S_n, \\ 0 & \text{if } y \notin S_n. \end{cases}$$
   - **M-step (Weighted Cross-Entropy):**
     $$\theta^{(t+1)} = \arg\max_{\theta} \sum_{n=1}^N \sum_{y \in S_n} w_{n,y}^{(t)} \log P(y \mid \mathbf{x}_n; \theta).$$
   Notice that if the model $P(y \mid \mathbf{x}_n; \theta)$ takes **morphology + backbone** features as input (never leaking missing drop-in channels or run IDs!), runs where `CD56` or `CCR3`/`FcεRIα` *are* present provide singleton anchor supervision that disambiguates $P(y \mid \mathbf{x}_n; \theta)$ inside candidate sets $S_n$ on incomplete runs!

2. **Convex Partial-Label Surrogate (Cour, Sapp, & Taskar, 2011):**
   Bounds the $0\text{--}1$ partial loss consistently whenever the ambiguity degree $\varepsilon_{\text{amb}} = \sup_{x, y \ne y^*} P(y \in S \mid x, y^*) < 1$ (small ambiguity condition):
   $$\mathcal{L}_{\text{Cour}}(f(\mathbf{x}_n), S_n) = \psi\!\left(\frac{1}{|S_n|} \sum_{y \in S_n} f_y(\mathbf{x}_n)\right) + \sum_{y \notin S_n} \psi(-f_y(\mathbf{x}_n)).$$

3. **Progressive Identification (PRODEN; Lv et al., 2020):**
   Replaces alternating EM loops with stochastic gradient descent using dynamically updated, normalized soft pseudo-targets constrained to $S_n$:
   $$\mathcal{L}_{\text{PRODEN}}(\mathbf{x}_n, S_n; \theta) = -\sum_{y \in S_n} w_{n,y} \log P(y \mid \mathbf{x}_n; \theta), \qquad w_{n,y} \leftarrow \frac{P(y \mid \mathbf{x}_n; \theta)}{\sum_{y' \in S_n} P(y' \mid \mathbf{x}_n; \theta)} \;\text{(stop-grad)}.$$
   **Practical Safeguard against Degenerate Collapse:** In imbalanced blood data, PRODEN can collapse ambiguous sets $S_n = \{\text{Lymphocyte}, \text{Basophil}\}$ entirely onto the majority class (`Lymphocyte`) if initialized poorly. Warm-starting on singleton/high-confidence runs, applying class-prior temperature or **prior-balanced weighting** inside $w_{n,y}$, and restricting candidate sets using physical scatter/size priors prevent rare-class erasure.

---

### 1.5 Confident Learning & Label-Noise Estimation (Northcutt, Jiang, & Chuang, 2021 — Cleanlab)

Even when a run carries all markers for a subtype, heuristic gating still injects **class-conditional label noise** ($\tilde{y}_n \ne y_n^*$) due to PSF halos, doublets, or `uint8` boundary overlap. **Confident Learning (CL)** identifies mislabeled events and estimates the latent joint distribution $Q_{\tilde{y}, y^*}$ without assuming uniform noise:

1. **Out-of-Fold (OOF) Probability Estimation:**
   Train a calibrated classifier via stratified (or **leave-one-run-out / group-K-fold**) cross-validation to obtain OOF probabilities $\hat{p}(\tilde{y}=j \mid \mathbf{x}_n; \theta)$ for every sample. *(Using group-by-run folds is critical so the model cannot memorize run-specific artifacts as surrogates for noisy gates.)*

2. **Adaptive Per-Class Self-Confidence Threshold ($t_j$):**
   $$t_j = \frac{1}{|X_{\tilde{y}=j}|} \sum_{\mathbf{x}_n \in X_{\tilde{y}=j}} \hat{p}(\tilde{y}=j \mid \mathbf{x}_n; \theta).$$
   Using per-class mean self-confidence makes CL **invariant to class-imbalance** and model confidence scaling across rare (`Basophil`) vs. abundant (`Neutrophil`) populations.

3. **Confident Joint Matrix ($\tilde{C}_{\tilde{y}, y^*}$):**
   Count samples observed with noisy label $i$ that confidently belong to latent true class $j$:
   $$\hat{X}_{\tilde{y}=i, y^*=j} := \left\{ \mathbf{x}_n \in X_{\tilde{y}=i} \;\middle|\; \hat{p}(\tilde{y}=j \mid \mathbf{x}_n) \ge t_j \;\text{ and }\; j = \arg\max_{\ell \in [K]:\, \hat{p}(\tilde{y}=\ell \mid \mathbf{x}_n) \ge t_\ell} \hat{p}(\tilde{y}=\ell \mid \mathbf{x}_n) \right\},$$
   $$\tilde{C}_{i,j} = \left|\hat{X}_{\tilde{y}=i, y^*=j}\right|.$$

4. **Joint Distribution Estimation ($\hat{Q}_{\tilde{y}, y^*}$) & Noise Correction:**
   Calibrate $\tilde{C}$ to match observed noisy marginals $|X_{\tilde{y}=i}|$ and normalize:
   $$\tilde{C}^{\text{cal}}_{i,j} = \frac{\tilde{C}_{i,j}}{\sum_{\ell} \tilde{C}_{i,\ell}} |X_{\tilde{y}=i}|, \qquad \hat{Q}_{\tilde{y}=i, y^*=j} = \frac{\tilde{C}^{\text{cal}}_{i,j}}{\sum_{a,b} \tilde{C}^{\text{cal}}_{a,b}}.$$
   From $\hat{Q}$, one obtains the noise transition matrix $P(\tilde{y}=i \mid y^*=j) = \hat{Q}_{i,j} / \sum_a \hat{Q}_{a,j}$ and clean-retention weights. Cleanlab supports three remediation modes:
   - **Prune-by-Noise-Rate (`PBNR`)**: Remove the top $|X| \cdot \hat{Q}_{i,j}$ lowest self-confidence off-diagonal samples ($\tilde{y}=i, y^*=j$).
   - **Per-Class Sample Reweighting (`Prune + Reweight`)**: Weight retained clean samples of class $i$ by $1 / P(\tilde{y}=i \mid y^*=i)$ to preserve true class proportions.
   - **Cleanlab + Partial-Label Synergy**: Rather than hard-pruning ambiguous boundary cells (e.g., `Neutrophil` vs `Non-classical Monocyte` flagged in $\tilde{C}$), promote flagged off-diagonal examples $(\tilde{y}=i, \hat{y}^*=j)$ into a two-element **candidate set $S_n = \{i, j\}$** for PLL! This avoids throwing away informative hard boundary cells while neutralizing gating errors.

---

## 2. Fluorescence Gating Physics, Nonlinear `uint8` Compression, PSF Halo & Spillover

### 2.1 Logicle/Arcsinh Dynamic Range Compression and Nonlinear `uint8` Quantization

Conventional PMT-based flow cytometers digitize fluorescence over 18 bits ($\sim 5\text{--}7$ decades), whereas camera-based imaging flow cytometers (e.g., Amnis ImageStream) typically capture 12-bit or 16-bit images and frequently export feature/image buffers compressed to **`uint8` ($I \in \{0, 1, \dots, 255\}$)**.

Standard cytometry preprocessing applies a biexponential or inverse-hyperbolic-sine transformation to map raw linear fluorescence $y$ (which can be zero or slightly negative after background subtraction and compensation) onto a quasi-linear-near-zero, log-like-at-high-intensity display scale:
- **Arcsinh Transform:**
  $$f_{\text{arcsinh}}(y; c) = \operatorname{arcsinh}\!\left(\frac{y}{c}\right) = \ln\!\left(\frac{y}{c} + \sqrt{\left(\frac{y}{c}\right)^2 + 1}\right),$$
  where cofactor $c$ sets the transition between linear ($|y| \ll c$) and logarithmic ($y \gg c$) regimes.
- **Logicle / Biexponential Transform (Parks, Roederer, & Moore, 2006):**
  Defined implicitly via $y = B^{-1}(R; T, W, M, A) = T e^{-(M-W)} \left( e^{R - W} - p^2 e^{-(R - W)/p} + p^2 - 1 \right)$ parameterized by top-of-scale $T$, decades $M$, linearization width $W$, and negative decades $A$, evaluated numerically via Halley's method.

When a nonlinearly compressed signal (e.g., log/gamma/logicle LUT) is subsequently quantized into **`uint8`**, three severe physical distortions arise:
1. **Left-Censoring / Floor Clamping ($I = 0$ Spike):** Negative-population autofluorescence and compensated negatives collapse onto a point mass at $I = 0$, destroying negative-peak symmetry.
2. **Right-Censoring / Ceiling Saturation ($I = 255$ Spike):** Ultra-bright antigens (e.g., `CD16++` neutrophils, `CD14++` classical monocytes) clip at $I = 255$.
3. **Failure of Linear Spectral Compensation:** Standard spectral spillover compensation solves a linear system on raw photon counts:
   $$\mathbf{y}_{\text{comp}} = \mathbf{S}^{-1} (\mathbf{y}_{\text{raw}} - \mathbf{b}_{\text{AF}}),$$
   where $\mathbf{S}$ is the spillover matrix. **Linearity fails catastrophically after nonlinear `uint8` compression or saturation:** subtracting a fraction of a clipped channel ($I_A = 255$) under-compensates bright spillover into channel $B$ (creating false double-positives), while nonlinear compression converts multiplicative staining-index shifts into non-additive shifts across the `[0, 255]` scale. Therefore, compensation or spillover-residual regression **must** be performed before nonlinear compression when raw channels exist, or modeled nonlinearly in post-compressed space (e.g., quantile-matched residual regression on single-stain controls).

---

### 2.2 Per-Run Automated Gating: Bimodal Valley Detection & Robust MAD Z-Scores

Cross-run batch drift (laser power, antibody lot, exposure time, autofluorescence) invalidates global raw intensity cutoffs. Automated per-run gating requires distribution-adaptive normalization:

1. **Bimodal Valley Detection (`openCyto::mindensity` / `mindensity2`, `flowDensity`):**
   Given a 1D per-run marker distribution $\hat{f}_r(x)$ estimated via Gaussian KDE with Silverman/Sheather-Jones bandwidth $h$:
   - Locate local maxima (modes) $\{p_1 < p_2 < \dots\}$ exceeding a minimum peak prominence/mass threshold (ignoring boundary spikes at $0$ and $255$ during peak search, or smoothing slightly to avoid discretization ripples in `uint8`).
   - Place the gating cutpoint at the intervening local minimum (valley):
     $$v_r^* = \arg\min_{x \in [p_1, p_2]} \hat{f}_r(x).$$
   - *Unimodal fallback:* When a population is rare (e.g., `FcεRIα+` basophils at $<1\%$ of WBCs), the positive mode is drowned out by the negative mode. `flowDensity` / `mindensity2` handles unimodal distributions using **change-point / inflection-point** detection on the upper tail or **negative-peak robust z-score** thresholding.

2. **Robust MAD Z-Score & the Zero-Inflation Pitfall:**
   The Median Absolute Deviation (MAD) estimator with normal consistency constant $1 / \Phi^{-1}(3/4) \approx 1.4826$ is:
   $$\operatorname{MAD}(x) = \operatorname{median}_i \left| x_i - \operatorname{median}(x) \right|, \qquad \hat{\sigma}_{\text{MAD}} = 1.4826 \cdot \operatorname{MAD}(x), \qquad z_{\text{rob}}(x) = \frac{x - \operatorname{median}(x)}{\hat{\sigma}_{\text{MAD}}}.$$
   **Critical Failure Mode on Compressed `uint8` Markers:** For sparse markers (`CCR3`, `FcεRIα`, `CD56`) or heavy floor clamping at $0$, $>50\%$ of events sit at or near the negative floor, causing $\operatorname{median}(x) = 0$ and $\operatorname{MAD}(x) = 0$!
   **Three Principled Remedies:**
   - **(a) Positive-Support / Unclamped Negative-Mode MAD:** Estimate location $\mu_-$ from the non-clamped negative mode ($x \in (0, v_r^*)$) and estimate $\hat{\sigma}_-$ from the **upper half-spread** or **IQR/1.349** of the negative population, or fit $\hat{\sigma}_- = 1.4826 \cdot \operatorname{median}(|x - \mu_-| \mid x \in \text{neg mode})$.
   - **(b) Censored (Tobit) Gaussian Mixture Model:** Model observed `uint8` intensity $x_i \in [0, 255]$ as censored realizations of a latent mixture $x_i^* \sim \sum_{k=1}^K \pi_k \mathcal{N}(\mu_k, \sigma_k^2)$ with point-mass likelihoods at the clamping boundaries:
     $$P(X_i = 0 \mid \mu_k, \sigma_k) = \Phi\!\left(\frac{0 - \mu_k}{\sigma_k}\right), \qquad P(X_i = 255 \mid \mu_k, \sigma_k) = 1 - \Phi\!\left(\frac{255 - \mu_k}{\sigma_k}\right).$$
     Tobit-EM recovers the true latent $(\mu_k, \sigma_k)$ despite floor/ceiling spikes!
   - **(c) Per-Run Negative-Peak Alignment + Tail Normalization:** Align each run's negative mode (e.g., lymphocyte internal negative baseline) to $0$ and normalize by the negative-component robust spread $\hat{\sigma}_-$ (or inter-mode distance $p_2 - p_1$ when bimodal).

---

### 2.3 Separating PSF Halo vs. Neighboring Bright Cell Bleed-Through & Doublets

In imaging flow cytometry, two physical mechanisms create **false-positive fluorescence** on truly marker-negative or dim cells:

1. **Optical Point-Spread-Function (PSF) Halo & Defocus:**
   A bright cell (e.g., `CD16++` neutrophil or `CD14++` monocyte) produces diffraction wings modeled by $I_{\text{obs}}(\mathbf{r}) = (I_{\text{true}} * \text{PSF})(\mathbf{r})$. Inside an isolated cell, PSF blur spreads membrane fluorescence slightly outward into a symmetric radial halo; if a **dim or negative cell sits near a bright neighbor** in the field of view (or microfluidic stream), the neighbor's PSF tail spills into the target cell's segmentation mask.
2. **Physical Doublets & Hetero-Aggregates:**
   Sticky myeloid cells (`Neutrophils`, `Monocytes`, `Platelets`) frequently form clumps. A `CD14++` classical monocyte stuck to a `CD16++` neutrophil registers integrated fluorescence identical to a `CD14+ CD16+` intermediate monocyte!

**Quantitative Separation Criteria (IFC / Image-Feature Signatures):**

| Artifact Mechanism | Spatial & Morphometric Signature | Mathematical Discriminator |
| :--- | :--- | :--- |
| **True Membrane Expression** (`CD14^dim` or `CD16+`) | Fluorescence localized symmetrically to target cell's brightfield membrane/cytoplasm; uniform single-cell geometry | Small centroid offset $\|\mathbf{c}_{\text{BF}} - \mathbf{c}_{\text{FL}}\|_2 \approx 0$; interior/membrane intensity $>$ outer background annulus; `AspectRatio` $\approx 1$, normal `Area` |
| **Neighboring Bright Cell Bleed-Through / Optical Halo** | Asymmetric fluorescence gradient peaking *toward* the patch edge or adjacent bright object; background annulus brighter than or comparable to cell interior | **Centroid shift:** $d_{\text{shift}} = \frac{\|\mathbf{c}_{\text{BF}} - \mathbf{c}_{\text{FL}}\|_2}{R_{\text{cell}}} \gg 0$; **Halo / Edge-to-Core Ratio:** $\rho_{\text{halo}} = \frac{\mu_{\text{outer\_ring}}}{\mu_{\text{core}}} \ge 1$; local annular background subtraction $I_{\text{net}} = \mu_{\text{core}} - \mu_{\text{annulus}} \le 0$ |
| **Physical Doublet / Aggregate** | Elongated or bi-lobed brightfield silhouette; oversized area; distinct non-overlapping fluorescence centroids between two channels | Low `AspectRatio` (minor/major axis), elevated `Area` vs. singlet ridge (`Area` vs. `AspectRatio`), low `Circularity`, large **inter-channel centroid distance** $\|\mathbf{c}_{\text{CD14}} - \mathbf{c}_{\text{CD16}}\|_2$ |
| **Out-of-Focus PSF Blur** | Diffuse brightfield edges and inflated apparent fluorescence area | Low brightfield `Gradient RMS` (image sharpness); inflated fluorescence-to-brightfield area ratio |

**Operational Rule:** Always subtract local per-cell **annular background** (median intensity in a 2–5 px ring outside the dilated brightfield mask, clipped from any neighboring object) before gating dim positivity, and reject/flag events with large centroid shift $d_{\text{shift}}$ or high $\rho_{\text{halo}}$ before treating `CD14^dim` or `CD16^dim` signals as biological expression.

---

### 2.4 Resolving Cross-Expressing & Negative Populations

In peripheral blood / whole-blood panels built around backbone `(CD14, CD16)` and drop-ins `(CD56, CCR3, FcεRIα)`, fluorescence gates alone exhibit systematic lineage collisions that must be resolved jointly with morphology/scatter:

| Population | `CD14` | `CD16` | `CD56` | `CCR3` | `FcεRIα` | Key Disambiguation & Confounding Traps |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Neutrophil** | `-` / `dim` | `bright (+++)` | `-` | `-` | `-` | Expresses very high `CD16` (Fc$\gamma$RIIIb, GPI-anchored); can show **`CD14^dim`** (low constitutive expression or LPS/activation upregulation) or `CD14` PSF bleed-through from monocytes. Distinguished from non-classical monocytes by `CD16` brightness, **high SSC**, larger cell area, and segmented multilobed nucleus. |
| **Classical Monocyte** | `bright (++)` | `-` | `-` | `-` | `-` | High `CD14`, `CD16-`, intermediate SSC/size, kidney-bean nucleus. |
| **Intermediate Monocyte** | `++` | `+` | `-` | `-` | `-` | **Doublet trap:** `Monocyte + Neutrophil` doublet mimics `CD14++ CD16+`. Require singlet (`Area`, `AspectRatio`, inter-channel centroid alignment). |
| **Non-Classical Monocyte** | `dim (+)` | `bright (++)` | `-` | `-` | `-` | Collides with `CD16+` **NK cells** on `CD16` when `CD14` is dim/compressed and `CD56` is absent, and borders **Neutrophils** on `CD16`. Resolved via `CD14^dim > 0` (after annulus subtraction), monocytoid size/SSC (larger & higher SSC than NK, smaller & lower SSC/non-segmented vs. neutrophils). |
| **NK Cell** | `-` | `+` | `+` | `-` | `-` | `CD56dim CD16+` NK cells overlap `CD16+` monocytes/neutrophils if `CD56` is missing! Distinguished by **lymphoid morphology** (small area, low SSC, high nuclear-to-cytoplasmic ratio) and strict `CD14-`. |
| **Eosinophil** | `-` | `-` / `dim` | `-` | `+` | `-` / `low` | Distinguished from neutrophils by **`CCR3+`**, `CD16-` (vast majority), bilobed nucleus, and very high SSC / eosinophilic granularity. |
| **Basophil** | `-` | `-` | `-` | `+` | `bright (+)` | Rare ($<1\%$); co-expresses **`FcεRIα+ CCR3+`** with low-to-medium SSC (lymphocyte/monocyte border). Without `FcεRIα`/`CCR3`, falls into the negative lymphocyte/monocyte fringe! |
| **T / B Lymphocyte** | `-` | `-` | `-` | `-` | `-` | **Triple/quadruple-negative** for `(CD14, CD16, CCR3, FcεRIα)` (and `CD56-`). Cannot be separated from `RBC` by fluorescence alone! |
| **RBC (Decoy)** | `-` | `-` | `-` | `-` | `-` | Also **negative across all WBC fluorescence markers**! Must be separated from triple-negative lymphocytes using **label-free optical/morphological features**: absence of nucleus (flat/biconcave internal brightfield intensity profile, low nuclear texture/contrast), smaller optical thickness/SSC, characteristic biconcave circular/elliptical aspect, and hemoglobin absorption/autofluorescence differences. |

---

## 3. Bayes-Optimal Macro-F1 Thresholding Under Prior Shift & Asymmetric Ungraded Decoy Class

### 3.1 Non-Decomposability of Macro-F1 and Exact Bayes-Optimal Decision Rule

Let $\mathcal{Y} = \{1, \dots, K\}$ be the $K$ graded WBC classes. For any (possibly randomized) classifier $h: \mathcal{X} \to \Delta_K$ with population confusion matrix $\mathbf{C}(h) \in [0, 1]^{K \times K}$ where $C_{i,j}(h) = \mathbb{E}_{(X,Y)\sim\mathcal{D}}[\mathbb{I}(Y=i) h_j(X)]$, define row sums (class priors) $R_k = \sum_{m=1}^K C_{k,m} = \pi_k$ and column sums (predicted marginals) $Col_k = \sum_{m=1}^K C_{m,k} = q_k(h)$. The $K$-class Macro-F1 utility is:
$$\psi(\mathbf{C}) = \frac{1}{K} \sum_{k=1}^K \operatorname{F1}_k(\mathbf{C}) = \frac{1}{K} \sum_{k=1}^K \frac{2 C_{k,k}}{R_k + Col_k}.$$

Because $\psi(\mathbf{C})$ is a sum of ratios of linear functionals of $\mathbf{C}$, it is **non-decomposable** (no fixed per-sample loss matrix independent of global marginals recovers its optimum). Nevertheless, **Lipton, Elkan, & Narayanaswamy (2014)** (binary), **Puthiya Parambath et al. (2014)**, and **Narasimhan, Vaish, & Agarwal (2014) / Narasimhan, Kar, & Menon (2015, 2016)** proved that at an optimal confusion matrix $\mathbf{C}^* = \mathbf{C}(h^*)$, the Bayes-optimal decision rule is a **cost-sensitive plug-in rule** over calibrated class posteriors $\eta_j(x) = P(Y=j \mid X=x)$.

**Exact Gradient Derivation.** Differentiating $\psi(\mathbf{C})$ with respect to entry $C_{i,j}$:
- For $i = j$: $C_{j,j}$ appears in the numerator of $\operatorname{F1}_j$ and in both $R_j$ and $Col_j$:
  $$\frac{\partial \psi}{\partial C_{j,j}} = \frac{1}{K} \left[ \frac{2}{R_j + Col_j} - \frac{4 C_{j,j}}{(R_j + Col_j)^2} \right].$$
- For $i \ne j$: $C_{i,j}$ appears in $R_i$ (hurting $\operatorname{Recall}_i$) and in $Col_j$ (hurting $\operatorname{Precision}_j$):
  $$\frac{\partial \psi}{\partial C_{i,j}} = -\frac{1}{K} \left[ \frac{2 C_{i,i}}{(R_i + Col_i)^2} + \frac{2 C_{j,j}}{(R_j + Col_j)^2} \right].$$
Combining both cases compactly with Kronecker delta $\delta_{ij}$:
$$G_{i,j} \equiv \frac{\partial \psi(\mathbf{C})}{\partial C_{i,j}} = \frac{1}{K} \left[ \frac{2 \delta_{ij}}{R_j + Col_j} - \frac{2 C_{i,i}}{(R_i + Col_i)^2} - \frac{2 C_{j,j}}{(R_j + Col_j)^2} \right].$$

By first-order optimality over the convex hull of achievable confusion matrices $\mathcal{C}$, $h^*$ maximizes the linearized expected utility $\langle \mathbf{C}(h), \mathbf{G}^* \rangle = \mathbb{E}_X\!\left[\sum_{j=1}^K h_j(X) \sum_{i=1}^K \eta_i(X) G_{i,j}^*\right]$ pointwise in $x$. Notice that $-\frac{2 C_{i,i}^*}{(R_i^* + Col_i^*)^2}$ depends **only on true class $i$** and cancels across all candidate predictions $j$! Substituting $\operatorname{F1}_j^* = \frac{2 C_{j,j}^*}{\pi_j + q_j^*}$ yields the **exact $K$-class Macro-F1 Bayes-optimal decision rule**:

$$\boxed{h^*(x) = \arg\max_{j \in \{1, \dots, K\}} \left[ \alpha_j^* \, \eta_j(x) - \beta_j^* \right] = \arg\max_{j \in \{1, \dots, K\}} \frac{2}{\pi_j + q_j^*} \left( \eta_j(x) - \frac{\operatorname{F1}_j^*}{2} \right)}$$

where:
$$\alpha_j^* = \frac{2}{\pi_j + q_j^*}, \qquad \beta_j^* = \frac{2 C_{j,j}^*}{(\pi_j + q_j^*)^2} = \frac{\alpha_j^* \operatorname{F1}_j^*}{2}.$$

**Special Case Check (Binary Lipton et al., 2014):** Setting class $0$ score to $0$ for one-vs-rest binary F1 gives $\eta_1(x) - \operatorname{F1}_1^*/2 > 0 \iff \eta_1(x) > \operatorname{F1}_1^*/2$, recovering the celebrated $t^* = F_1^* / 2$ threshold theorem. In the multiclass setting, **rare classes ($\pi_j$ small) receive larger inverse-marginal multipliers $\alpha_j^* = \frac{2}{\pi_j + q_j^*}$ AND lower offset shifts $\frac{\operatorname{F1}_j^*}{2}$** whenever their achievable $F_1$ is lower.

---

### 3.2 Optimization Algorithms: Frank-Wolfe, BEAM-F, and OOF Multiplier Tuning

1. **Frank-Wolfe Conditional Gradient (Narasimhan, Kar, & Menon, 2015; Narasimhan et al., 2024):**
   Optimizes any concave/smooth utility $\psi(\mathbf{C})$ over the polytope $\mathcal{C}$ of confusion matrices without projections:
   - Initialize $h^{(0)}$ and $\mathbf{C}^{(0)} = \mathbf{C}(h^{(0)})$.
   - At iteration $t = 0, 1, \dots, T-1$:
     1. Compute gradient matrix $\mathbf{G}^{(t)} = \nabla_{\mathbf{C}} \psi(\mathbf{C}^{(t)})$ (using the exact formula above).
     2. Solve the Linear Maximization Oracle (pointwise plug-in classification):
        $$h_{\text{LMO}}^{(t)}(x) = \arg\max_{j \in [K]} \sum_{i=1}^K \hat{\eta}_i(x) G_{i,j}^{(t)}, \qquad \mathbf{S}^{(t)} = \mathbf{C}(h_{\text{LMO}}^{(t)}).$$
     3. Update $\mathbf{C}^{(t+1)} = (1 - \gamma_t)\mathbf{C}^{(t)} + \gamma_t \mathbf{S}^{(t)}$ with $\gamma_t = \frac{2}{t + 2}$ (or line search), giving randomized ensemble $h^{(t+1)} = (1 - \gamma_t)h^{(t)} + \gamma_t h_{\text{LMO}}^{(t)}$ (or take the best deterministic plug-in iterate if randomization is undesired).

2. **Biconcave Alternating Maximization (BEAM-F; Narasimhan et al., 2016):**
   Rewrites Macro-F1 via fractional programming using variational parameters $(u_k, v_k)$:
   $$\frac{2 C_{k,k}}{R_k + Col_k} = \max_{\lambda_k > 0} \left[ 2 \lambda_k C_{k,k} - \lambda_k^2 \frac{R_k + Col_k}{2} \right],$$
   alternating closed-form $\lambda_k^{(t)} = \frac{2 C_{k,k}}{R_k + Col_k} = \operatorname{F1}_k^{(t)}$ with a cost-sensitive classification step!

3. **Out-of-Fold (OOF) Multiplier vs. Affine Threshold Tuning:**
   - *Pure multiplicative scaling* $h(x) = \arg\max_j m_j \hat{\eta}_j(x)$ ($K-1$ DoF, tuned via coordinate ascent / Powell / Nelder-Mead on OOF predictions) is popular in practice, **but omits the additive offset $-\beta_j^*$** required by the exact Bayes rule $\alpha_j^* \eta_j(x) - \beta_j^*$.
   - *Affine tuning* (or running Frank-Wolfe directly on calibrated OOF posteriors) captures both $\alpha_j^*$ and $\beta_j^*$ cleanly; in $K \le 10$ WBC classes, Frank-Wolfe converges in $\sim 20\text{--}50$ iterations with zero non-convex local-minima sensitivity compared to black-box Nelder-Mead on discontinuous argmax counts.

---

### 3.3 Label-Proportion (Prior) Shift Adaptation Across Runs

In WBC cytometry, training datasets are frequently **stratified** (enriching rare eosinophils/basophils/NK cells), whereas clinical/test runs follow **physiological blood composition** (or patient pathology such as neutrophilia, lymphopenia, or unlysed RBC dominance). Under **pure label shift (prior shift)**:
$$P_{\text{src}}(y) \ne P_{\text{tgt}}(y), \qquad P_{\text{src}}(\mathbf{x} \mid y) = P_{\text{tgt}}(\mathbf{x} \mid y).$$
*(Note: When fluorescence batch drift also shifts $P(\mathbf{x} \mid y)$, Section 2 per-run normalization must be applied first so that $P(\mathbf{x}_{\text{norm}} \mid y)$ is invariant across runs!)*

1. **Saerens, Latinne, & Decaestecker (2002) MLLS-EM:**
   Given calibrated source posteriors $\hat{p}_{\text{src}}(y=k \mid \mathbf{x}_n)$ with known source priors $\pi_{\text{src}, k}$ and unlabeled target events $\{\mathbf{x}_n\}_{n=1}^{N_{\text{tgt}}}$:
   - **Initialize:** $\hat{\pi}_{\text{tgt}, k}^{(0)} = \pi_{\text{src}, k}$.
   - **E-step:**
     $$\hat{p}_{\text{tgt}}^{(t)}(y=k \mid \mathbf{x}_n) = \frac{\dfrac{\hat{\pi}_{\text{tgt}, k}^{(t)}}{\pi_{\text{src}, k}} \hat{p}_{\text{src}}(y=k \mid \mathbf{x}_n)}{\displaystyle\sum_{j=1}^K \dfrac{\hat{\pi}_{\text{tgt}, j}^{(t)}}{\pi_{\text{src}, j}} \hat{p}_{\text{src}}(y=j \mid \mathbf{x}_n)}.$$
   - **M-step:**
     $$\hat{\pi}_{\text{tgt}, k}^{(t+1)} = \frac{1}{N_{\text{tgt}}} \sum_{n=1}^{N_{\text{tgt}}} \hat{p}_{\text{tgt}}^{(t)}(y=k \mid \mathbf{x}_n).$$
   By Bayes' theorem, when $P_{\text{src}}(\mathbf{x} \mid y) = P_{\text{tgt}}(\mathbf{x} \mid y)$, the ratio $\frac{p_{\text{tgt}}(y \mid \mathbf{x})}{p_{\text{src}}(y \mid \mathbf{x})} \propto \frac{\pi_{\text{tgt}, y}}{\pi_{\text{src}, y}}$ is exact, and the EM log-likelihood over $\boldsymbol{\pi}_{\text{tgt}}$ is **strictly concave** (guaranteed global convergence).

2. **Bias-Corrected Calibration Requirement (Alexandari, Kundaje, & Shrikumar, 2020):**
   Saerens EM fails if $\hat{p}_{\text{src}}(y \mid \mathbf{x})$ has systematic per-class calibration bias (typical of deep nets and boosted trees), and **standard single-parameter Temperature Scaling (TS) does not remove per-class bias**. Instead, fit **Bias-Corrected Temperature Scaling (BCTS)** or **Vector Scaling** on a held-out source calibration fold before running EM:
   $$\hat{p}_{\text{src}}^{\text{BCTS}}(y=k \mid \mathbf{x}) = \operatorname{softmax}_k\!\left(\frac{\mathbf{z}(\mathbf{x})}{T} + \mathbf{b}\right), \quad (T, \mathbf{b}) = \arg\min_{T > 0, \mathbf{b} \in \mathbb{R}^K} \mathcal{L}_{\text{NLL}}^{\text{cal}}(T, \mathbf{b}).$$
   Alexandari et al. proved that **BCTS + Saerens MLLS-EM** achieves near-Cramér–Rao optimal shift estimation, outperforming confusion-matrix moment methods.

3. **Black Box Shift Estimation (BBSE; Lipton, Wang, & Smola, 2018):**
   When probabilities cannot be reliably calibrated, BBSE estimates importance weights $w_k = \pi_{\text{tgt}, k} / \pi_{\text{src}, k}$ directly from hard (or soft) classifier predictions via the source confusion matrix $\mathbf{A}_{j,k} = P_{\text{src}}(\hat{y}=j \mid y=k)$ and target prediction marginals $\mathbf{b}_j = P_{\text{tgt}}(\hat{y}=j)$:
   $$\mathbf{b} = \mathbf{A} \mathbf{w}_{\pi}, \quad \text{where } (\mathbf{w}_\pi)_k = \pi_{\text{tgt}, k} \;\text{ (if } \mathbf{A}_{j,k} = P_{\text{src}}(\hat{y}=j \mid y=k)\text{)}, \qquad \hat{\boldsymbol{\pi}}_{\text{tgt}} = \Pi_{\Delta_K}\!\left(\mathbf{A}^{-1}\mathbf{b}\right).$$
   BBSE requires only invertibility of $\mathbf{A}$ ($\sigma_{\min}(\mathbf{A}) > 0$) and provides a valuable sanity check / diagnostic against BCTS + EM.

4. **Crucial Coupling: Unsupervised Target-Specific Macro-F1 Threshold Adaptation:**
   **Never reuse source-tuned Macro-F1 thresholds $(\boldsymbol{\alpha}_{\text{src}}, \boldsymbol{\beta}_{\text{src}})$ directly on shifted target posteriors!** Because $\alpha_j^* = \frac{2}{\pi_{\text{tgt}, j} + q_{\text{tgt}, j}^*}$ and $\operatorname{F1}_j^*$ depend explicitly on $\boldsymbol{\pi}_{\text{tgt}}$, optimal thresholds shift whenever blood composition changes. Once BCTS + Saerens EM produces calibrated target posteriors $\hat{p}_{\text{tgt}}(y=i \mid \mathbf{x}_n)$ on an unlabeled target run, the expected target confusion matrix for *any* decision rule $h$ is estimable **without target labels**:
   $$\hat{C}_{i,j}^{\text{tgt}}(h) = \frac{1}{N_{\text{tgt}}} \sum_{n=1}^{N_{\text{tgt}}} \hat{p}_{\text{tgt}}(y=i \mid \mathbf{x}_n) \, \mathbb{I}\!\left(h(\mathbf{x}_n) = j\right).$$
   Running Frank-Wolfe (Section 3.2) directly on $\hat{\mathbf{C}}^{\text{tgt}}(h)$ yields **run-specific Bayes-optimal Macro-F1 thresholds** tailored to that run's exact blood-cell composition! *(Alternatively, reweight source OOF validation samples by $w_i = \hat{\pi}_{\text{tgt}, y_i} / \pi_{\text{src}, y_i}$ before tuning.)*

---

### 3.4 Asymmetric Ungraded Decoy Class (`rbc`)

Consider augmenting the $K$ graded WBC classes $\{1, \dots, K\}$ with an **ungraded decoy class $0 = \text{rbc}$**, where:
- Macro-F1 averages **only** over the $K$ WBC classes: $\psi(\mathbf{C}) = \frac{1}{K} \sum_{k=1}^K \frac{2 C_{k,k}}{R_k + Col_k}$;
- Predicting `rbc` on a true WBC ($y = k \ge 1, \hat{y} = 0$) counts as an error ($\text{FN}_k$, adding to $R_k = \sum_{m=0}^K C_{k,m}$);
- `rbc` itself has no $\operatorname{F1}_0$ reward term in $\psi(\mathbf{C})$.

There are two exact evaluation regimes for true `rbc` events ($y = 0$):

#### Regime A: Full-Stream Evaluation (`rbc -> WBC k` counts as $\text{FP}_k$ in $Col_k$, while `rbc` is ungraded)
Here $R_k = \sum_{m=0}^K C_{k,m}$ and $Col_k = \sum_{m=0}^K C_{m,k}$ for $k \in \{1, \dots, K\}$. Computing the gradient $\mathbf{G} = \nabla_{\mathbf{C}} \psi(\mathbf{C})$ at $j = 0$ vs. $j = k \in \{1, \dots, K\}$:
- For **predicting `rbc` ($j = 0$)**: Since $k=0$ is absent from $\psi$, $\frac{\partial \psi}{\partial C_{0,0}} = 0$, and for $i \ge 1$, $\frac{\partial \psi}{\partial C_{i,0}} = -\frac{1}{K} \frac{2 C_{i,i}}{(R_i + Col_i)^2}$. Thus:
  $$\operatorname{Score}_0(x) = \sum_{i=0}^K \eta_i(x) \frac{\partial \psi}{\partial C_{i,0}} = -\frac{1}{K} \sum_{i=1}^K \eta_i(x) \frac{2 C_{i,i}}{(R_i + Col_i)^2}.$$
- For **predicting WBC $k \in \{1, \dots, K\}$**:
  - $\frac{\partial \psi}{\partial C_{0,k}} = -\frac{1}{K} \frac{2 C_{k,k}}{(R_k + Col_k)^2}$ (since $C_{0,k}$ inflates $Col_k$, i.e. $\text{FP}_k$),
  - $\frac{\partial \psi}{\partial C_{k,k}} = \frac{1}{K}\left[\frac{2}{R_k + Col_k} - \frac{4 C_{k,k}}{(R_k + Col_k)^2}\right]$,
  - $\frac{\partial \psi}{\partial C_{i,k}} = -\frac{1}{K}\left[\frac{2 C_{i,i}}{(R_i + Col_i)^2} + \frac{2 C_{k,k}}{(R_k + Col_k)^2}\right]$ for $i \notin \{0, k\}$.

Subtracting the common baseline $\operatorname{Score}_0(x)$ from every action $j \in \{0, 1, \dots, K\}$ and using $\sum_{i=0}^K \eta_i(x) = 1$:
$$\tilde{S}_0(x) = 0, \qquad \tilde{S}_k(x) = \operatorname{Score}_k(x) - \operatorname{Score}_0(x) = \frac{1}{K} \frac{2}{R_k + Col_k} \left( \eta_k(x) - \frac{\operatorname{F1}_k^*}{2} \right).$$

**Exact Asymmetric Bayes Boundary Theorem (Regime A):**
$$\boxed{h^*(x) = \begin{cases} 0 \;(\text{rbc}) & \text{if } \eta_k(x) < \dfrac{\operatorname{F1}_k^*}{2} \quad \forall k \in \{1, \dots, K\}, \\[8pt] \arg\max_{k \in \{1, \dots, K\}} \dfrac{2}{\pi_k + q_k^*} \left( \eta_k(x) - \dfrac{\operatorname{F1}_k^*}{2} \right) & \text{otherwise.} \end{cases}}$$

**Why this boundary is strongly asymmetric and conservative against `WBC -> rbc`:**
1. Under standard accuracy argmax, `rbc` wins whenever $\eta_0(x) > \max_{k \ge 1} \eta_k(x)$ (e.g., $\eta_0 = 0.40, \eta_{\text{Lymph}} = 0.35, \eta_{\text{Baso}} = 0.25$).
2. Under ungraded-decoy Macro-F1, `rbc` **loses** in that same example whenever *any* WBC class clears half its optimal F1 ($\eta_k(x) > \operatorname{F1}_k^*/2$). For example, a borderline rare basophil/NK cell with $\operatorname{F1}_k^* = 0.55$ needs only $\eta_k(x) > 0.275$ to reject the `rbc` prediction!
3. Intuitively, because `rbc` receives no positive F1 reward for $\text{TP}_0$, predicting `rbc` is optimal **only** when the expected F1-precision damage of assigning a likely `rbc` into WBC class $k$ outweighs the recall gain—i.e., when every single WBC posterior falls below $\operatorname{F1}_k^*/2$.

#### Regime B: WBC-Only Ground-Truth Evaluation (`rbc` events excluded from test scoring, while `WBC -> rbc` counts as $\text{FN}_k$)
If true `rbc` events are discarded at evaluation and only `WBC -> rbc` is penalized ($\frac{\partial \psi}{\partial C_{0,k}} = 0$):
$$\tilde{S}_k(x) = \frac{1}{K} \left[ \frac{2 \eta_k(x)}{R_k + Col_k} - \frac{2 C_{k,k}}{(R_k + Col_k)^2} \sum_{i=1}^K \eta_i(x) \right] = \frac{1}{K} \frac{2}{R_k + Col_k} \left( \eta_k(x) - \frac{\operatorname{F1}_k^*}{2}\left(1 - \eta_0(x)\right) \right).$$
Because $\max_{k \ge 1} \eta_k(x) \ge \frac{1}{K}(1 - \eta_0(x))$, when $K$ is modest and one class dominates $(1 - \eta_0(x))$, $\tilde{S}_k(x) > 0$ almost everywhere—meaning in Regime B, predicting `rbc` is almost never optimal ($\tau_{\text{rbc}} \to 1$) unless $\eta_0(x) \approx 1$ and $\eta_k(x)$ is nearly uniform across all $K$ WBC classes.

#### Practical Asymmetric Guardrails
When $\eta_0(x)$ is estimated under severe `rbc` prior shift (e.g., unlysed blood with $100:1$ RBC-to-WBC ratio) or morphological overlap with triple-negative lymphocytes:
- **Include an explicit decoy-margin penalty $\gamma_{\text{rbc}} \ge 0$** (or minimum `rbc` confidence floor $\tau_{\text{rbc}} \in [0.7, 0.99]$): predict `rbc` only when $\max_{k \ge 1} \alpha_k^*(\eta_k(x) - \operatorname{F1}_k^*/2) < -\gamma_{\text{rbc}}$ (or $\eta_0(x) \ge \tau_{\text{rbc}}$ **and** $\forall k,\, \eta_k(x) < \operatorname{F1}_k^*/2$), calibrating $\gamma_{\text{rbc}}$ on shift-reweighted OOF validation to prevent catastrophic `Lymphocyte -> rbc` false negatives.
- **Separate `rbc` rejection stage (optional two-stage gate):** First evaluate a high-specificity morphological `RBC` detector (nuclear absence + biconcave profile) strictly on events where **all** fluorescence channels are negative ($z_{\text{rob}} < \tau_{\text{pos}}$ across `CD14`, `CD16`, `CD56`, `CCR3`, `FcεRIα`); any event positive on *any* verified non-halo WBC marker has $P(y=\text{rbc}) \approx 0$ physically and is protected from `WBC -> rbc` misclassification.

---

## 4. Recommended End-to-End Synthesis for Cross-Run Weakly-Labeled WBC Classification

1. **Stage A — Per-Run Fluorescence Physics & Artifact Cleaning:**
   - Detect and mask clamped saturation pixels ($I = 255$) and floor clamping ($I = 0$); apply annular local-background subtraction around the brightfield cell mask.
   - Compute spatial quality covariates: `Area`, `AspectRatio`, `Circularity`, `GradientRMS`, halo ratio $\rho_{\text{halo}}$, and centroid shift $\|\mathbf{c}_{\text{BF}} - \mathbf{c}_{\text{FL}}\|_2$; flag doublets and neighbor-bleed events before gating.
   - Normalize each channel per run via bimodal KDE valley (`mindensity2`) + censored-GMM / negative-mode `1.4826 * MAD` z-scores.
2. **Stage B — Cross-Panel Integration, Weak Supervision & Noise Filtering:**
   - Map each run's observed marker panel $\mathcal{O}_r$ and clean gates to either singleton labels or exact partial-label candidate sets $S_n \subseteq \{0=\text{rbc}, 1, \dots, K\}$ (augmented by morphological constraints).
   - Use **missing-data GMM-EM** (or morphology-aware Sinkhorn OT) only as an auxiliary density/alignment feature—**train the primary classifier $P(y \mid \mathbf{x}^{\text{morph}}, \mathbf{x}^{\text{bb}})$ on universally observed features** via **PLL-EM / prior-regularized PRODEN**, never feeding run IDs or imputed drop-ins as hard truth.
   - Run **Cleanlab Confident Learning** with **leave-one-run-out OOF probabilities** to detect gating errors (halo false positives, doublet `CD14+CD16+`, mislabeled RBCs), promoting flagged boundary disagreements into candidate sets $S_n$ rather than blindly discarding rare subtypes.
3. **Stage C — Calibration, Prior-Shift Adaptation & Asymmetric Macro-F1 Decision:**
   - Fit **BCTS** $(T, \mathbf{b})$ on held-out source calibration folds.
   - On each unlabeled target run, estimate run priors $\hat{\boldsymbol{\pi}}_{\text{tgt}}$ via **Saerens MLLS-EM** (cross-checked with **BBSE**).
   - Compute the expected target confusion matrix $\hat{\mathbf{C}}^{\text{tgt}}(h)$ from shifted posteriors $\hat{p}_{\text{tgt}}(y \mid \mathbf{x}_n)$ and solve for run-specific Bayes-optimal affine thresholds $(\alpha_k^*, \operatorname{F1}_k^*/2)$ via **Frank-Wolfe**, enforcing the asymmetric ungraded `rbc` boundary ($\eta_k(x) < \operatorname{F1}_k^*/2 \;\forall k \ge 1$, plus fluorescence-positive protection and tuned safety margin $\gamma_{\text{rbc}}$).

---

## 5. Key References

- **Panel Integration & Cytometry Imputation:** Tchitchek et al. (2019), *CytoBackBone*; Abdelaal et al. (2019), *CyTOFmerge*; Pedersen et al. (2022), *cyCombine* (*Nature Communications*); Mocking et al. (2023), *Cytometry Part A* (benchmarking cytometry imputation limits).
- **Missing-Data Generative Modeling & Weak Supervision:** Ghahramani & Jordan (1994), *Supervised learning from incomplete data via an EM approach* (*NeurIPS*); Jin & Ghahramani (2003), *Learning with multiple labels* (*NeurIPS*); Cour, Sapp, & Taskar (2011), *Learning from partial labels* (*JMLR*); Lv et al. (2020), *Progressive identification of true labels for partial-label learning* (*ICML*, PRODEN); Northcutt, Jiang, & Chuang (2021), *Confident learning: Estimating uncertainty in dataset labels* (*JAIR*, Cleanlab).
- **Cytometry Transformations & Automated Gating:** Parks, Roederer, & Moore (2006), *A new "Logicle" display method...* (*Cytometry Part A*); Finak et al. (2014), *OpenCyto* (*PLOS Comput. Biol.*); Malek et al. (2015), *flowDensity* (*Bioinformatics*).
- **Macro-F1 Optimality & Prior Shift:** Saerens, Latinne, & Decaestecker (2002), *Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure* (*Neural Computation*); Lipton, Elkan, & Narayanaswamy (2014), *Optimal thresholding of classifiers to maximize F1 measure* (*ECML PKDD*); Puthiya Parambath, Usunier, & Grandvalet (2014), *Optimizing F-measures by cost-sensitive classification* (*ICML*); Narasimhan, Vaish, & Agarwal (2014), *NeurIPS*; Narasimhan, Kar, & Menon (2015), *ICML*; Narasimhan et al. (2016), *BEAM-F* (*ICDM*) & (2024), *JMLR*; Lipton, Wang, & Smola (2018), *BBSE* (*ICML*); Alexandari, Kundaje, & Shrikumar (2020), *Maximum likelihood with bias-corrected calibration is hard-to-beat at label shift adaptation* (*ICML*).
