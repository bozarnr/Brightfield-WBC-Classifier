"""Generate 7 diagnostic figures (250 DPI) for reports."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

PALETTE = {
    "neutrophil": "#2b6cb0",
    "granulocyte_dim": "#805ad5",
    "granulocyte": "#2b6cb0",
    "lymphocyte": "#2f855a",
    "monocyte": "#dd6b20",
    "rbc": "#c53030",
    "nk": "#e53e3e",
}


def fig1_crosstalk_and_halo(v2: pd.DataFrame, audit: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=250)

    # Panel A: R3 CCR3 vs CD14 (r = 0.971 spectral crosstalk trap)
    r3 = v2[v2["run_code"] == "R3"]
    ax = axes[0]
    for lbl, col in [("monocyte", PALETTE["monocyte"]), ("neutrophil", PALETTE["neutrophil"]),
                     ("lymphocyte", PALETTE["lymphocyte"]), ("granulocyte_dim", PALETTE["granulocyte_dim"])]:
        s = r3[r3["label"] == lbl]
        ax.scatter(s["cd14_clean"], s["mid_clean"], s=12, alpha=0.6, color=col, label=lbl)
    c_r3 = audit["crosstalk_coefs"]["R3"]
    xs = np.linspace(0, r3["cd14_clean"].max(), 100)
    ax.plot(xs, c_r3["coef_cd14"] * xs + c_r3["intercept"], "k--", lw=1.4, label=f"Huber slope={c_r3['coef_cd14']:.2f}")
    ax.axhline(20, color="#718096", ls=":", lw=1.0)
    ax.set_title("A. R3 通道1 (CCR3) 光谱串扰陷阱", fontsize=11, fontweight="bold")
    ax.set_xlabel("CD14 Clean Intensity")
    ax.set_ylabel("Raw Clean CCR3 (ch1)")
    ax.legend(fontsize=7.5, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: R4 CD56 raw vs Huber residual rescuing NK cells (n=14)
    r4 = v2[v2["run_code"] == "R4"]
    ax = axes[1]
    nk = r4[r4["fl_sub_tag"] == "NK_CD56pos"]
    non_nk = r4[r4["fl_sub_tag"] != "NK_CD56pos"]
    ax.scatter(non_nk["cd14_clean"], non_nk["mid_resid"], s=11, alpha=0.5, color="#4a5568", label="非 NK 细胞")
    ax.scatter(nk["cd14_clean"], nk["mid_resid"], s=34, alpha=0.95, color=PALETTE["nk"], marker="^", edgecolor="black", lw=0.5, label=f"真 NK 细胞 (n={len(nk)})")
    ax.axhline(20.0, color=PALETTE["nk"], ls="--", lw=1.2, label="残差阈值 = 20")
    ax.set_title("B. R4 串扰消除后分离 CD56+ NK", fontsize=11, fontweight="bold")
    ax.set_xlabel("CD14 Clean Intensity")
    ax.set_ylabel("CD56 Crosstalk Residual")
    ax.legend(fontsize=8, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Naive FL vs Clean MAD-Bg bias across R1-R4
    ax = axes[2]
    runs = ["R1", "R2", "R3", "R4"]
    x = np.arange(len(runs))
    w = 0.35
    bias_cd14 = [float(np.mean(np.abs(v2[v2.run_code == r]["cd14_naive"] - v2[v2.run_code == r]["cd14_clean"]))) for r in runs]
    bias_cd16 = [float(np.mean(np.abs(v2[v2.run_code == r]["cd16_naive"] - v2[v2.run_code == r]["cd16_clean"]))) for r in runs]
    contam_pct = [100.0 * float(((v2[v2.run_code == r]["cd14_contam"] == 1) | (v2[v2.run_code == r]["cd16_contam"] == 1)).mean()) for r in runs]
    b1 = ax.bar(x - w / 2, bias_cd14, width=w, color="#dd6b20", alpha=0.85, label="CD14 |朴素-干净|均值")
    b2 = ax.bar(x + w / 2, bias_cd16, width=w, color="#2b6cb0", alpha=0.85, label="CD16 |朴素-干净|均值")
    ax2 = ax.twinx()
    ax2.plot(x, contam_pct, "ro-", lw=1.8, markersize=5, label="近邻溢光污染率 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(runs)
    ax.set_ylabel("Background Bias |Naive - Clean|")
    ax2.set_ylabel("Neighbor Bleed Rate (%)", color="#c53030")
    ax.set_title("C. 外环 PSF 晕环与近邻背景偏差审计", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)
    ax2.legend(fontsize=7.5, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_crosstalk_and_halo.png", dpi=250)
    plt.close(fig)


def fig2_joint_em_taxonomy_and_r4(v2: pd.DataFrame, audit: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=250)

    # Panel A: Granularity vs OD showing RBC ghost valley & R4 CD16_dim dark-gran rescue
    ax = axes[0]
    for lbl in ["neutrophil", "granulocyte_dim", "lymphocyte", "monocyte", "rbc"]:
        s = v2[v2["label"] == lbl]
        ax.scatter(s["bf_od_mean"], s["bf_gran_erode"], s=10, alpha=0.55, color=PALETTE[lbl], label=f"{lbl} (n={len(s)})")
    ax.axvline(0.045, color=PALETTE["rbc"], ls="--", lw=1.0)
    ax.set_title("A. 联合 EM 五类物理分布 (OD vs 腐蚀粒度)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Optical Density (OD)")
    ax.set_ylabel("Eroded Granularity MAD (k=5)")
    ax.set_xlim(-0.04, 1.35)
    ax.legend(fontsize=7.2, frameon=True, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: R4 CD16_clean vs Granularity (rescuing 141 CD16_dim granulocytes)
    r4 = v2[v2["run_code"] == "R4"]
    ax = axes[1]
    for lbl in ["neutrophil", "granulocyte_dim", "lymphocyte", "monocyte", "rbc"]:
        s = r4[r4["label"] == lbl]
        ax.scatter(s["cd16_clean"], s["bf_gran_erode"], s=14, alpha=0.68, color=PALETTE[lbl], label=lbl)
    ax.axvline(audit["run_thresholds"]["R4"]["thr_cd16"], color="#2d3748", ls="--", lw=1.1, label="R4 CD16 谷值阈值")
    ax.annotate("R4 CD16_dim 暗颗粒亚群\n(n=141, 原易误归淋巴)", xy=(9, 21), xytext=(22, 23.5),
                arrowprops=dict(arrowstyle="->", color="#553c9a", lw=1.2), fontsize=8, color="#553c9a", fontweight="bold")
    ax.set_title("B. R4 荧光-形态联合打标拯救 CD16_dim 粒细胞", fontsize=11, fontweight="bold")
    ax.set_xlabel("CD16 Clean Intensity")
    ax.set_ylabel("Eroded Granularity MAD")
    ax.legend(fontsize=7.2, frameon=True, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Stacked per-run composition across R1-R4
    ax = axes[2]
    runs = ["R1", "R2", "R3", "R4"]
    cls_order = ["neutrophil", "granulocyte_dim", "monocyte", "lymphocyte", "rbc"]
    ct = pd.crosstab(v2["run_code"], v2["label"]).reindex(index=runs, columns=cls_order, fill_value=0)
    bottom = np.zeros(len(runs))
    for lbl in cls_order:
        vals = ct[lbl].to_numpy()
        ax.bar(runs, vals, bottom=bottom, color=PALETTE[lbl], alpha=0.88, label=lbl)
        bottom += vals
    ax.set_title("C. R1–R4 训练集各批次细胞类别配比验证", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cell Count (1,200 / Run)")
    ax.legend(fontsize=7.5, frameon=True, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_joint_em_taxonomy_and_r4.png", dpi=250)
    plt.close(fig)


def fig3_covariate_shift_r5_r8(df_feat: pd.DataFrame, metrics: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=250)
    runs = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]

    # Panel A: Granularity distribution across R1-R8 raw vs UQ large-cell aligned
    ax = axes[0]
    tr_large = df_feat[(df_feat["split"] == "train") & (df_feat["diam_um"] > 9.5)]
    ref_q85 = float(np.percentile(tr_large["gran_erode_k5"], 85))
    raw_meds, uq_meds, raw_q85s, uq_q85s = [], [], [], []
    for r in runs:
        sub = df_feat[df_feat["run_code"] == r]
        lg = sub[sub["diam_um"] > 9.5]
        rq85 = float(np.percentile(lg["gran_erode_k5"], 85))
        scale = ref_q85 / rq85
        raw_meds.append(float(sub["gran_erode_k5"].median()))
        raw_q85s.append(rq85)
        uq_q85s.append(rq85 * scale)
        uq_meds.append(float((sub["gran_erode_k5"] * scale).median()))
    x = np.arange(len(runs))
    ax.plot(x, raw_q85s, "o-", color="#c53030", lw=1.8, label="原始大细胞 q85 粒度")
    ax.plot(x, uq_q85s, "s--", color="#2f855a", lw=1.8, label="UQ 锚定对齐后 q85")
    ax.plot(x, raw_meds, "^:", color="#718096", lw=1.4, label="全细胞中位数 (随先验漂移)")
    ax.axvspan(3.5, 7.5, color="#edf2f7", alpha=0.6)
    ax.annotate("R8 明显离焦对比度下降", xy=(7, raw_q85s[-1]), xytext=(4.3, 13.0),
                arrowprops=dict(arrowstyle="->", color="#c53030"), fontsize=8, color="#c53030", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(runs)
    ax.set_ylabel("Eroded Granularity MAD")
    ax.set_title("A. R1–R8 颗粒度域偏移与大细胞上尾对齐", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.3, frameon=True, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: Test R8 prediction rescue (raw82 vs pure_rz vs dual_anchor vs sub3)
    ax = axes[1]
    r8_cmp = metrics["r8_defocus_comparison"]
    methods = ["raw82_lgb", "pure_rz_lgb", "dual_anchor_lgb", "final_sub3_calibrated"]
    labels_m = ["Raw-82", "Med-RZ", "Dual-UQ LGBM", "Final Sub3"]
    xm = np.arange(len(methods))
    w = 0.22
    for j, (mc, col) in enumerate([("granulocyte", PALETTE["granulocyte"]), ("lymphocyte", PALETTE["lymphocyte"]),
                                   ("monocyte", PALETTE["monocyte"]), ("rbc", PALETTE["rbc"])]):
        vals = [r8_cmp[m].get(mc, 0) for m in methods]
        ax.bar(xm + (j - 1.5) * w, vals, width=w, color=col, alpha=0.88, label=mc)
    ax.axhline(120, color="#dd6b20", ls="--", lw=1.1, label="先验期望单核 (~120)")
    ax.set_xticks(xm)
    ax.set_xticklabels(labels_m, fontsize=8.3)
    ax.set_ylabel("Predicted Cell Count in R8 (n=750)")
    ax.set_title("B. R8 测试集离焦分布与单核比例对比", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.2, frameon=True, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Diam shift across R1-R8 (Inst A mask ~1px wider vs Inst B)
    ax = axes[2]
    inst_colors = ["#dd6b20" if df_feat[df_feat.run_code == r]["instrument"].iloc[0] == "A" else "#2b6cb0" for r in runs]
    diam_q75 = [float(df_feat[(df_feat.run_code == r) & (df_feat.diam_um > 9.0)]["diam_um"].quantile(0.75)) for r in runs]
    tr_wbc = df_feat[(df_feat["split"] == "train") & (df_feat["diam_um"] > 9.0)]
    ref_d75 = float(tr_wbc["diam_um"].quantile(0.75))
    ax.bar(x, diam_q75, color=inst_colors, alpha=0.85, label="各批次大细胞 q75 直径")
    ax.axhline(ref_d75, color="#2f855a", ls="--", lw=1.6, label=f"对齐目标直径 ({ref_d75:.2f} um)")
    ax.set_xticks(x)
    ax.set_xticklabels(runs)
    ax.set_ylim(8.5, 12.6)
    ax.set_ylabel("Diameter (um, q75 WBC > 9um)")
    ax.set_title("C. 仪器 A(橙) vs B(蓝) 轮廓尺度偏移", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_covariate_shift_r5_r8.png", dpi=250)
    plt.close(fig)


def fig4_ablation_and_multiaxis_val(metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), dpi=250)

    # Panel A: Ablation Ladder (LORO v2 vs Z_in Anchor vs Monocyte F1)
    ax = axes[0]
    abl = pd.DataFrame(metrics["ablation_ladder"])
    short_names = [
        "A0 朴素FL+10特征 (LGBM)", "A1 +联合EM标签 (LGBM)", "A2 +82维物理特征 (LGBM)",
        "A3a 仅中位RZ(陷阱)", "A3b +单锚点UQ (LGBM)", "A3c +双锚点UQ (LGBM)",
        "A4a HGB (Dual-UQ)", "A4b ExtraTrees (Dual-UQ)", "A4c LogReg (Dual-UQ)",
        "A4d MLP-128-64 (Dual-UQ)", "A5 嵌套OOF Stacking", "A6 +TS校准/RBC防线"
    ]
    y = np.arange(len(abl))
    ax.barh(y + 0.18, abl["loro_v2_macro_f1"], height=0.35, color="#2b6cb0", alpha=0.9, label="LORO 4折 Macro-F1")
    ax.barh(y - 0.18, abl["f1_mono"], height=0.35, color="#dd6b20", alpha=0.85, label="核心难点 Monocyte F1")
    ax.set_yticks(y)
    ax.set_yticklabels(short_names[: len(abl)], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.86, 1.005)
    for i, v in enumerate(abl["loro_v2_macro_f1"]):
        ax.text(v + 0.001, i + 0.18, f"{v:.4f}", va="center", fontsize=6.8)
    ax.set_title("A. 核态特征、双锚点对齐与 Stacking 消融梯度", fontsize=11, fontweight="bold")
    ax.set_xlabel("F1 Score")
    ax.legend(fontsize=7.6, frameon=True, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Multi-Axis Shift Validation (LIO A->B, B->A, Overall, Temporal R1 vs R4)
    ax = axes[1]
    lio = metrics["leave_one_instrument_out"]
    temp = metrics["temporal_shift_inst_B"]
    cats = ["Raw82\n(A->B)", "Dual-UQ\n(A->B)", "Raw82\n(B->A)", "Dual-UQ\n(B->A)",
            "LIO 均值\n(Dual-UQ)", "跨月 R1->R4\n(202608->09)", "跨月 R4->R1\n(202609->08)"]
    vals = [
        lio["raw82"]["train_A_test_B_f1"],
        lio["dual_anchor_uq_inv"]["train_A_test_B_f1"],
        lio["raw82"]["train_B_test_A_f1"],
        lio["dual_anchor_uq_inv"]["train_B_test_A_f1"],
        lio["dual_anchor_uq_inv"]["overall_f1"],
        temp["train_R1_202608_test_R4_202609_f1"],
        temp["train_R4_202609_test_R1_202608_f1"],
    ]
    colors = ["#a0aec0", "#2b6cb0", "#a0aec0", "#2b6cb0", "#2f855a", "#805ad5", "#805ad5"]
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, color=colors, alpha=0.9, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0.84, 1.00)
    ax.set_ylabel("Out-of-Domain WBC Macro-F1")
    ax.set_title("B. 跨仪器 (A vs B) 与跨时间 (R1 vs R4) 多轴泛化验证", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ablation_and_multiaxis_val.png", dpi=250)
    plt.close(fig)


def fig5_confusion_calibration_rbc(oof: pd.DataFrame, metrics: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=250)

    # Panel A: Macro Confusion Matrix
    ax = axes[0]
    cm = np.array(metrics["confusion_matrix_macro_a6"], dtype=float)
    row_sum = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sum
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    lbls = ["Granulocyte", "Lymphocyte", "Monocyte", "RBC*"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(lbls, fontsize=8, rotation=20)
    ax.set_yticklabels(lbls, fontsize=8)
    for i in range(4):
        for j in range(4):
            txt_c = "white" if cm_norm[i, j] > 0.55 else "#1a202c"
            ax.text(j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.1f}%)", ha="center", va="center", color=txt_c, fontsize=7.5)
    ax.set_xlabel("Predicted Macro Class")
    ax.set_ylabel("Reference Class")
    ax.set_title("A. LORO OOF 混淆矩阵 (含 RBC 安全防线)", fontsize=11, fontweight="bold")

    # Panel B: Reliability diagram before vs after BCTS
    ax = axes[1]
    p_before = oof[[f"prob_ens_{c}" for c in ["neutrophil", "granulocyte_dim", "lymphocyte", "monocyte", "rbc"]]].to_numpy()
    p_after = oof[[f"prob_cal_{c}" for c in ["neutrophil", "granulocyte_dim", "lymphocyte", "monocyte", "rbc"]]].to_numpy()
    classes = ["neutrophil", "granulocyte_dim", "lymphocyte", "monocyte", "rbc"]
    y_idx = np.array([classes.index(s) for s in oof["y_v2"]], dtype=int)

    def rel_curve(probs):
        conf = probs.max(axis=1)
        acc = (probs.argmax(axis=1) == y_idx).astype(float)
        bins = np.linspace(0.4, 1.0, 7)
        bx, by = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf >= lo) & (conf < hi + 1e-6)
            if m.sum() >= 15:
                bx.append(float(conf[m].mean()))
                by.append(float(acc[m].mean()))
        return bx, by

    bx0, by0 = rel_curve(p_before)
    bx1, by1 = rel_curve(p_after)
    cal = metrics["bcts_calibration"]
    ax.plot([0.4, 1.0], [0.4, 1.0], "k--", lw=1.0, label="理想校准对角线")
    ax.plot(bx0, by0, "o-", color="#dd6b20", lw=1.6, label=f"校准前 (NLL={cal['oof_nll_before']:.4f})")
    ax.plot(bx1, by1, "s-", color="#2b6cb0", lw=1.8, label=f"BCTS后 (NLL={cal['oof_nll_after']:.4f})")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("B. BCTS 概率校准可靠性曲线", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: tau_rbc sweep
    ax = axes[2]
    sw = pd.DataFrame(cal["tau_rbc_sweep"])
    ax.plot(sw["tau_rbc"], sw["rbc_ghost_recall"], "o-", color="#c53030", lw=1.8, label="真 RBC Ghost 召回率")
    ax.plot(sw["tau_rbc"], sw["macro_f1"], "s--", color="#2f855a", lw=1.8, label="3类 WBC Macro-F1")
    ax2 = ax.twinx()
    ax2.bar(sw["tau_rbc"], sw["wbc_to_rbc_errors"], width=0.04, color="#718096", alpha=0.45, label="WBC误判RBC错例数")
    ax.axvline(cal["global_tau_rbc"], color="#2b6cb0", ls=":", lw=1.5, label=f"选定阈值 tau={cal['global_tau_rbc']:.2f}")
    ax.set_xlabel("RBC Decision Threshold tau_rbc")
    ax.set_ylabel("Rate / Macro-F1")
    ax2.set_ylabel("WBC->RBC Error Count", color="#4a5568")
    ax.set_title("C. 不对称 RBC 决策阈值敏感性扫描", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.2, frameon=True, loc="lower left")
    ax2.legend(fontsize=7.2, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_confusion_calibration_rbc.png", dpi=250)
    plt.close(fig)


def fig6_feature_importance_and_test_stability(metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.5), dpi=250)

    # Panel A: Top-15 LightGBM domain-invariant feature importances
    ax = axes[0]
    imp = pd.DataFrame(metrics["top20_lgbm_features"][:15])
    y = np.arange(len(imp))
    ax.barh(y, imp["importance"], color="#2b6cb0", alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(imp["feature"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("LightGBM Split Importance")
    ax.set_title("A. 域不变物理/形态核心特征重要性 Top-15", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Test predictions R5-R8 stacked bar chart
    ax = axes[1]
    runs = ["R5", "R6", "R7", "R8"]
    cls_order = ["neutrophil", "granulocyte_dim", "monocyte", "lymphocyte", "rbc"]
    ct_dict = metrics["test_counts_by_run_fine"]
    bottom = np.zeros(len(runs))
    for lbl in cls_order:
        vals = np.array([ct_dict.get(lbl, {}).get(r, 0) for r in runs], dtype=float)
        ax.bar(runs, vals, bottom=bottom, color=PALETTE[lbl], alpha=0.9, label=lbl)
        bottom += vals
    ax.set_ylabel("Test Cell Count (750 / Run)")
    ax.set_title("B. 测试集 R5–R8 最终集成预测类别分布稳定性", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_feature_importance_and_test_stability.png", dpi=250)
    plt.close(fig)


def _render_bf_with_contour(bf6: np.ndarray, bfm6: np.ndarray) -> np.ndarray:
    """Pick sharpest BF frame by Laplacian variance inside mask and overlay crisp green contour."""
    scores = []
    for f in range(6):
        g = bf6[f].astype(np.float32)
        m = bfm6[f] > 0
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        scores.append(float(lap[m].std()) if m.sum() >= 20 else -1.0)
    bf_idx = int(np.argmax(scores))
    g = bf6[bf_idx]
    m = (bfm6[bf_idx] > 0).astype(np.uint8)
    rgb = np.stack([g, g, g], axis=-1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(rgb, cnts, -1, (0, 220, 90), 1)
    return rgb


def fig7_real_cell_gallery_and_errors(v2: pd.DataFrame, oof: pd.DataFrame, df_feat: pd.DataFrame):
    """Real 96x96 cell pixel forensic gallery: 5 canonical archetypes + 5 discovery/error cases."""
    z = np.load(ROOT / "data" / "train" / "cells.npz")
    id_to_idx = {str(cid): i for i, cid in enumerate(z["cell_id"].astype(str))}
    bf, bfm = z["bf"], z["bf_mask"]
    fl, flm = z["fl"], z["fl_mask"]

    tr_f = df_feat[df_feat["split"] == "train"].merge(
        v2[["cell_id", "label", "macro_label", "cd14_clean", "cd16_clean", "mid_clean", "mid_resid", "mid_marker", "cd16_contam", "fl_sub_tag", "label_conf"]],
        on="cell_id", how="left",
    ).merge(oof[["cell_id", "pred_a6_macro", "y_v2_macro"]], on="cell_id", how="left")

    fig, axes = plt.subplots(2, 5, figsize=(15.0, 6.4), dpi=250)

    # Row 1: 5 Canonical Archetypes
    row1_specs = [
        ("neutrophil", tr_f[(tr_f.label == "neutrophil") & (tr_f.cd16_clean > 70) & (tr_f.run_code == "R1")].sort_values("gran_erode_k5", ascending=False).iloc[10]),
        ("granulocyte_dim (R4)", tr_f[(tr_f.label == "granulocyte_dim") & (tr_f.run_code == "R4")].sort_values("od_mean", ascending=False).iloc[8]),
        ("monocyte", tr_f[(tr_f.label == "monocyte") & (tr_f.cd14_clean > 110)].sort_values("nuc_solidity").iloc[25]),
        ("lymphocyte", tr_f[(tr_f.label == "lymphocyte") & (tr_f.cd14_clean < 3) & (tr_f.cd16_clean < 3) & (tr_f.od_mean > 0.12)].iloc[15]),
        ("rbc ghost", tr_f[(tr_f.label == "rbc") & (tr_f.od_mean < 0.01)].iloc[5]),
    ]
    for j, (tag, rec) in enumerate(row1_specs):
        idx = id_to_idx[rec["cell_id"]]
        rgb = _render_bf_with_contour(bf[idx], bfm[idx])
        ax = axes[0, j]
        ax.imshow(rgb)
        ax.set_title(
            f"{tag} | {rec['cell_id']}\ndiam={rec['diam_um']:.1f}µm OD={rec['od_mean']:.3f}\ngran={rec['gran_erode_k5']:.1f} nuc_sol={rec['nuc_solidity']:.2f}",
            fontsize=8.2, fontweight="bold",
        )
        ax.axis("off")

    # Row 2: Forensic Discoveries & Hardest OOF Error
    # 1) R3 CCR3 false positive monocyte (strong CD14 & raw CCR3 spillover)
    r3_ct = tr_f[(tr_f.run_code == "R3") & (tr_f.label == "monocyte") & (tr_f.mid_clean > 45)].iloc[0]
    # 2) R4 rescued CD56+ NK
    r4_nk = tr_f[(tr_f.run_code == "R4") & (tr_f.fl_sub_tag == "NK_CD56pos")].sort_values("mid_resid", ascending=False).iloc[0]
    # 3) R1 far-field neighbor contamination in ch2 (CD16)
    r1_nbr = tr_f[(tr_f.run_code == "R1") & (tr_f.cd16_contam == 1) & (tr_f.label == "lymphocyte")].iloc[0]
    # 4) High CD16 neutrophil with bright-center/dark-rim optical phase artifact
    neut_cp = tr_f[(tr_f.label == "neutrophil") & (tr_f.cd16_clean > 50) & (tr_f.od_core < tr_f.od_rim - 0.08)].iloc[0]
    # 5) Hardest OOF monocyte <-> lymphocyte / granulocyte boundary error
    err_pool = tr_f[(tr_f.pred_a6_macro != tr_f.y_v2_macro) & (tr_f.y_v2_macro == "monocyte")]
    hard_err = err_pool.iloc[0] if len(err_pool) > 0 else tr_f[tr_f.pred_a6_macro != tr_f.y_v2_macro].iloc[0]

    # Render Row 2 with appropriate modality (BF or FL false-color)
    # Panel (1,0): R3 ch1(CCR3) fluorescence crop showing monocyte spillover inside contour
    ax = axes[1, 0]
    i0 = id_to_idx[r3_ct["cell_id"]]
    fl_im0 = fl[i0, 1]
    ax.imshow(fl_im0, cmap="magma", vmin=0, vmax=max(80, int(fl_im0.max())))
    cnts, _ = cv2.findContours((flm[i0, 1] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        ax.plot(c[:, 0, 0], c[:, 0, 1], color="#00ff88", lw=1.0)
    ax.set_title(f"陷阱1: R3 CCR3串扰单核\n{r3_ct['cell_id']} CCR3={r3_ct['mid_clean']:.0f} CD14={r3_ct['cd14_clean']:.0f}", fontsize=8.1, fontweight="bold")
    ax.axis("off")

    # Panel (1,1): R4 ch1(CD56) real NK cell fluorescence
    ax = axes[1, 1]
    i1 = id_to_idx[r4_nk["cell_id"]]
    fl_im1 = fl[i1, 1]
    ax.imshow(fl_im1, cmap="viridis", vmin=0, vmax=max(60, int(fl_im1.max())))
    cnts, _ = cv2.findContours((flm[i1, 1] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        ax.plot(c[:, 0, 0], c[:, 0, 1], color="white", lw=1.0)
    ax.set_title(f"发现2: R4 残差真 NK 细胞\n{r4_nk['cell_id']} CD56残差=+{r4_nk['mid_resid']:.0f}", fontsize=8.1, fontweight="bold")
    ax.axis("off")

    # Panel (1,2): R1 ch2 far-field neighbor contamination
    ax = axes[1, 2]
    i2 = id_to_idx[r1_nbr["cell_id"]]
    fl_im2 = fl[i2, 2]
    ax.imshow(fl_im2, cmap="inferno", vmin=0, vmax=max(80, int(fl_im2.max())))
    cnts, _ = cv2.findContours((flm[i2, 2] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        ax.plot(c[:, 0, 0], c[:, 0, 1], color="#00e5ff", lw=1.0)
    ax.set_title(f"陷阱3: 远场近邻细胞溢光\n{r1_nbr['cell_id']} (中心淋巴外有亮邻细胞)", fontsize=8.1, fontweight="bold")
    ax.axis("off")

    # Panel (1,3): High-CD16 neutrophil with bright-center/dark-rim optical phase ring
    ax = axes[1, 3]
    i3 = id_to_idx[neut_cp["cell_id"]]
    ax.imshow(_render_bf_with_contour(bf[i3], bfm[i3]))
    ax.set_title(f"证伪4: 真中性粒亮心暗边\n{neut_cp['cell_id']} CD16={neut_cp['cd16_clean']:.0f} (非RBC!)", fontsize=8.1, fontweight="bold")
    ax.axis("off")

    # Panel (1,4): Hardest OOF monocyte misclassified boundary case
    ax = axes[1, 4]
    i4 = id_to_idx[hard_err["cell_id"]]
    ax.imshow(_render_bf_with_contour(bf[i4], bfm[i4]))
    ax.set_title(f"边界错例: {hard_err['cell_id']}\n真:{hard_err['y_v2_macro']} -> 预测:{hard_err['pred_a6_macro']}", fontsize=8.1, fontweight="bold", color="#c53030")
    ax.axis("off")

    fig.suptitle("96×96 明场与荧光细胞实拍样本（上行）及物理陷阱与 OOF 错例（下行）", fontsize=11.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.8, w_pad=0.6)
    fig.savefig(FIG_DIR / "fig7_real_cell_gallery_and_errors.png", dpi=250)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    v2 = pd.read_csv(OUT_DIR / "train_labels_v2_joint_em.csv", dtype={"cell_id": str})
    audit = json.loads((OUT_DIR / "labeling_audit.json").read_text(encoding="utf-8"))
    df_feat = pd.read_parquet(OUT_DIR / "features_all.parquet")
    metrics = json.loads((OUT_DIR / "metrics_and_ablation.json").read_text(encoding="utf-8"))
    oof = pd.read_parquet(OUT_DIR / "oof_predictions.parquet")

    fig1_crosstalk_and_halo(v2, audit)
    fig2_joint_em_taxonomy_and_r4(v2, audit)
    fig3_covariate_shift_r5_r8(df_feat, metrics)
    fig4_ablation_and_multiaxis_val(metrics)
    fig5_confusion_calibration_rbc(oof, metrics)
    fig6_feature_importance_and_test_stability(metrics)
    fig7_real_cell_gallery_and_errors(v2, oof, df_feat)
    print("Generated all 7 figures under figures/:")
    for p in sorted(FIG_DIR.glob("fig*.png")):
        print(f"  {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
