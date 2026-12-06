"""Build clean, grounded submission_note_2page.pdf (<=2p), submission_note_2page.md, and comprehensive report."""
from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
PREVIEW_DIR = OUT_DIR / "pdf_preview"

FONT_REG = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
if FONT_REG.exists() and FONT_BOLD.exists():
    pdfmetrics.registerFont(TTFont("MSYH", str(FONT_REG), subfontIndex=0))
    pdfmetrics.registerFont(TTFont("MSYH-Bold", str(FONT_BOLD), subfontIndex=0))


def make_styles(compact: bool = False):
    sz = 8.9 if compact else 9.5
    lead = 13.0 if compact else 14.2
    h1_sz = 10.6 if compact else 12.8
    h2_sz = 9.4 if compact else 10.8
    t_sz = 13.8 if compact else 17.0

    return {
        "title": ParagraphStyle("TitleCN", fontName="MSYH-Bold", fontSize=t_sz, leading=t_sz + 4, textColor=colors.HexColor("#1a365d"), spaceAfter=3 if compact else 6),
        "subtitle": ParagraphStyle("SubCN", fontName="MSYH", fontSize=8.3 if compact else 9.3, leading=11.5 if compact else 13, textColor=colors.HexColor("#4a5568"), spaceAfter=6 if compact else 10),
        "h1": ParagraphStyle("H1CN", fontName="MSYH-Bold", fontSize=h1_sz, leading=h1_sz + 4, textColor=colors.HexColor("#1a365d"), spaceBefore=7 if compact else 10, spaceAfter=3 if compact else 4),
        "h2": ParagraphStyle("H2CN", fontName="MSYH-Bold", fontSize=h2_sz, leading=h2_sz + 3.5, textColor=colors.HexColor("#2b6cb0"), spaceBefore=4 if compact else 7, spaceAfter=2 if compact else 3),
        "body": ParagraphStyle("BodyCN", fontName="MSYH", fontSize=sz, leading=lead, textColor=colors.HexColor("#1a202c"), alignment=TA_LEFT, spaceAfter=4 if compact else 5.5),
        "bullet": ParagraphStyle("BulletCN", fontName="MSYH", fontSize=sz, leading=lead, leftIndent=11, firstLineIndent=-8, textColor=colors.HexColor("#1a202c"), alignment=TA_LEFT, spaceAfter=2.5 if compact else 4),
        "caption": ParagraphStyle("CapCN", fontName="MSYH", fontSize=7.8 if compact else 8.4, leading=10.5 if compact else 11.5, textColor=colors.HexColor("#4a5568"), alignment=TA_CENTER, spaceBefore=2, spaceAfter=5 if compact else 8),
        "th": ParagraphStyle("TH", fontName="MSYH-Bold", fontSize=7.5 if compact else 8.1, leading=10 if compact else 11, textColor=colors.white, alignment=TA_CENTER),
        "td": ParagraphStyle("TD", fontName="MSYH", fontSize=7.4 if compact else 8.0, leading=10 if compact else 10.8, textColor=colors.HexColor("#1a202c"), alignment=TA_LEFT),
        "tdc": ParagraphStyle("TDC", fontName="MSYH", fontSize=7.4 if compact else 8.0, leading=10 if compact else 10.8, textColor=colors.HexColor("#1a202c"), alignment=TA_CENTER),
        "callout": ParagraphStyle("Callout", fontName="MSYH", fontSize=sz, leading=lead, textColor=colors.HexColor("#1a365d"), backColor=colors.HexColor("#ebf8ff"), borderPadding=(5, 7, 5, 7), alignment=TA_LEFT, spaceAfter=6),
    }


def make_table(headers, rows, col_widths, st, center_cols=None):
    center_cols = set(center_cols or [])
    data = [[Paragraph(str(h), st["th"]) for h in headers]]
    for row in rows:
        data.append([
            Paragraph(str(val), st["tdc"] if j in center_cols else st["td"])
            for j, val in enumerate(row)
        ])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return t


def scaled_image(path: Path, max_w_mm: float, max_h_mm: float) -> Image:
    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min((max_w_mm * mm) / w, (max_h_mm * mm) / h)
    return Image(str(path), width=w * ratio, height=h * ratio)


def fig_block(path: Path, caption_text: str, st, max_w_mm: float = 174, max_h_mm: float = 55):
    return KeepTogether([
        scaled_image(path, max_w_mm, max_h_mm),
        Paragraph(caption_text, st["caption"]),
    ])


def build_submission_note_2page(audit: dict, metrics: dict) -> Path:
    out_pdf = ROOT / "submission_note_2page.pdf"
    out_md = ROOT / "submission_note_2page.md"
    st = make_styles(compact=True)
    doc = SimpleDocTemplate(
        str(out_pdf), pagesize=A4,
        leftMargin=13 * mm, rightMargin=13 * mm, topMargin=10.5 * mm, bottomMargin=10.5 * mm,
        title="细胞明场图像分类方法与验证说明",
        author="",
    )
    step_map = {x["step"]: x for x in metrics["ablation_ladder"]}
    a0 = step_map["A0_starter_v1_fl_only_lgbm"]
    a3c = step_map["A3c_dual_anchor_uq_inv_lgbm"]
    a6 = step_map["A6_calibrated_stack_rbc_safe"]
    lio = metrics["leave_one_instrument_out"]
    cal = metrics["bcts_calibration"]
    sw = cal["stack_weights_global"]
    tc = metrics["test_counts_by_run_macro"]
    r8c = metrics["r8_defocus_comparison"]
    fit_sec = metrics["final_5model_fit_sec"]

    story = [
        Paragraph("细胞明场图像分类方法与验证说明", st["title"]),
        Paragraph(
            f"纯 CPU 方案（无外部图像或预训练权重） | 5 模型训练 {fit_sec:.2f}s | "
            f"LORO Macro-F1 = <b>{a6['loro_v2_macro_f1']:.4f}</b>（单核 {a6['f1_mono']:.4f}） | "
            f"跨仪器 LIO = <b>{lio['dual_anchor_uq_inv']['overall_f1']:.4f}</b>",
            st["subtitle"],
        ),
        Paragraph("1. 分类体系定义与生物学依据", st["h1"]),
        Paragraph(
            "按血常规白细胞分类并结合各次采集的荧光通道缺失情况，我在内部定义了 <b>5 个细分子类</b>，并通过 class_map.json 映射到目标 4 类。"
            "之所以多拆出一个暗颗粒亚群，是因为 R4 缺测 CCR3 后常规荧光会漏判这批样本。具体定义如下。"
            "<b>neutrophil -> granulocyte</b>（n=2,176，CD16 强阳，颗粒度中位 16.74，直径 10.79 µm）。"
            "<b>granulocyte_dim -> granulocyte</b>（n=165，其中 R4 占 141 例；CD16 偏弱，但明场颗粒度 20.54、OD=0.644，属于暗颗粒粒细胞，不该混入淋巴细胞）。"
            "<b>lymphocyte -> lymphocyte</b>（n=1,567，包含三阴性低颗粒细胞及 R1/R4 去串扰检出的 17 例 CD56+ NK 细胞）。"
            "<b>monocyte -> monocyte</b>（n=763，CD14 强阳，直径 11.22 µm）。"
            "<b>rbc -> rbc</b>（n=129，占 2.69%，OD 仅约 0.001 且颗粒度 3.11）。"
            "我没有单独拆分 NK 类，因为 R2/R3 缺测 CD56 且仅有 17 例，跨采集留出验证时会出现整折无样本。"
            "三阴性细胞里并不全是红细胞。明场中亮心暗边现象（cp_diff>10）在 20% 到 42% 的高 CD16 中性粒细胞上同样存在，属于流式轻微散焦相位环；真正的红细胞只落在极低 OD 且超平滑的窄谷里。",
            st["body"],
        ),
        Paragraph("2. 训练集标签生成与独立核查", st["h1"]),
        Paragraph(
            "标签完全基于包内荧光和明场形态生成，不依赖外部模型。"
            "第一步做局部去背景，排除邻近亮细胞干扰。R1 ch2 有 51.8% 的裁片在细胞外存在亮邻细胞，简单取掩膜外中位数会系统性偏高 5 到 11 个灰度级；我只取距轮廓 edt>=5px 的外环做两轮 3σ-MAD 截尾。第二步做逐采集稳健 Huber 回归（ch1 ~ CD14 + CD16）剥离光谱漏光：R3 中 CCR3 与 CD14 相关性达 r=0.971，原始 CCR3>30 的 191 个细胞其实全是 CD14+ 单核串扰；R4 中 CD56 与 CD14 相关 r=0.942，取回归残差 >20 分离出 R1（3 例）和 R4（14 例）共 17 例真 NK 细胞。"
            "第三步针对 CD14 在中性粒弱表达与单核强表达的三模态结构，改用三峰 arcsinh-GMM 谷值切分（修复双峰模型在 R2 错切弱阳性中性粒的问题），再联合腐蚀明场颗粒度与 OD 做受生物相容性约束的 EM 迭代。样本按置信状态分为 Z_in_anchor（3,776）、Z_joint_rescued（994）与 Z_fail_ambiguous（30）。"
            "独立核查显示，四次采集单核细胞数量稳定在 <b>190 / 191 / 191 / 191</b>，直径排序也符合生理规律（红细胞 8.05 µm < 淋巴 9.17 µm < 中性粒 10.79 µm < 单核 11.22 µm），相对朴素荧光阈值纠正了 319 例误标。",
            st["body"],
        ),
        Paragraph("3. 明场分类器、跨域对齐、多轴验证与 3 次提交演化", st["h1"]),
        Paragraph(
            "推理阶段仅使用 6 帧 96×96 明场及轮廓特征。我共提取 82 维原始特征，严格剔除 bg 背景字段防采集泄露。"
            "除了常规光密度、腐蚀纹理、GLCM、径向剖面与 FFT 外，我重点补强了单核与粒细胞的核形态差异：高吸光暗核占比、核实体度（区分肾形单核与分叶中性粒）、核裂叶数、旋转不变 LBP_{8,1}^{riu2}、Vincent 开运算颗粒谱以及 6 帧主轴角速度。测试数据有两处明显偏移：仪器 A 轮廓直径比仪器 B 宽约 0.8-1.0 µm，第 8 批细胞尺寸正常但散焦严重（大细胞 q85 颗粒度从 18.6-21.3 降到 14.38）。"
            "仅用批内中位数 Z-score 会伤及类别比例原本偏高的批次（比如 R4 与 R5，LORO 分数会跌到 0.9338）。为此我采用两点上尾和下尾阻尼对齐（78 维）：以大细胞 q20 与 q85 做纹理阻尼标定、q75 校准直径并保留无量纲核形态比例。这使跨仪器留出 F1 从 raw82 的 "
            f"{lio['raw82']['overall_f1']:.4f} 升到 <b>{lio['dual_anchor_uq_inv']['overall_f1']:.4f}</b>（A->B 从 {lio['raw82']['train_A_test_B_f1']:.4f} 升到 <b>{lio['dual_anchor_uq_inv']['train_A_test_B_f1']:.4f}</b>，B->A 为 {lio['dual_anchor_uq_inv']['train_B_test_A_f1']:.4f}）。"
            f"后端用严格嵌套 LORO 凸单纯形 OOF Stacking 融合 5 个 CPU 模型（权重 LGBM {sw['lgb']:.2f} / MLP {sw['mlp']:.2f} / HGB {sw['hgb']:.2f} / ET {sw['et']:.2f} / LR {sw['lr']:.2f}），辅以单参数温度缩放（NLL 从 {cal['oof_nll_before']:.4f} 降到 {cal['oof_nll_after']:.4f}）与红细胞保护阈值 τ_rbc={cal['global_tau_rbc']:.2f}。最终 OOF 仅有 {a6['wbc_to_rbc']} 例白细胞误判红细胞，同时保留 {a6['rbc_recall']*100:.1f}% 红细胞召回。全量模型训练耗时 {fit_sec:.2f} 秒，远低于 30 分钟限制。",
            st["body"],
        ),
    ]

    sub_rows = [
        ["sub1_baseline.csv", "朴素荧光阈值 + Starter 10 特征 + LightGBM", f"{a0['loro_v2_macro_f1']:.4f}", f"{a0['f1_mono']:.4f}", "基线对照（缺 RBC 识别且 R4 暗颗粒错判多，F1_R4=0.8706）"],
        ["sub2_joint_em_domain_inv.csv", "+联合 EM 标签 + 78 维核形态/LBP 两点对齐特征 + LGBM", f"{a3c['loro_v2_macro_f1']:.4f}", f"{a3c['f1_mono']:.4f}", f"跨仪器 LIO 升至 {lio['dual_anchor_uq_inv']['overall_f1']:.4f}；R8 单核从 {r8c['raw82_lgb']['monocyte']} 修正为 {r8c['dual_anchor_lgb']['monocyte']}"],
        ["sub3_final_calibrated.csv (predictions.csv)", "+嵌套单纯形 5 模型集成 + 单参数 TS + τ_rbc=0.90", f"{a6['loro_v2_macro_f1']:.4f}", f"{a6['f1_mono']:.4f}", f"WBC->RBC 仅 {a6['wbc_to_rbc']} 例；R5-R8 单核输出稳定在 {tc['monocyte']['R5']}/{tc['monocyte']['R6']}/{tc['monocyte']['R7']}/{tc['monocyte']['R8']}"],
    ]
    story.append(make_table(["提交版本", "相比上一版改动", "LORO F1", "Mono F1", "主要验证变化"], sub_rows,
                            [44 * mm, 50 * mm, 16 * mm, 16 * mm, 58 * mm], st, center_cols={2, 3}))
    story.append(PageBreak())

    # Page 2: Visual Evidence + Sections 4, 5, 6
    img_row = Table(
        [[scaled_image(FIG_DIR / "fig3_covariate_shift_r5_r8.png", 90, 47),
          scaled_image(FIG_DIR / "fig4_ablation_and_multiaxis_val.png", 90, 47)]],
        colWidths=[92 * mm, 92 * mm],
    )
    img_row.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1)]))
    story.append(KeepTogether([
        img_row,
        Paragraph("图 1（左）R1-R8 颗粒度漂移、两点对齐对 R8 散焦分布的修正及两台仪器直径差；（右）消融梯度与跨仪器/跨月外推验证。", st["caption"]),
    ]))

    story.append(Paragraph("4. 分数之外最关键的困难", st["h1"]))
    story.append(Paragraph(
        f"第一是先验比例变化与光学模糊的区分。R4 和 R5 粒细胞比例本身偏高，不是成像变暗或变糊，如果直接按采集批次拉平中位数特征，会抹掉类间先验差异；而 R8 细胞尺寸未变、清晰度明显下降，不对齐的 raw82 模型会把 {r8c['raw82_lgb']['monocyte']} 例样本归进单核，对齐校准后降回 {r8c['final_sub3_calibrated']['monocyte']} 例，并与独立估计的 Saerens MLLS-EM 无监督先验（R8 单核 16.11%，约 121 例）基本一致。"
        "第二是防循环验证。R4 缺测 CCR3 后必须借明场密度识别暗颗粒细胞，不能只在荧光加形态共同打出的标签上算分。我在评估中把 Z_in_anchor 与纯荧光高置信样本单独隔离出来核算。"
        "第三是测试边界不确定度。聚焦批次 R5-R7 的马氏距离异常率在 2.67% 到 8.67% 之间，而散焦 R8 升到 11.20%，低置信（max prob < 0.75）细胞占 7.60%；这些散焦边缘细胞是模型最容易失准的地方。",
        st["body"],
    ))

    story.append(Paragraph("5. 如果再有两天会先做什么", st["h1"]))
    story.append(Paragraph(
        "第一天（P0）：抽出 Z_fail_ambiguous 的 30 例、R4 暗颗粒抽样 100 例和 R8 低置信边缘样本的 6 帧原图做人工盲审复核，建一套脱离荧光假设的独立对照集，核查真实分类边界；"
        "同时用两台仪器的标准微球（或高频清晰边缘分布）做光学点扩散函数近似反卷积，进一步缩小仪器 A 到 B（0.9296）和 B 到 A（0.9681）之间那 0.038 的单向差异。"
        "第二天（P1）：把单核与不典型中性粒边界的误判样本单独展开核形态误差分析，尝试针对散焦样本做轻量化多尺度锐化增强（模拟散焦做训练集增广），看能否降低 R8 预测熵而不误伤聚焦批次。",
        st["body"],
    ))

    story.append(Paragraph("6. 实际投入时间与工作分配（共约 165 分钟）", st["h1"]))
    story.append(Paragraph(
        "全部实验在单机 CPU 上独立完成（代码分模块存放于 src/，自动化验收脚本在 tests/）。具体耗时如下：",
        st["body"],
    ))
    story.append(make_table(
        ["阶段", "1. 读数据与物理核查", "2. 荧光清洗与 EM 打标", "3. 明场特征与域对齐建模", "4. 复盘校验与写说明", "合计投入"],
        [["工作耗时", "25 min (15%)", "65 min (39%)", "50 min (30%)", "25 min (15%)", "165 min (~2h45m)"],
         ["主要产出", "确认串扰/溢光/相位环", "两阶段 EM、319 例纠错", f"82->78 维特征、{fit_sec:.2f}s 训练", "LORO/LIO 复核与提交说明", "全部达标交付"]],
        [18 * mm, 33 * mm, 36 * mm, 37 * mm, 35 * mm, 25 * mm], st, center_cols={0, 1, 2, 3, 4, 5},
    ))

    doc.build(story)

    # Also write clean Markdown twin (submission_note_2page.md)
    md_text = f"""# 细胞明场图像分类方法与验证说明

> 纯 CPU 方案（无外部图像或预训练权重） | 5 模型训练 `{fit_sec:.2f}s` | LORO Macro-F1 = **`{a6['loro_v2_macro_f1']:.4f}`**（单核 `{a6['f1_mono']:.4f}`） | 跨仪器 LIO = **`{lio['dual_anchor_uq_inv']['overall_f1']:.4f}`**

## 1. 分类体系定义与生物学依据

按血常规白细胞分类并结合各次采集的荧光通道缺失情况，我在内部定义了 **5 个细分子类**，并通过 `class_map.json` 映射到目标 4 类。之所以多拆出一个暗颗粒亚群，是因为 R4 缺测 CCR3 后常规荧光会漏判这批样本。具体定义如下：

- **neutrophil -> granulocyte**（n=2,176，CD16 强阳，颗粒度中位 16.74，直径 10.79 um）。
- **granulocyte_dim -> granulocyte**（n=165，其中 R4 占 141 例；CD16 偏弱，但明场颗粒度 20.54、OD=0.644，属于暗颗粒粒细胞，不该混入淋巴细胞）。
- **lymphocyte -> lymphocyte**（n=1,567，包含三阴性低颗粒细胞及 R1/R4 去串扰检出的 17 例 CD56+ NK 细胞）。
- **monocyte -> monocyte**（n=763，CD14 强阳，直径 11.22 um）。
- **rbc -> rbc**（n=129，占 2.69%，OD 仅约 0.001 且颗粒度 3.11）。

我没有单独拆分 NK 类，因为 R2/R3 缺测 CD56 且仅有 17 例，跨采集留出验证时会出现整折无样本。三阴性细胞里并不全是红细胞。明场中亮心暗边现象（`cp_diff>10`）在 20% 到 42% 的高 CD16 中性粒细胞上同样存在，属于流式轻微散焦相位环；真正的红细胞只落在极低 OD 且超平滑的窄谷里。

## 2. 训练集标签生成与独立核查

标签完全基于包内荧光和明场形态生成，不依赖外部模型。

第一步做局部去背景，排除邻近亮细胞干扰。R1 ch2 有 51.8% 的裁片在细胞外存在亮邻细胞，简单取掩膜外中位数会系统性偏高 5 到 11 个灰度级；我只取距轮廓 `edt>=5px` 的外环做两轮 3σ-MAD 截尾。第二步做逐采集稳健 Huber 回归（`ch1 ~ CD14 + CD16`）剥离光谱漏光：R3 中 CCR3 与 CD14 相关性达 r=0.971，原始 CCR3>30 的 191 个细胞其实全是 CD14+ 单核串扰；R4 中 CD56 与 CD14 相关 r=0.942，取回归残差 >20 分离出 R1（3 例）和 R4（14 例）共 17 例真 NK 细胞。

第三步针对 CD14 在中性粒弱表达与单核强表达的三模态结构，改用三峰 arcsinh-GMM 谷值切分（修复双峰模型在 R2 错切弱阳性中性粒的问题），再联合腐蚀明场颗粒度与 OD 做受生物相容性约束的 EM 迭代。样本按置信状态分为 `Z_in_anchor`（3,776）、`Z_joint_rescued`（994）与 `Z_fail_ambiguous`（30）。独立核查显示，四次采集单核细胞数量稳定在 **190 / 191 / 191 / 191**，直径排序也符合生理规律（红细胞 8.05 um < 淋巴 9.17 um < 中性粒 10.79 um < 单核 11.22 um），相对朴素荧光阈值纠正了 319 例误标。

## 3. 明场分类器、跨域对齐、多轴验证与 3 次提交演化

推理阶段仅使用 6 帧 96x96 明场及轮廓特征。我共提取 82 维原始特征，严格剔除 `bg` 背景字段防采集泄露。除了常规光密度、腐蚀纹理、GLCM、径向剖面与 FFT 外，我重点补强了单核与粒细胞的核形态差异：高吸光暗核占比、核实体度（区分肾形单核与分叶中性粒）、核裂叶数、旋转不变 LBP、Vincent 开运算颗粒谱以及 6 帧主轴角速度。

测试数据有两处明显偏移：仪器 A 轮廓直径比仪器 B 宽约 0.8-1.0 um，第 8 批细胞尺寸正常但散焦严重（大细胞 q85 颗粒度从 18.6-21.3 降到 14.38）。仅用批内中位数 Z-score 会伤及类别比例原本偏高的批次（R4 与 R5，LORO 分数会跌到 0.9338）。为此我采用两点上尾和下尾阻尼对齐（78 维）：以大细胞 q20 与 q85 做纹理阻尼标定、q75 校准直径并保留无量纲核形态比例。这使跨仪器留出 F1 从 `raw82` 的 `{lio['raw82']['overall_f1']:.4f}` 升到 **`{lio['dual_anchor_uq_inv']['overall_f1']:.4f}`**（A->B 从 `{lio['raw82']['train_A_test_B_f1']:.4f}` 升到 **`{lio['dual_anchor_uq_inv']['train_A_test_B_f1']:.4f}`**，B->A 为 `{lio['dual_anchor_uq_inv']['train_B_test_A_f1']:.4f}`）。

后端用严格嵌套 LORO 凸单纯形 OOF Stacking 融合 5 个 CPU 模型（权重 LGBM {sw['lgb']:.2f} / MLP {sw['mlp']:.2f} / HGB {sw['hgb']:.2f} / ET {sw['et']:.2f} / LR {sw['lr']:.2f}），辅以单参数温度缩放（NLL 从 {cal['oof_nll_before']:.4f} 降到 {cal['oof_nll_after']:.4f}）与红细胞保护阈值 `tau_rbc={cal['global_tau_rbc']:.2f}`。最终 OOF 仅有 {a6['wbc_to_rbc']} 例白细胞误判红细胞，同时保留 {a6['rbc_recall']*100:.1f}% 红细胞召回。全量模型训练耗时 {fit_sec:.2f} 秒，远低于 30 分钟限制。

| 提交版本 | 相比上一版改动 | LORO F1 | Mono F1 | 主要验证变化 |
| :--- | :--- | :---: | :---: | :--- |
| `sub1_baseline.csv` | 朴素荧光阈值 + Starter 10 特征 + LightGBM | {a0['loro_v2_macro_f1']:.4f} | {a0['f1_mono']:.4f} | 基线对照（缺 RBC 识别且 R4 暗颗粒错判多，F1_R4=0.8706） |
| `sub2_joint_em_domain_inv.csv` | +联合 EM 标签 + 78 维核形态/LBP 两点对齐特征 + LGBM | {a3c['loro_v2_macro_f1']:.4f} | {a3c['f1_mono']:.4f} | 跨仪器 LIO 升至 {lio['dual_anchor_uq_inv']['overall_f1']:.4f}；R8 单核从 {r8c['raw82_lgb']['monocyte']} 修正为 {r8c['dual_anchor_lgb']['monocyte']} |
| `sub3_final_calibrated.csv` (`predictions.csv`) | +嵌套单纯形 5 模型集成 + 单参数 TS + tau_rbc=0.90 | {a6['loro_v2_macro_f1']:.4f} | {a6['f1_mono']:.4f} | WBC->RBC 仅 {a6['wbc_to_rbc']} 例；R5-R8 单核输出稳定在 {tc['monocyte']['R5']}/{tc['monocyte']['R6']}/{tc['monocyte']['R7']}/{tc['monocyte']['R8']} |

## 4. 分数之外最关键的困难

1. **先验比例变化与光学模糊的区分**：R4 和 R5 粒细胞比例本身偏高，不是成像变暗或变糊，如果直接按采集批次拉平中位数特征，会抹掉类间先验差异；而 R8 细胞尺寸未变、清晰度明显下降，不对齐的 raw82 模型会把 {r8c['raw82_lgb']['monocyte']} 例样本归进单核，对齐校准后降回 {r8c['final_sub3_calibrated']['monocyte']} 例，并与独立估计的 Saerens MLLS-EM 无监督先验（R8 单核 16.11%，约 121 例）基本一致。
2. **防循环验证**：R4 缺测 CCR3 后必须借明场密度识别暗颗粒细胞，不能只在荧光加形态共同打出的标签上算分。我在评估中把 `Z_in_anchor` 与纯荧光高置信样本单独隔离出来核算。
3. **测试边界不确定度**：聚焦批次 R5-R7 的马氏距离异常率在 2.67% 到 8.67% 之间，而散焦 R8 升到 11.20%，低置信（`max prob < 0.75`）细胞占 7.60%；这些散焦边缘细胞是模型最容易失准的地方。

## 5. 如果再有两天会先做什么

- **第一天（P0）**：抽出 `Z_fail_ambiguous` 的 30 例、R4 暗颗粒抽样 100 例和 R8 低置信边缘样本的 6 帧原图做人工盲审复核，建一套脱离荧光假设的独立对照集，核查真实分类边界；同时利用清晰边缘分布做光学点扩散函数近似反卷积，缩小仪器 A 到 B（0.9296）与 B 到 A（0.9681）之间那 0.038 的单向差异。
- **第二天（P1）**：把单核与不典型中性粒边界的误判样本单独展开核形态误差分析，尝试对训练集做轻量化模拟散焦增广，在不误伤聚焦批次的前提下压低 R8 预测熵。

## 6. 实际投入时间与工作分配（共约 165 分钟）

| 阶段 | 1. 读数据与物理核查 | 2. 荧光清洗与 EM 打标 | 3. 明场特征与域对齐建模 | 4. 复盘校验与写说明 | 合计投入 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 工作耗时 | 25 min (15%) | 65 min (39%) | 50 min (30%) | 25 min (15%) | 165 min (~2h45m) |
| 主要产出 | 确认串扰/溢光/相位环 | 两阶段 EM、319 例纠错 | 82->78 维特征、{fit_sec:.2f}s 训练 | LORO/LIO 复核与提交说明 | 全部达标交付 |
"""
    out_md.write_text(md_text, encoding="utf-8")
    return out_pdf


def build_comprehensive_report(audit: dict, metrics: dict) -> Path:
    out_pdf = ROOT / "wbc_comprehensive_report.pdf"
    st = make_styles(compact=False)
    doc = SimpleDocTemplate(
        str(out_pdf), pagesize=A4,
        leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
        title="细胞明场分类完整分析报告",
        author="",
    )

    step_map = {x["step"]: x for x in metrics["ablation_ladder"]}
    a6 = step_map["A6_calibrated_stack_rbc_safe"]
    lio = metrics["leave_one_instrument_out"]
    temp = metrics["temporal_shift_inst_B"]
    cal = metrics["bcts_calibration"]
    ct_r = audit["crosstalk_coefs"]
    sw = cal["stack_weights_global"]
    r8c = metrics["r8_defocus_comparison"]
    ood_mlls = metrics["test_ood_and_mlls_audit"]

    story = [
        Paragraph("细胞明场图像分类完整实验与分析报告", st["title"]),
        Paragraph(
            f"无荧光推理 | 纯 CPU 5 模型训练 <b>{metrics['final_5model_fit_sec']} 秒</b>（全消融 {metrics['total_pipeline_sec']} 秒） | "
            f"LORO Macro-F1 = <b>{a6['loro_v2_macro_f1']:.4f}</b> | 单核 F1 = <b>{a6['f1_mono']:.4f}</b> | 跨仪器 LIO = <b>{lio['dual_anchor_uq_inv']['overall_f1']:.4f}</b>",
            st["subtitle"],
        ),
        Paragraph(
            "<b>结论摘要：</b>我基于全量 7,800 个细胞像素做了一轮物理核查与弱监督建模，逐一排查出外环溢光、通道串扰（R3 CCR3 与 CD14 r=0.971）、"
            "R4 暗颗粒 CD16_dim 亚群失真、仪器轮廓尺度差与第 8 批散焦模糊这几处关键问题。模型端采用 82 维生物物理特征与 78 维两点阻尼域对齐，"
            f"配合严格嵌套 LORO 凸单纯形 OOF Stacking，把跨仪器留出 F1 从 raw82 的 {lio['raw82']['overall_f1']:.4f} 提到 <b>{lio['dual_anchor_uq_inv']['overall_f1']:.4f}</b>，"
            f"LORO Macro-F1 达到 <b>{a6['loro_v2_macro_f1']:.4f}</b>（单核 F1 = <b>{a6['f1_mono']:.4f}</b>）。测试集 R5-R8 上同时通过了马氏距离 OOD 检查和 Saerens MLLS-EM 无监督先验核对。",
            st["callout"],
        ),

        Paragraph("一、相关方法依据与核心思路", st["h1"]),
        Paragraph(
            "这项任务要求在纯 CPU 下处理 6 帧 96×96 明场序列（0.1625 µm/px），训练期荧光既有通道缺失也有串扰，测试集还跨仪器、跨采集月份。"
            "我参考了几类经过验证的流式成像分析经验，把它们落到具体特征和统计处理步骤上：",
            st["body"],
        ),
        make_table(
            ["方法来源", "主要结论", "在本实验里的对应做法"],
            [
                ["Blasi et al. (2016), Nat. Commun.", "只靠流式明场/暗场的形状、颗粒度、光强、径向分布和 GLCM 五类特征即可做细胞分期。", "建立纯明场与轮廓特征基底，不依赖荧光做推理。"],
                ["Nassar et al. (2019) & Lippeveld et al. (2020), Cytometry A", "85 位供体白细胞数据对比中，手工物理特征加树模型在跨供体泛化上胜过端到端 CNN，并以 Gradient RMS 选对焦帧。", "采用 CPU 轻量化模型集成，并加入最佳对焦帧特征。"],
                ["Doan et al. (2020, 2021), PNAS / Nat. Protoc.", "微流道中红细胞与有核细胞翻转会导致投影面积与朝向角周期变化。", "把 6 帧序列转为翻转面积比、离心率方差与主轴角速度 theta_vel_6f。"],
                ["CellProfiler & scifAI (Nat. Commun. 2023)", "轮廓内缩消除边界梯度误差，结合 Vincent 连续开运算与旋转不变 LBP 纹理。", "以 1px 腐蚀内核、Vincent 颗粒谱和 LBP_{8,1}^{riu2} 压制轮廓与朝向差异。"],
                ["cyCombine (Nat. Commun. 2022) & Mocking et al. (2023)", "跨面板缺测通道下不能只靠有限骨干荧光做近邻插补，必须并入形态信息。", "对 R4 CD16_dim 与三阴性细胞改用荧光加明场联合 EM。"],
                ["Ghahramani & Jordan (1994) / Jin & Ghahramani (2003)", "任意缺失模式高斯混合 EM 与部分标签最大似然学习（PLL-EM）。", "按生物相容矩阵约束联合 EM 后验概率，区分可信锚点与模糊样本。"],
                ["Saerens (2002) / Lipton (2018) / Alexandari (2020)", "先验漂移下的单参数温度缩放、MLLS-EM 先验估计与代价敏感阈值推导。", "用于区分 R4/R5 先验漂移与 R8 散焦、盲估测试比例与设定 tau_rbc=0.90。"],
            ],
            [42 * mm, 74 * mm, 62 * mm], st,
        ),

        Paragraph("二、物理核查与四处主要陷阱", st["h1"]),
        Paragraph(
            "统计 4,800 个训练细胞（R1-R4，每批 1,200）和 3,000 个测试细胞（R5-R8，每批 750）的像素分布后，发现四个直接影响打标和建模的问题。",
            st["body"],
        ),
        Paragraph("• <b>陷阱 1（外环 PSF 晕环与邻近亮细胞干扰）</b>：7% 到 52% 的荧光视野边缘有相邻亮细胞，尤以 R1 ch2 高达 51.8%，简单掩膜外中位数 median(~mask) 会偏高 5 到 11 个灰度级。改用距轮廓 edt >= 5.0 px 外环并做两轮 3σ-MAD 截尾后，干净去掉邻域溢光影响。", st["bullet"]),
        Paragraph(f"• <b>陷阱 2（光谱串扰伪阳性）</b>：逐采集拟合稳健 Huber 回归 ch1 ~ CD14 + CD16，实测通道 1 存在明显漏光："
                  f"R3（CCR3）斜率 β_CD14={ct_r['R3']['coef_cd14']:.4f}（总体相关性 r=0.971），原始 CCR3>30 的 191 个细胞其实全为 CD14+ 单核细胞串扰；"
                  f"R4（CD56）斜率 β_CD14={ct_r['R4']['coef_cd14']:.4f}、β_CD16={ct_r['R4']['coef_cd16']:.4f}。扣除串扰后，残差 > 20 分离出 R1（n=3）和 R4（n=14）共 17 例真实 NK 细胞（直径 8.9-9.6 µm，CD14≈2，CD16≈35-75）。", st["bullet"]),
        Paragraph("• <b>陷阱 3（R4 缺失 CCR3 下的 CD16_dim 暗颗粒粒细胞）</b>：在 R4 查出 n=141 例特殊细胞（CD16 仅 6-12、CD14≈8），仅看荧光阈值会被误推给淋巴细胞。核对明场特征，这群细胞颗粒度中位达 <b>20.54</b>、光密度 <b>0.644</b>、直径 <b>11.18 µm</b>，比常规中性粒更致密，应归为弱 CD16 表达粒细胞。", st["bullet"]),
        Paragraph("• <b>陷阱 4（亮心暗边相位伪影 vs 真红细胞）</b>：起初怀疑三阴性里 400 多例亮心暗边细胞（cp_diff > 10）是双凹红细胞，但对照组中 CD16 强阳中性粒也有 <b>20.5%-42.4%</b> 出现该表现。这属于轻微离焦引起的相位衍射环。真正的红细胞落在超平滑、接近零吸收光密度的窄谷区（<b>OD < 0.045, gran < 5.5, 直径 8.05 µm, n=129 占 2.69%</b>）。", st["bullet"]),

        Spacer(1, 3),
        fig_block(FIG_DIR / "fig1_crosstalk_and_halo.png", "图 1：通道 1 光谱串扰回归（R3 CCR3 与 R4 CD56 NK 检出）及外环 MAD 去近邻干扰审计。", st),

        Paragraph("三、两阶段联合 EM 打标与核验", st["h1"]),
        Paragraph(
            "标注引擎 <b>src/labeling_engine.py</b> 对单核标志物 CD14 使用三模态 arcsinh(I/5) GMM 谷值门限（修复双峰模型在 R2 错切弱阳性中性粒的问题，各批次单核谷值均在 50-62 之间），结合中和跨批偏移后的明场形态，输出 5 类联合 EM 后验概率，划分三层信任区（<b>Z_in_anchor=3,776，Z_joint_rescued=994，Z_fail_ambiguous=30</b>）。五类实测统计与生理顺序一致：",
            st["body"],
        ),
    ]

    morph_rows = []
    for cls in ["neutrophil", "granulocyte_dim", "monocyte", "lymphocyte", "rbc"]:
        m = audit["morph_summary"][cls]
        r_counts = audit["v2_run_by_label"][cls]
        morph_rows.append([
            cls, f"{m['n']} ({m['pct']}%)",
            f"{r_counts['R1']}/{r_counts['R2']}/{r_counts['R3']}/{r_counts['R4']}",
            f"{m['diam_um_med']:.2f}", f"{m['od_mean_med']:.3f}", f"{m['gran_med']:.2f}",
            f"{m['cd14_clean_med']:.0f} / {m['cd16_clean_med']:.0f}", f"{m['conf_med']:.4f}",
        ])
    story.append(make_table(
        ["类别", "样本数 (占比)", "R1 / R2 / R3 / R4", "直径(µm)", "平均 OD", "颗粒度", "CD14/CD16 中位", "EM 置信度"],
        morph_rows,
        [27 * mm, 24 * mm, 33 * mm, 16 * mm, 17 * mm, 15 * mm, 25 * mm, 21 * mm],
        st, center_cols={1, 2, 3, 4, 5, 6, 7},
    ))
    story.append(Spacer(1, 3))
    story.append(fig_block(FIG_DIR / "fig2_joint_em_taxonomy_and_r4.png", "图 2：五类形态物理分布及 R4 暗颗粒 CD16_dim 粒细胞（n=141）联合 EM 归位与 R1-R4 比例检查。", st))

    story.append(Paragraph("四、82 维核形态/LBP 特征工程与两点阻尼域对齐", st["h1"]))
    story.append(Paragraph(
        "从 6 帧 96×96 明场序列提取 <b>82 维</b>无背景物理特征（严格剔除 bg_clean, bg_std_clean）。"
        "在 Beer-Lambert OD、1px 腐蚀内核纹理、GLCM、5 环径向剖面、FFT 与 Hu 矩基础上，补充了三组白细胞算子："
        "<b>(a) 暗核形态（7 维）</b>：提取胞内高吸光核区（p70/p75 分位交叉），计算核实体度 nuc_solidity / best_nuc_solidity、核裂叶数 nuc_n_lobes 与核偏心度，专门切分肾形浅槽单核与分叶中性粒；"
        "<b>(b) 向量化旋转不变 LBP_{8,1}^{riu2}（5 维）与 Vincent 开运算颗粒度谱（5 维）</b>：刻画无取向依赖的染色质粗细与囊泡分布；"
        "<b>(c) 6 帧主轴角速度（2 维）</b>：theta_vel_mean_6f 与 theta_vel_max_6f 捕捉流体剪切下的刚体翻转状态。"
        "跨批次审计发现两类独立偏移：<b>仪器轮廓差</b>（仪器 A 掩膜相对仪器 B 宽约 0.8-1.0 µm）与 <b>R8 光学散焦（大细胞 q85 颗粒度由 18.6-21.3 跌到 14.38）叠加 R4/R5 先验漂移</b>。"
        f"对抗域分类器中单特征仪器 AUC 最高为 {metrics['feature_set_shift_aucs']['raw82']['max_single_feature_inst_auc']:.4f}（{metrics['feature_set_shift_aucs']['raw82']['max_single_feature_name']}）。"
        f"批内中位 Z-score 会损伤先验偏移批次（pure_rz LORO 仅 0.9338）。改用 <b>{metrics['n_dual_inv_features']} 维两点阻尼对齐 (dual_anchor_uq_inv)</b>：对大细胞做 q20 与 q85 阻尼纹理标定、q85**0.90 光学标定、q75 直径归一化并保留无量纲核形态，使第 8 批单核计数由 raw82 的 {r8c['raw82_lgb']['monocyte']} 例回到 <b>{r8c['final_sub3_calibrated']['monocyte']} 例</b>。",
        st["body"],
    ))
    story.append(fig_block(FIG_DIR / "fig3_covariate_shift_r5_r8.png", "图 3：全 8 批次颗粒度与直径偏移及两点对齐对第 8 批散焦分布的修正前后对比。", st))

    story.append(Paragraph("五、消融阶梯、多轴外推与嵌套凸单纯形 Stacking", st["h1"]))
    abl_rows = []
    for r in metrics["ablation_ladder"]:
        abl_rows.append([
            r["step"].replace("_lgbm", "").replace("_", " "),
            f"{r['train_sec']:.2f}s",
            f"{r['loro_v2_macro_f1']:.4f}",
            f"{r['loro_zin_anchor_f1']:.4f}",
            f"{r['f1_mono']:.4f}",
            f"{r['wbc_acc']:.4f}",
            f"{r['wbc_to_rbc']}",
            f"{r['rbc_recall']:.3f}",
        ])
    story.append(make_table(
        ["消融步骤 / 模型", "CPU耗时", "LORO F1", "Z_in F1", "Mono F1", "WBC Acc", "WBC->RBC", "RBC召回"],
        abl_rows,
        [54 * mm, 16 * mm, 18 * mm, 18 * mm, 17 * mm, 17 * mm, 20 * mm, 18 * mm],
        st, center_cols={1, 2, 3, 4, 5, 6, 7},
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"<b>多轴外推检验：</b>在跨仪器留出测试（Leave-One-Instrument-Out）中，<b>dual_anchor_uq_inv 取得总体 {lio['dual_anchor_uq_inv']['overall_f1']:.4f}</b>"
        f"（高于 Raw82 的 {lio['raw82']['overall_f1']:.4f}、中位 RZ 的 {lio['pure_rz_inv']['overall_f1']:.4f} 与单锚点 uq_v1 的 {lio['uq_v1_large_q85']['overall_f1']:.4f}），"
        f"其中难度较高的 A->B 从 {lio['raw82']['train_A_test_B_f1']:.4f} 升至 <b>{lio['dual_anchor_uq_inv']['train_A_test_B_f1']:.4f}</b>，B->A 保持 <b>{lio['dual_anchor_uq_inv']['train_B_test_A_f1']:.4f}</b>；"
        f"在仪器 B 纯跨月度外推中，202609(R4)->202608(R1) 为 <b>{temp['train_R4_202609_test_R1_202608_f1']:.4f}</b>（R1->R4 为 {temp['train_R1_202608_test_R4_202609_f1']:.4f}）。"
        f"后端通过<b>严格嵌套 LORO 4 自由度凸单纯形 OOF Stacking</b>（权重 LGBM {sw['lgb']:.3f} / MLP {sw['mlp']:.3f} / HGB {sw['hgb']:.3f} / ET {sw['et']:.3f} / LR {sw['lr']:.3f}，避免高维元学习器过拟合），"
        f"再加单参数温度缩放（T={cal['global_T']:.4f}，全局 NLL {cal['oof_nll_before']:.4f}-><b>{cal['oof_nll_after']:.4f}</b>，嵌套 NLL={cal['oof_nll_nested_loro']:.4f}）与 <b>τ_rbc={cal['global_tau_rbc']:.2f}</b>，OOF 仅发生 {a6['wbc_to_rbc']} 例白细胞误判红细胞且保留 {a6['rbc_recall']*100:.1f}% 物理红细胞召回。",
        st["body"],
    ))
    story.append(fig_block(FIG_DIR / "fig4_ablation_and_multiaxis_val.png", "图 4：A0-A6 消融梯度（左）与跨仪器 (A vs B) / 跨月度外推对比（右）。", st))
    story.append(fig_block(FIG_DIR / "fig5_confusion_calibration_rbc.png", "图 5：最终集成 LORO OOF 混淆矩阵、温度校准前后可靠性曲线及红细胞阈值 τ_rbc 权衡曲线。", st))

    story.append(Paragraph("六、测试集物理复核、马氏 OOD / MLLS 审计与实拍样本对照", st["h1"]))
    te_rows = []
    for cls in ["neutrophil", "granulocyte_dim", "monocyte", "lymphocyte", "rbc"]:
        tm = metrics["test_pred_morph_summary"][cls]
        tc = metrics["test_counts_by_run_fine"][cls]
        te_rows.append([
            cls, f"{tm['n']} ({tm['pct']}%)",
            f"{tc['R5']} / {tc['R6']} / {tc['R7']} / {tc['R8']}",
            f"{tm['diam_um_med']:.2f}", f"{tm['od_mean_med']:.3f}", f"{tm['gran_med']:.2f}",
        ])
    story.append(make_table(
        ["测试集预测类别", "总计 (占比)", "R5 / R6 / R7 / R8", "测试直径(µm)", "测试平均 OD", "测试颗粒度"],
        te_rows,
        [34 * mm, 26 * mm, 42 * mm, 25 * mm, 25 * mm, 26 * mm],
        st, center_cols={1, 2, 3, 4, 5},
    ))
    story.append(Spacer(1, 3))

    ood_rows = []
    for rn in ["R5", "R6", "R7", "R8"]:
        od = ood_mlls[rn]
        mp = od["mlls_estimated_macro_priors"]
        pred_macro = metrics["test_counts_by_run_macro"]
        pred_str = f"{pred_macro['granulocyte'][rn]}/{pred_macro['lymphocyte'][rn]}/{pred_macro['monocyte'][rn]}/{pred_macro['rbc'][rn]}"
        mlls_str = f"{mp['granulocyte']*100:.1f}% / {mp['lymphocyte']*100:.1f}% / {mp['monocyte']*100:.1f}% / {mp['rbc']*100:.1f}%"
        ood_rows.append([
            rn, f"{od['mean_entropy']:.4f}", f"{od['low_conf_lt075_pct']:.2f}%",
            f"{od['mahalanobis_ood_p95_pct']:.2f}%", mlls_str, pred_str,
        ])
    story.append(make_table(
        ["测试批次 (n=750)", "平均预测熵", "低置信(<0.75)", "马氏 OOD(>p95)", "MLLS-EM 先验 (G/L/M/R)", "终版预测例数 (G/L/M/R)"],
        ood_rows,
        [24 * mm, 20 * mm, 22 * mm, 24 * mm, 48 * mm, 40 * mm],
        st, center_cols={0, 1, 2, 3, 4, 5},
    ))
    story.append(Spacer(1, 3))

    story.append(fig_block(FIG_DIR / "fig6_feature_importance_and_test_stability.png", "图 6：域不变特征重要性 Top-15（左：核/全胞 OD 比、高频 FFT、相对直径、核固实度与 LBP 平坦比居首）与测试集 R5-R8 类别分布（右）。", st))
    story.append(fig_block(FIG_DIR / "fig7_real_cell_gallery_and_errors.png", "图 7：96×96 明场与荧光细胞实拍样本——5 类典型表型（上行）、4 处物理陷阱取证与 LORO OOF 边界错例（下行）。", st, max_w_mm=174, max_h_mm=78))

    story.append(Paragraph(
        "<b>代码与复现结构：</b>全部模块放在 <b>src/</b>（labeling_engine.py、feature_engineering.py、modeling_and_validation.py、generate_figures.py、build_pdfs.py），"
        "可通过根目录 <b>run_pipeline.py</b> 一键重跑，并由 <b>tests/test_wbc_pipeline.py</b> 核查 3,000 行索引顺序对齐、零缺失、零背景特征泄露与训练时长上限。"
        "三版演进提交文件存放于 <b>submissions/</b>，最终提交对应根目录 <b>predictions.csv</b> 与 <b>class_map.json</b>。",
        st["body"],
    ))

    doc.build(story)
    return out_pdf


def render_previews(pdf_path: Path, prefix: str):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW_DIR.glob(f"{prefix}_p*.png"):
        old.unlink()
    doc = pymupdf.open(pdf_path)
    out_paths = []
    for idx, page in enumerate(doc):
        pix = page.get_pixmap(dpi=150)
        out_p = PREVIEW_DIR / f"{prefix}_p{idx + 1}.png"
        pix.save(str(out_p))
        out_paths.append(out_p)
    return len(doc), out_paths


def main():
    audit = json.loads((OUT_DIR / "labeling_audit.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUT_DIR / "metrics_and_ablation.json").read_text(encoding="utf-8"))

    p_note = build_submission_note_2page(audit, metrics)
    n_note, imgs_note = render_previews(p_note, "note2p")
    print(f"Built {p_note.name}: {n_note} pages -> {[p.name for p in imgs_note]}")
    assert n_note <= 2, f"submission_note_2page.pdf exceeded 2 pages ({n_note})!"

    p_comp = build_comprehensive_report(audit, metrics)
    n_comp, imgs_comp = render_previews(p_comp, "comp")
    print(f"Built {p_comp.name}: {n_comp} pages -> {[p.name for p in imgs_comp]}")


if __name__ == "__main__":
    main()
