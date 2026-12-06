"""Unified end-to-end CLI entrypoint for Brightfield-WBC-Classifier (CPU-only, zero external assets)."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(label: str, cmd: list[str]) -> float:
    print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"Step [{label}] failed with exit code {res.returncode}")
    dt = time.perf_counter() - t0
    print(f"=== [{label}] finished in {dt:.2f}s ===", flush=True)
    return dt


def build_final_submit_pack() -> tuple[Path, Path]:
    # 1. Minimal directory matching deliverable checklist
    submit_dir = ROOT / "submission_bundle"
    if submit_dir.exists():
        shutil.rmtree(submit_dir)
    submit_dir.mkdir(parents=True, exist_ok=True)
    for rel in [
        "predictions.csv",
        "class_map.json",
        "submission_note_2page.pdf",
        "submission_note_2page.md",
    ]:
        src = ROOT / rel
        if src.exists():
            shutil.copy2(src, submit_dir / rel)

    # 2. Full reproducible code + artifacts bundle
    pack = ROOT / "final_submit_pack"
    if pack.exists():
        shutil.rmtree(pack)
    pack.mkdir(parents=True, exist_ok=True)

    for rel in [
        "predictions.csv",
        "class_map.json",
        "submission_note_2page.pdf",
        "submission_note_2page.md",
        "run_pipeline.py",
    ]:
        src = ROOT / rel
        if src.exists():
            shutil.copy2(src, pack / rel)

    comp_src = ROOT / "wbc_comprehensive_report.pdf"
    if comp_src.exists():
        shutil.copy2(comp_src, pack / "comprehensive_analysis_report.pdf")

    for folder in ["submissions", "src", "tests", "figures"]:
        src_dir = ROOT / folder
        if src_dir.exists():
            shutil.copytree(
                src_dir,
                pack / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            )

    readme = """# 细胞明场图像分类可复现说明（纯 CPU）

## 目录内容
- `predictions.csv`：3,000 个测试细胞最终预测结果（对应 `submissions/sub3_final_calibrated.csv`）
- `class_map.json`：5 个细分子类映射至 `granulocyte / lymphocyte / monocyte / rbc`
- `submission_note_2page.pdf` / `submission_note_2page.md`：2 页方法与验证说明
- `comprehensive_analysis_report.pdf`：完整实验与数据分析附表（含 7 张诊断图与细胞实拍样本图）
- `submissions/`：`sub1_baseline.csv` -> `sub2_joint_em_domain_inv.csv` -> `sub3_final_calibrated.csv` 三版提交

## 运行与检验（需将原始 data/ 目录置于本包根目录）
```bash
python run_pipeline.py
python run_pipeline.py --skip-labeling --skip-features
pytest tests/test_wbc_pipeline.py -v
```
"""
    (pack / "README_reproduce.md").write_text(readme, encoding="utf-8")
    return submit_dir, pack


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end cell morphology pipeline.")
    parser.add_argument("--skip-labeling", action="store_true", help="Skip labeling_engine.py")
    parser.add_argument("--skip-features", action="store_true", help="Skip feature_engineering.py")
    parser.add_argument("--pack-only", action="store_true", help="Only assemble submission bundles")
    args = parser.parse_args()

    timings = {}
    if not args.pack_only:
        py = sys.executable
        if not args.skip_labeling:
            timings["labeling"] = run_step("1/5 Labeling Engine", [py, "-u", str(ROOT / "src" / "labeling_engine.py")])
        if not args.skip_features:
            timings["features"] = run_step("2/5 Feature Engineering", [py, "-u", str(ROOT / "src" / "feature_engineering.py")])
        timings["modeling"] = run_step("3/5 Modeling & Validation", [py, "-u", str(ROOT / "src" / "modeling_and_validation.py")])
        timings["figures"] = run_step("4/5 Figures", [py, "-u", str(ROOT / "src" / "generate_figures.py")])
        timings["pdfs"] = run_step("5/5 Dual PDFs", [py, "-u", str(ROOT / "src" / "build_pdfs.py")])

    submit_dir, pack = build_final_submit_pack()
    print(f"\nMinimal submission bundle: {submit_dir}")
    print(f"Full reproducible bundle:  {pack}")
    if timings:
        print("Step timings (s):", json.dumps({k: round(v, 2) for k, v in timings.items()}))
    # Run pytest after assembling bundles
    run_step("Verify Pytest", [sys.executable, "-m", "pytest", str(ROOT / "tests" / "test_wbc_pipeline.py"), "-v"])


if __name__ == "__main__":
    main()
