#!/usr/bin/env python3
"""BatchedSmallMatMul 精度验收测试脚本。

覆盖:
- dtype: fp32 (唯一天量计算 dtype)
- D values: 1, 2, 4, 8, 12, 15 (Vector path 范围, D<16)
- Batch: 1 (边界), 10 (小batch), 100 (中batch)
- doModulo: 0, 1

精度标准 (fp32 浮点计算类, 来源 ops-precision-standard/reference/float_compute.md):
  - FLOAT32 Threshold = 2^-13 ≈ 0.000122
  - 通过条件: MERE < Threshold AND MARE < 10 * Threshold

输出:
  - operators/BatchedSmallMatMul/docs/precision/summary.txt
"""

import numpy as np
import os
import sys
import subprocess

# Add current directory to path for golden import
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from golden import compute_golden

# ============================================================================
# Config
# ============================================================================
OP_DIR = os.path.dirname(SCRIPT_DIR)  # operators/BatchedSmallMatMul/
BUILD_DIR = os.path.join(OP_DIR, "build")
OP_BIN = os.path.join(BUILD_DIR, "batched_small_matmul")

# fp32 precision thresholds (from float_compute.md)
FP32_THRESHOLD = 2.0 ** -13  # ≈ 0.000122
FP32_MARE_THRESHOLD = 10.0 * FP32_THRESHOLD  # ≈ 0.00122

# ============================================================================
# Test Cases: (D, Batch, doModulo, description)
# ============================================================================
TEST_CASES = [
    # --- doModulo=0 (no modulo) ---
    (1, 1, 0, "D=1 (degenerate), single batch"),
    (1, 100, 0, "D=1 (degenerate), large batch"),
    (2, 1, 0, "D=2 typical small, single batch"),
    (2, 10, 0, "D=2 typical small, small batch"),
    (2, 100, 0, "D=2 typical small, medium batch"),
    (4, 1, 0, "D=4 typical, single batch"),
    (4, 10, 0, "D=4 typical, small batch"),
    (4, 100, 0, "D=4 typical, medium batch"),
    (8, 1, 0, "D=8 medium, single batch"),
    (8, 10, 0, "D=8 medium, small batch"),
    (8, 50, 0, "D=8 medium, medium batch"),
    (12, 1, 0, "D=12 boundary, single batch"),
    (12, 10, 0, "D=12 boundary, small batch"),
    (15, 1, 0, "D=15 max vector, single batch"),
    (15, 10, 0, "D=15 max vector, small batch"),
    (15, 16, 0, "D=15 max vector, 16 batch"),
    # --- doModulo=1 (with modulo) ---
    (2, 10, 1, "D=2 with modulo, small batch"),
    (4, 1, 1, "D=4 with modulo, single batch"),
    (4, 10, 1, "D=4 with modulo, small batch"),
    (4, 100, 1, "D=4 with modulo, medium batch"),
    (8, 10, 1, "D=8 with modulo, small batch"),
    (8, 50, 1, "D=8 with modulo, medium batch"),
    (12, 10, 1, "D=12 with modulo, small batch"),
    (15, 10, 1, "D=15 with modulo, small batch"),
    # --- Boundary / stress ---
    (4, 256, 0, "D=4 large batch (256)"),
    (4, 256, 1, "D=4 large batch (256) with modulo"),
    (8, 128, 0, "D=8 large batch (128)"),
    (8, 128, 1, "D=8 large batch (128) with modulo"),
    (2, 1000, 0, "D=2 very large batch (1000)"),
    (2, 1000, 1, "D=2 very large batch (1000) with modulo"),
]


def compute_mere_mare(actual: np.ndarray, golden: np.ndarray):
    """Compute MERE and MARE metrics per float_compute.md."""
    # Ensure same shape
    flat_actual = actual.ravel()
    flat_golden = golden.ravel()
    
    abs_diff = np.abs(flat_actual - flat_golden)
    # Avoid division by zero
    denom = np.abs(flat_golden) + 1e-7
    rel_err = abs_diff / denom
    
    mere = float(np.mean(rel_err))
    mare = float(np.max(rel_err))
    max_abs_err = float(np.max(abs_diff))
    mean_abs_err = float(np.mean(abs_diff))
    
    return mere, mare, max_abs_err, mean_abs_err


def run_single_test(D, Batch, doModulo, desc):
    """Run a single test case and return precision results."""
    print(f"\n{'='*60}")
    print(f"TEST: {desc}")
    print(f"  D={D}, Batch={Batch}, doModulo={doModulo}")
    
    # Step 1: Generate test data
    os.makedirs(os.path.join(BUILD_DIR, "input"), exist_ok=True)
    os.makedirs(os.path.join(BUILD_DIR, "output"), exist_ok=True)
    
    np.random.seed(42 + D * 100 + Batch)  # deterministic but varied
    a = np.random.randint(0, 1000, size=(Batch, D, D)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(Batch, D, D)).astype(np.float32)
    
    a.tofile(os.path.join(BUILD_DIR, "input", "input_a.bin"))
    b.tofile(os.path.join(BUILD_DIR, "input", "input_b.bin"))
    
    with open(os.path.join(BUILD_DIR, "input", "params.txt"), "w") as f:
        f.write(f"D={D}\nBatch={Batch}\ndoModulo={doModulo}\n")
    
    # Step 2: Compute golden (fp64 precision on CPU)
    golden = compute_golden(a, b, do_modulo=bool(doModulo))
    golden.tofile(os.path.join(BUILD_DIR, "output", "golden.bin"))
    
    # Step 3: Run kernel
    output_path = os.path.join(BUILD_DIR, "output", "output.bin")
    try:
        os.remove(output_path)
    except FileNotFoundError:
        pass
    
    result = subprocess.run(
        [OP_BIN, str(D), str(Batch), str(doModulo)],
        cwd=BUILD_DIR,
        capture_output=True,
        text=True,
        timeout=60
    )
    
    if result.returncode != 0:
        print(f"  KERNEL ERROR (exit {result.returncode}):")
        print(f"  stdout: {result.stdout}")
        print(f"  stderr: {result.stderr}")
        return {
            "D": D, "Batch": Batch, "doModulo": doModulo,
            "desc": desc, "dtype": "fp32",
            "status": "ERROR",
            "error_msg": f"exit {result.returncode}: {result.stderr[-200:]}",
            "mere": None, "mare": None,
            "max_abs_err": None, "mean_abs_err": None,
            "mere_pass": None, "mare_pass": None,
            "overall_pass": False,
        }
    
    if not os.path.exists(output_path):
        print(f"  OUTPUT MISSING: {output_path}")
        return {
            "D": D, "Batch": Batch, "doModulo": doModulo,
            "desc": desc, "dtype": "fp32",
            "status": "ERROR",
            "error_msg": "output.bin not found after kernel run",
            "mere": None, "mare": None,
            "max_abs_err": None, "mean_abs_err": None,
            "mere_pass": None, "mare_pass": None,
            "overall_pass": False,
        }
    
    # Step 4: Read output and compare
    try:
        output = np.fromfile(output_path, dtype=np.float32).reshape(Batch, D, D)
    except Exception as e:
        print(f"  READ ERROR: {e}")
        return {
            "D": D, "Batch": Batch, "doModulo": doModulo,
            "desc": desc, "dtype": "fp32",
            "status": "ERROR",
            "error_msg": str(e),
            "mere": None, "mare": None,
            "max_abs_err": None, "mean_abs_err": None,
            "mere_pass": None, "mare_pass": None,
            "overall_pass": False,
        }
    
    mere, mare, max_abs_err, mean_abs_err = compute_mere_mare(output, golden)
    
    mere_pass = mere < FP32_THRESHOLD
    mare_pass = mare < FP32_MARE_THRESHOLD
    overall_pass = mere_pass and mare_pass
    
    # Additional check: for integer values (doModulo=true), also check absolute error
    abs_err_pass = None
    if bool(doModulo):
        # For modulo case with small inputs (0-1000), results should be within
        # integer rounding tolerance
        abs_tol = 1.0  # within ±1 for integer rounding
        abs_err_pass = max_abs_err < abs_tol
    
    status = "PASS" if overall_pass else "FAIL"
    
    print(f"  MERE: {mere:.6e} (limit: {FP32_THRESHOLD:.6e}) -> {'PASS' if mere_pass else 'FAIL'}")
    print(f"  MARE: {mare:.6e} (limit: {FP32_MARE_THRESHOLD:.6e}) -> {'PASS' if mare_pass else 'FAIL'}")
    print(f"  Max abs err: {max_abs_err:.6e}")
    print(f"  Mean abs err: {mean_abs_err:.6e}")
    if abs_err_pass is not None:
        print(f"  Integer abs err pass: {abs_err_pass} (max_abs_err < 1.0)")
    print(f"  Overall: {status}")
    
    # Check for all-zero or NaN output
    has_nan = np.any(np.isnan(output))
    has_inf = np.any(np.isinf(output))
    all_zero = np.all(output == 0)
    
    return {
        "D": D, "Batch": Batch, "doModulo": doModulo,
        "desc": desc, "dtype": "fp32",
        "status": status,
        "error_msg": None,
        "mere": mere, "mare": mare,
        "max_abs_err": max_abs_err, "mean_abs_err": mean_abs_err,
        "mere_pass": mere_pass, "mare_pass": mare_pass,
        "overall_pass": overall_pass,
        "has_nan": has_nan, "has_inf": has_inf, "all_zero": all_zero,
        "abs_err_pass": abs_err_pass,
    }


def generate_report(results):
    """Generate precision acceptance report."""
    
    # Count results
    total = len(results)
    passed = sum(1 for r in results if r["overall_pass"])
    failed = sum(1 for r in results if r["status"] == "FAIL" and not r["overall_pass"])
    errors = sum(1 for r in results if r["status"] == "ERROR")
    all_pass = (passed == total)
    
    # Determine precision acceptance status
    precision_acceptance_pass = (errors == 0 and failed == 0)
    
    lines = []
    lines.append("# BatchedSmallMatMul 精度验收报告")
    lines.append("")
    lines.append(f"**精度验收状态**: {'✅ 通过' if precision_acceptance_pass else '❌ 失败'}")
    lines.append(f"**验收日期**: 2026-07-20")
    lines.append(f"**验收标准**: ops-precision-standard → float_compute.md → FLOAT32")
    lines.append(f"**MERE Threshold**: {FP32_THRESHOLD:.6e} (2^-13)")
    lines.append(f"**MARE Threshold**: {FP32_MARE_THRESHOLD:.6e} (10×2^-13)")
    lines.append(f"**总用例数**: {total}, **通过**: {passed}, **失败**: {failed}, **错误**: {errors}")
    lines.append("")
    
    # Summary table
    lines.append("## 精度测试结果汇总")
    lines.append("")
    lines.append(f"| # | D | Batch | Mod | dtype | MERE | MARE | MaxAbsErr | MeanAbsErr | MERE过关 | MARE过关 | 状态 | 描述 |")
    lines.append(f"|---|----|-------|-----|-------|------|------|-----------|------------|---------|---------|------|------|")
    
    for i, r in enumerate(results):
        mere_str = f"{r['mere']:.6e}" if r['mere'] is not None else "N/A"
        mare_str = f"{r['mare']:.6e}" if r['mare'] is not None else "N/A"
        maxae_str = f"{r['max_abs_err']:.6e}" if r['max_abs_err'] is not None else "N/A"
        meanae_str = f"{r['mean_abs_err']:.6e}" if r['mean_abs_err'] is not None else "N/A"
        mere_p = "✅" if r['mere_pass'] else ("❌" if r['mere_pass'] is False else "-")
        mare_p = "✅" if r['mare_pass'] else ("❌" if r['mare_pass'] is False else "-")
        status_icon = "✅" if r['overall_pass'] else ("⚠️" if r['status'] == "ERROR" else "❌")
        lines.append(f"| {i+1} | {r['D']} | {r['Batch']} | {r['doModulo']} | {r['dtype']} | {mere_str} | {mare_str} | {maxae_str} | {meanae_str} | {mere_p} | {mare_p} | {status_icon} | {r['desc']} |")
    
    lines.append("")
    
    # Detailed failure/error analysis
    if failed > 0 or errors > 0:
        lines.append("## 失败/错误详情")
        lines.append("")
        for r in results:
            if r['status'] in ("FAIL", "ERROR"):
                lines.append(f"### {r['desc']} (D={r['D']}, Batch={r['Batch']}, Mod={r['doModulo']})")
                if r['status'] == "ERROR":
                    lines.append(f"- **错误类型**: 运行时错误")
                    lines.append(f"- **错误信息**: {r.get('error_msg', '未知')}")
                else:
                    lines.append(f"- **MERE**: {r['mere']:.6e} (需 < {FP32_THRESHOLD:.6e})")
                    lines.append(f"- **MARE**: {r['mare']:.6e} (需 < {FP32_MARE_THRESHOLD:.6e})")
                    lines.append(f"- **MaxAbsErr**: {r['max_abs_err']:.6e}")
                if r.get('has_nan'):
                    lines.append(f"- ⚠️ **NaN 检测**: 输出中包含 NaN")
                if r.get('has_inf'):
                    lines.append(f"- ⚠️ **Inf 检测**: 输出中包含 Inf")
                if r.get('all_zero'):
                    lines.append(f"- ⚠️ **全零检测**: 输出全部为零")
                lines.append("")
    
    # Precision analysis
    lines.append("## 精度分析")
    lines.append("")
    lines.append("### 算子信息")
    lines.append(f"- **算子名称**: BatchedSmallMatMul")
    lines.append(f"- **计算 dtype**: fp32（仅支持 fp32，DAV_2201 Vector 单元不支持 fp64）")
    lines.append(f"- **平台**: DAV_2201 (Ascend 910B3)")
    lines.append(f"- **路径**: Vector Path (D < 16)")
    lines.append("")
    lines.append("### 精度特征")
    lines.append("- 本算子使用 fp32 进行矩阵乘法计算（Vector 单元 Mul + 标量归约）")
    lines.append("- 对于小整数输入 (0-999)，fp32 的 24-bit mantissa（约 7.2 位十进制有效数字）足以精确表示")
    lines.append("- 内积最大值为 D × 999 × 999，D=15 时约 1.5×10^7，仍在 fp32 精确范围（~1.67×10^7）内")
    lines.append("- Golden 使用 fp64 (numpy float64) 计算再转为 fp32，作为高精度基准")
    lines.append("")
    
    if precision_acceptance_pass:
        lines.append("### ✅ 验收结论")
        lines.append("所有测试用例均通过 fp32 精度标准（MERE < 2^-13, MARE < 10×2^-13）。")
        lines.append("")
    else:
        lines.append("### ❌ 验收结论")
        lines.append("存在未通过的测试用例，详情见上方失败/错误详情。")
        lines.append("")
        
        # Check for code bugs vs precision issues
        bug_cases = [r for r in results if r.get('has_nan') or r.get('has_inf') or r.get('all_zero')]
        precision_cases = [r for r in results if r['status'] == 'FAIL' and not r.get('has_nan') and not r.get('has_inf') and not r.get('all_zero')]
        
        if bug_cases:
            lines.append("**代码 Bug 类型问题**:")
            for r in bug_cases:
                flags = []
                if r.get('has_nan'): flags.append("NaN")
                if r.get('has_inf'): flags.append("Inf")
                if r.get('all_zero'): flags.append("全零")
                lines.append(f"- D={r['D']}, Batch={r['Batch']}, Mod={r['doModulo']}: 输出包含 {', '.join(flags)}")
            lines.append("")
        
        if precision_cases:
            lines.append("**精度问题**:")
            for r in precision_cases:
                lines.append(f"- D={r['D']}, Batch={r['Batch']}, Mod={r['doModulo']}: MERE={r['mere']:.6e}, MARE={r['mare']:.6e}")
            lines.append("")
    
    # Standard reference
    lines.append("### 验收标准参考")
    lines.append("- **来源**: `ops-precision-standard/reference/float_compute.md`")
    lines.append("- **算子分类**: 浮点计算类（输入包含数值计算、输出为浮点型）")
    lines.append(f"- **FLOAT32**: MERE < {FP32_THRESHOLD:.6e}, MARE < {FP32_MARE_THRESHOLD:.6e}")
    
    return "\n".join(lines)


def main():
    # Set up environment
    ascend_home = "/usr/local/Ascend/cann-9.1.0-beta.1"
    os.environ["ASCEND_HOME_PATH"] = ascend_home
    
    print("=" * 70)
    print("BatchedSmallMatMul 精度验收测试")
    print(f"Op binary: {OP_BIN}")
    print(f"Test cases: {len(TEST_CASES)}")
    print(f"fp32 Threshold: MERE < {FP32_THRESHOLD:.6e}, MARE < {FP32_MARE_THRESHOLD:.6e}")
    print("=" * 70)
    
    results = []
    for D, Batch, doModulo, desc in TEST_CASES:
        r = run_single_test(D, Batch, doModulo, desc)
        results.append(r)
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    total = len(results)
    passed = sum(1 for r in results if r["overall_pass"])
    failed = sum(1 for r in results if r["status"] == "FAIL" and not r["overall_pass"])
    errors = sum(1 for r in results if r["status"] == "ERROR")
    print(f"Total: {total}, Passed: {passed}, Failed: {failed}, Errors: {errors}")
    print("=" * 70)
    
    # Generate and write report
    report = generate_report(results)
    
    # Ensure precision directory exists
    precision_dir = os.path.join(OP_DIR, "docs", "precision")
    os.makedirs(precision_dir, exist_ok=True)
    
    report_path = os.path.join(precision_dir, "summary.txt")
    with open(report_path, "w") as f:
        f.write(report)
    
    print(f"\n精度验收报告已写入: {report_path}")
    
    # Print report to stdout as well
    print("\n" + report)
    
    # Return exit code
    precision_pass = (errors == 0 and failed == 0)
    sys.exit(0 if precision_pass else 1)


if __name__ == "__main__":
    main()
