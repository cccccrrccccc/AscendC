# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# Abs 算子综合测试脚本
# 覆盖 PLAN.md §3 的 8 个测试用例（T1-T8 直调通路 + P1-P8 PyTorch 通路）
#
# 用法:
#   python3 run_all_tests.py              # 全部运行
#   python3 run_all_tests.py --direct     # 仅直调通路
#   python3 run_all_tests.py --torch      # 仅 PyTorch 通路
# ============================================================================

import sys
import os
import subprocess
import numpy as np

# 添加 torch 用于 bf16 生成
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# --- 配置 ---
BUILD_DIR = os.path.join(os.path.dirname(__file__), "..", "build")
ABS_BIN = os.path.join(BUILD_DIR, "abs")
ABS_SO = os.path.join(BUILD_DIR, "libabs_ops.so")

# dtype 环境配置
DTYPE_ENV = {
    "fp32": {"dtype": np.float32, "atol": 0.0, "rtol": 0.0},
    "fp16": {"dtype": np.float16, "atol": 1e-3, "rtol": 1e-3},
    "bf16": {"dtype": "bf16",   "atol": 0.01, "rtol": 0.01},
}


def compare_arrays(out_arr, gld_arr, dtype_str):
    """Compare output vs golden, handling NaN and Inf specially."""
    # NaN check: both must be NaN at the same positions
    out_nan = np.isnan(out_arr)
    gld_nan = np.isnan(gld_arr)
    if not np.array_equal(out_nan, gld_nan):
        return False, float("nan")

    # Inf check: both must be same-sign Inf at the same positions
    out_inf = np.isinf(out_arr)
    gld_inf = np.isinf(gld_arr)
    if not np.array_equal(out_inf, gld_inf):
        return False, float("inf")
    if np.any(out_inf):
        if not np.array_equal(np.sign(out_arr[out_inf]), np.sign(gld_arr[gld_inf])):
            return False, float("inf")

    # For finite elements, compute max absolute difference
    valid = ~out_nan & ~out_inf
    if np.any(valid):
        diff = np.abs(out_arr[valid] - gld_arr[valid])
        max_diff = float(np.max(diff))
    else:
        max_diff = 0.0

    atol = DTYPE_ENV[dtype_str]["atol"]
    passed = max_diff <= atol
    return passed, max_diff


def bf16_to_bytes(x_f32):
    """Convert float32 array to bfloat16 raw bytes using torch."""
    if not HAS_TORCH:
        # Fallback: zero out bottom 16 bits
        u32 = x_f32.view(np.uint32)
        u16 = (u32 >> 16).astype(np.uint16)
        return u16.tobytes()
    t = torch.from_numpy(x_f32.copy()).to(torch.bfloat16)
    return t.view(torch.int16).numpy().astype(np.uint16).tobytes()


def bf16_bytes_to_f32(data):
    """Reinterpret bfloat16 uint16 bytes back to float32."""
    u16 = np.frombuffer(data, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def compute_golden(x, dtype_str):
    """Compute golden output for Abs: np.abs(x)."""
    if dtype_str == "bf16":
        return x  # Already in bf16 form
    return np.abs(x)


class TestCase:
    def __init__(self, name, dtype_str, shape, x_data):
        self.name = name
        self.dtype_str = dtype_str
        self.shape = shape
        self.x = x_data
        self.total = int(np.prod(shape))

    def write_input(self, data_dir):
        if self.dtype_str == "bf16":
            bf16_bytes = bf16_to_bytes(np.asarray(self.x, dtype=np.float32))
            with open(os.path.join(data_dir, "input_x.bin"), "wb") as f:
                f.write(bf16_bytes)
            # Golden: also in bf16
            f32 = np.asarray(self.x, dtype=np.float32)
            golden_bytes = bf16_to_bytes(np.abs(f32))
            with open(os.path.join(data_dir, "golden.bin"), "wb") as f:
                f.write(golden_bytes)
        else:
            dt = DTYPE_ENV[self.dtype_str]["dtype"]
            x_arr = np.asarray(self.x, dtype=dt)
            x_arr.tofile(os.path.join(data_dir, "input_x.bin"))
            golden = compute_golden(x_arr, self.dtype_str)
            golden.tofile(os.path.join(data_dir, "golden.bin"))


def verify_direct(output_path, golden_path, dtype_str):
    """Verify direct invoke output vs golden."""
    dt = np.float32  # default
    out_data = None
    gld_data = None

    if dtype_str == "bf16":
        with open(output_path, "rb") as f:
            out_data = f.read()
        with open(golden_path, "rb") as f:
            gld_data = f.read()
        out_arr = bf16_bytes_to_f32(out_data)
        gld_arr = bf16_bytes_to_f32(gld_data)
    else:
        dt = np.float16 if dtype_str == "fp16" else np.float32
        out_arr = np.fromfile(output_path, dtype=dt)
        gld_arr = np.fromfile(golden_path, dtype=dt)
        # Convert to float32 for comparison
        out_arr = out_arr.astype(np.float32)
        gld_arr = gld_arr.astype(np.float32)

    passed, max_diff = compare_arrays(out_arr, gld_arr, dtype_str)
    return passed, max_diff


def run_direct_test(tc):
    """Run a single direct-invoke test case."""
    input_dir = os.path.join(BUILD_DIR, "input")
    output_dir = os.path.join(BUILD_DIR, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    tc.write_input(input_dir)

    # Run kernel
    cmd = [ABS_BIN, tc.dtype_str]
    try:
        result = subprocess.run(cmd, cwd=BUILD_DIR, capture_output=True,
                                text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return tc.name, False, float("nan"), "TIMEOUT"

    if result.returncode != 0:
        return tc.name, False, float("nan"), f"EXIT={result.returncode}\n{result.stderr[:500]}"

    # The binary writes to ./output/output.bin relative to cwd
    output_bin = os.path.join(output_dir, "output.bin")
    golden_bin = os.path.join(input_dir, "golden.bin")

    if not os.path.exists(output_bin):
        return tc.name, False, float("nan"), "output.bin not found"

    passed, max_diff = verify_direct(output_bin, golden_bin, tc.dtype_str)
    return tc.name, passed, max_diff, ""


def run_torch_test(tc):
    """Run a single PyTorch test case."""
    if not HAS_TORCH:
        return tc.name, False, float("nan"), "torch not available"

    if not os.path.exists(ABS_SO):
        return tc.name, False, float("nan"), "libabs_ops.so not found"

    import torch
    import torch_npu

    try:
        torch.ops.load_library(ABS_SO)
    except Exception:
        pass  # May already be loaded

    if tc.dtype_str == "bf16":
        x = torch.from_numpy(np.asarray(tc.x, dtype=np.float32)).reshape(tc.shape).npu().to(torch.bfloat16)
    elif tc.dtype_str == "fp16":
        x = torch.from_numpy(np.asarray(tc.x, dtype=np.float16)).reshape(tc.shape).npu()
    else:
        x = torch.from_numpy(np.asarray(tc.x, dtype=np.float32)).reshape(tc.shape).npu()

    try:
        y = torch.ops.npu.abs(x)
    except Exception as e:
        return tc.name, False, float("nan"), str(e)[:200]

    if tc.dtype_str == "bf16":
        golden = torch.abs(torch.from_numpy(np.asarray(tc.x, dtype=np.float32))).to(torch.bfloat16).npu()
    elif tc.dtype_str == "fp16":
        golden = torch.abs(torch.from_numpy(np.asarray(tc.x, dtype=np.float16))).npu()
    else:
        golden = torch.abs(torch.from_numpy(np.asarray(tc.x, dtype=np.float32))).npu()

    # Compare using element-wise NaN-aware comparison
    y_arr = y.float().cpu().numpy()
    g_arr = golden.float().cpu().numpy()
    passed, max_diff = compare_arrays(y_arr, g_arr, tc.dtype_str)
    return tc.name, passed, max_diff, ""


# --- Test Case Definitions (aligned with PLAN.md §3) ---
TEST_CASES = []

# T1/P1: Random ± FP32
x1 = np.random.randn(1024).astype(np.float32)
TEST_CASES.append(TestCase("T1/P1 random_FP32[1024]", "fp32", [1024], x1))

# T2/P2: All positive FP16
x2 = np.abs(np.random.randn(512).astype(np.float32))
TEST_CASES.append(TestCase("T2/P2 all_positive_FP16[512]", "fp16", [512], x2))

# T3/P3: All negative FP32
x3 = -np.abs(np.random.randn(256).astype(np.float32))
TEST_CASES.append(TestCase("T3/P3 all_negative_FP32[256]", "fp32", [256], x3))

# T4/P4: Zero values BF16
x4 = np.random.randn(256).astype(np.float32)
x4[:128] = 0.0
TEST_CASES.append(TestCase("T4/P4 zeros_BF16[256]", "bf16", [256], x4))

# T5/P5: Boundary values FP32
x5 = np.array([np.inf, -np.inf, np.nan, 0.0, -0.0,
               np.finfo(np.float32).max, -np.finfo(np.float32).max,
               np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
               1.0], dtype=np.float32)
TEST_CASES.append(TestCase("T5/P5 boundary_FP32[10]", "fp32", [10], x5))

# T6/P6: Large shape FP16 (1M)
x6 = np.random.randn(1048576).astype(np.float32)
TEST_CASES.append(TestCase("T6/P6 large_FP16[1M]", "fp16", [1048576], x6))

# T7/P7: Multi-dim BF16
x7 = np.random.randn(64, 128).astype(np.float32)
TEST_CASES.append(TestCase("T7/P7 multidim_BF16[64x128]", "bf16", [64, 128], x7))

# T8/P8: Small shape FP32
x8 = np.random.randn(16).astype(np.float32)
TEST_CASES.append(TestCase("T8/P8 small_FP32[16]", "fp32", [16], x8))


def main():
    run_direct = "--torch" not in sys.argv
    run_torch = "--direct" not in sys.argv
    if not run_torch and not HAS_TORCH:
        print("WARNING: torch not available, PyTorch tests skipped")
        run_torch = False

    print("=" * 70)
    print("Abs Comprehensive Test Suite")
    print("=" * 70)

    direct_results = []
    torch_results = []

    for tc in TEST_CASES:
        # Direct invoke
        if run_direct:
            name, passed, max_diff, err = run_direct_test(tc)
            direct_results.append((name, passed, max_diff, err))
            status = "PASSED" if passed else f"FAILED ({err[:40] if err else f'diff={max_diff:.6f}'})"
            print(f"  [DIRECT] {name}: {status}")

        # PyTorch
        if run_torch:
            name, passed, max_diff, err = run_torch_test(tc)
            torch_results.append((name, passed, max_diff, err))
            status = "PASSED" if passed else f"FAILED ({err[:40] if err else f'diff={max_diff:.6f}'})"
            print(f"  [TORCH]  {name}: {status}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    if direct_results:
        d_pass = sum(1 for _, p, _, _ in direct_results if p)
        print(f"  Direct: {d_pass}/{len(direct_results)} passed")
    if torch_results:
        t_pass = sum(1 for _, p, _, _ in torch_results if p)
        print(f"  Torch:  {t_pass}/{len(torch_results)} passed")

    all_pass = True
    if direct_results:
        all_pass = all_pass and all(p for _, p, _, _ in direct_results)
    if torch_results:
        all_pass = all_pass and all(p for _, p, _, _ in torch_results)

    print(f"\n  OVERALL: {'PASSED' if all_pass else 'FAILED'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
