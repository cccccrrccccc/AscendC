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
# PyTorch 通路测试脚本 - BatchedSmallMatMul
# ============================================================================

import sys
import os

# Add scripts directory to path for golden.py import
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

import numpy as np

import torch
import torch_npu

from golden import compute_golden

SO_NAME = "libbatched_small_matmul_ops.so"
OP_NAME = "batched_small_matmul"
DTYPE = torch.float32
ATOL = 1e-4
RTOL = 1e-4


def run_test(name, a_np, b_np, D, do_modulo):
    """运行单个测试用例，返回 (name, passed, max_diff)"""
    a = torch.from_numpy(a_np).to(DTYPE).npu()
    b = torch.from_numpy(b_np).to(DTYPE).npu()
    op_fn = getattr(torch.ops.npu, OP_NAME)
    y = op_fn(a, b, D, do_modulo)

    golden_np = compute_golden(a_np, b_np, do_modulo=do_modulo)
    golden = torch.from_numpy(golden_np).to(DTYPE).npu()

    max_diff = torch.max(torch.abs(y - golden)).item()
    passed = torch.allclose(y.cpu(), golden.cpu(), atol=ATOL, rtol=RTOL)
    return name, passed, max_diff


def main():
    # Resolve .so relative to the script's parent directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(script_dir, "..", "build", SO_NAME)
    if not os.path.exists(so_path):
        print(f"ERROR: {so_path} not found. Run 'cmake .. && make' first.")
        sys.exit(1)
    torch.ops.load_library(so_path)

    results = []

    # P1: D=4, Batch=10, no mod (T1对应)
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(10, 4, 4)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(10, 4, 4)).astype(np.float32)
    results.append(run_test("P1 D=4 B=10 noMod", a, b, 4, False))

    # P2: D=4, Batch=10, with mod (T2对应)
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(10, 4, 4)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(10, 4, 4)).astype(np.float32)
    results.append(run_test("P2 D=4 B=10 mod", a, b, 4, True))

    # P3: D=2, Batch=100 (T3对应)
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(100, 2, 2)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(100, 2, 2)).astype(np.float32)
    results.append(run_test("P3 D=2 B=100", a, b, 2, False))

    # P4: D=8, Batch=50 (T4对应)
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(50, 8, 8)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(50, 8, 8)).astype(np.float32)
    results.append(run_test("P4 D=8 B=50", a, b, 8, False))

    # P6: D=1, Batch=1000 (T6对应, Hadamard)
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(1000, 1, 1)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(1000, 1, 1)).astype(np.float32)
    results.append(run_test("P6 D=1 B=1000", a, b, 1, False))

    # P7: D=4, Batch=1 (single batch)
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(1, 4, 4)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(1, 4, 4)).astype(np.float32)
    results.append(run_test("P7 D=4 B=1", a, b, 4, False))

    # P8: D=4, Batch=8096 (large batch)
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(1000, 4, 4)).astype(np.float32)  # reduce to avoid OOM
    b = np.random.randint(0, 1000, size=(1000, 4, 4)).astype(np.float32)
    results.append(run_test("P8 D=4 B=1000", a, b, 4, False))

    # P10: Zero values
    a = np.zeros((10, 4, 4), dtype=np.float32)
    b = np.random.randint(0, 1000, size=(10, 4, 4)).astype(np.float32)
    results.append(run_test("P10 zeros", a, b, 4, False))

    # P11: Identity matrix
    a = np.eye(4, dtype=np.float32).reshape(1, 4, 4).repeat(5, axis=0)
    b = np.random.randint(0, 1000, size=(5, 4, 4)).astype(np.float32)
    results.append(run_test("P11 identity", a, b, 4, False))

    # Summary
    total = len(results)
    passed = sum(r[1] for r in results)
    failed = total - passed
    print(f"\n{'='*50}")
    print(f"PyTorch test results ({OP_NAME})")
    print(f"{'='*50}")
    for name, ok, diff in results:
        print(f"  {name}: {'PASSED' if ok else 'FAILED'} (Max diff={diff:.6e})")
    print(f"{'='*50}")
    print(f"Total: {total}, Passed: {passed}, Failed: {failed}")
    print(f"Status: {'PASSED' if failed == 0 else 'FAILED'}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
