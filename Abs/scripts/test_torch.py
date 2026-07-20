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
# PyTorch 通路测试脚本 (Abs 算子)
# ============================================================================

import sys
import os

import torch
import torch_npu

from golden import compute_golden

# [CONFIG] 算子配置
SO_NAME = "libabs_ops.so"    # .so 文件名，需与 CMakeLists.txt target 一致
OP_NAME = "abs"              # 算子名称，需与 register.cpp 注册名一致
DTYPE = torch.float32        # 数据类型
ATOL = 1e-6                  # 绝对容差
RTOL = 1e-6                  # 相对容差


def run_test(name, x):
    """运行单个测试用例，返回 (name, passed, max_diff)"""
    op_fn = getattr(torch.ops.npu, OP_NAME)
    y = op_fn(x.npu())
    golden = compute_golden(x).npu()
    max_diff = torch.max(torch.abs(y - golden)).item()
    passed = torch.allclose(y.cpu(), golden.cpu(), atol=ATOL, rtol=RTOL)
    return name, passed, max_diff


def main():
    # 加载算子库 — 从当前目录（build/）寻找
    so_path = os.path.join(os.getcwd(), SO_NAME)
    if not os.path.exists(so_path):
        print(f"ERROR: {so_path} not found. Run 'cmake .. && make' first.")
        sys.exit(1)
    torch.ops.load_library(so_path)

    results = []

    # P1: 随机数据 FP32
    x = torch.randn(8, 16, dtype=DTYPE)
    results.append(run_test("P1 random FP32", x))

    # P2: 全正 FP32
    x = torch.abs(torch.randn(8, 16, dtype=DTYPE))
    results.append(run_test("P2 all_positive", x))

    # P3: 全负 FP32
    x = -torch.abs(torch.randn(8, 16, dtype=DTYPE))
    results.append(run_test("P3 all_negative", x))

    # 汇总
    total = len(results)
    passed = sum(r[1] for r in results)
    failed = total - passed
    print(f"\n{'='*50}")
    print(f"PyTorch test results ({OP_NAME})")
    print(f"{'='*50}")
    for name, ok, diff in results:
        print(f"  {name}: {'PASSED' if ok else 'FAILED'} (Max diff={diff})")
    print(f"{'='*50}")
    print(f"Total: {total}, Passed: {passed}, Failed: {failed}")
    print(f"Status: {'PASSED' if failed == 0 else 'FAILED'}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
