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
# 结果验证脚本
# ============================================================================
# 用法: python verify_result.py <output.bin> <golden.bin> <D> <Batch>
# ============================================================================

import numpy as np
import sys


def verify_result(output_path, golden_path, D, Batch):
    total_elems = Batch * D * D
    output = np.fromfile(output_path, dtype=np.float32).reshape(Batch, D, D)
    golden = np.fromfile(golden_path, dtype=np.float32).reshape(Batch, D, D)

    if output.shape != golden.shape:
        print(f"Shape mismatch: output {output.shape} vs golden {golden.shape}")
        return False

    diff = np.abs(output - golden)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    # For fp32 matmul with small integer values, use reasonable tolerances
    # Main concern is the fp32 precision: values up to D*1000*1000 ≈ D*1e6
    # fp32 has ~7 digits precision, so relative error ~1e-7
    rtol = 1e-4
    atol = 1e-3

    if np.allclose(output, golden, rtol=rtol, atol=atol):
        print(f"Verification PASSED!")
        print(f"  Shape: {output.shape}, Dtype: float32")
        print(f"  Max diff: {max_diff:.6e}, Mean diff: {mean_diff:.6e}")
        return True
    else:
        print(f"Verification FAILED!")
        print(f"  Max diff: {max_diff:.6e}, Mean diff: {mean_diff:.6e}")
        mismatches = np.sum(diff > (atol + rtol * np.abs(golden)))
        print(f"  Mismatch count: {mismatches} / {total_elems}")
        # Print first few mismatches for debugging
        mismatch_indices = np.where(diff > (atol + rtol * np.abs(golden)))
        for idx in zip(*mismatch_indices[:5]):
            b, i, j = idx
            print(f"  [{b},{i},{j}] out={output[b,i,j]:.2f} gold={golden[b,i,j]:.2f} diff={diff[b,i,j]:.2e}")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python verify_result.py <output.bin> <golden.bin> <D> <Batch>")
        sys.exit(1)

    success = verify_result(sys.argv[1], sys.argv[2],
                            int(sys.argv[3]), int(sys.argv[4]))
    sys.exit(0 if success else 1)
