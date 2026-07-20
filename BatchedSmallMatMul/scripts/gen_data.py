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
# 测试数据生成脚本
# ============================================================================
# 用法:
#   python gen_data.py <D> <Batch> <doModulo>
#   D:        矩阵维度 (1-64)
#   Batch:    批次数 (>=1)
#   doModulo: 0/1 是否取模
#
# 生成:
#   input/input_a.bin  - A [Batch, D, D] float32
#   input/input_b.bin  - B [Batch, D, D] float32
#   input/params.txt   - D,Batch,doModulo (供 run.sh 读取)
#   output/golden.bin  - C [Batch, D, D] float32
# ============================================================================

import numpy as np
import os
import sys

from golden import compute_golden


def main():
    if len(sys.argv) < 4:
        print("Usage: python gen_data.py <D> <Batch> <doModulo>")
        sys.exit(1)

    D = int(sys.argv[1])
    Batch = int(sys.argv[2])
    doModulo = int(sys.argv[3])

    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    # Generate random input data
    # Using values in a reasonable range for fp32 precision
    np.random.seed(42)
    a = np.random.randint(0, 1000, size=(Batch, D, D)).astype(np.float32)
    b = np.random.randint(0, 1000, size=(Batch, D, D)).astype(np.float32)

    a.tofile("input/input_a.bin")
    b.tofile("input/input_b.bin")

    # Save params for run.sh
    with open("input/params.txt", "w") as f:
        f.write(f"D={D}\nBatch={Batch}\ndoModulo={doModulo}\n")

    # Compute golden
    golden = compute_golden(a, b, do_modulo=bool(doModulo))
    golden.tofile("output/golden.bin")

    print(f"Generated test data: D={D}, Batch={Batch}, doModulo={doModulo}")
    print(f"  input/input_a.bin: shape=({Batch},{D},{D}), dtype=float32")
    print(f"  input/input_b.bin: shape=({Batch},{D},{D}), dtype=float32")
    print(f"  output/golden.bin: shape=({Batch},{D},{D}), dtype=float32")


if __name__ == "__main__":
    main()
