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
# 测试数据生成脚本 (Abs 算子)
# ============================================================================

import numpy as np
import os

from golden import compute_golden

os.makedirs("input", exist_ok=True)
os.makedirs("output", exist_ok=True)

# [CONFIG] 数据规格参数 — 与 abs.asc 中 main 函数保持一致
TOTAL_LENGTH = 4096 * 8    # 总元素数
DTYPE = np.float32          # 数据类型

# 生成输入数据
x = np.random.randn(TOTAL_LENGTH).astype(DTYPE)

x.tofile("input/input_x.bin")

# 计算 golden
golden = compute_golden(x)
golden.tofile("output/golden.bin")

print(f"Generated test data: {TOTAL_LENGTH} elements, dtype={DTYPE}")
print(f"  input/input_x.bin: {x.shape}, {x.dtype}")
print(f"  output/golden.bin: {golden.shape}, {golden.dtype}")
