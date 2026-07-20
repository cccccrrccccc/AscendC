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
# Golden 计算（双通路共用）
# ============================================================================
# 计算 C_b = A_b × B_b 并可选取模 1e9+7
# 支持 numpy (直调通路) 和 torch.Tensor (PyTorch 通路)

import numpy as np

MOD = 1000000007


def compute_golden(a, b, do_modulo=False):
    """计算批量小矩阵乘法的参考输出。

    Args:
        a: numpy array or torch.Tensor, shape [Batch, D, D]
        b: numpy array or torch.Tensor, shape [Batch, D, D]
        do_modulo: 是否对结果取模 1e9+7

    Returns:
        numpy array or torch.Tensor, shape [Batch, D, D]
    """
    # Detect type (numpy or torch)
    is_torch = hasattr(a, 'device')  # crude torch check

    if is_torch:
        import torch
        c = torch.matmul(a.float(), b.float())
        if do_modulo:
            c = torch.remainder(c, MOD).to(a.dtype)
    else:
        c = np.matmul(a.astype(np.float64), b.astype(np.float64))
        if do_modulo:
            c = np.remainder(c, MOD)
        c = c.astype(np.float32)

    return c
