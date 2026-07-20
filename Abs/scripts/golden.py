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
#
# 本文件被 gen_data.py 和 test_torch.py 共同引用，
# 修改此处即同时更新两条通路的 golden 基准。
# ============================================================================

import numpy as np


def compute_golden(x):
    """计算 Abs 算子的参考输出 (numpy.abs).

    Args:
        x: numpy array 或 torch.Tensor

    Returns:
        与输入同类型的参考输出
    """
    return np.abs(x)
