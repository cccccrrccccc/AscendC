/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include "ops.h"

namespace {

// 注册算子签名: batched_small_matmul(Tensor a, Tensor b, int D, bool doModulo) -> Tensor c
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("batched_small_matmul(Tensor a, Tensor b, int D, bool doModulo) -> Tensor");
}

// 绑定 NPU 实现
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m)
{
    m.impl("batched_small_matmul", TORCH_FN(ascend_kernel::batched_small_matmul_torch));
}

// 绑定 Meta 实现（torch.compile / fx 需要）
at::Tensor batched_small_matmul_meta(const at::Tensor& a, const at::Tensor& b,
                                      int64_t D, bool doModulo)
{
    return at::empty_like(a);
}

TORCH_LIBRARY_IMPL(npu, Meta, m)
{
    m.impl("batched_small_matmul", &batched_small_matmul_meta);
}

} // namespace
