/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

// ⚠️ Stream 同步反模式：
//   ❌ stream(false) + 函数调用 → 乱序
//   ✅ stream(true) + 函数调用 → 清 queue，安全

#include <cstdint>
#include "acl/acl.h"
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "../op_kernel/abs_tiling.h"

// extern 三个 dtype 核函数入口
extern "C" void abs_kernel_fp32(uint32_t blockDim, void* l2Ctrl, aclrtStream stream,
                                 uint8_t* x, uint8_t* y, uint8_t* tiling);
extern "C" void abs_kernel_fp16(uint32_t blockDim, void* l2Ctrl, aclrtStream stream,
                                 uint8_t* x, uint8_t* y, uint8_t* tiling);
extern "C" void abs_kernel_bf16(uint32_t blockDim, void* l2Ctrl, aclrtStream stream,
                                 uint8_t* x, uint8_t* y, uint8_t* tiling);

namespace ascend_kernel {

// Tiling 计算 — 与 main() 中的 ComputeTiling 逻辑一致
AbsTilingData ComputeTilingForTorch(int64_t dim0, int64_t elemBytes,
                                    int64_t ubSize, int64_t bufferNum,
                                    int64_t availableCoreNum)
{
    static constexpr int64_t MIN_TILING_BITS = 32768;
    static constexpr int64_t ELEM_ALIGN_FACTOR = 512;
    static constexpr int64_t ALIGN_256 = 256;

    AbsTilingData tiling;
    int64_t minDtypeBits = elemBytes * 8;

    tiling.coreNum = (dim0 * minDtypeBits + MIN_TILING_BITS - 1) / MIN_TILING_BITS;
    tiling.coreNum = static_cast<int32_t>(std::min(
        static_cast<int64_t>(tiling.coreNum), availableCoreNum));

    tiling.blockFormer = ((dim0 + tiling.coreNum - 1) / tiling.coreNum
        + ELEM_ALIGN_FACTOR - 1) / ELEM_ALIGN_FACTOR * ELEM_ALIGN_FACTOR;
    tiling.blockNum = (dim0 + tiling.blockFormer - 1) / tiling.blockFormer;

    int64_t bufferDivisor = bufferNum * elemBytes;
    int64_t maxElemNum = ubSize / bufferDivisor;
    int64_t alignFactor = ALIGN_256 * 8 / elemBytes;
    tiling.ubFormer = (maxElemNum / alignFactor) * alignFactor;

    tiling.ubLoopOfFormerBlock = (tiling.blockFormer + tiling.ubFormer - 1) / tiling.ubFormer;
    tiling.ubTailOfFormerBlock = tiling.blockFormer - (tiling.ubLoopOfFormerBlock - 1) * tiling.ubFormer;

    int64_t blockTail = dim0 - (tiling.blockNum - 1) * tiling.blockFormer;
    tiling.ubLoopOfTailBlock = (blockTail + tiling.ubFormer - 1) / tiling.ubFormer;
    tiling.ubTailOfTailBlock = blockTail - (tiling.ubLoopOfTailBlock - 1) * tiling.ubFormer;

    tiling.dim0 = dim0;
    return tiling;
}

at::Tensor abs_torch(const at::Tensor& x)
{
    auto scalarType = x.scalar_type();
    TORCH_CHECK(scalarType == at::kFloat || scalarType == at::kHalf || scalarType == at::kBFloat16,
        "dtype must be float, half or bfloat16, got ", scalarType);
    TORCH_CHECK(x.is_privateuseone(), "x must be on NPU");

    at::Tensor y = at::empty_like(x);

    int64_t totalElements = x.numel();
    TORCH_CHECK(totalElements > 0, "input tensor must not be empty");

    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);

    // 查询核数
    int32_t deviceId = -1;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    auto ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && availableCoreNum > 0, "failed to get NPU core count");

    // 按 dtype 选择 kernel 入口和 bufferNum
    int64_t elemBytes = static_cast<int64_t>(x.element_size());
    int64_t ubSize = 196608;  // 192KB (DAV_2201)
    int64_t bufferNum;
    void (*kernelFn)(uint32_t, void*, aclrtStream, uint8_t*, uint8_t*, uint8_t*) = nullptr;

    if (scalarType == at::kFloat) {
        bufferNum = BUFFER_NUM * 2;           // FP32: 2×2 = 4 份 × 4B = 16B
        kernelFn = (decltype(kernelFn))abs_kernel_fp32;
    } else if (scalarType == at::kHalf) {
        bufferNum = BUFFER_NUM * 2;           // FP16: 2×2 = 4 份 × 2B = 8B
        kernelFn = (decltype(kernelFn))abs_kernel_fp16;
    } else {  // kBFloat16
        bufferNum = BUFFER_NUM * 2 + 1;       // BF16: 2×2 份 × 2B + 1 tmp × 4B = 12B
        kernelFn = (decltype(kernelFn))abs_kernel_bf16;
    }

    // Tiling 计算
    AbsTilingData tiling = ComputeTilingForTorch(totalElements, elemBytes, ubSize,
        bufferNum, availableCoreNum);
    uint32_t blockNum = static_cast<uint32_t>(tiling.blockNum);

    // Tiling 数据搬到 device
    at::Tensor tilingTensor = at::empty(
        {static_cast<int64_t>(sizeof(AbsTilingData))},
        x.options().dtype(at::kByte));
    aclrtMemcpy(tilingTensor.mutable_data_ptr(), sizeof(AbsTilingData),
        &tiling, sizeof(AbsTilingData), ACL_MEMCPY_HOST_TO_DEVICE);

    // 调用 kernel
    kernelFn(blockNum, nullptr, aclStream,
        reinterpret_cast<uint8_t*>(x.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(y.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()));

    return y;
}

} // namespace ascend_kernel
