/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Stream 同步模式：使用 stream(true) 清 queue，确保与之前 NPU 操作的正确同步
//
// 修订 (REVIEW.md Round 0):
//   - P0#1: UB_SIZE 改用 aclrtGetDeviceInfo(ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE) 运行时获取

#include <cstdint>
#include <cmath>
#include "acl/acl.h"
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "../op_kernel/batched_small_matmul_tiling.h"

// extern 声明 kernel 入口
extern "C" void batched_small_matmul_kernel(uint32_t blockDim, void *l2Ctrl, aclrtStream stream,
                                             uint8_t *a, uint8_t *b, uint8_t *c, uint8_t *tiling);

// 32 字节对齐
inline uint32_t Align32(uint32_t sizeBytes) {
    return ((sizeBytes + 31) / 32) * 32;
}

/**
 * @brief 运行时获取 Vector Core 的 UB Buffer 大小 (Bytes)
 *
 * 使用 aclrtGetDeviceInfo 查询 ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE，
 * 避免硬编码 UB_SIZE。支持不同 NPU 架构。
 */
inline uint32_t GetUbSize(int32_t deviceId) {
    int64_t ubSize = 0;
    aclError ret = aclrtGetDeviceInfo(deviceId,
        ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &ubSize);
    if (ret != ACL_SUCCESS || ubSize <= 0) {
        return 192 * 1024; // fallback to DAV_2201 default
    }
    return static_cast<uint32_t>(ubSize);
}

namespace ascend_kernel {

at::Tensor batched_small_matmul_torch(const at::Tensor& a, const at::Tensor& b,
                                       int64_t D, bool doModulo)
{
    TORCH_CHECK(a.scalar_type() == at::kFloat, "only FP32 supported");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have the same dtype");
    TORCH_CHECK(a.is_privateuseone(), "a must be on NPU");
    TORCH_CHECK(b.is_privateuseone(), "b must be on NPU");
    TORCH_CHECK(a.dim() == 3, "a must be 3D [Batch, D, D]");
    TORCH_CHECK(b.dim() == 3, "b must be 3D [Batch, D, D]");
    TORCH_CHECK(a.size(1) == a.size(2) && a.size(1) == D, "a shape mismatch with D");
    TORCH_CHECK(b.size(1) == b.size(2) && b.size(1) == D, "b shape mismatch with D");
    TORCH_CHECK(a.size(0) == b.size(0), "a and b must have same Batch");

    int32_t Batch = a.size(0);
    at::Tensor c = at::empty_like(a);

    // stream(true) 在返回 ACL stream 前会清 queue，确保与之前 NPU 操作的正确同步
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);

    // Tiling 计算
    BatchedSmallMatMulTiling tiling;
    tiling.totalBatch = Batch;
    tiling.D = static_cast<int32_t>(D);
    tiling.doModulo = doModulo ? 1 : 0;

    // 多核切分
    int32_t deviceId = 0;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    auto ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && availableCoreNum > 0, "failed to get NPU core count");

    // 运行时获取 UB 大小
    uint32_t ubSize = GetUbSize(deviceId);

    uint32_t coreNum = (uint32_t)std::min(availableCoreNum, (int64_t)Batch);

    // Use floor division to avoid negative tailBatch
    tiling.perCore = Batch / coreNum;
    tiling.tailBatch = Batch - tiling.perCore * (coreNum - 1);
    // If perCore is 0, we have more cores than batches; use exactly Batch cores
    if (tiling.perCore == 0) {
        tiling.perCore = 1;
        coreNum = Batch;
        tiling.tailBatch = 1;
    }
    tiling.coreNum = coreNum;

    // UB 切分（单缓冲：A + B + C + scratch）
    uint32_t itemSize = D * D * sizeof(float);
    uint32_t itemSizeAligned = Align32(itemSize);
    uint32_t perBatchUb = 3 * itemSizeAligned;
    uint32_t scratchUb = 3 * Align32(D * sizeof(float));
    uint32_t effectiveUb = (ubSize > scratchUb) ? (ubSize - scratchUb) : ubSize;
    tiling.ubBatchPerIter = effectiveUb / perBatchUb;
    if (tiling.ubBatchPerIter > (uint32_t)tiling.perCore) {
        tiling.ubBatchPerIter = tiling.perCore;
    }
    if (tiling.ubBatchPerIter < 1) {
        tiling.ubBatchPerIter = 1;
    }
    tiling.iterPerCore = (tiling.perCore + tiling.ubBatchPerIter - 1) / tiling.ubBatchPerIter;

    uint32_t blockNum = coreNum;

    // Tiling 数据搬到 device
    at::Tensor tilingTensor = at::empty(
        {static_cast<int64_t>(sizeof(BatchedSmallMatMulTiling))},
        a.options().dtype(at::kByte));
    aclrtMemcpy(tilingTensor.mutable_data_ptr(), sizeof(BatchedSmallMatMulTiling),
        &tiling, sizeof(BatchedSmallMatMulTiling), ACL_MEMCPY_HOST_TO_DEVICE);

    // 调用 kernel
    batched_small_matmul_kernel(blockNum, nullptr, aclStream,
        reinterpret_cast<uint8_t*>(a.data_ptr()),
        reinterpret_cast<uint8_t*>(b.data_ptr()),
        reinterpret_cast<uint8_t*>(c.data_ptr()),
        reinterpret_cast<uint8_t*>(tilingTensor.data_ptr()));

    return c;
}

} // namespace ascend_kernel
