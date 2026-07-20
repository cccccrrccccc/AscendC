/**
 * NPU BatchedSmallMatMul C API — 供外部 C/C++ 程序链接调用
 */

#pragma once
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

void* npu_matmul_init(int32_t deviceId);
void  npu_matmul_destroy(void* handle);
int   npu_matmul_batch(void* handle, int32_t D, int32_t batch,
                       const float* hA, const float* hB, float* hC,
                       int32_t doModulo);

#ifdef __cplusplus
}
#endif
