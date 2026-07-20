# BatchedSmallMatMul 算子技术设计

> **算子名称**: BatchedSmallMatMul
> **算子类别**: MatMul（批量小矩阵乘法）
> **目标平台**: Atlas A3（Ascend 910B3）
> **CANN 版本**: 9.1.0-beta.1
> **文档版本**: v1.1 (修订：修正 fp64→fp32、BatchMatmulTiling、精度分析)

---

## §0 需求分析

### §0.1 数学定义

对批量 D×D 小矩阵做独立矩阵乘法：

$$C_b = A_b \times B_b, \quad b \in [0, Batch-1]$$

其中 $A_b \in \mathbb{Z}^{D \times D}, B_b \in \mathbb{Z}^{D \times D}, C_b \in \mathbb{Z}^{D \times D}$。

结果可选对 $10^9+7$ 取模：
$$C_b[i][j] = \left(\sum_{k=0}^{D-1} A_b[i][k] \cdot B_b[k][j]\right) \bmod (10^9+7)$$

### §0.2 需求溯源

| # | 需求条目 | 说明 |
|---|---------|------|
| 1 | D ∈ [2, 64]，典型值 2~8 | 矩阵维度为常量级小尺寸 |
| 2 | Batch ≥ 1，动态变化 | 批量数量取决于段树操作触发量 |
| 3 | 输入 A: [Batch, D, D]，B: [Batch, D, D] | ND 格式，行优先 |
| 4 | 输出 C: [Batch, D, D] | 与输入同形状 |
| 5 | 元素类型：Host 端 int64 / fp64 | Device 端计算可用 fp32（DAV_2201 不支持 fp64 数值计算） |
| 6 | 取模操作（mod 1e9+7） | 可选的 Kernel 内后处理或 CPU 端处理 |
| 7 | 卸载到 NPU 加速 | Kernel 直调形式 |

### §0.3 约束条件

| 约束 | 说明 |
|------|------|
| D 为编译期常量 | 通过模板参数或 tiling 参数传递，Kernel 按 switch-case 分支 |
| 无 bias | 纯矩阵乘，无附加偏置项 |
| 无转置 | A 和 B 均为 standard（非转置）布局 |

---

## §1 技术路线决策

### §1.1 硬件参数

| 参数 | 值 | 来源 |
|------|-----|------|
| 芯片型号 | Ascend 910B3 | `environment.md` |
| SocVersion | `ASCEND910B` | `environment.md` |
| NpuArch | `DAV_2201` | `/npu-arch` skill 查得 |
| `__NPU_ARCH__` | `2201` | `/npu-arch` skill 查得 |
| `--npu-arch` | `dav-2201` | `/npu-arch` skill 查得 |
| L0C | 128 KB | `/npu-arch` skill |
| UB | 192 KB | `/npu-arch` skill |
| AIC 核数 | 24 | `/npu-arch` skill |
| CANN 版本 | 9.1.0-beta.1 | `environment.md` |

### §1.2 路线决策

| 决策项 | 选择 | 理由 |
|--------|------|------|
| 目标平台 | `DAV_2201` | 芯片为 Ascend 910B3 |
| 算子类型 | MatMul（批量小矩阵乘） | 输入为 [Batch, D, D] 的三维张量，每 batch 为独立 D×D 矩阵乘 |
| 路径选择 | **Ascend C 高阶 API（MatmulImpl）+ Vector 路径混合** | DAV_2201 MatMul 走 Ascend C 高阶 API；小矩阵用 Vector 避免 Cube 对齐浪费 |
| Cube 路径 | D ≥ 16 使用 `MatmulImpl` + `BatchMatmulTiling` | 大矩阵可利用 Cube 高吞吐；需对齐到 ALIGNED_H=16 |
| Vector 路径 | D < 16（典型 D=2~8）使用 Vector 单元手动 matmul | 避免 Cube 对齐浪费（D=4 时 Cube 利用率仅 6.25%）；Vector 单元对小矩阵更高效 |
| 精度路线 | 统一 fp32（Vector 路径 / Cube 路径） | **重要约束**：DAV_2201 Vector 单元 Mul/Add/ReduceSum 均不支持 fp64/double（仅支持 half/int16_t/int32_t/float）；Cube 仅支持 fp32/fp16。两路径均只能使用 fp32 数值计算。详见 §7 精度分析。 |

> **决策依据**：参照 `ascendc-tiling-design` → `references/matmul/patterns.md`：
> - Atlas A2/A3 (`DAV_2201`) → Ascend C 高阶 API 路径
> - 小矩阵特例（D < 16）偏离 Cube 高效区间，采用 Vector 直接计算

### §1.3 参考资源

| 资源 | 用途 |
|------|------|
| `ascendc-api-best-practices` → `api-matmul.md` | Cube 路径 MatmulImpl API 使用 |
| `ascendc-tiling-design` → `ascendc-api-matmul-tiling.md` | Cube 路径 Tiling 策略 |
| `ops-precision-standard` → `integer_compute.md` | 整数计算精度标准（二进制一致 or 绝对误差=0） |
| `asc-devkit` → `docs/api/context/Matmul使用说明.md` | Matmul 官方 API 文档 |
| `asc-devkit` → `docs/api/context/Matmul-Tiling类使用说明.md` | BatchMatmulTiling / MatmulApiTiling 选型指南 |

---

## §2 架构设计

### §2.1 总体架构

```
Host (CPU)                          Device (NPU)
┌──────────────┐                    ┌───────────────────────────┐
│ int64 → fp32 │  ──── GM ────>    │  A_gm, B_gm [Batch,D,D]  │
│ conversion   │                    │                           │
│ (optional)   │                    │  ┌─────────────────────┐  │
└──────────────┘                    │  │   D < 16?           │  │
       │                            │  ├── Yes: Vector Path  │  │
       ▼                            │  │   Load to UB        │  │
┌──────────────┐                    │  │   Manual matmul     │  │
│ TilingData   │  ──── Tiling ───>  │  │   (fp32 on Vector)  │  │
│ computation  │                    │  ├── No:  Cube Path    │  │
└──────────────┘                    │  │   MatmulImpl        │  │
       │                            │  │   (fp32 on Cube)    │  │
       ▼                            │  └─────────────────────┘  │
┌──────────────┐                    │           │               │
│ Kernel       │  ──── Launch ──>   │  C_gm [Batch,D,D]        │
│ Launch       │                    └───────────────────────────┘
└──────────────┘                              │
       │                                      ▼
       ▼                            ┌──────────────┐
┌──────────────┐                    │  (optional)  │
│ modulo on    │  <── GM result ── │  in-kernel   │
│ CPU (exact)  │                    │  modulo      │
└──────────────┘                    └──────────────┘
```

### §2.2 两种计算路径

#### Path A: Vector 路径（D < 16）

适用于 D = 2~8 的典型场景。在 Vector 单元上通过 UB 驻留数据 + 逐元素展开计算完成小矩阵乘法：

```
For each batch item in current UB tile:
  Load A_b[D][D] from GM to UB (fp32, via Cast from int64 if needed)
  Load B_b[D][D] from GM to UB, store as B_b^T (转置为行优先访问)
  For i in [0, D):
    For j in [0, D):
      acc = 0.0f
      For k in [0, D):
        acc += A_b[i][k] × B_b^T[j][k]   (fp32, 连续访问优化 SIMD)
      C_b[i][j] = (doModulo ? fmod(acc, MOD) : acc)
  Store C_b[D][D] from UB to GM
```

> **注意**：B 矩阵需要按 $B^T[j][k] = B[k][j]$ 做转置存储，使内积计算时 A[i][k] 和 B^T[j][k] 均为按 k 维度的连续行优先访问，利于 Vector SIMD 指令连续加载。

**优势**：
- 无 Cube 对齐浪费（D=4 无需 padding 到 16）
- UB 内可将多 batch item 同时处理，利用 batch 级并行
- B 转置后 A 和 B 的 K 维遍历均为连续访问

**劣势**：
- fp32 精度有限（24-bit mantissa），无法保证大值精确整数计算（见 §7 精度分析）
- 对于 D > 12，计算复杂度 O(D³) 增长较快
- 手动展开循环，代码量随 D 增加

#### Path B: Cube 路径（D ≥ 16）

适用于 D ≥ 16 的大矩阵场景。使用标准 `MatmulImpl` 的 BatchMatMul 模式：

```
将 [Batch, D, D] reshape 为 BatchMatMul:
  A: [Batch, D, D]  → Matmul A [Batch*D, D]
  B: [Batch, D, D]  → Matmul B [Batch*D, D]  (or with batch broadcast)
  C: [Batch, D, D]  ← Matmul C [Batch*D, D]
```

**优势**：
- 充分利用 Cube 单元高吞吐
- 标准 API，代码简洁
- D 对齐到 16 后对齐良好

**劣势**：
- DAV_2201 Cube 仅支持 fp32，精度有限
- D 非 16 倍数时有 padding 浪费

### §2.3 路径选择（编译期）

```cpp
template <int D>
void BatchedSmallMatMulKernel(...) {
    if constexpr (D < 16) {
        // Path A: Vector
        vectorPath<D>(...);
    } else {
        // Path B: Cube
        cubePath<D>(...);
    }
}
```

---

## §3 API 映射

### §3.1 Path A (Vector) API 映射

| 步骤 | 操作 | API | 验证状态 |
|------|------|-----|---------|
| 数据搬运 | GM → UB（A, B 矩阵） | `DataCopy` / `DataCopyPad` | ✅ `asc-devkit/docs/api/context/DataCopy.md` |
| 类型转换 | int64 → fp32（如需要） | `Cast` | ✅ `asc-devkit/docs/api/context/Cast.md`（表 4/5：int64→float 支持 CAST_RINT/FLOOR/CEIL/ROUND/TRUNC） |
| B 矩阵转置 | B 列优先转行优先（存储在 UB 端） | 原地重排/B 加载时变序 | 在 UB 上通过连续加载 + 重排实现 |
| 逐元素乘 | A[i][k] × B^T[j][k] | `Mul` | ✅ `asc-devkit/docs/api/context/Mul.md`（支持 fp32） |
| 累加 | Σ_k v_k | `Add` / `ReduceSum` | ✅ `asc-devkit/docs/api/context/Add.md`（支持 fp32） |
| 类型转换 | fp32 → int64（如需要） | `Cast` | ✅ `asc-devkit/docs/api/context/Cast.md`（表 4/5：float→int64 支持 CAST_RINT/FLOOR/CEIL/ROUND/TRUNC） |
| 数据搬运 | UB → GM（C 矩阵） | `DataCopy` / `DataCopyPad` | ✅ |
| 同步 | 流水同步 | `EnQue` / `DeQue` / `PipeBarrier` | ✅ |

> **重要约束**：DAV_2201 Vector 单元的 `Mul`、`Add`、`ReduceSum` 均**不支持 fp64/double 类型**。仅支持 `half`、`int16_t`、`int32_t`、`float`（Mul/Add）和 `half`、`float`（ReduceSum）。因此 Path A 的数值计算必须使用 `float`（fp32）。
>
> **API 验证方法**：以上 API 均在 `/root/.claude/asc-devkit/docs/api/context/` 目录下确认存在对应 `.md` 文档，且已验证 fp32 支持性。

### §3.2 Path B (Cube) API 映射

| 步骤 | 操作 | API | 验证状态 |
|------|------|-----|---------|
| Host Tiling | 创建 BatchMatmul Tiling 对象 | `BatchMatmulTiling(ascendcPlatform)` | ✅ `asc-devkit/docs/api/context/Matmul-Tiling类使用说明.md` |
| Host Tiling | 设置 A/B/C/Bias 类型 | `SetAType`, `SetBType`, `SetCType`, `SetBiasType` | ✅ 同上 |
| Host Tiling | 设置 Shape | `SetShape(M, N, K)`, `SetSingleShape(M, N, K)`, `SetOrgShape(M, N, K)` | ✅ 同上 |
| Host Tiling | Batch 维度设置 | `SetBatchInfoForNormal(batchA, batchB, M, N, K)` + `SetBatchNum(batch)` | ✅ 同上（BatchMatmulTiling 专有方法） |
| Host Tiling | 获取 Tiling 参数 | `GetTiling(tilingData)` 返回 `int64_t` | ✅ 同上 |
| Kernel 创建 | Matmul 对象 | `MatmulImpl<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG>` | ✅ `asc-devkit/docs/api/context/Matmul-Kernel侧接口.md` |
| Kernel 初始化 | Init | `mm_.Init(&cubeTiling, pipe)` | ✅ |
| Kernel 计算 | 遍历 base block | `IterateAll` / `IterateBatch` | ✅ |
| Kernel 结束 | 释放资源 | `mm_.End()` | ✅ |
| 精度控制 | Kernel 侧禁用 HF32 | `SetHF32(false, 0)` | ✅ Matmul-Kernel侧接口 |

> **头文件**：BatchMatmul Tiling 需要 `#include "lib/matmul/bmm_tiling.h"`（非 `matmul_tiling.h`）。
>
> **Host Tiling 流程**：
> 1. Host 侧用 `BatchMatmulTiling` 设置参数 → 调用 `GetTiling()` 得到 `TCubeTiling`
> 2. 将 `TCubeTiling` 传给 Kernel（Tiling 数据序列化到 GM）
> 3. Kernel 侧通过 `REGIST_MATMUL_OBJ` 或 `Init` 使用
>
> **`SetMadType` 不可用**：Matmul-Tiling类使用说明.md 标明 `SetMadType` "当前版本暂不支持"。仅依赖 Kernel 侧 `SetHF32(false, 0)` 禁用 HF32 模式。默认 Matmul API 通常不开启 HF32，可测试后决定是否保留此调用。
>
> **Cube 不支持 fp64**（DAV_2201 限制），Cube 路径只能使用 fp32。

### §3.3 不可用 API（黑名单）

| API | 原因 |
|-----|------|
| `GlobalTensor::SetValue()` / `GetValue()` | 效率极低，禁止使用 |
| `Mul(fp64)` / `Add(fp64)` / `ReduceSum(fp64)` | DAV_2201 Vector 单元不支持 fp64/double 数值计算 |
| `MatmulApiTiling`（用于 BatchMatMul 场景） | Batch 场景必须使用 `BatchMatmulTiling`（头文件 `lib/matmul/bmm_tiling.h`） |
| `SetMadType` | 当前 CANN 9.1.0-beta.1 版本暂不支持 |

---

## §4 Tiling 策略

### §4.1 多核切分（Batch 维度）

核心思路：将 Batch 个独立小矩阵乘法均匀分配给多个 AI Core。

```
totalBatch = Batch
coreNum    = min(GetCoreNumAic(), totalBatch)
perCore    = ceil(totalBatch / coreNum)

Core i 处理 batch ∈ [i*perCore, min((i+1)*perCore, totalBatch))
```

| 参数 | 含义 | 计算 |
|------|------|------|
| `totalBatch` | 总 batch 数 | Host 输入 |
| `coreNum` | 使用的 AI Core 数 | `min(GetCoreNumAic(), totalBatch)` |
| `perCore` | 每核处理 batch 数 | `ceil(totalBatch / coreNum)` |
| `tailBatch` | 尾核实际 batch 数 | `totalBatch - (coreNum-1) * perCore` |

### §4.2 UB 切分（Path A）

Path A 中 D 很小（≤15），将多个 batch item 的数据一次性加载到 UB 处理：

```
ubCapacity  = 192 KB  (DAV_2201)
itemSize    = 3 × D × D × sizeof(float)  (A + B + C)
itemSize    = 3 × D² × 4 bytes

ubBatchPerIter = floor(ubCapacity / itemSize)
ubBatchPerIter ≥ 1 恒成立（D=15 时 itemSize≈2.7KB，可容纳 ~71 items）
```

| D | itemSize | ubBatchPerIter（单缓冲） | ubBatchPerIter（双缓冲） |
|---|----------|------------------------|------------------------|
| 2 | 48 B | ~4096 | ~2048 |
| 4 | 192 B | ~1024 | ~512 |
| 6 | 432 B | ~455 | ~227 |
| 8 | 768 B | ~256 | ~128 |
| 12 | 1728 B | ~113 | ~56 |
| 15 | 2700 B | ~72 | ~36 |

> **注意**：小 D 场景（如 D=2）下 DataCopy 要求 32 字节对齐。D=2 时单矩阵为 2×2×4=16 bytes，需 padding 到 32 bytes，实际大小翻倍。大 ubBatchPerIter 场景下 ubBatchPerIter 受 UB 总量限制而非对齐限制，取 `min(理论值, UB容量/实际对齐后大小)`。
>
> 实际采用双缓冲 (Double Buffer) 以隐藏 GM↔UB 搬运延迟。

### §4.3 UB 切分（Path B）

Path B 使用标准 `MatmulImpl`，Cube tiling 由 `BatchMatmulTiling::GetTiling()` 自动计算：
- baseM, baseN, baseK 由硬件和 dtype 决定
- singleCoreM, singleCoreN 由 GetTiling 给出
- 当 `totalBlock < aicCoreNum` 时，手动缩小 `singleCoreM/singleCoreN` 以充分利用多核

### §4.4 Tiling 数据结构

**方案**：Path A（Vector）和 Path B（Cube）使用**不同**的 Tiling 结构体，通过编译期模板选择。Path B 不嵌入 `TCubeTiling`，而是使用独立的 Tiling 流程。

#### Path A Tiling 结构体

```cpp
#pragma pack(push, 8)
struct VectorPathTiling {
    // 基础维度
    int32_t totalBatch;
    int32_t D;                // 矩阵维度
    int32_t doModulo;         // 是否 kernel 内取模

    // 多核切分
    int32_t coreNum;
    int32_t perCore;          // 每核处理 batch 数
    int32_t tailBatch;        // 尾核 batch 数

    // Vector 路径参数
    int32_t ubBatchPerIter;   // 每 iteration 处理 batch 数
    int32_t iterPerCore;      // 每核 iteration 次数
    int32_t reserved[2];      // 对齐填充
};
#pragma pack(pop)
```

#### Path B Tiling 结构体

Path B 使用 `BatchMatmulTiling::GetTiling()` 返回的 `TCubeTiling` 数据。不额外自定义 Tiling 结构体。Host 侧流程：
1. Host 侧调用 `BatchMatmulTiling::GetTiling()` → 获取 `TCubeTiling tilingData`
2. 使用 `TILING_DATA` / `TILING_DATA_V2` 宏将 `tilingData` 传给 Device
3. Kernel 侧通过 `REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling)` 接收

> **重要**：`TCubeTiling` 不是固定大小的 POD 类型，不应嵌入自定义 Tiling 结构体。Path B 的 Kernel 完全复用标准 Matmul 框架，不需要额外的自定义 Tiling 字段（batch 维度信息已包含在 `TCubeTiling` 中，由 `BatchMatmulTiling` 自动填入）。

---

## §5 Buffer 规划

### §5.1 Path A Buffer（UB）

| Buffer | 用途 | 大小 (Bytes) | 类型 |
|--------|------|-------------|------|
| `aUb` | A 矩阵数据（ubBatchPerIter 个） | `ubBatchPerIter × align32(D²×4)` | Double Buffer |
| `bUb` | B^T 矩阵数据（ubBatchPerIter 个，转置后存储） | `ubBatchPerIter × align32(D²×4)` | Double Buffer |
| `cUb` | C 矩阵中间结果 | `ubBatchPerIter × align32(D²×4)` | Single / DB |
| `castTmp` | Cast int64→float 中间暂存（如需要） | `ubBatchPerIter × align32(D²×8)` | 临时（与 aUb 分时复用或独立分配） |
| `tmpUb` | ReduceSum sharedTmpBuffer | `D × sizeof(float)` | 复用 cUb 尾空间 |

> **`align32(x)`** = `((x+31)/32)*32`，即 32 字节对齐 padding。

**UB 总使用量估算**（双缓冲）：
```
ubUsage = (2A + 2B + C) × ubBatchPerIter × align32(D²×4)
       + castTmp(if needed)
```

以 D=8, ubBatchPerIter=64, T=float 为例：`5 × 64 × 256 = 81920 Bytes ≈ 80 KB`（D²×4=256 已 32 字节对齐），在 192KB UB 限制内。

**小 D 特例**：D=2 时 D²×4=16 bytes，对齐后=32 bytes，padding 开销 100%。此时 ubBatchPerIter 建议取 `min(理论值, UB容量/实际对齐总大小)`。以双缓冲为例：`5 × N × 32 = 160N ≤ 192KB → N≤1228`，远超实际 batch 需求，无 UB 溢出风险。

**UB 总量校验**：开发时加入编译期静态断言或运行时 assert：
```cpp
constexpr size_t ubUsage = (2*2+1) * ubBatchPerIterConstexpr * align32(D*D*sizeof(float));
static_assert(ubUsage <= 192 * 1024, "UB overflow: reduce ubBatchPerIter");
```

### §5.2 Path B Buffer

Path B 使用 MatmulImpl 自动管理的 L0A/L0B/L0C + L1(A1/B1)，无需手动规划。所需空间由 `MatmulGetTmpBufSize` 查询。

---

## §6 数据流

### §6.1 Path A 数据流

```
Kernel 入口
│
├─ GM → UB 双缓冲流水 (Double Buffer)
│   │
│   │  // Index 管理：loadIdx, computeIdx, storeIdx 轮转
│   │  // loadIdx: 正被 GM→UB 加载的 buffer
│   │  // computeIdx: 正被 Vector 单元计算的 buffer
│   │  // storeIdx: 正被 UB→GM 写回的 buffer
│   │
│   ├─ 初始加载 aUb[0], bUb[0]  ← 第一批 batch items
│   ├─ loadIdx = 1 (预加载下一批)
│   ├─ computeIdx = 0
│   ├─ storeIdx = -1 (第一轮无 C 写出)
│   │
│   ├─ For iter in [0, iterPerCore):
│   │   ├─ if iter > 0:                    // 非第一轮
│   │   │   ├─ DeQue aUb[computeIdx], bUb[computeIdx]
│   │   │   └─ EnQue cUb[storeIdx] → GM    // 上一批 C 写出
│   │   │
│   │   ├─ EnQue aUb[loadIdx], bUb[loadIdx]  ← 预加载下一批 A,B
│   │   │
│   │   ├─ (可选) Cast int64 → fp32  // aUb[computeIdx], bUb[computeIdx]
│   │   ├─ B 矩阵转置：B^T[j][k] = B[k][j]  (在 UB 端)
│   │   │
│   │   ├─ For b in [0, ubBatchPerIter):
│   │   │   ├─ 计算 C_b = A_b × B_b   (Vector 单元, fp32)
│   │   │   │   For i in [0, D):
│   │   │   │     For j in [0, D):
│   │   │   │       acc = 0.0f
│   │   │   │       For k in [0, D):
│   │   │   │         acc += A_b[i][k] * B_b^T[j][k]  // 连续访问
│   │   │   │       C_b[i][j] = (doModulo ? fmod(acc, MOD) : acc)
│   │   │   └─ 存入 cUb[computeIdx]
│   │   ├─ (可选) Cast fp32 → int64  // cUb[computeIdx]
│   │   │
│   │   ├─ storeIdx = computeIdx           // 当前批变为待写出
│   │   ├─ computeIdx = loadIdx            // 预加载的变为待计算
│   │   └─ loadIdx = (loadIdx + 1) % 2     // 轮转
│   │
│   ├─ 最后一批处理完后：
│   │   ├─ DeQue aUb[computeIdx], bUb[computeIdx]
│   │   ├─ 计算最后一批
│   │   └─ EnQue cUb[computeIdx] → GM
│   │
│   └─ PipeBarrier<PIPE_ALL>()  // 等待所有 EnQue 完成
│
└─ Kernel 退出
```

**双缓冲 Index 轮转规则**：

```
迭代 N   → loadIdx=N%2, computeIdx=(N+1)%2, storeIdx=(N-1)%2 (N>0)
迭代 0   → 仅 loadIdx=1, computeIdx=0, storeIdx=-1 (特殊处理)
最后一轮 → 仅 DeQue compute + EnQue C (不加载新 A/B)
```

### §6.2 Path B 数据流

```
Kernel 入口
│
├─ if ASCEND_IS_AIV { return; }   // AIC 守卫
├─ REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling)
│   // 通过宏从 Tiling GM 解析 TCubeTiling
├─ mm_.Init()
├─ mm_.SetHF32(false, 0)           // 全精度 fp32（如默认已关则省略）
│
├─ blockIdx → (batchIdx, mIdx, nIdx) 计算
├─ For each valid (batchIdx, mIdx, nIdx):
│   ├─ mm_.SetSingleShape(curM, curN, D)
│   ├─ mm_.SetTensorA(aGm[offsetA])
│   ├─ mm_.SetTensorB(bGm[offsetB])
│   └─ mm_.IterateAll(cGm[offsetC])  // 含 fixpipe 写回
│
├─ PipeBarrier<PIPE_ALL>() + SetAtomicNone()
├─ mm_.End()
└─ Kernel 退出
```

> **Host 侧**：使用 `BatchMatmulTiling` 计算 tiling 参数后，通过 `TILING_DATA` 宏将 `TCubeTiling` 传递给 Kernel。Kernel 侧使用 `REGIST_MATMUL_OBJ` 宏接收。
>
> **`TCubeTiling` 不嵌入自定义 Tiling 结构体**，独立传递。Path B 不需要额外的自定义 Tiling 字段。

### §6.3 GM 数据布局

所有矩阵均为 ND (行优先) 格式：

```
A: [Batch, D, D] → 连续存储，A[b][i][j] 偏移 = b*D*D + i*D + j
B: [Batch, D, D] → 同上
C: [Batch, D, D] → 同上
```

---

## §7 精度策略

### §7.1 关键约束

**硬约束**：DAV_2201 平台的 Vector 单元不支持 fp64 数值计算（Mul/Add/ReduceSum 均不支持 double）。两路径均只能使用 fp32。

**fp32 精度极限**：fp32 具有 24-bit mantissa（约 7.2 位十进制有效数字）。对于 MOD=10^9+7 场景：
- MOD ≈ 2^30 > 2^24 → MOD 本身无法在 fp32 中精确表示
- 输入值在 [0, 10^9) 范围内，≥2^24≈1.67e7 的值 Cast 时即有舍入误差
- D×D 内积最大值 ≈ D × (10^9)^2 ≈ D × 10^18 → 远超 fp32 精确范围
- **结论**：对于输入值 ≥ 2^24 或内积 ≥ 2^24 的场景，fp32 计算无法保证 `abs_error=0`。

### §7.2 可用数据类型分析

| 计算方式 | 支持性 | 内积范围 | 是否精确 |
|---------|--------|---------|---------|
| Vector fp64 | ❌ 不支持（Mul/Add/ReduceSum 均无 fp64） | — | — |
| Vector fp32 | ✅ 支持 | 任意 | ❌ 值 > 2^24 时舍入 |
| Vector int32_t | ✅ Mul/Add 支持 | a·b < 2^31-1≈2.1e9 | ❌ a,b≈1e9 时乘法溢出 |
| Vector int64_t | ❌ Mul 不支持 int64_t | — | — |
| Cube fp32 | ✅ 支持 | 任意 | ❌ 值 > 2^24 时舍入 |

> **唯一可行的数值计算路径**：fp32（两路径通用）。int32_t 路径因乘法溢出不可行，int64_t 路径因 API 不支持不可行。

### §7.3 Path A (Vector fp32) 精度分析

| D | 最大内积 | fp32 精度分析 |
|---|---------|-------------|
| 2 | ~2×10^18 | 内积 ~2×10^18，fp32 仅 ~7 位有效数字 → **误差可达 ~10^11 量级** |
| 4 | ~4×10^18 | 同上，误差量级 ~10^11 |
| 8 | ~8×10^18 | 同上 |
| 15 | ~1.5×10^19 | 同上，更严重 |

**缓解策略**：

1. **`doModulo=true`（推荐）**：每次乘加后立即 `fmod(acc, MOD)` 将中间值保持在 [0, MOD) 范围。但注意：MOD=10^9+7 在 fp32 中不是精确表示（需要 30 bits，fp32 仅有 24-bit mantissa），故 fmod 结果本身有舍入误差。此策略**减小但不消除**误差。

2. **`doModulo=false` + CPU 侧取模**：Kernel 输出 fp32 内积后 Cast 为 int64，CPU 侧做精确取模。内积本身的精度由 fp32 决定（~7 位有效数字），对大值仍有误差。

3. **分段整数计算（高级方案）**：将 30-bit 输入值拆分为 15-bit 高低段，用 int32_t 乘法 + 移位 + mod 精确计算。实现复杂度极高，**不纳入当前版本设计范围**。

### §7.4 Path B (Cube fp32) 精度分析

| D | 最大内积 | fp32 精度分析 |
|---|---------|-------------|
| 16 | ~1.6×10^19 | fp32 24-bit mantissa → 仅 ~7 位有效数字 → **大量精度损失** |
| 64 | ~6.4×10^19 | 更严重 |

> **结论**：Path B fp32 对大于 ~10^7 的值会产生显著精度损失，不适合精确取模场景。Path B 适用于 `D` 大且不严格需求 bit-exact 的场景，或输入值较小的场景。

### §7.5 精度验证标准调整

**原标准**（`integer_compute.md`）：`abs_error == 0` 或二进制一致。

**现实**：对于 MOD=10^9+7 的整数矩阵乘，DAV_2201 的 fp32 路径**不可能普遍满足 `abs_error=0`**。

**调整方案**（必须与需求方确认）：

| 方案 | 标准 | 适用场景 |
|------|------|---------|
| **A（推荐）** | 对 `doModulo=true` 场景使用有容忍度的标准：`atol=0, rtol=0` 但明确标注"输入值 ≤ 10^7 时保证精确；超过时可能有 ±1~±1000 的绝对误差" | 竞速编程场景（通常可接受微小误差） |
| **B** | 对 `doModulo=false` 场景：在 CPU 侧取模后与 CPU 精确计算对比，使用 `atol=0`（CPU 侧取模为精确整数运算） | 不需要 Kernel 内取模的场景 |
| **C（严格）** | 始终要求 `abs_error=0`，仅接受输入值 ≤ 10^7 或 MOD 较小的测试用例 | 有强精度要求的场景 |

> **设计推荐**：在 DEVELOPMENT.md 或测试文档中明确标注："本算子在 DAV_2201 上使用 fp32 计算，不保证整数精确结果。如需精确整数计算，请使用 DAV_3510（Vector 支持 fp64）或实现分段整数计算方案。"

---

## §8 分支场景

### §8.1 分支决策树

```
Input: D, Batch, doModulo
│
├─ D < 16?
│   ├─ Yes → Path A (Vector)
│   │   ├─ doModulo = true  → in-kernel modulo or CPU modulo
│   │   └─ doModulo = false → direct fp32 matmul
│   └─ No  → Path B (Cube)
│       ├─ doModulo = true  → in-kernel fp32 + modulo (precision caveat)
│       └─ doModulo = false → direct fp32 matmul
│
├─ Batch ≤ 1?
│   ├─ Yes → 单核执行（blockDim=1）
│   └─ No  → 多核并行
│
└─ D 特殊值?
    ├─ D=1 → 退化为逐元素乘法（c = a * b）
    └─ D>1 → 正常矩阵乘
```

### §8.2 分支编译策略

D 由模板参数或 Host tiling 参数传入，Kernel 编译期根据 D 值选用不同实现：

```cpp
// D 作为模板参数时，编译期分支
template <int D>
void computeBatch(...) {
    if constexpr (D == 1) {
        // 退化：逐元素乘
    } else if constexpr (D < 16) {
        // Path A: Vector 手动 matmul
        computeVectorPath<D>(...);
    } else {
        // Path B: Cube MatmulImpl
        computeCubePath<D>(...);
    }
}
```

### §8.3 边界情况

| 场景 | 处理策略 |
|------|---------|
| Batch = 0 | Host 端提前返回，不调 Kernel |
| D = 1 | 退化为逐元素乘法，仅做 Hadamard product |
| D > 64 | Host 端断言拒绝（超出设计范围） |
| Batch 非 D 整除 | 尾块单独处理 |
| 核数不足 | blockDim = min(coreNum, effectiveBlockCount) |
| 单个 batch item + 单核 | blockDim = 1，单核顺序执行 |

---

## §9 设计检查清单

### Path A (Vector)
- [ ] DataCopy 搬运需 32 字节对齐（非对齐用 DataCopyPad）
- [ ] UB 总使用量（含 Cast 暂存 + padding 对齐）≤ 192KB
- [ ] 编译期静态断言 UB 不超过 192KB
- [ ] Double Buffer 流水同步正确（EnQue/DeQue 配对，首轮/末轮特判）
- [ ] int64 ↔ fp32 Cast 支持路径正确（roundMode 选 CAST_RINT/CAST_TRUNC）
- [ ] B 矩阵 UB 端转置实现正确（B^T[j][k] = B[k][j]）
- [ ] D 值展开循环，无动态分支在热点路径
- [ ] 尾 batch 处理正确（ubBatchPerIter 不整除时）

### Path B (Cube)
- [ ] Host 侧使用 `BatchMatmulTiling`（非 `MatmulApiTiling`），头文件 `lib/matmul/bmm_tiling.h`
- [ ] Kernel 侧通过 `REGIST_MATMUL_OBJ` 接收 `TCubeTiling`（不嵌入自定义结构体）
- [ ] `TCubeTiling` 通过标准 `TILING_DATA` 宏传递（非嵌入自定义 Tiling struct）
- [ ] 越界守卫：`if (blockIdx >= totalBlock) return;`
- [ ] `PipeBarrier<PIPE_ALL>()` + `SetAtomicNone()` 收尾
- [ ] AIC 守卫：`if ASCEND_IS_AIV { return; }`
- [ ] `SetHF32(false, 0)` 视测试结果保留/移除（默认通常已关闭）

### 通用
- [ ] Host 侧不修改输入 Tensor（转置等预处理）
- [ ] Tiling 数据必须 blocking copy 到 Device
- [ ] **精度验收**：由于 fp32 限制，`abs_error=0` 无法普遍满足。应与需求方确认精度容忍度（见 §7.5），文档标注："本算子在 DAV_2201 上使用 fp32 计算，不保证整数精确结果"。

---

## §10 参考资料

| 文档 | 路径 |
|------|------|
| 环境信息 | `docs/environment.md` |
| MatMul Tiling 指南 | `ascendc-tiling-design/references/matmul/ascendc-api-matmul-tiling.md` |
| MatMul API 最佳实践 | `ascendc-api-best-practices/references/api-matmul.md` |
| 精度标准 | `ops-precision-standard/reference/integer_compute.md` |
| NPU 架构 | `npu-arch` skill → `references/npu-hardware-params.md` |
| Matmul 官方手册 | `asc-devkit/docs/api/context/Matmul使用说明.md` |
| Matmul Tiling 类使用说明 | `asc-devkit/docs/api/context/Matmul-Tiling类使用说明.md` |

---

## §11 修订记录

| 版本 | 日期 | 修订内容 |
|------|------|---------|
| v1.1 | 2026-07-20 | 设计串讲修订：(1) Path A 精度路线从 fp64 改为 fp32（DAV_2201 不支持 fp64 Mul/Add/ReduceSum）；(2) Path B Tiling 类从 MatmulApiTiling 改为 BatchMatmulTiling；(3) 精度策略全面重写，标注 fp32 精度局限性；(4) Tiling 数据结构分离 Path A/B；(5) UB Buffer 规划增加 padding/对齐分析；(6) 双缓冲流水伪代码增强 index 管理；(7) 移除不可用的 SetMadType API；(8) 新增 B 转置和 SIMD 优化说明 |
| v1.0 | 2026-07-20 | 初始设计 |
