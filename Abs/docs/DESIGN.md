# Abs 算子技术设计文档

---

## 0. 概述

### 0.0 需求类型判断

- **通用**：支持任意 shape，支持 FP16 / FP32 / BF16 三种数据类型

### 0.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | Abs |
| 算子类别 | Elementwise（逐元素一元算子） |
| 需求类型 | 通用 |
| 支持数据类型 | FP16 (half)、FP32 (float)、BF16 (bfloat16_t) |
| 支持芯片 | Ascend 910B3 |
| NpuArch | DAV_2201 |
| __NPU_ARCH__ | 2201 |
| --npu-arch 编译参数 | dav-2201 |
| CANN 版本 | 9.1.0-beta.1 |
| 调用方式 | <<<>>> Kernel 直调 |
| UB 容量 | 192 KB (196608 bytes) |
| 特殊约束 | Abs API 在 A2/A3 (DAV_2201) 上不支持 BF16，需通过 Cast → FP32 Abs → Cast 回退实现 |

### 0.2 用户原始需求

| # | 需求内容 |
|---|---------|
| 1 | 开发 Abs（绝对值）算子，对输入张量的每个元素取绝对值，y = \|x\| |
| 2 | 支持 FP16、FP32、BF16 数据类型 |
| 3 | 通过 <<<>>> Kernel 直调方式实现 |

---

## 1. 算子设计

### 1.1 数学公式

```
输入: x — shape=[d0, d1, ...] (任意维度), dtype ∈ {half, float, bfloat16_t}
输出: y — shape 同 x, dtype 同 x

数学公式:  for each element i:
              y[i] = |x[i]|
```

将输入展平为 1D 向量处理：`dim0 = d0 × d1 × ...`。

### 1.2 API 映射

| 数学操作 | 对应 API | 关键参数 | 数据布局 | 官方文档 |
|---------|---------|---------|---------|---------|
| y = \|x\| (FP16/FP32) | `AscendC::Abs(dst, src, count)` | count=ubFormer | UB 连续 1D，32B 对齐 | [Abs.md](https://gitcode.com/ascend/asc-devkit/blob/master/docs/api/context/Abs.md) |
| BF16→FP32 转换 | `AscendC::Cast<float, bfloat16_t>(dst, src, CAST_NONE, count)` | RoundMode=CAST_NONE | UB 连续 1D | [Cast API](https://gitcode.com/ascend/asc-devkit/blob/master/docs/api/) |
| FP32→BF16 转换 | `AscendC::Cast<bfloat16_t, float>(dst, src, CAST_ROUND, count)` | RoundMode=CAST_ROUND | UB 连续 1D | [Cast API](https://gitcode.com/ascend/asc-devkit/blob/master/docs/api/) |
| GM→UB 搬运 | `AscendC::DataCopyPad(dst, src, copyParams, padParams)` | DataCopyExtParams + DataCopyPadExtParams | 连续数据，自动处理 32B 非对齐 | [DataCopyPad](https://gitcode.com/ascend/asc-devkit/blob/master/docs/api/) |

#### 1.2.1 API 语义验证

| API | 数据布局 | 功能需求 | API 选择 | 限制条件 | 匹配 | 文档 |
|-----|---------|---------|---------|---------|-----|------|
| Abs | 1D 连续 UB LocalTensor | 逐元素取绝对值 | `Abs<T>(dst, src, count)` | A2/A3 仅支持 half/float；操作数 32B 对齐 | ✅ | [Abs.md](/data/jq/gitcode/asc-devkit/docs/api/context/Abs.md) |
| DataCopyPad | GM→UB 连续 1D | 搬运输入到 UB / 搬出结果到 GM | `DataCopyPad(dst, src, copyParams, padParams)` | blockLen 非 32B 对齐时仍正确 | ✅ | [DataCopyPad](/data/c50061807/.opencode/skills/ascendc-api-best-practices/references/api-datacopy.md) |
| Cast | UB→UB 连续 1D | BF16↔FP32 精度转换 | `Cast<dstT, srcT>(dst, src, RoundMode, count)` | BF16 输入 / FP32 中间计算 | ✅ | [Cast](https://gitcode.com/ascend/asc-devkit/blob/master/docs/api/) |

**验证清单**：
- [x] 1. 数据布局确认：输入为任意 shape 展平为 1D，DataCopyPad 自动处理非对齐；GM 起始地址由 Host 侧保证 32B 对齐
- [x] 2. 功能需求明确：逐元素取绝对值，一元操作
- [x] 3. 已查阅官方文档：Abs.md（A2/A3 支持 half/float）；BF16 无直接支持；DataCopyPad 为推荐搬运 API（[api-datacopy.md](/data/c50061807/.opencode/skills/ascendc-api-best-practices/references/api-datacopy.md)）
- [x] 4. 匹配验证：Abs 直接满足 FP16/FP32 需求；BF16 需 Cast→Abs→Cast 回退
- [x] 5. 已记录验证过程

**BF16 回退决策说明**：Abs API 在 A2/A3 (DAV_2201) 上仅支持 half 和 float（[Abs.md](https://gitcode.com/ascend/asc-devkit/blob/master/docs/api/context/Abs.md) 约束说明），不支持 bfloat16_t。BF16 路径通过 Cast 提升到 FP32 完成 Abs 计算再转回 BF16。精度损失仅来自 float→bfloat16_t 回转舍入（CAST_ROUND），与原生 BF16 计算同等级别（参见 PLAN.md §3 精度标准：atol=2^-7，MARE<0.0781）。

### 1.3 数据流

```
输入 x (Global Tensor, GM)
    │
    ▼ DataCopyPad (GM→UB)
inQueueX (UB, LocalTensor)
    │
    ├── [FP16/FP32 分支] Abs(dst=outQueueY, src=inQueueX)
    │
    └── [BF16 分支]
        Cast<half_t → float>(tmpBuf_FP32, inQueueX, CAST_NONE)
          └── Abs<float>(tmpBuf_FP32, tmpBuf_FP32)  // in-place
              └── Cast<bfloat16_t ← float>(outQueueY, tmpBuf_FP32, CAST_ROUND)
    │
    ▼ DataCopyPad (UB→GM)
输出 y (Global Tensor, GM)
```

### 1.4 核心计算步骤

Abs 是典型的 Elementwise 一元算子，计算逻辑简单直接：

**核心计算步骤**：
1. **CopyIn**：从 GM 搬运 tileLength 个元素到 UB（DataCopyPad）
2. **Compute**：
   - FP16/FP32：直接调用 `Abs(dst, src, tileLength)`
   - BF16：Cast bf16→fp32 → Abs(fp32) in-place → Cast fp32→bf16
3. **CopyOut**：从 UB 搬运结果到 GM（DataCopyPad）

**分支差异对比**：

| 操作 | FP16 | FP32 | BF16 |
|------|------|------|------|
| 输入搬运 | DataCopyPad<half> | DataCopyPad<float> | DataCopyPad<bfloat16_t> |
| 计算 | Abs<half> (1 条指令) | Abs<float> (1 条指令) | Cast + Abs + Cast (3 条指令) |
| 额外 Buffer | 无 | 无 | tmpBuf (FP32, ubFormer 元素) |
| 输出搬运 | DataCopyPad<half> | DataCopyPad<float> | DataCopyPad<bfloat16_t> |

**关键设计要点**：
1. **Buffer 使用**：FP16/FP32 分支只需要 inQueue + outQueue（含 double buffer）；BF16 分支额外需要 1 份 FP32 临时 Buffer
2. **API 选择**：选用 `Abs(dst, src, count)` 简单形式（一元操作无需 mask/repeatParams）
3. **参数含义**：DataCopyPad 的 blockLen 使用有效字节数（tileLen × sizeof(T)），UB 起始地址需 32B 对齐；框架自动处理对齐填充
4. **同步机制**：EnQue/DeQue 提供 MTE↔Vector 硬件同步点，BUFFER_NUM=2 允许相邻 tile 的 MTE 操作部分重叠。Abs 为单指令 Vector 计算，当前按串行模式实现，更深度的 Prefill→MainLoop→Drain 流水线优化可留待后续迭代

### 1.5 内存管理（Buffer 规划）

**双缓冲**（BUFFER_NUM = 2）：每个 TQue 通过 `InitBuffer` 分配 `BUFFER_NUM` 份 Buffer，以实现 MTE 与 Vector 之间的流水线重叠。

> **bufferDivisor 计算规则**：bufferDivisor = Σ(每个 TQue 分配的 Buffer 份数 × elemBytes)。BUFFER_NUM=2 意味着每个 TQue 占 2 份，双 Queue 共 4 份。

| Buffer 名称 | 用途 | 分配份数 | 大小（元素数） | TPosition | 备注 |
|------------|------|--------|---------------|-----------|------|
| inQueueX | 输入数据 | 2 (BUFFER_NUM) | ubFormer | VECIN | 所有分支均有 |
| outQueueY | 输出数据 | 2 (BUFFER_NUM) | ubFormer | VECOUT | 所有分支均有 |
| tmpBuf | BF16 FP32 中间缓冲区 | 1 | ubFormer | VECCALC | 仅 BF16 分支 |

**各分支 UB 使用量**：

| 分支 | bufferDivisor（每元素） | maxElemNum | alignFactor | ubFormer | 总 UB | 公式验证 |
|------|------------------------|-----------|-------------|----------|-------|---------|
| FP16 | 2 Queue × 2 Buf × 2 B = **8 B** | 24576 | 128 | **24576** | 8 × 24576 = 192 KB | 196608 / 8 = 24576 |
| FP32 | 2 Queue × 2 Buf × 4 B = **16 B** | 12288 | 64 | **12288** | 16 × 12288 = 192 KB | 196608 / 16 = 12288 |
| BF16 | 2 Queue × 2 Buf × 2 B + 1 tmp × 4 B = **12 B** | 16384 | 128 | **16384** | 12 × 16384 = 192 KB | 196608 / 12 = 16384 |

> **说明**：
> - `bufferDivisor` = 所有 TQue 的 Buffer 份数之和 × 各自 elemBytes（参照 [tiling.md §二](/data/c50061807/.opencode/skills/ascendc-tiling-design/references/elewise/tiling.md) 的 `bufferNum * elemBytes` 公式，其中 `bufferNum` 为总 Buffer 份数）
> - `maxElemNum = UB_SIZE / bufferDivisor = 196608 / bufferDivisor`
> - `alignFactor = 256 / elemBytes`（按 256B 对齐，保证 Vector 指令效率）
> - `ubFormer = (maxElemNum / alignFactor) * alignFactor`
> - 三个分支的 ubFormer 均精确填满 192 KB UB

---

## 2. 架构设计

### 2.1 多核切分策略

采用标准 EleWise 多核切分（参考 [ascendc-tiling-design/elewise/tiling.md](/.opencode/skills/ascendc-tiling-design/references/elewise/tiling.md)）：

| 项目 | 说明 |
|-----|------|
| 切分维度 | 沿展平后的 dim0 维度均匀切分 |
| 单核任务量 | blockFormer = ceil(dim0 / coreNum)，对齐到 512 元素 |
| 使用的核数 | **动态计算**（保证每核 ≥ 4KB 数据） |
| 负载均衡方式 | 各核处理 blockFormer 个连续元素，末尾核处理 blockTail |

**Tiling 参数表**（参照 [tiling.md §一–§四](/data/c50061807/.opencode/skills/ascendc-tiling-design/references/elewise/tiling.md)）：

| 参数 | 含义 | 计算公式 |
|------|------|---------|
| `dim0` | 元素总数量 | prod(shape) |
| `coreNum` | 实际使用的核数 | `(dim0 * elemBytes * 8 + 32767) / 32768`，再 `min(coreNum, availableCoreNum)` |
| `blockFormer` | 每个核的基础元素数（512 对齐） | `((dim0 + coreNum - 1) / coreNum + 511) / 512 * 512` |
| `blockNum` | 虚拟 block 数 | `(dim0 + blockFormer - 1) / blockFormer` |
| `ubFormer` | 单次 UB 处理元素数（256B 对齐） | 见 §1.5 各分支 |
| `ubLoopOfFormerBlock` | 首块 UB 循环次数 | `(blockFormer + ubFormer - 1) / ubFormer` |
| `ubTailOfFormerBlock` | 首块尾部元素数 | `blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer` |
| `ubLoopOfTailBlock` | 尾块 UB 循环次数 | `(blockTail + ubFormer - 1) / ubFormer` |
| `ubTailOfTailBlock` | 尾块尾部元素数 | `blockTail - (ubLoopOfTailBlock - 1) * ubFormer` |

> **blockTail 计算**：`blockTail = dim0 - (blockNum - 1) * blockFormer`。尾块与首块的 ubLoop/ubTail 不同（blockTail 可能小于 blockFormer），必须由 Host 侧预先计算并传入 Kernel（参见 [tiling.md §三](/data/c50061807/.opencode/skills/ascendc-tiling-design/references/elewise/tiling.md)）。

**核间数据偏移**：
```cpp
offset = blockFormer * GetBlockIdx() * sizeof(DataType);
```

### 2.2 UB 切分策略

| 项目 | 说明 |
|-----|------|
| UB 容量 | 192 KB (DAV_2201) |
| 单次处理数据量 | ubFormer 元素（见 §1.5 各分支） |
| 是否需要分 chunk | blockFormer > ubFormer 时需要分 chunk |
| chunk 大小 | ubFormer（256B 对齐） |

### 2.3 分支场景覆盖

| 分支条件 | 处理策略 |
|---------|---------|
| **FP16 (half)** | 直接 `Abs<half>(dst, src, tileLength)` |
| **FP32 (float)** | 直接 `Abs<float>(dst, src, tileLength)` |
| **BF16 (bfloat16_t)** | `Cast→FP32 Abs(in-place)→Cast`；额外 1 份 FP32 tmpBuf |
| 大 shape (dim0 大) | 多核并行 + UB 内分 chunk |
| 小 shape (dim0 小) | 减少核数（保证每核 ≥ 4KB）；可能单核 |
| 边界情况（尾 block） | 尾 block 数据量 blockTail < blockFormer，循环次数不同 |

**特殊值处理**：
- Abs 对 FP16/FP32/BF16 的 NaN 保持 NaN（IEEE 754 标准，Abs 仅清除符号位）
- Abs 对 -0 返回 +0（符合 IEEE 754）
- Abs 对 ±Inf 返回 +Inf

### 2.4 类别特有设计（Kernel 核心流程）

#### 2.4.1 FP16 分支

**适用场景**：dtype = half

**Kernel 伪代码**：

```cpp
struct AbsTilingData {
    int64_t dim0;
    int32_t coreNum;
    int64_t blockFormer;
    int64_t blockNum;
    int64_t ubFormer;
    int64_t ubLoopOfFormerBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfTailBlock;
};

class KernelAbs {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, AbsTilingData& tiling) {
        this->blockIdx = GetBlockIdx();
        this->blockFormer = tiling.blockFormer;
        this->ubFormer = tiling.ubFormer;

        // 判断当前 block 是否为最后一个 block
        bool isLastBlock = (blockIdx == tiling.blockNum - 1);
        this->currentLoop = isLastBlock
            ? tiling.ubLoopOfTailBlock : tiling.ubLoopOfFormerBlock;
        this->lastTail = isLastBlock
            ? tiling.ubTailOfTailBlock : tiling.ubTailOfFormerBlock;

        // GM 偏移：当前核处理的数据区间
        int64_t offset = blockFormer * blockIdx;
        int64_t blockTail = (blockIdx == tiling.blockNum - 1)
            ? (tiling.dim0 - offset) : blockFormer;
        this->currentBlockLen = blockTail;

        xGm.SetGlobalBuffer((__gm__ half*)x + offset, blockTail);
        yGm.SetGlobalBuffer((__gm__ half*)y + offset, blockTail);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, ubFormer * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, ubFormer * sizeof(half));
    }

    __aicore__ inline void Process() {
        // 注：当前按串行模式实现（每 tile 顺序执行 CopyIn→Compute→CopyOut），
        // BUFFER_NUM=2 允许相邻 tile 的 MTE 操作部分重叠。
        // Abs 为单指令 Vector 计算，Compute 耗时极短，
        // 真正的 Prefill→MainLoop→Drain 流水线优化可留待后续迭代。
        for (int32_t i = 0; i < currentLoop; i++) {
            int32_t tileLen = (i == currentLoop - 1) ? lastTail : ubFormer;
            CopyIn(i, tileLen);
            Compute(tileLen);
            CopyOut(i, tileLen);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t i, int32_t tileLen) {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        // 使用 DataCopyPad 替代 DataCopy — 自动处理非对齐场景（api-datacopy.md）
        AscendC::DataCopyExtParams copyParams{1,
            static_cast<uint32_t>(tileLen * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams{
            false, 0, 0, static_cast<half>(0)};
        AscendC::DataCopyPad(xLocal, xGm[i * ubFormer], copyParams, padParams);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t tileLen) {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        Abs(yLocal, xLocal, tileLen);
        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t i, int32_t tileLen) {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        AscendC::DataCopyExtParams copyParams{1,
            static_cast<uint32_t>(tileLen * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPad(yGm[i * ubFormer], yLocal, copyParams);
        outQueueY.FreeTensor(yLocal);
    }

    TPipe pipe;
    TQue<VECIN, BUFFER_NUM> inQueueX;
    TQue<VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm, yGm;
    int64_t blockFormer, ubFormer;
    int64_t currentBlockLen, currentLoop, lastTail;
    int32_t blockIdx;
};
```

#### 2.4.2 FP32 分支

**适用场景**：dtype = float

与 FP16 分支结构相同（TilingData、Init、Process 循环模式一致），区别如下：
- 类型从 `half` 替换为 `float`
- `ubFormer` 对齐因子从 128 变为 64（§1.5）
- `InitBuffer` 大小从 `ubFormer * sizeof(half)` 变为 `ubFormer * sizeof(float)`
- DataCopyPad 的 `blockLen` 使用 `tileLen * sizeof(float)`，填充值类型为 `float`

#### 2.4.3 BF16 分支

**适用场景**：dtype = bfloat16_t

TilingData 结构与 FP16/FP32 分支相同，ubFormer 取 §1.5 BF16 行（16384）。

CopyIn / CopyOut 与 FP16 分支一致，均使用 `DataCopyPad` + `DataCopyExtParams`（类型为 `bfloat16_t`）。Compute 部分降精度回退如下：

**Kernel 伪代码**（仅 Compute 部分与 FP16/FP32 不同）：

```cpp
__aicore__ inline void Compute(int32_t tileLen) {
    LocalTensor<bfloat16_t> xLocal = inQueueX.DeQue<bfloat16_t>();
    LocalTensor<bfloat16_t> yLocal = outQueueY.AllocTensor<bfloat16_t>();
    LocalTensor<float> fp32Buf = tmpBuf.Get<float>(ubFormer);

    // BF16 → FP32（无损，无舍入）
    Cast<float, bfloat16_t>(fp32Buf, xLocal, RoundMode::CAST_NONE, tileLen);
    // FP32 Abs（in-place，dst 和 src 可别名）
    Abs(fp32Buf, fp32Buf, tileLen);
    // FP32 → BF16（带舍入）
    Cast<bfloat16_t, float>(yLocal, fp32Buf, RoundMode::CAST_ROUND, tileLen);

    outQueueY.EnQue<bfloat16_t>(yLocal);
    inQueueX.FreeTensor(xLocal);
}
```

**Buffer 需求**：

| Buffer 名称 | 用途 | 大小计算 |
|------------|------|---------|
| inQueueX | 输入 bf16 | 2 × ubFormer × 2B |
| outQueueY | 输出 bf16 | 2 × ubFormer × 2B |
| tmpBuf | FP32 中间计算 | 1 × ubFormer × 4B |

---

## 3. 确认清单

- [x] 多核切分策略已确定：沿 dim0 均匀切分，每核 ≥ 4KB
- [x] UB 切分策略已确定：按 256B 对齐，ubFormer 按分支计算
- [x] Buffer 规划已完成：FP16/FP32 双缓冲；BF16 额外 FP32 tmpBuf
- [x] 分支场景已覆盖：FP16 / FP32 / BF16 三路，含尾 block 处理
- [x] 类别特有设计已完成：标准 SIMD EleWise 模式，含双缓冲流水线
- [x] API 映射已验证：Abs 支持 A2/A3 half/float；BF16 回退路径已验证
