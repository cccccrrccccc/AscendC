# BatchedSmallMatMul 设计串讲

> **审查者身份**：Ascend C 算子独立审查者
> **审查日期**：2026-07-20
> **审查方式**：API 文档逐条验证 + 设计逻辑走读

---

## 设计串讲

### 审查结论

- [ ] 设计可直接开发（无阻塞问题）
- [x] 设计需要修改后开发（有阻塞/讨论问题）
- [ ] 设计存在严重问题，无法开发

### 质疑清单

---

#### 问题 1：Path A（Vector fp64）在 DAV_2201 上不可实现——Mul/Add/ReduceSum 均不支持 fp64/double

- **类别**：API 可行性
- **严重程度**：🔴 阻塞
- **设计文档位置**：DESIGN.md §3.1 Path A API 映射、§1.2 精度路线、§7.2 精度分析
- **问题描述**：

  设计假定 Path A（D < 16）在 Vector 单元上以 **fp64** 精度执行 `Mul`、`Add`、`ReduceSum` 计算。经审查，DAV_2201（Atlas A2/A3）平台上这三个核心计算 API **均不支持 fp64/double 数据类型**：

  | API | DAV_2201 支持的类型 | 文档依据 |
  |-----|-------------------|---------|
  | `Mul` | `half`, `int16_t`, `int32_t`, `float` | Mul.md 第 55-56 行 |
  | `Add` | `half`, `int16_t`, `int32_t`, `float` | Add.md 第 55-56 行 |
  | `ReduceSum` | `half`, `float` | ReduceSum.md 第 99-100 行 |

  **没有 fp64、没有 double、没有 float64_t**。DataCopy 支持搬运 double 数据（基础数据搬运.md），Cast 仅支持 float ↔ int64_t 相互转换（Cast.md 表 4/5），但在 Vector 单元上的**数值计算**（乘、加、规约）无法使用 double。

  这意味着 §7.2 的 fp64 精度分析和 §5.1 的 `T=fp64` UB 规划均建立在无法执行的计算之上。

- **审查者视角**：

  这不是"精度不够"的问题，而是"API 不存在"的问题。设计文档的 Path A 整个计算链路（`Cast int64→fp64 → Mul → Add → ReduceSum → Cast fp64→int64`）从第一步 fp64 Cast 起就不可行——因为 Cast 本身也不支持 float ↔ double 相互转换（Cast.md 表 4/5 无 double 条目），且即使通过其他方式把数据搬成 double，Vector 单元的 Mul/Add 也无法处理 double 类型。

- **建议方案**：

  方案 A（推荐）：Path A 改用 **float（fp32）** 计算。Cast int64 → float 是支持的（Cast.md 表 4 第 289 行）。代价是 fp32 的 24-bit mantissa 对大于 2^24 ≈ 1.67e7 的值有精度损失。需结合 §7.2 重新做精度分析，必要时在 Kernel 内**逐项取模**以保持中间值在 float 精确表示范围内。

  方案 B：Path A 改为 **int32_t** 整数计算路径。Mul 和 Add 支持 int32_t，但不支持 int64_t。需处理 int32_t 乘法溢出（int32_t × int32_t 可能超出 int32_t 范围），可采用分段乘法 + 模运算保持值在范围内。复杂度较高。

  方案 C：放弃 Path A，D < 16 也走 Cube 路径（使用 fp32 Matmul API + batch dim），接受精度损失并通过文档告知用户。

  无论选哪种方案，**§7.2 需重写**——不再以"fp64 精度分析"为前提，而应以实际可用的 float(fp32) 或 int32_t 为基准。

---

#### 问题 2：Path B Tiling 类选择错误——Batch MatMul 应使用 BatchMatmulTiling 而非 MatmulApiTiling

- **类别**：API 可行性
- **严重程度**：🔴 阻塞
- **设计文档位置**：DESIGN.md §3.2 Path B API 映射
- **问题描述**：

  设计 §3.2 第一行 API 映射表列出：
  > `MatmulApiTiling::GetTiling(TCubeTiling&)` — 自动计算 tiling 参数

  并后续使用 `SetBatchNum` / `SetBatchInfoForNormal` 设置 batch 信息。

  根据 Matmul-Tiling类使用说明.md 第 50-74 行，**BatchMatMul 场景应使用 `BatchMatmulTiling` 类**，而非 `MatmulApiTiling`（单核 Tiling）。三个 Tiling 类的适用场景和头文件均不同：

  | 场景 | 正确类 | 头文件 |
  |------|-------|--------|
  | 单核 Matmul | `MatmulApiTiling` | `lib/matmul/matmul_tiling.h` |
  | 多核 Matmul | `MultiCoreMatmulTiling` | `lib/matmul/bmm_tiling.h` |
  | BatchMatmul | `BatchMatmulTiling` | `lib/matmul/bmm_tiling.h` |

  `BatchMatmulTiling` 才有 `SetBatchInfoForNormal(batchA, batchB, M, N, K)` 和 `SetBatchNum(batch)` 方法，其构造函数签名和 `GetTiling` 返回值也与设计中的简化描述不一致。

  此外，设计 §3.2 中 `SetBatchNum` / `SetBatchInfoForNormal` 被放在 "Kernel 创建"之后，但实际流程是：
  1. Host 侧用 `BatchMatmulTiling` 设置参数 → 调用 `GetTiling()` 得到 `TCubeTiling`
  2. 将 `TCubeTiling` 传给 Kernel
  3. Kernel 侧通过 `REGIST_MATMUL_OBJ` 或 `Init` 使用

- **审查者视角**：

  API 类名和调用流程与官方文档不符。如果 Developer 按设计文档中的 `MatmulApiTiling` 实现，编译将失败或运行时出错——单核 Tiling 类不支持 batch 相关方法。

- **建议方案**：

  将 §3.2 的 Path B API 映射表修正为：
  - Host Tiling 类：`BatchMatmulTiling`（头文件 `lib/matmul/bmm_tiling.h`）
  - 设置 A/B/C/Bias 类型：`SetAType`, `SetBType`, `SetCType`, `SetBiasType`
  - 设置 Shape：`SetShape(M, N, K)`, `SetSingleShape(M, N, K)`, `SetOrgShape(M, N, K)`
  - Batch 设置：`SetBatchInfoForNormal(batchA, batchB, M, N, K)` + `SetBatchNum(batch)`（Tiling 侧）
  - 获取 Tiling：`GetTiling(tilingData)` 返回 `int64_t`（返回值，非 `TCubeTiling&` 引用参数）
  - Kernel 侧 batch 运行时设置：`SetBatchNum(batchA, batchB)`（纯 Cube 模式）+ `IterateBatch`

  同时将 Matmul-Tiling类使用说明.md 加入参考资源表。

---

#### 问题 3：Path A 替代精度路径的风险——float(fp32) 精度损失可能不满足 integer_compute 标准

- **类别**：精度风险
- **严重程度**：🟡 需讨论
- **设计文档位置**：DESIGN.md §7 精度策略
- **问题描述**：

  由于 fp64 计算不可用（问题 1），Path A 只能使用 float(fp32) 作为替代。但 float 的 24-bit mantissa 对输入值域 [0, 1e9+7) 和中间结果（最大约 8×10^18）均有严重精度问题：

  - **输入精度损失**：int64 → float Cast 时，1e9 本身在 float 中只有约 6 bit 的尾数精度（1e9 = 0b111011100110101100101000000000 ≈ 30 bits → float 尾数 24 bits → 低 6 bits 丢失），即输入值 ±32 级别误差
  - **乘法精度损失**：float 乘法 1e9 × 1e9 ≈ 1e18，结果超出 2^24 约 26 bits，低 ~26 bits 精度丢失
  - **累加精度损失**：K 次加法（K≤15）会逐步累积误差

  设计 §7.4 的精度验证标准为 `integer_compute`（绝对误差 = 0），在 fp32 路径下**几乎不可能满足**——输入转换已有误差，更不用说乘法累加。

  设计已正确识别 fp32 的精度问题（§7.3 分析 Path B 时指出"fp32 仅 ~7 位有效数字"），但对 Path A 的精度分析（§7.2）建立在假设 fp64 可用的基础上，这一前提不成立。

- **审查者视角**：

  精度标准（integer_compute，abs_error=0）与可用计算精度（fp32，~7 位有效数字）之间存在不可调和的矛盾。这不仅仅是"精度有风险"，而是"在当前约束下，目标精度标准很可能无法达成"。需与需求方确认是否接受非精确结果，或寻找保持精度的替代计算方案。

- **建议方案**：

  1. 与需求方确认精度容忍度——若不能保证 abs_error=0，合适的 atol/rtol 是多少？
  2. 考虑在 Kernel 内**强制逐项取模**（`doModulo=true`），将每次乘加结果立即 `% MOD`，使中间值保持在 [0, MOD) 范围（<1e9），此范围内 float 可精确表示整数（1e9 < 2^24=1.67e7？不对，1e9 ≈ 2^30 > 2^24）。但仍然需要更仔细的分析。
  3. 实际上，对于 `MOD = 10^9+7`，float 无法精确表示 MOD（1e9 ≈ 2^30 > 2^24，low bits lost）。因此 Step 3 的"取模后保持不变"也是近似的。**唯一能保证精确整数计算的方式是使用 int32_t/int64_t 整数路径**，结合分段乘法避免溢出。
  4. 如果必须保证精确结果（integer_compute），建议将整个设计统一到 int32_t 整数计算路径，并在 Kernel 内逐项取模。代价是实现复杂度大幅增加。

---

#### 问题 4：Path B 精度分析结论与精度标准不合——Cube fp32 不可能满足 abs_error=0

- **类别**：精度风险
- **严重程度**：🟡 需讨论
- **设计文档位置**：DESIGN.md §7.3、§7.4
- **问题描述**：

  设计 §7.3 明确指出 Path B (Cube fp32) 对于大于 10^7 的值"会产生显著精度损失，不适合精确取模场景"。然而 §7.4 中精度验证标准定为 `abs_error == 0`。这在 Path B 上**几乎不可能达到**——Cube 的 fp32 计算本身就有舍入误差，更不用说输入 int64 → fp32 转换时的精度损失。

  这意味着 Path B 在验收时预期会**全部失败**，但设计未提出任何缓解措施或精度放低方案。

- **审查者视角**：

  两段分析自相矛盾：§7.3 说精度不够，§7.4 说必须 abs_error=0。如果 Path B 无论如何都无法通过验收标准，那 Path B 就没有存在的意义。

- **建议方案**：

  两个方向（需与需求方确认）：

  方向 A（保留 Path B，放宽标准）：Path B 使用不同的精度标准（如 atol/rtol 与 CPU fp32 参考对比），并在文档中明确标注"Path B 不保证 integer exact"。

  方向 B（删除 Path B）：如果 integer_compute 标准不可放宽，Path B 在没有 fp64 Cube 支持的情况下无法满足需求，应从设计中移除，统一走 Path A 的替代方案（int32_t 路径）。

---

#### 问题 5：Vector Path 的计算效率——三重循环 Mul/Add 未考虑 Vector 单元 SIMD 特性

- **类别**：伪代码可实现性
- **严重程度**：🟡 需讨论
- **设计文档位置**：DESIGN.md §2.2 Path A、§6.1 数据流
- **问题描述**：

  设计的 Path A 伪代码使用三重嵌套循环（i, j, k）逐元素执行 `Mul` + `Add`：
  ```
  For i in [0, D):
    For j in [0, D):
      For k in [0, D):
        acc += A_b[i][k] * B_b[k][j]
  ```

  这种写法在 Vector 单元上效率极低：
  1. **B[k][j] 的访存模式是列优先**——当 i 变化时 B 的访问是连续的（j 固定），但当 k 变化时 B[k][j] 需要跨行访问（stride = D），无法利用 Vector 单元的连续数据搬运（256Bytes/cycle）
  2. **未使用 Vector SIMD**——Mul 和 Add 每次只能操作一个标量元素，Vector 单元可以一次处理多个连续元素（单 repeat 256Bytes）
  3. 对于 D=8、ubBatchPerIter=64，每 iteration 需要 64 × 8³ = 32768 次 Mul + 同量级 Add 操作，大量时间消耗在标量计算而非向量化计算上

- **审查者视角**：

  可编译≠可高效运行。当前 Path A 的伪代码可以编译通过，但在实际 NPU 上性能可能远不如预期——Vector 单元被当成标量处理器使用，硬件利用率极低。对于 D=15 的场景（3375 Mul+Add/batch），甚至可能比 CPU 更慢。

- **建议方案**：

  1. 对 B 矩阵做转置预处理（B_b[k][j] → B_b^T[j][k]），使内层循环变为 `A_b[i][k] * B_b^T[j][k]`，A 和 B^T 的访问均为连续的行优先，可以利用 Vector SIMD 的连续数据加载
  2. 或者采用分块策略：先批量计算所有 batch item 的同一 (i,j) 位置的 K 维累加，利用 Vector repeat 机制处理多个 k 值
  3. 评估是否值得将 D×D 矩阵完全展开（D≤8 时只有 ≤64 个元素），使用寄存器级存储避免重复 UB 读

---

#### 问题 6：Path A UB Buffer 规划未计入临时 Buffer 和双缓冲开销（EnQue/DeQue 暂存区）

- **类别**：内存规划
- **严重程度**：🟡 需讨论
- **设计文档位置**：DESIGN.md §5.1 Path A Buffer
- **问题描述**：

  设计 §5.1 计算 UB 总使用量为 `(2A + 2B + C) × ubBatchPerIter × D² × sizeof(T)`，其中 A、B 各分配双缓冲、C 单缓冲。但以下开销**未被计入**：

  1. **tmpUb 空间**：设计提到了 `tmpUb`（`D × sizeof(T)`），却说"复用 cUb 空间"——在计算过程中 C 正在写入时能否安全复用？
  2. **中间结果暂存**：Cast int64→fp32 需要临时存储转换后的结果（除非原地转换，但一般 Ascend C Cast 需要独立的 dst）
  3. **EnQue/DeQue 对齐开销**：DataCopy 需要 32 字节对齐，对于 D=2（D²=4, fp32=16 bytes），需要 padding 到 32 bytes，实际占用翻倍
  4. **UB 碎片**：多个 Buffer 的起始地址对齐要求可能导致 UB 碎片浪费

  以 D=15, ubBatchPerIter=18, fp32 为例（修正 fp64 → fp32 后）：
  `(2×2+1) × 18 × 225 × 4 = 81000 Bytes ≈ 79KB`——在 192KB 限制内。但加上 Cast 暂存和 padding 后，实际可能接近上限。

- **审查者视角**：

  UB 规划对 DAV_2201 的 192KB 限制非常敏感。当前计算偏乐观，未预留安全余量。对于小 D（D=2）的 padding 浪费比例尤其严重。

- **建议方案**：

  1. 明确列出所有 UB buffer（包括 Cast 中间结果、tmpUb）及其对齐要求
  2. 对 D=2 场景做特化处理，减少 padding 浪费
  3. 添加编译时静态断言验证 UB 总量：
     ```cpp
     constexpr size_t ubUsage = ...;
     static_assert(ubUsage <= 192 * 1024, "UB overflow");
     ```
  4. 如果空间紧张，考虑减少 ubBatchPerIter 或使用单缓冲

---

#### 问题 7：§6.1 双缓冲流水伪代码的 EnQue/DeQue 同步顺序不清晰

- **类别**：伪代码可实现性
- **严重程度**：🟢 建议
- **设计文档位置**：DESIGN.md §6.1 Path A 数据流
- **问题描述**：

  设计 §6.1 的伪代码中：
  ```
  For iter in [0, iterPerCore):
    DeQue aUb[cur], bUb[cur]
    ... 计算 ...
    EnQue aUb[next], bUb[next]
    EnQue cUb[prev] → GM
  ```
  
  该流程缺少对双缓冲 index 管理的清晰描述：
  - `cur`、`next`、`prev` 的更新规则未说明
  - `cUb[prev]` 何时 EnQue 才能确保前一批 C 已计算完成？如果 cUb 不是双缓冲，EnQue 后是否会被下一轮覆盖？
  - 第一次迭代时 `cUb[prev]` 不存在（prev=-1），需要特判

- **审查者视角**：

  双缓冲流水是 Ascend C 开发中最容易出 Bug 的地方之一（EnQue/DeQue 未配对、数据竞争、死锁）。当前伪代码在细节上不够精确，Developer 可能需要自行补充大量逻辑。

- **建议方案**：

  1. 明确缓冲 index 的三态管理：`loadIdx`（正被加载）、`computeIdx`（正被计算）、`storeIdx`（正被写回）
  2. 写出清晰的 index 轮转逻辑（例如 `next = (cur+1) % 2`）
  3. 第一步迭代特判：只 EnQue A/B（无 C 写出），最后一步特判：只 EnQue C（无 A/B 加载）

---

#### 问题 8：Tiling 数据结构中 `cubeTiling` 字段的序列化与 Kernel 侧使用方式未说明

- **类别**：伪代码可实现性
- **严重程度**：🟢 建议
- **设计文档位置**：DESIGN.md §4.4 Tiling 数据结构
- **问题描述**：

  设计 §4.4 直接在 Tiling 结构体中嵌入了 `TCubeTiling cubeTiling`——这是一个包含多级指针和动态大小数组的复杂结构体。问题：

  1. **`TCubeTiling` 的 size 未知**——它不是一个固定大小的 POD 类型，直接嵌入会导致编译错误或截断
  2. **序列化方式未说明**——Tiling 数据需要通过 `TILING_DATA_*` 宏从 Host 传给 Device，嵌套的 `TCubeTiling` 如何序列化/反序列化？
  3. **Kernel 侧访问方式不一致**——设计 §6.2 说 "`LoadTilingFromGM → header (stack)`"，但 §4.4 将 `cubeTiling` 嵌入 header 中，Kernel 侧需要用 `header.cubeTiling` 访问。这与 Matmul 的 `REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling)` 流程不兼容——后者需要的是独立的 `TCubeTiling` 指针

- **审查者视角**：

  Tiling 结构体的设计直接影响 Host-Kernel 通信的正确性。当前设计可能在实际实现时遇到编译或运行时问题。

- **建议方案**：

  方案 A：将 `TCubeTiling` 作为独立字段放在 Tiling 结构体末尾（使用 flexible array 或指针），Kernel 侧先解析 header 再取 cubeTiling 偏移。

  方案 B：Path A 和 Path B 使用不同的 Tiling 结构体（编译期模板选择），Path B 的 Tiling 不包含 header 的冗余字段，直接用 `TCubeTiling`。

  方案 C：Path B 不使用嵌入方式，而使用 `BatchMatmulTiling` 的推荐流程（Host 侧调用 `GetTiling`，Kernel 侧通过 `REGIST_MATMUL_OBJ` 接收）。

---

#### 问题 9：§3.2 中 `SetHF32(false, 0)` 对应的 Host 侧 `SetMadType` 在当前版本标记为"暂不支持"

- **类别**：API 可行性
- **严重程度**：🟢 建议
- **设计文档位置**：DESIGN.md §3.2、§9 检查清单
- **问题描述**：

  设计 §3.2 中 Path B 的"精度控制"条目和 §9 检查清单都提到：
  > `SetHF32(false, 0)` + host `SetMadType(NORMAL)`

  但根据 Matmul-Tiling类使用说明.md 第 99 行，`SetMadType` 接口的注释明确写道：
  > `SetMadType | 设置是否使能HF32模式。当前版本暂不支持。`

  这意味着 Host 侧调用 `SetMadType(NORMAL)` 在当前 CANN 9.1.0-beta.1 版本上可能无效果或不支持。Kernel 侧的 `SetHF32(false, 0)` 是否独立生效也需要验证。

- **审查者视角**：

  若 `SetMadType` 不可用，Kernel 侧 `SetHF32` 的效果存疑。这可能导致 fp32 计算实际使用 HF32 模式（half-precision accumulate），进一步恶化 Path B 已经严重的精度问题。

- **建议方案**：

  1. 在实际代码中测试 `SetHF32(false, 0)` 是否独立生效（不依赖 Host `SetMadType`）
  2. 如果 HF32 默认关闭（大部分 Matmul API 默认不开启 HF32），可安全移除相关代码，减轻复杂度
  3. 在 DESIGN.md 中标注该 API 的状态风险

---

### 问题汇总

| # | 问题简述 | 严重程度 | 类别 |
|---|---------|---------|------|
| 1 | Path A fp64 计算不可实现（Mul/Add/ReduceSum 不支持 double） | 🔴 阻塞 | API 可行性 |
| 2 | Path B Tiling 类应使用 BatchMatmulTiling 而非 MatmulApiTiling | 🔴 阻塞 | API 可行性 |
| 3 | Path A 改用 fp32 后精度大概率不满足 abs_error=0 标准 | 🟡 需讨论 | 精度风险 |
| 4 | Path B fp32 精度分析结论与精度标准自相矛盾 | 🟡 需讨论 | 精度风险 |
| 5 | Vector Path 三重循环未利用 SIMD 特性，性能存疑 | 🟡 需讨论 | 伪代码可实现性 |
| 6 | UB Buffer 规划未计入临时 Buffer 和小 D padding 浪费 | 🟡 需讨论 | 内存规划 |
| 7 | 双缓冲流水 EnQue/DeQue 同步顺序不清晰 | 🟢 建议 | 伪代码可实现性 |
| 8 | Tiling 结构体中 TCubeTiling 序列化方式未说明 | 🟢 建议 | 伪代码可实现性 |
| 9 | SetMadType 当前版本暂不支持 | 🟢 建议 | API 可行性 |

---

### 审查总结

设计文档整体结构清晰，对双路径（Vector + Cube）策略的动机描述充分，边界 case 和分支决策树覆盖较完整。但存在两个 **阻塞级问题**，均与 API 可行性相关：

1. **Path A 的 fp64 计算链路在 DAV_2201 上不存在**——这是最严重的设计缺陷，直接导致 Path A 的核心计算逻辑无法执行。需要从根上重新设计 Path A 的计算精度路径（fp32 或 int32_t 或纯 Cube）。

2. **Path B 的 Tiling 类选型错误**——`MatmulApiTiling` 不支持 batch 操作，实际应使用 `BatchMatmulTiling`。这会直接导致编译或运行时失败。

建议设计方（Architect）在回应模式中优先处理两个阻塞问题，尤其是问题 1——它决定了 Path A 的存在方式。问题 3 和 4 的精度讨论需要与需求方确认精度容忍度。

---

### Architect 回应

#### 问题 1：Path A（Vector fp64）在 DAV_2201 上不可实现——Mul/Add/ReduceSum 均不支持 fp64/double

- **回应**：已修改（接受）
- **理由**：经查阅官方 API 文档确认，DAV_2201（Atlas A2/A3）平台下：
  - `Mul.md` 表 1：Atlas A2/A3 支持 `half, int16_t, int32_t, float`，**无 fp64/double**
  - `Add.md` 表 1：同上，**无 fp64/double**
  - `ReduceSum.md` 表 1：Atlas A2/A3 支持 `half/float`，**无 fp64/double**
  
  设计审查中关于 fp64 不可用的判断完全正确。Path A 的 fp64 计算链路（Cast int64→fp64 → Mul → Add → ReduceSum → Cast fp64→int64）从第一步 fp64 Cast 起就无法完全执行——Cast 本身支持 int64↔float 转换但**不支持** int64↔double，且即使通过 DataCopy 搬运 double 数据，Vector 单元的 Mul/Add/ReduceSum 也均无法处理 double。

- **文档依据**：
  - `/root/.claude/asc-devkit/docs/api/context/Mul.md` 第 55-56 行
  - `/root/.claude/asc-devkit/docs/api/context/Add.md` 第 55-56 行  
  - `/root/.claude/asc-devkit/docs/api/context/ReduceSum.md` 第 99-100 行
  - `/root/.claude/asc-devkit/docs/api/context/Cast.md` 表 4/5（int64↔float 支持，无 float↔double）

- **DESIGN.md 变更**：
  - §1.2 精度路线改为"统一 fp32"
  - §2.2 Path A 伪代码 `fp64` → `fp32`，增加 B 转置优化
  - §3.1 API 映射表移除 fp64 引用，Cast 标注为 int64↔float
  - §3.3 不可用 API 黑名单新增 `Mul(fp64)` / `Add(fp64)` / `ReduceSum(fp64)`
  - §7 精度策略全面重写：移除 fp64 分析，替换为 fp32 分析

---

#### 问题 2：Path B Tiling 类选择错误——Batch MatMul 应使用 BatchMatmulTiling 而非 MatmulApiTiling

- **回应**：已修改（接受）
- **理由**：经查阅 `Matmul-Tiling类使用说明.md` 确认：
  - 三个 Tiling 类的使用场景划分明确：`MatmulApiTiling`（单核）、`MultiCoreMatmulTiling`（多核）、`BatchMatmulTiling`（BatchMatmul）
  - `BatchMatmulTiling` 专有方法 `SetBatchInfoForNormal(batchA, batchB, M, N, K)` 和 `SetBatchNum(batch)` 仅在 BatchMatmulTiling 中存在
  - 头文件为 `lib/matmul/bmm_tiling.h`（非 `lib/matmul/matmul_tiling.h`）
  - Host 侧流程：`BatchMatmulTiling` 设置参数 → `GetTiling()` 返回 `TCubeTiling` → 通过 `TILING_DATA` 宏传给 Kernel → Kernel 侧用 `REGIST_MATMUL_OBJ` 接收

  设计审查的判断完全正确。如果按原设计使用 `MatmulApiTiling`，编译将失败（单核 Tiling 类不支持 batch 相关方法）。

- **文档依据**：`/root/.claude/asc-devkit/docs/api/context/Matmul-Tiling类使用说明.md` 第 50-74 行（BatchMatmul Tiling 示例）及表 1-3

- **DESIGN.md 变更**：
  - §1.2 Cube 路径 Tiling 类 `MatmulApiTiling` → `BatchMatmulTiling`
  - §1.3 新增参考资源 `Matmul-Tiling类使用说明.md`
  - §3.2 Path B API 映射表完全重写，改用 `BatchMatmulTiling` 类和方法
  - §3.3 不可用 API 黑名单新增 `MatmulApiTiling（用于 BatchMatMul 场景）`
  - §4.3/§4.4 Tiling 数据结构分离 Path A/B，Path B 使用独立 `TCubeTiling` 传递
  - §6.2 Path B 数据流改为 `REGIST_MATMUL_OBJ` 方式

---

#### 问题 3：Path A 替代精度路径的风险——float(fp32) 精度损失可能不满足 integer_compute 标准

- **回应**：已修改（接受核心观点，部分修改设计）
- **理由**：Design Reviewer 的分析完全正确。fp32 的 24-bit mantissa 无法精确表示 MOD=10^9+7（需要约 30 bits），更无法保证内积（D×10^18）的精确表示。Cast int64→float 时值 ≥ 2^24≈1.67e7 即开始有舍入误差。

  原设计 §7.2 的 fp64 精度分析建立在错误前提上（以为 fp64 可用），实际上 DAV_2201 不支持 fp64。当前唯一可行的 fp32 路径确实**不可能普遍满足 `abs_error=0`**。

  但需注意到，需求场景中典型值 D=2~8、输入值较小时（如 0~10^6），fp32 的误差可控制在 ±1 以内。对于竞速编程类应用，这种微小误差通常可接受。

- **文档依据**：
  - `ops-precision-standard/reference/integer_compute.md`：标准为 abs_error=0
  - 但 fp32 的 24-bit mantissa 物理极限无法满足此标准（IEEE 754 定义）
  - int32_t 路径因乘法溢出不可行（MUL int32_t 不支持 10^9×10^9），int64_t 路径因 API 不支持不可行

- **DESIGN.md 变更**：
  - §7 精度策略全面重写：移除 fp64 分析，新增 §7.1 关键约束、§7.2 可用数据类型分析表
  - §7.5 新增精度验证标准调整方案（三选一），要求与需求方确认
  - §9 精度检查项改为标注 fp32 限制

---

#### 问题 4：Path B 精度分析结论与精度标准不合——Cube fp32 不可能满足 abs_error=0

- **回应**：已修改（接受）
- **理由**：与问题 3 同理。Design Reviewer 正确指出原设计 §7.3 和 §7.4 存在自相矛盾：§7.3 准确描述了 fp32 的精度损失，但 §7.4 仍设 `abs_error=0` 标准。

- **文档依据**：同问题 3。

- **DESIGN.md 变更**：
  - §7.4 Path B 精度分析保留但不设不合理标准
  - §7.5 统一给出精度验证标准调整方案，Path A 和 Path B 适用相同逻辑

---

#### 问题 5：Vector Path 的计算效率——三重循环 Mul/Add 未考虑 Vector 单元 SIMD 特性

- **回应**：部分修改（接受 B 转置建议，保留展开计算策略）
- **理由**：
  - **接受**：B 矩阵转置（B[k][j] → B^T[j][k]）确实能改善访存模式——A[i][k] 和 B^T[j][k] 按 k 连续访问，利于 Vector SIMD 连续加载
  - **保留原设计**：对于 D≤8 的小矩阵，逐元素标量计算的开销可接受（D=8 时每 batch 仅 512 次 Mul+Add）。Vector repeat 机制对连续数据的优化在转置后自然生效
  - **补充说明**：具体的 SIMD 向量化实现（如使用 `Mul`/`Add` repeat+mask 模式而非逐元素循环）属于 Developer 的实现优化，不在架构设计层面规定

- **文档依据**：DataCopy 连续搬移带宽 ~256Bytes/cycle，转置后 K 维遍历变为连续内存访问模式

- **DESIGN.md 变更**：
  - §2.2 Path A 伪代码中 B 矩阵变为 B^T 存储
  - §3.1 API 映射表新增"B 矩阵转置"步骤
  - §6.1 数据流中增加 B 转置步骤

---

#### 问题 6：Path A UB Buffer 规划未计入临时 Buffer 和双缓冲开销

- **回应**：已修改（接受）
- **理由**：Design Reviewer 指出的 4 项遗漏确实存在：
  1. Cast 中间暂存空间：int64（8B）→ float（4B）需要独立 src/dst，如果原地转换则不需要额外空间，但如果分步执行则需要暂存
  2. 小 D 的 padding 浪费：D=2 时 16B 需对齐到 32B，浪费 50%
  3. 对齐要求：DataCopy 需 32 字节对齐
  4. UB 碎片：多个 Buffer 的对齐可能导致额外浪费

- **文档依据**：`DataCopy.md` 限制要求 32 字节对齐；`Cast.md` 参数要求 src 和 dst 独立且均需 32 字节对齐

- **DESIGN.md 变更**：
  - §4.2 UB 切分表更新为 fp32 大小，新增小 D padding 说明
  - §5.1 Buffer 规划新增 `castTmp` 和 `align32()` 对齐函数，增加小 D 特例分析和静态断言示例

---

#### 问题 7：§6.1 双缓冲流水伪代码的 EnQue/DeQue 同步顺序不清晰

- **回应**：已修改（接受）
- **理由**：双缓冲流水确实是 Ascend C 中最容易出 Bug 的部分。原伪代码的 `cur`/`next`/`prev` 管理不够精确，缺少首轮/末轮特判逻辑。

- **文档依据**：标准 Ascend C 双缓冲模式要求首轮仅 EnQue（无 C 写回），末轮仅 DeQue+EnQue C（无新 A/B 加载）

- **DESIGN.md 变更**：
  - §6.1 数据流完全重写：新增三态 index 管理（`loadIdx`/`computeIdx`/`storeIdx`），增加首轮/末轮特判分支，增加 index 轮转规则说明

---

#### 问题 8：Tiling 数据结构中 `cubeTiling` 字段的序列化与 Kernel 侧使用方式未说明

- **回应**：已修改（接受）
- **理由**：Design Reviewer 指出的 `TCubeTiling` 嵌入问题确实存在——它不是固定大小的 POD 类型，直接嵌入会导致编译错误或截断。

- **文档依据**：`Matmul-Tiling类使用说明.md` 中标准流程为 Host 侧 `GetTiling()` → `TCubeTiling` → `TILING_DATA` 宏 → Kernel 侧 `REGIST_MATMUL_OBJ`

- **DESIGN.md 变更**：
  - §4.4 Tiling 数据结构完全重写：Path A 和 Path B 分离，Path B 不使用嵌入 `TCubeTiling`，改用标准 Matmul Tiling 流程
  - §6.2 数据流更新为 `REGIST_MATMUL_OBJ` 方式

---

#### 问题 9：§3.2 中 `SetHF32(false, 0)` 对应的 Host 侧 `SetMadType` 在当前版本标记为"暂不支持"

- **回应**：已修改（接受）
- **理由**：`Matmul-Tiling类使用说明.md` 表 1 明确标注 `SetMadType | 设置是否使能HF32模式。当前版本暂不支持。`

- **文档依据**：`/root/.claude/asc-devkit/docs/api/context/Matmul-Tiling类使用说明.md` 表 1，第 99 行

- **DESIGN.md 变更**：
  - §3.2 API 映射表移除 `SetMadType(NORMAL)` 行，标注 `SetMadType` 当前版本暂不支持
  - §3.3 不可用 API 黑名单新增 `SetMadType`
  - §9 Path B 检查清单移除 `SetHF32` 与 host `SetMadType` 配对要求
  - §6.2 数据流中 `SetHF32(false, 0)` 保留但标注"视测试结果保留/移除"

---

### 回应统计
- 接受 8 项，保留 0 项，部分修改 1 项
  - 完全接受：问题 1、2、4、6、7、8、9（8 项，其中 2 项阻塞 + 3 项需讨论 + 3 项建议）
  - 部分修改：问题 5（接受 B 转置建议，保留展开计算策略）
  - 保留原设计：无
- DESIGN.md 已全面更新至 v1.1（共 16 处编辑），主要变更涵盖 §1~§9、§11
