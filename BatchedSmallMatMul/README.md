# BatchedSmallMatMul 算子

## 基本信息

- **算子名称**：BatchedSmallMatMul
- **数学定义**：C_b = A_b × B_b, b ∈ [0, Batch)，可选 mod 10^9+7
- **输入**：A[B,D,D], B[B,D,D] float32
- **输出**：C[B,D,D] float32
- **平台**：Atlas A3 (Ascend 910B3), DAV_2201, CANN 9.1.0-beta.1
- **开发状态**：Path A (Vector, D<16) 已实现并测试通过

## 目录结构

```
BatchedSmallMatMul/
├── docs/                     # 设计、计划、环境文档
├── op_kernel/                # NPU 计算层
│   ├── batched_small_matmul_tiling.h   # Tiling 结构体
│   └── batched_small_matmul_kernel.asc # Kernel 实现
├── op_host/                  # Host 直调层
│   ├── batched_small_matmul.asc        # Host + main 入口
│   └── data_utils.h                    # 数据读写工具
├── op_extension/             # PyTorch 接入层
│   ├── batched_small_matmul_torch.cpp  # PyTorch host 实现
│   ├── register.cpp                    # TORCH_LIBRARY 注册
│   └── ops.h                           # 函数声明
├── scripts/                  # 测试脚本
│   ├── gen_data.py                     # 生成输入数据
│   ├── golden.py                       # Golden 计算函数
│   ├── verify_result.py                # 直调通路精度验证
│   └── test_torch.py                   # PyTorch 通路测试
├── CMakeLists.txt             # 双 target：可执行文件 + .so
├── run.sh                     # 一键运行
└── README.md
```

## 快速开始

### 编译

```bash
mkdir -p build && cd build
cmake .. && make -j4
```

### 运行（可执行文件通路）

```bash
# 用法: bash run.sh <D> <Batch> <doModulo>
bash run.sh 4 10 0
```

或有 PyTorch 通路：

```python
import torch
import torch_npu

torch.ops.load_library("build/libbatched_small_matmul_ops.so")

a = torch.randn(10, 4, 4).float().npu()
b = torch.randn(10, 4, 4).float().npu()
c = torch.ops.npu.batched_small_matmul(a, b, 4, False)  # D=4, no modulo
```

## 设计要点

- **双路径设计**：D<16 走 Vector 路径（手动 matmul），D≥16 走 Cube 路径（MatmulImpl）
- **精度**：DAV_2201 仅支持 fp32，整数结果精度有限（见 docs/DESIGN.md §7）
- **多核切分**：按 batch 维度均匀分配给多个 AI Core
- **UB 切分**：每次迭代处理 ubBatchPerIter 个 batch item

## 测试结果

| 通路 | 状态 | 说明 |
|------|------|------|
| 可执行文件 | ✅ | D=1,2,4,8 用例全部通过，Max Diff=0 |
| PyTorch | ✅ | 所有 Path A 用例通过，Max Diff=0 |
| Path B (Cube) | ⬜ | 未实现，待后续迭代 |

## 参考资料

- 技术设计：docs/DESIGN.md
- 开发计划：docs/PLAN.md
- 环境检查：docs/environment.md
