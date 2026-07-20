# Abs 算子

对输入张量的每个元素取绝对值：`y = |x|`

- **算子类别**: Elementwise（逐元素一元）
- **支持数据类型**: FP32 (float), FP16 (half), BF16 (bfloat16_t)
- **调用方式**: `<<<>>>` Kernel 直调 + TORCH_LIBRARY PyTorch 对接
- **芯片**: Ascend 910B3 (DAV_2201)

## 文件结构

```
├── op_kernel/
│   ├── abs_tiling.h          Tiling 常量 + 结构体（kernel 和 host 共用）
│   └── abs_kernel.asc        纯 kernel 代码（KernelAbs + BF16 特化 + 3 个 dtype 入口）
├── op_host/
│   ├── abs.asc               Host + main 入口（自动检测 dim0）
│   └── data_utils.h          数据读写工具
├── op_extension/
│   ├── abs_torch.cpp         PyTorch host 实现（Tiling + dtype 分发）
│   ├── register.cpp           TORCH_LIBRARY 注册（含 Meta backend）
│   └── ops.h                  函数声明
├── scripts/
│   ├── gen_data.py            测试数据生成
│   ├── golden.py              Golden 计算（双通路共用）
│   ├── verify_result.py       直调通路精度验证
│   ├── test_torch.py          PyTorch 通路测试
│   └── run_all_tests.py       全量测试（8 用例 × 2 通路）
├── CMakeLists.txt             双 target：可执行文件 + libabs_ops.so
├── run.sh                     一键运行
└── docs/
    ├── DESIGN.md              技术设计文档
    ├── PLAN.md                开发计划与测试结果
    └── perf/round_001/        性能采集数据
```

## 快速开始

### 方式一：直调验证（可执行文件）

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
bash run.sh
```

或手动执行：

```bash
cd build && cmake .. && make -j
cd .. && python3 scripts/gen_data.py
cd build && ./abs fp32
python3 ../scripts/verify_result.py output/output.bin output/golden.bin
```

### 方式二：PyTorch 调用

```python
import torch
import torch_npu

torch.ops.load_library("build/libabs_ops.so")

# FP32
x = torch.randn(1024, dtype=torch.float32).npu()
y = torch.ops.npu.abs(x)
assert torch.allclose(y.cpu(), x.cpu().abs())

# FP16
x_half = torch.randn(512, dtype=torch.float16).npu()
y_half = torch.ops.npu.abs(x_half)

# BF16
x_bf16 = torch.randn(256, dtype=torch.bfloat16).npu()
y_bf16 = torch.ops.npu.abs(x_bf16)
```

### 全量测试

```bash
cd build && python3 ../scripts/run_all_tests.py
```

## 实现要点

| 分支 | 计算逻辑 | Buffer |
|------|---------|--------|
| FP32 | `Abs<float>(y, x, count)` | inQueue×2 + outQueue×2（16B/elem） |
| FP16 | `Abs<half>(y, x, count)` | inQueue×2 + outQueue×2（8B/elem） |
| BF16 | `Cast→FP32 Abs→Cast` | inQueue×2 + outQueue×2 + tmpBuf×1（12B/elem） |

- **双缓冲**: BUFFER_NUM=2，MTE↔Vector 流水部分重叠
- **多核切分**: 标准 EleWise 策略，沿 dim0 均匀切分，每核 ≥4KB
- **数据搬运**: DataCopyPad（自动处理 32B 非对齐场景）

## 性能

| 指标 | 值 |
|------|------|
| 测试规模 | 1M FP32 元素 |
| Task Duration | 5.46 us |
| Block Dim | 40（满核） |
| 主导流水 | MTE2 (56.7%) + Scalar (41.2%) |

详细性能数据见 [perf/round_001/summary.txt](docs/perf/round_001/summary.txt)。
