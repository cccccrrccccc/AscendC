# 环境检查报告

**算子**: Abs   **状态**: ✅ 通过   **时间**: 2026-07-20T12:00:00+08:00

## 硬件

| 项 | 值 |
|----|----|
| 芯片型号 | Ascend 910B3 |
| SocVersion | ASCEND910B |
| 设备数 | 8 |

> NPU Arch / `--npu-arch` 编译参数由 Architect 在 Step 2 通过 `/npu-arch` skill 查得后写入 DESIGN.md，本章节不填。

## CANN

- ASCEND_HOME_PATH: `/usr/local/Ascend/cann-9.1.0-beta.1`
- 版本: `9.1.0-beta.1`
- CPU 架构目录: `aarch64-linux`

## 编译器与库

> 标 ✅ 的前提是 `test -x <path>` 通过（对可执行文件）或 `test -f <path>` 通过（对头文件/.so）；存在但不可执行 → ❌。

- ✅ bisheng: `/usr/local/Ascend/cann-9.1.0-beta.1/aarch64-linux/bin/bisheng`
- ✅ kernel_operator.h: `/usr/local/Ascend/cann-9.1.0-beta.1/aarch64-linux/asc/include/kernel_operator.h`
- ✅ libregister.so: `/usr/local/Ascend/cann-9.1.0-beta.1/aarch64-linux/devlib/linux/aarch64/libregister.so`
- ✅ libascendcl.so: `/usr/local/Ascend/cann-9.1.0-beta.1/aarch64-linux/devlib/linux/aarch64/libascendcl.so`

## asc-devkit

- ✅ 路径: `/data/jq/gitcode/asc-devkit`
- API 文档: 2182 个
- 示例: 246 个
- CMake 配置: ✅

## 检查汇总

- 错误: 0
- 警告: 5

### 警告明细（如 0 则省略本节）
- ⚠ custom_nn/custom_transformer/custom_math/customize_nn/fla_npu_transformer 的 LD_LIBRARY_PATH 未配置（按需运行 set_env.sh 即可）
- ⚠ ASCEND_SLOG_PRINT_TO_STDOUT 未开启（调试日志打屏，非必需）
