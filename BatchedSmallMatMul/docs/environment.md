# 环境检查报告

**算子**: BatchedSmallMatMul   **状态**: ✅ 通过   **时间**: 2026-07-20T04:09:34+00:00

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

- ✅ bisheng: `/usr/local/Ascend/cann-9.1.0-beta.1/bin/bisheng`
- ✅ kernel_operator.h: `/usr/local/Ascend/cann-9.1.0-beta.1/aarch64-linux/include/ascendc/basic_api/kernel_operator.h`
- ✅ libregister.so: `/usr/local/Ascend/cann-9.1.0-beta.1/aarch64-linux/devlib/linux/x86_64/libregister.so`
- ✅ libascendcl.so: `/usr/local/Ascend/cann-9.1.0-beta.1/aarch64-linux/devlib/linux/x86_64/libascendcl.so`

## asc-devkit

- ✅ 路径: `/root/.claude/asc-devkit`
- API 文档: 1167 个
- 示例: 242 个
- CMake 配置: ✅

## 检查汇总

- 错误: 0
- 警告: 6
- NPU Arch (运行时检测): dav-2201

### 警告明细

- ⚠ custom_nn: LD_LIBRARY_PATH 未配置
- ⚠ custom_transformer: LD_LIBRARY_PATH 未配置
- ⚠ custom_math: LD_LIBRARY_PATH 未配置
- ⚠ customize_nn: LD_LIBRARY_PATH 未配置
- ⚠ fla_npu_transformer: LD_LIBRARY_PATH 未配置
- ⚠ 日志打屏未开启 (ASCEND_SLOG_PRINT_TO_STDOUT=1)
