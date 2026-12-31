# Triton A10 算子示例

适用于 **NVIDIA A10** 显卡的简单 Triton 算子入门示例，包含两个经典算子：`vector_add` 与逐行 `softmax`。

## 硬件背景：A10 规格

| 项目 | 参数 |
|------|------|
| 架构 | Ampere（compute capability 8.6, sm_86） |
| 显存 | 24GB GDDR6 |
| SM 数量 | 72 |
| 共享内存 | 每个 SM 100KB（可用上限约 99KB） |

## 包含的算子

1. **vector_add** —— 最基础的入门算子：`C = A + B`
   - 每个程序（program）处理一个数据块（`BLOCK_SIZE=1024`）
   - 使用越界掩码（mask）保证当 `n` 不是块大小整数倍时的内存安全
2. **softmax** —— 逐行 softmax（大模型推理中的常见模式）
   - 一次性载入整行，采用数值稳定写法（减去最大值防止指数溢出）
   - 使用固定启动参数 `num_warps=8`、`num_stages=2`（A10 / Ampere 上软件流水线的优选配置），并兼容老版 Triton 2.0.x：不在 kernel 签名里声明 `num_warps` / `num_stages`，避免老版本报 `duplicate argument` 的 SyntaxError
   - `BLOCK_SIZE` 按 A10 共享内存上限自动取 2 的幂（FP32 每行最大约 24000 列）

## 环境要求

```bash
pip install torch triton
nvidia-smi   # 验证 GPU 可用
```

需要一块支持 CUDA 的 NVIDIA GPU（示例针对 A10 / sm_86 调优，其他 Ampere 及以上架构显卡一般也可运行）。

## 运行

```bash
python triton_a10_demo.py
```

脚本会执行以下内容：

1. **正确性验证**：将 Triton 结果与 PyTorch 实现对比，输出最大误差（阈值 `1e-5`）
2. **性能对比**：分别对 `vector_add` 和 `softmax` 做 Triton vs PyTorch 的耗时基准测试（100 次迭代取平均）

示例输出：

```text
GPU: NVIDIA A10
Compute Capability: (8, 6)

[vector_add] 最大误差 = 0.000e+00  ✓ 通过
[softmax   ] 最大误差 = 9.537e-07  ✓ 通过

[性能] vector_add  Triton: 2.1 ms | PyTorch: 2.0 ms
[性能] softmax     Triton: 1.3 ms | PyTorch: 1.5 ms
```

## 代码结构

```text
triton_a10_demo.py
├── vector_add_kernel / vector_add   # 向量加法算子与封装
├── softmax_kernel / softmax         # 逐行 softmax 算子与封装（含 autotune）
└── main                             # 正确性验证 + 性能基准测试
```
