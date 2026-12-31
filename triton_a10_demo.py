# -*- coding: utf-8 -*-
"""
适用于 NVIDIA A10 显卡的简单 Triton 算子示例
=================================================
A10 规格:
  - 架构: Ampere (compute capability 8.6, sm_86)
  - 显存: 24GB GDDR6
  - SM 数量: 72
  - 共享内存: 每个 SM 100KB (可用上限约 99KB)

包含两个算子:
  1. vector_add  —— 最基础的入门算子
  2. softmax     —— 逐行 softmax（实际大模型推理中的常见模式）

环境要求:
  pip install torch triton
  验证 GPU: nvidia-smi
"""

import torch
import triton
import triton.language as tl

# ============================================================
# 算子 1: 向量加法  C = A + B
# ============================================================

@triton.jit
def vector_add_kernel(
    a_ptr, b_ptr, c_ptr,
    n_elements,              # 元素总数
    BLOCK_SIZE: tl.constexpr,  # 每个程序处理的元素数（编译期常量）
):
    # 每个程序(program)处理一个数据块
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # 越界掩码：当 n 不是 BLOCK_SIZE 整数倍时保护内存安全
    mask = offsets < n_elements

    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = a + b
    tl.store(c_ptr + offsets, c, mask=mask)


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.shape == b.shape and a.is_cuda and b.is_cuda
    c = torch.empty_like(a)
    n_elements = c.numel()
    # 启动网格: ceil(n / BLOCK_SIZE) 个程序
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    vector_add_kernel[grid](a, b, c, n_elements, BLOCK_SIZE=1024)
    return c


# ============================================================
# 算子 2: 逐行 Softmax（带自动调优，针对 A10 搜索最优配置）
# ============================================================

@triton.jit
def softmax_kernel(
    x_ptr, y_ptr,
    n_cols,
    x_row_stride, y_row_stride,
    BLOCK_SIZE: tl.constexpr,   # 覆盖整行的块大小（2 的幂）
    num_stages: tl.constexpr,   # 软件流水线级数（Ampere 适合 2~4）
):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x_row_ptr = x_ptr + row * x_row_stride
    # 一次性载入整行
    x = tl.load(x_row_ptr + col_offsets, mask=mask, other=-float('inf'))

    # 数值稳定的 softmax: 减去最大值防止指数溢出
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    denom = tl.sum(exp_x, axis=0)
    y = exp_x / denom

    y_row_ptr = y_ptr + row * y_row_stride
    tl.store(y_row_ptr + col_offsets, y, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)

    # A10 (sm_86) 的共享内存约 100KB/SM，FP32 每行最大约 24000 列
    # Triton 自动把 BLOCK_SIZE 向上取整到 2 的幂
    BLOCK_SIZE = triton.next_power_of_2(max(n_cols, 16))

    # 自动调优: 让 Triton 在 A10 上实测选出最快的 num_warps / num_stages
    @triton.autotune(
        configs=[
            triton.Config({'num_warps': 4, 'num_stages': 2}),
            triton.Config({'num_warps': 8, 'num_stages': 2}),
            triton.Config({'num_warps': 8, 'num_stages': 3}),
            triton.Config({'num_warps': 16, 'num_stages': 2}),
        ],
        key=['n_cols'],   # n_cols 变化时重新调优
    )
    def launch(grid_rows, x, y, n_cols, xs, ys, BLOCK):
        softmax_kernel[(grid_rows,)](
            x, y, n_cols, xs, ys,
            BLOCK_SIZE=BLOCK,
            num_warps=launch.num_warps,     # 由 autotune 注入
            num_stages=launch.num_stages,
        )

    launch(n_rows, x, y, n_cols, x.stride(0), y.stride(0), BLOCK_SIZE)
    return y


# ============================================================
# 测试与验证
# ============================================================

def main():
    assert torch.cuda.is_available(), "未检测到 CUDA GPU"
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute Capability: {torch.cuda.get_device_capability(0)}\n")

    # ---- 测试向量加法 ----
    n = 10_000_000
    a = torch.randn(n, device=device)
    b = torch.randn(n, device=device)
    c_triton = vector_add(a, b)
    c_torch = a + b
    err = (c_triton - c_torch).abs().max().item()
    print(f"[vector_add] 最大误差 = {err:.3e}  {'✓ 通过' if err < 1e-5 else '✗ 失败'}")

    # ---- 测试 softmax ----
    x = torch.randn(4096, 1024, device=device)
    y_triton = softmax(x)
    y_torch = torch.softmax(x, dim=-1)
    err = (y_triton - y_torch).abs().max().item()
    print(f"[softmax   ] 最大误差 = {err:.3e}  {'✓ 通过' if err < 1e-5 else '✗ 失败'}")

    # ---- 简单性能对比 ----
    import time

    def bench(fn, iters=100):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000  # ms

    t_triton = bench(lambda: vector_add(a, b))
    t_torch = bench(lambda: a + b)
    print(f"\n[性能] vector_add  Triton: {t_triton:.3f} ms | PyTorch: {t_torch:.3f} ms")

    t_triton = bench(lambda: softmax(x))
    t_torch = bench(lambda: torch.softmax(x, dim=-1))
    print(f"[性能] softmax     Triton: {t_triton:.3f} ms | PyTorch: {t_torch:.3f} ms")


if __name__ == "__main__":
    main()
