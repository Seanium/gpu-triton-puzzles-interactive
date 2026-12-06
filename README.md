# GPU Puzzles × Triton Puzzles 交互精学指南

基于 Sasha Rush 的 [srush/GPU-Puzzles](https://github.com/srush/GPU-Puzzles)（CUDA 线程级 14 题）与 [srush/Triton-Puzzles](https://github.com/srush/Triton-Puzzles)（Triton 块级 12 题）源码构建的中文交互精学站点，完整覆盖全部 26 道题目、原版可视化图解、推导剖析与经数值仿真验证的参考题解。

## 在线阅读

- 交互精学版：https://seanium.github.io/gpu-triton-puzzles-interactive/

## 内容特点

- **26 题逐题精解**：保留原 Notebook 的函数签名、PyTorch/NumPy 参考规格、启动网格与边界约束，并提取全部 35 张原版 SVG/PNG 示意图。
- **双轨对照学习**：前半部分从 SIMT 线程索引、Guard 越界保护、Shared Memory、`syncthreads()` 同步、Halo 卷积、并行前缀和一路推进到双屏障分块 GEMM；后半部分切入 Triton 的块级指针、2D 广播与掩码、融合算子与反向传播、Online Softmax、FlashAttention、Conv2D 及 INT4 量化矩阵乘。
- **先思考再看解 + 7 个交互模拟器**：每题采用折叠式「思路提示」与「完整参考题解」，配合线程 Guard、树形归约、Tiled MatMul、2D 偏移掩码、Online Softmax 溢出对比与 INT4 位解包等 7 个内置交互组件。

## 章节结构

| 章节 | 覆盖题目 | 核心主题 |
| --- | --- | --- |
| Part 0 | 总览 | CUDA SIMT vs Triton Block 模型、`lib.py` / `triton_viz` 模拟器与 26 题索引 |
| Part 1 | GPU P1–P4 | Map、Zip、Guards 与 2D 线程坐标映射 |
| Part 2 | GPU P5–P7 | Broadcast、1D Blocks 与 2D Blocks 全局坐标及合并访存 |
| Part 3 | GPU P8–P10 | Shared Memory、滑动窗口 Pooling 与 Dot Product 归约 |
| Part 4 | GPU P11–P12 | 1D Convolution（Halo 加载）与 Prefix Sum 并行扫描树 |
| Part 5 | GPU P13–P14 | Axis Sum 与双 `syncthreads()` 分块 Matrix Multiply |
| Part 6 | Triton P1–P4 | Constant Add、Block 分块、Outer Vector Add 与 2D Mask |
| Part 7 | Triton P5–P6 | Fused Outer Mul（ReLU 融合）与手写 Backwards |
| Part 8 | Triton P7–P8 | Long Sum 分块循环归约与数值稳定 Long Softmax |
| Part 9 | Triton P9 | Simple FlashAttention（Online Softmax 与输出重缩放推导） |
| Part 10 | Triton P10 | Two Dimensional Convolution（3D 指针步长与双维掩码） |
| Part 11 | Triton P11–P12 | 3D 批处理 Matrix Mult 与 INT4 量化位解包反量化 GEMM |

## 本地构建

```bash
npm install
node build.mjs
```

生成产物位于 `docs/` 目录。

## 致谢与许可

原题库与图解版权归 Sasha Rush（[GPU-Puzzles](https://github.com/srush/GPU-Puzzles) / [Triton-Puzzles](https://github.com/srush/Triton-Puzzles)）所有，本仓库仅作中文源码剖析、推导补充与交互学习呈现，采用 MIT 许可。
