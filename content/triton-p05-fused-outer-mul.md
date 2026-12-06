---
title: Triton Puzzle 5：Fused Outer Multiplication（算子融合）
---

本节在 [Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) 的二维分块网格与双维掩码基础上，引入 GPU 高性能计算最核心的优化范式——**算子融合**（Operator Fusion）：在单个 Triton 核函数内，先对行向量 $x \in \mathbb{R}^{100}$ 与列向量 $y \in \mathbb{R}^{90}$ 执行二维分块外积乘法，随后直接在片上寄存器块内施加 ReLU 激活并一次性写回输出矩阵 $z \in \mathbb{R}^{90 \times 100}$。通过省去中间乘积矩阵对全局显存（HBM）的写回与二次读取，本核函数将理论片外显存流量压缩至非融合实现的约 $1/3$。

## 题目规格与张量布局

给定长度为 $N_0 = 100$ 的行向量 $x$ 与长度为 $N_1 = 90$ 的列向量 $y$，核函数需在两个 Program Block 轴上协同计算如下融合外积规范（Specification）：

$$z_{j, i} = \text{relu}(x_i \times y_j) = \max(0,\; x_i \cdot y_j) \quad \text{for } i = 1 \ldots N_0,\; j = 1 \ldots N_1$$

> 注：原题数学公式采用 1-based 下标 $i = 1 \ldots N_0,\; j = 1 \ldots N_1$；在 PyTorch 张量与 Triton 线性内存寻址中，对应的零基坐标为列索引 $i \in \{0, 1, \dots, N_0 - 1\}$ 与行索引 $j \in \{0, 1, \dots, N_1 - 1\}$。

本题的块宽 `B0` 严格小于向量 $x$ 的长度 `N0`，块高 `B1` 严格小于向量 $y$ 的长度 `N1`，因此两个轴向都存在尾部越界槽位。完整张量形态与评测配置如下表：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入向量 `x`（行向量）** | `Float32[Tensor, "100"]` | 沿输出矩阵**列方向**（第 1 维，长度 $N_0 = 100$）广播；由 `torch.rand(100) - 0.5` 生成，值域 $[-0.5, 0.5)$ |
| **输入向量 `y`（列向量）** | `Float32[Tensor, "90"]` | 沿输出矩阵**行方向**（第 0 维，长度 $N_1 = 90$）广播；由 `torch.rand(90) - 0.5` 生成，值域 $[-0.5, 0.5)$ |
| **输出矩阵 `z`** | `Float32[Tensor, "90 100"]` | 行主序（C-contiguous）二维张量，形状为 $(N_1, N_0)$，行步长 `stride_0 = N0 = 100`，列步长 `stride_1 = 1` |
| **参考规范 `mul_relu_block_spec`** | `torch.relu(x[None, :] * y[:, None])` | 先升维广播为 $(90, 100)$ 外积，再逐元素取 ReLU |
| **尺寸参数 `nelem`** | `{"N0": 100, "N1": 90}` | 沿 `axis 0` 对应 $x$ 长度 $N_0 = 100$；沿 `axis 1` 对应 $y$ 长度 $N_1 = 90$ |
| **分块参数 `B`（默认）** | `{"B0": 32, "B1": 32}` | `test()` 默认 `B0 = 32`，且因 `"N1" in nelem` 自动补齐 `B1 = 32` |
| **启动网格 `grid`** | `(4, 3, 1)` | $G_0 = \text{cdiv}(100, 32) = 4$，$G_1 = \text{cdiv}(90, 32) = 3$，共启动 $12$ 个 Program 实例 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 经 `triton_viz` 访存追踪器严格审计，零越界读与零越界写 |

![Triton Puzzle 5 (Fused Outer Multiplication) 二维分块与边界溢出示意图：左上为行向量 x 被 4 个浅蓝色块（编号 1 至 4）切分，其中第 4 块向右超出黑框边界；左下为列向量 y 被 3 个粉色块（编号 1 至 3）切分，其中第 3 块向右超出黑框边界；右侧为输出矩阵 z 被 3×4 共 12 个浅绿色二维块覆盖（左上块标有 1,1），最右侧第 4 列块与最底部第 3 行块均超出有效矩阵黑框，需双维掩码裁剪](/assets/images/triton/triton_puzzle_5_fused_outer_multiplication_c26_0.png)

结合示意图，必须牢记 Triton Puzzles 贯穿 P3–P6 的**轴向映射约定**：

- **第 0 轴（`pid_0` / `B0` / `N0`）对应矩阵的列与向量 `x`**：图左上 4 个蓝色块沿横向切分长度为 $100$ 的 `x`，对应输出矩阵 `z` 的 4 列分块；第 4 块（`pid_0 = 3`）覆盖下标 `[96..127]`，超出黑框的 28 个槽位必须屏蔽。
- **第 1 轴（`pid_1` / `B1` / `N1`）对应矩阵的行与向量 `y`**：图左下 3 个粉色块切分长度为 $90$ 的 `y`，对应输出矩阵 `z` 的 3 行分块；第 3 块（`pid_1 = 2`）覆盖下标 `[64..95]`，超出黑框的 6 个槽位必须屏蔽。
- **输入值域与 ReLU 稀疏性**：由于 `test()` 使用 `torch.rand(*v) - 0.5` 生成均值为 $0$、正负对称分布的输入，乘积 $x_i y_j$ 约有 $50\%$ 为负数，将在片上寄存器内被 ReLU 直接截断为 $0.0$。

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 27）中 Puzzle 5 的完整起始代码与评测调用：

```python
def mul_relu_block_spec(x: Float32[Tensor, "100"], y: Float32[Tensor, "90"]) -> Float32[Tensor, "90 100"]:
    return torch.relu(x[None, :] * y[:, None])

@triton.jit
def mul_relu_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    # TODO: add implementation
    return

test(mul_relu_block_kernel, mul_relu_block_spec, nelem={"N0": 100, "N1": 90})
```

评测函数 `test(puzzle, puzzle_spec, nelem={}, B={"B0": 32}, viz=True)`（上游 Notebook Cell 3）在调用上述代码时的完整执行链路如下：

1. **自动补齐二维块尺寸**：调用方未显式传入 `B`，默认 `B = {"B0": 32}`；因 `"N1" in nelem` 且 `"B1" not in B`，框架自动设置 `B["B1"] = 32`。
2. **张量分配与解包**：根据 `jaxtyping` 注解依次分配 `x`（`[100]`）、`y`（`[90]`）与输出缓冲区 `z`（`[90, 100]`），数值均为 `torch.rand(*shape) - 0.5`，随后以裸设备指针 `x_ptr`、`y_ptr`、`z_ptr` 传入核函数。
3. **3D 启动网格推导**：
   ```python
   grid = lambda meta: (
       triton.cdiv(nelem["N0"], meta["B0"]),
       triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
       triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
   )
   ```
   代入 `N0=100, N1=90, B0=32, B1=32` 后生成 `grid = (4, 3, 1)`，依次调度 12 个独立的 `(pid_0, pid_1)` Program 实例。
4. **访存合规性与数值校验**：`triton_viz.trace("tracer")` 记录全部 `tl.load`（蓝色）与 `tl.store`（橙色）访问坐标；若任意一个未屏蔽槽位越过 `x[0..99]`、`y[0..89]` 或 `z[0..8999]` 边界，即便最终数值碰巧一致，也会立即报 `Invalid Access` 失败。

<div class="intuition-box">
<div class="box-label">核心区别：为什么 Puzzle 5 的内核里没有任何中间矩阵指针？</div>

在未融合的 Eager PyTorch 执行路径中，`torch.relu(x[None, :] * y[:, None])` 会向 CUDA 流提交**两次独立的核函数启动**：

1. **核函数 1（外积乘）**：从 HBM 读取 $x$ 与 $y$，分配一块独立的 $90 \times 100$ 临时显存缓冲区 $t$，将 $t_{j, i} = x_i \cdot y_j$ 写回 HBM；
2. **核函数 2（ReLU）**：重新从 HBM 读回整张 $90 \times 100$ 临时矩阵 $t$，逐元素计算 $\max(0, t_{j, i})$，再写入最终显存缓冲区 $z$。

而在 Triton Puzzle 5 中，外积结果 `z = y[:, None] * x[None, :]` 始终驻留在流多处理器（SM）的**片上寄存器文件**（Register File）中，紧接着的 ReLU 直接在寄存器内以单条浮点比较/取大指令原地完成，中间张量 $t$ 从未在 HBM 中分配或物化（Materialize）。

</div>

## 硬件执行模型、二维寻址与算子融合数学推导

### 1. 二维分块坐标、行主序线性化与四类边界区域

对任意 Program 实例 `(pid_0, pid_1)`，先沿两轴独立构造 1D 全局索引向量与 1D 布尔掩码：

$$\mathbf{off}_x = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1] \in \mathbb{Z}^{B_0}, \qquad \mathbf{m}_x = (\mathbf{off}_x < N_0) \in \{0, 1\}^{B_0}$$

$$\mathbf{off}_y = \text{pid}_1 \cdot B_1 + [0, 1, \dots, B_1 - 1] \in \mathbb{Z}^{B_1}, \qquad \mathbf{m}_y = (\mathbf{off}_y < N_1) \in \{0, 1\}^{B_1}$$

当输出张量 `z` 按 PyTorch 默认的行主序存储，形状为 $(N_1, N_0)$ 时，任意二维坐标 $(j, i)$（第 $j$ 行、第 $i$ 列）对应的 1D 线性元素偏移为：

$$\text{linear\_offset}(j, i) = j \cdot \text{stride}_0 + i \cdot \text{stride}_1 = j \cdot N_0 + i$$

利用 Triton 的广播机制，将 $\mathbf{off}_y$ 升维为列向量 $(B_1, 1)$、$\mathbf{off}_x$ 升维为行向量 $(1, B_0)$，即可一次生成完整的 $B_1 \times B_0$ 输出偏移矩阵与二维联合布尔掩码矩阵：

$$\mathbf{Off}_z = \mathbf{off}_y[:, \text{None}] \cdot N_0 + \mathbf{off}_x[\text{None}, :] \in \mathbb{Z}^{B_1 \times B_0}$$

$$\mathbf{M}_z = \mathbf{m}_y[:, \text{None}] \;\land\; \mathbf{m}_x[\text{None}, :] \in \{0, 1\}^{B_1 \times B_0}$$

注意行内合并访存属性：沿最内层列维（`off_x[None, :]`）相邻两个元素满足 $\Delta \text{Off}_z = +1$，对应 $4\text{ B}$ 连续字节跨度。每行 $B_0 = 32$ 个 FP32 元素恰好占 $32 \times 4\text{ B} = 128\text{ B}$，完整落入 GPU 单条 L1 Cache Line，保证 `tl.store` 按全速合并写回 HBM。

<div class="formula-card">
<div class="box-label">完整数学推导：网格覆盖审计、HBM 流量缩减与算术强度 3× 跃升</div>

**1. 网格尺寸与 12 个分块的精确有效槽位划分**

由向上取整除法 `cdiv(N, B) = floor((N + B - 1) / B)`，代入 $N_0 = 100, B_0 = 32$ 与 $N_1 = 90, B_1 = 32$：

$$G_0 = \left\lfloor \frac{100 + 32 - 1}{32} \right\rfloor = 4, \qquad G_1 = \left\lfloor \frac{90 + 32 - 1}{32} \right\rfloor = 3$$

各轴尾部越界槽位数分别为：

$$T_x = G_0 B_0 - N_0 = 128 - 100 = 28, \qquad T_y = G_1 B_1 - N_1 = 96 - 90 = 6$$

整个网格共发射 $G_0 G_1 \cdot B_0 B_1 = 12 \times 1024 = 12{,}288$ 个二维槽位，其中有效元素为 $N_1 N_0 = 90 \times 100 = 9{,}000$ 个，被二维掩码 $\mathbf{M}_z$ 屏蔽的越界槽位共 $3{,}288$ 个（占比 $26.76\%$）。12 个 Program 块按几何边界分为四类：

- **内部满载块**（$\text{pid}_0 \in \{0, 1, 2\},\; \text{pid}_1 \in \{0, 1\}$，共 $6$ 块）：每块有效 $32 \times 32 = 1{,}024$ 槽位，屏蔽 $0$ 槽位，合计 $6{,}144$ 有效元素；
- **右边界列截断块**（$\text{pid}_0 = 3,\; \text{pid}_1 \in \{0, 1\}$，共 $2$ 块）：列有效仅 $100 - 96 = 4$，每块有效 $32 \times 4 = 128$ 槽位，屏蔽 $896$ 槽位，合计 $256$ 有效元素；
- **下边界行截断块**（$\text{pid}_0 \in \{0, 1, 2\},\; \text{pid}_1 = 2$，共 $3$ 块）：行有效仅 $90 - 64 = 26$，每块有效 $26 \times 32 = 832$ 槽位，屏蔽 $192$ 槽位，合计 $2{,}496$ 有效元素；
- **右下角双维截断块**（$\text{pid}_0 = 3,\; \text{pid}_1 = 2$，共 $1$ 块）：有效仅 $26 \times 4 = 104$ 槽位，屏蔽 $920$ 槽位（有效率仅 $10.16\%$）。

总和校验：$6{,}144 + 256 + 2{,}496 + 104 = 9{,}000$，$0 + 2 \times 896 + 3 \times 192 + 920 = 3{,}288$，$9{,}000 + 3{,}288 = 12{,}288$。

**2. 片上寄存器复用倍率（Input-to-Output Expansion）**

单个满载块只需加载 $B_0 = 32$ 个 `x` 元素与 $B_1 = 32$ 个 `y` 元素，却生成 $B_0 B_1 = 1{,}024$ 个输出元素。输入加载与输出写回的元素数量比为：

$$\frac{B_0 + B_1}{B_0 B_1} = \frac{1}{B_1} + \frac{1}{B_0} = \frac{1}{32} + \frac{1}{32} = \frac{1}{16} = 6.25\%$$

即每个从全局内存加载的 $x_i$ 在片上寄存器中被纵向复用 $B_1 = 32$ 次，每个 $y_j$ 被横向复用 $B_0 = 32$ 次。整个 $32 \times 32$ FP32 块仅占用 $1024 \times 4\text{ B} = 4\text{ KiB}$ 寄存器；在默认 `num_warps = 4`（128 物理线程）下，平均每线程仅持有 $8$ 个 FP32 寄存器（远低于 NVIDIA SM 单线程 255 个寄存器上限），不会造成寄存器溢出（Register Spilling）。

**3. 算子融合 vs 非融合：HBM 流量与算术强度严格推导**

设元素字节宽度 $s = 4\text{ B}$（FP32）。总运算量为外积乘法 $N_0 N_1$ 次加上 ReLU 比较取大 $N_0 N_1$ 次，合计：

$$\text{FLOPs} = 2 N_0 N_1$$

在理想 L2 缓存命中前提下（向量 $x, y$ 仅从 HBM 读一次），对比两种实现的总 HBM 访存字节数：

- **非融合双核函数**（Kernel 1 读 $x, y$ 写 $t$；Kernel 2 读 $t$ 写 $z$）：
  $$\text{Bytes}_{\text{unfused}} = \underbrace{s(N_0 + N_1) + s N_0 N_1}_{\text{Outer Mul 核}} + \underbrace{s N_0 N_1 + s N_0 N_1}_{\text{ReLU 核}} = 3s N_0 N_1 + s(N_0 + N_1)$$
- **融合单核函数**（Triton Puzzle 5：读 $x, y$，寄存器内乘并 ReLU，直接写 $z$）：
  $$\text{Bytes}_{\text{fused}} = s(N_0 + N_1) + s N_0 N_1$$

由此推导 HBM 访存流量缩减倍率 $R_{\text{IO}}$：

$$R_{\text{IO}} = \frac{\text{Bytes}_{\text{unfused}}}{\text{Bytes}_{\text{fused}}} = \frac{3 N_0 N_1 + (N_0 + N_1)}{N_0 N_1 + (N_0 + N_1)} = \frac{3 + \frac{N_0 + N_1}{N_0 N_1}}{1 + \frac{N_0 + N_1}{N_0 N_1}} \xrightarrow{N_0, N_1 \to \infty} 3\times$$

代入本题具体尺寸 $N_0 = 100,\; N_1 = 90,\; s = 4\text{ B}$：

- 非融合 HBM 流量：$12 \times 9000 + 4 \times 190 = 108{,}760\text{ B} \approx 106.2\text{ KiB}$；
- 融合 HBM 流量：$4 \times 9000 + 4 \times 190 = 36{,}760\text{ B} \approx 35.9\text{ KiB}$；
- 实际缩减倍率：$108{,}760 / 36{,}760 \approx \mathbf{2.96\times}$（直接消除了 $72{,}000\text{ B}$，即 $66.2\%$ 的片外流量）；
- 即使在无 L2 复用的最坏情形下（$x$ 被读 $G_1 = 3$ 次、$y$ 被读 $G_0 = 4$ 次，输入流量升至 $4(300 + 360) = 2{,}640\text{ B}$），流量仍从 $110{,}640\text{ B}$ 降至 $38{,}640\text{ B}$，缩减倍率依然高达 $\mathbf{2.86\times}$。

进一步计算两者的算术强度（Arithmetic Intensity，FP32）：

$$\text{AI}_{\text{unfused}} = \frac{2 N_0 N_1}{12 N_0 N_1 + 4(N_0 + N_1)} \to \frac{1}{6} \approx 0.167\;\text{FLOP/B}$$

$$\text{AI}_{\text{fused}} = \frac{2 N_0 N_1}{4 N_0 N_1 + 4(N_0 + N_1)} \to \frac{1}{2} = 0.500\;\text{FLOP/B}$$

融合后算术强度精确提升至 **$3\times$**。由于两种方案的 AI 均远低于现代 GPU 的计算—带宽脊点（通常 $> 100\text{ FLOP/B}$），算子仍处于**显存带宽受限区间**（Memory-Bound），因此 $3\times$ 的 HBM 流量缩减可直接转化为接近 $3\times$ 的端到端墙钟加速，同时省去一次核函数启动延迟与整张中间矩阵 $t$ 的显存峰值占用。

</div>

### 2. 非融合 vs 融合实现关键指标对照

| 维度 | 非融合双核（`t = x[None,:] * y[:,None]; z = relu(t)`） | 融合单核（Triton Puzzle 5 `mul_relu_block_kernel`） |
| :--- | :--- | :--- |
| **核函数启动次数** | $2$ 次（Outer Mul + ReLU） | **$1$ 次**（单核内串联完成） |
| **中间张量 $t$ 显存占用** | $4 N_0 N_1\text{ B}$（本题额外占 $36\text{ KiB}$；$4096^2$ 时额外占 $64\text{ MiB}$） | **$0\text{ B}$**（仅存于 SM 片上寄存器） |
| **HBM 读写总流量（大矩阵渐近）** | $12 N_0 N_1\text{ B}$（写 $t$ + 读 $t$ + 写 $z$） | **$4 N_0 N_1\text{ B}$**（仅最终写 $z$） |
| **算术强度（FP32）** | $\approx 0.167\text{ FLOP/B}$ | **$\approx 0.500\text{ FLOP/B}$**（$3\times$ 提升） |
| **与 CUDA 轨道对照** | 类似分别启动 [GPU Puzzle 5](../gpu-p05-broadcast/) + 一次独立 Map 核 | 在 [GPU Puzzle 7](../gpu-p07-blocks-2d/) 的 2D 网格循环内原地写 `max(0, a[j]*b[i])` |

### 3. 交互实验：二维分块偏移、联合掩码与四类边界切换

利用下方 Triton 二维偏移与掩码模拟器（底层固定 $2 \times 4 = 8$ 槽位分块），亲手复现 Puzzle 5 示意图中的四类边界块行为：

> **符号对应提示**：模拟器中的行数是 `N0`、列数是 `N1`（线性偏移公式 `off_0[:, None] * N1 + off_1[None, :]`）；而本题规范中输出 `z` 形状为 `(N1, N0) = (90, 100)`，因此**模拟器的行维对应本题的 `y` 轴（`N1 = 90`、`pid_1`），模拟器的列维对应本题的 `x` 轴（`N0 = 100`、`pid_0`）**，行步长恒等于矩阵的**列数**。

建议按以下 4 步切换参数观察状态跃迁：

1. **内部满载块**：设有效行数 `N0 = 3`、有效列数 `N1 = 5`，`Program ID = (0, 0)`。全部 8 个槽位均有效（`100%`），且同行线性偏移按 `+1` 严格递增（`ptr+0..3`、`ptr+5..8`），复现 Puzzle 5 中 6 个内部满块。
2. **右边界列截断块**：保持 `N0 = 3, N1 = 5`，将 `Program ID` 切至 `(0, 1)`。列索引超出 `5` 的右侧 3 列全部转为 `MASK=0`（有效占比骤降至 `25%`），对应 Puzzle 5 中 `pid_0 = 3, pid_1 ∈ {0, 1}` 的 2 个右边界块。
3. **下边界行截断块**：保持 `N0 = 3, N1 = 5`，将 `Program ID` 切至 `(1, 0)`。第 2 行（全局行号 `3`）整行触发 `MASK=0`（有效占比 `50%`），对应 Puzzle 5 中 `pid_0 ∈ {0, 1, 2}, pid_1 = 2` 的 3 个下边界块。
4. **右下角双维截断块**：将 `Program ID` 切至 `(1, 1)`。行与列两个布尔掩码同时生效，仅左上角 `(2, 4)` 唯一槽位存活（`1/8 = 12.5%`），完整对应 Puzzle 5 右下角 `(pid_0 = 3, pid_1 = 2)` 仅剩 $26 \times 4 = 104$ 个有效槽位的极端角块。

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

## 参考题解与逐行剖析

在展开参考实现之前，先自行检查 3 个关键点：(1) `off_z` 中乘以行步长 `N0` 的究竟是 `off_y[:, None]` 还是 `off_x[:, None]`？(2) 加载 `x` 和 `y` 时是否都带上了各自的一维 `mask`？(3) 如何在不引入任何中间存储的前提下用 `tl.where` 或 `tl.maximum` 完成寄存器级 ReLU？

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码（标准解）

```python
@triton.jit
def mul_relu_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # 1. 计算沿第 0 轴（x / 列）和第 1 轴（y / 行）的 1D 全局索引与 1D 掩码
    off_x = pid_0 * B0 + tl.arange(0, B0)
    off_y = pid_1 * B1 + tl.arange(0, B1)
    mask_x = off_x < N0
    mask_y = off_y < N1

    # 2. 按各自 1D 掩码安全加载向量分块，越界槽位以 0.0 填充
    x = tl.load(x_ptr + off_x, mask=mask_x, other=0.0)
    y = tl.load(y_ptr + off_y, mask=mask_y, other=0.0)

    # 3. 片上寄存器内执行广播外积乘 + 融合 ReLU（零中间显存读写）
    z = y[:, None] * x[None, :]
    z = tl.where(z > 0.0, z, 0.0)

    # 4. 构造行主序 (N1, N0) 2D 指针偏移矩阵与双维联合掩码，一次性写回 HBM
    off_z = off_y[:, None] * N0 + off_x[None, :]
    mask_z = mask_y[:, None] & mask_x[None, :]
    tl.store(z_ptr + off_z, z, mask=mask_z)
```

**等价单指令 ReLU 写法**：第 17 行也可写为 `z = tl.maximum(z, 0.0)`。两者在有限实数域与 `test()` 评测下完全等价：

- `tl.where(z > 0.0, z, 0.0)` 严格对应分段函数定义，遇到 `NaN` 时返回 `0.0`，并将 `-0.0` 归一化为 `+0.0`；
- `tl.maximum(z, 0.0)` 在 PTX 后端直接映射为单条 `max.f32` 指令，语义紧凑，常用于生产级融合内核（注：在反向传播中若需复用 `z > 0` 布尔掩码，则 `tl.where` 形式与 [Triton Puzzle 6：Fused Outer Mul Backward](../triton-p06-fused-bwd/) 的导数判断天然衔接）。

### 逐行 IR 类型、张量形态与执行剖析

以默认评测参数 `N0 = 100, N1 = 90, B0 = 32, B1 = 32, grid = (4, 3, 1)` 为例，任一 Program 实例 `(pid_0, pid_1)` 的逐行静态类型与底层行为如下：

| 代码语句 | 张量形状 | Triton IR 静态类型 | 底层访存与计算行为 |
| :--- | :--- | :--- | :--- |
| `off_x = pid_0 * B0 + tl.arange(0, B0)` | `(32,)` | `tensor<32xi32>` | 生成当前块负责的 32 个列索引 `[32·pid_0 .. 32·pid_0 + 31]` |
| `off_y = pid_1 * B1 + tl.arange(0, B1)` | `(32,)` | `tensor<32xi32>` | 生成当前块负责的 32 个行索引 `[32·pid_1 .. 32·pid_1 + 31]` |
| `mask_x = off_x < N0` / `mask_y = off_y < N1` | `(32,)` | `tensor<32xi1>` | 生成两轴 1-bit 谓词掩码向量；仅在 `pid_0 == 3` 或 `pid_1 == 2` 时出现 `False` |
| `x = tl.load(x_ptr + off_x, mask=mask_x, other=0.0)` | `(32,)` | `tensor<32xf32>` | 发射单次 128 字节合并谓词加载，将 `x` 片段载入寄存器；越界通道置 `0.0` |
| `y = tl.load(y_ptr + off_y, mask=mask_y, other=0.0)` | `(32,)` | `tensor<32xf32>` | 发射单次 128 字节合并谓词加载，将 `y` 片段载入寄存器；越界通道置 `0.0` |
| `z = y[:, None] * x[None, :]` | `(32, 32)` | `tensor<32x32xf32>` | 在片上寄存器执行广播外积，`y` 扩为 `(32, 1)`、`x` 扩为 `(1, 32)`，零显存访问 |
| `z = tl.where(z > 0.0, z, 0.0)` | `(32, 32)` | `tensor<32x32xf32>` | 在同一块寄存器上原地执行 1024 次并行 ReLU，无任何中间 HBM 流量 |
| `off_z = off_y[:, None] * N0 + off_x[None, :]` | `(32, 32)` | `tensor<32x32xi32>` | 按行步长 `N0 = 100` 展开 2D 行主序线性偏移矩阵，同行步长 `+1` 连续 |
| `mask_z = mask_y[:, None] & mask_x[None, :]` | `(32, 32)` | `tensor<32x32xi1>` | 两轴 1D 掩码做外逻辑与，精确屏蔽最右列（28 列）与最底行（6 行）越界槽位 |
| `tl.store(z_ptr + off_z, z, mask=mask_z)` | 无返回值 | `void` | 按行发起 32 次 128 字节合并谓词写回；`mask_z == False` 的通道不产生显存写事务 |

### 为什么 `z` 写成 `y[:, None] * x[None, :]` 而不是 `x[:, None] * y[None, :]`？

核心约束是**计算结果的维度顺序必须与 `off_z` 的维度顺序逐轴对齐**：

- 题目要求返回形状为 `(90, 100) = (N1, N0)`，即第 0 维是行 `y`（长度 `B1`），第 1 维是列 `x`（长度 `B0`）；
- `off_z = off_y[:, None] * N0 + off_x[None, :]` 的静态形状为 `(B1, B0)`；
- 因此 `z` 也必须是 `(B1, B0)`，即 `y[:, None] * x[None, :]`。若反写为 `x[:, None] * y[None, :]`，由于本题恰好 `B0 = B1 = 32`，Triton 不会报形状不匹配错误，却会把每个 $32 \times 32$ 块内部**静默转置**，导致 `torch.allclose` 数值彻底错误！

</details>

## 常见错误与工程陷阱

二维分块融合核把**步长（Stride）方向**、**双维掩码逻辑**与**广播轴对齐**三类高频 Bug 集中在同一段代码里。排查失败时优先逐项核对下表：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **Stride 乘错维度（最常见 Bug）** | `off_z = off_y[:, None] * N1 + off_x[None, :]` 或 `off_x[:, None] * N0 + off_y[None, :]` | `z` 形状为 `(N1, N0) = (90, 100)`，每行含 `N0 = 100` 个元素，行步长是 `N0` 而非 `N1`。误乘 `N1 = 90` 会导致行间地址严重重叠（**跨 Block 写-写竞态**）且尾部元素漏写 | 牢记 C-contiguous 规则：行索引乘**列数**（`off_y[:, None] * N0 + off_x[None, :]`） |
| **误用 `B0` 当行步长** | `off_z = off_y[:, None] * B0 + off_x[None, :]` | `B0 = 32` 只是单个块的宽度，而非完整矩阵的物理行跨度 `N0 = 100`；多块时所有块写回地址错位并互相踩踏 | 指针行步长永远使用张量全局列数 `N0`（通用场景由宿主显式传入 `stride_z0`） |
| **广播轴转置（块内静默错误）** | `z = x[:, None] * y[None, :]` 搭配 `off_z = off_y[:, None] * N0 + off_x[None, :]` | 当 `B0 == B1 == 32` 时两边形状同为 `(32, 32)` 不会触发编译报错，但块内元素变为 $z_{j,i} = x_j \cdot y_i$，每个 $32 \times 32$ 子块被错误转置 | 严格保持 `z`、`off_z`、`mask_z` 三者第 0 维均为 `y`（`[:, None]`）、第 1 维均为 `x`（`[None, :]`） |
| **用 Python `and` 或按位 `\|` 拼接双维掩码** | `mask_z = mask_y[:, None] and mask_x[None, :]` 或 `mask_y[:, None] \| mask_x[None, :]` | Triton 张量不支持 Python 短路逻辑 `and`（直接报编译错误）；误用 `\|`（逻辑或）会放行单维越界槽位，导致右边界和下边界越界写，触发 `triton-viz` 报 `Invalid Access` | 必须使用逐元素按位与 `&`：`mask_z = mask_y[:, None] & mask_x[None, :]` |
| **用 `off_z < N0 * N1` 替代双维掩码（隐蔽越界）** | `mask_z = off_z < N0 * N1` | 当 `pid_0 = 3, pid_1 = 0` 时，`off_y = 0, off_x = 100` 算出 `off_z = 0 * 100 + 100 = 100 < 9000`！该条件竟然为 `True`，导致第 0 行末尾的越界列非法覆写下一行 `z[1, 0]`，造成严重的**跨块写-写竞态（Write-Write Race）** | 2D 张量严禁只校验扁平总长度，必须分别校验 `off_x < N0` 与 `off_y < N1` 后取 `&` |
| **漏掉 `tl.load` 的 1D 掩码或 `other=0.0`** | `x = tl.load(x_ptr + off_x)` 仅在 `tl.store` 加 `mask_z` | 在 `pid_0 = 3` 读取 `x[100..127]` 与 `pid_1 = 2` 读取 `y[90..95]` 时发生显存越界读，`triton-viz` 直接报 `Invalid Access`；真实 GPU 上可能触发段错误（Illegal Memory Access） | `tl.load` 与 `tl.store` 两端都必须配置精确掩码，且加载侧显式指定 `other=0.0` |
| **试图插入 `syncthreads()` 同步外积与 ReLU** | 疑惑外积计算后是否需要块内同步再执行 ReLU | Triton 以 SSA 块级数据流描述单个 Program 内的运算，`tl.where(z > 0.0, z, 0.0)` 存在对 `z` 的直接寄存器依赖，编译器自动保证指令先后序，无需也不存在手动 `syncthreads()` | 块内算子融合直接串联张量表达式即可；跨 Program 间各写互不相交的 $B_1 \times B_0$ 块，天然无竞态 |

## 工程自测题

独立思考以下 4 道高频工程问题，再展开解析逐一核对：

<details><summary>Q1：为什么不能把二维掩码简化为单一条件 mask_z = (off_z < N0 * N1)？请举出一个具体的 (pid_0, pid_1) 坐标反例。</summary>

**绝对不能简化。** 单一线性边界条件只能拦截“超出整个缓冲区的总长度”，却无法拦截“列索引溢出后回绕到下一行合法区域”的横向越界。

**具体反例**：取 `pid_0 = 3, pid_1 = 0`，此时 `off_x = [96..127]`、`off_y = [0..31]`。考察块内槽位 `(r = 0, c = 4)`，对应全局坐标 `(j = 0, i = 100)`（显然列越界，因为有效列最大为 `99`）：

- 线性偏移：`off_z = 0 * 100 + 100 = 100`；
- 错误掩码判定：`100 < 9000` 为 `True`；
- 后果：Program `(3, 0)` 会把本应屏蔽的越界乘积写入 `z_ptr + 100`，也就是合法元素 `z[1, 0]` 的位置！而 `z[1, 0]` 同时正由 Program `(0, 0)` 计算并写回，两者产生**确定性的写-写数据竞态**，直接破坏第 1 行前 28 列的正确结果。

</details>

<details><summary>Q2：既然数学上 relu(x * y) 在 x >= 0 或 y >= 0 时满足结合性质，能否把 ReLU 提前到加载后对 x、y 各自取 relu(x) * relu(y) 来减少运算？</summary>

**数学上不成立，结果完全错误。**

取反例 $x_i = -2,\; y_j = -3$：

- 正确值：$\text{relu}((-2) \times (-3)) = \text{relu}(+6) = 6$；
- 提前 ReLU 的错误值：$\text{relu}(-2) \times \text{relu}(-3) = 0 \times 0 = 0 \neq 6$。

因为两负数相乘为正数，而 ReLU 会抹除负号信息，所以 ReLU **必须**在外积乘法 $x_i \cdot y_j$ 完成之后执行。好在乘法结果已完整驻留在片上寄存器中，乘后再执行 `tl.where(z > 0.0, z, 0.0)` 的代价仅为单条片上算术指令，几乎零额外开销。

</details>

<details><summary>Q3：在 Triton Puzzle 5 中，如果把块尺寸从 B0 = B1 = 32 增大到 B0 = B1 = 64，会对 HBM 流量、有效槽位占比和寄存器压力产生什么影响？</summary>

可以从三个维度量化权衡：

1. **大矩阵下的输入读复用翻倍**：当 $N_0, N_1 \gg B$ 时，单块输入与输出元素比从 $\frac{1}{32} + \frac{1}{32} = \frac{1}{16}$ 降至 $\frac{1}{64} + \frac{1}{64} = \frac{1}{32}$，即使 L2 未命中，输入向量重复读取次数也减少一半；但因为总流量由不可避免的 $4 N_0 N_1$ 输出写回主导，总 HBM 流量改善幅度有限。
2. **本题小尺寸（100 × 90）下的尾部浪费上升**：网格变为 $G_0 = \lceil 100/64 \rceil = 2,\; G_1 = \lceil 90/64 \rceil = 2$，总发射槽位升至 $4 \times 64^2 = 16{,}384$，有效槽位占比从 $9000 / 12288 = 73.2\%$ 降至 $9000 / 16384 = 54.9\%$，且整个网格仅 4 个 Program 实例，在拥有上百个 SM 的 GPU 上反而会严重欠饱和（Wave Quantization / 低占有率）。
3. **寄存器占用暴涨 $4\times$**：单个 $64 \times 64$ FP32 块需要 $4096 \times 4\text{ B} = 16\text{ KiB}$ 寄存器，在 `num_warps = 4`（128 线程）下每线程仅 `z` 块就占 32 个寄存器；若叠加地址与中间变量，更容易压缩 SM 并发常驻块数（Occupancy）。因此生产环境通常配合 `@triton.autotune` 根据实际 $(N_0, N_1)$ 尺寸搜索最优 $(B_0, B_1, \text{num\_warps})$。

</details>

<details><summary>Q4：如果真实工程中的输出矩阵 z 不是连续内存（例如经过切片或转置视图），还能直接写 off_z = off_y[:, None] * N0 + off_x[None, :] 吗？</summary>

**不能。** `off_y[:, None] * N0 + off_x[None, :]` 隐含了两个强假设：行步长 `stride_z0 == N0` 且列步长 `stride_z1 == 1`。一旦传入转置张量或带填充步幅（Padded Stride）的切片视图，硬编码 `N0` 就会算错物理地址。

通用生产级 Triton 内核的标准做法是在函数签名中显式接收宿主传入的步长参数 `stride_x, stride_y, stride_z0, stride_z1`（由 Python 端 `z.stride(0), z.stride(1)` 获取），并将偏移公式泛化为：

```python
off_z = off_y[:, None] * stride_z0 + off_x[None, :] * stride_z1
```

本题为聚焦分块与融合核心机制，由 `test()` 保证所有输入输出均为 C-contiguous 连续张量，因此可安全特化为 `stride_z0 = N0, stride_z1 = 1`。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 5 揭示了现代深度学习编译器（如 `torch.compile` / TorchInductor）最核心的性能杠杆：**在片上寄存器块内就地串联逐元素算子（外积乘 → ReLU），把 $O(N_0 N_1)$ 规模的中间张量彻底留在片上，从而将 HBM 访存流量压缩 $3\times$、算术强度提升 $3\times$**。同时务必坚守二维分块三件套：`off_y[:, None] * N0 + off_x[None, :]`、三者维度顺序一致、以及读写两端全覆盖的联合 `&` 掩码。

- **继续下一题**：[Triton Puzzle 6：Fused Outer Mul Backward](../triton-p06-fused-bwd/) —— 手写本算子的反向传播融合核，将链式法则与 ReLU 导数掩码合并在单个 2D 网格内；
- **温故二维分块底座**：[Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) —— 回顾 2D Program Grid 与双维联合掩码构造；
- **双轨对照学习**：[GPU Puzzle 5：Broadcast](../gpu-p05-broadcast/) 与 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) —— 对比 CUDA 线程级 2D 网格与广播索引模型。

</div>
