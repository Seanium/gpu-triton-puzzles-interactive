---
title: Triton Puzzle 11：Matrix Multiplication（3D 批处理分块矩阵乘法）
---

本节实现三维批处理分块矩阵乘法（Batched Tiled GEMM）核函数 `dot_kernel`：在三维 Program 网格 `(pid_0, pid_1, pid_2)` 上并行划分输出矩阵的行列分块与批次，沿公共内积维度 `MID` 以步长 `B_MID` 滑窗加载子矩阵，并调用块级矩阵乘原语 `tl.dot` 在片上寄存器中累加部分积。它是深度学习线性层、多头注意力投影与 [Triton Puzzle 12：Quantized MatMul](../triton-p12-quant-matmul/) 的统一计算骨架，也是 [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) 在 Triton 块级抽象上的直接对应。

## 题目规格、张量形态与原版数据流图

### 数学定义与分块提示

给定三维批处理单精度张量 $x \in \mathbb{R}^{N_2 \times N_0 \times \text{MID}}$ 与 $y \in \mathbb{R}^{N_2 \times \text{MID} \times N_1}$，求批处理矩阵乘积 $z \in \mathbb{R}^{N_2 \times N_0 \times N_1}$。上游 Notebook（Cell 43）给出的数学规范如下：

$$z_{i, j, k} = \sum_{l} x_{i, j, l} \times y_{i, l, k} \quad \text{for } i = 1 \ldots N_2,\; j = 1 \ldots N_0,\; k = 1 \ldots N_1$$

核函数使用三条独立的 Program ID 轴：

- **`pid_2`（批次轴，`B2` / `N2`）**：在总批次数 `N2` 中每次处理 `B2` 个批次；
- **`pid_0`（输出行轴，`B0` / `N0`）**：在 `x` 的行数 `N0` 中每次处理 `B0` 行；
- **`pid_1`（输出列轴，`B1` / `N1`）**：在 `y` 的列数 `N1` 中每次处理 `B1` 列；
- **内积收缩轴（`B_MID` / `MID`）**：不分配给 Grid 轴，而是在每个 Program 内部通过 `for` 循环分块累加，允许使用 `tl.dot` 计算子块矩阵乘。

上游题面给出的核心拆分提示（记公共内积维度长度为 $L = \text{MID}$）：

$$z_{i, j, k} = \sum_{l=1}^{L/2} x_{i, j, l} \times y_{i, l, k} + \sum_{l=L/2}^{L} x_{i, j, l} \times y_{i, l, k}$$

> 注：按离散求和的严格不重叠写法，若使用 1-based 下标则第二段起点为 $l = L/2 + 1$；在代码所用的 0-based 切片下，两段对应半开区间 $[0, L/2)$ 与 $[L/2, L)$。一般化到任意内积分块宽 $B_{\text{MID}}$ 时，即拆分为 $P = \lceil \text{MID} / B_{\text{MID}} \rceil$ 段互不相交的子区间求和。

### 张量布局与评测参数规格

| 规格项 | 参数值 / 形态 | Row-Major 连续步长 `(s_batch, s_row, s_col)` / 说明 |
| :--- | :--- | :--- |
| **输入张量 `x`** | `Float32[Tensor, "4 32 32"]` | 逻辑形状 `(N2, N0, MID)`，步长 `(N0 * MID, MID, 1) = (1024, 32, 1)`，值域 $[-0.5, 0.5)$ |
| **输入张量 `y`** | `Float32[Tensor, "4 32 32"]` | 逻辑形状 `(N2, MID, N1)`，步长 `(MID * N1, N1, 1) = (1024, 32, 1)`，值域 $[-0.5, 0.5)$ |
| **输出张量 `z`** | `Float32[Tensor, "4 32 32"]` | 逻辑形状 `(N2, N0, N1)`，步长 `(N0 * N1, N1, 1) = (1024, 32, 1)`，预分配全局显存缓冲区 |
| **尺寸参数 `nelem`** | `{"N0": 32, "N1": 32, "N2": 4, "MID": 32}` | `N0` 为行、`N1` 为列、`N2` 为批量、`MID` 为内积维 |
| **分块参数 `B`** | `{"B0": 16, "B1": 16, "B2": 1, "B_MID": 16}` | 全部作为 `tl.constexpr` 编译期常量传入，满足 `tl.dot` 的 16 对齐要求 |
| **实际启动网格 `grid`** | `(2, 2, 4)` | $(\lceil 32/16 \rceil, \lceil 32/16 \rceil, \lceil 4/1 \rceil)$，共发射 16 个并行 Program 实例 |
| **每 Program 内层循环** | $P = 2$ 轮 | `range(0, 32, 16)` 依次处理内积区间 $[0, 16)$ 与 $[16, 32)$ |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 同时由 `triton-viz` 追踪全部 `tl.load` / `tl.store` 指针零越界 |

![Triton Puzzle 11 (Matrix Multiplication) 分块矩阵乘法示意图：左侧浅蓝色矩阵 x 按行切为 1 和 2 两条行带、沿公共内积维向右划出实线与虚线分块；中间浅粉色矩阵 y 按列切为 1 和 2 两条列带、沿公共内积维向下划出实线与虚线分块，右侧与底部的虚线块略微超出矩阵边框以示意非整除尾部掩码；右侧浅绿色输出矩阵 z 被划分为 2×2 个实线输出块 (1,1)、(1,2)、(2,1)、(2,2)，每个输出块独立累加对应行带与列带的逐块乘积](/assets/images/triton/triton_puzzle_11_matrix_multiplication_c44_0.png)

<div class="intuition-box">
<div class="box-label">坐标轴约定切换警示：切勿沿用 Puzzle 3–6 的转置习惯</div>

在 [Triton Puzzle 4](../triton-p04-outer-add-block/) 至 [Triton Puzzle 6](../triton-p06-fused-bwd/) 中，`N0` 对应张量最右侧的列轴、`N1` 对应行轴。但从本题开始，轴映射发生了明确变化，必须以 `dot_spec` 和题面声明为准：

- **`N2` / `pid_2` → 第 0 维（Batch）**，决定当前操作的独立矩阵切片 $i \in [0, N_2)$；
- **`N0` / `pid_0` → 第 1 维（Row of `x` & `z`）**，决定输出块的行区间 $j \in [\text{pid}_0 B_0,\, (\text{pid}_0 + 1) B_0)$；
- **`N1` / `pid_1` → 第 2 维（Col of `y` & `z`）**，决定输出块的列区间 $k \in [\text{pid}_1 B_1,\, (\text{pid}_1 + 1) B_1)$；
- **`MID` → 内积公共维**，在 `x` 中处于第 2 维（连续步长 1），在 `y` 中处于第 1 维（行步长 `N1`）。

虽然默认测试用例中 `N0 = N1 = MID = 32` 是方阵、写反步长碰巧不易立即暴露数值差异，但一旦换成非方阵（如 `N0=64, MID=48, N1=32`），错误的步长公式会直接造成越界访问与结果错位。

</div>

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 45）中 Puzzle 11 的完整规格函数、起始模板与评测入口：

```python
def dot_spec(x: Float32[Tensor, "4 32 32"], y: Float32[Tensor, "4 32 32"]) -> Float32[Tensor, "4 32 32"]:
    return x @ y

@triton.jit
def dot_kernel(x_ptr, y_ptr, z_ptr, N0, N1, N2, MID, B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr, B_MID: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_2 = tl.program_id(2)
    # TODO: add implementation

test(dot_kernel, dot_spec, B={"B0": 16, "B1": 16, "B2": 1, "B_MID": 16}, nelem={"N0": 32, "N1": 32, "N2": 4, "MID": 32})
```

对照 Cell 3 中的通用评测函数 `test()`，本次调用的完整运行时链路如下：

1. **张量分配与指针传递**：`test()` 解析 `dot_spec` 的 `jaxtyping` 注解，生成三个形状均为 `(4, 32, 32)` 的连续 FP32 张量 `x`、`y`、`z`（初值均为 `torch.rand(4, 32, 32) - 0.5`），将首地址 `x_ptr, y_ptr, z_ptr` 与关键字参数 `B0=16, B1=16, B2=1, B_MID=16, N0=32, N1=32, N2=4, MID=32` 传入 `dot_kernel`。
2. **三维网格推导**：`test()` 固定按以下公式计算 Launch Grid：
   ```python
   grid = lambda meta: (triton.cdiv(nelem["N0"], meta["B0"]),
                        triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
                        triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)))
   ```
   代入本题参数得 `grid = (2, 2, 4)`：
   - 沿批次轴共有 4 层（`pid_2 ∈ {0, 1, 2, 3}`），彼此数据完全隔离；
   - 每个批次平面内的 $32 \times 32$ 输出矩阵被 4 个 Program 划分为 $2 \times 2$ 个互不重叠的 $16 \times 16$ 子块，对应 `(pid_0, pid_1) ∈ {(0,0), (0,1), (1,0), (1,1)}`；
   - 由于写回区域严格互斥，整个核函数**无需任何全局原子操作或跨 Program 同步**。
3. **追踪与误差校验**：`triton_viz.trace("tracer")` 记录全部 Load/Store 内存访问并校验越界情况，随后将 `z` 与 PyTorch 原生批处理矩阵乘 `x @ y` 按 `rtol=1e-3, atol=1e-3` 比对。

## 数学推导、3D 指针寻址与硬件访存分析

### 1. 分块矩阵乘法的完整代数推导

<div class="formula-card">
<div class="box-label">数学推导：从标量内积到分块矩阵乘累加（Tiled GEMM）与尾部零填充不变性</div>

**步骤 1：0-based 下标分解**

固定批次下标 $i \in \{0, \dots, N_2 - 1\}$。将输出行 $j \in [0, N_0)$、输出列 $k \in [0, N_1)$ 与内积维 $l \in [0, \text{MID})$ 按块大小 $(B_0, B_1, B_{\text{MID}})$ 做带余分解：

$$j = p B_0 + r \quad (0 \le r < B_0), \qquad k = q B_1 + s \quad (0 \le s < B_1), \qquad l = t B_{\text{MID}} + c \quad (0 \le c < B_{\text{MID}})$$

其中块坐标满足 $p = \text{pid}_0 \in [0, \lceil N_0 / B_0 \rceil)$、$q = \text{pid}_1 \in [0, \lceil N_1 / B_1 \rceil)$、$t \in \{0, 1, \dots, P - 1\}$ 且 $P = \lceil \text{MID} / B_{\text{MID}} \rceil$。

**步骤 2：将单重长和拆分为外层块循环与内层块乘**

将原定义式中的求和区间 $[0, \text{MID})$ 划分为 $P$ 个长度为 $B_{\text{MID}}$ 的连续块。对任意越界内积下标 $l \ge \text{MID}$，通过 `tl.load(..., mask=..., other=0.0)` 令扩展张量满足：

$$\tilde{x}_{i, j, l} = \begin{cases} x_{i, j, l}, & j < N_0 \text{ 且 } l < \text{MID} \\ 0, & \text{其他} \end{cases}, \qquad \tilde{y}_{i, l, k} = \begin{cases} y_{i, l, k}, & l < \text{MID} \text{ 且 } k < N_1 \\ 0, & \text{其他} \end{cases}$$

由于所有越界项乘积满足 $\tilde{x}_{i, j, l} \cdot \tilde{y}_{i, l, k} = 0 \cdot 0 = 0$，求和上限可以无损扩展至 $P B_{\text{MID}} - 1$，并按块索引 $t$ 与块内索引 $c$ 拆为二重和：

$$\begin{aligned}
z_{i, \, p B_0 + r, \, q B_1 + s}
&= \sum_{l=0}^{\text{MID}-1} x_{i, \, p B_0 + r, \, l} \, y_{i, \, l, \, q B_1 + s} \\
&= \sum_{l=0}^{P B_{\text{MID}} - 1} \tilde{x}_{i, \, p B_0 + r, \, l} \, \tilde{y}_{i, \, l, \, q B_1 + s} \\
&= \sum_{t=0}^{P - 1} \left( \sum_{c=0}^{B_{\text{MID}} - 1} \tilde{x}_{i, \, p B_0 + r, \, t B_{\text{MID}} + c} \; \tilde{y}_{i, \, t B_{\text{MID}} + c, \, q B_1 + s} \right)
\end{aligned}$$

**步骤 3：重写为片上子矩阵乘累加**

记第 $t$ 轮加载到片上的子矩阵块为：

$$X^{(i)}_{p, t} \in \mathbb{R}^{B_0 \times B_{\text{MID}}}, \quad \left(X^{(i)}_{p, t}\right)_{r, c} = \tilde{x}_{i, \, p B_0 + r, \, t B_{\text{MID}} + c}$$

$$Y^{(i)}_{t, q} \in \mathbb{R}^{B_{\text{MID}} \times B_1}, \quad \left(Y^{(i)}_{t, q}\right)_{c, s} = \tilde{y}_{i, \, t B_{\text{MID}} + c, \, q B_1 + s}$$

括号内的求和恰好是子矩阵乘法 $\left(X^{(i)}_{p, t} Y^{(i)}_{t, q}\right)_{r, s}$。于是整块输出子矩阵 $Z^{(i)}_{p, q} \in \mathbb{R}^{B_0 \times B_1}$ 满足块级累加递推：

$$Z^{(i)}_{p, q} = \sum_{t=0}^{P - 1} \underbrace{X^{(i)}_{p, t} \, Y^{(i)}_{t, q}}_{\texttt{tl.dot(x, y)}}$$

若初始化片上累加器 $A^{(0)} = \mathbf{0}_{B_0 \times B_1}$，循环执行 $A^{(t+1)} = A^{(t)} + \texttt{tl.dot}(X^{(i)}_{p, t}, Y^{(i)}_{t, q})$，则在 $P$ 轮迭代后精确得到 $A^{(P)} = Z^{(i)}_{p, q}$。

</div>

### 2. 三维连续内存布局与二维广播指针公式

PyTorch 默认采用 C 连续（Row-Major）内存布局：最右侧维度步长为 1，向左逐维累乘右侧各维长度。对任意形状为 $(D_0, D_1, D_2)$ 的张量，元素 `(a, b, c)` 的一维线性偏移为：

$$\text{offset}(a, b, c) = a \cdot (D_1 D_2) + b \cdot D_2 + c$$

将 `x`、`y`、`z` 的各自维度代入，并固定批次标量 `batch_id = pid_2 * B2 + b`，对当前分块索引向量：

- `row_offs = pid_0 * B0 + tl.arange(0, B0)`，形状 `(B0,)`
- `col_offs = pid_1 * B1 + tl.arange(0, B1)`，形状 `(B1,)`
- `mid_offs = k + tl.arange(0, B_MID)`，形状 `(B_MID,)`

利用 NumPy/Triton 广播规则构造二维指针偏移矩阵与布尔掩码矩阵：

| 目标张量 | 逻辑形状 `(D0, D1, D2)` | 二维子块偏移公式 `offs` | 子块形状 | 越界保护掩码 `mask` |
| :--- | :--- | :--- | :--- | :--- |
| **`x` 子块** | `(N2, N0, MID)` | `batch_id * (N0 * MID) + row_offs[:, None] * MID + mid_offs[None, :]` | `(B0, B_MID)` | `(batch_id < N2) & (row_offs[:, None] < N0) & (mid_offs[None, :] < MID)` |
| **`y` 子块** | `(N2, MID, N1)` | `batch_id * (MID * N1) + mid_offs[:, None] * N1 + col_offs[None, :]` | `(B_MID, B1)` | `(batch_id < N2) & (mid_offs[:, None] < MID) & (col_offs[None, :] < N1)` |
| **`z` 子块** | `(N2, N0, N1)` | `batch_id * (N0 * N1) + row_offs[:, None] * N1 + col_offs[None, :]` | `(B0, B1)` | `(batch_id < N2) & (row_offs[:, None] < N0) & (col_offs[None, :] < N1)` |

观察内存连续性（Coalescing）：

- `x` 子块沿第 1 轴（`mid_offs[None, :]`）步长为 1，同一行连续的 `B_MID` 个元素在 HBM 中紧邻排布，天然满足 GPU 合并访存；
- `y` 子块沿第 1 轴（`col_offs[None, :]`）步长为 1，同一行连续的 `B1` 个元素在 HBM 中紧邻排布，同样满足合并访存；
- `z` 子块写回时沿第 1 轴（`col_offs[None, :]`）步长为 1，一次性写出连续行段。

### 3. HBM 访存复杂度与 Roofline 算术强度推导

为什么矩阵乘法必须按二维输出块 $(B_0, B_1)$ 分块，而不能逐元素或仅按一维分块？直接从访存字节数与浮点运算量推导即可看清物理本质。

<div class="formula-card">
<div class="box-label">Roofline 推导：分块如何把 GEMM 从 Memory-Bound 推向 Compute-Bound</div>

考虑批次大小为 $B = N_2$、矩阵维度为 $(M, K) \times (K, N)$（即 $M=N_0, K=\text{MID}, N=N_1$）的 FP32（4 字节/元素）批处理矩阵乘法：

**1. 总浮点运算量（FLOPs）**

每个输出元素需执行 $K$ 次乘加（FMA，计 $2$ FLOPs），全部 $B M N$ 个输出元素总计算量为：

$$\text{FLOPs} = 2 B M N K$$

**2. 朴素实现（无块复用）的 HBM 读取量与算术强度**

若每个输出位置独立从 HBM 读取一整行 $x$（$K$ 个数）与一整列 $y$（$K$ 个数），总读取元素数为 $R_{\text{naive}} = 2 B M N K$，对应 HBM 读取字节数 $8 B M N K$ B。忽略写回开销时，算术强度为常数：

$$\text{AI}_{\text{naive}} = \frac{2 B M N K}{8 B M N K} = 0.25 \text{ FLOP/B}$$

现代数据中心 GPU（如 A100/H100）的算术强度拐点（Ridge Point）通常在 $150\text{–}300\text{ FLOP/B}$ 以上，$0.25\text{ FLOP/B}$ 意味着 99% 以上的计算单元处于等待显存的空闲状态。

**3. 二维分块实现（块尺寸 $B_0 \times B_1 \times B_{\text{MID}}$）的 HBM 读取量与算术强度**

Grid 共启动 $B \cdot \frac{M}{B_0} \cdot \frac{N}{B_1}$ 个 Program（假设整除）；每个 Program 内循环 $\frac{K}{B_{\text{MID}}}$ 轮，每轮从 HBM 读取 $B_0 B_{\text{MID}}$ 个 `x` 元素与 $B_{\text{MID}} B_1$ 个 `y` 元素。因此全网格总读取元素数为：

$$\begin{aligned}
R_{\text{tiled}}
&= \left(B \cdot \frac{M}{B_0} \cdot \frac{N}{B_1}\right) \cdot \frac{K}{B_{\text{MID}}} \cdot \left(B_0 B_{\text{MID}} + B_{\text{MID}} B_1\right) \\
&= B M N K \left(\frac{1}{B_1} + \frac{1}{B_0}\right)
\end{aligned}$$

注意一个关键结论：**内积步长 $B_{\text{MID}}$ 在总读取量公式中精确约去**。决定 HBM 复用倍率的，是输出块的二维边长 $B_0$ 与 $B_1$：

- `x` 中每个元素在片上被复用 $B_1$ 次（与 $Y$ 块的 $B_1$ 列做内积）；
- `y` 中每个元素在片上被复用 $B_0$ 次（与 $X$ 块的 $B_0$ 行做内积）。

FP32 读取字节数为 $4 R_{\text{tiled}}$，算术强度（不含低阶 $4 B M N$ 写回项）提升为：

$$\text{AI}_{\text{tiled}} = \frac{2 B M N K}{4 B M N K \left(\frac{1}{B_0} + \frac{1}{B_1}\right)} = \frac{B_0 B_1}{2(B_0 + B_1)} \text{ FLOP/B}$$

当取方形输出块 $B_0 = B_1 = T$ 时，HBM 读取量严格缩减为朴素实现的 $\frac{1}{T}$，算术强度线性增长为：

$$\frac{R_{\text{naive}}}{R_{\text{tiled}}} = T, \qquad \text{AI}_{\text{tiled}} = \frac{T}{4} \text{ FLOP/B}$$

代入本题默认参数（$M = N = K = 32,\; B = 4,\; T = 16$）：

- 朴素读取：$4 \times 2 \times 32^3 = 262{,}144$ 个浮点数（$1024\text{ KiB}$）；
- 分块读取：$262{,}144 / 16 = 16{,}384$ 个浮点数（$64\text{ KiB}$），**全局访存直接下降 $16\times$**，算术强度从 $0.25$ 跃升至 $4.0\text{ FLOP/B}$。

</div>

### 交互探索：分块尺寸、片上 SRAM 占用与算术强度权衡

使用下方交互计算器定量验证分块矩阵乘的显存复用规律与资源约束：

<div data-widget="pz-tiled-matmul"></div>

建议按以下三组实验拖动滑块观察物理机制变化：

1. **固定矩阵尺寸 `N = 1024`，将 `TILE (TPB)` 从 `4` 依次拉到 `16`、`32`、`64`**：观察分块 HBM 读取量按 $1/T$ 从 $2.15\text{ GB}$ 骤降至 $0.13\text{ GB}$（缩减 $64\times$），算术强度线性爬升至 $16.0\text{ FLOP/B}$；同时注意每块 FP32 共享内存占用按 $8 T^2$ 呈**二次方增长**（`TILE = 64` 时达 $32.0\text{ KiB}$，若进一步翻倍至 `128` 将达 $128\text{ KiB}$，开始受限于单 SM 的片上 SRAM 容量与并行块驻留度 Occupancy）。
2. **固定 `TILE = 32`，将矩阵尺寸 `N` 从 `64` 拖动至 `4096`**：观察朴素与分块 HBM 读取量均按 $O(N^3)$ 暴增，但**分块算术强度恒定在 `8.0 FLOP/B`**——验证了分块 GEMM 的算术强度由片上分块边长 $T$ 决定，而非由输入矩阵总规模 $N$ 决定。
3. **对照真实 GPU 工程权衡**：为何生产级 Triton FP16/BF16 GEMM 常选 `B0 = 128, B1 = 128` 或 `128 × 256`（配合 2 字节输入与 32–64 的 `B_MID`）？因为在保持 SMEM 不溢出与寄存器不溢出的前提下，最大化 $\frac{B_0 B_1}{B_0 + B_1}$ 才能突破 Tensor Core 高达数百 FLOP/B 的计算屋脊。

### 4. 双轨对照：CUDA 线程级（GPU P14） vs Triton 块级（Triton P11）

在 [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) 中，我们手动编排了线程级分块矩阵乘；本题用几乎同等的行数实现了三维批处理版本，两者在抽象层级与编译器职责上形成鲜明对照：

| 架构维度 | CUDA 线程级（[GPU P14](../gpu-p14-matmul/)） | Triton 块级（本节 Triton P11） |
| :--- | :--- | :--- |
| **编程视角** | 单线程 `(i, j)` 仅计算一个输出标量 `acc` | 单个 Program 统一操作二维张量块 `(B0, B1)` |
| **共享内存管理** | 手动声明 `a_shared`, `b_shared` 并逐线程搬运 | 无需显式声明 SMEM；编译器自动将 `tl.load` 降级为 SMEM 暂存 + 软件流水线（`cp.async`） |
| **块内同步屏障** | 每轮循环必须手写**两次** `cuda.syncthreads()`（写后读同步 + 读后覆写同步），漏写即数据竞态 | 编译器按 SSA 数据依赖自动插入 `bar.sync`，用户代码中**不存在手动同步原语** |
| **硬件计算单元** | 标量循环 `for k in range(TPB): acc += a_s[li, k] * b_s[k, lj]` 映射到 CUDA Core FMA | `tl.dot(x, y)` 自动映射到 Tensor Core 矩阵指令（`mma.sync` / `wgmma`）并自动做 SMEM Swizzle 消除 Bank Conflict |
| **尾边界填充** | 手动 `if` 分支对越界槽位写入 `0.0`，且越界线程绝不能提前 `return` 以免死锁 | `tl.load(..., mask=..., other=0.0)` 声明式完成零填充，无线程分歧死锁风险 |
| **批处理扩展** | 需将网格升维至 3D `blockIdx.z` 并手动计算 3D 索引 | 原生 `tl.program_id(2)` 直接映射至批次轴 `N2` |

## 参考题解与逐行深度剖析

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考实现（清晰显式索引版，兼容任意 `B2 >= 1` 与 `triton-viz`）

```python
@triton.jit
def dot_kernel(x_ptr, y_ptr, z_ptr, N0, N1, N2, MID, B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr, B_MID: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_2 = tl.program_id(2)

    # 1. 计算当前 Program 负责的行坐标 (N0 维) 与列坐标 (N1 维)
    row_offs = pid_0 * B0 + tl.arange(0, B0)       # (B0,)
    col_offs = pid_1 * B1 + tl.arange(0, B1)       # (B1,)
    row_mask = row_offs < N0                       # (B0,)
    col_mask = col_offs < N1                       # (B1,)

    # 2. 遍历当前 Program 负责的批次块（本题 B2 = 1，编译期直接展开为 batch_id = pid_2）
    for b in range(0, B2):
        batch_id = pid_2 * B2 + b
        batch_mask = batch_id < N2

        # 3. 在片上寄存器初始化 FP32 累加器，形状 (B0, B1)
        acc = tl.zeros((B0, B1), dtype=tl.float32)

        # 4. 沿公共内积维度 MID 以步长 B_MID 分块滑窗
        for k in range(0, MID, B_MID):
            mid_offs = k + tl.arange(0, B_MID)     # (B_MID,)
            mid_mask = mid_offs < MID              # (B_MID,)

            # 读取 x[batch_id, row_offs, mid_offs]，形状 (B0, B_MID)
            x_offs = batch_id * (N0 * MID) + row_offs[:, None] * MID + mid_offs[None, :]
            x_mask = batch_mask & row_mask[:, None] & mid_mask[None, :]
            x = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)

            # 读取 y[batch_id, mid_offs, col_offs]，形状 (B_MID, B1)
            y_offs = batch_id * (MID * N1) + mid_offs[:, None] * N1 + col_offs[None, :]
            y_mask = batch_mask & mid_mask[:, None] & col_mask[None, :]
            y = tl.load(y_ptr + y_offs, mask=y_mask, other=0.0)

            # 分块矩阵乘累加：(B0, B_MID) @ (B_MID, B1) -> (B0, B1)
            acc += tl.dot(x, y)

        # 5. 循环外一次性将最终累加结果写回 z[batch_id, row_offs, col_offs]
        z_offs = batch_id * (N0 * N1) + row_offs[:, None] * N1 + col_offs[None, :]
        z_mask = batch_mask & row_mask[:, None] & col_mask[None, :]
        tl.store(z_ptr + z_offs, acc, mask=z_mask)
```

> **为什么用外层 `for b in range(0, B2)` 而非把 `x, y` 做成 3D `(B2, B0, B_MID)` 直接传给 `tl.dot`？**
> 一方面，本题 `B2 = 1` 是编译期常量，`for b in range(0, 1)` 在编译阶段会被完全展开为零开销单次执行；另一方面，标准 Triton `tl.dot` 在绝大多数版本与硬件后端上要求输入严格为 **2D 张量** `(M, K)` 与 `(K, N)`，且要求 $M, N, K \ge 16$。采用 2D `tl.dot` 配合编译期批次展开，既能通过 `triton-viz` 解释器，也能在所有真实 GPU 架构上稳定编译为 Tensor Core 指令，同时兼容任意 `B2 >= 1`。

### 生产级优化变体：指针增量推进与累加器融合

在高频执行的真实 GEMM 核函数中，可在内层循环外先算好首块指针张量 `x_ptrs`、`y_ptrs`，每轮循环只做一次标量指针增量（将 2D 整数乘法移出内循环），并直接传入 `acc` 给 `tl.dot` 触发融合乘加指令：

```python
        # 循环前预计算首个 k = 0 分块的二维指针矩阵
        k_init = tl.arange(0, B_MID)
        x_ptrs = x_ptr + batch_id * (N0 * MID) + row_offs[:, None] * MID + k_init[None, :]
        y_ptrs = y_ptr + batch_id * (MID * N1) + k_init[:, None] * N1 + col_offs[None, :]

        acc = tl.zeros((B0, B1), dtype=tl.float32)
        for k in range(0, MID, B_MID):
            mid_mask = (k + k_init) < MID
            x = tl.load(x_ptrs, mask=batch_mask & row_mask[:, None] & mid_mask[None, :], other=0.0)
            y = tl.load(y_ptrs, mask=batch_mask & mid_mask[:, None] & col_mask[None, :], other=0.0)
            # Triton 3.x 可显式指定 input_precision="ieee" 关闭 TF32 截断以获得严格 FP32 精度
            acc = tl.dot(x, y, acc)
            # 沿 MID 维度推进指针：x 的 MID 步长为 1，y 的 MID 步长为 N1
            x_ptrs += B_MID
            y_ptrs += B_MID * N1
```

> 注：若张量总元素数超过 $2^{31}-1$（例如超大批量大模型权重与激活），计算 `batch_id * (N0 * MID)` 前应将 `batch_id` 转为 `tl.int64`（`batch_id.to(tl.int64)`），防止 32 位有符号整数指针偏移溢出。

### 逐行张量形态、Triton IR 静态类型与硬件执行剖析

以默认测试 `N0 = 32, N1 = 32, N2 = 4, MID = 32`、`B0 = 16, B1 = 16, B2 = 1, B_MID = 16`、`grid = (2, 2, 4)` 为例，追踪每个 Program 内部的关键语句：

| 语句 | 运行时形状 | Triton IR 静态类型 | 硬件 / 解释器底层行为 |
| :--- | :--- | :--- | :--- |
| `row_offs = pid_0 * B0 + tl.arange(0, B0)` | `(16,)` | `tensor<16xi32>` | 生成本块负责的 16 个全局行号（`0..15` 或 `16..31`） |
| `col_offs = pid_1 * B1 + tl.arange(0, B1)` | `(16,)` | `tensor<16xi32>` | 生成本块负责的 16 个全局列号（`0..15` 或 `16..31`） |
| `acc = tl.zeros((B0, B1), dtype=tl.float32)` | `(16, 16)` | `tensor<16x16xf32>` | 在片上寄存器文件分配 256 个 FP32 累加槽位，零 HBM 访存 |
| `mid_offs = k + tl.arange(0, B_MID)` | `(16,)` | `tensor<16xi32>` | 第 0 轮为 `[0..15]`，第 1 轮为 `[16..31]` |
| `x_offs = batch_id * (N0 * MID) + ...` | `(16, 16)` | `tensor<16x16xi32>` | 广播构造 `x` 的 $16 \times 16$ 指针偏移矩阵，行内连续（步长 1） |
| `x = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)` | `(16, 16)` | `tensor<16x16xf32>` | 加载 $16 \times 16 \times 4 = 1024\text{ B}$ 至片上 SMEM/寄存器，越界填 `0.0` |
| `y = tl.load(y_ptr + y_offs, mask=y_mask, other=0.0)` | `(16, 16)` | `tensor<16x16xf32>` | 加载 $16 \times 16 \times 4 = 1024\text{ B}$ 至片上 SMEM/寄存器，越界填 `0.0` |
| `acc += tl.dot(x, y)` | `(16, 16)` | `tensor<16x16xf32>` | 执行 $16 \times 16 \times 16$ 块矩阵乘（$8192$ FLOPs），结果原地累加至寄存器 `acc` |
| `tl.store(z_ptr + z_offs, acc, mask=z_mask)` | 无返回值 | `void` | 循环结束后执行 1 次合并写回（$1024\text{ B}$），屏蔽越界槽位 |

### 非对齐尺寸边界追踪（以 `N0 = 35, N1 = 35, MID = 35` 为例）

即使默认用例 `32` 恰好能被 `16` 整除，上述参考题解对任意非对齐尺寸同样严密无误。以 `N0 = N1 = MID = 35`（`grid = (3, 3, 4)`，`P = 3` 轮内循环）的右下尾块 `pid_0 = 2, pid_1 = 2` 在最后一轮 `k = 32` 为例：

1. **坐标与掩码**：`row_offs = [32..47]`、`col_offs = [32..47]`、`mid_offs = [32..47]`，三者均仅有前 3 个下标（`32, 33, 34`）满足 `< 35`，后 13 个下标掩码为 `False`。
2. **加载零填充**：`x` 与 `y` 仅从 HBM 读取左上角 $3 \times 3$ 有效元素，其余 $256 - 9 = 247$ 个槽位全部由 `other=0.0` 安全填零，不发射任何越界访存。
3. **块乘零污染**：执行 `tl.dot(x, y)` 时，左上角 $3 \times 3$ 有效输出的每个点积为 $\sum_{c=0}^{2} x_{r,c} y_{c,s} + \sum_{c=3}^{15} 0 \cdot 0$，与真实截断和完全一致。
4. **写回裁剪**：`tl.store(..., mask=z_mask)` 仅将左上角 $3 \times 3$ 有效元素写入 `z[batch_id, 32:35, 32:35]`，后 13 行与后 13 列被严格丢弃。

</details>

## 常见错误与工程陷阱

在编写三维分块矩阵乘核函数时，以下 7 类错误最为高频：

| 陷阱类别 | 典型错误写法 | 底层根因与故障现象 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **轴映射与步长混淆（Stride 错位）** | 沿用 Puzzle 3–6 习惯将 `pid_0` 当作列、`pid_1` 当作行，或把 `x` 的行步长误写成 `N0`、`y` 的批次步长误写成 `N0 * N1` | 三个张量的跨维步长各不相同：`x` 为 `(N0*MID, MID, 1)`，`y` 为 `(MID*N1, N1, 1)`，`z` 为 `(N0*N1, N1, 1)`；方阵用例下可能掩盖部分 bug，一旦非方阵即立刻越界或数值错乱 | 写指针公式前先显式列出逻辑形状 `x:(N2,N0,MID)`、`y:(N2,MID,N1)`、`z:(N2,N0,N1)`，逐项核对左侧乘积步长 |
| **缺失 `other=0.0`（尾块内积污染）** | 写 `tl.load(x_ptr + x_offs, mask=x_mask)` 但省略 `other=0.0` | 未指定 `other` 时，被掩码屏蔽的槽位内容是**未定义寄存器垃圾值**（甚至可能是 `NaN`）；当 `MID` 非 `B_MID` 整数倍时，这些脏值会直接参与 `tl.dot` 的乘累加，彻底污染有效输出 | `x` 与 `y` 的 `tl.load` 必须显式传入 `other=0.0`，确保加法零元与乘法零元成立 |
| **漏写 `pid_2` 批次偏移（写-写竞态）** | 忘记给 `x_offs, y_offs, z_offs` 加上 `batch_id * stride_batch` | `grid = (2, 2, 4)` 启动了 4 层批次 Program；漏加批次偏移会导致 4 个批次同时读写第 0 个样本的显存，触发**写-写数据竞态**，且第 1–3 个样本全为未修改初值 | 三个张量均必须加上各自的批次基址偏移，并绑定 `batch_id < N2` 掩码 |
| **累加器 `acc` 初始化放进 `k` 循环内** | 在 `for k in range(0, MID, B_MID):` 内部写 `acc = tl.zeros(...)` | 每轮滑窗开始都将此前所有内积分块的累加和清零，最终 `z` 只保留了最后一个 `MID` 分块的部分积 | `acc = tl.zeros((B0, B1), dtype=tl.float32)` 必须在 `k` 循环外部初始化，循环内只执行 `acc += tl.dot(x, y)` |
| **违背 `tl.dot` 维度或 3D 限制** | 将 `(B2, B0, B_MID)` 三维张量直接送入 `tl.dot`，或设置 `B0 = 8` / `B_MID = 8` | 真机 GPU 上的 `tl.dot` 面向 Tensor Core 矩阵指令，要求输入为 2D 且维度至少为 16（`M, N, K >= 16`），不满足条件会触发编译错误 | 保持 `tl.dot` 输入为 2D `(B0, B_MID)` 与 `(B_MID, B1)` 且三者均为 $\ge 16$ 的 2 的幂；批次维通过 `pid_2` 与外层 `range(0, B2)` 展开 |
| **误用 `tl.store` 写入循环内部** | 在 `for k in range(...)` 内反复执行 `tl.store(z_ptr + z_offs, acc)` | 每轮内积迭代都将未完成的中间和写回 HBM，既浪费 $P\times$ 写带宽，又违背片上寄存器累加的分块初衷 | 整个 `k` 循环内零 HBM 写入，循环彻底结束后仅执行 **1 次** `tl.store` |
| **忽视 TF32 精度截断（真机大矩阵误差）** | 在 Ampere+ GPU 上对大 `MID` 的 FP32 矩阵直接用默认 `tl.dot(x, y)` 并要求 `atol=1e-5` | Triton 在 SM80+ 上默认对 FP32 `tl.dot` 启用 **TF32**（仅 10 位尾数），虽然吞吐翻倍，但单次乘法舍入误差约 $10^{-3}$，大 `MID` 下可能超过严格容差 | 若需要严格 IEEE 754 FP32 精度，传入 `tl.dot(x, y, acc, input_precision="ieee")`（旧版为 `allow_tf32=False`）；在 `triton-viz` 解释器中默认按 FP32 计算 |

## 工程自测题

完成实现后，尝试独立推演以下 4 道硬件与编译原理问题，再展开核对解析：

<details><summary>Q1：在总 HBM 读取量公式 R_tiled = B·M·N·K·(1/B0 + 1/B1) 中，内积块长 B_MID 被完全约去了。既然它不改变总 HBM 读取量，为什么生产级 GEMM 依然需要仔细调优 B_MID（通常取 32 或 64）？</summary>

虽然 $B_{\text{MID}}$ 不改变理论上从 HBM 读取的总字节数，但它直接决定了以下四项底层硬件执行效率：

1. **访存合并宽度与指令发射开销**：`x` 的内层连续维度是 `MID`。若 $B_{\text{MID}}$ 过小（如 16 个 FP16 仅 32 B），单行加载甚至填不满一条 128 B Cache Line，且内层循环迭代次数 $K / B_{\text{MID}}$ 增多，循环控制与指针递增开销成比例放大。
2. **Tensor Core 指令粒度**：NVIDIA Tensor Core 的 `mma.sync` / `wgmma` 指令对 $K$ 维有硬件最小块长（如 FP16 下 $K=16$，INT8 下 $K=32$），增大 $B_{\text{MID}}$ 可在单轮内展开多条背靠背的矩阵乘指令以隐藏指令发射延迟。
3. **片上 SRAM 占用与软件流水线深度（`num_stages`）**：单级加载占用 SMEM 为 $s_{\text{dtype}} \cdot (B_0 + B_1) B_{\text{MID}}$ 字节；开启 $S$ 级异步多缓冲流水线（`num_stages=3` 或 `4`）时，总 SMEM 占用为 $S \cdot s_{\text{dtype}} \cdot (B_0 + B_1) B_{\text{MID}}$。若 $B_{\text{MID}}$ 过大，会挤占 SMEM 导致不得不降低 `num_stages` 或降低单 SM 并发 Block 数（Occupancy），反而不利于隐藏 HBM 访问延迟。
4. **非对齐尾部计算浪费**：当实际 `MID` 较小时，过大的 $B_{\text{MID}}$ 会造成大量被 `mask` 填零的无效乘加。

因此 $B_{\text{MID}}$ 的本质是在**循环粒度 / 合并访存**与**SMEM 容量 / 多级流水线深度**之间的平衡旋钮。

</details>

<details><summary>Q2：在 GPU Puzzle 14 中，每轮分块循环必须插入两次 cuda.syncthreads() 才能防止数据竞态；为什么本题的 Triton 代码一行同步屏障都没写，却完全不会出现竞态？</summary>

这不是因为 Triton 省掉了硬件同步，而是因为**同步的生成职责从程序员转移给了 Triton 编译器**。

- 在 CUDA 线程级模型中，共享内存是跨线程共享的可变全局数组，编译器无法静态证明哪些线程会在何时覆写哪一块区域，因此必须由开发者显式放置第一次 `syncthreads()`（保证全体线程写完 SMEM 后再读）与第二次 `syncthreads()`（保证全体线程算完内积后再覆写下一轮 SMEM）。
- 在 Triton 的块级 SSA（Static Single Assignment）模型中，`x` 和 `y` 是不可变的块级值语义张量。当 Triton 编译器（TritonGPUToLLVM / TTGIR）将 `tl.load` 与 `tl.dot` 降级到目标 GPU 的 PTX 代码时，会自动完成三件事：
  1. 为 `x`、`y` 分配带 Swizzle 布局的 Shared Memory 多级环形缓冲区；
  2. 将 `tl.load` 转化为异步拷贝指令 `cp.async`（Hopper 上为 TMA）；
  3. 根据 SSA 的数据流依赖图，在消费者指令 `mma.sync` 之前和缓冲区复用之前**自动精确插入 `cp.async.wait_group` 与 `bar.sync`**。

此外，不同 Program 实例负责的输出块 `(pid_0, pid_1, pid_2)` 严格互不重叠，因此既无块内手工同步负担，也无块间写-写竞态。

</details>

<details><summary>Q3：本题默认测试尺寸 N0 = N1 = MID = 32 恰好是 B0 = B1 = B_MID = 16 的整数倍。如果省略 mask 和 other=0.0，在默认测试上能通过吗？若把输入改成 (4, 35, 40) @ (4, 40, 35)，会发生哪两种截然不同的错误？</summary>

在默认 `(4, 32, 32)` 测试上，由于 $32 \bmod 16 = 0$，所有偏移均严格落入合法边界，省略 `mask` 与 `other=0.0` 确实会“侥幸通过”默认测试。但只要尺寸改为非对齐的 `(4, 35, 40) @ (4, 40, 35)`，立刻会同时触发两类致命故障：

1. **显存越界访问（Out-of-Bounds Read/Write）**：在 `pid_0 = 2`（行 `32..47`）或 `k = 32`（内积维 `32..47`）时，指针偏移会越过行尾踏入下一行、下一个批次甚至未分配的非法显存页；`triton-viz` 直接报 `Invalid Access`，真机 GPU 上轻则静默读取错位数据、重则触发 `Illegal Memory Access` 崩溃并踩坏相邻张量。
2. **即便加了 `mask` 但漏写 `other=0.0` 仍会引发数值静默错算**：在 `k = 32` 这一轮，`mid_offs = [40..47]` 的 8 个槽位被 `mask=False` 跳过 HBM 读取，其片上寄存器保留着未定义的旧值（或上一轮残留值、甚至 `NaN`）。随后 `tl.dot(x, y)` 依然会对全部 16 列执行乘累加，将 8 个未知垃圾乘积叠加进有效输出，导致 `torch.allclose` 彻底失败且极难排查。

</details>

<details><summary>Q4：在大型 GEMM（例如 4096 × 4096）中，所有输出块之间虽然没有数据依赖，为什么生产级 Triton 矩阵乘教程不直接用二维网格 (pid_0, pid_1)，而要引入 “Group-M L2 Cache Swizzling（块调度重排）”？</summary>

虽然分块已经将每个 Program 内部的片上数据复用提升了 $T\times$，但**不同 Program 之间依然通过 GPU 的共享 L2 Cache 复用同一行带 `x` 与同一列带 `y`**。

- **朴素行主序发射**：若按 `(pid_0, pid_1)` 逐行发射全部输出块，同一时刻并发驻留在多个 SM 上的 Program 会覆盖第 0 行带 `x` 和**整整一整排所有的列带 `y`**。以 $4096 \times 4096$、`B0 = B1 = 128` 为例，一整行有 32 个块，它们只共享 1 条 `x` 行带，却需要同时拉取全部 32 条 `y` 列带——很容易冲爆 L2 Cache，等切换到下一行带时，先前加载的 `y` 已被逐出 L2，不得不重新从 HBM 读取。
- **Group-M Swizzling（按 `GROUP_SIZE_M` 个行带为一组沿列方向推进）**：将 1D 线性 `pid` 重映射为高宽更均衡的近正方形超块（例如每次并发执行 `GROUP_SIZE_M = 8` 行 × 若干列的输出块）。同样并发 $8 \times 8 = 64$ 个 Program，所需读取的 `x` 行带与 `y` 列带从朴素的 $1 + 64 = 65$ 条骤降至 $8 + 8 = 16$ 条，**L2 Cache 命中率与跨 SM 有效复用率提升数倍**，在 HBM 带宽受限的形状上可带来 10%–30% 的真实加速。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 11 建立了现代 GPU 高性能线性代数的核心范式：**用三维 Program 网格 `(pid_0, pid_1, pid_2)` 划分互不重叠的输出子块与批次，沿公共内积维 `MID` 以步长 `B_MID` 滑窗加载带零填充掩码的二维块，并在片上寄存器中借助 `tl.dot` 累加部分积，将全局显存读取量缩减 $\frac{B_0 B_1}{B_0 + B_1} \cdot 2\times$（方形块为 $T\times$），同时将 SMEM 分配、双屏障同步与 Tensor Core 布局映射全部交由 Triton 编译器自动完成**。

- **回看前置滑窗**：[Triton Puzzle 10：Two Dimensional Convolution](../triton-p10-conv2d/) —— 对比 2D 空间卷积滑窗与矩阵乘内积滑窗在指针偏移与零填充上的一致性；
- **进阶收官挑战**：[Triton Puzzle 12：Quantized MatMul](../triton-p12-quant-matmul/) —— 在本节分块矩阵乘骨架之上叠加 INT4 位打包解包与分组反量化，落地大模型 W4A16 推理核心算子；
- **双轨架构对照**：[GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) —— 对照 CUDA 线程级手动共享内存 + 双 `syncthreads()` 与 Triton 块级 `tl.dot` 抽象的底层映射关系；
- **关联融合算子**：[Triton Puzzle 9：Simple FlashAttention](../triton-p09-flashattn/) —— 将本节的 `tl.dot` 分块矩阵乘嵌入 Online Softmax 单循环，即可从标量原型扩展为完整的工业级 FlashAttention-2。

</div>
