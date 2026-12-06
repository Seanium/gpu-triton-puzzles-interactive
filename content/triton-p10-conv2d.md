---
title: Triton Puzzle 10：Two Dimensional Convolution（2D 卷积）
---

本节实现批处理二维卷积核函数 `conv2d_kernel`：给定形状为 `(4, 8, 8)` 的单通道输入特征图 `x` 与 `(4, 4)` 卷积核 `k`，沿批次轴 `N0` 启动并行 Program，在片上寄存器常驻卷积核的同时，通过三维指针广播与多轴独立越界掩码（`other=0.0`）直接完成隐式零填充滑动窗口卷积，彻底省去参考实现中 `F.pad` 产生的显存重分配与数据搬运。

## 题目规格、张量布局与原始示意图

上游 Notebook（Cell 40）给出批处理 2D 卷积的题面规格：使用单条 Program ID 轴，块宽 `B0` 表示每个 Program 负责处理的批次数（总批次数为 `N0`）；单通道输入图像 `x` 空间尺寸为 `H × W`，卷积核 `k` 尺寸为 `KH × KW`：

$$z_{i, j, k} = \sum_{oj, ok} k_{oj,ok} \times x_{i,j + oj, k + ok} \quad \text{for } i = 1 \ldots N_0$$

> **记号消歧与术语说明**：上式沿用上游原题写法，字母 $k$ 同时承担了输出宽坐标（$z_{i,j,k}$）与卷积核张量（$k_{oj,ok}$）两重含义。下文采用 0-based 无歧义记号重写严格规范：批次 $b \in \{0, \dots, N_0 - 1\}$、输出空间坐标 $i \in \{0, \dots, H - 1\}, \; j \in \{0, \dots, W - 1\}$、核内偏移 $o_h \in \{0, \dots, K_H - 1\}, \; o_w \in \{0, \dots, K_W - 1\}$，且定义越界输入严格为零：
>
> $$z_{b, i, j} = \sum_{o_h = 0}^{K_H - 1} \sum_{o_w = 0}^{K_W - 1} K_{o_h, o_w} \cdot \tilde{x}_{b, \, i + o_h, \, j + o_w}, \qquad \tilde{x}_{b, r, c} = \begin{cases} x_{b, r, c}, & 0 \le r < H \text{ 且 } 0 \le c < W \\ 0, & \text{其他情形} \end{cases}$$
>
> 与 PyTorch `nn.Conv2d` 及 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/) 一致，深度学习框架中的“卷积”在数学上实为**二维互相关**（Cross-Correlation，不翻转卷积核 $K$）；且本题采用**左上角对齐的右下侧单边零填充**（输入下标 $i + o_h \ge 0, \; j + o_w \ge 0$ 永不为负，仅在右边界与底边界发生上界越界）。

张量形态、内存步长与评测配置汇总如下：

| 规格项 | 参数值 / 形态 | 行主序步长 / 说明 |
| :--- | :--- | :--- |
| **输入特征图 `x`** | `Float32[Tensor, "4 8 8"]` | 形状 `(N0, H, W)`，步长 `(H * W, W, 1) = (64, 8, 1)`，总计 $256$ 个 FP32（$1{,}024\text{ B}$） |
| **卷积核 `k`** | `Float32[Tensor, "4 4"]` | 形状 `(KH, KW)`，步长 `(KW, 1) = (4, 1)`，总计 $16$ 个 FP32（$64\text{ B}$），所有批次共享 |
| **输出特征图 `z`** | `Float32[Tensor, "4 8 8"]` | 与 `x` 同形同步长，预分配于全局显存（HBM） |
| **尺寸参数 `nelem`** | `{"N0": 4, "H": 8, "W": 8, "KH": 4, "KW": 4}` | `N0, H, W` 为运行期标量；`KH, KW` 声明为 `tl.constexpr`（均为 $2^2$） |
| **分块参数 `B`** | `{"B0": 1}` | 编译期常量 `B0: tl.constexpr = 1`（$2^0$），单 Program 处理 1 个样本批次 |
| **实际启动网格 `grid`** | `(4, 1, 1)` | $\text{cdiv}(N_0, B_0) = \lceil 4 / 1 \rceil = 4$；未传入 `N1, N2`，第 1、2 轴网格维均为 1 |
| **单 Program 窗口遍历** | $H \times W = 64$ 个位置 | 对每个输出像素 `(i, j)` 计算 `(KH, KW) = (4, 4)` 感受野加权和 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 经 `triton-viz` 追踪器校验全部 `tl.load` 与 `tl.store` 零非法越界访问 |

![Triton Puzzle 10 (Two Dimensional Convolution) 批处理 2D 卷积数据流示意图：左侧浅蓝色网格 x 为带后方批次叠层轮廓的二维输入特征图，正面上排布 4×4 个标有数字 1 的圆角分块（左列实线、右侧三列虚线）；中间浅粉色单块 k 标有数字 1，表示所有滑窗共享同一常驻卷积核；右侧浅绿色网格 z 为与 x 同结构的批处理二维输出特征图](/assets/images/triton/triton_puzzle_10_two_dimensional_convolutio_c41_0.png)

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 42）中 Puzzle 10 的完整起始代码与评测入口：

```python
def conv2d_spec(x: Float32[Tensor, "4 8 8"], k: Float32[Tensor, "4 4"]) -> Float32[Tensor, "4 8 8"]:
    z = torch.zeros(4, 8, 8)
    x = torch.nn.functional.pad(x, (0, 4, 0, 4, 0, 0), value=0.0)
    print(x.shape, k.shape)
    for i in range(8):
        for j in range(8):
            z[:, i, j] = (k[None, :, :] * x[:, i: i+4, j: j + 4]).sum(1).sum(1)
    return z


@triton.jit
def conv2d_kernel(x_ptr, k_ptr, z_ptr, N0, H, W, KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr):
    pid_0 = tl.program_id(0)
    # TODO: add implementation
    return

test(conv2d_kernel, conv2d_spec, B={"B0": 1}, nelem={"N0": 4, "H": 8, "W": 8, "KH": 4, "KW": 4})
```

<div class="intuition-box">
<div class="box-label">拆解 conv2d_spec 与核函数签名的三处关键约束</div>

1. **`F.pad(x, (0, 4, 0, 4, 0, 0), value=0.0)` 的维度顺序**：PyTorch `F.pad` 的填充元组按**从最后一维向前**成对排列——`(W_left, W_right, H_top, H_bottom, N_left, N_right) = (0, 4, 0, 4, 0, 0)`。填充后 `x` 形状从 `(4, 8, 8)` 膨胀为 `(4, 12, 12)`，仅在右侧和底侧各补 4 行/列 `0.0`。实际上输出坐标最大为 `(7, 7)`，窗口最远触及行 `7 + 3 = 10` 与列 `7 + 3 = 10`，补齐 `KH - 1 = 3` 与 `KW - 1 = 3` 即足够；`conv2d_spec` 补 4 行/列与隐式越界置零在数学上完全等价。
2. **为什么 `KH, KW, B0` 是 `tl.constexpr`，而 `H, W, N0` 不是**：Triton 要求 `tl.arange(start, end)` 的长度 `end - start` 必须是**编译期已知的 $2$ 的幂次常量**。由于 `H` 和 `W` 是运行期整数变量，核函数内**无法**直接调用 `tl.arange(0, H)` 或 `tl.arange(0, W)`；相反，`tl.arange(0, B0)`、`tl.arange(0, KH)` 与 `tl.arange(0, KW)` 均合法，直接决定了最自然的循环结构是**外层按运行时 `(H, W)` 遍历输出像素，内层用 `(B0, KH, KW)` 向量块一次性加载并归约整个感受野**。
3. **`test()` 网格推导**：`test()` 仅对 `nelem` 中的 `N0, N1, N2` 计算启动网格。本题 `nelem` 不含 `N1, N2`，因此发射一维网格 `grid = (triton.cdiv(4, 1), 1, 1) = (4, 1, 1)`，4 个 Program 实例（`pid_0 = 0, 1, 2, 3`）并发处理 4 个互不干扰的样本，彻底消除跨 Program 写-写竞态。

</div>

## 硬件执行模型、3D 指针映射与数学推导

### 1. 从 3D 行主序内存布局到广播指针算术

PyTorch 默认以 C-Order（行主序，最末维连续）将三维张量 `x`（形状 `(N0, H, W)`）与二维张量 `k`（形状 `(KH, KW)`）展平为一维线性显存数组。对于任意批号 $b$、空间行号 $r$、空间列号 $c$，其相对于首地址 `x_ptr` 的元素偏移量为：

$$\text{off}_x(b, r, c) = b \cdot (H \cdot W) + r \cdot W + c$$

卷积核与输出张量的线性偏移分别为：

$$\text{off}_k(o_h, o_w) = o_h \cdot K_W + o_w, \qquad \text{off}_z(b, i, j) = b \cdot (H \cdot W) + i \cdot W + j$$

在 Triton 的块级 SPMD 模型中，单个 Program 处理连续的 `B0` 个批次 `b_offs = pid_0 * B0 + tl.arange(0, B0)`（本题 `B0 = 1` 时为长度 1 的张量 `[pid_0]`）。当滑窗锚定在输出像素 `(i, j)` 时，感受野覆盖的输入行坐标向量与列坐标向量分别为：

$$\mathbf{r} = i + \text{arange}(0, K_H) \in \mathbb{Z}^{K_H}, \qquad \mathbf{c} = j + \text{arange}(0, K_W) \in \mathbb{Z}^{K_W}$$

利用 NumPy / Triton 的 `None` 升维广播（参见 [Triton Puzzle 3：Outer Vector Add](../triton-p03-outer-add/) 与 [Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/)），三个一维偏移向量经形状广播 `(B0, 1, 1) + (1, KH, 1) + (1, 1, KW)` 后，一次性生成完整的 `(B0, KH, KW)` 三维指针偏移张量：

```python
x_offs = (
    b_offs[:, None, None] * (H * W)   # (B0, 1,  1)  —— 批次基址步长 H * W
    + in_h[None, :, None] * W         # (1,  KH, 1)  —— 空间行步长 W
    + in_w[None, None, :]             # (1,  1,  KW) —— 空间列步长 1
)
```

同理，三维布尔掩码张量必须对三个维度**分别独立判定上界**后再取逻辑与（`&`）：

```python
x_mask = (
    (b_offs < N0)[:, None, None]      # 批次有效域：防止 B0 不能整除 N0 时越界
    & (in_h < H)[None, :, None]       # 行有效域：拦截底边界滑窗溢出
    & (in_w < W)[None, None, :]       # 列有效域：拦截右边界滑窗溢出
)
```

### 2. 数学推导：隐式零填充等价性、跨行卷绕证明与访存量化

<div class="formula-card">
<div class="box-label">数学推导：掩码隐式零填充等价性、静默卷绕反例与精确访存统计</div>

**1. 掩码加载 `other=0.0` 与显式 `F.pad` 的严格代数等价**

设特征图经右下侧零填充后的张量为 $x^{\text{pad}} \in \mathbb{R}^{N_0 \times (H + K_H) \times (W + K_W)}$，满足：

$$x^{\text{pad}}_{b, r, c} = \mathbb{I}[r < H] \cdot \mathbb{I}[c < W] \cdot x_{b, r, c} \qquad (\forall b \in [0, N_0), \; r \ge 0, \; c \ge 0)$$

其中 $\mathbb{I}[\cdot] \in \{0, 1\}$ 为示性函数。在 Triton 中，设三轴联合谓词为 $M_{b, o_h, o_w} = \mathbb{I}[b < N_0] \land \mathbb{I}[i + o_h < H] \land \mathbb{I}[j + o_w < W]$，则 `tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)` 返回的寄存器张量满足：

$$X^{\text{win}}_{b, o_h, o_w} = \begin{cases} x_{b, \, i + o_h, \, j + o_w}, & M_{b, o_h, o_w} = 1 \\ 0, & M_{b, o_h, o_w} = 0 \end{cases}$$

对任意有效批次 $b < N_0$，由于 $i \ge 0, o_h \ge 0 \implies i + o_h \ge 0$ 且 $j \ge 0, o_w \ge 0 \implies j + o_w \ge 0$，恒有 $X^{\text{win}}_{b, o_h, o_w} = x^{\text{pad}}_{b, \, i + o_h, \, j + o_w}$。因此逐元素相乘并沿 $(o_h, o_w)$ 归约求和：

$$\sum_{o_h = 0}^{K_H - 1} \sum_{o_w = 0}^{K_W - 1} K_{o_h, o_w} \cdot X^{\text{win}}_{b, o_h, o_w} = \sum_{o_h = 0}^{K_H - 1} \sum_{o_w = 0}^{K_W - 1} K_{o_h, o_w} \cdot x^{\text{pad}}_{b, \, i + o_h, \, j + o_w} = z_{b, i, j}$$

不仅在实数算术下精确等价，在物理存储上还彻底免除了 `conv2d_spec` 创建 `(4, 12, 12)` 填充张量所需的 $576 \times 4 = 2{,}304\text{ B}$ HBM 分配（原张量 `x` 仅 $1{,}024\text{ B}$，显存峰值膨胀了 $2.25\times$）。

**2. 为什么一维总偏移检查 `x_offs < N0 * H * W` 必然失效（跨行 / 跨批卷绕证明）**

考虑有效批次 $b = 2$、输出像素 $(i, j) = (0, 6)$、核偏移 $(o_h, o_w) = (0, 2)$（此处 $H = W = 8$）：

- 真实二维坐标为 $(r, c) = (0, 8)$，因为 $c = 8 \ge W$，该位置位于右边界之外，语义值必须为 $0$。
- 若仅检查展平后的一维总边界 $\text{off}_x < N_0 H W = 256$：
  $$\text{off}_x = 2 \times 64 + 0 \times 8 + 8 = 136 < 256$$
- 偏移 $136$ 实际上等于 $2 \times 64 + 1 \times 8 + 0$，即**同一批次下一行首像素 $x_{2, 1, 0}$ 的合法物理地址**！硬件与 `triton-viz` 均不会触发越界报错，却把下一行像素静默混入当前行卷积和。
- 同理，在底边界 $(i, j) = (7, 0)$ 处取 $o_h = 1, o_w = 0$，逻辑坐标 $(r, c) = (8, 0)$ 的一维偏移为 $2 \times 64 + 8 \times 8 + 0 = 192 < 256$，恰好卷绕到**下一批次首像素 $x_{3, 0, 0}$**。

因此，任何多维张量的滑窗访存都**必须**对每一条可能越界的逻辑维度独立施加掩码约束，绝不能坍缩为单一的展平上界比较。

**3. 精确有效访存槽位与隐式零填充比例推导**

在单个批次的 $H \times W$ 个滑窗位置上，固定行坐标 $i \in \{0, \dots, H - 1\}$，核内有效行偏移 $o_h \in \{0, \dots, K_H - 1\}$ 满足 $i + o_h < H$ 的个数为 $\min(K_H, H - i)$。当 $H \ge K_H$ 时，对其沿 $i = 0 \ldots H - 1$ 求和：

$$\begin{aligned}
S_H &= \sum_{i=0}^{H-1} \min(K_H, H - i) = \sum_{i=0}^{H - K_H} K_H + \sum_{r=1}^{K_H - 1} r \\
&= (H - K_H + 1) K_H + \frac{(K_H - 1) K_H}{2} = H \cdot K_H - \frac{K_H(K_H - 1)}{2}
\end{aligned}$$

同理列方向有效槽位和为 $S_W = W \cdot K_W - \frac{K_W(K_W - 1)}{2}$。由行、列边界条件的笛卡尔积独立性，单个样本在整个卷积过程中：

- **理论窗口槽位总数**：$N_{\text{total}} = H \cdot W \cdot K_H \cdot K_W$
- **实际触发显存读取的有效槽位数**：$N_{\text{valid}} = S_H \cdot S_W$
- **由掩码拦截并原地填零的槽位数**：$N_{\text{masked}} = N_{\text{total}} - N_{\text{valid}}$

代入本题参数 $H = W = 8, \; K_H = K_W = 4$：

$$S_H = S_W = 8 \times 4 - \frac{4 \times 3}{2} = 32 - 6 = 26$$

$$N_{\text{total}} = 8 \times 8 \times 4 \times 4 = 1{,}024, \qquad N_{\text{valid}} = 26 \times 26 = 676, \qquad N_{\text{masked}} = 1{,}024 - 676 = 348 \; (33.98\%)$$

单样本有效访存占比精确为 $676 / 1{,}024 = 66.02\%$；每个有效内部像素最多被 $K_H \times K_W = 16$ 个相邻滑窗重复读取。由于单张 `8 × 8` 特征图仅占 $256\text{ B}$（可完全容纳于 2 条 128 B 缓存行内），后续重复读在真实 GPU 上几乎 100% 命中 L1 Data Cache，而卷积核 `k`（$64\text{ B}$）仅在循环外加载 1 次后全程常驻寄存器，实现 $64\times$ 的片上权重复用。

</div>

### 3. 交互实验：2D 指针偏移、双维掩码与跨行卷绕边界观察

使用下方 2D 偏移与掩码模拟器，将 `有效行数 N0` 视为特征图高度 $H$、`有效列数 N1` 视为特征图宽度 $W$，并将 `2 × 4` 分块视为滑动至不同空间位置的 2D 感受野窗口，执行以下 3 组实验：

- **实验 1（定位四类 2D 边界滑窗态）**：设 `有效行数 N0 = 3`、`有效列数 N1 = 5`，依次将 `Program ID` 切换为 `(0, 0)` → `(0, 1)` → `(1, 0)` → `(1, 1)`。观察窗口依次经历**内部全有效**（`8/8 = 100%`）、**右边界列越界**（`2/8 = 25%`）、**底边界行越界**（`4/8 = 50%`）与**右下角双维越界**（`1/8 = 12.5%`）四种状态——与本题 `4 × 4` 卷积窗滑动到 `(0, 0)`、`(0, 6)`、`(6, 0)`、`(6, 6)` 时的隐式零填充掩码形态完全同构。
- **实验 2（实证跨行静默卷绕陷阱）**：保持 `N0 = 3, N1 = 5`，选中 `Program ID = (0, 1)`，观察第 1 行第 2 格 `(0, 5)` 已被列掩码拦截为 `MASK=0`。若未做列维独立校验，其展平偏移 `0 * 5 + 5 = 5` 恰好等于下一行首像素 `(1, 0)` 的地址 `ptr+5`（切回 `(0, 0)` 即可对照 `(1, 0)` 正是 `ptr+5`），造成无报错的跨行像素串扰。
- **实验 3（验证行步长由宽度决定）**：设 `Program ID = (0, 0)`、`N0 = 3`，将 `N1` 依次从 `4` 调至 `5`、`6`，紧盯 `(1, 0)` 处的地址依次从 `ptr+4` 跳变为 `ptr+5`、`ptr+6`——直接验证三维偏移 `b * (H * W) + in_h * W + in_w` 中行步长必须严格取特征图宽度 `W`，而非高度 `H` 或核宽 `KW`。

<div data-widget="pz-triton-mask"></div>

### 4. 双轨对照与工业界 2D 卷积架构演进

将本题与 CUDA 线程级的 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/)、Triton 输出平稳分块变体以及生产级 Implicit GEMM 卷积放在同一张架构坐标系下对比，能够清晰看清不同编程抽象层的性能权衡：

| 对比维度 | GPU Puzzle 11（CUDA 1D 卷积） | Triton Puzzle 10 方案一（空间循环 + 核窗口块） | Triton Puzzle 10 方案二（输出分块 + 核循环） | 生产级 Conv2d（Implicit GEMM + Tensor Core） |
| :--- | :--- | :--- | :--- | :--- |
| **并行粒度** | 1D 线程块按元素切分输出，单线程算 1 个输出 | 1D Program 按批次 `N0` 切分，内层遍历 `H × W` | 1D Program 按批次切分，每次处理 `TILE_H × TILE_W` 输出块 | 2D/3D Grid 切分 `(N·H·W, C_out)`，沿 `C_in·K_H·K_W` 规约 |
| **核权重与数据复用** | 线程协作将输入块 + Halo 光晕区手动搬入 Shared Memory | 卷积核 `k` 一次加载常驻寄存器；`x` 依赖硬件 L1/L2 Cache | 输出累加器 `acc` 常驻寄存器；`x` 按连续行合并加载 | 在线虚拟 `im2col` 将卷积映射为矩阵乘 `tl.dot`（Tensor Core） |
| **越界零填充机制** | 线程级 `if` 守卫分支 + 手动向共享内存尾区写 `0` | 三轴布尔掩码 `&` + `tl.load(..., other=0.0)` | 同左，同时输出写回附带 `(out_h < H) & (out_w < W)` 掩码 | 坐标整除取模反推 `(n, h, w)` 后由 `tl.load` 掩码拦截 |
| **同步屏障管理** | 必须显式插入 `cuda.syncthreads()` 隔绝读写竞态 | 编译器自动管理片上数据流与块内归约同步，零手写屏障 | 零手写屏障，且完全消除循环内跨通道 `tl.sum` 归约 | 编译器自动插入异步拷贝流水线（`cp.async` / TMA）屏障 |
| **对非 2 的幂核尺寸支持** | 任意 `KH` 均可直接循环 | 需将 `KH, KW` 补齐至 `next_power_of_2` 并额外掩码 | **原生支持**任意 `3 × 3`、`5 × 5`、`7 × 7` 核尺寸 | **原生支持**任意核尺寸、步幅（stride）与空洞（dilation） |
| **写回合并访存质量** | 相邻线程连续写相邻输出，天然合并 | 当 `B0 = 1` 时单次仅写 1 个 FP32，沿 `W` 轴未合并 | 单次合并写出连续 `TILE_H × TILE_W` 块，带宽利用率高 | 高度合并的二维输出块写回，算术强度达数百 FLOPs/Byte |

## 参考题解与逐行剖析

在展开完整代码前，建议先确认四个核心问题：（1）卷积核 `k` 应该放在二重循环外还是循环内加载；（2）`x_offs` 的三维广播维度与 `H * W`、`W`、`1` 三个步长如何一一对应；（3）`tl.sum` 连续沿哪两个轴归约才能得到形状为 `(B0,)` 的输出；（4）若把 `B0` 从 `1` 改为 `2` 或 `4`，你的代码是否无需修改即可直接通过测试。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 方案一：标准通用解（空间双循环 + `(B0, KH, KW)` 窗口广播，严格贴合签名）

该方案仅使用核函数签名给定的编译期常量 `KH, KW, B0`，不引入任何硬编码空间分块常量，同时兼容 `B0 = 1` 及任意 $2$ 的幂次批次块宽（例如 `B0 = 2, 4`）：

```python
@triton.jit
def conv2d_kernel(x_ptr, k_ptr, z_ptr, N0, H, W, KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr):
    pid_0 = tl.program_id(0)

    # 1. 构造当前 Program 负责的批次索引与边界掩码，形状均为 (B0,)
    b_offs = pid_0 * B0 + tl.arange(0, B0)
    b_mask = b_offs < N0

    # 2. 在循环外一次性加载 (KH, KW) 卷积核并常驻片上寄存器（仅 16 个 FP32）
    kh_offs = tl.arange(0, KH)
    kw_offs = tl.arange(0, KW)
    k_offs = kh_offs[:, None] * KW + kw_offs[None, :]
    k = tl.load(k_ptr + k_offs)  # 形状: (KH, KW)

    # 3. 沿输出特征图的高 H、宽 W 滑动 (KH, KW) 感受野窗口
    for i in range(0, H):
        for j in range(0, W):
            in_h = i + kh_offs  # 形状: (KH,)
            in_w = j + kw_offs  # 形状: (KW,)

            # 三维广播构造 (B0, KH, KW) 行主序线性偏移与三轴独立掩码
            x_offs = (
                b_offs[:, None, None] * (H * W)
                + in_h[None, :, None] * W
                + in_w[None, None, :]
            )
            x_mask = (
                b_mask[:, None, None]
                & (in_h[None, :, None] < H)
                & (in_w[None, None, :] < W)
            )

            # 越界位置原地填 0.0，实现零显存拷贝的隐式右下侧零填充
            x_win = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)
            # 卷积核广播至 (1, KH, KW) 逐元素相乘，再依次沿 KW(轴2)、KH(轴1) 归约 -> (B0,)
            val = tl.sum(tl.sum(x_win * k[None, :, :], axis=2), axis=1)

            # 写回输出像素 z[b, i, j]，形状 (B0,)
            z_offs = b_offs * (H * W) + i * W + j
            tl.store(z_ptr + z_offs, val, mask=b_mask)
```

### 方案二：硬件合并访存优化解（输出平稳分块 `4 × 4` + 卷积核循环）

当特征图尺寸增大到真实视觉场景（如 $H = W = 64$ 或 $224$），或者卷积核尺寸不是 $2$ 的幂（如经典 `3 × 3` 卷积）时，可以将内外循环对调：外层按固定 $2$ 的幂空间块 `TILE_H = 4, TILE_W = 4` 分片输出平面，内层遍历卷积核 `(oh, ow)` 并在片上寄存器累加。该写法完全消除内层 `tl.sum` 归约同步，且每次读写均沿 `W` 维连续合并：

```python
@triton.jit
def conv2d_kernel(x_ptr, k_ptr, z_ptr, N0, H, W, KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr):
    pid_0 = tl.program_id(0)
    b_offs = pid_0 * B0 + tl.arange(0, B0)
    b_mask = b_offs < N0

    # 以 4x4 空间输出块为单位分片遍历 (H, W)，累加器全程驻留寄存器
    for i0 in range(0, H, 4):
        for j0 in range(0, W, 4):
            out_h = i0 + tl.arange(0, 4)
            out_w = j0 + tl.arange(0, 4)
            acc = tl.zeros((B0, 4, 4), dtype=tl.float32)

            # 内层遍历卷积核元素，纯 FMA 乘加，无需跨通道归约且兼容 3x3 等非 2 的幂核尺寸
            for oh in range(0, KH):
                for ow in range(0, KW):
                    k_val = tl.load(k_ptr + oh * KW + ow)
                    in_h = out_h + oh
                    in_w = out_w + ow
                    x_offs = (
                        b_offs[:, None, None] * (H * W)
                        + in_h[None, :, None] * W
                        + in_w[None, None, :]
                    )
                    x_mask = (
                        b_mask[:, None, None]
                        & (in_h[None, :, None] < H)
                        & (in_w[None, None, :] < W)
                    )
                    x_tile = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)
                    acc += x_tile * k_val

            # 一次性合并写回 4x4 输出子块
            z_offs = (
                b_offs[:, None, None] * (H * W)
                + out_h[None, :, None] * W
                + out_w[None, None, :]
            )
            z_mask = (
                b_mask[:, None, None]
                & (out_h[None, :, None] < H)
                & (out_w[None, None, :] < W)
            )
            tl.store(z_ptr + z_offs, acc, mask=z_mask)
```

### 方案一逐行张量形态、Triton IR 静态类型与硬件执行剖析

以默认评测配置 `N0 = 4, H = 8, W = 8, KH = 4, KW = 4, B0 = 1, grid = (4, 1, 1)` 为例：

| 代码语句 | 张量形状 | Triton IR 静态类型 | 硬件 / 解释器底层行为 |
| :--- | :--- | :--- | :--- |
| `b_offs = pid_0 * B0 + tl.arange(0, B0)` | `(1,)` | `tensor<1xi32>` | 为当前 Program 生成专属批号 `[pid_0]`，4 个 Program 覆盖 `[0], [1], [2], [3]` |
| `k_offs = kh_offs[:, None] * KW + kw_offs[None, :]` | `(4, 4)` | `tensor<4x4xi32>` | 构造核线性索引矩阵 `[[0..3], [4..7], [8..11], [12..15]]` |
| `k = tl.load(k_ptr + k_offs)` | `(4, 4)` | `tensor<4x4xf32>` | 循环外仅发起 1 次 $64\text{ B}$ 读取，权重全程常驻寄存器 |
| `in_h = i + kh_offs` / `in_w = j + kw_offs` | `(4,)` | `tensor<4xi32>` | 生成当前滑窗覆盖的 4 个输入行坐标与 4 个输入列坐标 |
| `x_offs = b_offs[:, None, None] * (H * W) + ...` | `(1, 4, 4)` | `tensor<1x4x4xi32>` | 三维广播生成当前窗口 16 个元素的全局行主序线性偏移 |
| `x_mask = b_mask[:, None, None] & ...` | `(1, 4, 4)` | `tensor<1x4x4xi1>` | 生成三轴独立逻辑与谓词，同时阻断批次、底边与右边越界 |
| `x_win = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)` | `(1, 4, 4)` | `tensor<1x4x4xf32>` | 仅对 `True` 通道发射访存，对 `False` 通道原地写寄存器 `0.0` |
| `val = tl.sum(tl.sum(x_win * k[None, :, :], axis=2), axis=1)` | `(1,)` | `tensor<1xf32>` | 逐元素加权后先沿 `KW` 归约为 `(1, 4)`，再沿 `KH` 归约为 `(1,)` |
| `tl.store(z_ptr + z_offs, val, mask=b_mask)` | 无返回值 | `void` | 将标量卷积和写回 `z[pid_0, i, j]`；`triton-viz` 中对应格子标为橙色 |

### 边界像素精确数值轨迹追踪（`pid_0 = 2`, `H = W = 8`, `KH = KW = 4`）

1. **右下双越界像素 `(i = 6, j = 5)`**：
   - `b_offs = [2]`（批次基址 $2 \times 64 = 128$），`b_mask = [True]`；
   - `in_h = [6, 7, 8, 9]` → 行掩码 `[T, T, F, F]`（仅前 2 行有效）；
   - `in_w = [5, 6, 7, 8]` → 列掩码 `[T, T, T, F]`（仅前 3 列有效）；
   - 联合掩码 `x_mask[0]` 仅有左上角 `2 × 3 = 6` 个 `True`，实际读取的全局偏移集合为 `{128+53, 128+54, 128+55, 128+61, 128+62, 128+63} = {181, 182, 183, 189, 190, 191}`，对应 `x[2, 6..7, 5..7]`；其余 10 个位置不发访存且直接填充 `0.0`，与 `F.pad` 补零结果逐位一致。
2. **极端右下角像素 `(i = 7, j = 7)`**：
   - `in_h = [7, 8, 9, 10]` → `[T, F, F, F]`，`in_w = [7, 8, 9, 10]` → `[T, F, F, F]`；
   - 仅 `(oh = 0, ow = 0)` 有效，读取 `x_ptr + 191`（即 `x[2, 7, 7]`），其余 15 个槽位填 `0.0`；
   - 输出 `z[2, 7, 7] = k[0, 0] * x[2, 7, 7]`，与 `conv2d_spec` 严格一致。

</details>

## 常见错误与工程陷阱

实现 2D 滑窗卷积核函数时，以下 7 类高频错误几乎涵盖所有越界报错、静默精度漂移与编译失败场景：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **一维展平掩码导致跨行/跨批卷绕** | `x_mask = x_offs < (N0 * H * W)` | 在右边界（如 `i=0, j=6, ow=2`）或底边界（如 `i=7, oh=1`），展平偏移依然小于 `256`，但实际踩进了下一行首像素或下一批次首像素；`triton-viz` 不报越界，而 `torch.allclose` 静默失败 | 必须三轴独立判定：`b_mask[:, None, None] & (in_h[None, :, None] < H) & (in_w[None, None, :] < W)` |
| **漏写 `other=0.0`（脏寄存器污染卷积和）** | `x_win = tl.load(x_ptr + x_offs, mask=x_mask)` | Triton 中 `tl.load` 若省略 `other`，掩码为 `False` 的通道在底层保持未定义寄存器值（可能是残留浮点数甚至 `NaN`），乘以 `k` 累加后直接污染整个边缘区域输出 | 显式传入加法零元 `other=0.0`，保证越界槽位与 `F.pad(..., value=0.0)` 严格等价 |
| **步长混淆（用 `H` 或 `KW` 替代 `W`）** | `in_h[None, :, None] * H + ...` 或 `k_offs = kh[:, None] * KH + kw[None, :]` | 在本题正方形尺寸（`H=W=8, KH=KW=4`）下错误会被偶然掩盖，但只要换成矩形图像（如 `8 × 12`）或矩形核（`3 × 5`），行寻址立即全面错位 | 严格遵循 C-Order 行主序公式：行索引永远乘以**列宽**（`x` 行乘 `W`、批乘 `H * W`；`k` 行乘 `KW`） |
| **将运行时标量 `H, W` 传入 `tl.arange`** | `tl.arange(0, H)` 或 `tl.arange(0, W)` | 核函数签名中只有 `KH, KW, B0` 是 `tl.constexpr`，`H, W` 为运行期整数，直接触发 Triton 编译期报错 `arange's arguments must be of type tl.constexpr` | 仅对 `tl.constexpr` 或字面量 $2$ 的幂调用 `tl.arange`，对运行期 `H, W` 使用 `for` 循环 |
| **忽视 `pid_0` 或漏写批次基址偏移（写-写竞态）** | 不乘 `b_offs * (H * W)`，或用外层 `for b in range(N0)` 遍历全部批次 | `test()` 启动 `grid = (4, 1, 1)` 共 4 个并行 Program；若都写同一个批次区域，会触发并发**写-写数据竞态**与 $4\times$ 重复计算，同时前三个批次输出全被覆盖或未初始化 | 用 `b_offs = pid_0 * B0 + tl.arange(0, B0)` 划分互不相交的批次切片，并加 `b_offs * (H * W)` 基址 |
| **将 `k` 的 `tl.load` 放进 `(H, W)` 双重循环内** | 在 `for i ... for j ...` 内部每次重复 `tl.load(k_ptr + k_offs)` | 虽然数值正确，但白白多发射 $63$ 次冗余的权重加载指令与地址计算，违背卷积核跨空间位置共享的硬件复用原则 | 将 `k = tl.load(k_ptr + k_offs)` 提升至循环外，全生命周期仅加载 1 次 |
| **`tl.sum` 连续归约轴号写错 / 误找 `syncthreads()`** | `tl.sum(tl.sum(prod, axis=1), axis=2)` | 第一次沿 `axis=1` 归约后张量从 3D `(B0, KH, KW)` 降维为 2D `(B0, KW)`，此时已不存在 `axis=2`，直接触发维度越界编译错误；此外 Triton 块级模型中无需像 CUDA 那样手写 `syncthreads()`，编译器会在 `tl.sum` 规约处自动插入 Warp Shuffle / 块同步 | 从高维向低维归约 `tl.sum(tl.sum(prod, axis=2), axis=1)`，或连续两次沿轴 1 归约 `tl.sum(tl.sum(prod, axis=1), axis=1)` |

## 工程自测题

完成本节后，尝试独立推导以下 4 个问题，再展开解析核对：

<details><summary>Q1：如果将测试调用中的 B={"B0": 1} 改为 B={"B0": 2} 或 B={"B0": 8}（此时 B0 > N0 = 4），方案一的核函数需要修改吗？执行网格与掩码会发生什么变化？</summary>

**一行代码都不用修改**，方案一天然兼容任意 $2$ 的幂次 `B0`：

- 当 `B0 = 2` 时：`grid = (cdiv(4, 2), 1, 1) = (2, 1, 1)`。`pid_0 = 0` 处理批次 `[0, 1]`，`pid_0 = 1` 处理批次 `[2, 3]`，`x_win` 形状变为 `(2, 4, 4)`，`val` 形状变为 `(2,)`，`b_mask` 全为 `True`。
- 当 `B0 = 8` 时：`grid = (cdiv(4, 8), 1, 1) = (1, 1, 1)`。单个 Program 的 `b_offs = [0, 1, 2, 3, 4, 5, 6, 7]`，前 4 个批次 `b_mask = True`，后 4 个越界批次 `b_mask = False`。由于 `x_mask` 包含 `b_mask[:, None, None]` 且 `tl.store` 绑定 `mask=b_mask`，后 4 个虚拟批次既不会越界读 `x` 也不会越界写 `z`。

</details>

<details><summary>Q2：如果要把本题改造成深度学习常见的居中 "same" 填充（例如对 3 × 3 卷积核在上下左右各 pad 1，输入坐标变为 i + oh - 1 与 j + ow - 1），掩码条件必须增加哪一项？</summary>

当引入左边界与顶边界填充（`pad_h > 0, pad_w > 0`）时，输入坐标 `in_h = i + oh - pad_h` 与 `in_w = j + ow - pad_w` 在图像左上边缘会取到**负整数**（如 `-1`）。

此时仅检查上界 `(in_h < H) & (in_w < W)` 远远不够，因为负偏移会让指针向前越界踩进前一个批次甚至非法地址！必须补齐**双边闭开区间掩码**：

```python
in_h = i + kh_offs - PAD_H
in_w = j + kw_offs - PAD_W
x_mask = (
    b_mask[:, None, None]
    & (in_h[None, :, None] >= 0) & (in_h[None, :, None] < H)
    & (in_w[None, None, :] >= 0) & (in_w[None, None, :] < W)
)
```

同理，若要支持 `KH = 3, KW = 3` 等非 $2$ 的幂卷积核（在方案一中），还需先取 `KH_PAD = 4, KW_PAD = 4`，加载 `k` 时附带 `(kh_offs < KH)[:, None] & (kw_offs < KW)[None, :]` 与 `other=0.0`，或直接切换为方案二（核循环 + 输出空间分块）。

</details>

<details><summary>Q3：在 conv2d_spec 的参考实现中，对 x 调用 F.pad(x, (0, 4, 0, 4, 0, 0), value=0.0) 会带来什么隐藏性能开销？为什么 GPU 卷积核几乎从不在 HBM 中先物化 Padding 后的张量？</summary>

在 HBM 中显式 `F.pad` 会同时带来三项无谓开销：

1. **显存容量膨胀**：本题将 `(4, 8, 8)` 扩增为 `(4, 12, 12)`，瞬时显存占用直接翻了 $2.25\times$；在大批次、高分辨率特征图上这会显著推高激活显存峰值。
2. **额外的 HBM 读写趟数**：`F.pad` 本身是一次独立的 Memory-Bound 内核启动——必须把原始 `x` 完整读出 HBM、再把含零边界的新张量完整写回 HBM，卷积核随后还得再把它从 HBM 读出来。
3. **无意义的零值带宽浪费**：边缘补的 `0.0` 根本不含信息，却占用了宝贵的 HBM 带宽。

在 Triton / CUDA 卷积核中利用谓词掩码 `tl.load(..., mask=x_mask, other=0.0)`，硬件直接在寄存器端为越界通道注入 `0.0`，**零额外 HBM 分配、零多余内核启动、零无用零值流量**。

</details>

<details><summary>Q4：在真实 CNN（输入形状 (N, C_in, H, W)、卷积核 (C_out, C_in, KH, KW)）中，为什么工业界通常不直接用本题的四重/六重标量循环，而是把 2D 卷积转化为 Implicit GEMM（隐式矩阵乘法）？</summary>

核心原因在于**算术强度与 Tensor Core 利用率**：

- 本题单通道 `4 × 4` 卷积对每个输出像素仅做 $16$ 次乘加（$32\text{ FLOPs}$），若按标量窗口逐像素写回，无法调用 GPU 上算力高出 $8\times \sim 16\times$ 的矩阵乘加速单元（Tensor Core / `tl.dot`），且沿通道维的权重复用度为零。
- 在多通道卷积中，将输出展平为 $M = N \cdot H_{\text{out}} \cdot W_{\text{out}}$ 行、输出通道为 $N_{\text{col}} = C_{\text{out}}$ 列、归约维为 $K = C_{\text{in}} \cdot K_H \cdot K_W$，则整个 2D 卷积在数学上等价于一次大型矩阵乘法 $Z_{M \times C_{\text{out}}} = \text{im2col}(X)_{M \times K} \cdot W_{K \times C_{\text{out}}}$。
- **Implicit GEMM** 不在 HBM 中真实构造膨胀 $K_H K_W$ 倍的 `im2col` 矩阵，而是在每个分块矩阵乘迭代步内，动态计算当前 `(m, k)` 索引对应的 `(n, c_in, h, w)` 指针并用掩码加载到片上，随即直接喂给 `tl.dot` 执行高吞吐 Tensor Core 乘加——这正是下一节 [Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/) 的核心原语。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 10 将二维指针广播与边界掩码推进到了三维张量滑窗场景：**在循环外一次性将 `(KH, KW)` 卷积核载入寄存器常驻复用，在循环内用 `b * (H * W) + in_h * W + in_w` 构造精确的三维行主序偏移，并通过三轴独立布尔掩码与 `other=0.0` 在寄存器端原位实现隐式零填充，彻底杜绝跨行/跨批卷绕与 HBM 显式 Padding 开销**。

- **回看 2D 掩码基础**：[Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) —— 巩固二维网格坐标、行主序步长与双维联合掩码；
- **双轨对照学习**：[GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/) —— 对比 CUDA 手动管理 Halo 光晕区 Shared Memory + `syncthreads()` 与 Triton 掩码滑窗的抽象差异；
- **回看上一题**：[Triton Puzzle 9：Simple FlashAttention](../triton-p09-flashattn/) —— 回顾单循环 Online Softmax 重缩放与流式片上状态维护；
- **继续下一题**：[Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/) —— 掌握三维批处理分块循环与 Tensor Core `tl.dot` 矩阵乘累加。

</div>
