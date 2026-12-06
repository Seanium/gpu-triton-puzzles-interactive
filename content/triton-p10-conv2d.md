---
title: Triton Puzzle 10：Two Dimensional Convolution 全量精解
---

在 Triton Puzzles 前九题中，所有的访存模式要么是规则的 1D/2D 逐元素映射（P1–P6），要么是沿单一序列维度的分块规约与重缩放（P7–P9）。**Puzzle 10（Two Dimensional Convolution）** 将我们带入计算机视觉与多维信号处理中最核心的算子——**批处理二维卷积（Batched 2D Convolution）**。

本题同时引入了三个全新的工程挑战：
1. **三维张量的展平指针算术**：输入与输出均为形状 `(N0, H, W)` 的 3D 连续张量，需要在 Triton 寄存器中用三维广播构造线性偏移量；
2. **双维空间滑窗与非对称零填充掩码**：卷积核在 `(H, W)` 平面滑窗时，任意一维越界都必须精准屏蔽并补零，绝不能退化为 1D 线性越界检查；
3. **循环维度选择与硬件执行模型**：对比「卷积核循环（Kernel Loop）」「输出像素循环（Pixel Loop）」与生产级「Implicit GEMM（隐式矩阵乘）」三种映射方式在合并访存（Coalescing）、寄存器占用与 Tensor Core 利用率上的根本差异。

---

## 原题规格与约束

### 数学定义与边界填充规则

原题要求实现单通道（$C_{\text{in}} = C_{\text{out}} = 1$）的批处理二维卷积：输入特征图 $x \in \mathbb{R}^{N_0 \times H \times W}$，二维卷积核 $k \in \mathbb{R}^{K_H \times K_W}$，输出特征图 $z \in \mathbb{R}^{N_0 \times H \times W}$。

按原题 `triton_puzzles.md` 的数学记法（深度学习惯例中的二维互相关，不翻转卷积核）：

$$z_{b, h, w} = \sum_{kh = 0}^{K_H - 1} \sum_{kw = 0}^{K_W - 1} k_{kh, kw} \cdot x_{b,\, h + kh,\, w + kw}$$

其中 $b \in \{0, \dots, N_0 - 1\}$，$h \in \{0, \dots, H - 1\}$，$w \in \{0, \dots, W - 1\}$，且当任意空间坐标超出输入范围（$h + kh \ge H$ 或 $w + kw \ge W$）时，约定 $x_{b,\, h + kh,\, w + kw} = 0$。

![Triton Puzzle 10 原版块级访存示意图：单个 Program（标号 1）加载卷积核 k，并通过循环滑窗对输入特征图 x 与输出特征图 z 执行分块读写](/assets/images/triton/triton_puzzle_10_two_dimensional_convolutio_c41_0.png)

### 原版 PyTorch 参考规格（Spec）与核函数签名

以下是 `Triton-Puzzles.ipynb` 中的精确参考实现、核函数签名与测试调用：

```python
def conv2d_spec(
    x: Float32[Tensor, "4 8 8"],
    k: Float32[Tensor, "4 4"],
) -> Float32[Tensor, "4 8 8"]:
    z = torch.zeros(4, 8, 8)
    x = torch.nn.functional.pad(x, (0, 4, 0, 4, 0, 0), value=0.0)
    print(x.shape, k.shape)
    for i in range(8):
        for j in range(8):
            z[:, i, j] = (k[None, :, :] * x[:, i: i + 4, j: j + 4]).sum(1).sum(1)
    return z


@triton.jit
def conv2d_kernel(
    x_ptr, k_ptr, z_ptr,
    N0, H, W,
    KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    # TODO: add implementation
    return

test(
    conv2d_kernel,
    conv2d_spec,
    B={"B0": 1},
    nelem={"N0": 4, "H": 8, "W": 8, "KH": 4, "KW": 4},
)
```

### 启动配置与约束清单

| 配置项 | 精确取值 / 规则 | 硬件与编译器含义 |
| :--- | :--- | :--- |
| 输入张量 `x` | `Float32[4, 8, 8]`（C-contiguous 行优先） | 步长（strides）为 `(H * W, W, 1) = (64, 8, 1)` |
| 卷积核 `k` | `Float32[4, 4]`（C-contiguous 行优先） | 步长为 `(KW, 1) = (4, 1)`，所有 batch 共享同一权重核 |
| 输出张量 `z` | `Float32[4, 8, 8]` | 与 `x` 同形同 stride，步长为 `(H * W, W, 1)` |
| 填充方式 | `F.pad(x, (0, 4, 0, 4, 0, 0), value=0.0)` | 仅在 `W` 右侧补 4 列零、`H` 下侧补 4 行零（无左上负索引） |
| 网格启动 `grid` | `(cdiv(N0, B0), 1, 1) = (4, 1, 1)` | 仅启用第 0 轴 `pid_0`，每个 Program 负责 `B0` 张特征图 |
| 编译期常量 | `KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr` | 仅编译期常量（且为 2 的幂）可传入 `tl.arange(0, ...)` |
| 运行时标量 | `N0, H, W`（非 `tl.constexpr`） | 不能直接写 `tl.arange(0, H)`！空间分块必须使用显式 `BH, BW`（或 `B1, B2`）编译期常量 |

<div markdown="1" class="intuition-box">
<div class="box-label">关键观察 · PyTorch F.pad 参数顺序</div>

`torch.nn.functional.pad(x, (0, 4, 0, 4, 0, 0), value=0.0)` 的填充元组是**从最后一个维度向前**两两配对的：
- `(0, 4)` 作用于最后一维 `W`：左侧补 `0`，右侧补 `4`（宽 $8 \to 12$）；
- `(0, 4)` 作用于倒数第二维 `H`：上侧补 `0`，下侧补 `4`（高 $8 \to 12$）；
- `(0, 0)` 作用于第一维 `N0`：批次维不填充。

由于访问的最大空间坐标为 $(H - 1) + (K_H - 1) = H + K_H - 2 = 10 < 12$，且最小坐标为 $0 + 0 = 0 \ge 0$，因此在核函数中**只需检查上界** `(h + kh < H) & (w + kw < W)`，无需下界 `>= 0` 检查。

</div>

---

## 3D 展平指针步长与双维越界掩码推导

在 GPU 全局显存（HBM）中，三维张量 `x[N0, H, W]` 按行优先（Row-Major / C-Contiguous）平铺为一维连续字节流：最内层维度 `W` 连续相邻，其次是 `H`，最外层是批次维 `N0`。

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · 3D 连续张量线性偏移公式</div>

对于第 $b$ 张特征图上坐标为 $(h + kh,\; w + kw)$ 的像素，其相对于基指针 `x_ptr` 的元素偏移量为：

$$\text{offset}(b,\; h + kh,\; w + kw) = b \cdot (H \cdot W) + (h + kh) \cdot W + (w + kw)$$

其中各维度步长（stride）满足：
- $\text{stride}_b = H \cdot W$（跨过一整张 $H \times W$ 特征图）；
- $\text{stride}_h = W$（跨过同一特征图的一整行）；
- $\text{stride}_w = 1$（同行相邻元素在 HBM 中物理连续，相差 4 字节 FP32）。

在 Triton 中，若当前 Program 处理的批偏移向量为 `b_off`（形状 `(B0,)`），当前空间分块的行、列偏移向量分别为 `h_off`（形状 `(BH,)`）和 `w_off`（形状 `(BW,)`），则通过三次广播即可一次性生成整个 `(B0, BH, BW)` 指针偏移张量：

```python
x_h = h_off + kh                                  # shape: (BH,)
x_w = w_off + kw                                  # shape: (BW,)
x_off = (
    b_off[:, None, None] * (H * W)                # shape: (B0, 1, 1)
    + x_h[None, :, None] * W                      # shape: (1, BH, 1)
    + x_w[None, None, :]                          # shape: (1, 1, BW)
)                                                 # broadcast -> (B0, BH, BW)
```

</div>

### 为什么必须使用双维独立掩码 `(h + kh < H) & (w + kw < W)`？

初学者最容易犯的错误是用一维线性总边界 `x_off < N0 * H * W` 替代逐维边界检查。在三维展平寻址下，一维检查会触发两类静默数据污染（不报错、不崩溃，但数值完全错误）：

1. **同行跨行回绕（Row Wrap-Around）**：取 $N_0 = 4, H = 8, W = 8$，当 $b = 0, h = 0, kh = 0, w = 6, kw = 3$ 时，列坐标 $w + kw = 9 \ge W$，按规则应当补零。然而线性偏移为：

$$\text{offset}(0, 0, 9) = 0 \cdot 64 + 0 \cdot 8 + 9 = 9 < 256$$

一维检查放行了这次访问，结果错误地读入了**下一行**的像素 `x[0, 1, 1]`！

2. **跨批次内存串扰（Cross-Batch Bleed）**：当 $b = 0, h = 6, kh = 3, w = 0, kw = 0$ 时，行坐标 $h + kh = 9 \ge H$，应当补零。然而线性偏移为：

$$\text{offset}(0, 9, 0) = 0 \cdot 64 + 9 \cdot 8 + 0 = 72 < 256$$

一维检查放行了这次访问，结果把**下一张样本**的像素 `x[1, 1, 0]` 混入了第 0 张样本的卷积输出！

因此，三维掩码必须对**每一维分别截断**后按位与合并，并在 `tl.load` 中显式指定 `other=0.0`：

$$\text{mask}(b, h + kh, w + kw) = (b < N_0) \;\land\; (h + kh < H) \;\land\; (w + kw < W)$$

```python
x_mask = (
    (b_off[:, None, None] < N0)
    & (x_h[None, :, None] < H)
    & (x_w[None, None, :] < W)
)
x_tile = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
```

在下面的交互模拟器中，你可以直观调节有效行列尺寸与 Program Tile，观察每个二维平面切片（固定 $b$ 与 $(kh, kw)$ 偏移后）上线性指针的展开规律与双维掩码的精确截断效果：

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

---

## 分步思考提示

在展开完整参考代码前，建议先按以下三个问题自己推演核函数结构：

{% details 思路提示（先思考再展开） %}

1. **提示一（如何绕过 `H, W` 非 `tl.constexpr` 的限制）**：
   观察函数签名 `conv2d_kernel(x_ptr, k_ptr, z_ptr, N0, H, W, KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr)`。`H` 和 `W` 是运行时整数，因此不能写 `tl.arange(0, H)`。你可以选择以下两种策略之一：
   - **策略 A（推荐 · 空间分块 + 卷积核循环）**：在核函数内部定义 2 的幂编译期分块大小 `BH: tl.constexpr = 8`、`BW: tl.constexpr = 8`（类似 `B1, B2`），外层以步长 `BH, BW` 覆盖 `[0, H) × [0, W)`，内层遍历 `for kh in range(KH): for kw in range(KW):` 累加到寄存器块 `acc`（形状 `(B0, BH, BW)`）；
   - **策略 B（对照 · 输出像素循环）**：外层遍历 `for h in range(H): for w in range(W):`，内层利用 `KH, KW` 本身是 `tl.constexpr`（本题均为 4）的特性，直接加载 `(B0, KH, KW)` 的感受野块并与完整 `k[KH, KW]` 做逐元素乘再两次 `tl.sum`。

2. **提示二（寄存器累加器的生命周期与写回时机）**：
   在策略 A 中，输出块 `acc = tl.zeros((B0, BH, BW), dtype=tl.float32)` 在进入 `(kh, kw)` 循环前清零一次；在 $K_H \times K_W$ 次循环内部全程驻留在 SM 寄存器文件（Register File）中做乘加 `acc += x_tile * k_val`，**绝不触碰 HBM**；直到整个卷积核扫描完毕，才执行**唯一一次**向量化 `tl.store(z_ptr + z_off, acc, mask=z_mask)`。

3. **提示三（输出写回掩码与输入加载掩码的区别）**：
   加载 `x` 时使用的是滑窗后的坐标 `(h_off + kh < H) & (w_off + kw < W)`；写回 `z` 时使用的是输出块自身坐标 `(h_off < H) & (w_off < W)`（以及共同的 `b_off < N0`）。当 `BH > H` 或 `H` 不是 `BH` 的整数倍时，写回掩码防止越界破坏紧邻的内存。

{% enddetails %}

---

## 完整参考题解与两种循环架构剖析

下面我们给出**完全符合原题签名、零误差通过 `conv2d_spec`** 的两种 Triton 完整实现，并从 GPU 硬件执行层面剖析为何**方案一（卷积核循环）**在真实工程中全面胜出。

{% details 完整参考题解与逐行剖析 %}

### 方案一（主推荐）：空间分块 + 卷积核循环（`for kh in range(KH): for kw in range(KW):`）

```python
@triton.jit
def conv2d_kernel(
    x_ptr, k_ptr, z_ptr,
    N0, H, W,
    KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr,
):
    # 1. 批维度偏移：grid = (cdiv(N0, B0), 1, 1)
    pid_0 = tl.program_id(0)
    b_off = pid_0 * B0 + tl.arange(0, B0)         # shape: (B0,)
    b_mask = b_off < N0                           # shape: (B0,)

    # 2. 编译期空间分块尺寸（2 的幂，适配任意运行时 H, W）
    BH: tl.constexpr = 8
    BW: tl.constexpr = 8

    # 3. 遍历输出特征图的空间分块 (h0, w0)
    for h0 in range(0, H, BH):
        h_off = h0 + tl.arange(0, BH)             # shape: (BH,)
        h_valid = h_off < H                       # shape: (BH,)

        for w0 in range(0, W, BW):
            w_off = w0 + tl.arange(0, BW)         # shape: (BW,)
            w_valid = w_off < W                   # shape: (BW,)

            # 4. 在 SM 寄存器中初始化输出分块累加器
            acc = tl.zeros((B0, BH, BW), dtype=tl.float32)

            # 5. 卷积核滑窗循环（编译期静态展开，支持任意 KH, KW，包括 3x3、5x5）
            for kh in range(KH):
                for kw in range(KW):
                    # 读取当前卷积核标量权重 k[kh, kw]（广播至整个输出块）
                    k_val = tl.load(k_ptr + kh * KW + kw)

                    # 构造 3D 展平偏移：b * (H * W) + (h + kh) * W + (w + kw)
                    x_h = h_off + kh              # shape: (BH,)
                    x_w = w_off + kw              # shape: (BW,)
                    x_off = (
                        b_off[:, None, None] * (H * W)
                        + x_h[None, :, None] * W
                        + x_w[None, None, :]
                    )                             # shape: (B0, BH, BW)

                    # 严格三维独立边界掩码：防止行回绕与跨 batch 越界
                    x_mask = (
                        b_mask[:, None, None]
                        & (x_h[None, :, None] < H)
                        & (x_w[None, None, :] < W)
                    )
                    # 越界位置补 0.0，精确等价于右侧/下侧零填充
                    x_tile = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)

                    # 寄存器内 FMA 累加
                    acc += x_tile * k_val

            # 6. 单次向量化写回输出分块 z[b, h, w]
            z_off = (
                b_off[:, None, None] * (H * W)
                + h_off[None, :, None] * W
                + w_off[None, None, :]
            )
            z_mask = (
                b_mask[:, None, None]
                & h_valid[None, :, None]
                & w_valid[None, None, :]
            )
            tl.store(z_ptr + z_off, acc, mask=z_mask)
```

**逐行剖析：**
- **第 1–2 步**：`pid_0` 映射到批偏移 `b_off`，`BH = 8, BW = 8` 保证 `tl.arange(0, BH)` 与 `tl.arange(0, BW)` 满足 Triton 的 2 的幂要求。在原题测试 `H = 8, W = 8` 下，外层 `(h0, w0)` 循环仅执行 $1 \times 1 = 1$ 次；若测试集扩展为 `H = 29, W = 35`，外层循环自动按 $8 \times 8$ 块完整覆盖且自动屏蔽尾部越界槽位。
- **第 4 步**：`acc` 是形状 `(B0, BH, BW)` 的 FP32 张量，在 Triton 编译后完全分配在线程块的寄存器中，避免反复读写 HBM。
- **第 5 步**：由于 `KH, KW` 是 `tl.constexpr`，Triton 编译器会将 `for kh in range(KH): for kw in range(KW):` 静态展开。每次迭代沿连续的 `W` 维度一次性向量化读取 `BW` 个相邻元素，实现高合并度访存，同时不要求 `KH, KW` 是 2 的幂（哪怕换成 ResNet 常见的 $3 \times 3$ 卷积核也能直接运行）。
- **第 6 步**：所有 $K_H \cdot K_W$ 次乘加完成后，只做一次 `tl.store` 写回 `z_ptr`。

---

### 方案二（对照写法）：输出像素循环（`for h in range(H): for w in range(W):`）

如果严格按照 `conv2d_spec` 的嵌套顺序编写，且利用本题恰好满足 $K_H = 4, K_W = 4$（均为 2 的幂）的条件，也可以一次加载完整卷积核 `k`，外层遍历每个输出坐标 `(h, w)`：

```python
@triton.jit
def conv2d_pixel_loop_kernel(
    x_ptr, k_ptr, z_ptr,
    N0, H, W,
    KH: tl.constexpr, KW: tl.constexpr, B0: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    b_off = pid_0 * B0 + tl.arange(0, B0)         # shape: (B0,)
    b_mask = b_off < N0

    # 一次性加载整个 KH x KW 卷积核（仅当 KH, KW 为 2 的幂时合法）
    kh_off = tl.arange(0, KH)                     # shape: (KH,)
    kw_off = tl.arange(0, KW)                     # shape: (KW,)
    k_off = kh_off[:, None] * KW + kw_off[None, :]
    k = tl.load(k_ptr + k_off)                    # shape: (KH, KW)

    for h in range(H):
        for w in range(W):
            x_h = h + kh_off                      # shape: (KH,)
            x_w = w + kw_off                      # shape: (KW,)
            x_off = (
                b_off[:, None, None] * (H * W)
                + x_h[None, :, None] * W
                + x_w[None, None, :]
            )
            x_mask = (
                b_mask[:, None, None]
                & (x_h[None, :, None] < H)
                & (x_w[None, None, :] < W)
            )
            x_patch = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)
            # 沿 KW、KH 两维规约求和，得到 (B0,) 输出
            val = tl.sum(tl.sum(x_patch * k[None, :, :], axis=2), axis=1)

            z_off = b_off * (H * W) + h * W + w
            tl.store(z_ptr + z_off, val, mask=b_mask)
```

---

### 两种方案的硬件性能对比（以 $H = W = 8, K_H = K_W = 4, B_0 = 1$ 为例）

| 对比维度 | 方案一：空间分块 + 卷积核循环 (`BH=8, BW=8`) | 方案二：输出像素循环 (`for h: for w:`) |
| :--- | :--- | :--- |
| 内层循环次数 | $K_H \cdot K_W = 16$ 次 | $H \cdot W = 64$ 次（大图像如 $224^2$ 时高达 $50{,}176$ 次） |
| 单次 `tl.load(x)` 连续宽度 | `BW` 个连续 FP32（放大到 `BW=32` 即占满 128B Cache Line） | 仅 `KW = 4` 个 FP32（16B，严重浪费总线事务带宽） |
| `tl.store(z)` 次数与合并度 | **1 次**整块向量化写回（完全合并） | **64 次**逐点标量写回（严重非合并） |
| 归约开销（Warp Shuffle） | **0 次**（纯寄存器 FMA 累加） | 每像素 2 次 `tl.sum` 跨通道规约 |
| 支持 $3 \times 3$ / $5 \times 5$ 非 2 的幂卷积核 | **原生支持**（标量循环，零填充浪费） | 不支持（需向上补齐到 2 的幂并加额外 mask） |
| 卷积核读取次数 | $K_H \cdot K_W$ 次标量读（全部命中常量/L1 Cache） | 1 次块读（驻留寄存器） |

{% enddetails %}

---

### 扩展到真实大图：用 3D Grid 消除外层空间循环

在 Puzzle 10 中，$H = W = 8$ 极小，因此测试框架只启动了 1D 网格 `(cdiv(N0, B0), 1, 1)`，单个 Program 串行扫完一整张图。但在真实视觉任务中（例如 $N = 16, H = 224, W = 224$），只用 1D 网格最多只能启动 16 个 CTA（Thread Block），远远填不满一块拥有 108–132 个 SM 的 A100/H100 GPU！

在生产级 Triton 卷积核中，只需把空间分块坐标 `h0, w0` 从循环变量提升为 `pid_1, pid_2`，将启动网格扩展为三维：

$$\text{grid} = \left(\left\lceil\frac{N_0}{B_0}\right\rceil,\; \left\lceil\frac{H}{B_1}\right\rceil,\; \left\lceil\frac{W}{B_2}\right\rceil\right)$$

```python
@triton.jit
def conv2d_3d_grid_kernel(
    x_ptr, k_ptr, z_ptr,
    N0, H, W,
    KH: tl.constexpr, KW: tl.constexpr,
    B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr,
):
    b_off = tl.program_id(0) * B0 + tl.arange(0, B0)
    h_off = tl.program_id(1) * B1 + tl.arange(0, B1)
    w_off = tl.program_id(2) * B2 + tl.arange(0, B2)

    b_mask = b_off < N0
    acc = tl.zeros((B0, B1, B2), dtype=tl.float32)

    for kh in range(KH):
        for kw in range(KW):
            k_val = tl.load(k_ptr + kh * KW + kw)
            x_h = h_off + kh
            x_w = w_off + kw
            x_off = (
                b_off[:, None, None] * (H * W)
                + x_h[None, :, None] * W
                + x_w[None, None, :]
            )
            x_mask = (
                b_mask[:, None, None]
                & (x_h[None, :, None] < H)
                & (x_w[None, None, :] < W)
            )
            acc += tl.load(x_ptr + x_off, mask=x_mask, other=0.0) * k_val

    z_off = (
        b_off[:, None, None] * (H * W)
        + h_off[None, :, None] * W
        + w_off[None, None, :]
    )
    z_mask = (
        b_mask[:, None, None]
        & (h_off[None, :, None] < H)
        & (w_off[None, None, :] < W)
    )
    tl.store(z_ptr + z_off, acc, mask=z_mask)
```

当 $N = 16, H = W = 224$ 且取 `B0 = 1, B1 = 16, B2 = 32` 时，网格并行度立刻跃升至 $16 \times 14 \times 7 = 1{,}568$ 个独立 Program，足以充分饱和现代 GPU 的全部 SM 并隐藏 HBM 访问延迟。

---

## 生产级演进：从 Direct Conv 到 Implicit GEMM 与 Tensor Core 映射

Puzzle 10 的单通道直接卷积（Direct Convolution）非常适合理解多维指针与掩码，但在真实深度学习框架（cuDNN、CUTLASS、Triton 生产卷积核）中，标准多通道卷积的输入为 $X \in \mathbb{R}^{N \times C_{\text{in}} \times H \times W}$、权重为 $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times K_H \times K_W}$、输出为 $Z \in \mathbb{R}^{N \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}}}$。

**为什么直接卷积无法直接吃满现代 GPU 算力？**
现代 GPU（Ampere / Hopper / Blackwell）90% 以上的峰值算力来自 **Tensor Core**（专门执行矩阵乘累加指令 `mma.sync` / `wgmma`，在 Triton 中由 `tl.dot` 触发），而不是标量/向量 CUDA Core 的 `FFMA` 指令。如果像上面那样逐元素做 `acc += x_tile * k_val`，计算只走普通 FP32 FMA 单元，算力上限不到 Tensor Core 的十分之一！

为了把二维卷积映射到 Tensor Core，GPU 算子体系演化出了两条核心路径：**显式 `im2col + GEMM`** 与 **隐式矩阵乘（Implicit GEMM）**。

<div class="compare-grid">
<div markdown="1" class="compare-card">

#### 路径 1：显式 `im2col` + GEMM

先启动一个独立核函数，把输入每个感受野窗口复制展开为一张巨大的二维矩阵 $X_{\text{col}}$：
- 行数 $M = N \cdot H_{\text{out}} \cdot W_{\text{out}}$（全部输出空间像素）；
- 列数 $K = C_{\text{in}} \cdot K_H \cdot K_W$（每个输出像素对应的感受野元素）。

权重重塑为 $W_{\text{mat}} \in \mathbb{R}^{K \times C_{\text{out}}}$（记 $N_{\text{out}} = C_{\text{out}}$），随后调用标准 GEMM：

$$Z_{\text{mat}} = X_{\text{col}} \cdot W_{\text{mat}} \in \mathbb{R}^{M \times N_{\text{out}}}$$

**致命瓶颈**：$X_{\text{col}}$ 的 HBM 体积比原始特征图 $X$ 膨胀了 **$K_H \cdot K_W$ 倍**（$3 \times 3$ 卷积膨胀 $9\times$，$7 \times 7$ 卷积膨胀 $49\times$），且必须多经历一次「写回 HBM + 再次从 HBM 读入」的巨大带宽开销。

</div>
<div markdown="1" class="compare-card">

#### 路径 2：Implicit GEMM（cuDNN / CUTLASS / Triton `tl.dot`）

**核心思想：永不在 HBM 中物化 $X_{\text{col}}$！**

直接在 GEMM 的外层分块循环中，按逻辑矩阵坐标 $(m, k)$ **即时反解**出原始四维张量坐标 $(n, h_{\text{out}}, w_{\text{out}})$ 与 $(c_{\text{in}}, kh, kw)$，直接从原始 HBM 张量 $X$ 加载一个 `(BLOCK_M, BLOCK_K)` 的分块到片上 SRAM / 寄存器中，紧接着与权重分块 `(BLOCK_K, BLOCK_N)` 调用 `tl.dot` 送入 Tensor Core 累加：
- **零额外 HBM 空间占用**（相比 `im2col` 节省 $K_H \cdot K_W\times$ 显存）；
- **单核融合**：省去 `im2col` 中间写回与二次读取；
- **100% 复用 Tensor Core 矩阵乘流水线**。

</div>
</div>

<div markdown="1" class="formula-card">
<div class="box-label">Implicit GEMM 坐标即时反解公式（无需物化 im2col）</div>

给定逻辑 GEMM 行索引 $m \in [0, N \cdot H_{\text{out}} \cdot W_{\text{out}})$ 与归约维索引 $k \in [0, C_{\text{in}} \cdot K_H \cdot K_W)$，每个分块内的坐标反解为纯整数除法与取模（在编译期可用魔数乘法加速）：

$$n = \left\lfloor \frac{m}{H_{\text{out}} \cdot W_{\text{out}}} \right\rfloor, \qquad h_{\text{out}} = \left\lfloor \frac{m \bmod (H_{\text{out}} \cdot W_{\text{out}})}{W_{\text{out}}} \right\rfloor, \qquad w_{\text{out}} = m \bmod W_{\text{out}}$$

$$c_{\text{in}} = \left\lfloor \frac{k}{K_H \cdot K_W} \right\rfloor, \qquad kh = \left\lfloor \frac{k \bmod (K_H \cdot K_W)}{K_W} \right\rfloor, \qquad kw = k \bmod K_W$$

由此立即得到原始输入张量 $X$（NHWC 布局下通道维连续，合并访存更优）的真实输入坐标：

$$h_{\text{in}} = h_{\text{out}} \cdot s_h + kh - p_h, \qquad w_{\text{in}} = w_{\text{out}} \cdot s_w + kw - p_w$$

</div>

### Triton Implicit GEMM 核函数骨架（与下一章 Puzzle 11 `tl.dot` 无缝衔接）

```python
@triton.jit
def implicit_gemm_conv2d_skeleton(
    x_ptr, w_ptr, z_ptr,
    N, H, W, C_IN, C_OUT, H_OUT, W_OUT,
    KH: tl.constexpr, KW: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # M = N * H_OUT * W_OUT,  N_dim = C_OUT,  K_dim = C_IN * KH * KW
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m_off = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)       # (BLOCK_M,)
    n_off = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)       # (BLOCK_N,)

    # 仅需一次反解输出像素坐标 (n, h_out, w_out)
    hw_out = H_OUT * W_OUT
    b_idx = m_off // hw_out
    rem_m = m_off % hw_out
    h_out = rem_m // W_OUT
    w_out = rem_m % W_OUT
    m_mask = m_off < (N * hw_out)
    n_mask = n_off < C_OUT

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 沿 K = C_IN * KH * KW 维度分块归约，直接驱动 Tensor Core
    K_TOTAL = C_IN * KH * KW
    for k0 in range(0, K_TOTAL, BLOCK_K):
        k_off = k0 + tl.arange(0, BLOCK_K)                # (BLOCK_K,)
        k_mask = k_off < K_TOTAL

        # 即时反解 (c_in, kh, kw)（假设权重按 [K, C_OUT] 排布，输入按 NHWC 排布）
        kh_kw = KH * KW
        c_in = k_off // kh_kw
        rem_k = k_off % kh_kw
        kh = rem_k // KW
        kw = rem_k % KW

        h_in = h_out[:, None] + kh[None, :]               # (BLOCK_M, BLOCK_K)
        w_in = w_out[:, None] + kw[None, :]               # (BLOCK_M, BLOCK_K)
        x_off = (
            b_idx[:, None] * (H * W * C_IN)
            + h_in * (W * C_IN)
            + w_in * C_IN
            + c_in[None, :]
        )
        x_mask = (
            m_mask[:, None] & k_mask[None, :]
            & (h_in < H) & (w_in < W)
        )
        x_tile = tl.load(x_ptr + x_off, mask=x_mask, other=0.0)

        w_off = k_off[:, None] * C_OUT + n_off[None, :]
        w_tile = tl.load(w_ptr + w_off, mask=k_mask[:, None] & n_mask[None, :], other=0.0)

        # Tensor Core 矩阵乘累加（要求 BLOCK_M, BLOCK_N, BLOCK_K >= 16）
        acc += tl.dot(x_tile, w_tile)

    z_off = m_off[:, None] * C_OUT + n_off[None, :]
    tl.store(z_ptr + z_off, acc, mask=m_mask[:, None] & n_mask[None, :])
```

<div markdown="1" class="takeaway">
<strong>架构升华</strong>：在 Triton 中，Puzzle 10 的多维滑窗掩码与下一章 Puzzle 11 的分块 <code>tl.dot</code> 合二为一，正是现代 GPU 深度学习框架底层 Implicit GEMM 卷积核的完整原型！注意这里隐含了一个极其关键的布局技巧：在 Implicit GEMM 中采用 **NHWC** 而非 NCHW，可以让相邻的 `c_in` 通道在内存中连续排列，使 `(BLOCK_M, BLOCK_K)` 的加载在 `K` 维上实现完美合并访存。
</div>

---

## 常见踩坑点与硬件性能洞察

### 1. 用 1D 线性越界代替三维独立掩码（最隐蔽的逻辑 Bug）
如前文推导，仅检查 `x_off < N0 * H * W` 会导致 `w + kw >= W` 回绕到下一行、`h + kh >= H` 串扰到下一个 batch。只要张量维度 $\ge 2$，每一维的滑窗越界都必须**独立比较后再按位与 `&` 组合**。

### 2. 遗漏 `other=0.0` 导致随机 NaN 或累加污染
在 Triton 中，`tl.load(ptr, mask=m)` 如果省略 `other=` 参数，被屏蔽槽位的值是**未定义的（undefined）**——在实际硬件上它可能是寄存器残留值甚至 `NaN`/`Inf`。对于加法/卷积归约，越界零填充必须显式传入 `other=0.0`（对照 Puzzle 8/9 的 `tl.max` 规约，那里必须传入 `other=-float("inf")`）。

### 3. 对运行时变量或非 2 的幂调用 `tl.arange`
- 错误写法：`tl.arange(0, H)` —— 在本题签名中 `H` 不是 `tl.constexpr`，Triton JIT 编译器会直接抛出 `TypeError: arange's arguments must be of type tl.constexpr`；
- 错误写法：当卷积核为 $3 \times 3$ 时写 `tl.arange(0, 3)` —— 违反 Triton 块尺寸必须为 2 的幂（`1, 2, 4, 8, 16, ...`）的编译约束。使用 `for kh in range(KH): for kw in range(KW):` 配合 2 的幂空间分块 `BH, BW` 可彻底规避这两类错误。

### 4. 与 GPU Puzzle 11（CUDA 1D 卷积 Shared Memory Halo）的范式对比
回忆 **GPU Puzzle 11（CUDA 1D Convolution）**：在手写 CUDA 中，为了减少全局显存重复读取，程序员必须显式分配大小为 `TPB + MAX_CONV - 1` 的 Shared Memory，让块内前 `MAX_CONV - 1` 个线程额外执行第二次加载以填充右边界 Halo（光晕区），并小心地在计算前放置 `cuda.syncthreads()` 同步屏障。

而在 **Triton Puzzle 10** 中：
- 核函数内既没有 `cuda.shared.array`，也没有 `syncthreads()`；
- 在方案一的 `for kh in range(KH): for kw in range(KW):` 中，虽然每次循环都调用了 `tl.load(x_ptr + x_off, ...)`，但相邻 `(kh, kw)` 加载的是同一片重叠特征图区域——这些重叠字节会以极高命中率停留在 SM 的 **L1 Data Cache / L2 Cache** 中，无需程序员手动编写复杂的二维 Halo 边界同步逻辑；
- 更进一步，在多通道 Implicit GEMM 中，Triton 编译器会自动将 `tl.load` 与 `tl.dot` 的数据通路编译为带双缓冲（Software Pipelining / `cp.async`）的 Shared Memory 分块搬运。

---

## 巩固练习与进阶思考

{% details 练习 1：若将填充改为标准对称 Same Padding（四周补零），掩码与偏移应如何修改？ %}

**问题**：假设卷积核为奇数尺寸 $K_H = 3, K_W = 3$，要求采用深度学习中常见的对称 `padding = (1, 1)`（即输入上下各补 `pad_h = KH // 2 = 1` 行零、左右各补 `pad_w = KW // 2 = 1` 列零），保持输出形状仍为 `(N0, H, W)`。请写出修改后的 `x_h`、`x_w` 与 `x_mask`。

**解析**：
1. 引入中心对齐偏移 `pad_h = KH // 2`、`pad_w = KW // 2`：
   ```python
   x_h = h_off + kh - pad_h
   x_w = w_off + kw - pad_w
   ```
2. 此时 `x_h` 与 `x_w` **可能为负数**（例如 `h = 0, kh = 0` 时 `x_h = -1`），因此必须同时检查下界 `>= 0` 与上界 `< H` / `< W`：
   ```python
   x_mask = (
       b_mask[:, None, None]
       & (x_h[None, :, None] >= 0) & (x_h[None, :, None] < H)
       & (x_w[None, None, :] >= 0) & (x_w[None, None, :] < W)
   )
   ```
3. 注意：虽然 `x_off` 在 `x_h < 0` 时可能算出负的指针偏移，但只要对应位置的 `x_mask` 为 `False`，GPU 硬件的 predicated load（条件加载指令）就不会向显存控制器发射该地址的访存请求，而是直接将寄存器目标槽位填为 `other=0.0`，因此完全安全。

{% enddetails %}

{% details 练习 2：推广至带步长（Stride）与空洞（Dilation）的通用 2D 卷积 %}

**问题**：设垂直/水平步长为 $(s_h, s_w)$、空洞率（dilation）为 $(d_h, d_w)$、左上填充为 $(p_h, p_w)$。请写出输出特征图尺寸 $(H_{\text{out}}, W_{\text{out}})$ 以及 `x_h`、`x_w` 与 3D 展平偏移公式。

**解析**：
1. 有效等效卷积核跨度为 $K_H^{\text{eff}} = (K_H - 1) \cdot d_h + 1$，$K_W^{\text{eff}} = (K_W - 1) \cdot d_w + 1$。在双边对称填充 $(p_h, p_w)$ 下，标准 PyTorch 输出尺寸为：

$$H_{\text{out}} = \left\lfloor \frac{H + 2 p_h - d_h (K_H - 1) - 1}{s_h} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W + 2 p_w - d_w (K_W - 1) - 1}{s_w} \right\rfloor + 1$$

2. 对应输出像素 $(h_{\text{out}}, w_{\text{out}})$ 与卷积核位置 $(kh, kw)$ 的输入坐标映射为：

$$x_h = h_{\text{out}} \cdot s_h + kh \cdot d_h - p_h, \qquad x_w = w_{\text{out}} \cdot s_w + kw \cdot d_w - p_w$$

3. 三维展平偏移公式结构完全不变（注意 `z_off` 应使用输出尺寸 `H_OUT, W_OUT`，而 `x_off` 使用输入尺寸 `H, W`）：

$$\text{off}_x = b \cdot (H \cdot W) + x_h \cdot W + x_w, \qquad \text{off}_z = b \cdot (H_{\text{out}} \cdot W_{\text{out}}) + h_{\text{out}} \cdot W_{\text{out}} + w_{\text{out}}$$

4. **硬件洞察**：当 $s_w > 1$ 时，`w_off * s_w` 使相邻元素在 HBM 中的步距变为 $s_w$（跨步访问 Strided Load），合并度下降为原来的 $1 / s_w$；此时在多通道场景下采用 NHWC 布局 + Implicit GEMM 沿连续的 `C_in` 维度合并访存，性能优势会进一步放大。

{% enddetails %}

{% details 练习 3：量化对比显式 im2col 与 Implicit GEMM 的 HBM 访存开销 %}

**问题**：考虑 ResNet-50 典型中间层：$N = 32, C_{\text{in}} = C_{\text{out}} = 256, H = W = 56, K_H = K_W = 3$，精度 FP16（2 字节/元素）。忽略 padding 边界差异，试计算：
1. 原始输入张量 $X$ 的显存大小；
2. 显式 `im2col` 展开矩阵 $X_{\text{col}}$ 的显存大小；
3. 显式 `im2col` 相比 Implicit GEMM 至少多产生了多少字节的 HBM 读写流量？

**解析**：
1. 原始输入 $X$ 大小：

$$32 \times 256 \times 56 \times 56 \times 2\text{ B} = 51{,}380{,}224\text{ B} \approx 49.0\text{ MiB}$$

2. 显式 `im2col` 矩阵 $X_{\text{col}}$ 形状为 $(N \cdot H \cdot W) \times (C_{\text{in}} \cdot K_H \cdot K_W) = 100{,}352 \times 2{,}304$，其显存大小为原始输入的 $K_H \cdot K_W = 9$ 倍：

$$9 \times 49.0\text{ MiB} \approx 441.0\text{ MiB}$$

3. 显式 `im2col` 需要先读一次 $X$（49 MiB）、写出 $X_{\text{col}}$（441 MiB），随后 GEMM 再从 HBM 读入 $X_{\text{col}}$（至少 441 MiB），仅中间物化步骤就多产生了接近 **$882\text{ MiB}$** 的额外 HBM 带宽浪费与 **$441\text{ MiB}$** 的峰值显存占用。Implicit GEMM 通过寄存器内即时坐标反解，将这部分中间显存与写回流量直接归零。

{% enddetails %}
