---
title: GPU Puzzle 7：Blocks 2D（二维网格分块寻址）
---

在 [GPU Puzzle 4](../gpu-p04-map-2d/) 中，我们用单个 2D 线程块覆盖了 $2\times 2$ 矩阵；在 [GPU Puzzle 6](../gpu-p06-blocks/) 中，我们沿着一维轴将数组切分到多个 1D 线程块中。真实深度学习张量（图像特征图、注意力分数矩阵、权重矩阵）既是多维的，又远超单个 Thread Block 的硬件上限（NVIDIA GPU 单块最多 1024 个线程）。

**GPU Puzzle 7（Blocks 2D）** 将上述两条主线合流：使用 **2D Grid $\times$ 2D Block** 的四维层级坐标系覆盖一个超过单块尺寸的二维矩阵，并在两个维度上同时实施越界 Guard 保护。这是通往共享内存分块计算与 [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) 的直接前奏。

---

## 题目规格、张量形状与原版数据流图

### 题目要求

> **Puzzle 7 - Blocks 2D**
>
> Implement the same kernel in 2D. You have fewer threads per block than the size of `a` in both directions.
>
> （在二维空间实现与 Puzzle 1 / Puzzle 6 相同的加 10 映射核函数：将二维方阵 `a` 的每个元素加 10 并写入 `out`。线程块在 $x$、$y$ 两个方向上的线程数均小于矩阵边长。）

### 张量规格与启动配置

| 参数 / 对象 | 数值或表达式 | 维度 / 含义 |
| :--- | :--- | :--- |
| 矩阵边长 `SIZE` | `5` | 通过标量参数 `size` 传入核函数 |
| 输入张量 `a` | `np.ones((5, 5))` | 形状 `(5, 5)`，共 25 个元素（全 1） |
| 输出张量 `out` | `np.zeros((5, 5))` | 形状 `(5, 5)`，期望输出全为 `11.0` |
| 参考规范 `spec` | `map_spec(a) = a + 10` | 逐元素加常数 10 |
| 块内线程布局 `threadsperblock` | `Coord(3, 3)` | `blockDim.x = 3`，`blockDim.y = 3`（每块 9 线程） |
| 网格块布局 `blockspergrid` | `Coord(2, 2)` | `gridDim.x = 2`，`gridDim.y = 2`（共 4 个 Block） |
| 总启动线程槽位 | $(2 \times 3) \times (2 \times 3) = 36$ | 覆盖坐标空间 $[0, 6) \times [0, 6)$ |
| 有效 / 越界线程统计 | 25 活跃 / 11 被 Guard 屏蔽 | 活跃线程占比 $25 / 36 \approx 69.4\%$ |
| 访存目标（Max Per Thread） | `Global Reads = 1`，`Global Writes = 1` | `Shared Reads = 0`，`Shared Writes = 0` |

![GPU Puzzle 7 原版 Chalk 数据流图：顶部为单个 3×3 线程块内的 9 个彩色线程图标（Coord(3, 3)），下方按 2×2 网格排布 Block 0 0、Block 1 0、Block 0 1 与 Block 1 1；每个块各自负责 5×5 输入矩阵 a 到输出矩阵 out 的一块子区域，右侧与底部的越界线程被双维 Guard 屏蔽而不产生连线](/assets/images/gpu/gpu_puzzle_7_blocks_2d_c34_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：如何在 Chalk 数据流图中辨认 2D 边界裁剪</div>

观察原版 SVG 中 4 个 Block 各自的访存连线密度，可以直接读出每个块承担的有效矩阵切片：

- **Block 0 0**（左上）：覆盖 $[0, 3) \times [0, 3)$，9 个线程全部落在 $5\times 5$ 矩阵内部，无任何越界。
- **Block 1 0**（右上）：覆盖 $[3, 6) \times [0, 3)$，$i = 5$ 一列（3 个线程）超出矩阵边界，仅 6 个线程发生读写。
- **Block 0 1**（左下）：覆盖 $[0, 3) \times [3, 6)$，$j = 5$ 一行（3 个线程）超出矩阵边界，仅 6 个线程发生读写。
- **Block 1 1**（右下）：覆盖 $[3, 6) \times [3, 6)$，同时触碰双轴尾边界，$i = 5$ 或 $j = 5$ 的 5 个线程全部静默，仅左上角 $2\times 2 = 4$ 个线程执行读写。

</div>

---

## 原版起始代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cells 14、34–35）的完整规格函数、起始代码与校验入口（未作任何删节）：

```python
def map_spec(a):
    return a + 10


def map_block2D_test(cuda):
    def call(out, a, size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        # FILL ME IN (roughly 4 lines)

    return call


SIZE = 5
out = np.zeros((SIZE, SIZE))
a = np.ones((SIZE, SIZE))

problem = CudaProblem(
    "Blocks 2D",
    map_block2D_test,
    [a],
    out,
    [SIZE],
    threadsperblock=Coord(3, 3),
    blockspergrid=Coord(2, 2),
    spec=map_spec,
)
problem.show()
```

完成填充后执行数值验证：

```python
problem.check()
```

运行 `problem.show()` 后，符号追踪器 `lib.py` 会扫描 `Block 0 0` 中所有线程的最大访存计数，输出的 `Score (Max Per Thread)` 如下：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| `1` | `1` | `0` | `0` |

---

## 硬件坐标映射与数学推导

CUDA 硬件在启动 2D 网格内核时，通过内建只读寄存器向每个线程注入四组非负整数坐标：块索引 `(blockIdx.x, blockIdx.y)`、块尺寸 `(blockDim.x, blockDim.y)` 与块内线程索引 `(threadIdx.x, threadIdx.y)`。下面从第一性原理推导 2D 全局寻址、网格向上取整、双射唯一性以及越界计数。

### 1. 2D 网格启动尺寸的向上取整公式

给定目标二维矩阵尺寸 $(H, W)$ 与线程块尺寸 $(B_x, B_y)$，网格在两个方向上至少需要启动 $(G_x, G_y)$ 个块，才能满足全覆盖不等式：

$$G_x \cdot B_x \ge H, \qquad G_y \cdot B_y \ge W$$

求最小正整数解，得到向下整除表示的向上取整公式：

$$G_x = \left\lceil \frac{H}{B_x} \right\rceil = \left\lfloor \frac{H + B_x - 1}{B_x} \right\rfloor, \qquad G_y = \left\lceil \frac{W}{B_y} \right\rceil = \left\lfloor \frac{W + B_y - 1}{B_y} \right\rfloor$$

代入本题参数 $H = W = 5$、$B_x = B_y = 3$：

$$G_x = \left\lfloor \frac{5 + 3 - 1}{3} \right\rfloor = \left\lfloor \frac{7}{3} \right\rfloor = 2, \qquad G_y = \left\lfloor \frac{5 + 3 - 1}{3} \right\rfloor = 2$$

因此 `blockspergrid = Coord(2, 2)` 恰好是覆盖 $5\times 5$ 矩阵所需的最小网格配置。若只启动 `Coord(1, 1)`，全局坐标最大只到 `(2, 2)`，其余 16 个元素将永远得不到更新。

### 2. 双维全局坐标展开与双射唯一性

将 1D 分块寻址公式独立推广到 $x$、$y$ 两个正交轴：

<div class="formula-card">

<div class="box-label">核心公式：2D Grid × 2D Block 全局坐标与双维 Guard</div>

$$i = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x$$

$$j = \text{blockIdx}.y \cdot \text{blockDim}.y + \text{threadIdx}.y$$

$$\text{Guard 条件：}\quad (0 \le i < H) \land (0 \le j < W)$$

由于硬件保证 $\text{blockIdx} \ge 0$、$\text{threadIdx} \ge 0$，下界 $i \ge 0$ 与 $j \ge 0$ 自动满足；在方阵 $H = W = \text{size}$ 情形下，Guard 简化为 `i < size and j < size`。

</div>

为什么上述公式能确保**无遗漏、无写冲突**？按带余除法唯一性定理（Euclidean Division）：

- 沿 $x$ 轴：$\text{blockIdx}.x \in \{0, \dots, G_x - 1\}$，$\text{threadIdx}.x \in \{0, \dots, B_x - 1\}$。对任意全局坐标 $i \in \{0, \dots, G_x B_x - 1\}$，存在唯一的一对整数：
  $$b_x = \left\lfloor \frac{i}{B_x} \right\rfloor, \qquad t_x = i \bmod B_x$$
  使得 $i = b_x B_x + t_x$ 且 $0 \le t_x < B_x$。
- 沿 $y$ 轴同理，任意 $j \in \{0, \dots, G_y B_y - 1\}$ 唯一对应 $(b_y, t_y) = (\lfloor j / B_y \rfloor,\ j \bmod B_y)$。

由此建立四元组 $(b_x, b_y, t_x, t_y)$ 与二维坐标 $(i, j)$ 之间的**一一双射（Bijection）**：

1. **完备性**：因 $H \le G_x B_x$ 且 $W \le G_y B_y$，矩阵内每个元素 $(i, j) \in [0, H) \times [0, W)$ 至少对应一个线程。
2. **无数据竞争（Race-free）**：每个输出位置 `out[i, j]` 至多被唯一一个线程写入，因此本题不需要原子操作，也不需要线程间同步（`cuda.syncthreads()`）。

### 3. 四块坐标分布与容斥计数推导

将本题 4 个 Block 的全局坐标区间和越界数量逐块展开：

| Block 坐标 `(bx, by)` | 全局 `i` 范围 | 全局 `j` 范围 | 活跃线程数 | 被 Guard 屏蔽线程数 | 越界坐标集合 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Block `(0, 0)`** | $\{0, 1, 2\}$ | $\{0, 1, 2\}$ | $3 \times 3 = 9$ | $0$ | $\varnothing$ |
| **Block `(1, 0)`** | $\{3, 4, \mathbf{5}\}$ | $\{0, 1, 2\}$ | $2 \times 3 = 6$ | $3$ | `(5,0), (5,1), (5,2)` |
| **Block `(0, 1)`** | $\{0, 1, 2\}$ | $\{3, 4, \mathbf{5}\}$ | $3 \times 2 = 6$ | $3$ | `(0,5), (1,5), (2,5)` |
| **Block `(1, 1)`** | $\{3, 4, \mathbf{5}\}$ | $\{3, 4, \mathbf{5}\}$ | $2 \times 2 = 4$ | $5$ | `(5,3), (5,4), (3,5), (4,5), (5,5)` |
| **全网格合计** | $[0, 6)$ | $[0, 6)$ | **$25$** | **$11$** | 共 $11$ 个越界槽位 |

用容斥原理（Inclusion-Exclusion Principle）验证一般尺寸下的越界线程总数：

$$\begin{aligned}
T_{\text{idle}} &= \underbrace{(G_x B_x - H) \cdot G_y B_y}_{\text{满足 } i \ge H \text{ 的线程}} + \underbrace{(G_y B_y - W) \cdot G_x B_x}_{\text{满足 } j \ge W \text{ 的线程}} - \underbrace{(G_x B_x - H)(G_y B_y - W)}_{\text{同时满足 } i \ge H \text{ 且 } j \ge W \text{ 的角部重叠线程}} \\
&= G_x B_x \cdot G_y B_y - H \cdot W
\end{aligned}$$

代入 $G_x B_x = G_y B_y = 6$、$H = W = 5$，得 $T_{\text{idle}} = 6 + 6 - 1 = 11$。角部坐标 `(5, 5)` 同时违反两个边界条件，这正是双维 Guard 必须使用逻辑与 `and` 的几何根源。

---

## 交互实验：观察单轴 Guard 与 2D 分块掩码行为

先在单轴检查器中检验某一维度无法被 `TPB` 整除时的越界截断行为。

**动手提示**：将 `有效张量长度 N` 调至 `5`、`Block 内线程数 TPB` 调至 `6`（对应本题沿单轴的 2 个块 $\times$ 3 线程 $= 6$ 个全局槽位），观察索引 `tid = 5` 如何进入 `GUARD` 状态；再尝试将 `N` 调为 `6`，观察尾部空闲线程彻底消失的对齐状态。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

再将视野扩展到二维网格。虽然下面的模拟器采用 Triton 的块级记号（`pid_0, pid_1` 对应 CUDA 的 `blockIdx.y, blockIdx.x`，每块尺寸固定为 `B0 = 2, B1 = 4`），但二维分块与双轴联合边界裁剪在数学上与 CUDA Blocks 2D 完全同构：

**动手提示**：将 `有效行数 N0` 设为 `3`、`有效列数 N1` 设为 `5`，依次拖动 `Program ID (pid_0, pid_1)` 遍历 `(0, 0) → (0, 1) → (1, 0) → (1, 1)` 四个块，观察：
1. `(0, 0)` 为满载内部块（有效占比 100%）；
2. `(0, 1)` 仅在列轴触发截断，`(1, 0)` 仅在行轴触发截断；
3. `(1, 1)` 同时在行、列两轴触发截断，有效访存占比跌至最低，同时观察行主序线性偏移 `ptr + (g0 * N1 + g1)` 的连续性变化。

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

---

## 进阶硬件洞察：Warp 线性化与行主序合并访存

在 `GPU-Puzzles` 的教学设定中，起始代码给出了 `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`，且方阵是对称的，因此直接写 `out[i, j] = a[i, j] + 10` 即可完全通过符号追踪与数值测试。但在真实 NVIDIA GPU 上编写高性能 2D 内核时，必须看清 **`threadIdx.x/y` 到物理显存地址的映射方向**。

对于 C-contiguous 行主序二维张量 `A`（形状 $M \times N$，元素字节宽度 $S_{\text{elem}}$），元素 `A[row, col]` 的一维字节地址为：

$$\text{addr}(\text{row}, \text{col}) = \text{base\_ptr} + (\text{row} \cdot N + \text{col}) \cdot S_{\text{elem}}$$

而 CUDA 硬件将 2D Block 内的线程打包成 32 线程一组的 Warp 时，遵循 **`threadIdx.x` 变化最快** 的线性化规则：

$$\text{tid}_{\text{linear}} = \text{threadIdx}.y \cdot \text{blockDim}.x + \text{threadIdx}.x$$

因此，同一 Warp 中相邻的两个线程（$\Delta t_x = 1, \Delta t_y = 0$）发起显存请求时，会出现两种截然不同的带宽表现：

| 索引映射方式 | 相邻线程访问的元素 | 物理地址步长 $\Delta\text{addr}$ | HBM 访存合并（Coalescing）质量 |
| :--- | :--- | :--- | :--- |
| **`i`（`.x`）作行，`j`（`.y`）作列**：`a[i, j]` | `a[i, j]` 与 `a[i + 1, j]` | $N \cdot S_{\text{elem}}$（跨行跳跃） | **非合并访存**：当 $N$ 较大时，同 Warp 线程命中不同 128 B 缓存行，带宽利用率骤降 |
| **`row`（`.y`）作行，`col`（`.x`）作列**：`a[row, col]` | `a[row, col]` 与 `a[row, col + 1]` | $1 \cdot S_{\text{elem}}$（地址紧邻） | **完全合并访存**：同 Warp 32 个 FP32 线程合并为单次 128 B 内存事务，跑满 HBM 带宽 |

<div class="takeaway">

**工程准则**：在 `GPU-Puzzles` 中遵循起始代码的 `i`（`.x`）与 `j`（`.y`）约定以对齐教学图解；在真实 CUDA C++ / Numba 生产内核中处理行主序矩阵时，务必将 **`threadIdx.x` 绑定到最内层连续维度（列维 `col`）**，将 `threadIdx.y` 绑定到外层维度（行维 `row`）。在 Triton 轨道的 [Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) 中，你会看到类似的维度约定：`N0 / B0` 对应最内层连续列维，`N1 / B1` 对应外层行维。

</div>

---

## 完整参考题解与逐行剖析

建议先自行补全 `map_block2D_test` 并对照 `problem.show()` 的连线图验证，再展开参考答案核对细节。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现（Verified Solution）

```python
def map_block2D_test(cuda):
    def call(out, a, size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        if i < size and j < size:
            out[i, j] = a[i, j] + 10

    return call
```

### 逐行机制剖析

1. **`i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`**
   计算当前线程沿 $x$ 轴的全局坐标。在 `blockspergrid = Coord(2, 2)`、`threadsperblock = Coord(3, 3)` 下，$i$ 的取值覆盖 $\{0, 1, 2, 3, 4, 5\}$。
2. **`j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y`**
   对称计算沿 $y$ 轴的全局坐标，$j$ 的取值同样覆盖 $\{0, 1, 2, 3, 4, 5\}$。注意此处必须成对使用 `.y` 维度的 `blockIdx.y`、`blockDim.y` 与 `threadIdx.y`，不可混用 `.x` 维度。
3. **`if i < size and j < size:`**
   双维联合边界守卫。只有当两个坐标同时严格小于 `size`（即 $0 \le i < 5$ 且 $0 \le j < 5$）时，才放行后续全局内存读写。其余 11 个尾部线程在条件评估后直接返回，不产生任何 HBM 事务。
   （等价的嵌套写法为 `if i < size:` 内再写 `if j < size:`，编译为 PTX 谓词指令后完全等价，单行 `and` 写法更简洁清晰。）
4. **`out[i, j] = a[i, j] + 10`**
   每个活跃线程执行恰好 **1 次 Global Read**（读取 `a[i, j]`）与 **1 次 Global Write**（写入 `out[i, j]`）。在真实硬件上，常数 `+ 10` 在寄存器中完成；在 `lib.py` 的符号追踪模式下，`Scalar.__add__(10)` 生成 `ScalarHistory("id", [Scalar(("a", i, j))])`，从而在 Chalk 图中绘制出从 `a[i, j]` 到 `out[i, j]` 的单条彩色数据流连线。

### 非方阵通用推广写法

若矩阵形状为一般的 $(H, W)$（由参数 `height, width` 传入）并考虑生产级行主序合并访存，标准模板为：

```python
def call(out, a, height, width) -> None:
    col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if row < height and col < width:
        out[row, col] = a[row, col] + 10
```

此时启动网格配置为 `blockspergrid = ((width + bx - 1) // bx, (height + by - 1) // by)`。

</details>

---

## 常见错误、陷阱与工程排查清单

在 2D 分块内核开发中，以下 5 类 Bug 出现频率最高，其中部分错误在方阵或小测试集上极具隐蔽性：

| 错误类型 | 典型错误代码 | 底层后果与症状 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. 漏检单个维度越界** | `if i < size:`（漏掉 `j < size`） | `Block 0 1` 和 `Block 1 1` 中 `j = 5` 的线程越界读写；在 `lib.py` 中触发 `IndexError: index 5 is out of bounds for axis 1 with size 5`，在真实 GPU 上造成非法显存访问或静默踩踏相邻内存 | 必须双维联合判断：`if i < size and j < size:` |
| **2. 误用逻辑或 `or`** | `if i < size or j < size:` | 仅拦截右下角 `(5, 5)` 一个线程；`Block 1 0` 的 `(5, 0..2)` 与 `Block 0 1` 的 `(0..2, 5)` 全部穿透 Guard 越界崩溃 | 越界防线要求所有维度**同时合法**，必须用 `and` |
| **3. 混用 `blockDim` 与 `gridDim` / 错配轴** | `j = blockIdx.y * blockDim.x + threadIdx.y` 或乘以 `gridDim.y` | 在正方形块 `Coord(3, 3)` 下因 `blockDim.x == blockDim.y == 3` 会侥幸通过测试！一旦换成非正方形块（如 `Coord(32, 8)`）立即产生坐标重叠（数据竞争）与行漏算 | 严格按轴配对：`blockIdx.y * blockDim.y + threadIdx.y` |
| **4. 误用局部坐标替代全局坐标** | `out[cuda.threadIdx.x, cuda.threadIdx.y] = ...` | 4 个 Block 反复覆盖左上角 `3×3` 区域，不仅 `i >= 3` 或 `j >= 3` 的 16 个元素始终为 `0`，还会引发跨 Block 写入竞态（Race Condition） | 全局内存读写必须使用全局坐标 `(i, j)`；局部坐标仅用于下一章的 Shared Memory 索引 |
| **5. 提前误加带分歧的 `syncthreads()`** | 在 `if i < size and j < size:` 内调用 `cuda.syncthreads()` | 本题无共享内存交互，无需同步；若在后续题目（如 [GPU Puzzle 8](../gpu-p08-shared/)）把 `syncthreads()` 放进尾块存在越界线程的 `if` 分支里，真实 GPU 上会导致尾块永久死锁（Deadlock） | 无跨线程通信不调用 `syncthreads()`；有同步需求时，屏障必须位于所有线程共同到达的统一控制流路径上 |

---

## 工程自检问答

{% details 自检 1：如果将测试矩阵改为非方阵 shape = (10, 7)，线程块保持 threadsperblock = Coord(4, 3)（x 维 4 线程，y 维 3 线程），且按 row = y, col = x 映射，最少需要多大的 blockspergrid？总共有多少个线程被 Guard 屏蔽？ %}

1. **网格尺寸计算**：
   - `x` 轴映射到列维 `width = 7`，每块宽度 $B_x = 4$：
     $$G_x = \left\lceil \frac{7}{4} \right\rceil = \left\lfloor \frac{7 + 4 - 1}{4} \right\rfloor = 2$$
   - `y` 轴映射到行维 `height = 10`，每块高度 $B_y = 3$：
     $$G_y = \left\lceil \frac{10}{3} \right\rceil = \left\lfloor \frac{10 + 3 - 1}{3} \right\rfloor = 4$$
   - 因此最少需要 `blockspergrid = Coord(2, 4)`，共启动 $2 \times 4 = 8$ 个 Block。
2. **越界线程统计**：
   - 覆盖总槽位数：$(G_x B_x) \times (G_y B_y) = (2 \times 4) \times (4 \times 3) = 8 \times 12 = 96$。
   - 有效元素数：$10 \times 7 = 70$。
   - 被 Guard 屏蔽线程数：$T_{\text{idle}} = 96 - 70 = 26$ 个。

{% enddetails %}

{% details 自检 2：在 GPU Puzzle 7 中，如果把 threadsperblock 从 Coord(3, 3) 改成 Coord(2, 2)，blockspergrid 至少需要改成多少？对单线程访存得分（Score）有无影响？ %}

1. **最小网格尺寸**：
   $$G_x = \left\lceil \frac{5}{2} \right\rceil = 3, \qquad G_y = \left\lceil \frac{5}{2} \right\rceil = 3$$
   需要 `blockspergrid = Coord(3, 3)`，共 9 个 Block、$9 \times 4 = 36$ 个线程槽位（与 `2×2` 网格配 `3×3` 块的总槽位数恰好同为 36，同样是 25 活跃 / 11 越界）。
2. **对单线程 Score 的影响**：
   没有影响。`Block 0 0` 中每个活跃线程依然只执行 `1` 次 Global Read 和 `1` 次 Global Write，`Shared Reads / Writes` 仍为 `0`。但在真实 NVIDIA GPU 上，`2×2 = 4` 或 `3×3 = 9` 线程的 Block 都远小于单个 Warp 的 32 线程粒度，会造成严重的 Warp 通道浪费；生产环境通常选择总线程数为 32 倍数的 2D 块（例如 `16×16 = 256` 或 `32×8 = 256`）。

{% enddetails %}

{% details 自检 3：为什么在 GPU Puzzle 7 中不同 Block 之间不会产生数据竞争，也不需要任何同步机制？什么情况下才必须引入 Shared Memory 与 syncthreads()？ %}

1. **Puzzle 7 无竞争的原因**：
   映射算子 `out[i, j] = a[i, j] + 10` 是纯逐元素（Pointwise）运算——输出位置 `(i, j)` 仅依赖同一坐标的输入 `a[i, j]`，输入与输出分属两块独立缓冲区，且全局坐标映射 $(b_x, b_y, t_x, t_y) \mapsto (i, j)$ 是单射，任意两个线程写入的物理地址严格互不相交。
2. **何时必须引入 Shared Memory 与 `syncthreads()`**：
   当单个输出元素依赖**多个输入元素**，且相邻线程需要**重复读取同一批输入元素**（如 [GPU Puzzle 9：Pooling](../gpu-p09-pooling/) 的滑动窗口、[GPU Puzzle 11：1D Conv](../gpu-p11-conv1d/) 的卷积核滑窗、[GPU Puzzle 14：MatMul](../gpu-p14-matmul/) 的行列内积），或线程间需要协作汇总中间结果（如规约与前缀和）时，就需要先将全局显存分片协作载入片上 Shared Memory，并通过 `cuda.syncthreads()` 确保全部线程写入完成后再读取，从而将全局 HBM 访存量压缩一个数量级。下一章 [GPU Puzzle 8：Shared Memory](../gpu-p08-shared/) 正是这一机制的最小演练。

{% enddetails %}

---

## 知识衔接

- **上一步回顾**：[GPU Puzzle 6：Blocks（1D 线程块全局寻址）](../gpu-p06-blocks/)（一维多块坐标基础）与 [GPU Puzzle 4：Map 2D](../gpu-p04-map-2d/)（单块二维线程索引）。
- **下一步推进**：[GPU Puzzle 8：Shared Memory（片上共享内存与同步）](../gpu-p08-shared/)——引入 `cuda.shared.array` 与 `cuda.syncthreads()`，首次跨越纯全局显存直读直写的边界。
- **Triton 块级对照**：[Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/)——对比 CUDA 的标量坐标 + `if` 守卫与 Triton 的 2D `tl.program_id(0/1)` + 向量化 `&` 掩码。
