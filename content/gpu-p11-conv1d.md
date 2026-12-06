---
title: GPU Puzzle 11：1D Convolution（光晕边界与一维卷积）
---

在 [GPU Puzzle 9：Pooling](../gpu-p09-pooling/) 中，滑动窗口完全落在单个 Thread Block 内部，所有相邻元素都已由同块线程载入 Shared Memory。一旦输入长度超过单块线程数 `TPB`、必须切分为多个 Block 并行处理，位于每个 Block 右边界的线程就会向右越过块边界访问下一个 Block 的数据——这部分跨块重叠区域在 GPU 编程中称为 **Halo（光晕区）**。

**GPU Puzzle 11（1D Convolution）** 要求在多块并行场景下，用片上共享内存同时缓存输入切片、右侧 Halo 光晕区与卷积核权重，并将每线程全局显存访存严格压低至 **2 次读取、1 次写入**。

## 题目规格、张量形状与原版数据流图

### 题目要求

> **Puzzle 11 - 1D Convolution**
>
> Implement a kernel that computes a 1D convolution between `a` and `b` and stores it in `out`. You need to handle the general case. You only need 2 global reads and 1 global write per thread.
>
> （实现一个计算向量 `a` 与卷积核 `b` 一维卷积并写入 `out` 的核函数。核函数必须支持跨多块的一般情形，且每个线程最多只需要 2 次全局内存读与 1 次全局内存写。）

### 数学定义与双测试用例规格

对照参考规范 `conv_spec(a, b)`，设输入信号 $a \in \mathbb{R}^{N}$（长度 $N = \text{a\_size}$）、卷积核 $b \in \mathbb{R}^{K}$（长度 $K = \text{b\_size} \le \text{MAX\_CONV}$），输出向量 $\text{out} \in \mathbb{R}^{N}$ 在位置 $i \in \{0, 1, \dots, N - 1\}$ 上的精确定义为：

$$\text{out}[i] = \sum_{\substack{0 \le j < K \\ i + j < N}} a[i + j] \cdot b[j] = \sum_{j = 0}^{\min(K - 1,\, N - 1 - i)} a[i + j] \cdot b[j]$$

> **术语辨析（互相关 vs 严格数学卷积）**：经典信号处理中的离散卷积会先翻转核序列（计算 $\sum_j a[i - j] b[j]$）；深度学习框架（如 PyTorch `nn.Conv1d`）与本题遵循同一约定，不翻转核 `b`，实际执行的是**右端零填充的一维互相关（1D Cross-Correlation）**——当 $i + j \ge N$ 时，等价于视 $a[i + j] = 0$。

原版 Notebook 为本题设置了两档递增测试（Test 1 单块检验基础逻辑与右端截断，Test 2 双块检验跨块 Halo 加载与尾块越界）：

| 配置项 | Test 1：`1D Conv (Simple)` | Test 2：`1D Conv (Full)` | 工程验证重点 |
| :--- | :--- | :--- | :--- |
| **输入向量 `a`** | `np.arange(6)`，形状 `(6,)` | `np.arange(15)`，形状 `(15,)` | 值为 $[0, 1, \dots, N-1]$ |
| **卷积核 `b`** | `np.arange(3)`，形状 `(3,)` | `np.arange(4)`，形状 `(4,)` | 值为 $[0, 1, \dots, K-1]$ |
| **输出向量 `out`** | `np.zeros(6)`，形状 `(6,)` | `np.zeros(15)`，形状 `(15,)` | 与 `a` 等长 |
| **共享内存编译常量** | `TPB = 8`，`MAX_CONV = 4`，`TPB_MAX_CONV = 12` | 同左 | `shared_a` 长度 12，`shared_b` 长度 4 |
| **网格块数 `blockspergrid`** | `Coord(1, 1)`（1 个 Block） | `Coord(2, 1)`（2 个 Block） | 注意 `CudaProblem` 位置参数顺序：先 Grid 后 Block |
| **每块线程数 `threadsperblock`** | `Coord(8, 1)` | `Coord(8, 1)` | 总启动线程数分别为 $8$ 与 $16$ |
| **有效线程 / 越界空闲线程** | $6$ 活跃 / $2$ 空闲（`tid = 6, 7`） | $15$ 活跃 / $1$ 空闲（`Block 1` 的 `tid = 7`） | 检验尾块 Guard 与无条件 `syncthreads()` |
| **跨块 Halo 需求元素数** | $0$（仅 1 个 Block，右端直接截断） | `Block 0` 需借用 `a[8], a[9], a[10]`（共 $K - 1 = 3$ 个） | 检验 `Block 0` 尾部 `i = 5, 6, 7` 是否正确跨块读取 |
| **期望输出 `conv_spec(a, b)`** | `[5, 8, 11, 14, 5, 0]` | `[14, 20, 26, 32, 38, 44, 50, 56, 62, 68, 74, 80, 41, 14, 0]` | 逐位对照下方边界展开 |
| **目标访存计分（Max Per Thread）** | `GR <= 2`, `GW = 1`, `SR <= 6`, `SW <= 2` | `GR <= 2`, `GW = 1`, `SR <= 8`, `SW <= 2` | 严守 2 次全局读 + 1 次全局写上限 |

**关键边界点手算验算**：
- **Test 1 右端截断**（`a = [0,1,2,3,4,5]`，`b = [0,1,2]`）：
  - $\text{out}[0] = 0\cdot 0 + 1\cdot 1 + 2\cdot 2 = 5$
  - $\text{out}[4] = 4\cdot 0 + 5\cdot 1 = 5$（$j=2$ 时 $4+2=6 \not< 6$ 被截断）
  - $\text{out}[5] = 5\cdot 0 = 0$（$j=1, 2$ 均越界截断）
- **Test 2 跨块接缝与尾端截断**（`a = [0..14]`，`b = [0,1,2,3]`）：
  - `Block 0` 最右线程 $i = 7$（`local_i = 7`）：$\text{out}[7] = a[7]\cdot 0 + a[8]\cdot 1 + a[9]\cdot 2 + a[10]\cdot 3 = 0 + 8 + 18 + 30 = 56$，其中 `a[8], a[9], a[10]` 全部位于 `Block 1` 的领地内！
  - `Block 1` 末尾三元素：$\text{out}[12] = 12\cdot 0 + 13\cdot 1 + 14\cdot 2 = 41$，$\text{out}[13] = 13\cdot 0 + 14\cdot 1 = 14$，$\text{out}[14] = 14\cdot 0 = 0$。

![GPU Puzzle 11 Test 1 原始 Chalk 启动示意图（1D Conv Simple）：顶部为单块 8 个彩色线程图标（TPB = 8），下方 Block 0 0 内部展示长度为 6 的输入向量 a、长度为 3 的卷积核 b 以及长度为 6 的输出向量 out，尚未连线表示共享内存数组与核函数逻辑待补全](/assets/images/gpu/gpu_puzzle_11_1d_convolution_c50_1.svg)

![GPU Puzzle 11 Test 2 原始 Chalk 启动示意图（1D Conv Full）：顶部为单块 8 个线程图标（TPB = 8），下方并排展示 Block 0 0 与 Block 1 0 两个独立线程块，每个块均共享访问长度为 15 的全局向量 a、长度为 4 的卷积核 b 与长度为 15 的输出向量 out；Block 0 0 计算 out[5..7] 时必须跨块预加载 a[8..10] 作为右侧 Halo 光晕](/assets/images/gpu/gpu_puzzle_11_1d_convolution_c53_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：为什么 Test 1 通过不代表核函数正确？</div>

对比两张原始示意图可以立即发现本题的设计陷阱：

1. **Test 1（单块）完全掩盖了 Halo 缺失 Bug**：当 `blockspergrid = Coord(1, 1)` 且 `SIZE = 6 <= TPB = 8` 时，整个输入 `a[0..5]` 一次性装入 `shared_a[0..5]`，不存在任何位于下标 `TPB` 及之后的合法元素。即使完全不加载 Halo，Test 1 也能 100% 通过。
2. **Test 2（双块）精准暴露跨块接缝与读预算**：在 `Block 0 0` 中，`local_i = 5, 6, 7` 分别需要读取 `shared_a[8]`、`shared_a[8..9]` 与 `shared_a[8..10]`；同时 `lib.py` 的 `score()` 函数按 `Block 0 0` 中单个线程的**最大访存次数**计分，如果同一批线程既加载 `b` 又加载 Halo，`Global Reads` 会瞬间飙升至 `3`，打破题目限制。

</div>

## 原版起步代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cells 49–54）的完整代码，未删节任何定义与测试配置：

```python
def conv_spec(a, b):
    out = np.zeros(*a.shape)
    len = b.shape[0]
    for i in range(a.shape[0]):
        out[i] = sum([a[i + j] * b[j] for j in range(len) if i + j < a.shape[0]])
    return out


MAX_CONV = 4
TPB = 8
TPB_MAX_CONV = TPB + MAX_CONV
def conv_test(cuda):
    def call(out, a, b, a_size, b_size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        # FILL ME IN (roughly 17 lines)

    return call


# Test 1

SIZE = 6
CONV = 3
out = np.zeros(SIZE)
a = np.arange(SIZE)
b = np.arange(CONV)
problem = CudaProblem(
    "1D Conv (Simple)",
    conv_test,
    [a, b],
    out,
    [SIZE, CONV],
    Coord(1, 1),
    Coord(TPB, 1),
    spec=conv_spec,
)
problem.show()
```

```python
problem.check()
```

Test 2 完整启动与校验单元：

```python
out = np.zeros(15)
a = np.arange(15)
b = np.arange(4)
problem = CudaProblem(
    "1D Conv (Full)",
    conv_test,
    [a, b],
    out,
    [15, 4],
    Coord(2, 1),
    Coord(TPB, 1),
    spec=conv_spec,
)
problem.show()
```

```python
problem.check()
```

> **脚手架参数细节提示**：在 `lib.py` 中，`CudaProblem` 的构造函数签名为 `CudaProblem(name, fn, inputs, out, args=(), blockspergrid=Coord(1, 1), threadsperblock=Coord(1, 1), spec=None)`。本题调用时省略了关键字参数名，因此第 6 个实参 `Coord(1, 1)` / `Coord(2, 1)` 为 **`blockspergrid`**，第 7 个实参 `Coord(TPB, 1)` 为 **`threadsperblock`**。

## 硬件机制、光晕边界与访存下界数学推导

### 1. 为什么必须用 Shared Memory？HBM 带宽压缩推导

假设不借助共享内存，让每个线程直接在全局显存（HBM）上执行滑动点积循环 `for j in range(b_size): acc += a[i + j] * b[j]`：

- 每个有效线程对 `a` 发起至多 $K$ 次全局读、对 `b` 发起至多 $K$ 次全局读，单线程高达 **$2K$ 次 Global Reads**。
- 一个满载 Thread Block（含 $B = \text{TPB}$ 个线程）对全局内存的总读取次数为：
  $$R_{\text{naive}}(B, K) = 2 B K$$
- 然而，这些读取存在极高的数据重用度：相邻线程 $i$ 与 $i+1$ 的滑动窗口 $[i, i+K-1]$ 与 $[i+1, i+K]$ 重叠了 $K - 1$ 个元素；且全块 $B$ 个线程共享完全相同的 $K$ 个卷积核权重 `b[0..K-1]`。

若先让全块线程协作将所需数据一次性搬入片上 **Shared Memory（SRAM，访问延迟约 20–30 周期，对比 HBM 约 300–500 周期）**，整个 Block 只需从全局内存读取：
1. **输入 `a` 的主体切片（Main Tile）**：$B$ 个元素；
2. **输入 `a` 的右侧光晕区（Right Halo）**：$K - 1$ 个元素；
3. **卷积核权重 `b`**：$K$ 个元素。

<div class="formula-card">

<div class="box-label">核心推导：Halo 几何尺寸与全局显存读取压缩比</div>

设当前线程块编号为 $b = \text{blockIdx}.x$，块尺寸为 $B = \text{blockDim}.x = \text{TPB}$，块起始全局下标为：

$$\text{base}_b = b \cdot B$$

该块内线程覆盖的输出下标集合为 $i \in [\text{base}_b,\; \text{base}_b + B - 1]$。在每个位置 $i$ 上，内层循环访问 `a[i + j]`（$0 \le j \le K - 1$），因此该块对数组 `a` 的全局下标访问包络（Envelope）为：

$$i_{\min}(b) = \text{base}_b + 0 = \text{base}_b$$

$$i_{\max}(b) = (\text{base}_b + B - 1) + (K - 1) = \text{base}_b + B + K - 2$$

整个块在 `a` 上需要缓存的连续元素总数为：

$$L_a(B, K) = i_{\max}(b) - i_{\min}(b) + 1 = B + K - 1$$

将其沿块边界切分为两段连续区间：

- **主体切片（Main Tile）**：局部下标 $u \in [0,\; B - 1]$，映射全局地址 $\text{base}_b + u$，共 $B$ 个元素；
- **右侧光晕区（Right Halo）**：局部下标 $u \in [B,\; B + K - 2]$，令光晕偏移 $h = u - B \in [0,\; K - 2]$，映射全局地址 $\text{base}_b + B + h$，共 $K - 1$ 个元素。

由此，单个满载 Block 的总全局显存读取次数从 $2 B K$ 骤降为：

$$R_{\text{tiled}}(B, K) = \underbrace{B}_{\text{Main Tile}} + \underbrace{(K - 1)}_{\text{Right Halo}} + \underbrace{K}_{\text{Kernel } b} = B + 2K - 1$$

定义**全局显存读取压缩倍率** $\eta(B, K)$：

$$\eta(B, K) = \frac{R_{\text{naive}}(B, K)}{R_{\text{tiled}}(B, K)} = \frac{2 B K}{B + 2K - 1} = \frac{2K}{1 + \dfrac{2K - 1}{B}}$$

代入具体参数观察尺度演化：
- **本题 Test 2**（$B = 8, K = 4$）：$R_{\text{naive}} = 64$，$R_{\text{tiled}} = 8 + 3 + 4 = 15$，$\eta(8, 4) = \dfrac{64}{15} \approx 4.27\times$；
- **典型生产配置**（$B = 256, K = 7$）：$R_{\text{naive}} = 3584$，$R_{\text{tiled}} = 269$，$\eta(256, 7) \approx 13.32\times$；
- **渐近极限**（当 $B \gg K$ 时）：$\lim_{B \to \infty} \eta(B, K) = 2K$，每个输入元素与核权重均摊后的全局读取趋近于 $1$ 次。

</div>

### 2. 为什么起步代码定义 `TPB_MAX_CONV = TPB + MAX_CONV`？

CUDA 的静态共享内存 `cuda.shared.array(shape, dtype)` 必须在**编译期确定大小**，不能使用运行时标量参数 `b_size`（编译器需要据此为每个 SM 计算每个 Block 占用的共享内存字节数与驻留块数 Occupancy）。

由上式可知，合法卷积核 $K \le \text{MAX\_CONV}$ 最多只需要 $B + \text{MAX\_CONV} - 1 = 8 + 4 - 1 = 11$ 个槽位。原题定义 `TPB_MAX_CONV = TPB + MAX_CONV = 12` 与 `MAX_CONV = 4`，以极小的 1 槽位（4 字节）冗余换取简洁统一的常量声明：

- `shared_a = cuda.shared.array(TPB_MAX_CONV, numba.float32)`（12 个 `float32`，48 B）
- `shared_b = cuda.shared.array(MAX_CONV, numba.float32)`（4 个 `float32`，16 B）

### 3. 严格 2 次全局读的线程分工定理（消除 3-Read 瓶颈）

这是本题最容易写错、也最能体现 GPU 负载均衡思维的关键一步。

一个 Block 需要完成三批全局内存读取任务：
1. **任务 A（主切片）**：$B$ 个元素 `a[base + 0 .. base + B - 1]`，天然由全块 $B$ 个线程按 `local_i` 一对一读取——此时**每个线程已消耗 1 次全局读**。
2. **任务 B（卷积核）**：$K$ 个元素 `b[0 .. K - 1]`。
3. **任务 C（右侧 Halo）**：$K - 1$ 个元素 `a[base + B + 0 .. base + B + K - 2]`。

若采用最直觉的**重叠分工**（让 `local_i < b_size` 加载 `b`，同时又让 `local_i < b_size - 1` 加载 Halo）：
- 在 Test 2（`b_size = 4`）中，`local_i = 0, 1, 2` 这三个线程同时承担任务 A、B、C，单个线程的 `Global Reads` 变成 **$1 + 1 + 1 = 3$**，而 `local_i = 4, 5, 6, 7` 却只做了 1 次全局读！这不仅违反题目 **2 global reads per thread** 的要求，在真实硬件上还造成了同一个 Warp 内的访存负载不均。

<div class="formula-card">

<div class="box-label">定理：互斥线程分工条件与合并访存构造</div>

因为任务 A 已消耗全块每线程 $1$ 次全局读，要使全块**任意线程的总全局读严格不超过 $2$ 次**，当且仅当任务 B（$K$ 项）与任务 C（$K - 1$ 项）能分配给两个**互不相交**的线程子集 $S_b, S_{\text{halo}} \subseteq \{0, 1, \dots, B - 1\}$，即满足抽屉原理约束：

$$|S_b| + |S_{\text{halo}}| = K + (K - 1) = 2K - 1 \le B \iff K \le \left\lfloor \frac{B + 1}{2} \right\rfloor$$

检验本题约束：$B = \text{TPB} = 8$，$K \le \text{MAX\_CONV} = 4$：

$$2K - 1 \le 2 \times 4 - 1 = 7 \le 8 = B$$

约束恒成立，且至少富余 1 个线程！构造如下**紧邻互斥分工方案**：

- **前 $K$ 个线程**（$S_b = \{0, 1, \dots, K - 1\}$，即 `if local_i < b_size:`）：
  加载卷积核 `shared_b[local_i] = b[local_i]`；
- **紧随其后的 $K - 1$ 个线程**（$S_{\text{halo}} = \{K, K + 1, \dots, 2K - 2\}$，在 `else:` 分支中令 `h = local_i - b_size`，满足 `h < b_size - 1`）：
  加载右侧 Halo `shared_a[TPB + h] = a[block_base + TPB + h]`（前提为全局下标 `block_base + TPB + h < a_size`）。

验证**合并访存（Memory Coalescing）与无 Bank Conflict** 性质：
1. $S_b$ 内线程编号连续（$0, 1, \dots, K - 1$），全局地址步长为 $1$，共享内存写地址步长为 $1$；
2. $S_{\text{halo}}$ 内线程编号连续（$K, K + 1, \dots, 2K - 2$），对应的 `h = 0, 1, ..., K - 2` 连续递增，全局读地址 `a[block_base + TPB + h]` 步长为 $1$，共享内存写地址 `shared_a[TPB + h]` 步长为 $1$；
3. $S_b \cap S_{\text{halo}} = \varnothing$，因此全块每个线程满足：
   $$\text{Global Reads}(t) \le 2, \qquad \text{Shared Writes}(t) \le 2, \qquad \text{Global Writes}(t) \le 1$$

</div>

### 4. Test 2 全网格 16 线程完整执行追踪表

将 `SIZE = 15`、`CONV = 4`、`TPB = 8`、`blockspergrid = Coord(2, 1)` 代入上述互斥分工方案，两个 Block 全部 16 个线程在三个阶段的精确行为如下：

| Block | `local_i` | 全局 `i` | 阶段 1：主 Tile 加载 | 阶段 2：互斥辅助加载（`b` 或 Halo） | 同步后阶段 3：有效累加项 | `out[i]` | `(GR, GW, SR, SW)` |
| :---: | :---: | :---: | :--- | :--- | :--- | :---: | :---: |
| `0` | `0` | `0` | `sa[0] = a[0]` | `sb[0] = b[0]` | `sa[0..3] · sb[0..3]` | `14` | `(2, 1, 8, 2)` |
| `0` | `1` | `1` | `sa[1] = a[1]` | `sb[1] = b[1]` | `sa[1..4] · sb[0..3]` | `20` | `(2, 1, 8, 2)` |
| `0` | `2` | `2` | `sa[2] = a[2]` | `sb[2] = b[2]` | `sa[2..5] · sb[0..3]` | `26` | `(2, 1, 8, 2)` |
| `0` | `3` | `3` | `sa[3] = a[3]` | `sb[3] = b[3]` | `sa[3..6] · sb[0..3]` | `32` | `(2, 1, 8, 2)` |
| `0` | `4` | `4` | `sa[4] = a[4]` | `sa[8] = a[8]`（`h=0`） | `sa[4..7] · sb[0..3]` | `38` | `(2, 1, 8, 2)` |
| `0` | `5` | `5` | `sa[5] = a[5]` | `sa[9] = a[9]`（`h=1`） | `sa[5..8] · sb[0..3]` | `44` | `(2, 1, 8, 2)` |
| `0` | `6` | `6` | `sa[6] = a[6]` | `sa[10] = a[10]`（`h=2`） | `sa[6..9] · sb[0..3]` | `50` | `(2, 1, 8, 2)` |
| `0` | `7` | `7` | `sa[7] = a[7]` | 空闲（`h=3` 不满足 `< 3`） | `sa[7..10] · sb[0..3]` | `56` | `(1, 1, 8, 1)` |
| `1` | `0` | `8` | `sa[0] = a[8]` | `sb[0] = b[0]` | `sa[0..3] · sb[0..3]` | `62` | `(2, 1, 8, 2)` |
| `1` | `1` | `9` | `sa[1] = a[9]` | `sb[1] = b[1]` | `sa[1..4] · sb[0..3]` | `68` | `(2, 1, 8, 2)` |
| `1` | `2` | `10` | `sa[2] = a[10]` | `sb[2] = b[2]` | `sa[2..5] · sb[0..3]` | `74` | `(2, 1, 8, 2)` |
| `1` | `3` | `11` | `sa[3] = a[11]` | `sb[3] = b[3]` | `sa[3..6] · sb[0..3]` | `80` | `(2, 1, 8, 2)` |
| `1` | `4` | `12` | `sa[4] = a[12]` | 拦截（`16 >= 15`） | `sa[4..6] · sb[0..2]` | `41` | `(1, 1, 6, 1)` |
| `1` | `5` | `13` | `sa[5] = a[13]` | 拦截（`17 >= 15`） | `sa[5..6] · sb[0..1]` | `14` | `(1, 1, 4, 1)` |
| `1` | `6` | `14` | `sa[6] = a[14]` | 拦截（`18 >= 15`） | `sa[6] · sb[0]` | `0` | `(1, 1, 2, 1)` |
| `1` | `7` | `15` | 拦截（`15 >= 15`） | 空闲（`h=3`） | 拦截（`i >= 15`），但参与 `syncthreads()` | — | `(0, 0, 0, 0)` |

表中清晰展现了多块卷积的三个并发协作机制：
1. `Block 0` 的 `local_i = 4, 5, 6` 负责把 `a[8], a[9], a[10]` 搬入 `Block 0` 私有的 `shared_a[8..10]`，随后 `cuda.syncthreads()` 确保 `local_i = 5, 6, 7` 在读取这些光晕元素前数据已完全落盘；
2. `Block 1` 的 `local_i = 0..3` 独立把 `b[0..3]` 加载到 `Block 1` 自己的 `shared_b[0..3]`（不同 Block 之间**不共享** Shared Memory）；
3. `Block 1` 的 `local_i = 7` 尽管在数据加载与计算阶段全部被 Guard 拦截，仍无条件抵达 `cuda.syncthreads()`，避免尾块死锁。

### 5. 交互实验：观察线程块满载、尾块 Guard 与辅助加载分工

使用下方交互模拟器对应本题各阶段的线程掩码行为：

- **模拟 Test 1 单块主切片（`TPB = 8`, `N = 6`）**：观察 `tid = 0..5` 加载 `a[0..5]`，`tid = 6, 7` 进入 `GUARD` 拦截状态——切记这两个空闲线程**仍必须执行 `cuda.syncthreads()`**。
- **模拟 Test 2 尾块 `Block 1` 主切片（`TPB = 8`, `N = 7`）**：`Block 1` 基址为 $8$，剩余有效元素为 $15 - 8 = 7$，仅末尾 `tid = 7`（全局 `i = 15`）被屏蔽。
- **模拟卷积核加载分工（`TPB = 8`, `N = 4`）**：`N = 4` 对应 `b_size = 4` 时，前 4 个活跃线程（`tid = 0..3`）负责加载 `shared_b`，而处于 `GUARD` 状态的后 4 个线程（`tid = 4..7`）恰好可用于互斥承接右侧 $K - 1 = 3$ 个 Halo 光晕元素，实现全块每线程 $\le 2$ 次全局读。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

### 6. 边界处理策略对比：内循环 Guard vs 显式零填充

在计算卷积累加和 $\sum_{j} \text{shared\_a}[\text{local\_i} + j] \cdot \text{shared\_b}[j]$ 时，处理右边界 $i + j \ge \text{a\_size}$ 有两种常见工程写法：

| 策略 | 核心实现逻辑 | 优点 | 缺点与硬件风险 |
| :--- | :--- | :--- | :--- |
| **内循环条件守卫**（推荐） | 加载阶段仅对合法元素写 `shared_a`；计算循环内判断 `if i + j < a_size:` | 完全匹配 `conv_spec`；不产生多余共享内存读写；Chalk 数据流图干净无冗余连线；绝不读取未初始化 SRAM | 尾块最后 $K - 1$ 个线程在内循环出现轻微 Warp 谓词分歧（仅影响整个 Grid 的最后 1 个 Warp） |
| **共享内存显式零填充**（Branch-Free） | 加载阶段对越界槽位显式写 `shared_a[local_i] = 0.0` 与 `shared_a[TPB + h] = 0.0`；计算循环直接无条件执行 `for j in range(b_size):` | 消除内循环分支判断，利于编译器彻底展开（`#pragma unroll`）与 FMA 指令流水 | 若**遗漏任何一个越界槽位**的清零，真实 GPU 上的 `cuda.shared.array` 保留着上一个 Block 留下的未初始化垃圾值，导致结果随机出错；且在 `lib.py` 符号追踪中会增加边界线程的 `Shared Reads` |

<div class="intuition-box">

<div class="box-label">硬件延伸：大卷积核（K > TPB/2）与跨框架视角</div>

1. **当卷积核很大、不满足 $2K - 1 \le B$ 时怎么办？**
   - **方案 A（常量内存广播）**：在 CUDA C++ 中，卷积核 `b` 对所有 Block 只读且尺寸通常远小于 64 KiB，将其放入 `__constant__` 内存后，同一 Warp 内所有线程读取同一个 `b[j]` 可由常量缓存单周期广播完成，无需占用 Shared Memory 与全局读名额。
   - **方案 B（块内跨步循环加载 Halo）**：若 $K - 1 > B$，用 `for h in range(local_i, b_size - 1, TPB):` 让全块线程分多轮协作加载任意宽度的 Halo 区域。
2. **从 CUDA 手动 Halo 到 Triton 块级掩码**：在 [Triton Puzzle 10：Two Dimensional Convolution](../triton-p10-conv2d/) 中，你不需要手写 `shared_a` 分配、互斥 Halo 加载或 `cuda.syncthreads()`；Triton 直接用 2D 滑窗偏移张量配合 `tl.load(..., mask=..., other=0.0)` 交由编译器自动调度 SRAM 与越界清零。理解本题的手动 Halo 机制，是读懂编译器底层生成代码与排查性能瓶颈的前提。

</div>

## 完整参考题解与逐行剖析

建议先自行补全约 17 行核心逻辑，重点检验：(1) Test 1 与 Test 2 是否同时通过 `problem.check()`；(2) `problem.show()` 输出的 `Global Reads` 是否严格 $\le 2$、`Global Writes` 是否为 `1`。完成后展开下方参考题解核对。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现（Verified Solution）

```python
MAX_CONV = 4
TPB = 8
TPB_MAX_CONV = TPB + MAX_CONV
def conv_test(cuda):
    def call(out, a, b, a_size, b_size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        shared_a = cuda.shared.array(TPB_MAX_CONV, numba.float32)
        shared_b = cuda.shared.array(MAX_CONV, numba.float32)

        # 阶段 1：加载本块主体切片（每线程至多 1 次全局读）
        if i < a_size:
            shared_a[local_i] = a[i]

        # 阶段 2：互斥分工加载卷积核 b 与右侧 Halo 光晕（每线程至多再增 1 次全局读）
        if local_i < b_size:
            shared_b[local_i] = b[local_i]
        else:
            halo_offset = local_i - b_size
            if halo_offset < b_size - 1:
                halo_global_i = cuda.blockIdx.x * cuda.blockDim.x + TPB + halo_offset
                if halo_global_i < a_size:
                    shared_a[TPB + halo_offset] = a[halo_global_i]

        cuda.syncthreads()

        # 阶段 3：纯共享内存滑动点积 + 单次全局写回
        if i < a_size:
            acc = 0.0
            for j in range(b_size):
                if i + j < a_size:
                    acc += shared_a[local_i + j] * shared_b[j]
            out[i] = acc

    return call
```

### 逐行机制剖析

1. **`shared_a = cuda.shared.array(TPB_MAX_CONV, numba.float32)` 与 `shared_b = cuda.shared.array(MAX_CONV, numba.float32)`**
   - 在当前 Thread Block 所在的 SM 上静态分配两块片上共享内存：`shared_a` 长度为 `12`（索引 `0..7` 存主切片，`8..10` 存最多 3 个右侧光晕），`shared_b` 长度为 `4`（存卷积核权重）。
   - 长度必须使用编译期全局常量 `TPB_MAX_CONV`、`MAX_CONV`，不能传入运行时参数 `b_size`。
2. **阶段 1：`if i < a_size: shared_a[local_i] = a[i]`**
   - 所有有效线程将各自对应的全局输入元素 `a[i]` 搬运到局部槽位 `shared_a[local_i]`。
   - 贡献至多 **1 次 Global Read** 与 **1 次 Shared Write**。
3. **阶段 2：`if local_i < b_size:` 与 `else:` 互斥加载**
   - 当 `local_i ∈ [0, b_size - 1]` 时，加载 `shared_b[local_i] = b[local_i]`，消耗该线程的第 2 次 Global Read。
   - 否则（`local_i >= b_size`），令 `halo_offset = local_i - b_size`，仅当 `halo_offset < b_size - 1` 时负责加载右侧第 `halo_offset` 个光晕元素。
   - **目标全局地址推导**：当前块起点为 `cuda.blockIdx.x * cuda.blockDim.x`，紧邻右侧下一个块的起点即为 `cuda.blockIdx.x * cuda.blockDim.x + TPB`，加上偏移 `halo_offset` 得到 `halo_global_i`。校验 `halo_global_i < a_size` 后写入 `shared_a[TPB + halo_offset]`。
   - 由于 `if` 与 `else` 严格互斥，全块每个线程在阶段 1 + 阶段 2 中的总 `Global Reads <= 2`、`Shared Writes <= 2`。
4. **`cuda.syncthreads()`**
   - 位于所有 `if` 条件之外，保证 Block 内全部 `TPB = 8` 个线程（包括 Test 1 的 `local_i = 6, 7` 以及 Test 2 `Block 1` 的 `local_i = 7`）无条件汇合。
   - 建立严格的块内内存可见性屏障：屏障之后，任意线程读取相邻线程写入的 `shared_a[local_i + j]` 与 `shared_b[j]` 均不会发生读后写/写后读（RAW）数据竞态。
5. **阶段 3：滑动点积累加与写回**
   - 外层 `if i < a_size:` 阻止越界空闲线程写入 `out[i]`。
   - 寄存器变量 `acc = 0.0` 在私有寄存器中完成累加，避免对 `out[i]` 执行多次昂贵的全局内存读改写。
   - 内层 `if i + j < a_size:` 与 `conv_spec` 严格一致：既拦截了尾端越界卷积项，又避免访问 `shared_a` 中未初始化的尾部槽位；每次有效迭代执行 2 次 `Shared Reads`（1 次读 `shared_a`，1 次读 `shared_b`），最后执行恰好 **1 次 Global Write**（`out[i] = acc`）。

### 预期 `problem.show()` 访存计分表

| 测试用例 | Global Reads | Global Writes | Shared Reads | Shared Writes |
| :--- | :---: | :---: | :---: | :---: |
| **Test 1：`1D Conv (Simple)`**（`6 / 3`） | `2` | `1` | `6` | `2` |
| **Test 2：`1D Conv (Full)`**（`15 / 4`） | `2` | `1` | `8` | `2` |

</details>

## 常见错误、陷阱与工程排查清单

以下 6 类错误在实现 1D 卷积核时最高频，其中多类错误在单块 Test 1 中完全不会暴露，直到双块 Test 2 或真实 GPU 运行时才会爆发：

| 错误类型 | 典型错误代码 | 底层后果与故障现象 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. 遗漏右侧 Halo 加载** | 只写 `shared_a[local_i] = a[i]`，未加载 `shared_a[TPB..]` | **Test 1 侥幸通过，Test 2 必定失败**：`Block 0` 的 `i = 5, 6, 7` 访问 `shared_a[8..10]` 时读到 `0` 或未初始化 SRAM 垃圾值，导致 `out[5..7]` 算错 | 为每个块补充加载 `b_size - 1` 个右侧光晕元素 `a[block_base + TPB + h]` |
| **2. 重叠分工导致 3 次全局读** | `if local_i < b_size: sb[local_i] = b[local_i]` 后直接写 `if local_i < b_size - 1: sa[TPB + local_i] = a[i + TPB]` | 数值结果正确，但 `Block 0` 的 `local_i = 0, 1, 2` 同时执行了 3 次全局读（`a[i]`、`b[local_i]`、`a[i + TPB]`），违反题目 `2 global reads` 要求且负载失衡 | 将 Halo 加载放入 `else:` 分支，交由 `local_i >= b_size` 的互斥线程承担 |
| **3. Halo 全局下标误用 `i + TPB`** | 在 `else:` 分支中（`local_i >= b_size`）直接写 `shared_a[TPB + h] = a[i + TPB]` | `i` 已包含 `local_i` 偏移而非 `h = local_i - b_size`！在 Test 2 中 `local_i = 4` 会误把 `a[12]` 写入 `shared_a[8]`，错位了 `b_size = 4` 个位置 | Halo 全局坐标必须以块基址为准：`cuda.blockIdx.x * cuda.blockDim.x + TPB + halo_offset`（等价于 `i + TPB - b_size`） |
| **4. 缺少或放错 `cuda.syncthreads()`** | 漏写屏障，或将其放在 `if i < a_size:` 分支内部 | 漏写屏障引发块内 **RAW 数据竞态**（线程读到尚未写入的 `shared_a` / `shared_b`）；放入 `if i < a_size:` 内会导致 Test 1（`tid = 6, 7` 跳过）和 Test 2 `Block 1`（`tid = 7` 跳过）在真实 GPU 上**永久死锁** | `cuda.syncthreads()` 必须位于加载完毕之后、计算开始之前，且处于全块所有线程无条件到达的顶层控制流 |
| **5. 内循环越界判断混用局部坐标** | 内循环写成 `if local_i + j < a_size:` | `Block 0` 因 `local_i == i` 侥幸正确；在 `Block 1` 中 `i = 14` 的 `local_i = 6`，判断 `6 + 1 < 15` 误判为合法，读取未初始化的 `shared_a[7]` 并把错误值累加进 `out[14]` | 判断是否超出输入数组总长度必须使用**全局下标** `if i + j < a_size:` |
| **6. 省略内循环 Guard 且未清零共享内存** | 删掉 `if i + j < a_size:`，假设 `cuda.shared.array` 自动初始化为 `0` | `lib.py` 的 Python 模拟器内部用 `np.zeros` 创建缓冲，容易掩盖此 Bug；但在真实 NVIDIA GPU 上，`cuda.shared.array` **不做清零初始化**，尾端线程会乘入随机残留垃圾值 | 保留 `if i + j < a_size:`（推荐），或在加载阶段显式将全部越界槽位清零 |

## 工程自检问答

{% details 自检 1：如果把 Test 2 的卷积核长度从 4 增大到 5（同时修改 MAX_CONV = 5，保持 TPB = 8 不变），上面的互斥分工方案还能维持每线程最多 2 次全局读吗？ %}

**不能**。代入互斥分工定理的不等式 $2K - 1 \le B$：

- 当 $K = 5$ 时，辅助加载任务总量为 $K$ 个核权重 + $(K - 1)$ 个 Halo 元素 $= 5 + 4 = 9$ 项；
- 而整个 Block 只有 $B = 8$ 个线程，根据抽屉原理，至少有 $9 - 8 = 1$ 个线程必须在辅助阶段承担 2 次读取，加上主切片的 1 次读取，该线程总全局读必然达到 **$3$ 次**。

若要在 $K = 5$ 时恢复每线程 $\le 2$ 次全局读，要么将 `TPB` 至少增大到 $2K - 1 = 9$（工程上取 2 的幂如 `TPB = 16` 或 `32`），要么将只读卷积核 `b` 迁入硬件常量内存 `__constant__`（脱离常规全局读计数并利用常量缓存广播）。

{% enddetails %}

{% details 自检 2：在参考题解中，阶段 1 和阶段 2 之间为什么不需要加一次额外的 cuda.syncthreads()？ %}

不需要。判断两段代码之间是否需要 `syncthreads()` 的唯一标准是：**是否存在跨线程的数据依赖（RAW / WAR / WAW）**。

- 阶段 1 写入 `shared_a[0 .. TPB - 1]`（各线程写自己独占的 `local_i`）；
- 阶段 2 写入 `shared_b[0 .. b_size - 1]` 以及 `shared_a[TPB .. TPB + b_size - 2]`（各线程写彼此互不重叠的槽位）；
- 阶段 1 与阶段 2 之间**没有任何线程读取共享内存，且写入的目标地址集合完全不相交**。

因此只需在阶段 2 全部写完之后、阶段 3 任意线程开始读取 `shared_a` / `shared_b` 之前设置**唯一一次** `cuda.syncthreads()` 即可。多余的屏障会徒增 SM 同步停顿开销。

{% enddetails %}

{% details 自检 3：如果要实现对称中心卷积（Centered Convolution，即 out[i] = sum_{j=-r}^{r} a[i + j] * b[j + r]，核宽 K = 2r + 1），Shared Memory 的布局和 Halo 应该如何调整？ %}

中心卷积同时向左和向右各延伸 $r = (K - 1)/2$ 个元素，因此一个 Block 需要**双侧 Halo（Left Halo + Right Halo）**：

1. **共享内存总长度**：仍为 $B + 2r = B + K - 1$，布局切分为三段：
   - **左侧光晕（Left Halo）**：`shared_a[0 .. r - 1]`，对应全局 `a[block_base - r .. block_base - 1]`（对 `Block 0` 左越界部分置 `0` 或由下标守卫拦截）；
   - **主体切片（Main Tile）**：`shared_a[r .. r + B - 1]`，对应全局 `a[block_base .. block_base + B - 1]`，即线程 `local_i` 写入 `shared_a[local_i + r]`；
   - **右侧光晕（Right Halo）**：`shared_a[r + B .. B + 2r - 1]`，对应全局 `a[block_base + B .. block_base + B + r - 1]`（对尾块右越界部分置 `0` 或拦截）。
2. **计算坐标对齐**：同步后，线程 `local_i` 在中心处对齐到 `shared_a[local_i + r]`，只需遍历 `k in range(K)` 计算 `shared_a[local_i + k] * shared_b[k]`，彻底消除负下标索引。这正是图像 2D 卷积与有限差分 Stencil 算子的标准片上分块范式。

{% enddetails %}

<div class="takeaway">

**本节核心收束**：1D 卷积的多块并行化完整揭示了 GPU 滑动窗口算子的三大基本定律——**(1) 跨块依赖必须通过片上 Halo 光晕区显式补齐**（容量 $B + K - 1$）；**(2) 利用块内互斥线程分工（$2K - 1 \le B$）可将全局读从 $2K$ 压缩至严格 $\le 2$ 次/线程并保持合并访存**；**(3) `cuda.syncthreads()` 必须处于无分歧顶层路径，且边界截断必须基于全局下标 `i + j < a_size`**。下一章 [GPU Puzzle 12：Prefix Sum](../gpu-p12-prefix-sum/) 将进一步在 Shared Memory 上展开 $O(\log N)$ 步长演化的并行树形归约与多轮同步屏障控制。

</div>
