---
title: GPU Puzzle 13：Axis Sum（批处理二维轴规约）
---

在 [GPU Puzzle 12：Prefix Sum](../gpu-p12-prefix-sum/) 中，我们在一维向量上实现了基于片上共享内存的 $O(\log \text{TPB})$ 并行树形规约。然而在深度学习算子中，规约极少作用于孤立的一维向量——LayerNorm/RMSNorm 的方差统计、Softmax 的指数和、Cross-Entropy 损失以及批量特征池化，本质上都是在二维或高维张量上**沿指定轴并行执行数百至数万条相互独立的规约任务**。

**GPU Puzzle 13（Axis Sum）** 正是把一维块内树形规约推广到批处理二维张量的关键跃迁：利用 **2D Grid × 1D Block** 启动拓扑，将 `cuda.blockIdx.y` 绑定到批次轴（`batch`），将 `cuda.blockIdx.x` 与 `cuda.threadIdx.x` 绑定到规约轴，使每个线程块在各自独立的片上 `Shared Memory` 内无冲突地完成一个批次切片的树形求和。

---

## 题目规格、张量形状与原版数据流图

### 题目要求

> **Puzzle 13 - Axis Sum**
>
> Implement a kernel that computes a sum over each column of `a` and stores it in `out`.
>
> （实现一个核函数，沿输入矩阵 `a` 的最后一个维度对每个批次分组求和，并将结果存入 `out`；当规约轴长度超过单块线程数 `TPB` 时，每个线程块输出对应分段的局部和。）

<div class="intuition-box">

<div class="box-label">维度语义与图解朝向辨析（避免行列混淆）</div>

原题英文描述中的 *"sum over each column of `a`"* 容易让习惯矩阵惯例的读者产生歧义，务必同时对照 `sum_spec` 代码与 `lib.py` 的绘图坐标：

1. **NumPy 内存语义**：输入张量 `inp` 的形状为 `(BATCH, SIZE) = (4, 6)`。规范函数执行 `a[..., i : i + TPB].sum(-1)`，即**沿最后一轴（`axis = 1` / 列索引 `i`）求和**，对每一行（每个 `batch`）把它的 6 个列元素累加为 1 个标量，输出形状 `(4, 1)`。
2. **Chalk 绘图朝向**：在 `lib.py` 的 `table(name, r, c)` 中，第 0 维 `r = BATCH = 4` 沿水平方向平移，第 1 维 `c = SIZE = 6` 沿竖直方向平移。因此在下方原版 SVG 中，张量 `a` 被画成 **4 列 × 6 行**，每个 `batch` 在视觉上恰好是一条竖直的 6 格列条；`out` 被画成 **4 列 × 1 行**。代码索引必须严格遵循 NumPy 顺序 `a[batch, i]` 与 `out[batch, cuda.blockIdx.x]`。

</div>

### 张量规格与启动配置

| 参数 / 对象 | 数值或表达式 | 维度 / 含义 |
| :--- | :--- | :--- |
| 每块线程数 `TPB` | `8` | 编译期字面常量，决定片上共享数组长度 `cache[8]` |
| 批次数 `BATCH` | `4` | 输入张量第 0 维长度，映射到 `gridDim.y` |
| 规约轴长度 `SIZE` | `6` | 输入张量第 1 维长度，通过标量参数 `size` 传入核函数 |
| 输入张量 `inp`（核内参数 `a`） | `np.arange(24).reshape((4, 6))` | 形状 `(4, 6)`，元素值 $a[b, i] = 6b + i$ |
| 输出张量 `out` | `np.zeros((4, 1))` | 通用形状 `(BATCH, (SIZE + TPB - 1) // TPB)`，本题为 `(4, 1)` |
| 参考输出 `sum_spec(inp)` | `[[15.], [51.], [87.], [123.]]` | 各批次沿 `axis = 1` 的精确求和结果 |
| 网格块布局 `blockspergrid` | `Coord(1, BATCH)` = `Coord(1, 4)` | `gridDim.x = 1`（分段数），`gridDim.y = 4`（批次数） |
| 块内线程布局 `threadsperblock` | `Coord(TPB, 1)` = `Coord(8, 1)` | `blockDim.x = 8`，`blockDim.y = 1`（一维线性线程块） |
| 单块活跃 / 尾部线程 | 6 活跃读取 / 2 尾部零填充 | `local_i = 6, 7` 超出 `SIZE = 6`，必须写 `0.0` 到 `cache` |
| 访存目标（Max Per Thread） | `Global Reads = 1`，`Global Writes = 1` | `Shared Reads = 7`，`Shared Writes = 4`（$\log_2 8 = 3$ 轮树形规约） |

![GPU Puzzle 13 原版 Chalk 数据流图：顶部为 1×8 线性线程块内的 8 个彩色线程图标（Coord(8, 1)），下方沿 y 方向纵向排布 Block 0 0、Block 0 1、Block 0 2 与 Block 0 3 四个线程块；每个块分别负责 4×6 输入矩阵 a 的一条独立批次数据，并通过各自的片上共享内存完成轴规约后写入 4×1 输出张量 out 的对应槽位](/assets/images/gpu/gpu_puzzle_13_axis_sum_c64_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：2D Grid 如何将二维规约拆解为独立一维子问题</div>

原版 SVG 中由上至下排列的 4 个矩形框分别标注为 **Block 0 0**、**Block 0 1**、**Block 0 2**、**Block 0 3**：

- 4 个块的 `blockIdx.x` 均为 `0`，而 `blockIdx.y` 依次取 `0, 1, 2, 3`，与 4 条批次切片严格一一对应。
- 在每个块内部，仅有 8 个线程（顶部 8 个彩色图标）共享一块大小为 8 的私有片上 `cache` 数组；块与块之间在硬件上完全隔离，**不需要任何跨块同步或原子加操作**。
- 当 `SIZE > TPB` 时，网格会沿水平方向（`blockIdx.x = 0, 1, ...`）横向扩展，每个批次被切分为 $\lceil \text{SIZE} / \text{TPB} \rceil$ 个局部求和块。

</div>

---

## 原版起始代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cells 63–65）的完整规格函数、起始代码与校验入口（未作任何删节）：

```python
TPB = 8
def sum_spec(a):
    out = np.zeros((a.shape[0], (a.shape[1] + TPB - 1) // TPB))
    for j, i in enumerate(range(0, a.shape[-1], TPB)):
        out[..., j] = a[..., i : i + TPB].sum(-1)
    return out


def axis_sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        batch = cuda.blockIdx.y
        # FILL ME IN (roughly 12 lines)

    return call


BATCH = 4
SIZE = 6
out = np.zeros((BATCH, 1))
inp = np.arange(BATCH * SIZE).reshape((BATCH, SIZE))
problem = CudaProblem(
    "Axis Sum",
    axis_sum_test,
    [inp],
    out,
    [SIZE],
    Coord(1, BATCH),
    Coord(TPB, 1),
    spec=sum_spec,
)
problem.show()
```

完成填充后执行数值验证：

```python
problem.check()
```

未填充代码时，上游 Cell 64 输出的初始统计为全 0，Cell 65 输出 `Yours: [[0.], [0.], [0.], [0.]]` 与期望值 `Spec: [[15.], [51.], [87.], [123.]]` 不匹配。完成标准 $\log_2(\text{TPB})$ 并行树形规约后，`lib.py` 对 `Block 0 0` 中所有线程取最大值统计得到的目标 `Score (Max Per Thread)` 为：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| `1` | `1` | `7` | `4` |

（最大计数出现在最终执行写回的 `local_i == 0` 线程：全局读 1 次、共享写 $1 + 3 = 4$ 次、共享读 $2 \times 3 + 1 = 7$ 次、全局写 1 次；详见下文复杂度推导。）

---

## 硬件坐标映射、树形规约与数学推导

本题将两个核心构件正交组合：**二维网格的批次映射**与**一维块内共享内存树形规约**。下面从第一性原理逐步展开全部代数与硬件推导。

### 1. 2D Grid × 1D Block 坐标分解与输出形状推导

设输入二维张量 $a \in \mathbb{R}^{B \times S}$，其中 $B = \text{BATCH}$ 为批次大小，$S = \text{SIZE}$ 为规约轴长度，块尺寸固定为 $T = \text{TPB} = 2^m$（本题 $T = 8,\ m = 3$）。

沿规约轴覆盖全部 $S$ 个元素所需的最小 $x$ 向块数为向上取整：

$$G_x = \left\lceil \frac{S}{T} \right\rceil = \left\lfloor \frac{S + T - 1}{T} \right\rfloor$$

沿批次轴为每个样本分配一条独立的块通道，因此 $y$ 向块数为：

$$G_y = B$$

由此确定网格与线程块拓扑为 `blockspergrid = Coord(G_x, B)`、`threadsperblock = Coord(T, 1)`，输出张量形状为 $(B, G_x)$。对任意线程，其全局逻辑坐标为：

<div class="formula-card">

<div class="box-label">核心坐标映射与分段轴规约定义</div>

$$b = \text{blockIdx}.y \in \{0, 1, \dots, B - 1\}$$

$$g_x = \text{blockIdx}.x \in \{0, 1, \dots, G_x - 1\}, \qquad t = \text{threadIdx}.x \in \{0, 1, \dots, T - 1\}$$

$$i = g_x \cdot T + t$$

每个线程块 $(g_x, b)$ 独立计算并写回单个输出元素：

$$\text{out}[b, g_x] = \sum_{i = g_x T}^{\min((g_x + 1)T,\; S) - 1} a[b, i]$$

</div>

代入本题测试参数 $B = 4$、$S = 6$、$T = 8$：

$$G_x = \left\lfloor \frac{6 + 8 - 1}{8} \right\rfloor = \left\lfloor \frac{13}{8} \right\rfloor = 1, \qquad G_y = 4$$

且输入张量由 `np.arange(24).reshape((4, 6))` 生成，元素满足 $a[b, i] = bS + i$。代入等差数列求和公式，可直接推导出每个批次的精确解析值：

$$\begin{aligned}
\text{out}[b, 0] &= \sum_{i = 0}^{S - 1} (bS + i) = bS^2 + \frac{S(S - 1)}{2} \\
&= 36b + \frac{6 \times 5}{2} = 36b + 15
\end{aligned}$$

依次取 $b = 0, 1, 2, 3$：

| 批次 `batch`（`blockIdx.y`） | 输入切片 `a[batch, 0:6]` | 解析公式 $36b + 15$ | 期望输出 `out[batch, 0]` |
| :---: | :--- | :---: | :---: |
| `0` | `[0, 1, 2, 3, 4, 5]` | $36 \times 0 + 15$ | `15.0` |
| `1` | `[6, 7, 8, 9, 10, 11]` | $36 \times 1 + 15$ | `51.0` |
| `2` | `[12, 13, 14, 15, 16, 17]` | $36 \times 2 + 15$ | `87.0` |
| `3` | `[18, 19, 20, 21, 22, 23]` | $36 \times 3 + 15$ | `123.0` |

结果与 Cell 65 的 `Spec` 输出完全吻合。

### 2. 加法单位元零填充（Zero-Padding）的代数必然性

当 $S$ 不能被 $T$ 整除（如本题 $S = 6 < T = 8$）时，最后一个分段块内的有效元素个数为 $r = S - g_x T < T$。为了把分段求和化归为固定长度 $T = 2^m$ 的满二叉树规约，我们对块内共享数组 `cache` 定义分片加载规则：

$$c^{(0)}[t] = \begin{cases} a[b, g_x T + t], & g_x T + t < S \\[4pt] 0, & g_x T + t \ge S \end{cases}, \qquad t \in \{0, 1, \dots, T - 1\}$$

利用实数加法的单位元性质（对任意 $x \in \mathbb{R}$ 有 $x + 0 = x$），满长度 $T$ 的规约和严格等于有效区间之和：

$$\sum_{t = 0}^{T - 1} c^{(0)}[t] = \sum_{t = 0}^{r - 1} a[b, g_x T + t] + \underbrace{\sum_{t = r}^{T - 1} 0}_{= \, 0} = \sum_{i = g_x T}^{\min((g_x + 1)T,\; S) - 1} a[b, i]$$

从硬件视角看，**这一步 `else: cache[local_i] = 0.0` 绝对不可省略**：在真实 NVIDIA GPU 上，Shared Memory 是按 SM 物理复用的片上 SRAM，硬件**不会**在启动新 Block 前将其清零。若 `local_i = 6, 7` 跳过写入，树形规约就会把前一个驻留该 SM 的内核遗留的脏数据（甚至 `NaN`）累加进当前批次的结果。

### 3. 两种并行树形规约递推式与每步演化追踪

完成加载并执行首次 `cuda.syncthreads()` 后，所有线程都可见完整的 $c^{(0)}[0 \dots T - 1]$。接下来只需 $m = \log_2 T$ 轮步长折半/倍增的并行归约，即可把 $T$ 个数汇总到 `cache[0]`。工程上有两种经典索引组织方式：

#### 方式一：顺序折半寻址（Sequential Addressing，推荐生产写法）

在第 $s \in \{1, 2, \dots, m\}$ 轮，令步长 $\text{stride}_s = T / 2^s = 2^{m - s}$（对 $T = 8$ 依次为 $4 \to 2 \to 1$），仅索引落在前半区间的线程更新共享数组：

$$c^{(s)}[t] = \begin{cases} c^{(s - 1)}[t] + c^{(s - 1)}[t + \text{stride}_s], & 0 \le t < \text{stride}_s \\[4pt] c^{(s - 1)}[t], & t \ge \text{stride}_s \end{cases}$$

**数学归纳证明**：设循环不变量为“第 $s$ 轮结束后，对任意 $0 \le t < \text{stride}_s$，有
$$c^{(s)}[t] = \sum_{q = 0}^{2^s - 1} c^{(0)}[t + q \cdot \text{stride}_s]$$
”

- **基例（$s = 0$）**：$\text{stride}_0 = T$，$2^0 = 1$，$c^{(0)}[t] = c^{(0)}[t]$，显然成立。
- **归纳步（$s - 1 \to s$）**：注意 $\text{stride}_{s - 1} = 2 \cdot \text{stride}_s$。对任意 $0 \le t < \text{stride}_s$，均有 $t < \text{stride}_{s - 1}$ 且 $t + \text{stride}_s < \text{stride}_{s - 1}$，因此：
  $$\begin{aligned}
  c^{(s)}[t] &= c^{(s - 1)}[t] + c^{(s - 1)}[t + \text{stride}_s] \\
  &= \sum_{q = 0}^{2^{s - 1} - 1} c^{(0)}[t + 2q \cdot \text{stride}_s] + \sum_{q = 0}^{2^{s - 1} - 1} c^{(0)}[t + (2q + 1) \cdot \text{stride}_s] \\
  &= \sum_{q' = 0}^{2^s - 1} c^{(0)}[t + q' \cdot \text{stride}_s]
  \end{aligned}$$
- **终止（$s = m$）**：此时 $\text{stride}_m = 1$，唯一满足 $0 \le t < 1$ 的索引是 $t = 0$，于是 $c^{(m)}[0] = \sum_{q' = 0}^{T - 1} c^{(0)}[q']$，即全块精确总和。

以 `batch = 0`（初始切片 `[0, 1, 2, 3, 4, 5]`，零填充后 `[0, 1, 2, 3, 4, 5, 0, 0]`）为例，逐步追踪 `cache[0..7]` 的数值变化：

| 阶段 | 步长 `stride` | 活跃写入线程 | `c[0]` | `c[1]` | `c[2]` | `c[3]` | `c[4]` | `c[5]` | `c[6]` | `c[7]` | 阶段后同步 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 初始加载 + 零填充 | — | `0..7` | `0` | `1` | `2` | `3` | `4` | `5` | `0` | `0` | `syncthreads()` |
| Round 1 | `4` | `0, 1, 2, 3` | **4** | **6** | **2** | **3** | 4 | 5 | 0 | 0 | `syncthreads()` |
| Round 2 | `2` | `0, 1` | **6** | **9** | 2 | 3 | 4 | 5 | 0 | 0 | `syncthreads()` |
| Round 3 | `1` | `0` | **15** | 9 | 2 | 3 | 4 | 5 | 0 | 0 | `syncthreads()` |
| 写回 `out[0, 0]` | — | `0` | 读 `15` 写入 `out[0, 0]` | — | — | — | — | — | — | — | — |

#### 方式二：交错倍增寻址（Interleaved Addressing，对齐 Puzzle 12 示意图）

在第 $k \in \{0, 1, \dots, m - 1\}$ 轮，令步长 $\text{stride}_k = 2^k$（依次为 $1 \to 2 \to 4$），仅满足 `local_i % (2 * stride) == 0` 的线程累加右侧步长邻居：

$$c^{(k + 1)}[t] = c^{(k)}[t] + c^{(k)}[t + 2^k], \qquad t \equiv 0 \pmod{2^{k + 1}}$$

经过 $m = 3$ 轮后，`cache[0]` 同样汇集整个块的总和 `15`。

### 4. 工作量、跨度与单线程访存得分精确计算

两种树形规约拥有完全一致的渐近复杂度与 `lib.py` 单线程访存得分：

- **总加法工作量（Work）**：$W(T) = \sum_{s = 1}^{\log_2 T} \frac{T}{2^s} = T - 1 = O(T)$（与串行求和同阶，工作高效）。
- **并行深度（Span / 同步轮数）**：$D(T) = \log_2 T$ 轮树形规约 + 1 次初始加载同步 $= \log_2 T + 1$ 次 `syncthreads()`（当 $T = 8$ 时仅需 3 轮加法，对比朴素单线程串行累加的 $T - 1 = 7$ 步）。
- **单线程最大访存计数（发生在 `local_i == 0`）**：
  - `Global Reads` $= 1$（加载 `a[batch, i]`）；
  - `Global Writes` $= 1$（写回 `out[batch, blockIdx.x]`）；
  - `Shared Writes` $= 1\text{（加载）} + \log_2 T\text{（每轮归约写回）} = 1 + 3 = 4$；
  - `Shared Reads` $= 2 \log_2 T\text{（每轮读 } c[t]\text{ 与 } c[t+\text{stride}]\text{）} + 1\text{（最终写回读取 } c[0]\text{）} = 2 \times 3 + 1 = 7$。

---

## 交互实验：边界零填充与共享内存树形规约步进

先验证尾部越界线程在单块内的分布。在 Axis Sum 中，这些落在 `GUARD` 区域的线程不能像 Map 那样直接空手退出，而必须向 `cache[local_i]` 写入加法单位元 `0.0`，再与活跃线程一同抵达 `cuda.syncthreads()`。

**动手提示**：将 `有效张量长度 N` 设为 `6`、`Block 内线程数 TPB` 设为 `8`（精确复现本题 `SIZE = 6, TPB = 8` 配置），观察 `tid = 6, 7` 两个尾部槽位如何落入边界外；再将 `N` 调为 `8` 与 `1`，对比满载块与极短尾块（需零填充 7 个槽位）的边界比例变化。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

接下来逐步观察单个批次块内部，8 个共享内存槽位如何通过 $\log_2(8) = 3$ 轮步长演化完成并行规约：

**动手提示**：连续点击 `下一步 →` 从 `Step 0` 推进至 `Step 3`，重点观察每轮活跃写入槽位数量如何按 $4 \to 2 \to 1$ 严格折半、每轮之间为何必须插入 `syncthreads()` 隔绝读写竞态。（说明：下方步进器按 Blelloch Up-Sweep 方向把总和向右归约到末槽位 `s[7]`，与本节向左归约到首槽位 `cache[0]` 互为镜像二叉树，同步轮数与并行深度完全一致。）

<div class="interactive-widget" data-widget="pz-prefix-scan"></div>

---

## 进阶硬件洞察：合并访存、Bank Conflict 与多块规约演进

在 `TPB = 8` 的教学场景中，交错寻址与顺序折半寻址在 `lib.py` 上得分完全相同；但将 `TPB` 放大到真实 GPU 的常用配置（如 `TPB = 256` 或 `512`）时，底层硬件行为会出现显著分化。

### 1. 行主序全局内存合并访问（Global Memory Coalescing）

输入张量 `a` 为 C-contiguous 行主序布局，形状 $(B, S)$，元素 `a[batch, i]` 的线性字节地址为：

$$\text{addr}(b, i) = \text{base\_ptr} + (b \cdot S + i) \cdot 4$$

由于同一 Warp 内相邻线程（`threadIdx.x` 递增 1）的 `batch = blockIdx.y` 相同、列坐标 `i` 递增 1，相邻线程访问的物理地址间隔恒为：

$$\Delta \text{addr} = \text{addr}(b, i + 1) - \text{addr}(b, i) = 4\text{ Bytes}$$

这满足 **100% 合并访存（Unit-Stride Coalescing）**：一个 32 线程 Warp 发起的 32 次 FP32 全局读取可被显存控制器合并为单条 128 B 缓存行事务。反之，若输入矩阵需要沿第 0 维（跨行）求和，直接映射 `a[i, batch]` 会导致步长膨胀为 $4 \cdot \text{cols}$ 字节，触发严重的非合并访存，生产级实现往往需要先做 Shared Memory 转置或改用列块归约。

### 2. 交错寻址 vs. 顺序折半寻址：Warp 分歧与 Bank Conflict

NVIDIA GPU 的 Shared Memory 划分为 **32 个 4 字节宽度的存储体（Bank）**，元素 `cache[k]`（FP32）落在编号为 $k \bmod 32$ 的 Bank 中。当同一 Warp 内多个线程同时访问同一 Bank 的不同地址时，访问会被串行化（Bank Conflict）。对比两种树形规约在 `TPB = 256` 下的微架构表现：

| 对比维度 | 交错倍增寻址（`local_i % (2 * stride) == 0`） | 顺序折半寻址（`local_i < stride`） |
| :--- | :--- | :--- |
| **步长演化方向** | `stride = 1 → 2 → 4 → ... → TPB // 2` | `stride = TPB // 2 → ... → 4 → 2 → 1` |
| **Warp 通道分歧** | 首轮起每隔 1 个线程就有一个静默，所有 8 个 Warp 全部发生分支分歧，一直持续到最后一轮 | 当 `stride = 128` 时，Warp 0–3 全员活跃、Warp 4–7 整 Warp 退出，**零分支分歧**；仅在 `stride < 32` 的最后 5 轮出现单 Warp 内分歧 |
| **Shared Memory Bank Conflict** | 存在取模运算开销；若改用紧缩索引 `idx = 2 * stride * local_i`，相邻线程步长为 $2 \cdot \text{stride}$，在 `stride = 1, 2, 4, 8, 16` 时分别触发 **2-way / 4-way / 8-way / 16-way / 32-way** Bank Conflict | 活跃线程 `0..stride-1` 读取 `cache[local_i]` 与 `cache[local_i + stride]`，相邻线程地址连续（步长恒为 1），**全程零 Bank Conflict** |
| **指令开销** | 每轮需计算整数取模 `%`（若未化简为位运算 `&` 则需多条指令） | 单条整数比较指令 `local_i < stride` |

### 3. 超长规约轴（`SIZE > TPB`）的两种工程处理范式

当 `SIZE > TPB` 时，本题的 `sum_spec` 只要求每个块输出各自长度为 `TPB` 的局部和（形状 `(BATCH, ceil(SIZE / TPB))`），尚未归约到最终的 `(BATCH, 1)`。实际系统中完成完整轴规约有两条经典路径：

1. **CUDA 多趟规约（Multi-Pass Reduction）**：第一趟以 `Axis Sum` 将 `(B, S)` 压缩为 `(B, ceil(S / TPB))`；再以同一核函数对中间张量做第二趟规约，直至第二维降为 `1`（或改用每个线程先在寄存器中执行网格跨步循环 `for idx in range(local_i, size, TPB): acc += a[batch, idx]`，把整行压缩到单块后再做一次树形规约）。
2. **Triton 块内循环累加**：在 [Triton Puzzle 7：Long Sum](../triton-p07-long-sum/) 中，每个 Program 实例独占整行 `batch`，通过 `for` 循环分块读取 `tl.load(..., mask=..., other=0.0)` 并在片上寄存器累加，最后调用单条 `tl.sum` 原语输出 `(BATCH,)`，彻底免去多趟内核启动与中间张量落盘。

<div class="takeaway">

**工程准则**：编写块内规约核函数时，默认采用**顺序折半寻址（`stride = TPB // 2` 递减至 `1`）+ 越界槽位零填充 + 屏障置于分支之外**的三件套模板；面对超长维度时，优先在每线程寄存器内先做跨步累加（Grid-Stride Loop），再用一次块内规约收尾，避免无谓的全局显存中间往返。

</div>

---

## 完整参考题解与逐行剖析

建议先自行补全 `axis_sum_test` 并运行 `problem.show()` 与 `problem.check()` 验证，再展开参考题解核对细节。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现 A：顺序折半寻址（推荐，零 Bank Conflict、低 Warp 分歧）

```python
TPB = 8
def axis_sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        batch = cuda.blockIdx.y

        if i < size:
            cache[local_i] = a[batch, i]
        else:
            cache[local_i] = 0.0
        cuda.syncthreads()

        stride = TPB // 2
        while stride > 0:
            if local_i < stride:
                cache[local_i] = cache[local_i] + cache[local_i + stride]
            cuda.syncthreads()
            stride //= 2

        if local_i == 0:
            out[batch, cuda.blockIdx.x] = cache[0]

    return call
```

### 参考实现 B：交错倍增寻址（与 Puzzle 12 示意图完全同构）

```python
TPB = 8
def axis_sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        batch = cuda.blockIdx.y

        if i < size:
            cache[local_i] = a[batch, i]
        else:
            cache[local_i] = 0.0
        cuda.syncthreads()

        for k in range(3):
            stride = 1 << k
            if local_i % (2 * stride) == 0:
                cache[local_i] = cache[local_i] + cache[local_i + stride]
            cuda.syncthreads()

        if local_i == 0:
            out[batch, cuda.blockIdx.x] = cache[0]

    return call
```

### 逐行机制剖析（以参考实现 A 为例）

1. **`cache = cuda.shared.array(TPB, numba.float32)`**
   为当前线程块在 SM 片上 SRAM 静态分配 8 个 `float32` 槽位。4 个批次对应的 4 个块各自拥有相互独立的 `cache`，彼此不可见。
2. **`i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x` 与 `local_i = cuda.threadIdx.x`、`batch = cuda.blockIdx.y`**
   - `batch` 选择输入矩阵 `a` 的行号（范围 `0..3`）；
   - `i` 是沿规约轴的全局列坐标（本题 `blockIdx.x = 0`，`i` 范围 `0..7`）；
   - `local_i` 是片上共享数组 `cache` 的局部下标（范围 `0..7`）。
3. **`if i < size: cache[local_i] = a[batch, i]` / `else: cache[local_i] = 0.0` + `cuda.syncthreads()`**
   - 合法线程 `0..5` 各发起恰好 1 次合并全局读取，将 `a[batch, i]` 写入 `cache[local_i]`；
   - 尾部线程 `6..7` 将 `0.0` 写入 `cache[6..7]`，避免未初始化 SRAM 脏数据污染规约和；
   - `cuda.syncthreads()` 处于 `if/else` 之外，确保块内全部 8 个线程完成片上加载后才进入规约循环。
4. **`stride = TPB // 2` 与 `while stride > 0:` 树形规约循环**
   - 步长依次取 `4, 2, 1`，循环体精确执行 $\log_2(8) = 3$ 轮；
   - `if local_i < stride:` 保证 `local_i + stride < TPB`，既不越界读取 `cache`，又让读取与写入区间严格分离（`[0, stride)` 写，`[stride, 2 * stride)` 只读）；
   - 每一轮末尾在 `if` 分支之外执行 `cuda.syncthreads()`，防止下一轮的读取抢跑在上一轮的写入完成之前（消除 RAW 读写竞态）。
5. **`if local_i == 0: out[batch, cuda.blockIdx.x] = cache[0]`**
   - 仅 0 号线程负责全局写回，避免 8 个线程同时写同一地址触发写-写竞态与冗余 HBM 流量；
   - 列下标使用 `cuda.blockIdx.x` 而非硬编码 `0`，使同一份核函数无需改动即可直接支持 `SIZE > TPB` 的多块分段轴规约。

### 访存得分核对

运行 `problem.show()` 后，参考实现 A 与 B 在 `Block 0 0` 上均取得精确的理论最优得分：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| `1` | `1` | `7` | `4` |

</details>

---

## 常见错误、陷阱与工程排查清单

在编写二维批处理树形规约核函数时，以下 6 类错误最为典型，其中多类错误在 CPU 模拟器下会被掩盖，但在真实 GPU 上会直接导致死锁或数值错误：

| 错误类型 | 典型错误代码 | 底层后果与症状 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. 越界线程未零填充 `cache`** | 只写 `if i < size: cache[local_i] = a[batch, i]`，漏写 `else: cache[local_i] = 0.0` | 在 `lib.py`（初始化全 0）中看似正常；在真实 NVIDIA GPU 上，未初始化的 Shared Memory 包含上次内核残留垃圾数据，导致 `SIZE = 6 < TPB = 8` 时结果随机出错或出现 `NaN` | 必须显式写 `else: cache[local_i] = 0.0`，将尾部槽位置为加法单位元 |
| **2. 将 `syncthreads()` 放入分歧分支** | `if i < size: ...; cuda.syncthreads()` 或把 `syncthreads()` 写进 `if local_i < stride:` 内部 | 尾块中 `local_i = 6, 7` 或规约后期 `local_i >= stride` 的线程永远无法抵达屏障，真实 GPU 上触发 **线程块永久死锁（Deadlock）**，`lib.py` 也会因各线程 `rounds()` 不一致报错 | 所有 `cuda.syncthreads()` 必须位于块内全部线程共同执行的统一控制流路径上 |
| **3. 规约循环缺少每轮同步屏障** | 仅在初始加载后调一次 `syncthreads()`，循环体内漏掉 `cuda.syncthreads()` | 当 `TPB > 32` 跨越多 Warp 时，快 Warp 进入下一轮读取到慢 Warp 尚未更新的旧值（RAW 竞态）；在 `lib.py` 中会因读写未同步的旧表触发 `un'synced array` 断言失败 | 每一轮规约写入 `cache` 后、进入下一轮读取前必须调用 `cuda.syncthreads()` |
| **4. 漏掉 `if local_i == 0:` 写回守卫** | 直接写 `out[batch, cuda.blockIdx.x] = cache[0]` | 块内 8 个线程并发向同一全局地址 `out[batch, blockIdx.x]` 写入，不仅造成 8 倍无用全局写流量（`lib.py` 绘制大量重叠写连线），若写成 `+=` 还会把正确结果放大 8 倍 | 仅由单线程 `if local_i == 0:` 执行全局写回 |
| **5. 硬编码输出列索引为 `0`** | `out[batch, 0] = cache[0]` | 在本题 `SIZE = 6 <= TPB = 8`（仅 1 列 Block）时侥幸通过；一旦测试 `SIZE = 15`（`gridDim.x = 2`），两个分段块互相覆写 `out[batch, 0]` 导致竞态且 `out[batch, 1]` 恒为 `0` | 始终写入 `out[batch, cuda.blockIdx.x] = cache[0]`，与 `sum_spec` 的分段输出完全对齐 |
| **6. 颠倒矩阵索引顺序** | 写成 `a[i, batch]` 或 `out[cuda.blockIdx.x, batch]` | 受原题 *"sum over each column"* 字面误导而交换维度；`i = 4, 5` 立即越界 `a.shape[0] == 4`，触发 `IndexError` / 非法显存访问，且破坏行主序合并访存 | 牢记 NumPy 布局为 `(BATCH, SIZE)`，一律索引 `a[batch, i]` 与 `out[batch, cuda.blockIdx.x]` |

---

## 工程自检问答

{% details 自检 1：如果把输入张量扩大到 BATCH = 4、SIZE = 15（仍保持 TPB = 8），blockspergrid、out 的形状以及核函数代码分别需要做哪些改动？ %}

1. **网格配置**：沿规约轴的块数为 $G_x = \lceil 15 / 8 \rceil = \lfloor (15 + 7) / 8 \rfloor = 2$，批次数 $G_y = 4$，因此需要修改为 `blockspergrid = Coord(2, 4)`（共 8 个 Block）。
2. **输出张量形状**：`out = np.zeros((4, 2))`，其中 `out[b, 0]` 存放第 `b` 行前 8 个元素 `[0..7]` 的和，`out[b, 1]` 存放后 7 个元素 `[8..14]` 的和（第 15 号槽位自动零填充）。
3. **核函数代码**：**无需任何改动**！因为核函数已采用 `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x` 计算全局列坐标，并用 `out[batch, cuda.blockIdx.x] = cache[0]` 写回对应分段槽位。

{% enddetails %}

{% details 自检 2：在顺序折半寻址（stride = TPB // 2 递减）中，如果把 TPB 改成非 2 的幂（例如 TPB = 6），while stride > 0 的写法还能得到正确结果吗？为什么？ %}

**不能！** 以 `TPB = 6` 为例追踪 `stride = stride // 2`：

- 第 1 轮：`stride = 3`，线程 `0, 1, 2` 分别累加 `(0, 3)`、`(1, 4)`、`(2, 5)`，此时有效部分和位于 `cache[0..2]`（共 3 个数）。
- 第 2 轮：`stride = 3 // 2 = 1`，线程 `0` 累加 `cache[0] + cache[1]`，**`cache[2]` 被永久遗漏**！
- 第 3 轮：`stride = 1 // 2 = 0`，循环结束，最终 `cache[0]` 丢失了 `a[2] + a[5]`。

因此，标准折半树形规约要求共享数组长度 $T$ 为 $2$ 的幂（这也是 GPU 内核和 Triton `tl.arange` 普遍要求块大小为 $2^k$ 的核心数学原因之一）。若确实遇到非 $2^k$ 的 `TPB`，必须在启动前向上取整到下一个 $2$ 的幂，或在循环中改用 `next_stride = (stride + 1) // 2` 并对奇数尾部做边界保护。

{% enddetails %}

{% details 自检 3：如果要把本题的求和（Axis Sum）改成按行求最大值（Axis Max，例如 Softmax 的第一趟最大 logit 统计），核函数中只需改动哪两处？ %}

仅需把**二元结合运算**与对应的**代数单位元**同步替换：

1. **尾部填充值（单位元）**：加法单位元 `0.0` 必须替换为最大值的单位元 `-float("inf")`（或 Numba FP32 下界 `-3.4028235e38`）。若仍填 `0.0`，当某一行全部元素为负数（如 `[-5, -3, -2]`）时，填充的 `0.0` 会错误地成为“最大值”！
2. **归约二元操作**：将 `cache[local_i] = cache[local_i] + cache[local_i + stride]` 替换为 `if cache[local_i + stride] > cache[local_i]: cache[local_i] = cache[local_i + stride]`（或 `max(...)`）。

树形拓扑、同步屏障位置与复杂度完全保持不变——这就是抽象代数中**幺半群**（Monoid）规约的通用性：只要运算满足结合律且存在单位元，同一套并行规约骨架即可直接复用。

{% enddetails %}

---

## 知识衔接

- **上一步回顾**：[GPU Puzzle 12：Prefix Sum（并行树形规约与扫描）](../gpu-p12-prefix-sum/)（一维单轴树形规约与同步屏障基础）与 [GPU Puzzle 10：Dot Product](../gpu-p10-dot-product/)（共享内存归约写回竞态防护）。
- **下一步推进**：[GPU Puzzle 14：Matrix Multiply（2D 分块矩阵乘法）](../gpu-p14-matmul/)——CUDA 轨道收官之战，结合 2D Shared Memory 分块滑窗与双 `syncthreads()` 屏障实现 Tiled GEMM。
- **Triton 块级对照**：[Triton Puzzle 7：Long Sum](../triton-p07-long-sum/) 与 [Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/)——对比 CUDA 手写共享内存树形规约与 Triton 块级循环累加 + `tl.sum` / `tl.max` 轴规约原语。
