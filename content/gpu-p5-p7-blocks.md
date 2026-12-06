---
title: GPU Puzzles 5–7：Broadcast、1D Blocks 与 2D Blocks
---

在前四题（Puzzle 1–4）中，所有线程都驻留在**单个 Thread Block（线程块）**内部，通过 `cuda.threadIdx.x` 与 `cuda.threadIdx.y` 直接定位数组元素。但单块架构在真实 GPU 硬件上面临两道硬性天花板：

1. **硬件上限**：现代 NVIDIA GPU（从 Volta 到 Hopper/Blackwell）单个 Thread Block 最多只能包含 **1024 个线程**（`blockDim.x * blockDim.y * blockDim.z <= 1024`），远小于神经网络中动辄百万乃至数十亿元素的张量规模。
2. **多 SM 并行度**：单个 Block 只能被调度到一个 **Streaming Multiprocessor（SM，流多处理器）** 上执行。若整个 Grid 只有 1 个 Block，即便在拥有 132 个 SM 的 H100 上，其余 131 个 SM 也会完全空转。

本章的 **Puzzle 5–7** 完成从"单块 2D 索引"到"**多块 1D/2D Grid 全局坐标映射**"的关键跃迁，并揭示 GPU 编程中至关重要的底层性能定律——**行主序内存布局与 `threadIdx.x` / `threadIdx.y` 的合并访存（Memory Coalescing）规律**。

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">Puzzle 5 · Broadcast</div>

在单块 2D 线程网格上显式实现张量广播 `out[i, j] = a[i, 0] + b[0, j]`，理解 NumPy 隐式广播在 CUDA 核函数中的零拷贝索引展开。

</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">Puzzle 6 · Blocks (1D Grid)</div>

突破单块线程数上限 `TPB < SIZE`，引入 `cuda.blockIdx.x` 与 `cuda.blockDim.x` 推导全局 1D 坐标并处理末尾残余块的 Guard。

</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">Puzzle 7 · Blocks 2D (2D Grid)</div>

将二维张量切分为 2D Block 瓦片矩阵，完成 `blockIdx.x/y`、`blockDim.x/y`、`threadIdx.x/y` 的双维全局坐标映射与边界裁切。

</div>
</div>

---

## Puzzle 5：Broadcast（2D 线程张量广播）

### 原题规格与约束

> **题目要求**：实现一个核函数，将两个向量 `a` 和 `b` 相加（按广播规则生成二维矩阵）并存入 `out`。线程数量大于输出矩阵的元素位置数。

- **输入与输出张量**：
  - `a = np.arange(SIZE).reshape(SIZE, 1)`，形状为 `(2, 1)`，内容为 `[[0], [1]]`（列向量，注意它是 **2D 数组**而非 1D）。
  - `b = np.arange(SIZE).reshape(1, SIZE)`，形状为 `(1, 2)`，内容为 `[[0, 1]]`（行向量，同样是 **2D 数组**）。
  - `out = np.zeros((SIZE, SIZE))`，形状为 `(2, 2)`。
  - 标量参数：`args = [SIZE]`，其中 `SIZE = 2`。
- **NumPy 参考规格（`spec = zip_spec`）**：

```python
def zip_spec(a, b):
    return a + b
```

- **启动配置（Launch Configuration）**：
  - `blockspergrid = Coord(1, 1)`（默认单块，`gridDim = (1, 1)`）
  - `threadsperblock = Coord(3, 3)`（`blockDim = (3, 3)`，共 $3 \times 3 = 9$ 个线程，而有效输出仅有 $2 \times 2 = 4$ 个位置）
- **原题模板签名**：

```python
def broadcast_test(cuda):
    def call(out, a, b, size) -> None:
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y
        # FILL ME IN (roughly 2 lines)

    return call


SIZE = 2
out = np.zeros((SIZE, SIZE))
a = np.arange(SIZE).reshape(SIZE, 1)
b = np.arange(SIZE).reshape(1, SIZE)
problem = CudaProblem(
    "Broadcast",
    broadcast_test,
    [a, b],
    out,
    [SIZE],
    threadsperblock=Coord(3, 3),
    spec=zip_spec,
)
problem.show()
```

### 原版可视化图解

![GPU Puzzle 5 Broadcast 原版数据流图解：3×3 线程块中仅有 (0,0)、(0,1)、(1,0)、(1,1) 四个有效线程通过固定长度为 1 的维度索引 0 读取列向量 a 与行向量 b 并写入输出矩阵 out](/assets/images/gpu/gpu_puzzle_5_broadcast_c27_1.svg)

观察图解可以发现每个颜色圆点对应一个线程（共 $3 \times 3 = 9$ 个机器人线程）：
- 张量 `a` 的形状是 $2 \times 1$，其每个元素 `a[i, 0]` 被第 `i` 行的所有有效线程同时读取（扇出度为 `SIZE = 2`）。
- 张量 `b` 的形状是 $1 \times 2$，其每个元素 `b[0, j]` 被第 `j` 列的所有有效线程同时读取（扇出度为 `SIZE = 2`）。
- 位于 `local_i == 2` 或 `local_j == 2` 的 5 个多余线程没有任何读写连线，全部被边界 Guard 拦截。

### 索引、内存与广播推导

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · 显式零步长广播（Explicit Stride-0 Broadcast）</div>

在 NumPy / PyTorch 中，`(N, 1) + (1, N)` 的广播是通过将长度为 1 的维度步长（stride）设为 $0$ 来实现的。CUDA 核函数面向的是显式标量索引，不存在自动形状对齐，因此必须由每个线程 `(local_i, local_j)` 手动将长度为 1 的维度固定为索引 `0`：

$$\text{out}[i, j] = a[i, 0] + b[0, j], \qquad \forall\; 0 \le i < \text{size},\; 0 \le j < \text{size}$$

结合本块线程坐标 $i = \text{threadIdx.x} \in \{0, 1, 2\}$、$j = \text{threadIdx.y} \in \{0, 1, 2\}$，活跃线程集合与被屏蔽线程集合分别为：

- **活跃线程（4 个）**：$\{(0, 0), (0, 1), (1, 0), (1, 1)\}$，满足 `local_i < size and local_j < size`。
- **越界屏蔽线程（5 个）**：$\{(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)\}$。

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">硬件视角 · 为什么不能写成 a[local_i] 或 b[local_j]？</div>

在 Numba CUDA 及 `lib.py` 的 `Table.__getitem__` 检查中，数组维度（ndim）是严格静态绑定的：
- `a` 的形状为 `(SIZE, 1)`，属于 **2D 数组**。若写作 `a[local_i]`，在 `lib.py` 中会直接触发 `AssertionError: Wrong number of indices`，在真实 Numba CUDA 编译中则返回长度为 1 的 1D 子数组视图而非标量，导致与标量加法或写入 `out[local_i, local_j]` 时类型报错。
- 必须使用完整的二元下标 `a[local_i, 0]` 和 `b[0, local_j]` 才能解引用出具体数值。
- 更深层的硬件意义在于：**无需先在全局显存（HBM）中将 `a` 和 `b` 物理复制扩展成两个 $N \times N$ 矩阵**。广播被完全融合进了地址计算指令中，输入显存占用从 $2N^2$ 降为 $2N$，是后续 Triton 外积广播与算子融合的核心思想雏形。

</div>

{% details 思路提示（先思考再展开） %}

1. **先确认边界守卫（Guard）**：线程块是 $3 \times 3$，而输出矩阵只有 $2 \times 2$。你必须**同时**判断两个坐标都小于 `size`，缺一不可——若只判断 `local_i < size`，线程 `(0, 2)` 仍会越界访问 `b[0, 2]` 和 `out[0, 2]`。
2. **再确认下标维度**：检查 `a = np.arange(SIZE).reshape(SIZE, 1)` 和 `b = np.arange(SIZE).reshape(1, SIZE)` 的形状，它们都是二维数组。哪个维度的长度是 1，就把对应下标写死为 `0`。
3. **验证单线程访存次数**：每个有效线程只读一次 `a`、一次 `b`，写一次 `out`（2 Global Reads, 1 Global Write）。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
def broadcast_test(cuda):
    def call(out, a, b, size) -> None:
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y
        if local_i < size and local_j < size:
            out[local_i, local_j] = a[local_i, 0] + b[0, local_j]

    return call
```

**逐行剖析**：
- **第 3–4 行**：读取当前线程在 Block 内的二维局部坐标 `local_i = cuda.threadIdx.x` 与 `local_j = cuda.threadIdx.y`。
- **第 5 行**：双维越界守卫 `if local_i < size and local_j < size:`。只有当两个维度均处于 $[0, \text{size}-1]$ 范围内时，线程才执行全局显存读写；其余 5 个线程跳过分支体直接退出。
- **第 6 行**：将 `a` 的第 1 轴固定为 `0`（沿行广播列向量）、将 `b` 的第 0 轴固定为 `0`（沿列广播行向量），相加后写入 `out[local_i, local_j]`。
- **访存指标（Max Per Thread）**：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| 2 | 1 | 0 | 0 |

{% enddetails %}

### 常见踩坑点与硬件性能洞察

1. **误用 1D 索引访问 `(N, 1)` / `(1, N)` 数组**：最常见错误是写成 `a[local_i] + b[local_j]`。在 GPU 编程中，张量的**阶数（rank）**与内存布局紧密绑定，即使某维大小为 1 也必须显式传入索引 `0`。
2. **遗漏单侧 Guard**：例如写成 `if local_i < size:` 而漏掉 `and local_j < size`，会导致 `(0, 2)`、`(1, 2)` 两个线程越界读写 `b[0, 2]` 与 `out[0, 2]`，在真实 GPU 上触发非法的全局内存访问（Illegal Memory Access）或静默破坏相邻显存。
3. **全局显存重复读取与 L1 Cache 广播**：当矩阵规模扩大到 $N \times N$ 时，`a[i, 0]` 和 `b[0, j]` 各自会被 $N$ 个线程重复读取。在现代 GPU 上，同一 Warp 内多个线程同时读取同一地址（例如相同 `j` 下的 `b[0, j]`）时，L1 缓存/纹理缓存会通过**硬件广播（Warp Broadcast）**在单次事务内把数据同时送达所有请求 lane；但跨 Warp 仍会产生重复 L1 访问，且若 `local_i`（行）绑定到 `threadIdx.x`，写入 `out[local_i, local_j]` 会出现非合并访存（详见本章末尾的深度分析）。

---

## Puzzle 6：Blocks（1D 多块网格与全局坐标）

### 原题规格与约束

> **题目要求**：实现一个核函数，将向量 `a` 的每个位置加 10 后存入 `out`。每个 Block 中的线程数**少于**数组 `a` 的长度。
>
> *原题提示：Block 是一组线程。单个 Block 的线程数量存在上限，但我们可以启动多个不同的 Block。内置变量 `cuda.blockIdx` 会告诉当前线程它正处于哪一个 Block 中。*

- **输入与输出张量**：
  - `a = np.arange(SIZE)`，形状为 `(9,)`，内容为 `[0, 1, 2, 3, 4, 5, 6, 7, 8]`。
  - `out = np.zeros((SIZE,))`，形状为 `(9,)`。
  - 标量参数：`args = [SIZE]`，其中 `SIZE = 9`。
- **NumPy 参考规格（`spec = map_spec`）**：

```python
def map_spec(a):
    return a + 10
```

- **启动配置（Launch Configuration）**：
  - `threadsperblock = Coord(4, 1)`（即 `blockDim.x = 4, blockDim.y = 1`，每块 4 个线程）
  - `blockspergrid = Coord(3, 1)`（即 `gridDim.x = 3, gridDim.y = 1`，共启动 3 个块）
  - 网格总线程数：$3 \times 4 = 12 > 9$，末尾 Block 存在 3 个冗余线程。
- **原题模板签名**：

```python
def map_block_test(cuda):
    def call(out, a, size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        # FILL ME IN (roughly 2 lines)

    return call


SIZE = 9
out = np.zeros((SIZE,))
a = np.arange(SIZE)
problem = CudaProblem(
    "Blocks",
    map_block_test,
    [a],
    out,
    [SIZE],
    threadsperblock=Coord(4, 1),
    blockspergrid=Coord(3, 1),
    spec=map_spec,
)
problem.show()
```

### 原版可视化图解

![GPU Puzzle 6 Blocks 原版数据流图解：3 个 Block（Block 0 0、Block 1 0、Block 2 0）各自包含 4 个线程，依次接管向量 a 的前 4 位、中 4 位与最后 1 位（Block 2 0 的后 3 个线程被 Guard 屏蔽）](/assets/images/gpu/gpu_puzzle_6_blocks_c31_1.svg)

观察图解中的三个灰色方框：
- `Block 0 0` 的 4 个线程分别映射全局索引 `0, 1, 2, 3`。
- `Block 1 0` 的 4 个线程分别映射全局索引 `4, 5, 6, 7`。
- `Block 2 0` 只有第一个红色线程（`threadIdx.x = 0`）映射到有效索引 `8`；其余 3 个线程（`threadIdx.x = 1, 2, 3`，对应全局索引 `9, 10, 11`）被 Guard 屏蔽，不产生任何读写连线。

### 二级层级坐标与 Grid 尺寸推导

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · CUDA 一维二级寻址与向上取整分块公式</div>

CUDA 将整个计算网格组织为 **Grid → Block → Thread** 的两级层次结构。任何线程要定位一维全局数组中的唯一元素，必须将"当前 Block 之前所有块跨越的线程总数"加上"本块内的局部偏移"：

$$i = \text{cuda.blockIdx.x} \times \text{cuda.blockDim.x} + \text{cuda.threadIdx.x}$$

其中各内置只读寄存器的含义与取值范围为：
- `cuda.blockDim.x`：每个 Block 在 X 维的线程数（即 `TPB`，本题为 $4$）。
- `cuda.blockIdx.x`：当前 Block 在 Grid 中的编号，取值 $[0, \text{gridDim.x} - 1]$（本题为 $0, 1, 2$）。
- `cuda.threadIdx.x`：当前线程在所属 Block 内的局部编号，取值 $[0, \text{blockDim.x} - 1]$（本题为 $0, 1, 2, 3$）。

为确保覆盖全部 `SIZE` 个元素，启动 Grid 时所需的最小块数必须使用**整数向上取整（Ceiling Division）**：

$$\text{gridDim.x} = \left\lceil \frac{\text{SIZE}}{\text{blockDim.x}} \right\rceil = \frac{\text{SIZE} + \text{blockDim.x} - 1}{\text{blockDim.x}} \quad (\text{整数整除})$$

代入本题参数：$(9 + 4 - 1) \mathbin{//} 4 = 12 \mathbin{//} 4 = 3$。

</div>

逐块展开本题全部 12 个线程的全局映射关系：

| Block 坐标 `blockIdx.x` | 局部坐标 `threadIdx.x` | 全局索引 $i = 4 \cdot \text{blockIdx.x} + \text{threadIdx.x}$ | 守卫判断 `i < 9` | 执行动作 |
| :---: | :---: | :---: | :---: | :--- |
| `0` | `0, 1, 2, 3` | `0, 1, 2, 3` | 全部 `True` | `out[0..3] = a[0..3] + 10` |
| `1` | `0, 1, 2, 3` | `4, 5, 6, 7` | 全部 `True` | `out[4..7] = a[4..7] + 10` |
| `2` | `0` | `8` | `True` | `out[8] = a[8] + 10` |
| `2` | `1, 2, 3` | `9, 10, 11` | 全部 `False` | 跳过（防止越界访问） |

<div markdown="1" class="intuition-box">
<div class="box-label">硬件视角 · 为什么 CUDA 强行要求"块独立性"？</div>

CUDA 执行模型明确规定：**同一 Grid 内的不同 Block 必须可以以任意顺序、并发或串行地执行，且彼此之间不能通过 `cuda.syncthreads()` 同步**。这种设计使同一份二进制核函数（PTX/SASS）无需修改就能透明扩展到不同规模的 GPU：
- 若某块 GPU 有 28 个 SM，硬件调度器（GigaThread Engine）每次派发一批 Block，某 SM 完成一个 Block 后立即补领下一个；
- 若换到拥有 132 个 SM 的 H100，3 个乃至数万个 Block 会被同时分散到所有 SM 上并行吞吐。

</div>

{% details 思路提示（先思考再展开） %}

1. 模板已经为你算好了全局索引 `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`，切勿再使用 `cuda.threadIdx.x` 直接索引 `a` 或 `out`——否则所有 3 个 Block 都会反复覆写 `out[0..3]`！
2. 思考为什么多块场景下依然必须加 Guard：因为 `SIZE = 9` 无法被 `blockDim.x = 4` 整除，最后一个 Block（`blockIdx.x = 2`）必然多出 $3 \times 4 - 9 = 3$ 个越界线程。
3. 在 `if i < size:` 保护下完成 `out[i] = a[i] + 10` 即可。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
def map_block_test(cuda):
    def call(out, a, size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        if i < size:
            out[i] = a[i] + 10

    return call
```

**逐行剖析**：
- **第 3 行**：计算当前线程对应的 1D 全局线性索引 `i`（等价于 Numba 内置快捷函数 `i = cuda.grid(1)`，但手写展开式能清晰暴露硬件寄存器来源）。
- **第 4 行**：全局越界守卫 `if i < size:`。只有当 `i` 落在 `[0, 8]` 区间时才允许访存，精准拦截 `Block 2 0` 中 `i = 9, 10, 11` 三个尾部线程。
- **第 5 行**：每个有效线程完成 1 次全局读取（`a[i]`）、1 次标量加法与 1 次全局写入（`out[i]`）。
- **访存指标（Max Per Thread）**：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| 1 | 1 | 0 | 0 |

{% enddetails %}

### 常见踩坑点与硬件性能洞察

1. **混用 `local_i` 与全局索引 `i`**：初学多块编程时容易写出 `if i < size: out[local_i] = a[i] + 10` 或漏改其中一处。这会引发跨 Block 的写竞争（Data Race），不同 Block 竞相覆盖 `out[0..3]`，而 `out[4..8]` 保持为 0。
2. **Grid 块数少算一块（整数截断陷阱）**：在自己编写启动代码时，如果误写 `blockspergrid = SIZE // TPB`（即 $9 \mathbin{//} 4 = 2$），则只能覆盖前 8 个元素，索引 `8` 将被静默丢弃。必须始终使用 `(SIZE + TPB - 1) // TPB`。
3. **Warp 内的合并访存与尾部 Warp 分化**：
   - 在真实 GPU 上，`TPB` 通常取 Warp 大小（32）的整数倍（如 128、256、512）。
   - 对于前 $\lfloor \text{SIZE} / 32 \rfloor$ 个完整 Warp，连续 32 个线程读取连续地址 `a[i]`，100% 合并访存，且完全没有控制流分化（Warp Divergence）。
   - 只有整个 Grid 最末尾的**最后一个 Warp** 会触发 `if i < size:` 分化：硬件通过执行掩码（Active Execution Mask）关闭越界 lane 的写使能，对整体吞吐影响微乎其微（$< 1 / \text{gridDim.x}$）。
4. **工程扩展——Grid-Stride Loop（网格跨步循环）**：如果输入数组极大或希望固定 Block 数以复用线程初始化开销，可在核函数内用循环步进 `stride = cuda.gridDim.x * cuda.blockDim.x`：

```python
stride = cuda.gridDim.x * cuda.blockDim.x
idx = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
while idx < size:
    out[idx] = a[idx] + 10
    idx += stride
```

即便 `gridDim.x * blockDim.x < size`，这种模式也能保证正确处理任意长度的数组，且依然保持每个 Warp 内相邻线程的单位步长合并访存。

---

## Puzzle 7：Blocks 2D（2D 多块网格与瓦片映射）

### 原题规格与约束

> **题目要求**：在二维张量上实现与 Puzzle 6 相同的核函数（每个位置加 10 存入 `out`）。在两个维度上，每个 Block 的线程数均**少于**数组 `a` 的尺寸。

- **输入与输出张量**：
  - `a = np.ones((SIZE, SIZE))`，形状为 `(5, 5)`，所有元素均为 `1.0`。
  - `out = np.zeros((SIZE, SIZE))`，形状为 `(5, 5)`。
  - 标量参数：`args = [SIZE]`，其中 `SIZE = 5`。
- **NumPy 参考规格（`spec = map_spec`）**：

```python
def map_spec(a):
    return a + 10
```

- **启动配置（Launch Configuration）**：
  - `threadsperblock = Coord(3, 3)`（`blockDim = (3, 3)`，每块 9 个线程）
  - `blockspergrid = Coord(2, 2)`（`gridDim = (2, 2)`，共 $2 \times 2 = 4$ 个块）
  - 网格总线程数：$4 \times 9 = 36$ 个线程，铺成一个 $6 \times 6$ 的虚拟线程平面，覆盖 $5 \times 5 = 25$ 个有效矩阵位置，共 11 个线程位于越界边缘。
- **原题模板签名**：

```python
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

### 原版可视化图解

![GPU Puzzle 7 Blocks 2D 原版数据流图解：2×2 个 Block（每个 3×3 线程）将 5×5 矩阵划分为 4 块瓦片，Block 0 0 满载，Block 1 0 与 Block 0 1 各屏蔽 3 个边缘线程，Block 1 1 屏蔽 5 个角落线程](/assets/images/gpu/gpu_puzzle_7_blocks_2d_c34_1.svg)

图解中 4 个灰色方框对应 2D Grid 中的 4 个 Block，清晰展示了二维分块（2D Tiling）的几何分区：
- `Block 0 0`（左上）：覆盖 $i \in [0, 2],\; j \in [0, 2]$，共 9 个有效元素，满载无屏蔽。
- `Block 1 0`（右上）：覆盖 $i \in [3, 5],\; j \in [0, 2]$，$i = 5$ 的 3 个线程越界屏蔽，6 个有效。
- `Block 0 1`（左下）：覆盖 $i \in [0, 2],\; j \in [3, 5]$，$j = 5$ 的 3 个线程越界屏蔽，6 个有效。
- `Block 1 1`（右下）：覆盖 $i \in [3, 5],\; j \in [3, 5]$，仅 $(3,3), (3,4), (4,3), (4,4)$ 这 4 个线程有效，其余 5 个（满足 $i=5$ 或 $j=5$）全部被 Guard 屏蔽。

### 2D 全局坐标与分块瓦片推导

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · 二维 Grid × 二维 Block 坐标展开</div>

二维分块将 X 轴与 Y 轴解耦为两条独立的一维全局坐标公式：

$$i = \text{cuda.blockIdx.x} \times \text{cuda.blockDim.x} + \text{cuda.threadIdx.x}$$

$$j = \text{cuda.blockIdx.y} \times \text{cuda.blockDim.y} + \text{cuda.threadIdx.y}$$

每个维度独立使用向上取整公式计算 Grid 尺寸：

$$\text{gridDim.x} = \left\lceil \frac{\text{SIZE}}{\text{blockDim.x}} \right\rceil = \left\lceil \frac{5}{3} \right\rceil = 2, \qquad \text{gridDim.y} = \left\lceil \frac{\text{SIZE}}{\text{blockDim.y}} \right\rceil = \left\lceil \frac{5}{3} \right\rceil = 2$$

整个 2D 平面上的活跃线程总数精确等于有效元素数：

$$\underbrace{3 \times 3}_{\text{Block }(0,0)} + \underbrace{2 \times 3}_{\text{Block }(1,0)} + \underbrace{3 \times 2}_{\text{Block }(0,1)} + \underbrace{2 \times 2}_{\text{Block }(1,1)} = 9 + 6 + 6 + 4 = 25 = 5^2$$

</div>

{% details 思路提示（先思考再展开） %}

1. 模板第 1 行已经给出了 X 轴全局坐标 `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`，仿照相同结构写出 Y 轴全局坐标 `j`（把 `.x` 全部替换为 `.y`）。
2. 检查两个全局坐标是否均严格小于 `size`（`if i < size and j < size:`）。切勿拿局部坐标 `threadIdx.x` / `threadIdx.y` 与 `size` 比较！
3. 在 Guard 保护下对二维矩阵元素执行 `out[i, j] = a[i, j] + 10`。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
def map_block2D_test(cuda):
    def call(out, a, size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        if i < size and j < size:
            out[i, j] = a[i, j] + 10

    return call
```

**逐行剖析**：
- **第 3–4 行**：分别沿 Grid 的 X 轴和 Y 轴计算二维全局坐标 `(i, j)`（等价于 Numba 快捷调用 `i, j = cuda.grid(2)`）。
- **第 5 行**：双维全局越界守卫 `if i < size and j < size:`，将 36 个线程裁切为合法的 $5 \times 5 = 25$ 个元素。注意不能写成 `or`，否则 `i = 5, j = 0` 会穿透保护导致越界崩溃。
- **第 6 行**：直接以全局二维下标完成读取、加 10 与写回。
- **访存指标（Max Per Thread）**：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| 1 | 1 | 0 | 0 |

**非方阵（Rectangular Matrix）推广**：本题 `a` 为方阵 `(SIZE, SIZE)`，因此只传入单个 `size`。在真实工程中，对于形状为 `(M, N)` 的矩形矩阵，必须同时传入 `M, N` 并分别校验两个维度：
- 若沿用 `i` 为行、`j` 为列，则判断 `if i < M and j < N:`；
- 更优的生产写法（见下文合并访存分析）则是 `row` 对齐 `.y`、`col` 对齐 `.x`，判断 `if row < M and col < N:`。

{% enddetails %}

### 常见踩坑点

1. **Y 轴公式误写成 `.x`**：拷贝粘贴第 1 行时漏改 `blockDim.x` 或 `threadIdx.x`（例如写成 `j = cuda.blockIdx.y * cuda.blockDim.x + cuda.threadIdx.y`）。在正方形 Block（如 `3×3`）上这类 Bug 碰巧隐藏不报错，但一旦换成长方形 Block（如 `32×8`），全局索引会立刻错位越界。
2. **用 `or` 替代 `and` 做双维守卫**：`if i < size or j < size:` 会放行所有单维越界的边缘线程（如 `(5, 0)`、`(0, 5)`），直接导致越界读写。
3. **误用 `threadIdx` 做边界判断**：写成 `if cuda.threadIdx.x < size:` 毫无意义（局部坐标最大只有 2，永远小于 5），必须用**全局坐标** `i, j` 与矩阵总尺寸比较。

---

## 深水区：2D 线程映射与行主序合并访存（Memory Coalescing）

完成 Puzzle 5 与 Puzzle 7 后，一个极为关键的硬件性能问题浮出水面：

> **为什么 Puzzle 5 和 Puzzle 7 的原题模板把 `i`（行下标）绑定到 `threadIdx.x`、把 `j`（列下标）绑定到 `threadIdx.y`，但在真实的 CUDA 生产核函数中，工程师几乎总是反过来写——把 `col`（列下标）绑定到 `.x`，把 `row`（行下标）绑定到 `.y`？**

理解这一差异，是跨越"能跑通的玩具核函数"与"打满 HBM 带宽的工业级核函数"的分水岭。

### 1. GPU Warp 线性化顺序 vs 行主序内存布局

在 NVIDIA GPU 硬件中，一个 Block 内的所有线程会被按固定规则线性化，并每 **32 个连续线程** 打包成一个 **Warp**（SM 的最小发射与访存调度单元）：

<div markdown="1" class="formula-card">
<div class="box-label">硬件铁律 · Warp 线性化与 C-Contiguous 行主序地址公式</div>

**① CUDA 线程块线性化顺序（`threadIdx.x` 变化最快）**：

$$\text{tid}_{\text{linear}} = \text{threadIdx.x} + \text{blockDim.x} \cdot \text{threadIdx.y} + \text{blockDim.x} \cdot \text{blockDim.y} \cdot \text{threadIdx.z}$$

因此，**同一个 Warp 内相邻的 lane（`lane_id = 0, 1, 2, ..., 31`）必然沿着 `threadIdx.x` 方向连续递增**（在 `blockDim.x` 达到 32 之前，`threadIdx.y` 保持不变）。

**② NumPy / PyTorch 行主序（Row-Major / C-Contiguous）线性物理地址（列索引 `col` 变化最快）**：

对于形状为 $(M, N)$、元素字节宽为 $S$（如 FP32 时 $S = 4\text{ B}$）的二维矩阵 `A[row, col]`，其显存字节偏移为：

$$\text{Addr}(A[\text{row}, \text{col}]) = \text{Base}_A + (\text{row} \cdot N + \text{col}) \cdot S$$

相邻两列元素 `A[row, col]` 与 `A[row, col + 1]` 在 HBM 中地址紧密相连（步长 $= S = 4\text{ B}$）；而相邻两行同列元素 `A[row, col]` 与 `A[row + 1, col]` 在 HBM 中相隔一整行（步长 $= N \cdot S$ 字节）。

</div>

### 2. 两种绑定方案的硬件事务对比

假设矩阵为 FP32（4 字节），尺寸 $M = N = 1024$，采用常见二维线程块 `blockDim = (32, 8)`（每个 Warp 恰好完整对应 `threadIdx.x` 从 `0` 到 `31`、固定某个 `threadIdx.y` 的 32 个线程）。现代 NVIDIA GPU 的 L2 Cache / HBM 访存粒度为 **32-byte Sector**（每条 L1 Cache Line 为 128 字节，含 4 个 Sector）。

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">

#### 方案 A：原题模板映射（`i ↔ .x, j ↔ .y`）

```python
i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
if i < size and j < size:
    out[i, j] = a[i, j] + 10
```

- **同 Warp 32 线程访问模式**：`a[0, j], a[1, j], ..., a[31, j]`（沿列纵向跨越）。
- **相邻 lane 字节步长**：$\Delta = N \times 4\text{ B} = 4096\text{ B}$。
- **L2 Sector 事务数**：32 个线程落在 32 个彼此分散的 32-byte Sector 中，单条 `LDG.E` 指令触发 **32 次 Sector 传输**（共搬运 $32 \times 32 = 1024\text{ B}$）。
- **有效带宽利用率**：每个 32-byte Sector 只用到了 4 字节，利用率暴跌至 $128 / 1024 = \mathbf{12.5\%}$（$8\times$ 带宽浪费）！

</div>
<div markdown="1" class="compare-card">

#### 方案 B：生产合并访存映射（`col ↔ .x, row ↔ .y`）

```python
col = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
row = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
if row < M and col < N:
    out[row, col] = a[row, col] + 10
```

- **同 Warp 32 线程访问模式**：`a[row, 0], a[row, 1], ..., a[row, 31]`（沿行横向连续）。
- **相邻 lane 字节步长**：$\Delta = 1 \times 4\text{ B} = 4\text{ B}$（**单位步长 / Unit Stride**）。
- **L2 Sector 事务数**：32 个线程恰好拼满 128 字节连续空间，合并为仅 **4 次连续 Sector 传输**（1 条 128-byte L1 Cache Line）。
- **有效带宽利用率**：搬运的 128 字节全部被 Warp 消费，利用率达到 $\mathbf{100\%}$！

</div>
</div>

### 3. 回看 Puzzle 5（Broadcast）的合并访存优化

将同样的硬件定律套用到 Puzzle 5（`out[row, col] = a[row, 0] + b[0, col]`）中，效果更加惊人：

| 访存操作 | 模板映射（`local_i = threadIdx.x, local_j = threadIdx.y`） | 生产映射（`row = threadIdx.y, col = threadIdx.x`） |
| :--- | :--- | :--- |
| **读 `a[row, 0]`** | 步长 $= 4\text{ B}$（因 `a` 形状为 `(N, 1)`，内存连续），合并读 | 同 Warp 32 线程读取**同一地址** `a[row, 0]`，触发 **1 次 Sector + 硬件 Warp 广播** |
| **读 `b[0, col]`** | 同 Warp 读取同一地址 `b[0, col]`，硬件广播 | 步长 $= 4\text{ B}$，**100% 合并读**（4 Sectors） |
| **写 `out[row, col]`** | 步长 $= 4N\text{ B}$，**非合并写**（32 Sectors，利用率 12.5%） | 步长 $= 4\text{ B}$，**100% 合并写**（4 Sectors，利用率 100%） |

可以看出，在方阵尺寸下（或相应把 `blockspergrid` 与 `threadsperblock` 的 `(x, y)` 对应配置为 `(ceil(N/Bx), ceil(M/By))` 与 `(Bx, By)`），把最内层连续维度（列 `col`）绑定到 `.x` 能让读 `a`、读 `b`、写 `out` **全部处于最优硬件模式**。

<div markdown="1" class="intuition-box">
<div class="box-label">为什么 GPU Puzzles 教材的模板采用 i ↔ .x、j ↔ .y？</div>

阅读 `upstream-gpu/lib.py` 中的 Chalk 绘图源码（第 183 行）就能立刻明白原因：
```python
rectangle(1, 1).translate(i, j).named((name, i, j))
```
作者 Sasha Rush 在可视化绘图中把数组第 0 轴 `i` 画在了屏幕水平 X 方向、第 1 轴 `j` 画在了屏幕竖直 Y 方向，因此为了令代码中的 `x / y` 与图示的左右 / 上下坐标直觉一致，原题模板统一沿用了 `i ↔ .x`、`j ↔ .y` 的记法。在刷 GPU Puzzles 核对图示时完全可以遵循模板记法；但只要进入真实 PyTorch / CUDA / C++ 算子开发（以及后文 Triton 的 `off_0[:, None] * N1 + off_1[None, :]` 指针构造），请务必牢记：**永远让变化最快的线程维度 `threadIdx.x` 对齐内存中步长为 1 的最内层张量维度！**

</div>

---

## 本章小结与下章衔接

| 题目 | 维度与启动配置 | 核心机制 | 每线程访存（G-R / G-W） | 为后续章节奠定的基础 |
| :--- | :--- | :--- | :---: | :--- |
| **Puzzle 5 · Broadcast** | 1 块 × `(3, 3)` 线程 → `(2, 2)` | 2D 显式零下标广播 `a[i, 0] + b[0, j]` 与双维 Guard | 2 / 1 | Triton P3/P4 外积广播与 2D Mask |
| **Puzzle 6 · Blocks** | `(3, 1)` 块 × `(4, 1)` 线程 → `(9,)` | `i = blockIdx.x * blockDim.x + threadIdx.x` | 1 / 1 | 任意长度向量分块、GPU P8–P12 共享内存分块 |
| **Puzzle 7 · Blocks 2D** | `(2, 2)` 块 × `(3, 3)` 线程 → `(5, 5)` | 双维 Grid/Block 全局坐标 + 2D 边缘裁切 | 1 / 1 | GPU P14 分块矩阵乘（Tiled GEMM）坐标骨架 |

至此，所有线程仍然只与**片外全局显存（HBM）**直接交互，且线程之间完全没有数据交换（Embarrassingly Parallel）。从下一章 **GPU Puzzles 8–10** 起，我们将面对需要相邻元素协作的任务（Pooling 滑动求和与 Dot Product 点积归约）——引入片上高速 **Shared Memory（`cuda.shared.array`）** 与块内屏障同步 **`cuda.syncthreads()`**，正式进入高性能 GPU 算子的核心领地。
