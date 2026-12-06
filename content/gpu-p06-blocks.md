---
title: GPU Puzzle 6：Blocks（1D 线程块全局寻址）
---

前五道题（[GPU Puzzle 1](../gpu-p01-map/) 至 [GPU Puzzle 5](../gpu-p05-broadcast/)）都在单个 Thread Block 内运行，只依赖块内局部坐标 `cuda.threadIdx`。一旦张量长度超过单个 Block 所能容纳的线程上限，就必须启用多个 Block 组成 1D Grid，并引入二级全局寻址公式 `blockIdx.x * blockDim.x + threadIdx.x` 与尾部越界守卫。

## 题目规格与张量布局

原题（GPU-Puzzles Cell 29–32）要求实现一个 1D 逐元素加常数核函数，将向量 `a` 的每个元素加 `10` 并写入 `out`，但**每个 Block 的线程数严格小于向量长度**。

> **原题提示**：一个 Block 是一组线程。单个 Block 能包含的线程数量存在硬件上限，但我们可以启动大量彼此独立的 Block；内建变量 `cuda.blockIdx` 标明了当前线程隶属于哪一个 Block。

| 配置项 | 本题精确取值 | 含义与硬件对应 |
| :--- | :--- | :--- |
| **数学规范 `map_spec`** | $\text{out}[i] = a[i] + 10,\; i \in \{0, 1, \dots, 8\}$ | 1D 逐元素仿射映射，各元素间无数据依赖 |
| **输入张量 `a`** | `np.arange(9)`，形状 `(9,)` | 值为 `[0, 1, 2, 3, 4, 5, 6, 7, 8]` |
| **输出张量 `out`** | `np.zeros((9,))`，形状 `(9,)` | 目标结果 `[10, 11, 12, 13, 14, 15, 16, 17, 18]` |
| **显式尺寸参数 `size`** | `SIZE = 9` | 通过 `CudaProblem` 的 `args=[SIZE]` 传入核函数 |
| **每块线程数 `threadsperblock`** | `Coord(4, 1)` | `cuda.blockDim.x = 4`，`cuda.blockDim.y = 1` |
| **网格块数 `blockspergrid`** | `Coord(3, 1)` | `cuda.gridDim.x = 3`，`cuda.gridDim.y = 1` |
| **总启动线程数 vs 有效元素数** | $3 \times 4 = 12 > 9$ | 末尾 `Block(2, 0)` 存在 $3$ 个越界空闲线程 |
| **期望访存指标（Max Per Thread）** | `Global Reads = 1`，`Global Writes = 1` | `Shared Reads = 0`，`Shared Writes = 0` |

![GPU Puzzle 6 原始 Chalk 启动示意图（Blocks）：顶部 4 个彩色机器人代表单个 Block 内的 4 个线程（threadIdx.x = 0, 1, 2, 3），下方并排展示 3 个独立灰框（Block 0 0、Block 1 0、Block 2 0），每个 Block 均共享访问长度为 9 的全局向量 a 与 out，尚未连线表示核函数主体待填写](/assets/images/gpu/gpu_puzzle_6_blocks_c31_1.svg)

观察图示的两个关键结构事实：

1. **块内局部编号复用于每个 Block**：三个灰框顶部共用同一组 4 个机器人图标，说明 `Block 0 0`、`Block 1 0`、`Block 2 0` 各自的线程都拥有完全相同的局部坐标 `threadIdx.x ∈ {0, 1, 2, 3}`。
2. **全局内存视图跨块共享**：三个 Block 看到的都是同一份长度为 9 的全局数组 `a` 和 `out`；如果核函数不引入 `blockIdx.x`，三个 Block 就会全部挤在 `a[0..3]` 与 `out[0..3]` 上重复读写，而 `4..8` 永远不会被触及。

## 原版起步代码与测试脚手架

以下为原版 Notebook（Cell 14 的 `map_spec` 与 Cell 31–32）的完整代码，未删节任何参数：

```python
def map_spec(a):
    return a + 10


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

完成填充后，运行数值验证单元：

```python
problem.check()
```

`CudaProblem` 在 `problem.show()` 中以纯 Python 符号执行方式遍历 `blockspergrid.enumerate()` 与 `threadsperblock.enumerate()`，为每个线程注入对应的 `Cuda(block, threadsperblock, pos)` 对象并检查数组下标边界；在 `problem.check()` 中则通过 `numba.cuda.jit(fn)[(3, 1), (4, 1)](out, a, 9)` 编译启动，并用 `np.testing.assert_allclose` 比对输出与 `map_spec(a)`。

## 硬件机制与全局索引数学推导

### 为什么不能把所有线程塞进一个 Block？

在 CUDA 硬件架构中，GPU 由多个**流多处理器**（Streaming Multiprocessor，SM）构成，调度硬件以 **Thread Block**（PTX 术语称 CTA，Cooperative Thread Array）为原子单位进行分配：

1. **单块线程数硬上限**：每个 Thread Block 必须完整驻留在**同一颗 SM** 上，以共享该 SM 的片上 Shared Memory 与同步屏障。现代 NVIDIA GPU（从 Volta/Ampere 到 Hopper/Blackwell）对单个 Block 的总线程数硬性限制为 $\text{blockDim}.x \times \text{blockDim}.y \times \text{blockDim}.z \le 1024$，同时受限于该 SM 的寄存器文件总量（如 64K 个 32-bit 寄存器）与共享内存容量。
2. **多 SM 并行吞吐要求**：即使某个张量长度 $N \le 1024$ 能装进 1 个 Block，只启动 1 个 Block 也只会占用整张显卡中的 1 颗 SM，其余 SM（例如 H100 的 132 颗 SM）将完全闲置。只有把计算切分为足够多的独立 Block 组成 **Grid**，硬件调度器才能将不同 Block 分发到全部 SM 上并行执行，并通过多块驻留隐藏显存访问延迟。

因此，CUDA 采用**两级正交坐标系**：Grid 维度的 `blockIdx` 定位线程块，Block 维度的 `threadIdx` 定位块内线程，`blockDim` 记录每个 Block 的尺寸。

### 二级坐标线性化与无冲突双射证明

<div class="formula-card">
<div class="box-label">核心推导：1D 全局坐标公式与最小网格数</div>

设有效向量长度为 $N = \text{size}$，每块线程数为 $B = \text{blockDim}.x \ge 1$，网格块数为 $G = \text{gridDim}.x \ge 1$。第 $b$ 个 Block（$b = \text{blockIdx}.x \in \{0, 1, \dots, G-1\}$）负责全局下标的连续半开区间：

$$I_b = [\, b \cdot B,\; (b + 1) \cdot B \,)$$

块内第 $t$ 个线程（$t = \text{threadIdx}.x \in \{0, 1, \dots, B-1\}$）在该区间内偏移 $t$ 位，得到全局线性索引：

$$i(b, t) = b \cdot B + t = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x$$

**无重叠、无遗漏的严格证明（带余除法）**：对任意整数 $i \in \{0, 1, \dots, G \cdot B - 1\}$，将其除以正整数 $B$，根据整数带余除法定理，存在**唯一**的商 $b$ 与余数 $t$ 满足：

$$i = b \cdot B + t, \qquad b = \left\lfloor \frac{i}{B} \right\rfloor \in [0, G-1], \qquad t = i \bmod B \in [0, B-1]$$

由此证明映射 $(b, t) \mapsto i$ 是 $\{0,\dots,G-1\} \times \{0,\dots,B-1\} \to \{0,\dots,G B - 1\}$ 的**严格双射**：
- **单射性**保证不存在两个不同线程算出相同的 $i$，从而天然消除对 `out[i]` 的写后写（WAW）数据竞态；
- **满射性**保证 $[0, G B - 1]$ 内不存在漏算的空洞。

**最小网格块数 $G_{\min}$ 的整数向上取整公式**：为覆盖全部有效下标 $[0, N - 1]$，必须满足 $G \cdot B \ge N$，即 $G \ge N / B$。最小正整数解为：

$$G_{\min} = \left\lceil \frac{N}{B} \right\rceil = \left\lfloor \frac{N + B - 1}{B} \right\rfloor$$

分情况验证该整数表达式的精确性：
- 若 $N = k B$（整除）：$\left\lfloor \dfrac{kB + B - 1}{B} \right\rfloor = k + \left\lfloor \dfrac{B - 1}{B} \right\rfloor = k + 0 = k = \left\lceil \dfrac{N}{B} \right\rceil$。
- 若 $N = k B + r$（$1 \le r \le B - 1$）：因 $B \le r + B - 1 \le 2B - 2 < 2B$，故 $\left\lfloor \dfrac{kB + r + B - 1}{B} \right\rfloor = k + 1 = \left\lceil \dfrac{N}{B} \right\rceil$。

代入本题参数 $N = 9$、$B = 4$：

$$G_{\min} = \left\lfloor \frac{9 + 4 - 1}{4} \right\rfloor = \left\lfloor \frac{12}{4} \right\rfloor = 3$$

尾块（$b = G_{\min} - 1 = 2$）的起始下标为 $2 \times 4 = 8$，剩余有效元素数为：

$$N_{\text{tail}} = N - (G_{\min} - 1) \cdot B = 9 - 8 = 1$$

越界被屏蔽的线程数为：

$$T_{\text{oob}} = G_{\min} \cdot B - N = 12 - 9 = 3$$

</div>

### 本题全部 12 个线程的完整执行追踪表

将 `blockspergrid = Coord(3, 1)`、`threadsperblock = Coord(4, 1)` 与 `size = 9` 代入公式，Grid 内全部 12 个线程的执行状态如下表所示：

| 线程块 `blockIdx.x` | 块内线程 `threadIdx.x` | 全局索引 `i = blockIdx.x * 4 + threadIdx.x` | 边界判断 `i < 9` | 全局访存操作 | 线程状态 |
| :---: | :---: | :---: | :---: | :--- | :---: |
| `0` | `0` | `0 * 4 + 0 = 0` | `True` | `out[0] = a[0] + 10`（`0 -> 10`） | 活跃计算 |
| `0` | `1` | `0 * 4 + 1 = 1` | `True` | `out[1] = a[1] + 10`（`1 -> 11`） | 活跃计算 |
| `0` | `2` | `0 * 4 + 2 = 2` | `True` | `out[2] = a[2] + 10`（`2 -> 12`） | 活跃计算 |
| `0` | `3` | `0 * 4 + 3 = 3` | `True` | `out[3] = a[3] + 10`（`3 -> 13`） | 活跃计算 |
| `1` | `0` | `1 * 4 + 0 = 4` | `True` | `out[4] = a[4] + 10`（`4 -> 14`） | 活跃计算 |
| `1` | `1` | `1 * 4 + 1 = 5` | `True` | `out[5] = a[5] + 10`（`5 -> 15`） | 活跃计算 |
| `1` | `2` | `1 * 4 + 2 = 6` | `True` | `out[6] = a[6] + 10`（`6 -> 16`） | 活跃计算 |
| `1` | `3` | `1 * 4 + 3 = 7` | `True` | `out[7] = a[7] + 10`（`7 -> 17`） | 活跃计算 |
| `2` | `0` | `2 * 4 + 0 = 8` | `True` | `out[8] = a[8] + 10`（`8 -> 18`） | 活跃计算 |
| `2` | `1` | `2 * 4 + 1 = 9` | `False` | 无访存（Guard 拦截） | 屏蔽空转 |
| `2` | `2` | `2 * 4 + 2 = 10` | `False` | 无访存（Guard 拦截） | 屏蔽空转 |
| `2` | `3` | `2 * 4 + 3 = 11` | `False` | 无访存（Guard 拦截） | 屏蔽空转 |

### 尾块边界守卫交互实验

在真实硬件上，所有 Block 的尺寸 `blockDim.x` 必须完全一致，无法单独把最后一个 Block 缩窄为 1 个线程。因此，[GPU Puzzle 3](../gpu-p03-guards/) 引入的边界守卫在多块分片中成为**尾块（Tail Block）的刚性标配**。

使用下方交互检查器直观观察满载块与尾块的线程掩码行为：

- **模拟满载块 `Block(0, 0)` 与 `Block(1, 0)`**：将 `TPB` 设为 `4`、`N` 设为 `4`，观察 4 个线程全部满载激活，越界风险归零。
- **模拟本题尾块 `Block(2, 0)`**：保持 `TPB = 4`，将 `N` 拖至 `1`（对应尾块起始基址 $8$ 之后的剩余有效长度 $9 - 8 = 1$），观察仅 `tid = 0` 执行有效写回（全局位置 `out[8]`），`tid = 1, 2, 3` 全部进入 `GUARD` 状态。
- **观察非对齐余数规律**：将 `TPB` 调至 `8`，依次拖动 `N = 1..8`，验证被屏蔽线程数始终满足 $\max(0, \text{TPB} - N_{\text{rem}})$，以及无 Guard 时的越界写风险。

<div data-widget="pz-thread-grid"></div>

<div class="intuition-box">
<div class="box-label">硬件执行透视：合并访存、块独立性与跨框架对照</div>

1. **连续线程对应连续地址（合并访存 Coalescing）**：在每个 Block 内，相邻线程 `threadIdx.x = 0, 1, 2, 3` 访问的全局地址分别为 `a[4b + 0], a[4b + 1], a[4b + 2], a[4b + 3]`，步长为 1。在真实 GPU 上（典型 `TPB = 128` 或 `256`，Warp 宽度为 32 线程），同一 Warp 内 32 个线程发出的 FP32 读取恰好落在一个连续的 $32 \times 4 = 128\text{ B}$ 缓存行内，内存控制器可将其合并为单次事务。
2. **Block 间无执行顺序保证**：GPU 硬件不保证 `Block 0` 先于 `Block 1` 或 `Block 2` 完成；它们可能同时运行在 3 颗不同 SM 上，也可能以任意次序轮转执行。由于 `out[i] = a[i] + 10` 各位置完全独立，任意执行次序均产出确定性结果。
3. **与 Triton 块级抽象的精确对应**：本节的多块寻址模式在 [Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/) 中对应几乎逐符号同构的向量化写法——`pid = tl.program_id(0)` 对应 `blockIdx.x`，`offs = pid * B0 + tl.arange(0, B0)` 对应 `blockIdx.x * blockDim.x + threadIdx.x`，`mask = offs < N0` 对应标量守卫 `if i < size:`。

</div>

## 完整参考题解与逐行剖析

建议先自行补全两行核心逻辑，再展开下方参考实现核对：

<details class="problem-details"><summary>展开完整参考题解与逐行剖析</summary>
<div class="details-body">

```python
def map_block_test(cuda):
    def call(out, a, size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        if i < size:
            out[i] = a[i] + 10

    return call
```

**逐行剖析**：

1. **`i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`**（起步代码已给出）：
   - 将二维坐标 `(blockIdx.x, threadIdx.x)` 映射为全局唯一的 1D 线性索引 `i ∈ [0, 11]`。
   - 这里必须使用 `cuda.blockDim.x` 而非硬编码常量 `4`，从而保证核函数在任意合法 `threadsperblock` 配置下都保持正确。
2. **`if i < size:`**：
   - 拦截尾块中满足 `i >= 9` 的线程（`Block(2, 0)` 的 `threadIdx.x = 1, 2, 3`，对应 `i = 9, 10, 11`）。
   - 因为只有 `i < size` 的线程会访问 `a[i]` 与 `out[i]`，符号追踪器 `Table.__getitem__` / `Table.__setitem__` 不会触发越界断言，真实 GPU 也不会产生非法显存访存。
3. **`out[i] = a[i] + 10`**：
   - 每个活跃线程执行 1 次全局内存读（`a[i]`）、1 次标量加法与 1 次全局内存写（`out[i]`）。
   - 在 Chalk 可视化中，`Block 0 0` 将出现 4 条弧线（连向 `0..3`），`Block 1 0` 出现 4 条弧线（连向 `4..7`），`Block 2 0` 仅出现 1 条红色弧线（`tid = 0` 连向 `8`）。
   - `problem.show()` 输出的访存计分表为：`Global Reads = 1`、`Global Writes = 1`、`Shared Reads = 0`、`Shared Writes = 0`，满足最优下界。

</div>
</details>

## 常见错误与工程陷阱

| 错误模式 | 典型错误代码 | 底层后果与现象 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **漏写尾块 Guard** | 直接写 `out[i] = a[i] + 10` | `Block(2, 0)` 中 `i = 9, 10, 11` 越界：`lib.py` 直接抛出 `IndexError` / `AssertionError`；真实 GPU 触发非法显存写或静默污染相邻张量 | 任何多块核函数都必须保留 `if i < size:`（即便测试样例恰好整除，也不能省略） |
| **退化回局部索引** | `if cuda.threadIdx.x < size: out[cuda.threadIdx.x] = ...` | 3 个 Block 并发写 `out[0..3]` 引发跨块写竞态，`out[4..8]` 保持 `0`，数值校验失败 | 访存全局数组必须使用全局坐标 `i`，而非局部坐标 `threadIdx.x` |
| **步长误乘 `gridDim.x`** | `i = cuda.blockIdx.x * cuda.gridDim.x + cuda.threadIdx.x` | 本例中 `gridDim.x = 3 ≠ 4`，导致 `Block 0` 写 `[0..3]`、`Block 1` 写 `[3..6]`、`Block 2` 写 `[6..9]`，在 `i = 3, 6` 发生跨块写冲突并在 `i = 9` 越界；若 `gridDim.x > blockDim.x` 还会漏算空洞 | 块基址步长永远是**每块线程数 `cuda.blockDim.x`**，绝不是网格块数 `gridDim.x` |
| **Off-by-One 上界错位** | `if i <= size:` | 0-based 合法下标为 `[0, size - 1]`，`i == 9` 仍越界 1 个元素 | 严格使用半开区间判断 `if i < size:` |
| **误用 `cuda.syncthreads()`** | 在多块之间试图用 `syncthreads()` 同步，或把 `syncthreads()` 放进 `if i < size:` | 本题无块内共享内存交互，无需任何同步；且 `syncthreads()` **只能同步单个 Block 内部线程**，不能跨 Block 同步；若将其置于尾块 `if i < size:` 内，被跳过的线程永不到达屏障，在真实 GPU 上造成尾块死锁（详见 [GPU Puzzle 8](../gpu-p08-shared/)） | 仅在读写 `cuda.shared.array` 且存在块内线程通信时使用 `syncthreads()`，并确保全块所有线程无条件抵达屏障 |

## 工程自检问答

{% details 自检 1：若数组长度 N = 10000、每块线程数 TPB = 256，至少需要启动多少个 Block？直接用 N // TPB 会发生什么？ %}

1. **最小 Block 数**：
   $$G_{\min} = \left\lfloor \frac{10000 + 256 - 1}{256} \right\rfloor = \left\lfloor \frac{10255}{256} \right\rfloor = 40$$
   总线程数为 $40 \times 256 = 10240$。
2. **尾块覆盖与屏蔽情况**：前 39 个 Block 覆盖 `[0, 9983]`；第 40 个 Block（`blockIdx.x = 39`）覆盖 `[9984, 10239]`，其中前 $10000 - 9984 = 16$ 个线程活跃计算，后 $256 - 16 = 240$ 个线程被 `if i < size:` 屏蔽。
3. **使用 `N // TPB` 的后果**：`10000 // 256 = 39`，总线程数仅为 $39 \times 256 = 9984$，数组末尾最后 16 个元素 `a[9984..9999]` 完全没有被分配到任何线程，导致结果静默丢失尾部计算且不会触发越界报错。

{% enddetails %}

{% details 自检 2：如果将启动网格改为 blockspergrid = Coord(1, 3)、threadsperblock = Coord(4, 1)，原核函数为什么会出错？ %}

当 `blockspergrid = Coord(1, 3)` 时，`gridDim.x = 1`、`gridDim.y = 3`，因此所有 3 个 Block 的 `cuda.blockIdx.x` 恒为 `0`，而 `cuda.blockIdx.y` 分别为 `0, 1, 2`。

此时原公式 `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x` 对三个 Block 都会算出 `i ∈ {0, 1, 2, 3}`，导致三个 Block 全部重复写 `out[0..3]`，`out[4..8]` 保持为 `0`。要匹配 `Coord(1, 3)` 的网格布局，需将块编号改为 `cuda.blockIdx.y`（即 `i = cuda.blockIdx.y * cuda.blockDim.x + cuda.threadIdx.x`）；更标准的做法则是让 Grid 轴与 Block 轴保持一致（均沿 `x` 轴展开），并把 2D 网格留给 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) 的二维矩阵分块。

{% enddetails %}

{% details 自检 3：工程扩展——如果张量长度 N = 10⁹，但希望固定只启动 gridDim.x = 1024 个 Block（每块 256 线程），如何改写本题核函数？ %}

将 1-to-1 固定映射升级为 **Grid-Stride Loop**（网格跨步循环）：每个线程先取初始全局索引 `i`，每处理完一个元素，就沿整个 Grid 的总线程数 `stride = cuda.blockDim.x * cuda.gridDim.x` 向前跃迁，直到越过 `size`：

```python
def call(out, a, size) -> None:
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.blockDim.x * cuda.gridDim.x
    while i < size:
        out[i] = a[i] + 10
        i += stride
```

该模式的三大工程优势：
1. **任意尺寸解耦**：无论 $N$ 多大（甚至超出旧架构 1D Grid 维度上限），固定网格配置均可完整覆盖。
2. **保持合并访存**：同一 Warp 内的连续 32 个线程在每一轮迭代中依然访问连续的 32 个内存地址，跨步跃迁发生在迭代之间而非相邻线程之间。
3. **均摊 Block 创建与初始化开销**：每个常驻线程连续复用多个数据切片，常用于生产级逐元素算子与归约算子。

{% enddetails %}

<div class="takeaway">

**本节核心收束**：1D 多块分块由一条双射寻址公式 `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`、一条向上取整网格公式 $G_{\min} = \lfloor (N + B - 1) / B \rfloor$ 与一道尾块越界守卫 `if i < size:` 共同构成。掌握这三件套后，下一步在 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) 中只需沿 `x`、`y` 两个正交轴同时展开，即可把任意大尺寸的 2D 矩阵切分到多块并行计算中。

</div>
