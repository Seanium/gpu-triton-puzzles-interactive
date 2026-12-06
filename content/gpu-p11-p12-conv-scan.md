---
title: GPU Puzzles 11–12：1D Convolution 与 Prefix Sum
---

前面三道共享内存题（P8–P10）中，所有计算都局限在单个 Thread Block 内部，或仅需每个线程加载一个本地元素。一旦算子需要**跨 Block 边界读取相邻数据**，或在 Block 内部执行**对数级深度的并行规约**，仅靠简单的 `shared[local_i] = a[i]` 就不再够用。

本章精解 GPU Puzzles 的两道核心分水岭题目：

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">Puzzle 11 · 1D Convolution</div>
多 Block 滑窗卷积。引入 **Halo（光晕重叠区）** 概念：每个 Block 需在共享内存中多缓存右侧 `b_size - 1` 个跨界元素，并通过互斥线程分组将每线程全局访存严格压低至 **2 读 1 写**。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">Puzzle 12 · Prefix Sum</div>
块内并行树形规约（Parallel Reduction / Blelloch Up-Sweep）。利用步长翻倍 `stride = 1, 2, 4, ...` 将串行 $O(\text{TPB})$ 求和压缩至 $O(\log_2 \text{TPB})$ 同步深度，并剖析多 Block 两阶段完整前缀和（Scan）扩展方案。
</div>
</div>

---

## Puzzle 11：1D Convolution（一维卷积与 Halo 边界加载）

### 原题规格与约束

题目要求实现通用的一维卷积核函数，计算输入向量 `a` 与卷积核 `b` 的卷积（严格来说是无核翻转、右侧零填充的 1D 互相关）并写入 `out`。核心硬件约束：**每个线程最多只能执行 2 次全局显存读（Global Reads）和 1 次全局显存写（Global Writes）**。

参考规格 `conv_spec`、常量定义与核函数骨架（与原仓库 `GPU_puzzlers.py` 完全一致）：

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
```

本题包含两组由浅入深的测试用例（单 Block 非满载 vs 双 Block 跨界滑窗）：

| 测试用例 | 名称 | `a_size` / `b_size` | 输入向量 `a` / `b` | `blockspergrid` | `threadsperblock` | 核心考察点 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Test 1** | `1D Conv (Simple)` | `SIZE = 6`, `CONV = 3` | `np.arange(6)`, `np.arange(3)` | `Coord(1, 1)` | `Coord(8, 1)` | 单 Block 内有 `2` 个越界空转线程（`i = 6, 7`），且末端位置 `i = 4, 5` 窗口右侧越界截断 |
| **Test 2** | `1D Conv (Full)` | `a_size = 15`, `b_size = 4` | `np.arange(15)`, `np.arange(4)` | `Coord(2, 1)` | `Coord(8, 1)` | 双 Block 跨界：Block 0 的尾部线程 `i = 5, 6, 7` 必须读取属于 Block 1 域的 `a[8], a[9], a[10]`（Halo 区）；Block 1 末端 `i = 15` 越界保护 |

```python
# Test 1: 1D Conv (Simple)
SIZE = 6
CONV = 3
out = np.zeros(SIZE)
a = np.arange(SIZE)
b = np.arange(CONV)
problem = CudaProblem(
    "1D Conv (Simple)", conv_test, [a, b], out, [SIZE, CONV],
    Coord(1, 1), Coord(TPB, 1), spec=conv_spec,
)

# Test 2: 1D Conv (Full)
out = np.zeros(15)
a = np.arange(15)
b = np.arange(4)
problem = CudaProblem(
    "1D Conv (Full)", conv_test, [a, b], out, [15, 4],
    Coord(2, 1), Coord(TPB, 1), spec=conv_spec,
)
```

### 原版可视化图解

对比 Test 1 与 Test 2 的线程块与数组拓扑结构：Test 1 只有一个 `Block 0 0`，8 个线程覆盖长度为 6 的输入 `a`；Test 2 启动了 `Block 0 0` 与 `Block 1 0` 两个线程块，输入 `a` 长度为 15、卷积核 `b` 长度为 4。

![Puzzle 11 Test 1（1D Conv Simple）：单 Block（TPB=8）处理长度 6 的向量 a 与长度 3 的卷积核 b](/assets/images/gpu/gpu_puzzle_11_1d_convolution_c50_1.svg)

![Puzzle 11 Test 2（1D Conv Full）：双 Block（blockspergrid=(2,1), TPB=8）处理长度 15 的向量 a 与长度 4 的卷积核 b](/assets/images/gpu/gpu_puzzle_11_1d_convolution_c53_1.svg)

### Halo 边界加载与访存预算数学推导

<div markdown="1" class="formula-card">
<div class="box-label">数学规格 · 窗口覆盖区间与 Halo 尺寸</div>

对于输出位置 $i \in [0, N_a - 1]$（其中 $N_a = \text{a\_size}, K = \text{b\_size} \le \text{MAX\_CONV}$），卷积输出定义为：

$$\text{out}[i] = \sum_{j=0}^{K-1} \mathbf{1}[i + j < N_a] \cdot a[i + j] \cdot b[j]$$

考虑第 $B = \text{cuda.blockIdx.x}$ 个 Block，其起始全局坐标为 $g_0 = B \cdot \text{TPB}$，负责计算输出下标区间 $[g_0,\, g_0 + \text{TPB} - 1]$。该 Block 内所有线程在滑窗过程中访问到的最大 `a` 下标为：

$$i_{\max} + (K - 1) = (g_0 + \text{TPB} - 1) + (K - 1) = g_0 + \text{TPB} + K - 2$$

因此，该 Block 的共享内存缓存 `shared_a` 至少需要容纳连续的：

$$L_{\text{tile}} = \text{TPB} + K - 1 \le \text{TPB} + \text{MAX\_CONV} - 1 < \text{TPB\_MAX\_CONV}$$

个元素，其中：

- **主数据区（Interior）**：`shared_a[0 .. TPB - 1]` 对应全局 $a[g_0 .. g_0 + \text{TPB} - 1]$，共 $\text{TPB}$ 个元素；
- **右侧光晕区（Right Halo）**：`shared_a[TPB .. TPB + K - 2]` 对应全局 $a[g_0 + \text{TPB} .. g_0 + \text{TPB} + K - 2]$，共 $K - 1$ 个元素。

</div>

#### 为什么不能让前 `b_size` 个线程同时加载 `b` 和 Halo？

题目给出了一条极为关键的访存约束：**每个线程最多 2 次全局显存读（Global Reads）**。我们来核算单个 Block 内的全局数据加载总量：

- `a` 的主数据区：$\text{TPB} = 8$ 个元素（每线程恰好 1 次读取 `a[i]`）；
- 卷积核 `b`：$K \le 4$ 个元素；
- `a` 的右侧 Halo 区：$K - 1 \le 3$ 个元素。

如果直接写 `if local_i < b_size:` 同时读取 `b[local_i]` 和 `a[i + TPB]`，那么线程 `local_i = 0, 1, 2` 将各自执行 **3 次全局读**（`a[i]` + `b[local_i]` + `a[i + TPB]`），违反题目 2 读上限！

<div markdown="1" class="intuition-box">
<div class="box-label">硬件负载切分 · 互斥线程分组实现严格 2 次全局读</div>

将额外加载任务拆分给**互不相交**的两组线程：

1. **头部线程组** `local_i < b_size`（下标集合 $\{0, \dots, K-1\} \subseteq \{0, 1, 2, 3\}$）：在加载完 `a[i]` 后，负责加载卷积核 `shared_b[local_i] = b[local_i]`（共 2 次全局读）。
2. **尾部线程组** `local_i >= TPB - (b_size - 1)`（下标集合 $\{\text{TPB} - K + 1, \dots, \text{TPB} - 1\} \subseteq \{5, 6, 7\}$）：在加载完 `a[i]` 后，向右平移 `halo = b_size - 1` 格，负责加载光晕区：

   $$\text{shared\_a}[\text{local\_i} + (K - 1)] = a[i + (K - 1)]$$

   当 $K = 4, \text{TPB} = 8$ 时，`local_i` $\in \{5, 6, 7\}$ 恰好映射到 `shared_a[8, 9, 10]` 和全局 `a[g_0 + 8, g_0 + 9, g_0 + 10]`（共 2 次全局读）！

两组线程互不相交的充要条件为：

$$(K - 1) < \text{TPB} - (K - 1) \iff 2K - 1 \le \text{TPB}$$

由于本题 `MAX_CONV = 4`、`TPB = 8`，有 $2 \times 4 - 1 = 7 \le 8$，因此**在所有合法 `b_size` 下，两组线程绝对不相交**，全块任意线程的全局读次数上限恒为 **2**！

</div>

{% details 思路提示（先思考再展开） %}

1. **静态声明两块共享内存**：利用题干给定的编译期常量 `TPB_MAX_CONV` 与 `MAX_CONV`，分别申请 `shared_a = cuda.shared.array(TPB_MAX_CONV, numba.float32)` 与 `shared_b = cuda.shared.array(MAX_CONV, numba.float32)`。
2. **三段并行加载（均在同一个 `syncthreads()` 之前）**：
   - 主体加载：若 `i < a_size`，加载 `shared_a[local_i] = a[i]`。
   - 核加载：若 `local_i < b_size`，加载 `shared_b[local_i] = b[local_i]`。
   - 光晕加载：令 `halo = b_size - 1`。若 `local_i >= TPB - halo` 且 `i + halo < a_size`，加载 `shared_a[local_i + halo] = a[i + halo]`。
3. **无条件屏障同步**：在所有 `if` 之外调用 `cuda.syncthreads()`，确保所有线程对 `shared_a`（含 Halo 区）和 `shared_b` 的写入对整个 Block 可见。
4. **纯片上卷积累加**：若 `i < a_size`，在本地寄存器 `acc = 0.0` 中循环 `for j in range(b_size):`，仅当 `i + j < a_size` 时累加 `shared_a[local_i + j] * shared_b[j]`，最后一次性写回 `out[i] = acc`。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
MAX_CONV = 4
TPB = 8
TPB_MAX_CONV = TPB + MAX_CONV

def conv_test(cuda):
    def call(out, a, b, a_size, b_size) -> None:
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        # 1. 静态分配共享内存（容量必须是编译期常量）
        shared_a = cuda.shared.array(TPB_MAX_CONV, numba.float32)
        shared_b = cuda.shared.array(MAX_CONV, numba.float32)

        # 2. 每个有效线程加载主数据区（最多 1 次全局读）
        if i < a_size:
            shared_a[local_i] = a[i]

        # 3. 头部线程 [0, b_size - 1] 协作加载卷积核 b（该组累计 2 次全局读）
        if local_i < b_size:
            shared_b[local_i] = b[local_i]

        # 4. 尾部线程 [TPB - (b_size - 1), TPB - 1] 协作加载右侧 Halo 区
        #    与头部线程严格互斥，因此该组累计也只有 2 次全局读
        halo = b_size - 1
        if local_i >= TPB - halo and i + halo < a_size:
            shared_a[local_i + halo] = a[i + halo]

        # 5. 块内全体线程无条件屏障同步，确保 shared_a 与 shared_b 加载完毕
        cuda.syncthreads()

        # 6. 纯片上共享内存滑窗计算，零额外全局显存读取
        if i < a_size:
            acc = 0.0
            for j in range(b_size):
                if i + j < a_size:
                    acc += shared_a[local_i + j] * shared_b[j]
            out[i] = acc

    return call
```

**逐行正确性与边界覆盖证明：**

- **Test 1（`a_size = 6, b_size = 3, TPB = 8`, Block 0）**：
  - 主数据区：线程 `0..5` 加载 `a[0..5]` 到 `shared_a[0..5]`；线程 `6, 7` 因 `i >= 6` 跳过。
  - 核加载：线程 `0, 1, 2` 加载 `b[0..2]` 到 `shared_b[0..2]`。
  - Halo 加载：`halo = 2`，`local_i >= 6` 选中线程 `6, 7`，但 `i + 2` 为 `8, 9 >= 6`，守卫条件拦截越界读取。
  - 计算阶段：线程 `4`（`i = 4`）仅累加 `j = 0, 1`（`4+2=6` 被 `i + j < a_size` 拦截）；最终输出 `[5, 8, 11, 14, 5, 0]`，与 `conv_spec` 完全一致。
- **Test 2（`a_size = 15, b_size = 4, TPB = 8`, Block 0 & Block 1）**：
  - **Block 0**（$g_0 = 0$）：主数据区加载 `shared_a[0..7] = a[0..7]`；头部线程 `0..3` 加载 `shared_b[0..3] = b[0..3]`；尾部线程 `5, 6, 7` 满足 `local_i >= 5` 且 `i + 3` 为 `8, 9, 10 < 15`，准确写入 `shared_a[8..10] = a[8..10]`。线程 `local_i = 7` 计算 `j = 0..3` 时读取 `shared_a[7..10]`，全部已就绪。
  - **Block 1**（$g_0 = 8$）：主数据区中线程 `0..6` 加载 `shared_a[0..6] = a[8..14]`，线程 `7`（`i = 15`）跳过；Halo 加载中 `i + 3` 为 `16, 17, 18 >= 15`，全部安全跳过；线程 `local_i = 4, 5, 6`（`i = 12, 13, 14`）的越界项由 `if i + j < a_size:` 过滤，不会读取未初始化的 `shared_a[7..10]`。
- **访存评分验证**：任意线程最多执行 **2 次 Global Reads**（主加载 1 次 + 核或 Halo 1 次）与 **1 次 Global Write**（`out[i] = acc`），共享内存读次数最多为 $2 \times \text{b\_size} = 8$ 次（片上 SRAM 延迟极低）。

{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **踩坑 1：同一批线程兼职加载 `b` 和 Halo，导致 Global Reads 飙升至 3 次**
  - 若写成 `if local_i < b_size: shared_b[local_i] = b[local_i]; shared_a[local_i + TPB] = a[i + TPB]`，线程 `0..b_size-1` 会产生 3 次全局显存读，而线程 `b_size..TPB-1` 只产生 1 次全局显存读，既违反题目预算，又在 Warp 内造成访存事务不均衡。
- **踩坑 2：忘记在计算循环中判断 `if i + j < a_size:`（或未对越界槽位清零）**
  - CUDA 的 `cuda.shared.array` **不会自动初始化为 0**，其内容是上一轮驻留在该 SM 上的 Block 遗留的脏数据。如果不写 `if i + j < a_size:`，就必须在加载阶段把所有越界位置显式写 `0.0`（包括主数据区 `i >= a_size` 和 Halo 区 `i + halo >= a_size`），否则末尾几个输出元素会被垃圾值污染。
- **硬件性能洞察（合并访存与零 Bank 冲突）**：
  - **100% 合并访存（Coalesced Global Access）**：主加载 `a[i]`、核加载 `b[local_i]` 与尾部 Halo 加载 `a[i + halo]` 均由连续线程号访问连续全局显存地址，每个 Warp 的访问请求都能合并为最少数量的 128B L1/L2 Cache Line 事务。
  - **零 Shared Memory Bank 冲突**：在计算循环的第 `j` 步中，Warp 内所有线程同时读取同一地址 `shared_b[j]`，触发 NVIDIA Shared Memory 的**硬件广播（Broadcast）机制**，零冲突；同时线程 `local_i` 读取 `shared_a[local_i + j]`，步长为 1，32 个连续线程均匀命中 32 个不同 Bank（`(local_i + j) % 32`），同样零冲突。
  - **HBM 带宽缩减倍率**：朴素全局卷积每个线程需从 HBM 读取 $2K$ 个浮点数；引入 Shared Memory + Halo 后，全块仅需读取 $\text{TPB} + 2K - 1$ 个浮点数。当 $\text{TPB} \gg K$（例如实际工程中 `TPB = 256, K = 7`）时，HBM 读取流量下降约 $2K \approx 14\times$。

---

## Puzzle 12：Prefix Sum（共享内存并行树形规约与前缀和）

### 原题规格与约束

题目要求实现一个对向量 `a` 求和的核函数并将结果写入 `out`：当 `a` 的长度大于单 Block 线程数 `TPB` 时，**每个 Block 仅输出自己所辖分块的局部总和**，写入 `out[cuda.blockIdx.x]`。

与 Puzzle 10（Dot Product，由 0 号线程串行循环累加 `TPB` 个共享内存元素）不同，本题要求在共享内存中采用**并行树形归约（Parallel Tree Reduction / Prefix Sum Up-Sweep）**：每一轮将剩余活跃元素数量减半，在 $O(\log_2 \text{TPB})$ 轮内完成全块求和。

参考规格 `sum_spec` 与核函数骨架（与原仓库 `GPU_puzzlers.py` 完全一致）：

```python
TPB = 8
def sum_spec(a):
    out = np.zeros((a.shape[0] + TPB - 1) // TPB)
    for j, i in enumerate(range(0, a.shape[-1], TPB)):
        out[j] = a[i : i + TPB].sum()
    return out


def sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 12 lines)

    return call
```

本题同样包含两组测试用例（恰好整除 vs 尾部不足一整块）：

| 测试用例 | 名称 | `SIZE` | `TPB` | `blockspergrid` | `threadsperblock` | 期望输出 `out` | 核心考察点 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Test 1** | `Sum (Simple)` | `8` | `8` | `Coord(1, 1)` | `Coord(8, 1)` | `[28.0]` | 单 Block 满载，$\log_2 8 = 3$ 轮并行树形累加 |
| **Test 2** | `Sum (Full)` | `15` | `8` | `Coord(2, 1)` | `Coord(8, 1)` | `[28.0, 77.0]` | Block 1 的 `local_i = 7`（`i = 15 >= size`）必须向 `cache[7]` 填入加法幺元 **`0.0`**，且全块同步不可死锁 |

```python
# Test 1: Sum (Simple)
SIZE = 8
out = np.zeros(1)
inp = np.arange(SIZE)
problem = CudaProblem(
    "Sum (Simple)", sum_test, [inp], out, [SIZE],
    Coord(1, 1), Coord(TPB, 1), spec=sum_spec,
)

# Test 2: Sum (Full)
SIZE = 15
out = np.zeros(2)
inp = np.arange(SIZE)
problem = CudaProblem(
    "Sum (Full)", sum_test, [inp], out, [SIZE],
    Coord(2, 1), Coord(TPB, 1), spec=sum_spec,
)
```

### 原版可视化图解

![Puzzle 12 Test 1（Sum Simple）：单 Block（TPB=8）对 8 元素向量 a 执行块内树形规约并输出至 out 第 0 槽位](/assets/images/gpu/gpu_puzzle_12_prefix_sum_c58_1.svg)

![Puzzle 12 Test 2（Sum Full）：双 Block（blockspergrid=(2,1), TPB=8）分别规约前 8 个与后 7 个元素，各自输出至对应块槽位](/assets/images/gpu/gpu_puzzle_12_prefix_sum_c61_1.svg)

### 交互模拟：步长翻倍树形规约逐轮演进

点击下方交互模拟器中的「下一步 / 上一步」，观察 8 个共享内存槽位如何在 $\log_2(8) = 3$ 轮 `stride = 1, 2, 4` 同步后汇聚出整块总和：

<div class="interactive-widget" data-widget="pz-prefix-scan"></div>

### 并行树形规约复杂度与索引数学推导

<div markdown="1" class="formula-card">
<div class="box-label">复杂度对比 · 串行累加 vs 并行二叉树规约</div>

设单 Block 包含 $P = \text{TPB} = 2^k$ 个线程，需计算 $\sum_{t=0}^{P-1} \text{cache}[t]$：

- **串行规约（Puzzle 10 做法）**：仅由 `local_i == 0` 的 1 个线程循环 $P-1$ 次。
  - **关键路径深度（Step Complexity / Span）**：$D_{\text{serial}} = P - 1 = O(\text{TPB})$；
  - **总工作量（Work）**：$W_{\text{serial}} = P - 1 = O(\text{TPB})$；
  - **硬件利用率**：其余 $P - 1$ 个线程完全空转。
- **并行树形规约（Puzzle 12 做法）**：在第 $r \in \{0, 1, \dots, k-1\}$ 轮令步长 $s = 2^r$，由 $P / 2^{r+1}$ 个活跃线程并行完成配对加法，随后执行一次 `cuda.syncthreads()`。
  - **关键路径深度（Span）**：

    $$D_{\text{parallel}} = \log_2 P = O(\log \text{TPB})$$

  - **总工作量（Work）**：

    $$W_{\text{parallel}} = \sum_{r=0}^{\log_2 P - 1} \frac{P}{2^{r+1}} = \frac{P}{2} + \frac{P}{4} + \dots + 1 = P - 1 = O(\text{TPB})$$

并行树形规约是**工作量最优（Work-Efficient）**的：它在不增加任何额外浮点加法的前提下，将计算深度从线性 $O(\text{TPB})$ 压缩为对数 $O(\log \text{TPB})$。例如当 $\text{TPB} = 1024$ 时，同步步数仅需 $\log_2 1024 = 10$ 步（而非 1023 步）。

</div>

#### 两种等价的 `stride = 1, 2, 4, ...` 索引方向

给定 `stride = 1, 2, 4, ..., TPB // 2`，树形规约可按左对齐或右对齐（Blelloch Up-Sweep）两种方向编写：

| 方案 | 每轮活跃线程条件 | 更新公式 | 最终块总和落点 | 特点 |
| :--- | :--- | :--- | :--- | :--- |
| **左对齐树规约** | `local_i % (2 * stride) == 0` | `cache[local_i] += cache[local_i + stride]` | `cache[0]` | 与原题树状图方向一致，由 `local_i == 0` 写回 `out[blockIdx.x]` |
| **右对齐树规约（Blelloch Up-Sweep）** | `(local_i + 1) % (2 * stride) == 0` | `cache[local_i] += cache[local_i - stride]` | `cache[TPB - 1]` | 与上方交互模拟器完全一致，且中间节点直接保留后续 Blelloch Down-Sweep 所需的全部局部子树和 |

#### 关键边界推导：越界槽位为何必须显式补 `0.0`？

在 Test 2（`SIZE = 15, TPB = 8`）中，Block 1 覆盖全局坐标 $i \in [8, 15]$，其中线程 `local_i = 7` 对应 $i = 15 \ge \text{size}$。

在第一轮 `stride = 1` 时，线程 `local_i = 6` 会执行 `cache[6] += cache[7]`（左对齐）或线程 `local_i = 7` 执行 `cache[7] += cache[6]`（右对齐）。若线程 `local_i = 7` 未将 `cache[7]` 初始化为加法单位元 `0.0`，规约结果就会混入共享内存的未初始化残留值。因此加载阶段必须写成：

```python
if i < size:
    cache[local_i] = a[i]
else:
    cache[local_i] = 0.0
cuda.syncthreads()
```

{% details 思路提示（先思考再展开） %}

1. **带零填充的共享内存加载**：所有线程都必须写入 `cache[local_i]`——有效线程（`i < size`）读入 `a[i]`，越界线程写入 `0.0`；随后无条件调用 `cuda.syncthreads()`。
2. **倍增步长规约循环**：初始化 `stride = 1`，当 `stride < TPB` 时循环：
   - 仅当当前线程是本轮配对的左端点（`local_i % (2 * stride) == 0`）时，执行 `cache[local_i] += cache[local_i + stride]`。（若采用右对齐 Blelloch 风格，则条件为 `(local_i + 1) % (2 * stride) == 0`，执行 `cache[local_i] += cache[local_i - stride]`。）
   - **关键红线**：`cuda.syncthreads()` 必须写在 `if` 之外、循环体之内！否则跳过 `if` 的线程永远无法到达屏障，引发全块死锁。
   - 更新 `stride *= 2`。
3. **单线程写回块总和**：循环结束后，由 `local_i == 0` 将 `cache[0]` 写入 `out[cuda.blockIdx.x]`（右对齐版本则写入 `cache[TPB - 1]`）。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

#### 方案 A：左对齐步长翻倍树形规约（匹配原题图示）

```python
TPB = 8
def sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        # 1. 加载至共享内存，越界槽位显式补加法幺元 0.0
        if i < size:
            cache[local_i] = a[i]
        else:
            cache[local_i] = 0.0
        cuda.syncthreads()

        # 2. 并行树形规约：stride = 1, 2, 4（共 log2(TPB) 轮）
        stride = 1
        while stride < TPB:
            if local_i % (2 * stride) == 0:
                cache[local_i] += cache[local_i + stride]
            # 必须放在 if 外部！确保 Block 内全部 TPB 个线程共同抵达屏障
            cuda.syncthreads()
            stride *= 2

        # 3. 归约结果汇聚在 cache[0]，由 0 号线程写回对应 Block 的输出槽位
        if local_i == 0:
            out[cuda.blockIdx.x] = cache[0]

    return call
```

#### 方案 B：右对齐 Blelloch Up-Sweep 写法（匹配交互模拟器）

```python
def sum_test_blelloch_upsweep(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        cache[local_i] = a[i] if i < size else 0.0
        cuda.syncthreads()

        stride = 1
        while stride < TPB:
            if (local_i + 1) % (2 * stride) == 0:
                cache[local_i] += cache[local_i - stride]
            cuda.syncthreads()
            stride *= 2

        if local_i == TPB - 1:
            out[cuda.blockIdx.x] = cache[TPB - 1]

    return call
```

**Test 2（`SIZE = 15, TPB = 8`）Block 1 执行轨迹（方案 A）：**

- **加载后**：`cache = [8, 9, 10, 11, 12, 13, 14, 0]`（`local_i = 7` 补 `0.0`）
- **`stride = 1`**（线程 `0, 2, 4, 6` 活跃）：`cache[0]=17, cache[2]=21, cache[4]=25, cache[6]=14`
- **`stride = 2`**（线程 `0, 4` 活跃）：`cache[0]=17+21=38, cache[4]=25+14=39`
- **`stride = 4`**（线程 `0` 活跃）：`cache[0]=38+39=77`
- **写回**：`out[1] = 77.0`；同时 Block 0 独立写回 `out[0] = 28.0`。

{% enddetails %}

### 进阶延伸：从块内求和到完整多 Block Blelloch 前缀和（2-Pass Scan）

Puzzle 12 实际上完成了并行前缀和（Prefix Sum / Scan）算法的前半程——**Up-Sweep（上行规约）**。如果要对任意长度 $N \gg \text{TPB}$ 的数组计算每个位置的完整前缀和：

- **Exclusive Scan（独占前缀和）**：$y_i = \sum_{k=0}^{i-1} a_k$（规定 $y_0 = 0$）；
- **Inclusive Scan（包含前缀和）**：$z_i = \sum_{k=0}^{i} a_k = y_i + a_i$。

工程中标准的 **Work-Efficient Blelloch Scan** 通过「块内上行 + 块内下行」与「跨块两阶段扫描」实现：

<div markdown="1" class="algorithm">

**算法 · 单 Block Blelloch Exclusive Scan（$2 \log_2 \text{TPB}$ 步）**

1. **Up-Sweep（上行树形规约）**：与方案 B 完全一致，`stride = 1, 2, ..., TPB // 2`，结束后 `cache[TPB - 1]` 保存整块总和 $S_B$。
2. **保存块总和并置根节点为 0**：
   - 将整块总和写入辅助数组 `block_sums[blockIdx.x] = cache[TPB - 1]`；
   - 由 `local_i == TPB - 1` 置 `cache[TPB - 1] = 0.0`，并执行 `cuda.syncthreads()`。
3. **Down-Sweep（下行传播与交换累加）**：`stride = TPB // 2` 递减折半至 `1`：
   ```python
   while stride > 0:
       if (local_i + 1) % (2 * stride) == 0:
           t = cache[local_i - stride]          # 左子树原局部和
           cache[local_i - stride] = cache[local_i]      # 左子树继承当前前缀偏移
           cache[local_i] = cache[local_i] + t           # 右子树累加左子树总和
       cuda.syncthreads()
       stride //= 2
   ```
   循环结束后，`cache[local_i]` 即为该块内的 **Exclusive Prefix Sum**；若需 **Inclusive Prefix Sum**，只需再加回原始元素 `a[i]` 即可（例如对模拟器数组 `[2, 1, 3, 4, 1, 2, 5, 1]`，Exclusive Scan 为 `[0, 2, 3, 6, 10, 11, 13, 18]`，Inclusive Scan 为 `[2, 3, 6, 10, 11, 13, 18, 19]`）。

</div>

当数组横跨 $M = \lceil N / \text{TPB} \rceil$ 个 Block 时，由于 CUDA 不支持跨 Block 的任意全局同步，通常拆分为**三步（2-Pass Scan + Uniform Add）**：

1. **Kernel 1（局部扫描）**：每个 Block 独立运行 Blelloch Scan，将局部前缀和写入 `out`，同时把各自总和 $S_0, S_1, \dots, S_{M-1}$ 写入长度为 $M$ 的 `block_sums` 数组（这正是 Puzzle 12 输出的数组！）。
2. **Kernel 2（块和扫描）**：对长度为 $M$ 的 `block_sums` 执行一次 Exclusive Scan，得到每个 Block 之前的全局累计偏移 $O_b = \sum_{k=0}^{b-1} S_k$（若 $M > \text{TPB}$，递归套用同一过程即可）。
3. **Kernel 3（统一加偏移）**：第 $b$ 个 Block 的所有线程并行执行 `out[i] += O_b`，一步得到全局精确的完整前缀和。

### 常见踩坑点与硬件性能洞察：Warp 分化与 Shared Memory Bank 冲突

Puzzle 12 展示的步长翻倍代码逻辑清晰，但在大规模 GPU（例如 `TPB = 256` 或 `512`、Warp 宽度 = 32）上隐藏着两个经典的硬件微架构瓶颈：

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>陷阱 1 · 交错寻址导致的 Warp 分化</h4>

在 `if local_i % (2 * stride) == 0:` 中，活跃线程是交错分布的（`0, 2, 4, ...` $\to$ `0, 4, 8, ...`）。即使活跃线程比例降到 $1/2$、$1/4$ 甚至 $1/16$，**每个 32 线程的 Warp 内依然有活跃线程与休眠线程混居**，导致所有 Warp 都不能提前退休，SIMT 执行掩码利用率随轮次指数级下跌。

</div>
<div markdown="1" class="compare-card">
<h4>陷阱 2 · 跨步访问引发的 Bank 冲突</h4>

若为了避免分支分化，把索引改写成紧凑线程号 `idx = 2 * stride * local_i`（`local_i < TPB // (2 * stride)`），虽然活跃线程变得连续了，但访问步长变成 $2 \cdot \text{stride}$。由于 Shared Memory 由 32 个 4 字节宽的 Bank 组成，当 `stride = 1` 时步长为 2（2-way Bank Conflict）；当 `stride = 16` 时所有线程同时命中 Bank 0，退化为 **32-way 串行化冲突**！

</div>
</div>

#### 生产级 CUDA 优化：顺序寻址（Sequential Addressing）

在单纯求块总和（Reduction，不需要保留 Blelloch 下行树）的场景中，NVIDIA 官方经典优化是将步长**从大到小折半**（`stride = TPB // 2` 递减至 `1`）：

```python
stride = TPB // 2
while stride > 0:
    if local_i < stride:
        cache[local_i] += cache[local_i + stride]
    cuda.syncthreads()
    stride //= 2
```

为什么仅仅改变步长方向就能同时消灭两大硬件瓶颈？

1. **消除 Warp 内分支分化**：活跃线程始终是连续区间 `[0, stride - 1]`。当 `TPB = 256`、`stride = 128` 时，Warp 0–3 全员执行、Warp 4–7 全员跳过（0 分化）；当 `stride = 32` 时，仅剩 Warp 0 全员满载执行。
2. **彻底消除 Shared Memory Bank 冲突**：在任意一轮中，连续线程 `local_i = 0, 1, ..., 31` 读取 `cache[local_i]` 与 `cache[local_i + stride]`，相邻线程地址步长恒为 **1**，精准命中 32 个互不冲突的 Bank。
3. **更进一步的工程演进（Warp Shuffle）**：当 `stride < 32` 时，所有剩余活跃线程已全部位于 Warp 0 内。现代 CUDA 核函数在此阶段甚至不再读写共享内存或调用 `syncthreads()`，而是改用寄存器级指令 `__shfl_down_sync` 直接在 Warp 寄存器文件间完成最后 5 轮规约。

#### 致命同步踩坑：`cuda.syncthreads()` 绝不可放在条件分支内

```python
# 错误示范：导致硬件死锁（Deadlock）！
if local_i % (2 * stride) == 0:
    cache[local_i] += cache[local_i + stride]
    cuda.syncthreads()  # 奇数线程永远不会执行到此行，偶数线程永久阻塞等待！
```

`cuda.syncthreads()` 对应 PTX 层的 `bar.sync 0` 指令，要求**同一 Thread Block 内的全部活跃线程**到达同一屏障计数后才放行。无论是在加载阶段写成 `if i < size: ... cuda.syncthreads()`（Test 2 中 Block 1 的 `local_i = 7` 会跳过屏障），还是在规约循环的 `if` 内部调用 `cuda.syncthreads()`，在真实 GPU 上都会直接触发未定义行为或永久死锁。

<div markdown="1" class="takeaway">
<strong>本章核心硬件规律总结：</strong>

1. **Halo 光晕缓存（P11）**：跨 Block 滑窗算子必须在 Shared Memory 尾部多缓存 `K - 1` 个跨界元素；通过**互斥线程分组**分别加载卷积核与 Halo，可将每线程全局显存读严格控制在 2 次。
2. **对数深度并行规约（P12）**：通过 `stride` 倍增或折半的二叉树结构，将块内求深度从 $O(\text{TPB})$ 降至 $O(\log \text{TPB})$ 且保持 $O(\text{TPB})$ 工作量最优；越界槽位必须显式填充加法单位元 `0.0`，且 `cuda.syncthreads()` 必须位于无条件执行路径上。
3. **微架构优化原则**：尽量让活跃线程连续（降低 Warp 分化）且相邻线程访问连续地址（保证合并访存与零 Shared Memory Bank 冲突）。

</div>
