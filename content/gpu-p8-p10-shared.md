---
title: "GPU Puzzles 8–10：Shared Memory、Pooling 与 Dot Product"
---

在前两章（Puzzles 1–7）中，每个线程都是完全独立的执行单元：读取自己负责的全局内存位置，计算后写回对应的输出位置，线程之间**没有任何数据交换**。但深度学习与数值计算中的核心算子——滑动窗口池化、卷积、向量点积、归约（Reduction）与矩阵乘法（GEMM）——都存在**多条线程重复读取同一批输入元素**的特征。

如果所有线程每次都直接向片外显存（Global Memory / HBM）发起读取，程序会迅速撞上**内存带宽墙（Memory Wall）**。本章（Puzzles 8–10）引入 CUDA 性能工程中最关键的片上协作机制：**共享内存（Shared Memory）**与**块内屏障同步（`cuda.syncthreads()`）**。

---

## 硬件基石：HBM 全局显存 vs 片上共享内存与同步铁律

在 NVIDIA GPU 的流式多处理器（SM, Streaming Multiprocessor）架构中，存储层级从离计算核心最近到最远依次为：**寄存器（Registers）→ 片上共享内存（Shared Memory / L1 SRAM）→ L2 缓存 → 片外全局显存（Global Memory / HBM）**。

| 存储层级 | 物理位置 | 作用域与生命周期 | 典型访问延迟 | 聚合带宽量级（以 A100/H100 为例） | 典型容量 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Registers** | SM 片上寄存器文件 | 单线程私有，随线程结束释放 | ~1 cycle | > 数十 TB/s | 每 SM 256 KiB |
| **Shared Memory** | SM 片上可编程 SRAM | **单 Thread Block 内共享**，随 Block 结束释放 | ~20–30 cycles | ~19–33 TB/s（全芯片聚合） | 每 SM 100–228 KiB |
| **Global Memory** | 片外 HBM / GDDR | 全 Grid 所有线程共享，由 Host 管理生命周期 | ~200–400+ cycles | ~2.0–3.35 TB/s | 40–80+ GiB |

从硬件数量级可以看到：**片上 Shared Memory 的访问延迟比片外 HBM 低约 10 倍，聚合带宽高出约 10 倍**。因此，高性能 CUDA 核函数的标准访存范式是：

1. **协同搬运（Cooperative Load）**：Block 内各线程以**合并访存（Coalesced Access）**模式，每人从 Global Memory 读取 1 个（或极少数）元素写入本 Block 私有的 `shared` 数组。
2. **屏障同步（Barrier Synchronization）**：调用 `cuda.syncthreads()`，确保 Block 内所有线程都已完成对 Shared Memory 的写入。
3. **片上复用（On-Chip Reuse）**：各线程从低延迟的 Shared Memory 中多次读取自己及邻近线程搬入的数据，完成计算后将最终结果一次性写回 Global Memory。

<div markdown="1" class="formula-card">
<div class="box-label">编译期静态分配约束：cuda.shared.array(shape, dtype)</div>

在 Numba CUDA 中，申请共享内存的语法为：

```python
shared = cuda.shared.array(TPB, numba.float32)
```

- `shape` **必须是编译期已知的 Python 常量**（如模块级常量 `TPB = 4` 或元组 `(TPB, TPB)`），**不能**是核函数运行时传入的参数（如 `size`）。因为编译器（NVVM / PTXAS）必须在静态编译阶段确定每个 Block 消耗的共享内存字节数，以便硬件调度器决定单个 SM 上能同时驻留多少个并发 Block（Occupancy）。
- `shared` 数组是 **Per-Block 私有**的：若 Grid 启动了多个 Block（如 `Block 0` 与 `Block 1`），每个 Block 各自拥有一份独立的 `shared[0 .. TPB-1]`，彼此物理隔离、互不可见。

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">死锁铁律（Deadlock-Freedom Rule）：绝不可在条件分支内调用 cuda.syncthreads()</div>

`cuda.syncthreads()` 在底层编译为 PTX 指令 `bar.sync 0`，它同时提供两项硬件保证：

1. **控制流屏障**：同一 Block 内的**所有线程**必须全部抵达该指令后，硬件才允许任意线程继续向后执行。
2. **内存可见性栅栏（Memory Fence）**：确保屏障之前所有线程对 Shared Memory（及 Global Memory）的写入，在屏障之后对本 Block 内的所有其他线程均已刷新可见，彻底消除读后写（WAR）与写后读（RAW）数据竞争。

**铁律：严禁将 `cuda.syncthreads()` 放置在依赖 `threadIdx` 或全局坐标 `i` 的 `if` 分支内部！**

例如，如下写法在 `size` 不是 `TPB` 的整数倍时会在真实 GPU 上导致**永久死锁（Deadlock）**：

```python
# 危险反例：当 size < gridDim.x * blockDim.x 时发生 Block 内分支分歧
if i < size:
    shared[local_i] = a[i]
    cuda.syncthreads()  # i >= size 的线程跳过此行，i < size 的线程将永远等待！
```

当最后一个 Block 中线程 `0..k-1` 满足 `i < size` 而线程 `k..TPB-1` 不满足时，前者停在 `bar.sync 0` 无限期等待全 Block 线程到齐，而后者已越过分支甚至退出核函数。**唯一正确的写法是让所有线程无条件共同执行 `cuda.syncthreads()`**：

```python
# 正确范式：仅把读写动作放入 guard，屏障放在分支外部
if i < size:
    shared[local_i] = a[i]
cuda.syncthreads()
```

</div>

此外，在 GPU Puzzles 的评测框架 `lib.py` 中，`problem.show()` 会在每次测试后统计单个线程的最大访存次数（`Global Reads`、`Global Writes`、`Shared Reads`、`Shared Writes`）。通过观察这四项计数，可以直接量化共享内存对片外 HBM 流量的压缩效果。

---

## Puzzle 8：Shared（共享内存与块内同步入门）

### 原题规格与约束

**任务描述**：实现一个 CUDA 核函数，对向量 `a` 的每个元素加 `10` 并存入 `out`。每个 Block 的线程数少于 `a` 的长度，要求先将全局数组元素搬入 Shared Memory、执行块内同步后再计算写回。（原题特别说明：单纯的逐元素加 10 实际并不需要共享内存，本题旨在演示 `cuda.shared.array` 与 `cuda.syncthreads()` 的基本机制。）

- **参考规格（Spec）**：

```python
def map_spec(a):
    return a + 10
```

- **启动配置与代码模板**：

```python
TPB = 4
def shared_test(cuda):
    def call(out, a, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        if i < size:
            shared[local_i] = a[i]
            cuda.syncthreads()

        # FILL ME IN (roughly 2 lines)

    return call


SIZE = 8
out = np.zeros(SIZE)
a = np.ones(SIZE)
problem = CudaProblem(
    "Shared",
    shared_test,
    [a],
    out,
    [SIZE],
    threadsperblock=Coord(TPB, 1),
    blockspergrid=Coord(2, 1),
    spec=map_spec,
)
```

| 参数项 | 数值 / 约束 |
| :--- | :--- |
| 输入 `a` / 输出 `out` 形状 | `(8,)`（`SIZE = 8`） |
| 块内线程数 `threadsperblock` | `Coord(TPB, 1) = Coord(4, 1)` |
| 网格块数 `blockspergrid` | `Coord(2, 1)`（总线程数 $2 \times 4 = 8$） |
| Shared Memory 声明 | `cuda.shared.array(TPB, numba.float32)`，大小必须为常量 `TPB = 4` |

### 原版可视化图解

![GPU Puzzle 8（Shared）原版数据流图解：Grid 启动 Block 0 与 Block 1 两个线程块，每块各自持有长度为 4 的私有共享内存 S0'，将对应分片的全局输入搬入片上并同步后加 10 写回 out](/assets/images/gpu/gpu_puzzle_8_shared_c39_1.svg)

观察上图的结构可以直观理解 Block 隔离性：

- 图中左右两个灰色方框分别对应 `Block 0 0` 和 `Block 1 0`。
- 全局输入 `a`（长度 8）与全局输出 `out`（长度 8）跨越两个 Block 共享；而中间的 **`S0'`（长度 4）在每个 Block 中各有一份**。
- `Block 0` 的 4 个线程把 `a[0..3]` 写入自己的 `S0'[0..3]`；`Block 1` 的 4 个线程把 `a[4..7]` 写入自己独立的 `S0'[0..3]`。表名带撇号 `S0'` 正是 `lib.py` 用于标记“已经过一次 `cuda.syncthreads()` 同步、对块内所有线程安全可读”的状态快照。

### 索引映射与死锁隐患推导

<div markdown="1" class="formula-card">
<div class="box-label">双坐标体系：全局索引 i vs 块内局部索引 local_i</div>

对于任意线程 $(\text{blockIdx.x}, \text{threadIdx.x})$：

$$
i = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x} \in \{0, 1, \dots, 7\}
$$

$$
\text{local\_i} = \text{threadIdx.x} \in \{0, 1, 2, 3\}
$$

数据搬运与写回必须严格遵循“**全局数组用全局索引 $i$，共享数组用局部索引 $\text{local\_i}$**”的映射：

$$
a[i] \xrightarrow{\text{Global Read + Shared Write}} \text{shared}[\text{local\_i}] \xrightarrow{\text{syncthreads()}} \text{shared}[\text{local\_i}] + 10 \xrightarrow{\text{Global Write}} \text{out}[i]
$$

</div>

**关键勘误：原题模板中的 `cuda.syncthreads()` 位置隐患**

仔细观察原题给出的模板代码第 8–10 行：

```python
if i < size:
    shared[local_i] = a[i]
    cuda.syncthreads()
```

在 `SIZE = 8, TPB = 4, blockspergrid = (2, 1)` 这个特定测试用例下，8 条线程全部满足 `i < 8`，没有线程跳过分支，因此“碰巧”不会死锁。但如果把 `SIZE` 改为 `6` 或 `7`，`Block 1` 中就会有部分线程进入 `if`、部分线程跳过 `if`，在真实 CUDA 硬件上立即触发死锁（在 `lib.py` 模拟器中也会因 `c.rounds()` 不一致导致绘图断言失败）。**在工程实践中，务必把 `cuda.syncthreads()` 移至 `if i < size:` 外部**。

{% details 思路提示（先思考再展开） %}

1. 模板的前半段已经将 `a[i]` 搬运到了当前 Block 的 `shared[local_i]` 中并完成了同步。
2. 接下来只需要像 Puzzle 3/6 那样做一次全局边界检查 `if i < size:`，从 `shared[local_i]`（注意不是 `shared[i]`，也不是再读一次 `a[i]`！）取出数值加 `10`，写回 `out[i]`。
3. 思考：如果把 `SIZE` 改为 `7`，原模板里的 `cuda.syncthreads()` 应该放到哪一行才不会死锁？

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

**推荐写法（死锁安全版，兼容任意 `size`，同时完美通过原题测试）：**

```python
TPB = 4
def shared_test(cuda):
    def call(out, a, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        if i < size:
            shared[local_i] = a[i]
        cuda.syncthreads()

        if i < size:
            out[i] = shared[local_i] + 10

    return call
```

（若严格保留原模板前 10 行不动，仅在 `# FILL ME IN` 处填入最后两行 `if i < size: out[i] = shared[local_i] + 10` 同样可通过 `SIZE = 8` 的测试，但强烈建议养成将 `cuda.syncthreads()` 置于分支外部的习惯。）

**逐行剖析：**

- `shared = cuda.shared.array(TPB, numba.float32)`：在当前 SM 的片上 SRAM 为本 Block 静态分配 4 个 `float32` 槽位（16 字节）。
- `if i < size: shared[local_i] = a[i]`：带越界保护地执行 1 次 Global Read 和 1 次 Shared Write。注意索引对应：全局用 `i`，片上用 `local_i`。
- `cuda.syncthreads()`：无条件块内屏障同步，确保 `shared[0..3]` 的写入对本 Block 内所有线程可见，且对任意非对齐 `size` 均无死锁风险。
- `if i < size: out[i] = shared[local_i] + 10`：从共享内存读取（1 次 Shared Read），加 10 后写回全局显存（1 次 Global Write）。

**`CudaProblem.score()` 每线程最大访存统计：**

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| **1** | **1** | **1** | **1** |

{% enddetails %}

### 常见踩坑点与硬件性能洞察

1. **误用全局索引访问共享内存**：写成 `shared[i] = a[i]` 是初学者最高频的错误。在 `Block 1` 中 `i` 为 `4..7`，而 `shared` 长度仅为 `TPB = 4`，会直接导致 Shared Memory 越界（`lib.py` 报错 `AssertionError: bad size`，真实 GPU 触发非法内存访问）。
2. **用运行时变量申请共享内存**：写成 `cuda.shared.array(size, numba.float32)` 会被 Numba 编译器直接拒绝，必须传入编译期常量 `TPB`。
3. **为什么本题用 Shared Memory 反而没有提速？**
   观察访存次数可知：每个输入元素 `a[i]` 仅被读取了 **1 次**（数据复用率 Reuse Factor $= 1$）。直接执行 `out[i] = a[i] + 10` 只需 1 次 Global Read + 1 次 Global Write；经过 Shared Memory 中转后，Global 访存量分毫未减，反而凭空多出 1 次 Shared Write、1 次 `bar.sync` 屏障同步与 1 次 Shared Read。**只有当数据复用率 $> 1$（同一元素被 Block 内多条线程共享读取）时，Shared Memory 才能真正减少片外 HBM 流量**——这正是下一题 Puzzle 9 要展示的核心价值。

---

## Puzzle 9：Pooling（1D 滑动窗口求和）

### 原题规格与约束

**任务描述**：实现一个 CUDA 核函数，对向量 `a` 的每个位置 `i`，计算其“最近 3 个位置”的和（即 $a[i-2] + a[i-1] + a[i]$，左端不足 3 个时截断至索引 `0`），并存入 `out[i]`。每个位置分配 1 条线程，**核心约束：每条线程最多只能执行 1 次 Global Read 和 1 次 Global Write**。

- **原题提示**：*Tip: Remember to be careful about syncing.*
- **参考规格（Spec）**：

```python
def pool_spec(a):
    out = np.zeros(*a.shape)
    for i in range(a.shape[0]):
        out[i] = a[max(i - 2, 0) : i + 1].sum()
    return out
```

- **启动配置与代码模板**：

```python
TPB = 8
def pool_test(cuda):
    def call(out, a, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 8 lines)

    return call


SIZE = 8
out = np.zeros(SIZE)
a = np.arange(SIZE)
problem = CudaProblem(
    "Pooling",
    pool_test,
    [a],
    out,
    [SIZE],
    threadsperblock=Coord(TPB, 1),
    blockspergrid=Coord(1, 1),
    spec=pool_spec,
)
```

| 参数项 | 数值 / 约束 |
| :--- | :--- |
| 输入 `a` / 输出 `out` 形状 | `(8,)`，`a = [0, 1, 2, 3, 4, 5, 6, 7]` |
| 块内线程数 `threadsperblock` | `Coord(TPB, 1) = Coord(8, 1)` |
| 网格块数 `blockspergrid` | `Coord(1, 1)`（单 Block 覆盖整个数组） |
| 访存上限约束 | 每线程 **$\le 1$ 次 Global Read**、**$\le 1$ 次 Global Write** |

### 原版可视化图解

![GPU Puzzle 9（Pooling）原版数据流图解：8 个线程各执行 1 次全局读取将输入载入 S0'，同步后每个线程从 S0' 读取左邻 1–3 个槽位求和并写回 out](/assets/images/gpu/gpu_puzzle_9_pooling_c43_1.svg)

观察图中的连线密度差异：
- 左侧 `a` → `S0'` 只有 **8 条一对一平行连线**（每个元素只从 HBM 读 1 次，完美合并访存）。
- 右侧 `S0'` → `out` 呈现出明显的“滑动扇入（Fan-in）”结构：`out[0]` 汇聚 1 条线、`out[1]` 汇聚 2 条线、`out[2..7]` 各汇聚 3 条线——所有重叠读取全部发生在片上高速 SRAM `S0'` 中！

### 滑动窗口数学与 HBM 带宽压缩推导

<div markdown="1" class="formula-card">
<div class="box-label">1D 因果滑动窗口求和与边界分段</div>

对于长度 $N = 8$、窗口宽度 $W = 3$ 的因果滑动窗口池化：

$$
\text{out}[i] = \sum_{k = \max(i - 2,\, 0)}^{i} a[k] = \begin{cases} a[0], & i = 0 \\ a[0] + a[1], & i = 1 \\ a[i - 2] + a[i - 1] + a[i], & 2 \le i < N \end{cases}
$$

代入测试用例 `a = [0, 1, 2, 3, 4, 5, 6, 7]` 逐项验证：

$$
\text{out} = [\,0,\; 0+1,\; 0+1+2,\; 1+2+3,\; 2+3+4,\; 3+4+5,\; 4+5+6,\; 5+6+7\,] = [\,0, 1, 3, 6, 9, 12, 15, 18\,]
$$

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">HBM vs SRAM 带宽分析：为什么共享内存将全局读取压缩为 1/W？</div>

对比两种实现方式的片外显存（HBM）总读取次数（设向量长度为 $N$，滑动窗口大小为 $W$）：

- **朴素直接读 Global Memory**：每个内部线程 $i \ge W - 1$ 都要独立发起 $W$ 次全局读取 `a[i-2], a[i-1], a[i]`。
  - 每线程最大 Global Reads $= W = 3$（违反本题 1 次全局读的约束）。
  - 全数组总 Global Reads $= 1 + 2 + 3(N - 2) = 3N - 3$（$N=8$ 时为 $21$ 次；一般规模下趋近于 $W \cdot N$）。
- **片上 Shared Memory 复用**：每个线程仅把 `a[i]` 搬入 `shared[local_i]` 一次，同步后从 SRAM 读取相邻 $W$ 个元素。
  - 每线程最大 Global Reads $= \mathbf{1}$，Shared Reads $= W = 3$。
  - 全数组总 Global Reads 恒为 $N$（$N=8$ 时仅 $8$ 次），**HBM 读取流量直接压缩至原来的 $1/W$**！当窗口宽度 $W = 16$ 或 $32$ 时，省下的片外带宽可达一个数量级以上。

</div>

{% details 思路提示（先思考再展开） %}

1. **阶段一（协作加载）**：在 `if i < size:` 保护下，每个线程将 `a[i]` 写入 `shared[local_i]`。
2. **关键屏障**：在 `if i < size:` **外部**调用 `cuda.syncthreads()`！因为下一步线程 `i` 需要读取线程 `i - 1` 和线程 `i - 2` 刚刚写入 `shared[local_i - 1]` 和 `shared[local_i - 2]` 的数据——如果没有同步，Warp/线程调度顺序的不确定性会让你读到未初始化的垃圾值。
3. **阶段二（窗口求和）**：再次检查 `if i < size:`，分三种边界情况处理左端点（`local_i == 0`、`local_i == 1`、`local_i >= 2`），从 `shared` 中求和并写入 `out[i]`。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

**参考题解（显式分段版，零循环开销，严格满足 8 行体量）：**

```python
TPB = 8
def pool_test(cuda):
    def call(out, a, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        if i < size:
            shared[local_i] = a[i]
        cuda.syncthreads()

        if i < size:
            if local_i == 0:
                out[i] = shared[0]
            elif local_i == 1:
                out[i] = shared[0] + shared[1]
            else:
                out[i] = shared[local_i - 2] + shared[local_i - 1] + shared[local_i]

    return call
```

**逐行剖析：**

- **加载与同步（第 8–10 行）**：所有有效线程各执行 1 次合并全局读 `a[i]` 并写入片上 `shared[local_i]`。紧接着所有线程共同抵达 `cuda.syncthreads()`，确保所有邻居数据已就绪。
- **左边界特判（第 13–18 行）**：
  - `local_i == 0` 时，窗口 `[max(-2, 0), 0] = [0]`，仅读取 `shared[0]`。
  - `local_i == 1` 时，窗口 `[max(-1, 0), 1] = [0, 1]`，读取 `shared[0] + shared[1]`。
  - `local_i >= 2` 时，窗口完整包含 3 个槽位 `shared[local_i - 2]`、`shared[local_i - 1]`、`shared[local_i]`。
- **扩展：通用窗口宽度的循环写法**（适用于更大窗口 $W$）：
  ```python
  if i < size:
      acc = 0.0
      start = local_i - 2 if local_i >= 2 else 0
      for k in range(start, local_i + 1):
          acc += shared[k]
      out[i] = acc
  ```
  两者在 `numba.cuda` 与 `lib.py` 上结果完全一致；在 $W = 3$ 较小时，显式展开写法可避免循环控制指令并让编译器直接生成连续的 `LDS`（Load Shared）+ `FADD` 指令序列。

**`CudaProblem.score()` 每线程最大访存统计：**

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| **1** | **1** | **3** | **1** |

完全达成原题“1 Global Read + 1 Global Write per thread”的指标要求。

{% enddetails %}

### 常见踩坑点与硬件性能洞察

1. **漏掉 `cuda.syncthreads()` 引发隐蔽的 RAW 竞态**：
   在真实 GPU 上，同一 Warp（32 线程）内的线程在 Volta 架构以前呈隐式锁步执行，因此当 `TPB = 8` 时，漏写 `cuda.syncthreads()` 甚至可能在某些旧卡上“碰巧跑对”，但在多 Warp Block（如 `TPB = 256`）或 Volta+ 独立线程调度（ITS）硬件上会立刻读到未写入的脏数据，导致结果随机出错。而在 `lib.py` 中，漏写同步会直接触发 `AssertionError: You may be reading/writing from an un'synced array`。
2. **未处理 `local_i < 2` 导致负索引语义陷阱**：
   在 Python/NumPy 中 `arr[-1]` 表示最后一个元素；而在 Numba CUDA 编译后的设备代码中，对共享内存做负索引 `shared[local_i - 2]` 是**未定义行为（越界访问非法片上地址）**，绝不能依赖 Python 的负索引习惯。
3. **Warp 分歧（Warp Divergence）评估**：
   虽然 `if local_i == 0 / elif local_i == 1 / else` 引入了三路分支，但仅首 Warp 的前两条线程走前两个分支，且分支体仅 1–2 条轻量级 SRAM 读加指令，代价极低。
4. **单 Block 局限与跨 Block 光晕（Halo）预告**：
   本题配置为 `blockspergrid = Coord(1, 1)`，整个数组恰好装入 1 个 Block 的 Shared Memory。但如果 `SIZE = 1000, TPB = 256`，`Block 1` 的线程 `local_i = 0`（全局 `i = 256`）需要读取 `a[254]` 和 `a[255]`——这两个元素属于 `Block 0` 而不在 `Block 1` 的 `shared[0..255]` 内！解决多 Block 滑窗问题的标准技术是**在 Shared Memory 边界多分配 $W - 1$ 个 Halo（光晕）槽位**，这正是下一章 **Puzzle 11（1D Convolution）** 的核心内容。

---

## Puzzle 10：Dot Product（向量点积与片上规约）

### 原题规格与约束

**任务描述**：实现一个 CUDA 核函数，计算两个等长向量 `a` 和 `b` 的内积（Dot Product）并将单一标量结果写入 `out[0]`。每个位置分配 1 条线程，**核心约束：每条线程最多只需 2 次 Global Read 和 1 次 Global Write**。

- **原题注释**：*Note: For this problem you don't need to worry about number of shared reads. We will handle that challenge later.*
- **参考规格（Spec）**：

```python
def dot_spec(a, b):
    return a @ b
```

- **启动配置与代码模板**：

```python
TPB = 8
def dot_test(cuda):
    def call(out, a, b, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)

        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 9 lines)
    return call


SIZE = 8
out = np.zeros(1)
a = np.arange(SIZE)
b = np.arange(SIZE)
problem = CudaProblem(
    "Dot",
    dot_test,
    [a, b],
    out,
    [SIZE],
    threadsperblock=Coord(SIZE, 1),
    blockspergrid=Coord(1, 1),
    spec=dot_spec,
)
```

| 参数项 | 数值 / 约束 |
| :--- | :--- |
| 输入 `a`, `b` 形状 | `(8,)`，`a = b = [0, 1, 2, 3, 4, 5, 6, 7]` |
| 输出 `out` 形状 | `(1,)`（标量数组，最终写入 `out[0]`） |
| 块内线程数 `threadsperblock` | `Coord(SIZE, 1) = Coord(8, 1)` |
| 网格块数 `blockspergrid` | `Coord(1, 1)` |
| 访存上限约束 | 每线程 **$\le 2$ 次 Global Read**、**$\le 1$ 次 Global Write** |

### 原版可视化图解

![GPU Puzzle 10（Dot Product）原版数据流图解：8 个线程并行读取 a 与 b 对应元素计算乘积写入 S0'，同步后将 S0' 全部元素归约求和并写入单个标量输出 out](/assets/images/gpu/gpu_puzzle_10_dot_product_c47_1.svg)

与 Puzzles 1–9 都是“$N$ 输入 → $N$ 输出”不同，Puzzle 10 是全系列第一道**多对一规约（Many-to-One Reduction）**题目：8 条线程共同贡献一个标量输出 `out[0]`。

### Map-Reduce 两阶段分解与竞态剖析

<div markdown="1" class="formula-card">
<div class="box-label">点积的两阶段并行分解（Map + Reduce）</div>

向量内积定义为：

$$
\text{out}[0] = \mathbf{a} \cdot \mathbf{b} = \sum_{i = 0}^{N - 1} a[i] \cdot b[i]
$$

代入 `a = b = [0, 1, 2, 3, 4, 5, 6, 7]`，可得精确解析解：

$$
\text{out}[0] = \sum_{i=0}^{7} i^2 = \frac{7 \times 8 \times 15}{6} = 140
$$

在 GPU 上，该计算自然拆解为两个阶段，中间由 `cuda.syncthreads()` 隔开：

1. **Map 阶段（逐元素并行乘积）**：所有线程并行执行如下映射：

   $$
   \text{shared}[\text{local\_i}] = \begin{cases} a[i] \cdot b[i], & i < \text{size} \\ 0.0, & i \ge \text{size} \end{cases}
   $$

   每条有效线程仅需读取 `a[i]` 与 `b[i]` 各 1 次（**2 Global Reads**），写入 `shared[local_i]`（**1 Shared Write**）。
2. **Reduce 阶段（片上求和归约）**：屏障同步后，对 `shared[0 .. TPB-1]` 求和，并仅由**单条线程（`local_i == 0`）**将最终结果写入 `out[0]`（**1 Global Write**）。

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">为什么不能让所有线程直接执行 out[0] += a[i] * b[i]？</div>

`out[0] += val` 在硬件指令层面并非原子操作，而是三条独立指令：

1. `LDG R1, [out]`（从 HBM 读取当前 `out[0]`）
2. `FADD R1, R1, val`（寄存器加法）
3. `STG [out], R1`（写回 HBM）

当 8 条线程并发执行上述序列时，它们都会在步骤 1 读到旧值 `0.0`，各自加上自己的 `a[i] * b[i]` 后在步骤 3 竞相写回 `out[0]`，后写回的线程会直接覆盖先前线程的结果——这就是典型的**写-写数据竞争（Write-Write Race Condition）**。即使强行使用 `cuda.atomic.add(out, 0, a[i] * b[i])`，也会把所有线程的累加串行化在缓慢的 HBM/L2 原子单元上。正确做法是在片上 Shared Memory 完成块内归约，最后仅做一次全局写入。

</div>

**另一个关键细节：越界线程为何要显式补零（Zero Padding）？**

Shared Memory 在核函数启动时**不会自动清零**，里面残留的是先前在同一 SM 上运行过的 Block 遗留的任意字节。如果当 `size < TPB` 时越界线程直接跳过写入，后续规约阶段（特别是按 `TPB` 展开的并行树形规约）一旦读到这些未初始化槽位，就会污染最终总和。因此，在规约类核函数中，**`else: shared[local_i] = 0.0`（写入对应运算的单位元）是极其重要的工程习惯**（加法单位元为 `0.0`，求最大值单位元为 $-\infty$）。

{% details 思路提示（先思考再展开） %}

1. **阶段一**：判断 `if i < size:`，将乘积 `a[i] * b[i]` 存入 `shared[local_i]`；否则写入 `0.0`。随后在 `if/else` **外部**调用 `cuda.syncthreads()`。
2. **阶段二（贴合本题要求的简洁版）**：原题提示当前不必担心 shared reads 次数。只需让 `if local_i == 0:` 的单个线程写一个 `for` 循环遍历 `shared[0 .. size-1]` 累加到局部变量 `total`，最后赋值 `out[0] = total`。
3. **进阶思考（并行树形规约）**：如果 `TPB = 1024`，让线程 `0` 独自循环 1024 次会造成其余 1023 条线程空转。能否让步长 `stride` 从 `TPB // 2` 每次折半递减至 `1`，让一半活跃线程并行累加 `shared[local_i] += shared[local_i + stride]`，在 $\log_2(\text{TPB})$ 轮内完成规约？

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

下面同时给出**方案一（贴合本题 9 行提示的 Thread-0 归约）**与**方案二（工业级 $O(\log_2 \text{TPB})$ 并行树形归约）**，两者均 100% 满足原题访存约束且完全无死锁。

#### 方案一：Thread-0 片上串行规约（贴合原题提示与 9 行体量）

```python
TPB = 8
def dot_test(cuda):
    def call(out, a, b, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)

        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        if i < size:
            shared[local_i] = a[i] * b[i]
        else:
            shared[local_i] = 0.0
        cuda.syncthreads()

        if local_i == 0:
            total = 0.0
            for k in range(size):
                total += shared[k]
            out[0] = total

    return call
```

**逐行剖析（方案一）：**
- 第 9–12 行：每条线程并行完成 2 次 Global Read（`a[i]`、`b[i]`）、1 次乘法和 1 次 Shared Write；越界槽位显式补 `0.0`。
- 第 13 行：所有线程无条件抵达 `cuda.syncthreads()`，确保所有乘积项均已写入 `shared`。
- 第 15–19 行：仅线程 `0` 在片上 SRAM 中累加 `size` 个部分积到寄存器变量 `total`（避免反复读写全局 `out[0]`），循环结束后一次性写入 `out[0]`（1 次 Global Write）。

**方案一 `CudaProblem.score()` 每线程最大访存统计：**

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| **2** | **1** | **8**（线程 0 读取 `size` 次） | **1** |

---

#### 方案二：顺序寻址并行树形规约（Parallel Tree Reduction，$O(\log_2 \text{TPB})$ 深度）

当 `TPB` 扩大到 256 或 1024 时，方案一的 $O(\text{TPB})$ 串行循环会成为严重瓶颈。工业级 CUDA 核函数使用**顺序寻址并行树形规约**（假设 `TPB` 为 2 的幂次）：

```python
TPB = 8
def dot_tree_test(cuda):
    def call(out, a, b, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)

        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        if i < size:
            shared[local_i] = a[i] * b[i]
        else:
            shared[local_i] = 0.0
        cuda.syncthreads()

        # 并行树形规约：stride 依次折半 (4 -> 2 -> 1)
        stride = TPB // 2
        while stride > 0:
            if local_i < stride:
                shared[local_i] = shared[local_i] + shared[local_i + stride]
            cuda.syncthreads()
            stride //= 2

        if local_i == 0:
            out[0] = shared[0]

    return call
```

**逐步数值追踪（`a = b = [0, 1, 2, 3, 4, 5, 6, 7]`，`TPB = 8`）：**

| 同步轮次 | `stride` | 活跃线程 `local_i` | 更新操作 | 同步后 `shared[0..7]` 状态 |
| :---: | :---: | :---: | :--- | :--- |
| 初始加载 | — | `0..7` | `shared[i] = a[i] * b[i]` | `[0, 1, 4, 9, 16, 25, 36, 49]` |
| 第 1 轮 | `4` | `0, 1, 2, 3` | `s[0]+=s[4], s[1]+=s[5], s[2]+=s[6], s[3]+=s[7]` | `[16, 26, 40, 58, 16, 25, 36, 49]` |
| 第 2 轮 | `2` | `0, 1` | `s[0]+=s[2], s[1]+=s[3]` | `[56, 84, 40, 58, 16, 25, 36, 49]` |
| 第 3 轮 | `1` | `0` | `s[0]+=s[1]` | `[140, 84, 40, 58, 16, 25, 36, 49]` |
| 写回 | — | `0` | `out[0] = shared[0]` | `out[0] = 140` |

**死锁安全性与无竞态证明（方案二）：**
1. **绝对无死锁**：`while stride > 0:` 的循环次数仅取决于编译期常量 `TPB`（对 Block 内所有线程完全相同），且 `cuda.syncthreads()` 位于 `if local_i < stride:` **外部**，因此每一轮同步都会被全 Block 所有线程共同抵达。
2. **无读写竞态**：在同一轮中，被读取的右半区间 `[stride, 2*stride - 1]` 与被写入的左半区间 `[0, stride - 1]` 严格不相交；而左半区间内每个槽位 `local_i` 仅由唯一线程 `local_i` 自身读取并更新。

{% enddetails %}

### 常见踩坑点与硬件性能洞察

1. **串行规约 vs 并行树形规约的扩展性对比**：

| 指标 | Thread-0 串行规约（方案一） | 顺序寻址并行树形规约（方案二） |
| :--- | :--- | :--- |
| 规约步数深度 | $O(\text{TPB})$ | $O(\log_2 \text{TPB})$ |
| `TPB = 8` 时的步数 / 同步次数 | 8 次串行累加 / 1 次同步 | 3 轮并行累加 / 4 次同步 |
| `TPB = 1024` 时的步数 / 同步次数 | **1024 次串行累加**（其余 1023 线程空等） | 仅 **10 轮并行累加**（理论规约延迟降低 ~100×） |
| 适用场景 | 极小 Block 教学演示 | 真实生产级 GPU Reduction 核函数 |

2. **Shared Memory 32-Bank 架构与 Bank Conflict 深度剖析**：
   现代 NVIDIA GPU 将片上 Shared Memory 划分为 **32 个等宽存储体（Banks）**，每 4 字节（1 个 `float32`）按循环交错方式映射：

   $$
   \text{bank\_id}(\text{idx}) = \text{idx} \bmod 32
   $$

   同一 Warp 的 32 条线程在同一时钟周期访问 Shared Memory 时，如果两条及以上线程访问**同一个 Bank 中的不同地址**，硬件必须将这些访问**串行化**（称为 $k$-way Bank Conflict，吞吐率直接降为 $1/k$）。
   - **为何方案二采用“顺序寻址（Sequential Addressing）”`local_i < stride`？**
     当 `TPB = 512`、第一轮 `stride = 256` 时，Warp 0（线程 `0..31`）同时读取 `shared[0..31]` 与 `shared[256..287]`，由于 $256 \equiv 0 \pmod{32}$，32 条线程在两次读取中分别命中 32 个互不相同的 Bank（`0..31`），实现 **0 Bank Conflict**！同时，前 8 个 Warp 全员活跃、后 8 个 Warp 整组跳过，**零 Warp 内分歧**。
   - **反例（交错寻址 Interleaved Addressing）**：若写成 `if local_i % (2 * stride) == 0: shared[local_i] += shared[local_i + stride]` 或 `idx = 2 * stride * local_i`，当 `stride = 1, 2, 4, 8, 16` 时，相邻线程的访问步长依次为 `2, 4, 8, 16, 32`，分别触发 **2-way、4-way、8-way、16-way、32-way Bank Conflict**，性能严重退化。
3. **在 `while` 循环中把 `cuda.syncthreads()` 错写进 `if local_i < stride:` 内部**：
   这是写并行规约最经典的死锁 Bug——第一轮 `local_i >= stride` 的线程直接跳过同步，导致另一半线程永久挂起。切记同步必须写在 `if` 之外、`while` 之内。
4. **向超长向量（`SIZE > TPB`，多 Block）扩展**：
   当向量长度达到百万级、单个 Block 无法容纳时，CUDA 无法直接跨 Block 同步（没有全局 `syncgrid` 语义上的廉价硬件屏障）。工程上通常采用以下两种扩展架构：
   - **两阶段规约（Multi-Pass Reduction）**：每个 Block 将块内归约结果写入中间全局数组 `partial_out[blockIdx.x]`（这正是 **Puzzle 12：Prefix Sum** 的多 Block 块和输出格式），再启动第二个 Kernel 对 `partial_out` 归约。
   - **块内树形规约 + 每 Block 一次原子加**：每个 Block 先在片上算出局部和 `shared[0]`，再仅由 `local_i == 0` 执行一次 `cuda.atomic.add(out, 0, shared[0])`——将全局原子冲突次数从 $N$ 次大幅压缩至 `gridDim.x` 次。

---

## 本章总结：Puzzles 8–10 访存与协作模式全景

| 题目 | 数据流拓扑 | 每线程 Global R / W | 每线程 Shared R / W | `syncthreads()` 次数 | 核心片上机制与硬件收获 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Puzzle 8 · Shared** | 1 对 1（多 Block） | 1 / 1 | 1 / 1 | 1 | 静态常量 `TPB` 声明、Per-Block 隔离、双坐标 `(i, local_i)` 与死锁规避铁律 |
| **Puzzle 9 · Pooling** | 滑窗 3 对 1（单 Block） | **1** / 1 | 3 / 1 | 1 | 片上数据复用将 HBM 读取量压缩至 $1/W$、左边界防负索引保护 |
| **Puzzle 10 · Dot Product** | 全归约 $N$ 对 1（单 Block） | **2** / 1 | 8（串行）或 $O(\log N)$（树形） / 1 | 1（串行）或 $1 + \log_2 \text{TPB}$（树形） | Map-Reduce 分解、越界补零单位元、消除全局写竞态与无 Bank Conflict 树形归约 |

通过这三题，你已经掌握了 SM 片上共享内存的完整工作流。在下一章（Part 4：Puzzles 11–12）中，我们将把这里留下的两个进阶问题彻底补全：**Puzzle 11（1D Convolution）** 将引入多 Block 滑窗的 **Halo 光晕加载技术**，而 **Puzzle 12（Prefix Sum）** 将把 Puzzle 10 中的并行树形规约推广到多 Block 通用并行扫描算法。
