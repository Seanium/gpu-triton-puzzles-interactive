---
title: GPU Puzzle 9：Pooling（共享内存滑动窗口池化）
---

在 [GPU Puzzle 8：Shared Memory](../gpu-p08-shared/) 中，我们演示了 `cuda.shared.array` 与 `cuda.syncthreads()` 的基本语法，但因为每个元素只被本线程读取一次，引入共享内存并未减少全局显存流量。**GPU Puzzle 9** 是全书第一道真正发挥**片上共享内存**（Shared Memory）带宽红利的题目：每个输出位置需要累加其左侧连续 3 个相邻元素，相邻线程的输入窗口高度重叠。

如果每个线程直接从全局显存（Global Memory / HBM）读取窗口内的 3 个元素，内部数据会被重复搬运 3 次；通过让块内所有线程**协作搬运一次**到片上 `shared` 数组、经 `cuda.syncthreads()` 同步后再各自在片上读取邻域窗口，每个线程的全局访存开销被严格压缩至 **1 次全局读 + 1 次全局写**。

---

## 题目规格、张量形状与原版数据流图

### 题目要求

> **Puzzle 9 - Pooling**
>
> Implement a kernel that sums together the last 3 position of `a` and stores it in `out`. You have 1 thread per position. You only need 1 global read and 1 global write per thread.
>
> *Tip: Remember to be careful about syncing.*
>
> （实现一个核函数，将向量 `a` 中截至当前位置的最后 3 个位置求和并存入 `out`。每个位置分配 1 个线程，且每个线程最多只需要 1 次全局内存读与 1 次全局内存写。提示：务必谨慎处理线程同步。）

### 张量规格与启动配置

| 配置项 | 本题精确取值 | 含义与硬件对应 |
| :--- | :--- | :--- |
| **数学规范 `pool_spec`** | $\text{out}[i] = \sum_{k = \max(i - 2,\, 0)}^{i} a[k]$ | 窗口宽度 $W = 3$ 的 1D 因果滑动窗口求和（Causal Sum Pooling） |
| **向量长度 `SIZE`** | `8` | 通过标量参数 `size` 传入核函数 |
| **输入张量 `a`** | `np.arange(8)`，形状 `(8,)` | 值为 `[0, 1, 2, 3, 4, 5, 6, 7]` |
| **输出张量 `out`** | `np.zeros(8)`，形状 `(8,)` | 期望结果为 `[0., 1., 3., 6., 9., 12., 15., 18.]` |
| **每块线程数 `threadsperblock`** | `Coord(8, 1)`（`TPB = 8`） | `cuda.blockDim.x = 8`，`cuda.blockDim.y = 1` |
| **网格块数 `blockspergrid`** | `Coord(1, 1)` | 单 Block 完整覆盖 `a`，因此块内坐标与全局坐标满足 `local_i == i` |
| **片上共享内存 `shared`** | `cuda.shared.array(8, numba.float32)` | 8 个 FP32 槽位（32 Bytes），作用域限定在当前 Block 内 |
| **目标访存指标（Max Per Thread）** | `Global Reads = 1`，`Global Writes = 1` | `Shared Reads = 3`，`Shared Writes = 1` |

![GPU Puzzle 9 原版 Chalk 数据流图（Pooling）：顶部 8 个彩色机器人图标代表单个 Thread Block 内的 8 个线程（threadIdx.x = 0..7），下方 Block 0 0 灰框中并排展示长度为 8 的输入向量 a 与输出向量 out；由于起始代码尚未调用 cuda.syncthreads()，共享内存快照列 S0' 尚未显现，完成填充与同步后 S0' 将出现在 a 与 out 之间并承接全部邻域读取](/assets/images/gpu/gpu_puzzle_9_pooling_c43_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：为什么起始图里看不到共享内存列 S0'？</div>

对照上游追踪器 `lib.py` 的实现逻辑，可以精确理解 Chalk 数据流图的演化过程：

1. **起始状态（未填充）**：虽然起始代码已经声明了 `shared = cuda.shared.array(TPB, numba.float32)`，但尚未调用 `cuda.syncthreads()`。在 `lib.py` 中，`draw_base` 仅绘制同步之后的共享内存版本表（`refs[1:]`，记作 `S0'`），因此未调用屏障时图中只有 `a` 和 `out` 两列。
2. **完成题解后的预期形态**：写入 `shared[local_i] = a[i]` 并执行 `cuda.syncthreads()` 后，`a` 与 `out` 之间会出现一列 8 格的共享内存表 **`S0'`**。
   - **左半区（`a -> S0'`）**：8 条平行水平连线，每个线程仅发起 1 次全局读与 1 次共享写。
   - **右半区（`S0' -> out`）**：线程 0 连 1 条线（`S0'[0]`），线程 1 连 2 条线（`S0'[0..1]`），线程 2 至 7 各连 3 条扇入连线（`S0'[i-2..i]`），全部重用片上数据而不回访全局内存 `a`。

</div>

---

## 原版起始代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cells 43–44）的完整规范函数、起始代码与校验调用，未删节任何参数或代码行：

```python
def pool_spec(a):
    out = np.zeros(*a.shape)
    for i in range(a.shape[0]):
        out[i] = a[max(i - 2, 0) : i + 1].sum()
    return out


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
problem.show()
```

完成核函数填充后，执行 Numba CUDA 编译与数值校验：

```python
problem.check()
```

对比朴素全局读方案与共享内存方案在 `problem.show()` 中统计的 `Score (Max Per Thread)`：

| 实现方案 | Global Reads | Global Writes | Shared Reads | Shared Writes | 是否满足题设约束 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 朴素直接读取 `a[i-2..i]` | `3` | `1` | `0` | `0` | 否（超出 1 次全局读上限） |
| **共享内存两阶段协作（本题目标）** | **`1`** | **`1`** | **`3`** | **`1`** | **是（达到全局访存理论下界）** |

---

## 硬件机制、访存压缩与边界索引数学推导

### 因果滑动窗口的定义与逐线程执行追踪

对长度为 $N$ 的 1D 向量 $a$，窗口宽度 $W = 3$ 的因果池化将每个输出位置 $i \in \{0, 1, \dots, N - 1\}$ 映射为闭区间 $[\max(i - 2,\, 0),\, i]$ 内元素的和：

$$\text{out}[i] = \sum_{k = \max(i - 2,\, 0)}^{i} a[k] = \begin{cases} a[0], & i = 0 \\ a[0] + a[1], & i = 1 \\ a[i - 2] + a[i - 1] + a[i], & i \ge 2 \end{cases}$$

当输入为等差序列 $a[k] = k$ 且 $i \ge 2$ 时，可化简为闭式公式：

$$\text{out}[i] = (i - 2) + (i - 1) + i = 3i - 3 = 3(i - 1)$$

下表列出本题全部 8 个线程（`TPB = 8`、`SIZE = 8`）在共享内存两阶段执行下的完整追踪结果：

| 线程 `local_i` / `i` | 有效窗口下标范围 | 窗口长度 $L(i)$ | 阶段 1：搬运入片上 | 阶段 2：片上读取与累加表达式 | 输出 `out[i]` | `(GR, GW, SR, SW)` |
| :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| `0` | `[0]` | `1` | `shared[0] = a[0]` (`0`) | `shared[0]` | `0.0` | `(1, 1, 1, 1)` |
| `1` | `[0, 1]` | `2` | `shared[1] = a[1]` (`1`) | `shared[1] + shared[0]` (`1 + 0`) | `1.0` | `(1, 1, 2, 1)` |
| `2` | `[0, 1, 2]` | `3` | `shared[2] = a[2]` (`2`) | `shared[2] + shared[1] + shared[0]` (`2 + 1 + 0`) | `3.0` | `(1, 1, 3, 1)` |
| `3` | `[1, 2, 3]` | `3` | `shared[3] = a[3]` (`3`) | `shared[3] + shared[2] + shared[1]` (`3 + 2 + 1`) | `6.0` | `(1, 1, 3, 1)` |
| `4` | `[2, 3, 4]` | `3` | `shared[4] = a[4]` (`4`) | `shared[4] + shared[3] + shared[2]` (`4 + 3 + 2`) | `9.0` | `(1, 1, 3, 1)` |
| `5` | `[3, 4, 5]` | `3` | `shared[5] = a[5]` (`5`) | `shared[5] + shared[4] + shared[3]` (`5 + 4 + 3`) | `12.0` | `(1, 1, 3, 1)` |
| `6` | `[4, 5, 6]` | `3` | `shared[6] = a[6]` (`6`) | `shared[6] + shared[5] + shared[4]` (`6 + 5 + 4`) | `15.0` | `(1, 1, 3, 1)` |
| `7` | `[5, 6, 7]` | `3` | `shared[7] = a[7]` (`7`) | `shared[7] + shared[6] + shared[5]` (`7 + 6 + 5`) | `18.0` | `(1, 1, 3, 1)` |

注意表中最后两行对全局内存访问次数的差异：线程 `0` 与 `1` 处于左边界，仅触发 1 次与 2 次共享读；线程 `2..7` 触发满窗 3 次共享读，因此全块 `Max Per Thread` 的 `Shared Reads = 3`，而所有 8 个线程的 `Global Reads` 严格锁定在 `1`。

### 全局显存读取压缩倍率的严格推导

<div class="formula-card">

<div class="box-label">核心推导：全局内存流量缩减倍率与数据复用因子</div>

设单块处理长度为 $N$ 的向量，因果滑动窗口宽度为 $W$（满足 $1 \le W \le N$）。

**1. 朴素全局内存直接读取的总事务量**

第 $i$ 个线程需要读取的窗口元素个数为 $L(i) = \min(i + 1,\, W)$。将全块 $N$ 个线程的全局读次数按边界区（$0 \le i \le W - 2$）与满窗区（$W - 1 \le i \le N - 1$）拆项求和：

$$R_{\text{naive}}(N, W) = \sum_{i=0}^{N-1} \min(i + 1,\, W) = \sum_{i=0}^{W-2} (i + 1) + \sum_{i=W-1}^{N-1} W$$

利用等差数列求和公式 $\sum_{m=1}^{W-1} m = \dfrac{(W - 1)W}{2}$，并注意到满窗区共有 $(N - 1) - (W - 1) + 1 = N - W + 1$ 项：

$$R_{\text{naive}}(N, W) = \frac{W(W - 1)}{2} + (N - W + 1) W = NW - W^2 + W + \frac{W^2 - W}{2} = NW - \frac{W(W - 1)}{2}$$

等价地，也可以按**元素被复用次数**反向计数：内部元素 $a[k]$（$0 \le k \le N - W$）恰好落入线程 $k, k+1, \dots, k+W-1$ 的窗口中，被读取 $W$ 次；右侧尾部元素 $a[N - r]$（$1 \le r \le W - 1$）仅被读取 $r$ 次，求和同样得到 $(N - W + 1)W + \frac{W(W-1)}{2}$。

**2. 共享内存协作加载的总全局读次数**

每个有效线程仅将自身对应的 $a[i]$ 搬运一次至片上 `shared[local_i]`，后续窗口内全部邻域读取均命中 SM 片上 SRAM：

$$R_{\text{shared}}(N) = N$$

**3. 全局读流量压缩倍率 $\rho(N, W)$**

$$\rho(N, W) = \frac{R_{\text{naive}}(N, W)}{R_{\text{shared}}(N)} = \frac{NW - \dfrac{W(W - 1)}{2}}{N} = W - \frac{W(W - 1)}{2N}$$

代入本题参数 $N = 8, W = 3$：

$$R_{\text{naive}}(8, 3) = 8 \times 3 - \frac{3 \times 2}{2} = 21 \text{ 次}, \qquad R_{\text{shared}}(8) = 8 \text{ 次}$$

$$\rho(8, 3) = \frac{21}{8} = 2.625\times, \qquad \lim_{N \to \infty} \rho(N, W) = W = 3\times$$

从存储层次性能看，NVIDIA GPU 的片外 HBM 全局显存访问延迟约为 $200\text{–}400$ 个时钟周期，而 SM 片上 Shared Memory 的访问延迟仅约 $20\text{–}30$ 个时钟周期、聚合带宽高出约一个数量级。将每个内部元素的 $W - 1 = 2$ 次冗余读从 HBM 转移至 SRAM，是所有 Stencil（模板计算）、1D/2D 卷积与分块矩阵乘优化的第一性原理。

</div>

### 两阶段协作流水线与 `cuda.syncthreads()` 同步屏障位置

在 SIMD/SIMT 执行模型下，同一 Thread Block 内的不同 Warp（每 32 线程一组）由 SM 的 Warp Scheduler 独立发射指令，硬件**不保证**线程 `local_i - 1` 一定先于线程 `local_i` 完成 `shared[local_i - 1] = a[i - 1]` 的写入。因此本核函数必须严格划分为三个阶段：

1. **阶段 1（协作加载）**：有效线程 `i < size` 执行 `shared[local_i] = a[i]`，将各自负责的全局元素写入片上缓冲区。
2. **块级同步屏障（Barrier）**：全块所有线程无条件执行 `cuda.syncthreads()`，对应 PTX 指令 `bar.sync 0`。硬件保证：**任意线程穿过该屏障后，全块所有线程在屏障之前对 `shared` 发起的写入均已全局可见**，彻底消除跨线程**读后写**（RAW，Read-After-Write）数据竞态。
3. **阶段 2（片上窗口累加与写回）**：有效线程 `i < size` 根据 `local_i` 的边界位置读取 `shared[local_i]`、`shared[local_i - 1]`、`shared[local_i - 2]`，相加后一次性写入 `out[i]`。

这里隐藏着一个极易踩中的工程陷阱：**为什么必须把 `if i < size:` 拆成两段，而不能把 `cuda.syncthreads()` 写进 `if i < size:` 内部？**

- 在 [GPU Puzzle 8](../gpu-p08-shared/) 的起始代码中，`cuda.syncthreads()` 曾被写在 `if i < size:` 内部；当时没有死锁，仅仅因为 `SIZE = 8` 恰好被 `TPB = 4` 整除，两个 Block 内全部线程都进入了分支。
- 一旦输入长度 `size` 不是 `TPB` 的整数倍（例如单块 `TPB = 8` 但 `size = 5`，或多块尾块），满足 `i >= size` 的线程将跳过 `if` 分支，永远无法抵达里面的 `bar.sync` 屏障；而已经到达屏障的活跃线程将无限等待其余线程到来，导致整个 Block **永久死锁**（Undefined Behavior / Hang）。
- 因此，生产级 CUDA 内核的标准范式是 **Split-Guard Barrier（分体守卫屏障）**：第一段 `if i < size:` 结束后退回顶层缩进调用 `cuda.syncthreads()`，再开启第二段 `if i < size:` 执行计算与写回。

使用下方交互检查器验证满载块与非对齐块的守卫状态：

- **复现本题默认配置**：将 `Block 内线程数 TPB` 设为 `8`、`有效张量长度 N` 设为 `8`，确认全部 8 个线程处于活跃态，所有槽位均被写入 `shared[0..7]`。
- **验证分体守卫的必要性**：保持 `TPB = 8`，将 `N` 拖至 `5` 或 `6`，观察尾部 `tid = 5, 6, 7` 切换为 `GUARD` 状态。此时这 3 个线程虽然不得读取 `a[i]` 也不得写入 `out[i]`，但**必须**在两段 Guard 之间无条件抵达 `cuda.syncthreads()`，才能放行前 5 个活跃线程继续执行阶段 2 的窗口求和。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

### 硬件深度透视：Bank Conflict、寄存器复用与跨块边界

<div class="intuition-box">

<div class="box-label">底层架构剖析：三条经常被忽略的硬件细节</div>

1. **零 Bank Conflict 访存模式**：NVIDIA GPU 的 Shared Memory 在物理上划分为 32 个独立的 4-Byte 内存存储体（Bank），FP32 元素的存储体映射为 $\text{bank}(\text{idx}) = \text{idx} \bmod 32$。
   - 写入阶段 `shared[local_i] = a[i]`：相邻线程 $t$ 访问存储体 $t \bmod 32$，步长为 1，**0 冲突**。
   - 读取阶段 `shared[local_i]`、`shared[local_i - 1]`、`shared[local_i - 2]`：三条指令分别将活跃线程 $t$ 映射到 $t \bmod 32$、$(t - 1) \bmod 32$、$(t - 2) \bmod 32$。同一指令周期内，不同线程始终落在互异的 Bank 上，全部为 **无冲突单周期广播/并发读取**。
2. **寄存器复用与 `lib.py` 计分器的微妙差异**：在真实 NVIDIA 编译器（NVCC / Numba PTX）中，线程 `i` 在阶段 1 已经将 `a[i]` 读入本地寄存器 `val = a[i]`，写入 `shared[local_i] = val` 后，阶段 2 可以直接用 `val + shared[local_i - 1] + shared[local_i - 2]` 省去 1 次 `Shared Read`（从 3 次降为 2 次）。但在 `GPU-Puzzles` 的纯 Python 符号追踪器 `lib.py` 中，`val` 保留的是原始来源标记 `("a", i)`，若将其直接用于计算 `out[i]`，计分器会把 `a[i]` 再次记为 1 次 `Global Read`，导致 `Global Reads` 被误算为 `2`。因此在本题测试框架下，阶段 2 应当统一从 `shared[local_i]` 读取。
3. **单块边界假设与多块 Halo 光晕的演进**：本题启动配置为 `blockspergrid = Coord(1, 1)`，故全向量都在同一块 Shared Memory 内，不存在跨块窗口。一旦将数组拉长至 $N > \text{TPB}$ 启用多 Block，第 $b \ge 1$ 个 Block 最左侧的 $W - 1 = 2$ 个线程（`local_i = 0, 1`）所需的 $a[b \cdot \text{TPB} - 1]$ 与 $a[b \cdot \text{TPB} - 2]$ 落在前一个 Block 的覆盖区间内，无法从 `shared[0..TPB-1]` 中直接获取——这正是 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/) 引入 **Halo（光晕边界）扩展共享内存**的直接动因。

</div>

---

## 完整参考题解与逐行剖析

建议先自行补全 `pool_test` 并运行 `problem.show()` 观察 `S0'` 列的数据流连线，再展开下方参考实现核对：

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现（Verified Solution）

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
                out[i] = shared[local_i]
            elif local_i == 1:
                out[i] = shared[local_i] + shared[local_i - 1]
            else:
                out[i] = shared[local_i] + shared[local_i - 1] + shared[local_i - 2]

    return call
```

### 逐行机制剖析

1. **`shared = cuda.shared.array(TPB, numba.float32)`**（起步代码提供）：
   - 在当前 Block 所属 SM 的片上共享内存中静态分配 8 个 `float32` 槽位。容量参数 `TPB` 必须是编译期 Python 整数常量，不可使用运行时变量 `size`。
2. **`if i < size:` / `shared[local_i] = a[i]`**：
   - 每个有效线程仅执行 **1 次 Global Read**（读取 `a[i]`）与 **1 次 Shared Write**（写入 `shared[local_i]`）。
   - 使用全局下标 `i` 寻址 `a`，使用块内局部下标 `local_i` 寻址 `shared`，保持全局内存与块内缓冲区的坐标解耦。
3. **`cuda.syncthreads()`**：
   - 严格置于 `if i < size:` **外部**，确保全块全部 8 个线程（包括一般场景下可能被 Guard 屏蔽的尾线程）都能抵达同一屏障。
   - 在 `lib.py` 中，此调用将 `shared` 从未同步态 `S0` 切换为已同步快照 `S0'`，使后续跨线程读取通过追踪器断言。
4. **`if i < size:`**（第二段分体守卫）：
   - 重新筛选出合法输出位置，拦截 `i >= size` 的线程，防止越界写入 `out[i]` 或读取未初始化的 `shared` 尾槽位。
5. **`if local_i == 0:` / `elif local_i == 1:` / `else:`**：
   - 精确实现 $\max(i - 2,\, 0)$ 左边界裁剪：
     - `local_i == 0`：仅累加 1 项 `shared[0]`，规避非法负索引 `shared[-1]` 与 `shared[-2]`。
     - `local_i == 1`：累加 2 项 `shared[1] + shared[0]`，规避非法负索引 `shared[-1]`。
     - `local_i >= 2`：累加满窗 3 项 `shared[local_i] + shared[local_i - 1] + shared[local_i - 2]`。
   - 累加结果直接写入 `out[i]`，不修改 `shared` 中的任何元素，因此完全不存在**写后读**（WAR）数据竞态，也无需第二次 `cuda.syncthreads()`。
   - 运行 `problem.show()` 得分：`Global Reads = 1`、`Global Writes = 1`、`Shared Reads = 3`、`Shared Writes = 1`；运行 `problem.check()` 输出 `[0., 1., 3., 6., 9., 12., 15., 18.]`，与 `pool_spec(a)` 完全一致。

### 等价循环泛化写法（适用于任意窗口宽度 $W$）

当池化窗口宽度 $W$ 较大（如 $W = 7$ 或 $W = 16$）时，逐一展开 `if/elif` 分支过于冗长，可改写为寄存器累加循环（同样完全通过 `problem.show()` 与 `problem.check()`）：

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
            total = 0.0
            for offset in range(3):
                if local_i - offset >= 0:
                    total += shared[local_i - offset]
            out[i] = total

    return call
```

- 在 Numba CUDA 编译时，常量范围 `range(3)` 会被 LLVM/NVVM 自动完全展开（Loop Unrolling），生成的 PTX 机器码与显式分支版本性能等价，且只需修改循环上界即可推广到任意因果窗口宽度 $W$。

</details>

---

## 常见错误与工程陷阱

| 错误模式 | 典型错误代码 | 底层后果与现象 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **漏写 `cuda.syncthreads()`** | 写完 `shared[local_i] = a[i]` 后直接读 `shared[local_i - 1]` | **RAW 读后写竞态**：其他线程尚未把数据写入 `shared` 就被提前读取，真实 GPU 读到随机脏数据；`lib.py` 直接抛出 `AssertionError: You may be reading/writing from an un'synced array` | 在所有线程写完 `shared` 后、任何线程读取相邻槽位前，插入无条件 `cuda.syncthreads()` |
| **把 `syncthreads()` 放进条件分支** | 将 `cuda.syncthreads()` 写在 `if i < size:` 或 `if local_i >= 2:` 内部 | **屏障死锁（Warp/Block Hang）**：当存在线程未进入该分支时（如 `size < TPB` 或 `local_i < 2`），已到达 `bar.sync` 的线程永久挂起等待 | 采用 Split-Guard 模式，把 `cuda.syncthreads()` 放在所有条件分支之外的顶层路径上 |
| **缺少左边界负下标保护** | 直接对所有线程写 `shared[local_i] + shared[local_i - 1] + shared[local_i - 2]` | **隐蔽越界陷阱**：`local_i = 0, 1` 会产生 `-1, -2` 下标；Python/NumPy 的负索引会静默回绕读到 `shared[7]`、`shared[6]`（算出错误数值却不报错），真实 CUDA 则发生共享内存非法越界读 | 显式处理 `local_i == 0`、`local_i == 1` 分支，或在循环中加守卫 `if local_i - offset >= 0:` |
| **绕过 Shared Memory 直接读 `a`** | `out[i] = a[i] + a[i - 1] + a[i - 2]` | 数值结果虽正确，但 `Global Reads = 3`，违反本题 `1 global read per thread` 的访存压缩目标，且完全未利用片上复用 | 先由每个线程单次读取 `a[i]` 写入 `shared[local_i]`，同步后仅从 `shared` 读取窗口数据 |
| **原地覆写 `shared[local_i]` 引发竞态** | `shared[local_i] = shared[local_i] + shared[local_i - 1] + shared[local_i - 2]` | **WAR 写后读竞态**：线程 `local_i` 在线程 `local_i + 1` 或 `local_i + 2` 完成读取前就覆盖了 `shared[local_i]` 的原值，导致右侧线程读到已经被累加过的脏值 | 将累加结果暂存在线程私有寄存器或直接写入全局输出 `out[i]`，保持 `shared` 在阶段 2 只读 |
| **缓存 `val = a[i]` 用于阶段 2 累加** | `val = a[i]; shared[local_i] = val; ...; out[i] = val + shared[local_i - 1] + ...` | 真实 CUDA 下可行且省 1 次共享读，但在 `lib.py` 符号追踪器中 `val` 仍带有全局来源标签 `("a", i)`，导致 `Score` 报告 `Global Reads = 2` | 在本题框架内统一读取 `shared[local_i]`，保证符号追踪图严格显示 `Global Reads = 1` |
| **用全局坐标 `i` 索引 `shared`** | `shared[i] = a[i]` | 本题因单块 `blockspergrid = Coord(1, 1)` 碰巧 `i == local_i` 而掩盖错误；一旦扩展至多块，Block 1 的 `i >= TPB` 会立即触发共享内存越界 | `shared` 永远使用块内坐标 `local_i`（`cuda.threadIdx.x`）索引，全局数组 `a`、`out` 使用全局坐标 `i` 索引 |

---

## 工程自检问答

{% details 自检 1：如果将输入扩大到 SIZE = 16、保持 TPB = 8 并启动 blockspergrid = Coord(2, 1)，直接复用本题核函数会在哪些位置算错？如何修复？ %}

**出错位置**：`Block 1`（覆盖全局下标 $i \in [8, 15]$）最左侧的两个输出位置 **`out[8]`（`local_i = 0`）** 与 **`out[9]`（`local_i = 1`）**。

1. **数学期望值**：
   - `out[8]` 应为 $a[6] + a[7] + a[8] = 6 + 7 + 8 = 21$；
   - `out[9]` 应为 $a[7] + a[8] + a[9] = 7 + 8 + 9 = 24$。
2. **直接复用本题核函数的错误输出**：
   - `Block 1` 的 `shared[0..7]` 只加载了 `a[8..15]`，完全不包含属于 `Block 0` 的 `a[6]` 与 `a[7]`；
   - 当 `local_i == 0` 时，核函数只输出 `shared[0] = a[8] = 8`（漏加 $a[6], a[7]$）；
   - 当 `local_i == 1` 时，核函数只输出 `shared[1] + shared[0] = a[9] + a[8] = 17`（漏加 $a[7]$）。
3. **修复方案（Halo / 光晕加载）**：
   - 将共享内存容量扩展为 `TPB + 2`（在左侧多留 $W - 1 = 2$ 个光晕槽位），主体数据存入 `shared[local_i + 2] = a[i]`；
   - 由 `local_i < 2` 的前两个线程额外将左邻跨块元素 `a[i - 2]`（当 `i >= 2` 时，否则填 `0.0`）加载到 `shared[local_i]`；
   - 同步后所有线程统一计算 `shared[local_i] + shared[local_i + 1] + shared[local_i + 2]`（此时单个线程最多需 2 次全局读，总全局读为 $N + 2(G - 1)$）。这一跨块协作加载模式将在 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/) 中完整实战。

{% enddetails %}

{% details 自检 2：如果在阶段 2 中漏写了 local_i == 0 和 local_i == 1 的左边界分支，直接写 out[i] = shared[local_i] + shared[local_i - 1] + shared[local_i - 2]，在 problem.show() 和 problem.check() 中分别会发生什么？ %}

1. **在 `problem.show()`（Python/NumPy 模拟）中**：
   - 查看 `lib.py` 的 `Table.__getitem__`：`self.array[index]` 使用的是 NumPy 数组索引，且边界断言只检查了上界 `if index[0] >= self.size[0]:`，**没有检查负下标**！
   - 因此 `shared[-1]` 会被 NumPy 静默回绕解析为 `shared[7]`，`shared[-2]` 会被解析为 `shared[6]`，`problem.show()` 不仅不会报错，还会画出从 `S0'[7]`、`S0'[6]` 反向连回 `out[0]` 与 `out[1]` 的错误跨端弧线。
2. **在 `problem.check()`（真实 Numba CUDA GPU 执行）中**：
   - CUDA 设备端数组没有 Python 负下标回绕语义，`shared[-1]` 与 `shared[-2]` 指向共享内存分配段之前的非法偏移地址（Out-of-Bounds Shared Memory Read）；
   - 轻则读出未定义的随机垃圾值导致 `assert_allclose` 校验失败，重则触发 `CUDA_ERROR_ILLEGAL_ADDRESS` 使整个 CUDA 上下文崩溃。

{% enddetails %}

{% details 自检 3：将因果池化推广到单块 N = TPB = 256、窗口宽度 W = 16，对比朴素方案与共享内存方案的总全局读次数与压缩倍率。 %}

直接代入前文推导的精确公式：

1. **朴素全局读总次数**：
   $$R_{\text{naive}}(256, 16) = N W - \frac{W(W - 1)}{2} = 256 \times 16 - \frac{16 \times 15}{2} = 4096 - 120 = 3976 \text{ 次}$$
2. **共享内存协作加载总全局读次数**：
   $$R_{\text{shared}}(256) = 256 \text{ 次}$$
3. **全局读流量压缩倍率**：
   $$\rho(256, 16) = \frac{3976}{256} = 16 - \frac{120}{256} = 15.53125\times$$
4. **每块 Shared Memory 占用**：
   $$256 \times 4\text{ B} = 1024\text{ B} = 1\text{ KiB}$$
   仅消耗现代 SM 片上共享内存（通常 $48\text{–}228\text{ KiB}$）不到 $2\%$，即可换取超过 $15.5\times$ 的全局显存读取压缩。

{% enddetails %}

{% details 自检 4：为什么本题只需要 1 次 cuda.syncthreads()，而不需要第 2 次？什么情况下才必须使用 2 次同步屏障？ %}

- **本题只需 1 次屏障的原因**：`shared` 在整个核函数生命周期中只经历**一轮写 + 一轮只读**。阶段 1 写入后，通过 1 次 `cuda.syncthreads()` 消除 RAW（读后写）竞态；阶段 2 所有线程仅读取 `shared` 并将结果写入各自独立的 `out[i]`，不会再修改 `shared`，因此不存在 WAR（写后读）竞态，也不存在后续覆盖。
- **何时必须使用 2 次屏障**：当共享内存被**多轮循环复用并覆写**时（例如 [GPU Puzzle 12：Prefix Sum](../gpu-p12-prefix-sum/) 的树形归约，或 [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) 中沿 $K$ 维滑动加载下一块 Tile 到同一个 `a_shared` / `b_shared`），必须使用双屏障：
  - **屏障 1**（加载后、计算前）：防止快速线程提前读到未写完的新 Tile（消 RAW）；
  - **屏障 2**（计算后、下一轮加载前）：防止快速线程提前把下一轮 Tile 覆盖写入 `shared`，破坏慢速线程仍在读取的当前 Tile（消 WAR）。

{% enddetails %}

<div class="takeaway">

**本节核心收束**：GPU Puzzle 9 完整确立了片上共享内存优化的三步范式——**协作单次加载（`shared[local_i] = a[i]`）→ 顶层无条件同步屏障（`cuda.syncthreads()`）→ 片上只读窗口复用（`out[i] = sum(shared[...])`）**，将每线程全局读从 $W = 3$ 压缩至理论下界 $1$，并彻底避免了 RAW/WAR 竞态与分支屏障死锁。下一步，[GPU Puzzle 10：Dot Product](../gpu-p10-dot-product/) 将在相同共享内存基础上引入全块归约与单点写回竞态防护，而 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/) 将把本题的滑动窗口扩展到跨 Block 的 Halo 光晕加载。

</div>
