---
title: GPU Puzzle 10：Dot Product（共享内存向量点积）
---

在 [GPU Puzzle 1](../gpu-p01-map/) 至 [GPU Puzzle 9](../gpu-p09-pooling/) 中，输入张量与输出张量始终保持相同长度——每个输出槽位 `out[i]` 都能唯一绑定到一个负责写入的线程，不存在多对一的写入冲突。即使在 [GPU Puzzle 9：Pooling](../gpu-p09-pooling/) 中每个线程需要读取 3 个相邻元素，输出端依然是“1 线程写 1 槽位”的独立映射。

**GPU Puzzle 10（Dot Product）** 首次引入 GPU 并行计算中最关键的结构转折——**多对一归约**（Many-to-One Reduction）：输入为两个长度为 $N = 8$ 的向量 `a` 和 `b`，输出却坍缩为一个标量 `out[0]`。直接让所有线程累加到全局内存 `out[0]` 会立刻触发数据竞态，因此必须把计算拆分为**片上并行乘积**、**块内屏障同步**与**单点归约写回**三个严格有序的阶段。

---

## 题目规格、张量形状与原版示意图

### 题目要求

> **Puzzle 10 - Dot Product**
>
> Implement a kernel that computes the dot-product of `a` and `b` and stores it in `out`. You have 1 thread per position. You only need 2 global reads and 1 global write per thread.
>
> *Note: For this problem you don't need to worry about number of shared reads. We will handle that challenge later.*
>
> （实现计算向量 `a` 与 `b` 内积并将结果存入 `out` 的核函数。每个元素位置分配 1 个线程；每个线程最多只需 2 次全局读和 1 次全局写。注：本题暂不限制共享内存读取次数，该优化将在后续并行归约章节解决。）

### 张量规格与启动配置

| 配置项 | 本题精确取值 | 含义与硬件对应 |
| :--- | :--- | :--- |
| **数学规范 `dot_spec`** | $\text{out}[0] = \mathbf{a} \cdot \mathbf{b} = \sum_{i=0}^{7} a[i]\,b[i]$ | NumPy 矩阵/向量内积运算符 `a @ b` |
| **向量长度 `SIZE` / 块内线程 `TPB`** | `SIZE = 8`，`TPB = 8` | `size` 作为标量参数传入核函数；`TPB` 为编译期常量 |
| **输入向量 `a`** | `np.arange(8)`，形状 `(8,)` | 值为 `[0, 1, 2, 3, 4, 5, 6, 7]` |
| **输入向量 `b`** | `np.arange(8)`，形状 `(8,)` | 值为 `[0, 1, 2, 3, 4, 5, 6, 7]` |
| **输出张量 `out`** | `np.zeros(1)`，形状 `(1,)` | 仅含 1 个标量槽位 `out[0]`，期望输出为 `140.0` |
| **片上共享内存 `shared`** | `cuda.shared.array(TPB, numba.float32)` | 长度为 8 的 FP32 片上数组（32 字节），块内全体线程共享 |
| **线程块布局 `threadsperblock`** | `Coord(8, 1)` | `blockDim.x = 8`，`blockDim.y = 1`（每元素 1 线程） |
| **网格布局 `blockspergrid`** | `Coord(1, 1)` | 单 Block 执行，不涉及跨 Block 归约 |
| **目标访存上限（Max Per Thread）** | `Global Reads = 2`，`Global Writes = 1` | `Shared Writes = 1`；参考实现中线程 0 的 `Shared Reads = 8` |

![GPU Puzzle 10 原版 Chalk 启动示意图（Dot）：顶部 8 个彩色机器人图标对应单 Block 内的 8 个线程（threadIdx.x = 0..7），下方灰框 Block 0 0 左侧为长度为 8 的全局输入向量 a 与 b，右侧为仅含 1 个槽位的标量输出 out，尚未连线表示核函数主体待补全](/assets/images/gpu/gpu_puzzle_10_dot_product_c47_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：从 1-to-1 映射到 Many-to-One 漏斗结构</div>

对比前几题的 Chalk 示意图，Puzzle 10 的拓扑结构发生了根本变化：

1. **输入端与输出端维度不对称**：左侧全局内存有两条长度为 8 的向量 `a`、`b`，右侧全局输出 `out` 只有 **1 个方格**（`out[0]`）。
2. **共享内存作为中间汇流层**：补全核函数并调用 `cuda.syncthreads()` 后，`lib.py` 会在输入与输出之间自动绘制出同步后的共享内存表 `S0'`（长度 8）。第 1 阶段 8 个线程各自把两条全局连线（`a[i]` 与 `b[i]`）汇入 `S0'[local_i]`；第 2 阶段由单一线程（`local_i == 0`）将 `S0'[0..7]` 的 8 条片上连线全部汇总至唯一的 `out[0]`。

</div>

---

## 原版起始代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cells 47–48）的完整规格函数、起始代码与校验入口（未作任何删节）：

```python
def dot_spec(a, b):
    return a @ b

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
problem.show()
```

补全代码后运行数值验证（期望比对 `Spec : 140`）：

```python
problem.check()
```

### `lib.py` 的符号追踪与评分规则

调用 `problem.show()` 时，`lib.py` 对 `Block 0 0` 中的全部 8 个线程逐一执行符号追踪，并统计每个线程的最大访存次数 `Score (Max Per Thread)`：

- 每次调用 `cuda.syncthreads()`，`lib.py` 会把共享内存表从 `S0` 切换为新版本 `S0'`，并将屏障前的写记录绑定到 `S0'`。若某线程未同步就直接读取其他线程写入的槽位，符号追踪器会直接抛出 `AssertionError: You may be reading/writing from an un'synced array`。
- 完成标准参考实现后，输出指标表如下：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| `2` | `1` | `8` | `1` |

其中 `Global Reads = 2` 与 `Shared Writes = 1` 来自全部 8 个线程在第 1 阶段的并行乘积；`Shared Reads = 8` 与 `Global Writes = 1` 来自 `local_i == 0` 线程在第 2 阶段的归约写回（其余 7 个线程的 `Shared Reads` 与 `Global Writes` 均为 `0`，表内报告的是全块逐项最大值）。

---

## 硬件机制、访存复杂度与数学推导

### 1. 数值展开与并行写回竞态的根源

两个长度为 $N$ 的实向量的标准内积定义为：

$$y = \langle \mathbf{a}, \mathbf{b} \rangle = \sum_{i=0}^{N-1} a_i \cdot b_i$$

代入本题测试数据 $a_i = b_i = i$（$i \in \{0, 1, \dots, 7\}$），逐项乘积为 $p_i = i^2$：

$$\mathbf{p} = [0,\ 1,\ 4,\ 9,\ 16,\ 25,\ 36,\ 49]$$

利用平方和闭式公式（Faulhaber 公式）验证精确输出：

$$y = \sum_{i=0}^{N-1} i^2 = \frac{(N - 1)\,N\,(2N - 1)}{6} = \frac{7 \times 8 \times 15}{6} = 140$$

为什么不能省去共享内存、直接让每个线程执行 `out[0] = out[0] + a[i] * b[i]`？从 GPU 指令流水线看，语句 `out[0] += prod` 并非原子操作，而是被编译为三条分离的机器指令：

1. **LDG**：从全局显存读取当前 `out[0]` 至线程私有寄存器 `r_old`；
2. **FADD**：在寄存器中计算 `r_new = r_old + prod`；
3. **STG**：将 `r_new` 写回全局显存地址 `out[0]`。

在 SIMT 模型下，同属一个 Warp 的 8 个线程锁步（Lockstep）发射指令：它们会在同一周期读到相同的旧值 `out[0] = 0`，各自算出 $0 + p_i$，然后同时向同一地址发起 `STG`。硬件只保证写操作串行落盘而不合并数值，最终 `out[0]` 只会保留最后落盘的某一个线程的乘积（例如 `49`），其余 7 项乘积全部丢失——这就是典型的 **读-改-写（Read-Modify-Write，RMW）数据竞态**。

即使改用硬件原子加指令 `cuda.atomic.add(out, 0, prod)` 消除竞态，所有线程也会在单一全局显存地址上串行排队竞争，且在 `GPU-Puzzles` 的教学框架中不依赖原子指令，而是通过片上 Shared Memory 完成归约。

### 2. 两阶段 Map-Reduce 分解与内存可见性模型

将内积运算拆分为**完全无冲突的并行乘积阶段**与**单点归约写回阶段**，并以块内屏障 `cuda.syncthreads()` 隔开两个阶段：

<div class="formula-card">

<div class="box-label">核心公式：片上共享内存两阶段向量点积（Single-Block Dot Product）</div>

设线程块尺寸为 $B = \text{TPB}$，线程全局坐标 $i = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x$，局部坐标 $t = \text{threadIdx}.x \in \{0, \dots, B-1\}$：

**阶段一（Parallel Map · 并行逐元素乘积）**：每个合法线程各自写入互不相交的片上槽位：

$$s[t] \leftarrow a[i] \cdot b[i], \qquad \text{当 } 0 \le i < \text{size}$$

**块内同步屏障（Block-Wide Barrier）**：所有线程（无论是否满足 $i < \text{size}$）统一抵达 `cuda.syncthreads()`，建立全局先行关系（Happens-Before）：

$$\forall t \in \{0, \dots, \text{size}-1\},\quad \text{Write}\big(s[t]\big) \prec_{\text{hb}} \text{syncthreads}() \prec_{\text{hb}} \text{Read}\big(s[0 \dots \text{size}-1]\big)$$

**阶段二（Reduction & Single Write · 寄存器累加与唯一全局写回）**：仅由选举出的主线程 $t = 0$ 在私有寄存器 `total` 中累加片上数组，最后执行一次全局写回：

$$\text{当 } t = 0:\quad r = \sum_{k=0}^{\text{size}-1} s[k], \qquad \text{out}[0] \leftarrow r$$

</div>

这个分解同时满足三条关键性质：

1. **阶段一无写冲突**：线程 $t$ 只写 `shared[t]`，映射 $t \mapsto t$ 为恒等双射，任意两线程写入地址严格不交。
2. **屏障消除 RAW 冒险**：线程 0 在阶段二读取 `shared[1..7]` 时，硬件保证线程 `1..7` 对片上 SRAM 的写操作已全部提交并对同块所有线程可见，彻底消除写后读（Read-After-Write，RAW）冒险。
3. **阶段二无写冲突且寄存器驻留**：仅有 `local_i == 0` 的唯一线程写入 `out[0]`；累加变量 `total` 全程驻留在线程 0 的高速寄存器中，不产生中间全局内存流量。

### 3. 访存总量与算术强度（Arithmetic Intensity）推导

量化评估该核函数在现代 NVIDIA GPU 上的计算与访存瓶颈：

- **浮点运算量（FLOPs）**：阶段一执行 $N$ 次乘法，阶段二执行 $N - 1$ 次加法，总计：
  $$F(N) = 2N - 1\ \text{FLOPs}$$
- **全局显存（HBM）搬运量（FP32，每元素 4 字节）**：阶段一读取 `a` 和 `b` 各 $N$ 个元素，阶段二写出 `out[0]` 共 1 个元素，总字节数为：
  $$Q_{\text{HBM}}(N) = 4 \cdot (2N + 1)\ \text{Bytes}$$
- **算术强度（Arithmetic Intensity）**：
  $$\text{AI}(N) = \frac{F(N)}{Q_{\text{HBM}}(N)} = \frac{2N - 1}{4(2N + 1)} \xrightarrow{N \to \infty} \frac{1}{4} = 0.25\ \text{FLOP/Byte}$$

对照 Roofline 模型，现代 GPU（如 A100/H100）的 FP32 算力-带宽拐点通常在 $10\text{–}30\ \text{FLOP/Byte}$（Tensor Core FP16 更达 $150\text{–}300\ \text{FLOP/Byte}$）。向量点积的算术强度上限仅为 $0.25\ \text{FLOP/Byte}$，属于典型的**强访存受限（Memory-Bound）算子**。

这解释了为什么题目强制约束每线程最多 `2` 次 Global Read 与 `1` 次 Global Write：片上 Shared Memory 的访问延迟约 $20\text{–}30$ 时钟周期、聚合带宽超过 $10\text{ TB/s}$，而 HBM 延迟约 $300\text{–}600$ 周期。只要把中间结果留在片上，即便线程 0 串行读取 8 次共享内存，其访存代价也远低于多做哪怕 1 次冗余全局显存读写。

---

## 交互实验：边界 Guard 行为与阶段二归约演进

### 实验一：观察 `size < TPB` 时的线程边界与同步位置约束

当 `SIZE = TPB = 8` 时全部线程都进入 `if i < size:` 分支；但一旦通用化到 `SIZE < TPB`（例如 `SIZE = 5, TPB = 8`），尾部的 3 个线程会被 Guard 拦截。此时如果错误地把 `cuda.syncthreads()` 写进 `if i < size:` 内部，那 3 个被屏蔽线程将永远不会抵达屏障，导致整个 Block 死锁。

**动手提示**：先把 `有效张量长度 N` 设为 `8`、`Block 内线程数 TPB` 设为 `8`（对应本题默认启动配置，全员满载写入 `shared[0..7]`）；再把 `N` 拖小至 `5`，观察 `tid = 5, 6, 7` 变为 `GUARD` 状态——思考为什么 `cuda.syncthreads()` 必须写在 `if i < size:` 之外，以及阶段二循环为何应写成 `range(size)`（或在 `else` 分支清零 `shared[local_i] = 0.0`）。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

### 实验二：前瞻从 $O(N)$ 串行累加升级到 $O(\log_2 N)$ 并行树形归约

在 Puzzle 10 中，线程 0 用 `for k in range(size):` 串行扫描共享内存，步骤深度为 $O(N)$，在 `TPB = 8` 时仅需 7 次加法；但当单块扩展到 `TPB = 1024` 时，线程 0 将串行执行 1023 次加法，其余 1023 个线程全部闲置（利用率仅 $0.1\%$）。

下面的交互模拟器展示了 [GPU Puzzle 12：Prefix Sum](../gpu-p12-prefix-sum/) 将要引入的**共享内存并行树形归约**，对比它与 Puzzle 10 阶段二的结构差异：

**动手提示**：点击 `下一步 →` 逐步推进 `Step 0 → Step 1 → Step 2 → Step 3`，观察 8 个共享内存槽位如何以步长 `stride = 1 → 2 → 4` 两两折半折叠，仅用 $\log_2 8 = 3$ 轮同步就得到总和（而 Puzzle 10 的单线程循环需要 7 步串行依赖链）。

<div class="interactive-widget" data-widget="pz-prefix-scan"></div>

下表总结了三种片上归约方案的硬件复杂度演进：

| 归约策略 | 所在章节 / 生态 | 关键路径步数 | 同步次数 | 线程 0 共享内存读次数 | 阶段二并行度 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **单线程串行累加** | **GPU Puzzle 10（本题）** | $N - 1 = O(N)$ | $1$ | $N$ | 仅 $1/B$ 线程工作 |
| **共享内存树形归约** | [GPU Puzzle 12](../gpu-p12-prefix-sum/) | $\log_2 N = O(\log N)$ | $\log_2 N$ | $2 \log_2 N$（全块每轮减半） | 逐轮 $B/2 \to B/4 \to \dots \to 1$ |
| **Warp Shuffle + Block 归约** | CUDA C++ 生产核 / Triton `tl.sum` | $\log_2 32 + \log_2(B/32)$ | $1\text{–}2$ | Warp 内 $0$ 次（纯寄存器交换） | 极高，彻底消除 Warp 内 SMEM 与同步 |

---

## 完整参考题解与逐行剖析

建议先自行补全 `dot_test` 并检查 `problem.show()` 的数据流连线与 `Score` 表，再展开参考实现核对细节。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现（Verified Solution）

```python
def dot_test(cuda):
    def call(out, a, b, size) -> None:
        shared = cuda.shared.array(TPB, numba.float32)

        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        if i < size:
            shared[local_i] = a[i] * b[i]
        cuda.syncthreads()

        if local_i == 0:
            total = 0.0
            for k in range(size):
                total += shared[k]
            out[0] = total
    return call
```

### 逐行机制剖析

1. **`shared = cuda.shared.array(TPB, numba.float32)`**
   在当前 SM 上为整个 Block 申请一块静态大小的片上 Shared Memory（`TPB = 8` 必须是编译期常量，不能用运行时参数 `size`）。所有 8 个线程共享同一块物理 SRAM 数组。
2. **`i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x` 与 `local_i = cuda.threadIdx.x`**
   区分全局索引 `i`（用于访问全局输入向量 `a[i]`、`b[i]`）和块内局部索引 `local_i`（用于访问片上数组 `shared[local_i]`）。虽然本题只有 1 个 Block（此时 `i == local_i`），但严格区分两者是所有多块共享内存核函数的基本规范。
3. **`if i < size: shared[local_i] = a[i] * b[i]`**
   阶段一并行映射：每个合法线程发起 **2 次 Global Read**（读取 `a[i]` 与 `b[i]`），在寄存器内完成乘法后执行 **1 次 Shared Write**，存入专属槽位 `shared[local_i]`。
4. **`cuda.syncthreads()`**
   块内全体线程同步屏障。**必须放在 `if i < size:` 外部**，确保即便在 `size < TPB` 的情形下，块内所有线程都能无分歧地抵达屏障，避免硬件死锁。屏障之后，所有 `shared[0..size-1]` 的写入结果对线程 0 完全可见。
5. **`if local_i == 0:`**
   选举块内 0 号线程作为唯一归约写回线程，其余 7 个线程跳过该分支直接结束，彻底避免对 `out[0]` 的多线程写入竞态。
6. **`total = 0.0` 与 `for k in range(size): total += shared[k]`**
   在线程 0 的**私有寄存器**中完成累加，循环产生 `size = 8` 次 Shared Read、**0 次 Global Read/Write**。使用 Python 字面量 `0.0`（或 `0`）可同时兼容 `lib.py` 的符号追踪（`Scalar.__radd__` 检查 `isinstance(b, (float, int))`）与 Numba CUDA 编译。
   - *注*：在真实生产环境 Numba CUDA 中，若需避免 Python `float`（FP64）引起双精度寄存器开销，可将累加器显式声明为 `total = numba.float32(0.0)`；但在 `GPU-Puzzles` 的 `lib.py` 符号模式下，`np.float32` 不是 Python 内建 `float` 的子类，会导致 `problem.show()` 报错，因此做题时使用 `0.0` 即可。
7. **`out[0] = total`**
   线程 0 执行全核唯一一次 **Global Write**（`Global Writes = 1`），将最终内积结果 `140.0` 写入全局输出缓冲区。

### 通用化扩展：当 `SIZE > TPB`（多 Block 点积）如何设计？

本题仅启用 `blockspergrid = Coord(1, 1)`。当向量长度达到百万级（如 $N = 10^6$、$B = 256$、$G = \lceil N / B \rceil = 3907$ 个 Block）时，CUDA **不存在**跨所有 Block 的轻量级 `syncthreads()`，生产内核通常采用以下两种两级归约架构之一：

1. **分块写回 + 二次归约（Deterministic Two-Pass Reduction）**：
   - 第 1 个核函数让每个 Block 计算本块局部点积，写入 `partial[cuda.blockIdx.x] = total`（注意 `if i < size:` 配合 `else: shared[local_i] = 0.0`，规约循环遍历 `range(TPB)`）。
   - 第 2 个核函数对长度为 $G$ 的 `partial` 向量继续做归约，直至坍缩为标量 `out[0]`。优点是浮点加法结合顺序完全确定、可复现。
2. **分块片上归约 + 每块一次原子加（Single-Pass + Block Atomic）**：
   - 每个 Block 先在片上 Shared Memory 完成全部 $B$ 个元素的归约，最后仅由每个块的线程 0 执行一次 `cuda.atomic.add(out, 0, total)`。
   - 原子竞争次数从 $N$ 次骤降为 $G = N / B$ 次（例如降低 256 倍），只需单次内核启动即可完成整个点积，但浮点结果因各块完成顺序非确定而存在极小舍入差异。

</details>

---

## 常见错误、陷阱与工程排查清单

以下 6 类错误在 GPU Puzzle 10 及其扩展场景中最为常见，务必逐项规避：

| 错误类型 | 典型错误写法 | 底层后果与症状 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. 漏写 `cuda.syncthreads()`** | 写完 `shared[local_i]` 直接进入 `if local_i == 0:` 循环 | RAW 数据冒险：线程 0 读到其他线程尚未写入的未初始化片上数据；`lib.py` 直接报错 `You may be reading/writing from an un'synced array` | 在阶段一写完 `shared` 与阶段二读取 `shared` 之间必须调用 `cuda.syncthreads()` |
| **2. 把 `syncthreads()` 放进 `if i < size:` 内** | `if i < size: shared[local_i] = ...; cuda.syncthreads()` | 当 `SIZE == TPB == 8` 时会侥幸通过测试；一旦遇到 `SIZE < TPB`，越界线程跳过分支永远不进屏障，在真实 GPU 上触发 **Block 永久死锁** | `cuda.syncthreads()` 必须位于块内所有线程无条件共同到达的统一控制流路径上 |
| **3. 省略 `if local_i == 0:` 或直接写 `out[0] += a[i] * b[i]`** | 全部 8 个线程并发修改 `out[0]` | 多线程读-改-写（RMW）数据竞态：各线程同时读到旧值并互相覆盖，结果随机错误（常见只剩单个元素的平方） | 先各写互不重叠的 `shared[local_i]`，同步后仅由 `local_i == 0` 汇总并写入 `out[0]` |
| **4. 在循环里直接累加到全局内存 `out[0]`** | `for k in range(size): out[0] += shared[k]` | 每次迭代都发起 1 次全局读和 1 次全局写，导致线程 0 的 `Global Reads = 10`、`Global Writes = 8`，违反题目的访存预算并反复击穿低速 HBM | 用私有寄存器标量 `total = 0.0` 承接全部累加，循环结束后再执行唯一一次 `out[0] = total` |
| **5. 共享内存未清零却遍历 `range(TPB)`** | `if i < size: shared[local_i] = ...` 后循环 `for k in range(TPB):` | 当 `size < TPB` 时，槽位 `shared[size..TPB-1]` 保留了上一次块复用残留的随机垃圾值，污染总和（Shared Memory 硬件不自动清零） | 要么循环上界使用 `range(size)`（单块），要么在阶段一补齐 `else: shared[local_i] = 0.0` |
| **6. 用全局下标 `i` 索引 `shared` 数组** | `shared[i] = a[i] * b[i]` | 单块时因 `i == local_i` 被掩盖；扩展到多块（`blockIdx.x >= 1`）时立即触发 `shared` 越界崩溃 | 全局数组用全局坐标 `i`，片上共享数组严格使用局部坐标 `local_i` |

<div class="takeaway">

**核心工程原则**：所有“多对一”归约核函数都必须遵守三条底线——**(1) 寄存器暂存中间累加值**（绝不在循环内反复读写全局输出地址）；**(2) 屏障位于无分歧控制流**（绝不把 `syncthreads()` 藏在可能被部分线程跳过的 `if` 中）；**(3) 写回槽位唯一归属**（要么选举单线程写，要么多块场景下每块写各自 `partial[blockIdx.x]` 或每块仅执行一次原子加）。

</div>

---

## 工程自检问答

{% details 自检 1：为什么本题对 Global Reads / Writes 严格限制在 2 和 1，却允许线程 0 产生 8 次 Shared Reads？如果把循环里的 `total += shared[k]` 改成 `out[0] += shared[k]`，Score 表的四个数字分别会变成多少？ %}

1. **硬件层次差异**：
   - 全局显存（HBM）位于芯片外，单次访问延迟约 $300\text{–}600$ 周期，带宽相对稀缺，且点积本身是算术强度仅 $0.25\ \text{FLOP/Byte}$ 的 Memory-Bound 算子，每多一次全局访存都会直接拖慢整体吞吐。
   - Shared Memory 是 SM 片上 SRAM，延迟约 $20\text{–}30$ 周期，带宽比 HBM 高出一个数量级；此外本题故意将“消除线程 0 串行共享内存读取”拆到 [GPU Puzzle 12：Prefix Sum](../gpu-p12-prefix-sum/) 中通过并行树形归约专项讲解。
2. **改写为 `out[0] += shared[k]` 后的 Score 变化**：
   - 线程 0 在阶段一已有 `Global Reads = 2`（读 `a[0], b[0]`）、`Shared Writes = 1`。
   - 阶段二循环 8 次，每次 `out[0] = out[0] + shared[k]` 触发 `1` 次全局读（读 `out[0]`）、`1` 次共享读（读 `shared[k]`）和 `1` 次全局写（写 `out[0]`）。
   - 最终 `Score (Max Per Thread)` 恶化为：`Global Reads = 10`、`Global Writes = 8`、`Shared Reads = 8`、`Shared Writes = 1`，彻底破坏 `2 / 1` 的全局访存最优界。

{% enddetails %}

{% details 自检 2：假设保持 `TPB = 8`、`blockspergrid = Coord(1, 1)`，将测试向量缩短为 `SIZE = 5`（`a = b = [0, 1, 2, 3, 4]`）。若核函数把 `cuda.syncthreads()` 写在 `if i < size:` 内部会发生什么？若改写阶段二为 `for k in range(TPB):` 且未补 `else: shared[local_i] = 0.0` 又会发生什么？ %}

1. **`syncthreads()` 写在 `if i < size:` 内部**：
   - 线程 `0..4` 进入 `if` 分支并停在硬件屏障 `bar.sync` 等待全块 8 个线程到齐；线程 `5..7` 跳过 `if` 分支直接执行后续指令甚至退出核函数。
   - 屏障永远等不到剩余 3 个线程，整个 Block（以及依赖它的 GPU 队列）发生**永久死锁（Deadlock）**。
2. **未清零且遍历 `range(TPB)`**：
   - CUDA 硬件在启动新 Block 时**不会**自动把 Shared Memory 清零，`shared[5], shared[6], shared[7]` 中存放的是此前驻留在该 SM 上的其他 Block 留下的残留字节（未定义数据，可能包含极大值甚至 `NaN`）。
   - 线程 0 将这些未初始化槽位累加进 `total`，导致输出结果偏离正确值 $0^2 + 1^2 + 2^2 + 3^2 + 4^2 = 30$，甚至产生 `NaN`。因此要么把循环上界限定在有效长度 `size`，要么在阶段一显式写 `else: shared[local_i] = 0.0` 填充加法单位元 `0`。

{% enddetails %}

{% details 自检 3：如果要计算长度为 `N = 1024` 的向量点积，且 `TPB = 256`、`blockspergrid = Coord(4, 1)`，直接复用 Puzzle 10 的核函数会出现什么 Bug？请给出修复后的单趟（Single-Pass）与双趟（Two-Pass）设计思路。 %}

直接复用会产生**两个致命 Bug**：

1. **阶段二索引错乱与越界**：`for k in range(size):` 会试图读取 `shared[0..1023]`，远超长度为 `TPB = 256` 的共享内存容量，立即越界崩溃。
2. **跨 Block 写竞态**：4 个 Block 各自都有一个 `local_i == 0` 的线程，它们会同时覆盖 `out[0]`，最终只保留最后一个写回的 Block 的局部和（丢失 75% 的数据）。

修复方案（阶段一均改为 `shared[local_i] = a[i] * b[i] if i < size else 0.0`，阶段二循环改为 `range(TPB)`）：

- **双趟确定性归约（Two-Pass）**：分配中间缓冲区 `partial = np.zeros(4)`，第 1 趟由每个块的 `local_i == 0` 写入 `partial[cuda.blockIdx.x] = total`；第 2 趟启动 1 个 Block 对 `partial` 长度为 4 的数组做归约并写入 `out[0]`。无原子操作、数值结果确定。
- **单趟分块原子加（Single-Pass + Atomic）**：在块内归约得到局部和 `total` 后，每个块的 `local_i == 0` 调用一次 `cuda.atomic.add(out, 0, total)`。全网格仅需 4 次原子加（相比朴素每线程原子加减少 256 倍竞争）。

{% enddetails %}

{% details 自检 4：对比 CUDA（GPU Puzzle 10）与 Triton 块级编程（如 Triton Puzzle 7：Long Sum），在实现向量点积时两者的编程抽象有何本质区别？ %}

在 CUDA（Numba）中，开发者必须显式管理单线程粒度的全部状态：手动申请固定长度的 `cuda.shared.array`、编写 `if i < size:` 守卫、手动插入 `cuda.syncthreads()` 防止 RAW 冒险、再手动通过 `if local_i == 0:` 选举线程并循环累加。

在 Triton 中，计算以整个 Block 向量（Tile）为第一公民，等价代码只需：

```python
offsets = tl.arange(0, BLOCK_SIZE)
mask = offsets < size
a_tile = tl.load(a_ptr + offsets, mask=mask, other=0.0)
b_tile = tl.load(b_ptr + offsets, mask=mask, other=0.0)
total = tl.sum(a_tile * b_tile, axis=0)
tl.store(out_ptr, total)
```

Triton 编译器会自动把 `tl.sum(...)` 降级为 Warp 内寄存器 Shuffle（`shfl.sync.bfly`）与块内 Shared Memory 树形归约，并自动插入最优位置的 `bar.sync`，同时把 `mask` 对应的越界元素按 `other=0.0` 安全填充为加法单位元，将原本极易出错的同步与越界逻辑封装在编译器后端。

{% enddetails %}

---

## 知识衔接

- **上一步回顾**：[GPU Puzzle 8：Shared Memory（片上共享内存与同步）](../gpu-p08-shared/)（`cuda.shared.array` 与 `cuda.syncthreads()` 基础）与 [GPU Puzzle 9：Pooling（共享内存滑动窗口池化）](../gpu-p09-pooling/)（片上数据复用）。
- **下一步推进**：[GPU Puzzle 11：1D Convolution（光晕边界与一维卷积）](../gpu-p11-conv1d/)（跨块 Halo 边界协作加载）、[GPU Puzzle 12：Prefix Sum（并行树形规约与扫描）](../gpu-p12-prefix-sum/)（把本题线程 0 的 $O(N)$ 串行共享读升级为 $O(\log_2 N)$ 并行树形归约），以及 [GPU Puzzle 14：Matrix Multiply（2D 分块矩阵乘法）](../gpu-p14-matmul/)（将向量点积推广到二维分块滑窗 GEMM）。
- **Triton 块级对照**：[Triton Puzzle 7：Long Sum（超长维度循环分块规约）](../triton-p07-long-sum/)——体验块级 `tl.sum` 与循环累加如何免去手写共享内存与同步屏障。
