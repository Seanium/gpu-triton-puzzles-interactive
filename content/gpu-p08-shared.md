---
title: GPU Puzzle 8：Shared Memory（片上共享内存与同步）
---

在 [GPU Puzzle 1](../gpu-p01-map/) 至 [GPU Puzzle 7](../gpu-p07-blocks-2d/) 中，每个线程都是完全孤立的标量执行单元：直接从片外全局显存（Global Memory / HBM）读取元素，在寄存器中计算后立即写回全局显存。这种模式面对逐元素算子尚可胜任，但一旦遇到滑窗池化、卷积、向量归约或矩阵乘法，反复从高延迟片外显存重复读取同一批数据会立刻把算子锁死在内存带宽墙上。

**GPU Puzzle 8（Shared）** 是整套 CUDA 题库的分水岭：它首次引入位于流多处理器（SM）片上的可编程高速缓存 `cuda.shared.array` 与块内同步屏障 `cuda.syncthreads()`。正如原题所注明，逐元素加 10 本身并不需要共享内存来提速，本题刻意剥离复杂算法逻辑，让你在一个最小可验证的范例上彻底掌握**编译期静态声明**、**全局/局部双坐标系**与**写后同步协议**，为 [GPU Puzzle 9：Pooling](../gpu-p09-pooling/) 至 [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) 的片上数据复用奠定基础。

---

## 题目规格、张量形状与原版数据流图

### 题目要求与原版警示

> **Puzzle 8 - Shared**
>
> Implement a kernel that adds 10 to each position of `a` and stores it in `out`. You have fewer threads per block than the size of `a`.
>
> **Warning**: Each block can only have a *constant* amount of shared memory that threads in that block can read and write to. This needs to be a literal python constant not a variable. After writing to shared memory you need to call `cuda.syncthreads` to ensure that threads do not cross.
>
> *(This example does not really need shared memory or syncthreads, but it is a demo.)*
>
> （实现将向量 `a` 每个位置加 10 并存入 `out` 的核函数；每个 Block 的线程数小于 `a` 的长度。每个 Block 只能申请**编译期常量大小**的共享内存，必须是 Python 常量而非运行时变量；写入共享内存后必须调用 `cuda.syncthreads()` 防止线程执行错位。本例作为机制演示，本身不依赖共享内存提速。）

### 张量规格与启动配置

| 参数 / 对象 | 数值或表达式 | 维度 / 硬件含义 |
| :--- | :--- | :--- |
| 向量长度 `SIZE` | `8` | 通过标量参数 `size` 传入核函数 |
| 每块线程数常量 `TPB` | `4` | 编译期常量，同时决定块内线程数与共享数组长度 |
| 输入张量 `a` | `np.ones(8)` | 形状 `(8,)`，全 `1.0`，驻留于 Global Memory |
| 输出张量 `out` | `np.zeros(8)` | 形状 `(8,)`，期望输出全为 `11.0`，驻留于 Global Memory |
| 参考规范 `spec` | `map_spec(a) = a + 10` | 逐元素加常数 10 |
| 块内共享数组 `shared` | `cuda.shared.array(TPB, numba.float32)` | 每 Block 独立持有 `4 × 4 B = 16 B` 片上 SRAM |
| 块内线程布局 `threadsperblock` | `Coord(4, 1)` | `blockDim.x = 4`，`threadIdx.x ∈ {0, 1, 2, 3}` |
| 网格块布局 `blockspergrid` | `Coord(2, 1)` | `gridDim.x = 2`，`blockIdx.x ∈ {0, 1}` |
| 总线程槽位 vs 有效元素 | $2 \times 4 = 8 = \text{SIZE}$ | 恰好整除，8 个线程全部活跃，无越界尾线程 |
| 目标访存得分（Max Per Thread） | `Global Reads = 1`，`Global Writes = 1` | `Shared Reads = 1`，`Shared Writes = 1` |

![GPU Puzzle 8 原版 Chalk 数据流图（Shared）：顶部为单个 Block 内的 4 个彩色线程图标（Coord(4, 1)），下方并排展示 Block 0 0 与 Block 1 0；每个 Block 左侧共享全局向量 a（长度 8）、中间持有各自独立的片上共享内存快照 S0'（长度 4）、右侧连接全局输出向量 out（长度 8）。起步代码已完成左半段从 a[i] 写入 S0'[local_i] 并同步的数据流连线，右半段从 S0'[local_i] 写回 out[i] 待补全](/assets/images/gpu/gpu_puzzle_8_shared_c39_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：如何读懂带共享内存层的三列 Chalk 数据流图</div>

与前 7 题的「`a` → `out`」两列结构不同，Puzzle 8 首次出现三列数据流，包含三个关键细节：

1. **中间列长度收缩为 `TPB = 4`**：左右两列的全局数组 `a` 和 `out` 都有 8 个格子，而中间的共享内存数组 `S0'` 只有 4 个格子，且 `Block 0 0` 与 `Block 1 0` 各自拥有一份互不干涉的 `S0'`。
2. **为什么标注为 `S0'`（带撇号）而非 `S0`**：`lib.py` 将每次 `cuda.syncthreads()` 建模为一次**时间片版本切换**。初始声明为 `S0`；当起步代码写入 `shared[local_i] = a[i]` 并调用一次 `cuda.syncthreads()` 后，框架把本轮写入冻结并生成已同步视图 `S0'` 供后续读取。
3. **左半段已连线、右半段留白**：因为起步代码已经写好了全局到共享内存的搬运，你可以直接看到 `Block 0 0` 将 `a[0..3]` 映射到 `S0'[0..3]`，`Block 1 0` 将 `a[4..7]` 映射到自己的 `S0'[0..3]`。你需要补全的正是右半段：从 `S0'[local_i]` 读出数值加 10，写回到对应全局位置 `out[i]`。

</div>

---

## 原版起始代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cell 14 的 `map_spec` 与 Cells 39–40）的完整代码，未作任何删节：

```python
def map_spec(a):
    return a + 10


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
problem.show()
```

完成填充后执行数值验证：

```python
problem.check()
```

对比运行 `problem.show()` 时 `lib.py` 输出的 `Score (Max Per Thread)` 变化：

| 代码阶段 | Global Reads | Global Writes | Shared Reads | Shared Writes | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **原版起步代码** | `1` | `0` | `0` | `1` | 仅完成 `shared[local_i] = a[i]` 与一次同步 |
| **正确完整题解** | `1` | `1` | `1` | `1` | 从 `shared[local_i]` 读出加 10 并写回 `out[i]` |
| **绕过共享内存的错误写法** | `2` | `1` | `0` | `1` | 直接写 `out[i] = a[i] + 10`，多出 1 次冗余全局读 |

---

## 硬件存储层次、双坐标系与同步原理解剖

### 1. GPU 存储层次与 Shared Memory 的物理定位

在 NVIDIA GPU 微架构中，每颗流多处理器（SM）内部集成了一块低延迟、高带宽的片上静态随机存取存储器（SRAM），硬件上由 L1 数据缓存与 **Shared Memory（SMEM）** 统一划分管理。下表将 Shared Memory 置于完整的 GPU 四级存储层次中进行定量对照：

| 存储层级 | 物理位置 | 可见作用域 | 生命周期 | 典型访问延迟 | 聚合带宽量级 | 典型容量规模 | Numba CUDA 声明方式 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Register File** | SM 片上 | 单个 Thread 私有 | Thread 执行期 | $\sim 1\text{ cycle}$ | $> 100\text{ TB/s}$ | 64K × 32-bit / SM | 局部标量变量（如 `i`, `acc`） |
| **Shared Memory** | SM 片上 SRAM | **同一 Block 内所有 Thread 共享** | **Block 执行期** | $\sim 20\text{--}30\text{ cycles}$ | $\sim 15\text{--}30\text{ TB/s}$ | $48\text{--}228\text{ KiB}$ / SM | `cuda.shared.array(shape, dtype)` |
| **L2 Cache** | GPU 芯片级 | 全部 SM / Block 共享 | 硬件自动替换 | $\sim 200\text{ cycles}$ | $\sim 5\text{--}12\text{ TB/s}$ | $40\text{--}50\text{ MiB}$ / GPU | 硬件透明缓存（不可直接寻址） |
| **Global Memory** | 片外 HBM / GDDR | 全部 SM + Host 可见 | 显存分配期 | $\sim 400\text{--}800\text{ cycles}$ | $\sim 1\text{--}3.35\text{ TB/s}$ | $16\text{--}80\text{ GiB}$ / GPU | 核函数输入输出张量（`a`, `out`） |

对比数据直接揭示了 Shared Memory 的两个本质特征：

1. **延迟差一个数量级，带宽高一个数量级**：访问片上 Shared Memory 比访问片外 HBM 快约 $15\text{--}30\times$，且不消耗片外显存总线带宽。
2. **显式可控、块内共享、块间严格隔离**：与硬件自动管理的 L1/L2 缓存不同，Shared Memory 完全由程序员显式管理驻留数据与生命周期；同一 Block 内的线程可通过它零拷贝交换中间结果，但不同 Block 之间**绝对无法**直接访问彼此的 Shared Memory。

### 2. 编译期常量约束、内存占用与 SM 并发度推导

为什么 `cuda.shared.array(TPB, numba.float32)` 强制要求 `TPB` 是编译期字面常量，而不能写成运行时参数 `cuda.shared.array(size, numba.float32)`？

在底层 PTX 汇编与 CUDA 驱动调度中，静态共享内存会在核函数编译期直接生成固定字节长度的 `.shared` 段符号（例如 `.shared .align 4 .b8 shared[16];`）。GPU 的块调度器（GigaThread Engine）在将一个 Thread Block 分派到某颗 SM 之前，必须**预先知道该 Block 的确切 Shared Memory 需求**，以判定该 SM 的剩余片上 SRAM 是否足以容纳它。

<div class="formula-card">

<div class="box-label">核心公式：静态 Shared Memory 字节占用与 SM 驻留块数上限</div>

设单个 Block 声明长度为 $L$、元素字节宽度为 $W_{\text{dtype}}$ 的静态共享数组，则单块共享内存占用为：

$$S_{\text{block}} = L \cdot W_{\text{dtype}}$$

设单颗 SM 可分配给 Shared Memory 的最大容量为 $S_{\text{SMEM, max}}$，则仅受共享内存约束时，单颗 SM 上可并发驻留的最大 Block 数为：

$$N_{\text{blocks}}^{\text{SMEM}} = \left\lfloor \frac{S_{\text{SMEM, max}}}{S_{\text{block}}} \right\rfloor$$

- **本题参数**（$L = \text{TPB} = 4$，`numba.float32` 占 $4\text{ B}$）：
  $$S_{\text{block}} = 4 \times 4\text{ B} = 16\text{ B}$$
- **真实 2D 分块场景对比**（如 $32 \times 32$ 的 FP32 双缓冲矩阵分块 `a_shared` + `b_shared`）：
  $$S_{\text{block}} = 2 \times (32 \times 32) \times 4\text{ B} = 8192\text{ B} = 8\text{ KiB}$$
  在配置 $64\text{ KiB}$ Shared Memory 的 SM 上，最多并发驻留 $\lfloor 64 / 8 \rfloor = 8$ 个 Block；若盲目将分块扩大到 $64 \times 64$，单块占用飙升至 $32\text{ KiB}$，SM 并发块数骤降至 $2$，可能反而降低延迟隐藏能力。

</div>

**硬件 Bank 布局补充（零 Bank Conflict 验证）**：物理上，SM 内的 Shared Memory 被等分为 **32 个独立的存储体**（Memory Banks），相邻的 32-bit（4 字节）字循环映射到连续 Bank 中：

$$\text{Bank}(k) = \left\lfloor \frac{\text{byte\_offset}(k)}{4} \right\rfloor \bmod 32$$

在本题中，`shared` 的数据类型为 4 字节的 `float32`，线程 `local_i` 访问 `shared[local_i]` 时的字节偏移为 $4 \cdot \text{local\_i}$，因此：

$$\text{Bank}(\text{local\_i}) = \text{local\_i} \bmod 32$$

同一 Warp 内相邻线程恰好落在互不重叠的 Bank 上，单时钟周期内可并行完成全部读写，达到 **0-way Bank Conflict** 的最优吞吐。

### 3. 全局坐标 `i` 与块内局部坐标 `local_i` 的双射隔离

本题核函数同时维护两个索引变量：

$$i = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x, \qquad \text{local\_i} = \text{threadIdx}.x$$

由整数带余除法可知，二者满足恒等关系：

$$\text{blockIdx}.x = \left\lfloor \frac{i}{\text{TPB}} \right\rfloor, \qquad \text{local\_i} = i \bmod \text{TPB} \in \{0, 1, \dots, \text{TPB} - 1\}$$

它们分别作用于两个物理地址空间：**全局坐标 `i`** 索引跨块共享的 HBM 张量 `a[i]` 与 `out[i]`；**局部坐标 `local_i`** 索引仅在当前 Block 内部有效的片上数组 `shared[local_i]`。下表完整展开本题全部 8 个线程的双坐标映射：

| Block 编号 `blockIdx.x` | 块内坐标 `local_i` | 全局坐标 `i` | 物理加载路径（Global → SMEM） | 物理写回路径（SMEM → Global） |
| :---: | :---: | :---: | :--- | :--- |
| **`Block 0 0` (`0`)** | `0` | `0` | `a[0]` → `SMEM_B0[0]` | `SMEM_B0[0] + 10` → `out[0]` |
| **`Block 0 0` (`0`)** | `1` | `1` | `a[1]` → `SMEM_B0[1]` | `SMEM_B0[1] + 10` → `out[1]` |
| **`Block 0 0` (`0`)** | `2` | `2` | `a[2]` → `SMEM_B0[2]` | `SMEM_B0[2] + 10` → `out[2]` |
| **`Block 0 0` (`0`)** | `3` | `3` | `a[3]` → `SMEM_B0[3]` | `SMEM_B0[3] + 10` → `out[3]` |
| **`Block 1 0` (`1`)** | `0` | `4` | `a[4]` → `SMEM_B1[0]` | `SMEM_B1[0] + 10` → `out[4]` |
| **`Block 1 0` (`1`)** | `1` | `5` | `a[5]` → `SMEM_B1[1]` | `SMEM_B1[1] + 10` → `out[5]` |
| **`Block 1 0` (`1`)** | `2` | `6` | `a[6]` → `SMEM_B1[2]` | `SMEM_B1[2] + 10` → `out[6]` |
| **`Block 1 0` (`1`)** | `3` | `7` | `a[7]` → `SMEM_B1[3]` | `SMEM_B1[3] + 10` → `out[7]` |

可以看到，`Block 0 0` 的 `shared[0]` 与 `Block 1 0` 的 `shared[0]` 虽然在代码里同名、下标同为 `0`，但在硬件上指向两块完全独立的片上 SRAM 地址（`SMEM_B0` 与 `SMEM_B1`），彼此不存在任何覆盖或竞争。

### 4. `cuda.syncthreads()` 的双层硬件语义与 `lib.py` 版本快照机制

当一个 Block 包含超过 32 个线程时，硬件会将其拆分为多个独立调度的 Warp。SM 的 Warp Scheduler 会依据访存停顿情况动态交错执行不同 Warp——**Warp 0 可能已经执行到第 10 行，而 Warp 1 还没完成第 5 行的 `shared` 写入**。

调用 `cuda.syncthreads()` 会编译为 PTX 指令 `bar.sync 0`，在硬件上同时强制执行两层保证：

1. **执行屏障（Execution Barrier）**：任何到达屏障的线程都必须暂停发射后续指令，直到**同一个 Block 内的所有线程**全部抵达该屏障点，才一起放行。
2. **块内内存栅栏**（Block-scope Memory Fence）：确保所有线程在屏障之前对 Shared Memory（以及 Global Memory）发起的写操作，在屏障之后对同块内其他线程**完全可见**，从而消除**写后读**（RAW）与**读后写**（WAR）数据冒险。

<div class="intuition-box">

<div class="box-label">关键警告：原版起步代码中 syncthreads() 放在 if 内部的隐蔽前提</div>

仔细观察上游起步代码（Cell 39）的第 398–400 行：

```python
if i < size:
    shared[local_i] = a[i]
    cuda.syncthreads()
```

在 CUDA 规范中，`__syncthreads()` / `cuda.syncthreads()` 必须被**同一 Block 内的所有线程一致到达**。若同一个 Block 内一部分线程满足 `i < size` 进入分支并停在 `cuda.syncthreads()`，而另一部分尾线程因 `i >= size` 跳过分支直接离开，则进入分支的线程将无限等待永远不会抵达屏障的同块兄弟线程——在真实 GPU 上触发**未定义行为或永久死锁（Deadlock）**。

本题起步代码之所以能通过测试，**纯粹是因为 `SIZE = 8` 恰好被 `TPB = 4` 整除**（`Block 0 0` 与 `Block 1 0` 内均无任何线程跳过 `if`）。一旦推广到任意张量长度（例如 `SIZE = 6`、`TPB = 4`），必须将 `cuda.syncthreads()` **提至 `if i < size:` 外部**。从 [GPU Puzzle 9](../gpu-p09-pooling/) 起，请始终把「屏障不进非全块一致分支」作为铁律。

</div>

**`lib.py` 符号追踪器如何检查同步**：在纯 CPU 绘图模式 `problem.show()` 中，`lib.py` 用 `RefList` 记录每个共享数组的时间片序列：

- 声明 `cuda.shared.array(TPB, ...)` 创建初始表 `S0`，此时 `c.rounds() == 1`。
- 写入 `shared[local_i] = a[i]` 将数据依赖记录到当前表 `S0.incoming`。
- 调用 `cuda.syncthreads()` 将 `S0.incoming` 暂存并追加新表 `S0'`（`c.rounds()` 增至 `2`）；绘图函数 `draw_base` 仅渲染下标 `1 .. c.rounds() - 1` 的已同步表（即 `S0'`、`S0''`……），初始未同步的 `S0` 不会被绘制。
- 因此，如果写入共享内存后漏调 `cuda.syncthreads()`，后续读取引用到的来源表仍是未渲染的 `S0`，`myconnect` 会直接报错：
  ```text
  AssertionError: ('S0', 0): You may be reading/writing from an un'synced array
  ```

---

## 交互实验：尾块分歧检查与片上复用收益量化

### 实验 A：验证何时在 `if i < size:` 内调用 `syncthreads()` 会触发死锁

先通过单块 Guard 检查器直观检验**全块一致**（Uniform）与**尾块分歧**（Divergent）两种运行状态。

**动手提示**：
1. 先将 `Block 内线程数 TPB` 设为 `4`，将 `有效张量长度 N` 设为 `4`（对应本题 `SIZE = 8` 时最后一个块 `Block 1 0` 剩余的 4 个有效元素），确认 `被 Guard 屏蔽线程 = 0`——此时全块 4 个线程全部进入 `if`，屏障无分歧。
2. 再保持 `TPB = 4`，将 `有效张量长度 N` 调低至 `2`（对应总长度 `SIZE = 6` 时 `Block 1 0` 仅剩 2 个有效元素），观察 `tid = 2, 3` 变为 `GUARD` 状态——此时如果 `cuda.syncthreads()` 留在 `if i < size:` 内，`tid = 0, 1` 将因等待 `tid = 2, 3` 而死锁；必须把 `cuda.syncthreads()` 移到 `if` 外面，让全部 4 个线程统一同步。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

### 实验 B：为什么 Puzzle 8 不提速，但 Shared Memory 是后续提速的唯一钥匙？

记单次片外全局读延迟/访存代价为 $C_{\text{HBM}}$，单次片上共享写、同步屏障、共享读代价分别为 $C_{\text{SMEM,w}}$、$C_{\text{sync}}$、$C_{\text{SMEM,r}}$。设某算子把数据加载到 Shared Memory 后，**每个元素被同块线程平均复用读取 $R$ 次**（Reuse Factor）：

- **直接读 HBM 的总代价**：$T_{\text{direct}} = R \cdot C_{\text{HBM}}$
- **经 Shared Memory 中转的总代价**：$T_{\text{shared}} = 1 \cdot C_{\text{HBM}} + C_{\text{SMEM,w}} + C_{\text{sync}} + R \cdot C_{\text{SMEM,r}}$

两式相减得到引入共享内存的净收益判据：

$$\Delta T = T_{\text{direct}} - T_{\text{shared}} = (R - 1)\, C_{\text{HBM}} - R \cdot C_{\text{SMEM,r}} - C_{\text{SMEM,w}} - C_{\text{sync}}$$

- **在 Puzzle 8 中，$R = 1$**：$(R - 1) C_{\text{HBM}} = 0$，净收益严格为负（$\Delta T < 0$），仅多付出片上读写与同步开销。因此原题特别说明这是一道机制演示题。
- **在后续核心算子中，$R > 1$**：[GPU Puzzle 9：Pooling](../gpu-p09-pooling/) 中每个元素被 3 个相邻窗口复用（$R \approx 3$）；[GPU Puzzle 11：1D Conv](../gpu-p11-conv1d/) 中卷积核宽度为 $K$ 时 $R \approx K$；到了 [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/)，$T \times T$ 分块使每个输入元素被复用 $R = T$ 次，由于 $C_{\text{HBM}} \gg C_{\text{SMEM,r}}$，HBM 流量直接缩减 $T$ 倍。

使用下方分块矩阵乘计算器，提前观察 Shared Memory 分块尺寸 `TILE (TPB)` 对片上 SRAM 占用与 HBM 带宽压缩的真实权衡：

**动手提示**：保持 `矩阵尺寸 N = 1024`，将 `分块尺寸 TILE (TPB)` 从 `4` 依次拖动到 `16`、`32`、`64`，观察：
1. `每块 SMEM 占用 (FP32)` 按 $2 T^2 \times 4\text{ B}$ 平方级增长（`4×4` 仅 `0.1 KiB`，`32×32` 为 `8.0 KiB`，`64×64` 升至 `32.0 KiB`）；
2. `分块 HBM 读取量` 同步缩减 $T\times$（从 `2.15 GB` 骤降至 `0.13 GB`），`分块算术强度` 从 `1.0 FLOP/B` 线性跃升至 `16.0 FLOP/B`。

<div class="interactive-widget" data-widget="pz-tiled-matmul"></div>

<div class="takeaway">

**跨轨道对照（CUDA vs Triton）**：在 CUDA 轨道（GPU P8–P14）中，你需要亲自声明 `cuda.shared.array`、区分 `i` 与 `local_i`、并在写后读之间显式摆放 `cuda.syncthreads()`。进入 Triton 轨道（如 [Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/) 与 [Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/)）后，你不再手动调用共享内存与同步屏障——只需用 `tl.load` 载入块级张量，Triton 编译器会自动完成 Shared Memory 分配、多级流水线预取、Bank Conflict 规避与 `bar.sync` 插入。理解本节的底层硬件机制，正是读懂 Triton 编译器优化决策的前提。

</div>

---

## 完整参考题解与逐行剖析

建议先在起步代码的 `# FILL ME IN` 处独立补全约 2 行代码并运行 `problem.show()` 检查连线与得分，再展开下方参考实现核对细节。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现 A：严格沿用起步代码结构（Verified Solution）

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

### 参考实现 B：兼容任意 `size`（不可被 `TPB` 整除亦无死锁）的工程规范写法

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

> 两种写法在 `SIZE = 8, TPB = 4` 下生成的 Chalk 图、`Score (Max Per Thread)` 与数值输出完全一致；当测试向量长度改为非 `TPB` 倍数（例如 `SIZE = 6` 或 `SIZE = 7`）时，**参考实现 B 依然在真实 GPU 上完全安全，而参考实现 A 会导致尾块死锁**。

### 逐行机制剖析

1. **`shared = cuda.shared.array(TPB, numba.float32)`**
   为每个 Thread Block 在所属 SM 上静态分配一块含 `TPB = 4` 个 `float32`（共 16 字节）的片上共享数组。`TPB` 是模块级整型常量，满足 Numba CUDA 编译期静态大小约束。
2. **`i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`** 与 **`local_i = cuda.threadIdx.x`**
   计算双坐标：`i ∈ {0..7}` 定位全局显存中的元素；`local_i ∈ {0..3}` 定位当前 Block 私有共享数组中的槽位。
3. **`if i < size: shared[local_i] = a[i]`**
   将全局显存分片协作载入片上 Shared Memory。对每个活跃线程而言，贡献 **1 次 Global Read**（读 `a[i]`）与 **1 次 Shared Write**（写 `shared[local_i]`）。`i < size` 保证不越界读取 `a`。
4. **`cuda.syncthreads()`**
   插入块内同步屏障与内存栅栏。保证本 Block 内所有线程对 `shared[0..3]` 的写入全部完成并对全块可见；在 `lib.py` 中触发版本切换 `S0 → S0'`。
5. **`if i < size: out[i] = shared[local_i] + 10`**
   再次校验全局越界条件 `i < size` 后，从已同步的片上缓存 `shared[local_i]` 读出数据（而非重新访问慢速的 `a[i]`），在寄存器内加 10，写回全局输出 `out[i]`。此行贡献 **1 次 Shared Read** 与 **1 次 Global Write**。在 `lib.py` 中，`shared[local_i]` 返回 `Scalar(("S0'", local_i))`，从而在 Chalk 图中精准绘制出右半段从 `S0'[local_i]` 到 `out[i]` 的彩色连线。

### 最终访存计分表（`problem.show()` 输出）

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| `1` | `1` | `1` | `1` |

</details>

---

## 常见错误、陷阱与工程排查清单

围绕 `cuda.shared.array` 与 `cuda.syncthreads()`，以下 6 类错误在初学者与工程实战中最为典型：

| 错误类型 | 典型错误代码 | 底层后果与报错症状 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. 用全局下标索引共享数组** | `shared[i] = a[i]` 或 `out[i] = shared[i] + 10` | `Block 0 0` 中 `i ∈ {0..3}` 侥幸正常，但 `Block 1 0` 中 `i ∈ {4..7}` 超出长度为 `TPB = 4` 的共享数组边界；`lib.py` 抛出 `IndexError: index 4 is out of bounds for axis 0 with size 4`，真实 GPU 上踩踏相邻共享内存或触发非法地址异常 | 共享数组一律使用块内坐标 `local_i`（范围 `0 .. TPB-1`）；全局数组 `a` / `out` 一律使用全局坐标 `i` |
| **2. 漏写 `cuda.syncthreads()`** | 写入 `shared[local_i] = a[i]` 后直接读 `shared[...]` | 在 `lib.py` 中因 `c.rounds()` 仍为 `1` 直接抛出 `AssertionError: ('S0', 0): You may be reading/writing from an un'synced array`；在真实 GPU 上，跨 Warp 读取会引发写后读（RAW）竞态，读到未初始化垃圾值 | 任何跨线程依赖的共享内存写入与读取之间必须插入 `cuda.syncthreads()` |
| **3. 条件分支内的 `syncthreads()` 死锁** | `if i < size: ...; cuda.syncthreads()` 且 `size % TPB != 0` | 尾块中部分线程满足条件进入屏障等待，越界线程跳过分支不进入屏障，真实 GPU 硬件发生块级**永久死锁（Deadlock）** | 将 `cuda.syncthreads()` 移至 `if i < size:` 外部，保证同 Block 所有线程统一经过同一屏障 |
| **4. 共享数组长度传入运行时变量** | `cuda.shared.array(size, numba.float32)` | 编译期无法确定每个 Block 所需静态 SRAM 字节数，Numba CUDA 抛出 `TypingError` / 要求形状为编译期常量（Literal） | 使用编译期常量 `TPB`（或固定大小的常量元组，如 `(TPB, TPB)`） |
| **5. 绕过共享内存重复读全局输入** | 已写入 `shared`，但后半段仍写 `out[i] = a[i] + 10` | 数值测试 `problem.check()` 会通过，但 `problem.show()` 显示 `Global Reads = 2, Shared Reads = 0`，右半段连线绕过 `S0'` 直连 `a` 和 `out`，完全失去缓存复用意义 | 后续计算必须从 `shared[local_i]` 读取，确保 `Global Reads = 1, Shared Reads = 1` |
| **6. 写回全局输出时漏掉第二道 Guard** | 同步后直接无保护写 `out[i] = shared[local_i] + 10` | 在 `SIZE = 8, TPB = 4` 下恰好不越界；一旦 `SIZE < gridDim.x * TPB`，尾块越界线程不仅会越界写爆 `out[i]`，还会把未初始化的 `shared[local_i]` 脏数据写入显存 | 同步之后读写全局数组 `out[i]` 前必须再次检查 `if i < size:` |

---

## 工程自检问答

{% details 自检 1：如果把测试向量长度 SIZE 从 8 改成 6（保持 TPB = 4、blockspergrid = Coord(2, 1)），不修改原版起步代码中的 cuda.syncthreads() 位置会发生什么？该如何修改？ %}

1. **原版起步代码的问题**：
   当 `SIZE = 6, TPB = 4` 时，`Block 1 0` 覆盖全局下标 `i ∈ {4, 5, 6, 7}`。其中 `local_i = 0, 1`（`i = 4, 5`）满足 `i < 6` 进入 `if` 分支并停在 `cuda.syncthreads()`；而 `local_i = 2, 3`（`i = 6, 7`）不满足 `i < 6`，直接跳过 `if` 分支并退出核函数。结果 `Block 1 0` 内只有一半线程到达屏障，在真实 NVIDIA GPU 上引发**未定义行为 / 块级死锁**。
2. **正确修复**：
   将 `cuda.syncthreads()` 提到 `if i < size:` 之外，使全块 4 个线程无论是否越界都统一抵达屏障；然后在屏障之后再用 `if i < size:` 保护对 `out[i]` 的写回：
   ```python
   if i < size:
       shared[local_i] = a[i]
   cuda.syncthreads()

   if i < size:
       out[i] = shared[local_i] + 10
   ```
   注：在后续归约类题目（如 [GPU Puzzle 10](../gpu-p10-dot-product/) 与 [GPU Puzzle 12](../gpu-p12-prefix-sum/)）中，对于 `i >= size` 的越界槽位，还需显式填入加法幺元 `else: shared[local_i] = 0`，避免未初始化共享内存污染归约结果。

{% enddetails %}

{% details 自检 2：在 out[i] = shared[local_i] + 10 这行代码中，为什么等号左边必须用 i、右边必须用 local_i？如果两边都写 local_i 或都写 i 会各自导致什么后果？ %}

- **正确语义**：`shared` 的作用域是单个 Block（长度 `TPB = 4`，合法下标 `0..3`），必须用块内局部坐标 `local_i`；`out` 的作用域是整个 Grid（长度 `SIZE = 8`，合法下标 `0..7`），必须用全局坐标 `i`。
- **两边都写 `local_i`（`out[local_i] = shared[local_i] + 10`）**：
  `Block 0 0` 与 `Block 1 0` 都会向 `out[0..3]` 写入，导致两点严重错误：（1）`out[0..3]` 上出现跨 Block 写后写（WAW）数据竞态，最终数值不确定；（2）`out[4..7]` 永远保持初始值 `0`，测试失败。
- **两边都写 `i`（`out[i] = shared[i] + 10`）**：
  `Block 1 0` 的四个线程算出 `i = 4, 5, 6, 7`，全部超过 `shared` 的最大合法下标 `3`，立刻发生共享内存越界错误。

{% enddetails %}

{% details 自检 3：假设某颗 GPU SM 的静态 Shared Memory 上限为 48 KiB，且最多支持 2048 个并发驻留线程。如果一个核函数配置 TPB = 256，每个 Block 声明 cuda.shared.array((256, 16), numba.float32)，单颗 SM 最多能并发驻留几个 Block？此时的理论线程占用率（Occupancy）是多少？ %}

1. **计算单个 Block 的 Shared Memory 占用**：
   $$S_{\text{block}} = 256 \times 16 \times 4\text{ B} = 16384\text{ B} = 16\text{ KiB}$$
2. **受 Shared Memory 限制的最大驻留 Block 数**：
   $$N_{\text{blocks}}^{\text{SMEM}} = \left\lfloor \frac{48\text{ KiB}}{16\text{ KiB}} \right\rfloor = 3\text{ blocks / SM}$$
3. **受最大线程数限制的驻留 Block 数**：
   $$N_{\text{blocks}}^{\text{threads}} = \left\lfloor \frac{2048}{256} \right\rfloor = 8\text{ blocks / SM}$$
4. **综合上限与理论占用率**：
   实际并发块数取两者最小值：$\min(3, 8) = 3\text{ blocks / SM}$，对应驻留线程数为 $3 \times 256 = 768$ 个，因此理论线程占用率为：
   $$\text{Occupancy} = \frac{768}{2048} = 37.5\%$$
   这说明 Shared Memory 并非越大越好——盲目申请过大的静态共享数组会挤压 SM 上的并发 Block 数量，成为占用率瓶颈。

{% enddetails %}

{% details 自检 4：能否通过 cuda.syncthreads() 让 Block 1 0 读取 Block 0 0 写入 shared 的数据？跨 Block 边界的数据依赖应如何解决？ %}

**不能**，原因有两点：

1. **物理存储隔离**：`Block 0 0` 和 `Block 1 0` 可能被调度到两颗完全不同的 SM 上执行，即使恰好落在同一颗 SM 上，硬件也为每个 Block 划定了互不可见的独立 Shared Memory 地址段。
2. **同步作用域限制**：`cuda.syncthreads()` 仅对单个 Block 内的线程生效。CUDA 编程模型刻意不保证不同 Block 之间的调度先后顺序（如果 `Block 1 0` 等待尚未被调度上 SM 的 `Block 0 0`，整张 GPU 会发生系统级死锁）。

**跨 Block 依赖的两种标准解法**：
- **冗余 Halo 加载（单 Kernel 内解决）**：如 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/)，让 `Block 1 0` 的边界线程主动从全局显存额外加载相邻块边界处的少量光晕（Halo）元素到自己的 `shared` 中，各 Block 依然完全独立。
- **多阶段 Kernel 切分（Grid 级隐式屏障）**：如 [GPU Puzzle 12：Prefix Sum](../gpu-p12-prefix-sum/)，第一个 Kernel 将每个 Block 的局部规约结果写回 Global Memory，待整个 Kernel 结束（天然形成全局屏障）后，再启动第二个 Kernel 汇总各块结果。

{% enddetails %}

---

## 知识衔接

- **上一步回顾**：[GPU Puzzle 6：Blocks（1D 线程块全局寻址）](../gpu-p06-blocks/)（一维多块坐标映射）与 [GPU Puzzle 7：Blocks 2D（二维网格分块寻址）](../gpu-p07-blocks-2d/)（二维多块与双维 Guard）。
- **下一步推进**：[GPU Puzzle 9：Pooling（共享内存滑动窗口池化）](../gpu-p09-pooling/)——首次真正利用 Shared Memory 实现跨线程数据复用，把每线程 `Global Reads` 从 3 次压缩至 1 次。
- **高阶演进路线**：[GPU Puzzle 10：Dot Product](../gpu-p10-dot-product/)（片上归约）→ [GPU Puzzle 11：1D Conv](../gpu-p11-conv1d/)（跨块 Halo 边界加载）→ [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/)（2D 分块 Tiled GEMM 双屏障流水）。
- **Triton 块级对照**：[Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/)（多块分片与向量掩码）与 [Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/)（由编译器全权托管 Shared Memory 的分块矩阵乘）。
