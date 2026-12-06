---
title: GPU Puzzles 13–14：Axis Sum 与分块矩阵乘（MatMul）
---

本节是 **GPU Puzzles（CUDA 线程级 14 题）**的收官之战，聚焦深度学习算子中最核心的两个多维并行原语：**按轴批量归约（Puzzle 13: Axis Sum）**与**片上共享内存分块矩阵乘法（Puzzle 14: Matrix Multiply / Tiled GEMM）**。

如果说前面 Puzzles 8–12 教会了我们如何在一个 1D Block 内利用 `cuda.shared.array` 与 `cuda.syncthreads()` 消除重复访存、完成树形归约，那么本节将把这些机制推向真实张量计算的二维空间：

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Puzzle 13 · Axis Sum</div>
    <p>用 2D Grid <code>(blockIdx.x, blockIdx.y)</code> 解耦归约轴与 Batch 轴，在各 Block 私有 Shared Memory 中独立执行无 Bank Conflict 的并行树形归约。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Puzzle 14 · Tiled MatMul</div>
    <p>2D 线程块沿 $K$ 维滑动窗口搬运 $A, B$ 子块，将全局显存读取压缩 $T\times$，算术强度提升至 $T/4\text{ FLOP/B}$（FP32）。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">双屏障竞态消除</div>
    <p>每轮 $K$-tile 循环必须配备两道 <code>cuda.syncthreads()</code>：屏障 1 阻断 RAW 读脏数据，屏障 2 阻断 WAR 提前覆写。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">通向 Triton Block 编程</div>
    <p>掌握手工管理 <code>a_shared</code> / <code>b_shared</code> 与双同步之后，下一阶段进入 Triton 时就能深刻理解编译器为你自动化的底层硬件细节。</p>
  </div>
</div>

---

## Puzzle 13：Axis Sum（2D 批量轴归约）

### 原题规格与约束

> **原题描述**：Implement a kernel that computes a sum over each column of `a` and stores it in `out`.
>
> **术语辨析**：原题英文虽写 "sum over each column"，但结合 `sum_spec` 与测试张量形状 `(BATCH, SIZE) = (4, 6)` 可以清晰看到：内核执行的是**沿最后一维 `axis=1`（即跨列方向，对每个 `batch` 行内的所有列元素）按 `TPB` 分块求和**，而非沿行方向压缩。

**PyTorch / NumPy 参考规格（`sum_spec`）与内核启动配置**：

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

| 配置项 | 参数值 | 硬件映射含义 |
| --- | --- | --- |
| 输入张量 `a` | `shape = (4, 6)`（`BATCH=4, SIZE=6`） | 4 条独立样本行，每行含 6 个连续元素 |
| 输出张量 `out` | `shape = (4, 1)`，通式 `(BATCH, ceil(SIZE/TPB))` | 每个 `(batch, blockIdx.x)` Block 写入 1 个块级部分和 |
| Grid 尺寸 (`blockspergrid`) | `Coord(1, BATCH) = (1, 4)` | `blockIdx.x` 切分归约轴 `axis=1`；`blockIdx.y` 映射独立样本轴 `axis=0` |
| Block 尺寸 (`threadsperblock`) | `Coord(TPB, 1) = (8, 1)` | 每个 Block 启动 8 个 1D 线程，其中 2 个线程（`local_i = 6, 7`）超出 `SIZE = 6` |
| 共享内存限制 | `cache = cuda.shared.array(TPB, numba.float32)` | 每个 Block 独享长度为 8 的片上 Shared Memory 缓冲区 |
| 标量参数 | `size: int`（此处传入 `6`） | 归约轴（`axis=1`）的有效长度 |

### 原版可视化图解

![Puzzle 13（Axis Sum）原版网格与张量映射图：Grid 沿 y 维展开为 Block 0 0 至 Block 0 3 共 4 个线程块，各自归约输入矩阵 a 的对应行并写入输出矩阵 out 对应槽位](/assets/images/gpu/gpu_puzzle_13_axis_sum_c64_1.svg)

观察原图可以立刻把握 2D Grid 的正交分工：4 个 Block（`Block 0 0` ~ `Block 0 3`）沿 `blockIdx.y` 垂直排布，它们在 SM 上**完全并行且互不通信**——因为不同 `batch` 的片上 `cache` 物理隔离，互不干扰。

### 索引映射与树形归约推导

<div markdown="1" class="formula-card">
<div class="box-label">坐标映射与片上并行树形归约（Sequential Addressing）</div>

对于 Grid 中任意线程 `(blockIdx.x, blockIdx.y)` 与 `(threadIdx.x, 0)`：

$$\text{batch} = \text{blockIdx.y} \in [0, \text{BATCH}-1], \qquad \text{local\_i} = \text{threadIdx.x} \in [0, \text{TPB}-1]$$

$$i = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}$$

1. **带越界补零的协作加载（Guard + Identity Padding）**：

$$\text{cache}[\text{local\_i}] = \begin{cases} a[\text{batch}, i], & \text{if } i < \text{size} \\ 0.0, & \text{if } i \ge \text{size} \end{cases}$$

2. **折半步长树形归约（假设 $\text{TPB} = 2^m$，本题 $m = 3$）**：
   在第 $r = 1, 2, \dots, m$ 轮中，令步长 $s_r = \text{TPB} / 2^r$（依次为 $4, 2, 1$），仅前半区线程执行累加，随后全体线程同步：

$$\forall\, \text{local\_i} < s_r:\quad \text{cache}[\text{local\_i}] \leftarrow \text{cache}[\text{local\_i}] + \text{cache}[\text{local\_i} + s_r]$$

3. **结果写回**：经过 $\log_2(\text{TPB}) = 3$ 轮同步后，$\text{cache}[0]$ 精确保存区间 $a[\text{batch},\; \text{blockIdx.x}\cdot \text{TPB} : \min((\text{blockIdx.x}+1)\cdot \text{TPB},\; \text{size})]$ 的总和，由 `local_i == 0` 唯一线程写回：

$$\text{out}[\text{batch}, \text{blockIdx.x}] = \text{cache}[0]$$

</div>

以 `BATCH = 4, SIZE = 6, TPB = 8` 的 `batch = 0`（行元素 $[0, 1, 2, 3, 4, 5]$）为例，追踪 `cache[0..7]` 在每一道 `cuda.syncthreads()` 后的精确状态：

| 阶段 | `cache[0]` | `cache[1]` | `cache[2]` | `cache[3]` | `cache[4]` | `cache[5]` | `cache[6]` | `cache[7]` | 活跃写入线程 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 初始加载 + Sync 0 | `0` | `1` | `2` | `3` | `4` | `5` | `0.0`（补零） | `0.0`（补零） | 0..7 全员 |
| `stride = 4` + Sync 1 | `0+4=4` | `1+5=6` | `2+0=2` | `3+0=3` | 4 | 5 | 0.0 | 0.0 | `local_i < 4` (0..3) |
| `stride = 2` + Sync 2 | `4+2=6` | `6+3=9` | 2 | 3 | 4 | 5 | 0.0 | 0.0 | `local_i < 2` (0..1) |
| `stride = 1` + Sync 3 | `6+9=15` | 9 | 2 | 3 | 4 | 5 | 0.0 | 0.0 | `local_i < 1` (0) |

4 个 Batch 最终写回 `out` 的结果分别为 `[[15.0], [51.0], [87.0], [123.0]]`，与 `sum_spec` 完全一致。

{% details 思路提示（先思考再展开） %}

1. **为什么把 `batch = cuda.blockIdx.y` 放在 Block 维度而非 Thread 维度？**
   每个 Block 拥有独立的 `cache = cuda.shared.array(TPB, numba.float32)`，把不同样本行分配给不同 `blockIdx.y` 后，每个 Block 的内部归约逻辑与 Puzzle 12（1D Prefix Sum）几乎完全一致，只需把 1D 读写下标 `a[i]`、`out[cuda.blockIdx.x]` 升级为 2D 下标 `a[batch, i]`、`out[batch, cuda.blockIdx.x]`。
2. **当 `SIZE = 6 < TPB = 8` 时，`local_i = 6, 7` 两个越界线程该做什么？**
   不能直接 `return`，也不能跳过初始化！它们必须向 `cache[local_i]` 写入加法单位元 `0.0`，并且必须与合法线程一起执行所有的 `cuda.syncthreads()`。
3. **写回全局内存的索引细节**：
   `out` 的形状是 `(BATCH, ceil(SIZE / TPB))`，因此写回坐标必须是 `out[batch, cuda.blockIdx.x]`，而不是写死 `out[batch, 0]`——这样即便测试换成 `SIZE = 15, blockspergrid = Coord(2, BATCH)` 也能无缝通过。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
TPB = 8
def axis_sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        batch = cuda.blockIdx.y

        # 1. 协作将当前 batch 行对应的片段加载到 Shared Memory；越界槽位显式补零
        if i < size:
            cache[local_i] = a[batch, i]
        else:
            cache[local_i] = 0.0
        cuda.syncthreads()

        # 2. 片上并行树形归约（Sequential Addressing：步长折半 4 -> 2 -> 1）
        stride = TPB // 2
        while stride > 0:
            if local_i < stride:
                cache[local_i] += cache[local_i + stride]
            # 屏障必须放在 if 外，确保本 Block 全部 TPB 个线程共同抵达
            cuda.syncthreads()
            stride //= 2

        # 3. 归约总和已收敛至 cache[0]，由 0 号线程写回全局内存
        if local_i == 0:
            out[batch, cuda.blockIdx.x] = cache[0]

    return call
```

**逐行与访存指标剖析**：

- **第 10–13 行（加载与补零）**：每个线程至多产生 **1 次 Global Read** 与 **1 次 Shared Write**。对于 `i >= size` 的越界线程（本题 `local_i = 6, 7`），显式写入 `0.0` 是真实 CUDA 硬件的刚性要求——物理 GPU 的 Shared Memory 不会自动清零，里面残留着上一个驻留该 SM 的 Block 留下的随机位模式。
- **第 14 行（首次 `cuda.syncthreads()`）**：保证 `cache[0..TPB-1]` 全部写入完毕后，后续归约阶段读取 `cache[local_i + stride]` 不会读到未写入的旧值（消除 RAW 冒险）。
- **第 17–22 行（折半步长归约循环）**：`while stride > 0:` 的循环次数对 Block 内所有线程完全相同（均为 $\log_2(8) = 3$ 次），因此每一轮迭代中的 `cuda.syncthreads()` 都被全员一致执行，绝无死锁风险。
- **第 25–26 行（单线程写回）**：仅 `local_i == 0` 发起 **1 次 Global Write** 到 `out[batch, cuda.blockIdx.x]`，避免 8 个线程竞争写同一地址。
- **单线程最大访存开销（`TPB = 8`）**：Global Reads = `1`、Global Writes = `1`、Shared Writes = `4`（`1 + 3`）、Shared Reads = `6`（`2 * 3`）。

> **与 Puzzle 12 风格（Interleaved Addressing）的等价写法说明**：
> 若改用向上倍增步长（`stride = 1; while stride < TPB: if local_i % (2 * stride) == 0: cache[local_i] += cache[local_i + stride]; cuda.syncthreads(); stride *= 2`），功能同样正确且最终总和同样位于 `cache[0]`，但在真实硬件的 Bank Conflict 与 Warp 分歧指标上显著逊于上述 Sequential Addressing 版本（见下文硬件剖析）。

{% enddetails %}

### 常见踩坑点与硬件性能洞察

<div markdown="1" class="intuition-box">
<div class="box-label">硬件性能洞察：为什么 Sequential Addressing 击败 Interleaved Addressing？</div>

在真实 NVIDIA GPU 上，Shared Memory 被划分为 32 个 4-Byte 宽的独立存储体（Banks），且调度单位是 32 线程的 Warp。假设扩展到生产级配置 `TPB = 256`（8 个 Warp）：

1. **Warp Divergence（分支分歧）对比**：
   - **Interleaved（`local_i % (2 * stride) == 0`）**：第 1 轮只有偶数号线程工作，**全部 8 个 Warp 内部都发生 50% 分支分歧**，SIMD 吞吐直接腰斩；直到 `stride >= 32` 时仍有多个 Warp 处于仅有 1 个线程活跃的低效状态。
   - **Sequential（`local_i < stride`）**：第 1 轮（`stride = 128`）中，前 4 个 Warp（线程 0–127）**100% 满载且零分歧**，后 4 个 Warp（线程 128–255）整组跳过计算分支，直接抵达同步点并释放发射槽位。直到 `stride < 32` 时，才在最后一个 Warp 内出现分支分歧。
2. **Shared Memory Bank Conflict（存储体冲突）对比**：
   - **Interleaved**：当多个线程按 `2 * stride` 步长跨距读写时（例如 `2 * stride * tid` 索引模式），偶数步长会导致同一 Warp 内多个线程同时命中同一个 Bank，触发 2-way / 4-way / 8-way 串行化访问。
   - **Sequential**：连续线程 `local_i = 0, 1, ..., 31` 访问连续地址 `cache[0..31]` 与 `cache[stride..stride+31]`，每个地址严格落在 `bank_id = addr % 32` 的不同 Bank 上，实现 **0 Bank Conflict**。
3. **从单块归约到超长行归约（衔接 Triton Puzzle 7）**：
   本 kernel 在 `SIZE > TPB` 时输出的是宽为 $\lceil \text{SIZE}/\text{TPB} \rceil$ 的块级部分和。生产算子（如 LayerNorm / Softmax 中的行求和）通常采用 **Grid-Stride Loop + 块内归约**：让一个 Block 内的 `TPB` 个线程先以步长 `TPB` 循环累加整行元素到各自**私有寄存器**中，最后只做**一次** Shared Memory 树形归约——既免去多次启动内核的开销，又无需将中间部分和写回 HBM。

</div>

- **踩坑 1（忘记给越界槽位填 `0.0`）**：在 `lib.py` 的 NumPy 模拟器中 `Table` 碰巧用 `np.zeros` 初始化，因此漏写 `else: cache[local_i] = 0.0` 可能蒙混过图解检查，但在真实 CUDA 硬件的 `problem.check()` 中会直接读入 Shared Memory 垃圾值导致随机失败。
- **踩坑 2（`cuda.syncthreads()` 写进 `if local_i < stride:` 内部）**：这是初学者最常触发的 CUDA 死锁。只要 `stride < TPB`，分支外的线程永远无法到达该同步点，GPU 上整个 Block 将永久卡死。
- **踩坑 3（把 `out[batch, cuda.blockIdx.x]` 错写为 `out[batch, 0]`）**：虽然在 `SIZE = 6, TPB = 8` 时 `blockIdx.x` 恰好只取 `0`，但一旦 `SIZE > TPB`（多块切分同一行），写死 `0` 会导致所有横向 Block 覆盖写同一个输出单元，违背 `sum_spec`。

---

## Puzzle 14：Matrix Multiply!（2D 分块共享内存矩阵乘 / Tiled GEMM）

### 原题规格与约束

> **原题描述**：Implement a kernel that multiplies square matrices `a` and `b` and stores the result in `out`.
>
> *Tip: The most efficient algorithm here will copy a block into shared memory before computing each of the individual row-column dot products. This is easy to do if the matrix fits in shared memory. Do that case first. Then update your code to compute a partial dot-product and iteratively move the part you copied into shared memory.* **You should be able to do the hard case in 6 global reads.**

**PyTorch / NumPy 参考规格（`matmul_spec`）、内核签名与两组官方测试用例**：

```python
def matmul_spec(a, b):
    return a @ b


TPB = 3
def mm_oneblock_test(cuda):
    def call(out, a, b, size: int) -> None:
        a_shared = cuda.shared.array((TPB, TPB), numba.float32)
        b_shared = cuda.shared.array((TPB, TPB), numba.float32)

        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y
        # FILL ME IN (roughly 14 lines)

    return call
```

**Test 1：`Matmul (Simple)`（单块覆盖，$2 \times 2$ 矩阵小于 $3 \times 3$ 线程块）**：

```python
SIZE = 2
out = np.zeros((SIZE, SIZE))
inp1 = np.arange(SIZE * SIZE).reshape((SIZE, SIZE))
inp2 = np.arange(SIZE * SIZE).reshape((SIZE, SIZE)).T

problem = CudaProblem(
    "Matmul (Simple)",
    mm_oneblock_test,
    [inp1, inp2],
    out,
    [SIZE],
    Coord(1, 1),
    Coord(TPB, TPB),
    spec=matmul_spec,
)
problem.show(sparse=True)
```

**Test 2：`Matmul (Full)`（多块滑窗，$8 \times 8$ 矩阵不能被 `TPB = 3` 整除）**：

```python
SIZE = 8
out = np.zeros((SIZE, SIZE))
inp1 = np.arange(SIZE * SIZE).reshape((SIZE, SIZE))
inp2 = np.arange(SIZE * SIZE).reshape((SIZE, SIZE)).T

problem = CudaProblem(
    "Matmul (Full)",
    mm_oneblock_test,
    [inp1, inp2],
    out,
    [SIZE],
    Coord(3, 3),
    Coord(TPB, TPB),
    spec=matmul_spec,
)
problem.show(sparse=True)
```

| 测试用例 | 矩阵尺寸 `SIZE` | `TPB` | Grid (`blockspergrid`) | Block (`threadsperblock`) | $K$-tile 轮数 $\lceil \text{SIZE}/\text{TPB} \rceil$ | 朴素单线程全局读 | 分块单线程全局读上限 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test 1: `Matmul (Simple)` | `2`（$2\times 2$） | `3` | `Coord(1, 1)` | `Coord(3, 3)` | $1$ 轮（`k = 0`） | $2 \times 2 = 4$ | **2 次**（`a` 1 次 + `b` 1 次） |
| Test 2: `Matmul (Full)` | `8`（$8\times 8$） | `3` | `Coord(3, 3)` | `Coord(3, 3)` | $3$ 轮（`k = 0, 3, 6`） | $2 \times 8 = 16$ | **6 次**（`a` 3 次 + `b` 3 次） |

### 原版可视化图解（Test 1 与 Test 2）

![Puzzle 14 Test 1（Matmul Simple）：SIZE=2、TPB=3，单个 Block(0,0) 启动 3×3=9 个线程覆盖 2×2 矩阵，右下边界的 5 个线程为越界线程](/assets/images/gpu/gpu_puzzle_14_matrix_multiply_c67_1.svg)

![Puzzle 14 Test 2（Matmul Full）：SIZE=8、TPB=3，启动 3×3=9 个 Block 覆盖 8×8 输出矩阵，第 2 行块（Block 2 *）与第 2 列块（Block * 2）均存在非整除越界边界](/assets/images/gpu/gpu_puzzle_14_matrix_multiply_c70_1.svg)

### Tiled GEMM 数学推导：为什么分块能带来 $T\times$ 全局访存压缩？

对于方阵乘法 $C = A B$（$A, B, C \in \mathbb{R}^{N \times N}$，元素为 FP32，每个元素占 $4\text{ Bytes}$），每个输出元素由完整内积给出：

$$C_{i, j} = \sum_{k=0}^{N-1} A_{i, k}\, B_{k, j}$$

如果直接按定义让每个线程 `(i, j)` 在循环中从全局显存（HBM）读取 `a[i, k]` 和 `b[k, j]`，表面上只需 3 行代码，但从硬件访存代价看极其浪费：**相邻线程重复读取了同一行 $A$ 和同一列 $B$**。

我们将归约维度 $K$ 按块尺寸 $T = \text{TPB}$ 切分为 $M_K = \lceil N / T \rceil$ 个连续瓦片（Tiles），把完整求和拆成**外层瓦片滑窗**与**内层片上子块点积**两重求和：

$$C_{i, j} = \sum_{p=0}^{\lceil N/T \rceil - 1} \;\underbrace{\sum_{k_2 = 0}^{T-1} A_{i,\; pT + k_2}\, B_{pT + k_2,\; j}}_{\text{第 } p \text{ 轮在片上 SMEM 中完成的部分点积}}$$

其中第 $p$ 轮（即代码中的 `k = p * TPB`）开始前，Block `(bx, by)` 内的 $T \times T$ 个线程**各自分担 1 个 $A$ 元素和 1 个 $B$ 元素**，协作把以下两个 $T \times T$ 瓦片从 HBM 搬入片上 Shared Memory（越界位置统一补零 $0.0$）：

$$\text{a\_shared}[\text{local\_i}, \text{local\_j}] = \begin{cases} A[i,\; k + \text{local\_j}], & i < N \;\land\; k + \text{local\_j} < N \\ 0.0, & \text{otherwise} \end{cases}$$

$$\text{b\_shared}[\text{local\_i}, \text{local\_j}] = \begin{cases} B[k + \text{local\_i},\; j], & k + \text{local\_i} < N \;\land\; j < N \\ 0.0, & \text{otherwise} \end{cases}$$

<div markdown="1" class="formula-card">
<div class="box-label">HBM 访存缩减倍率与算术强度（Arithmetic Intensity）定量推导</div>

设矩阵规模为 $N \times N$（FP32，4 Bytes/元素），分块尺寸为 $T \times T$（不失一般性设 $T \mid N$）：

1. **总浮点计算量（FLOPs）**：共 $N^2$ 个输出元素，每个元素 $N$ 次乘加（FMA = 2 FLOPs）：

$$\text{FLOPs} = 2N^3$$

2. **朴素 GEMM 的 HBM 总读取量与算术强度**：
   每个线程读 $2N$ 个元素，全网格 $N^2$ 个线程总读取元素数与字节数为：

$$R_{\text{naive}} = N^2 \cdot 2N = 2N^3\text{ elements} = 8N^3\text{ Bytes}$$

$$\text{AI}_{\text{naive}} = \frac{2N^3\text{ FLOPs}}{8N^3\text{ Bytes}} = 0.25\text{ FLOP/Byte}$$

3. **分块 Tiled GEMM 的 HBM 总读取量与算术强度**：
   网格共有 $(N/T)^2$ 个 Block；每个 Block 沿 $K$ 维执行 $N/T$ 轮循环；每轮全 Block 协作从 HBM 读取 $T^2$ 个 $A$ 元素与 $T^2$ 个 $B$ 元素（合计 $2T^2$ 次全局读），加载到 SMEM 后，每个元素被同行/同列的 $T$ 个线程**复用 $T$ 次**：

$$R_{\text{tiled}} = \left(\frac{N}{T}\right)^2 \cdot \left(\frac{N}{T}\right) \cdot 2T^2 = \frac{2N^3}{T}\text{ elements} = \frac{8N^3}{T}\text{ Bytes}$$

$$\text{HBM 读取缩减倍率} = \frac{R_{\text{naive}}}{R_{\text{tiled}}} = T\times$$

$$\text{AI}_{\text{tiled}} = \frac{2N^3\text{ FLOPs}}{(8N^3 / T)\text{ Bytes}} = \frac{T}{4}\text{ FLOP/Byte}$$

4. **每个 Block 的片上 Shared Memory 占用（FP32）**：

$$\text{SMEM}_{\text{block}} = 2 \times T^2 \times 4\text{ Bytes} = \frac{8T^2}{1024}\text{ KiB}$$

代入 **Test 2（`SIZE = 8, TPB = 3`）** 验算单线程全局读次数：外层 $K$ 循环共 $\lceil 8/3 \rceil = 3$ 轮，每轮每线程从 `a` 读 1 次、从 `b` 读 1 次，总计 $3 \times 2 = \mathbf{6}$ **次全局读**（相比朴素的 $2 \times 8 = 16$ 次缩减 $2.67\times$），精确命中原题 "in 6 global reads" 的性能目标！

</div>

拖动下方交互计算器的矩阵尺寸 $N$ 与分块边长 `TILE (TPB)`，直观观察 HBM 显存读取量、SMEM 占用与算术强度 $T/4\text{ FLOP/B}$ 的联动变化：

<div class="interactive-widget" data-widget="pz-tiled-matmul"></div>

### 为什么每轮 $K$-tile 循环必须有两道 `cuda.syncthreads()`？

这是 CUDA 分块矩阵乘最核心、也最容易写错的并发同步机制。假设 Block 内包含多个 Warp（硬件上不同 Warp 的指令发射进度相互异步），在一个 $K$-tile 迭代周期中，SMEM 缓冲区 `a_shared` / `b_shared` 会被反复复用，因此存在**两种截然不同的数据冒险（Data Hazards）**：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>屏障 1（Load 后 / Compute 前）：消除 RAW 冒险</h4>
    <p><strong>Read-After-Write（写后读）</strong>：在当前 <code>k</code> 轮中，Warp A 写完自己负责的 <code>a_shared</code> 槽位后，若不等待就直接进入 <code>for k2 in range(TPB):</code>，会读取本应由尚未完成 HBM 加载的 Warp B 负责的槽位——读到的将是<strong>上一轮的过期瓦片数据</strong>或<strong>未初始化垃圾值</strong>。</p>
    <p><strong>作用</strong>：确保全 Block 的 $T \times T$ 个元素已全部安全落入 SMEM，再允许任何线程开始读取计算。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>屏障 2（Compute 后 / 下轮 Load 前）：消除 WAR 冒险</h4>
    <p><strong>Write-After-Read（读后写）</strong>：若省略循环末尾的屏障，执行较快的 Warp A 算完第 <code>k</code> 轮部分点积后，会立刻跃入第 <code>k + TPB</code> 轮的 Load 阶段，<strong>把下一轮的新数据直接覆写到 <code>a_shared</code> / <code>b_shared</code> 中</strong>——而此时执行较慢的 Warp B 还在读取第 <code>k</code> 轮的旧瓦片，导致结果静默损坏！</p>
    <p><strong>作用</strong>：确保全 Block 所有线程彻底消费完本轮瓦片，再放行下一轮覆写 SMEM。</p>
  </div>
</div>

### 边界块协作加载的微妙之处（Test 2 非整除陷阱）

在 Test 2（`SIZE = 8, TPB = 3`）中，`8` 不能被 `3` 整除，边界块 `Block(2, 0)` 覆盖的全局坐标为 $i \in \{6, 7, 8\}$、$j \in \{0, 1, 2\}$。请仔细审视线程 `(local_i = 2, local_j = 0)`（其全局坐标为 `i = 8, j = 0`）：

- 该线程对应的输出位置 `out[8, 0]` 越界（`i == 8 >= size`），它最终**不会**写入 `out`。
- **但是**在第 1 轮（`k = 0`）中，它负责搬运的 `b` 元素坐标是 `b[k + local_i, j] = b[2, 0]`！由于 `k + local_i = 2 < 8` 且 `j = 0 < 8`，这是**合法的矩阵元素**，并且同块内的有效线程 `(i=6, j=0)` 与 `(i=7, j=0)` 在内层循环 `k2 = 2` 时**必须读取 `b_shared[2, 0]`**！

由此得出两条铁律：
1. **绝不能在内核开头写 `if i >= size or j >= size: return`**——这不仅会导致后续 `cuda.syncthreads()` 死锁，还会让边界块的 `b_shared` / `a_shared` 缺角！
2. **`a_shared` 与 `b_shared` 的加载 Guard 必须各自独立**：
   - 加载 `a[i, k + local_j]` 只检查 `i < size and k + local_j < size`（**不检查 `j < size`**）；
   - 加载 `b[k + local_i, j]` 只检查 `k + local_i < size and j < size`（**不检查 `i < size`**）。

同样地，即使在完全内部的 `Block(0, 0)`（$i, j \in \{0, 1, 2\}$），当滑动到最后一轮 `k = 6` 时，`k + local_j = 6 + 2 = 8 >= size` 且 `k + local_i = 6 + 2 = 8 >= size`。此时若不在 `else` 分支显式将 `a_shared[local_i, 2]` 和 `b_shared[2, local_j]` **覆写为 `0.0`**，它们就会残留上一轮 `k = 3` 的旧值 `a[i, 5]` 和 `b[5, j]`，导致内层循环 `for k2 in range(TPB):` 把第 5 列和第 5 行的乘积重复累加一遍！

{% details 思路提示（先思考再展开） %}

1. **先想清楚单块（Test 1：`SIZE = 2, TPB = 3`）怎么做**：
   分配局部寄存器累加器 `acc = 0.0`。每个线程加载 `a_shared[local_i, local_j]` 和 `b_shared[local_i, local_j]`（越界填 `0.0`），调用一次 `cuda.syncthreads()`，然后执行 `for k2 in range(TPB): acc += a_shared[local_i, k2] * b_shared[k2, local_j]`，最后在 `if i < size and j < size:` 保护下写出 `out[i, j] = acc`。
2. **再把单块推广到多块滑窗（Test 2：`SIZE = 8, TPB = 3`）**：
   在外层套一层沿 $K$ 维滑动的循环 `for k in range(0, size, TPB):`。思考：
   - 搬运 `a` 时，行号固定为当前线程全局行 `i`，列号随滑窗平移为 `k + local_j`；
   - 搬运 `b` 时，行号随滑窗平移为 `k + local_i`，列号固定为当前线程全局列 `j`。
3. **检查双屏障与零填充**：
   - 加载完毕后放屏障 1（防止 RAW）；
   - 内层 `k2` 点积累加完毕后放屏障 2（防止下一轮 Load 造成 WAR）；
   - 两个加载 `if` 都必须配 `else: ... = 0.0`，否则最后一轮 `k = 6` 会残留 `k = 3` 的旧值。
4. **验证全局读次数**：
   `range(0, 8, 3)` 迭代 `k = 0, 3, 6` 共 3 次，每轮每线程读 `a` 一次、读 `b` 一次，总计 $3 \times 2 = 6$ 次全局读。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
TPB = 3
def mm_oneblock_test(cuda):
    def call(out, a, b, size: int) -> None:
        a_shared = cuda.shared.array((TPB, TPB), numba.float32)
        b_shared = cuda.shared.array((TPB, TPB), numba.float32)

        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y

        # 寄存器累加器：整个 K 维滑窗过程中驻留于线程私有寄存器（零显存流量）
        acc = 0.0

        # 沿归约维 K 以步长 TPB 滑动窗口（Test 1: k=0；Test 2: k=0, 3, 6）
        for k in range(0, size, TPB):
            # 1a. 协作加载 A 的当前瓦片 [bx*TPB.., k..k+TPB)，Guard 独立于 j
            if i < size and k + local_j < size:
                a_shared[local_i, local_j] = a[i, k + local_j]
            else:
                a_shared[local_i, local_j] = 0.0

            # 1b. 协作加载 B 的当前瓦片 [k..k+TPB, by*TPB..)，Guard 独立于 i
            if k + local_i < size and j < size:
                b_shared[local_i, local_j] = b[k + local_i, j]
            else:
                b_shared[local_i, local_j] = 0.0

            # 屏障 1（消除 RAW 冒险）：等待全 Block 完成本轮瓦片加载
            cuda.syncthreads()

            # 2. 片上 SMEM 子块点积累加（无条件分支，利于编译器循环展开与 FMA 流水）
            for k2 in range(TPB):
                acc += a_shared[local_i, k2] * b_shared[k2, local_j]

            # 屏障 2（消除 WAR 冒险）：等待全 Block 读完本轮瓦片，再允许下轮覆写
            cuda.syncthreads()

        # 3. 所有 K-tile 累加完毕后，仅由合法坐标线程将结果写回全局内存
        if i < size and j < size:
            out[i, j] = acc

    return call
```

**逐行与双测试用例验证剖析**：

- **第 13 行（`acc = 0.0`）**：累加器驻留在线程私有寄存器（Register File）中，避免每轮 $K$-tile 都对全局内存 `out[i, j]` 执行反复读改写（Read-Modify-Write）。
- **第 16 行（`for k in range(0, size, TPB):`）**：循环边界 `size` 和步长 `TPB` 对全 Block 所有线程完全一致（Uniform Control Flow），保证两个 `cuda.syncthreads()` 被所有线程执行完全相同的次数。
  - **Test 1（`SIZE = 2, TPB = 3`）**：`k` 仅取 `0`。`a = [[0, 1], [2, 3]]`，`b = [[0, 2], [1, 3]]`。内层 `k2 = 0, 1, 2` 计算有效点积并加上 `0.0 * 0.0`，输出 `out = [[1.0, 3.0], [3.0, 13.0]]`。单线程最大全局读 = **2 次**，全局写 = **1 次**。
  - **Test 2（`SIZE = 8, TPB = 3`）**：`k` 依次取 `0, 3, 6` 共 3 轮。单线程最大全局读 = **6 次**（`3` 次 `a` + `3` 次 `b`），全局写 = **1 次**，Shared Writes = **6 次**，Shared Reads = $3 \times 2 \times 3 = \mathbf{18}$ **次**。
- **第 18–27 行（独立 Guard + 零填充）**：
  - 保证 `Block(2, 0)` 中 `i = 8` 的线程照常搬运 `b[k + 2, j]`；
  - 保证 `Block(0, 2)` 中 `j = 8` 的线程照常搬运 `a[i, k + 2]`；
  - 保证尾块 `k = 6` 时 `local_j = 2` 与 `local_i = 2` 槽位被显式清零，彻底杜绝残留 `k = 3` 的旧瓦片数据。
- **第 33–34 行（无分支内层点积）**：因为越界槽位已在加载阶段填零，内层 `for k2 in range(TPB):` 无需再做 `if k + k2 < size:` 判断，编译期常量 `TPB` 可被 NVCC / PTX 编译器完全展开（Loop Unrolling）为紧凑的 FFMA 指令流。

{% enddetails %}

### 常见踩坑点与硬件性能洞察

<div markdown="1" class="intuition-box">
<div class="box-label">工业级 GEMM 硬件洞察：坐标轴合并访存与 1D/2D 线程分块演进</div>

1. **行主序（Row-Major）下的合并访存（Memory Coalescing）陷阱**：
   在 CUDA 硬件中，同一 Warp 内的 32 个线程按 **`threadIdx.x` 连续递增**（`x` 最快变化，`y` 次快变化）。
   - 注意原题脚手架把 `i` 绑定到 `threadIdx.x`（行下标）、把 `j` 绑定到 `threadIdx.y`（列下标）。在真实行主序 C/NumPy 内存布局中，这会导致同一 Warp 内相邻线程（`local_i` 相邻、`local_j` 相同）读取 `a[i, k + local_j]` 时跨步为 `stride = SIZE`（非合并访存），而读取 `b[k + local_i, j]` 同样跨步为 `SIZE`！
   - 在生产级 CUDA GEMM 中，通常会**交换映射关系**：令 `row = blockIdx.y * TPB + threadIdx.y`、`col = blockIdx.x * TPB + threadIdx.x`。这样同一 Warp 内 `threadIdx.x` 连续变化，使得 `a[row, k + threadIdx.x]`、`b[k + threadIdx.y, col]` 与写回 `out[row, col]` 的列下标全部连续，实现 **100% 合并访存（128B Cache Line 满利用）**！
2. **为什么仅靠增大 `TPB` 无法跑满 Tensor Core / 算力峰值？**
   CUDA 单 Block 最大线程数受限于硬件上限 $1024$，即正方形线程块最大只能取 $T = 32$（$32 \times 32 = 1024$）。代入上文公式，此时 FP32 算术强度上限仅为 $\text{AI} = 32 / 4 = 8.0\text{ FLOP/Byte}$——仍远低于 H100/A100 超过 $150\text{ FLOP/Byte}$ 的计算拐点，且内层循环每次 FMA 仍要发起 2 次 SMEM 读取（SMEM 带宽瓶颈）。
   因此，工业级 GEMM（cuBLAS / CUTLASS / Triton）会在 Shared Memory Tiling 之上叠加第二层 **Register Tiling（线程粗化）**：让每个线程不再只算 1 个输出元素，而是计算一个 $8 \times 8$ 的微瓦片，把 SMEM 读出的数据进一步在寄存器中复用 $8\times$，使算术强度轻松突破 $64\sim 128\text{ FLOP/Byte}$，并进一步利用 `mma` / Tensor Core 指令完成矩阵块乘加。
3. **与 Triton Puzzle 11（Matrix Mult）的无缝衔接**：
   在本题中，你必须手工编写 14 行精细的线程级坐标计算、越界补零与双 `cuda.syncthreads()` 同步逻辑。进入第二轨道 **Triton Puzzles** 后，尤其是 **Triton Puzzle 11（3D Batched MatMul）**，你将不再面对单个线程，而是直接以 Block 瓦片为单位调用 `tl.load(..., mask=..., other=0.0)` 与 `tl.dot(a, b)`——而 Triton 编译器在底层自动生成的，正是本节推导的 SMEM 分块滑窗、双缓冲异步拷贝（`cp.async`）、Bank-Conflict 消除（Swizzling）与 Tensor Core 瓦片累加！

</div>

- **踩坑 1（漏掉第二道 `cuda.syncthreads()`）**：在小矩阵（如 `TPB = 3`，整个 Block 只有 9 个线程，全部落在同一个 32-thread Warp 内）时，由于同 Warp 锁步执行，漏写第二道屏障**表面上可能通过 `SIZE=8, TPB=3` 的测试**！但一旦在真实 GPU 上把 `TPB` 增大到 `16` 或 `32`（多 Warp 并发），缺少屏障 2 会立刻引发偶发性 WAR 数据竞态与难以复现的精度随机漂移。
- **踩坑 2（`a_shared` 加载误写为 `a[i, j]` 或 `b_shared` 误写为 `b[i, j]`）**：`a_shared` 必须沿列方向随 `k` 平移（`a[i, k + local_j]`），`b_shared` 必须沿行方向随 `k` 平移（`b[k + local_i, j]`）。
- **踩坑 3（在 `k = 6` 尾块忘记把越界 SMEM 槽位清零）**：若只写 `if ...: a_shared[...] = a[...]` 而不写 `else: a_shared[...] = 0.0`，最后一轮瓦片会保留倒数第二轮的残留数据，导致 Test 2 整体结果偏大。
- **踩坑 4（把两重判断合并成 `if i < size and j < size:` 包裹整个加载阶段）**：如前文推导，这会剥夺边界块中越界线程为同块有效线程搬运 `a` / `b` 数据的职责，导致边界行和边界列的计算结果静默出错。

---

## GPU Puzzles（14 题）阶段性总结

至此，我们已完整通关 CUDA 线程级编程的全部 14 道核心谜题：从单线程 `threadIdx.x`（P1–P4）、多块全局坐标与广播（P5–P7）、片上 Shared Memory 与同步原语（P8–P10）、光晕卷积与并行扫描树（P11–P12），一直推进到 2D 批量轴归约（P13）与双屏障分块矩阵乘（P14）。

掌握了底层 SIMT 线程、Shared Memory Bank、Warp 同步与算术强度这一套“硬件直觉”后，下一章我们将正式切入 **Triton Puzzles（Block 级 12 题）**，体验如何用块级指针张量与掩码表达同样高效的 GPU 算子，并一路攀登至 FlashAttention 与 INT4 量化矩阵乘。
