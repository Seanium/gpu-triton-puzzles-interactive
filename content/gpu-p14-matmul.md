---
title: GPU Puzzle 14：Matrix Multiply（2D 分块矩阵乘法）
---

在前十三题中，我们依次掌握了 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) 的二维网格寻址、[GPU Puzzle 8：Shared Memory](../gpu-p08-shared/) 的片上缓存与线程块同步，以及 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/) 的跨边界滑窗数据复用。**GPU Puzzle 14（Matrix Multiply）** 是整个 CUDA 线程级轨道的收官之战：将上述全部原语汇合为深度学习最核心的算子——**2D 分块滑窗通用矩阵乘法（Tiled GEMM）**。

本题要求同一份核函数同时通过单块测试（$2\times 2$）与多块大矩阵测试（$8\times 8$），并借助 `TPB = 3` 的片上共享内存分块复用，将 `8×8` 测试中单线程的全局显存读取量从朴素实现的 16 次压缩至 **6 次**。

---

## 题目规格、张量形状与原版数据流图

### 题目要求

> **Puzzle 14 - Matrix Multiply!**
>
> Implement a kernel that multiplies square matrices `a` and `b` and stores the result in `out`.
>
> *Tip: The most efficient algorithm here will copy a block into shared memory before computing each of the individual row-column dot products. This is easy to do if the matrix fits in shared memory. Do that case first. Then update your code to compute a partial dot-product and iteratively move the part you copied into shared memory.* You should be able to do the hard case in 6 global reads.
>
> （实现一个核函数，计算两个方阵 `a` 与 `b` 的矩阵乘积并将结果存入 `out`。提示：最高效的算法是在计算各个行-列内积之前，先将一个分块复制到共享内存中。当整个矩阵能装入共享内存时实现较为直接，建议先完成该简单情形；随后将代码升级为计算部分内积，并沿内积维度迭代平移复制到共享内存中的分块窗口。在困难测试用例中，单线程的全局显存读取次数应控制在 6 次以内。）

### 双测试用例规格与启动配置

本题包含两组递进的测试用例，共享同一个核函数 `mm_oneblock_test` 与静态共享内存块边长 `TPB = 3`：

| 参数 / 对象 | Test 1：Matmul (Simple) | Test 2：Matmul (Full) | 硬件 / 语义说明 |
| :--- | :--- | :--- | :--- |
| 矩阵边长 `SIZE` | `2` | `8` | 标量参数 `size` 传入核函数，输入输出均为方阵 |
| 输入矩阵 `a` | `np.arange(4).reshape((2, 2))` | `np.arange(64).reshape((8, 8))` | 行主序方阵，元素 $A_{i,k} = i \cdot N + k$ |
| 输入矩阵 `b` | `np.arange(4).reshape((2, 2)).T` | `np.arange(64).reshape((8, 8)).T` | `a` 的转置矩阵，元素 $B_{k,j} = j \cdot N + k$ |
| 输出矩阵 `out` | `np.zeros((2, 2))` | `np.zeros((8, 8))` | 参考结果 `out = a @ b`（对称矩阵 $A A^\top$） |
| 参考规范 `spec` | `matmul_spec(a, b) = a @ b` | `matmul_spec(a, b) = a @ b` | 标准矩阵乘法 $C_{i,j} = \sum_{k=0}^{N-1} A_{i,k} B_{k,j}$ |
| 网格块布局 `blockspergrid` | `Coord(1, 1)`（1 个 Block） | `Coord(3, 3)`（9 个 Block） | 满足 $G_x = G_y = \lceil N / \text{TPB} \rceil$ |
| 块内线程布局 `threadsperblock` | `Coord(3, 3)`（每块 9 线程） | `Coord(3, 3)`（每块 9 线程） | 覆盖 $(3G_x) \times (3G_y)$ 全局坐标空间 |
| 共享内存声明 | `a_shared`, `b_shared` 各 `(3, 3)` | `a_shared`, `b_shared` 各 `(3, 3)` | `numba.float32`，每块共 $2 \times 9 \times 4 = 72$ B |
| $k$ 维滑窗轮数 $P = \lceil N / \text{TPB} \rceil$ | $1$ 轮（`s = 0`） | $3$ 轮（`s = 0, 3, 6`） | 末轮窗口存在非对齐尾边界 |
| 有效 / 越界输出线程 | 4 活跃 / 5 越界（共 9 槽位） | 64 活跃 / 17 越界（共 81 槽位） | 尾部块中存在不写 `out` 的线程 |
| **目标 Global Reads（Max Per Thread）** | **`2`**（朴素为 `4`） | **`6`**（朴素为 `16`） | 题目核心优化指标 |

### 原版数据流图

#### Test 1：单块情形 `Matmul (Simple)`（`SIZE = 2`, `Grid = Coord(1, 1)`, `TPB = 3`）

![GPU Puzzle 14 Test 1（Matmul Simple）原版 Chalk 数据流图：单个 Block 0 0 包含 3×3 线程阵列，左上方为 2×2 输入矩阵 a 与 b，下方为 2×2 输出矩阵 out；左上 2×2 的 4 个有效线程各自读取一次 a 与 b 写入片上缓存并计算内积写回 out，右下越界槽位无全局访存连线](/assets/images/gpu/gpu_puzzle_14_matrix_multiply_c67_1.svg)

#### Test 2：多块滑窗情形 `Matmul (Full)`（`SIZE = 8`, `Grid = Coord(3, 3)`, `TPB = 3`）

![GPU Puzzle 14 Test 2（Matmul Full）原版 Chalk 数据流图：按 3×3 网格排布 Block 0 0 至 Block 2 2 共 9 个线程块，每个块负责 8×8 输出矩阵 out 中的一块 3×3（边界块为 2×3、3×2 或 2×2）子矩阵，通过沿公共维 k 滑动加载 a 的对应行带与 b 的对应列带完成全矩阵乘法](/assets/images/gpu/gpu_puzzle_14_matrix_multiply_c70_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：从 Chalk 图辨识“行带 × 列带”的数据依赖</div>

观察 Test 2（`Matmul (Full)`）中 9 个 Block 的连线区域，可以直接读出分块矩阵乘法的几何依赖关系：

- **同一行网格中的 Block**（例如 `Block 0 0`、`Block 0 1`、`Block 0 2`）共享矩阵 `a` 的同一组行带（第 `0..2` 行），但分别扫描矩阵 `b` 的第 `0..2`、`3..5`、`6..7` 列带。
- **同一列网格中的 Block**（例如 `Block 0 0`、`Block 1 0`、`Block 2 0`）共享矩阵 `b` 的同一组列带（第 `0..2` 列），但分别扫描矩阵 `a` 的第 `0..2`、`3..5`、`6..7` 行带。
- **边界裁剪块**：第 2 行网格（`bx = 2`，覆盖全局行 `6, 7, 8`）与第 2 列网格（`by = 2`，覆盖全局列 `6, 7, 8`）触及 `SIZE = 8` 尾边界；特别是右下角 `Block 2 2` 只有左上 $2 \times 2 = 4$ 个有效输出位置，其余 5 个线程在计算结果时越界，但**依然必须参与块内同步屏障**。
- 注意代码中 `problem.show(sparse=True)` 开启了稀疏绘制模式，避免 $8 \times 8$ 全连线图过度重叠。

</div>

---

## 原版起始代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cells 67–71）的完整规格函数、起始代码与全部测试脚本（未作任何删节）：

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

# Test 1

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

执行 Test 1 数值校验：

```python
problem.check()
```

Test 2 脚手架与校验入口：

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

```python
problem.check()
```

在正确实现滑窗分块算法后，符号追踪器 `lib.py` 对 `Block 0 0` 中所有线程统计的 `Score (Max Per Thread)` 如下：

| 测试用例 | Global Reads | Global Writes | Shared Reads | Shared Writes |
| :--- | :---: | :---: | :---: | :---: |
| **Test 1（`SIZE = 2`）** | `2` | `1` | `4`（若不加 `s + k < size` 守卫而依赖零填充则为 `6`） | `2` |
| **Test 2（`SIZE = 8`）** | `6` | `1` | `16`（若不加 `s + k < size` 守卫而依赖零填充则为 `18`） | `6` |

---

## 硬件原理、索引映射与数学推导

下面从内存带宽瓶颈、分块矩阵代数、双坐标系协作搬运、算术强度量化以及双重同步冒险五个层面，严格推导出 Tiled GEMM 的完整算法结构。

### 1. 朴素矩阵乘法的算术强度瓶颈

对于两个 $N \times N$ 的 FP32 方阵 $A, B \in \mathbb{R}^{N \times N}$，输出矩阵 $C = A B$ 的每个元素定义为长度为 $N$ 的内积：

$$C_{i, j} = \sum_{k=0}^{N-1} A_{i, k} \, B_{k, j}, \qquad 0 \le i, j < N$$

若直接为每个输出元素 $(i, j)$ 分配一个线程，且不使用 Shared Memory，直接从全局显存（HBM）读取 `a[i, k]` 与 `b[k, j]`：

1. **计算量（FLOPs）**：每个输出元素执行 $N$ 次乘法与 $N$ 次加法（$N$ 次 FMA），全矩阵共 $2 N^3$ FLOPs。
2. **HBM 访存量（Bytes）**：每个线程读取 $N$ 个 $A$ 元素和 $N$ 个 $B$ 元素，并写回 $1$ 个 $C$ 元素。全矩阵 $N^2$ 个线程共触发：
   $$Q_{\text{naive}} = 4 \cdot \left(2 N^3 + N^2\right)\ \text{Bytes}$$
3. **朴素算术强度（Arithmetic Intensity）**：
   $$\text{AI}_{\text{naive}} = \frac{2 N^3}{4 (2 N^3 + N^2)} = \frac{1}{4 \left(1 + \frac{1}{2N}\right)} < 0.25\ \text{FLOP/B}$$

现代 GPU 的 FP32 算力与 HBM 带宽之比（Roofline 拐点 / Ridge Point）通常在 $15\text{–}35\ \text{FLOP/B}$（Tensor Core 甚至超过 $200\ \text{FLOP/B}$）。朴素 GEMM 仅有 $0.25\ \text{FLOP/B}$，超过 $98\%$ 的时间都在等待 HBM 延迟。根本原因在于**严重的全局显存重复读取**：矩阵 $A$ 的每一个元素 $A_{i, k}$ 被第 $i$ 行的全部 $N$ 个线程各自独立从 HBM 读了 $N$ 次；矩阵 $B$ 的每一个元素 $B_{k, j}$ 同样被第 $j$ 列的全部 $N$ 个线程重复读了 $N$ 次。

---

### 2. 分块矩阵乘法的代数推导（沿公共维 $k$ 切分）

设线程块边长为 $T = \text{TPB}$，网格尺寸为 $G = \lceil N / T \rceil$。将输出矩阵 $C$ 划分为 $G \times G$ 个大小为 $T \times T$ 的输出子块，由 Block $(b_x, b_y)$ 负责计算第 $(b_x, b_y)$ 块。

对于 Block $(b_x, b_y)$ 内局部坐标为 $(t_x, t_y) = (\text{local\_i}, \text{local\_j})$ 的线程，其负责的全局输出坐标为：

$$i = b_x T + t_x, \qquad j = b_y T + t_y$$

现在将内积求和指标 $k \in \{0, 1, \dots, N - 1\}$ 按步长 $T$ 做带余分解：令滑窗轮次索引 $p \in \{0, 1, \dots, P - 1\}$，其中总轮数

$$P = \left\lceil \frac{N}{T} \right\rceil = \left\lfloor \frac{N + T - 1}{T} \right\rfloor$$

每轮的窗口起点为 $s = p \cdot T \in \{0, T, 2T, \dots, (P - 1)T\}$，窗口内偏移为 $t_k \in \{0, 1, \dots, T - 1\}$，则任意 $k = s + t_k$。将求和拆分为外层跨 Tile 求和与内层 Tile 内求和：

<div class="formula-card">

<div class="box-label">核心推导：分块滑窗内积分解</div>

$$\begin{aligned}
C_{i, j} &= \sum_{k=0}^{N-1} A_{i, k} \, B_{k, j} \\
&= \sum_{p=0}^{P-1} \sum_{t_k = 0}^{\min(T,\, N - pT) - 1} A_{i,\; pT + t_k} \, B_{pT + t_k,\; j} \\
&= \sum_{\substack{s \in \{0, T, \dots, (P-1)T\}}} \underbrace{\left( \sum_{\substack{t_k = 0 \\ s + t_k < N}}^{T - 1} A_{\text{sh}}^{(p)}[t_x, t_k] \cdot B_{\text{sh}}^{(p)}[t_k, t_y] \right)}_{\text{第 } p \text{ 轮片上共享内存部分内积}}
\end{aligned}$$

用分块矩阵记号重写，Block $(b_x, b_y)$ 计算的输出子块满足：

$$C^{(b_x, b_y)} = \sum_{p=0}^{P-1} A^{(b_x, p)} \, B^{(p, b_y)}$$

其中 $A^{(b_x, p)}$ 覆盖全局区域 $[b_x T, (b_x + 1)T) \times [pT, (p + 1)T)$，$B^{(p, b_y)}$ 覆盖全局区域 $[pT, (p + 1)T) \times [b_y T, (b_y + 1)T)$。

</div>

这一代数恒等式直接决定了核函数的两层结构：
- **外层循环（沿 `s = 0, TPB, 2*TPB, ...`）**：在第 $p$ 轮迭代中，块内全部 $T^2$ 个线程协作，将全局子块 $A^{(b_x, p)}$ 与 $B^{(p, b_y)}$ 各搬运一次到片上共享内存 `a_shared` 与 `b_shared` 中。
- **内层循环（沿 `k = 0 .. TPB - 1`）**：每个线程只从低延迟的 Shared Memory 中读取自己所需的第 `local_i` 行与第 `local_j` 列，完成长度为 $T$ 的部分乘积累加到私有寄存器变量 `acc` 中。

---

### 3. 双坐标系协作搬运与非对齐边界裁剪

在每一轮滑窗起点 $s$ 上，线程块内共有 $T \times T$ 个线程，恰好与 `a_shared` 和 `b_shared` 的 $T \times T$ 个槽位一一对应。因此每个线程 `(local_i, local_j)` 在每轮只需负责**搬运 1 个 `a` 元素与 1 个 `b` 元素**：

| 片上缓存目标槽位 | 全局显存来源地址 | 固定轴（由 Block 决定） | 滑动轴（随 `s` 推进） | 越界 Guard 条件 |
| :--- | :--- | :--- | :--- | :--- |
| `a_shared[local_i, local_j]` | `a[i, s + local_j]` | 行坐标 $i = b_x T + \text{local\_i}$ | 列坐标 $s + \text{local\_j}$ | `i < size and s + local_j < size` |
| `b_shared[local_i, local_j]` | `b[s + local_i, j]` | 列坐标 $j = b_y T + \text{local\_j}$ | 行坐标 $s + \text{local\_i}$ | `s + local_i < size and j < size` |

注意两个关键细节：

1. **搬运坐标与输出坐标解耦**：即使某个线程的输出坐标 $(i, j)$ 越界（例如 `i < size` 但 `j >= size`），它对 `a_shared` 的搬运条件 `i < size and s + local_j < size` 仍然可能成立！因为 `a_shared` 中的这一槽位会被同一行中 `j' < size` 的有效线程读取。因此**绝不能**用外层 `if i < size and j < size:` 包裹整个搬运逻辑，必须为 `a_shared` 和 `b_shared` 各自编写独立的 Guard。
2. **越界槽位零填充（Zero Padding）**：当搬运 Guard 不成立时，显式写入 `0.0`（`a_shared[local_i, local_j] = 0.0` / `b_shared[local_i, local_j] = 0.0`）。这样做可以彻底避免真实 GPU 上读取未初始化 Shared Memory 导致的 `NaN` 污染或上一轮残留值泄漏。

#### Test 2（`SIZE = 8`, `TPB = 3`）三轮滑窗全过程追踪

以 `Block (0, 0)`（覆盖全局 $i \in \{0,1,2\}, j \in \{0,1,2\}$）与尾块 `Block (2, 2)`（覆盖全局 $i \in \{6,7,\mathbf{8}\}, j \in \{6,7,\mathbf{8}\}$）为例，逐轮追踪三轮迭代：

| 滑窗轮次 | 起点 `s` | `Block (0, 0)` 载入的 `a` 子块 | `Block (0, 0)` 载入的 `b` 子块 | 有效内积 `k` 范围 | `Block (0, 0)` 线程 `(0, 0)` 累计 Global Reads | `Block (2, 2)` 有效载入说明 |
| :---: | :---: | :--- | :--- | :---: | :---: | :--- |
| **第 1 轮** | `0` | `a[0:3, 0:3]`（满 $3\times 3$） | `b[0:3, 0:3]`（满 $3\times 3$） | `0, 1, 2`（全局 `0, 1, 2`） | `2`（1 读 `a` + 1 读 `b`） | `a[6:8, 0:3]`（$2\times 3$），`b[0:3, 6:8]`（$3\times 2$），其余填 `0.0` |
| **第 2 轮** | `3` | `a[0:3, 3:6]`（满 $3\times 3$） | `b[3:6, 0:3]`（满 $3\times 3$） | `0, 1, 2`（全局 `3, 4, 5`） | `4`（累计 2 读 `a` + 2 读 `b`） | `a[6:8, 3:6]`（$2\times 3$），`b[3:6, 6:8]`（$3\times 2$），其余填 `0.0` |
| **第 3 轮** | `6` | `a[0:3, 6:8]`（$3\times 2$，末列填 `0.0`） | `b[6:8, 0:3]`（$2\times 3$，末行填 `0.0`） | `0, 1`（全局 `6, 7`） | **`6`**（累计 3 读 `a` + 3 读 `b`） | `a[6:8, 6:8]`（$2\times 2$），`b[6:8, 6:8]`（$2\times 2$），其余填 `0.0` |

以 `out[0, 0]` 为例做数值抽检：$A_{0, k} = k$，$B_{k, 0} = k$，三轮部分和分别为：
- `s = 0`：$0^2 + 1^2 + 2^2 = 5$
- `s = 3`：$3^2 + 4^2 + 5^2 = 50$（累计 $55$）
- `s = 6`：$6^2 + 7^2 = 85$（累计 $140 = \frac{7 \times 8 \times 15}{6}$）

线程 `(0, 0)` 在全部三轮中恰好发起 **6 次 Global Reads**（读取 `a[0,0], b[0,0]`、`a[0,3], b[3,0]`、`a[0,6], b[6,0]`），其余 10 个内积所需操作数全部由块内其他线程搬入 Shared Memory 后复用！

---

### 4. 访存压缩倍率、算术强度与 SMEM 容量权衡

当矩阵边长 $N$ 可被分块边长 $T$ 整除时（一般情形只需将 $N / T$ 替换为 $\lceil N / T \rceil$），逐项计算全网格访存指标：

1. **单线程 Global Reads**：每轮加载 $2$ 个元素，共 $N / T$ 轮：
   $$R_{\text{thread}} = \frac{2N}{T} \quad \left(\text{一般情形：} 2 \left\lceil \frac{N}{T} \right\rceil\right)$$
   对照本题 Test 2（$N = 8, T = 3$）：朴素算法需 $2 \times 8 = 16$ 次，分块算法仅需 $2 \times \lceil 8 / 3 \rceil = 6$ 次，直接缩减 $2.67\times$。
2. **全网格 HBM 读取量（FP32）**：共有 $(N / T)^2$ 个 Block，每个 Block 执行 $N / T$ 轮，每轮全块读取 $2 T^2$ 个 FP32 元素（每元素 4 字节）：
   $$Q_{\text{tiled}}^{\text{read}} = \left(\frac{N}{T}\right)^2 \cdot \left(\frac{N}{T}\right) \cdot \left(2 T^2 \cdot 4\right) = \frac{8 N^3}{T}\ \text{Bytes} = \frac{1}{T} \, Q_{\text{naive}}^{\text{read}}$$
   **每个加载到 Shared Memory 中的元素被块内 $T$ 个线程各复用 1 次，HBM 全局读取总量严格缩减为朴素实现的 $1 / T$。**
3. **分块算术强度（Arithmetic Intensity）**：忽略仅占 $O(N^2)$ 的最终写回量，只计主项读取量：
   $$\text{AI}_{\text{tiled}} = \frac{2 N^3}{8 N^3 / T} = \frac{T}{4}\ \text{FLOP/B}$$
   可见分块 GEMM 的算术强度与 $N$ 无关，线性正比于分块边长 $T$。
4. **每块 Shared Memory 占用（FP32）**：
   $$\text{SMEM}_{\text{block}} = 2 \cdot T^2 \cdot 4 = 8 T^2\ \text{Bytes}$$
   随着 $T$ 增大，HBM 流量按 $O(1/T)$ 下降，但每块共享内存与线程数按 $O(T^2)$ 平方增长，同时受限于单 Block 最多 1024 个线程（$T \le 32$）以及单个 SM 上静态 Shared Memory 容量上限（通常 48 KiB–100 KiB），过大的 $T$ 会降低活跃 Block 占用率（Occupancy）。

---

## 交互实验：探索分块尺寸与 HBM 带宽缩减规律

使用下方交互计算器，验证矩阵规模 $N$ 与分块边长 `TILE (TPB)` 对 HBM 读取量、Shared Memory 容量占用以及算术强度的定量影响：

**动手提示**：
1. 固定 `矩阵尺寸 N = 1024`，将 `分块尺寸 TILE (TPB)` 从 `4` 逐步拖到 `32` 再到 `64`：观察 `分块 HBM 读取量` 如何从 `2.15 GB` 锐减至 `0.27 GB`（`32×` 缩减）与 `0.13 GB`（`64×` 缩减），同时 `分块算术强度` 严格按 $T / 4$ 从 `1.0 FLOP/B` 线性跃升至 `16.0 FLOP/B`。
2. 观察 `每块 SMEM 占用 (FP32)` 的二次方增长：当 `TILE = 32` 时仅占 `8.0 KiB`（每块 $32 \times 32 = 1024$ 线程，恰好触及 NVIDIA GPU 单 Block 线程上限）；当 `TILE = 64` 时飙升至 `32.0 KiB`，且 $64 \times 64 = 4096$ 已超单块线程上限——这解释了为什么生产级内核在 `TILE = 64/128` 时必须采用**寄存器分块**（每线程计算多个输出元素）而非 1 线程 1 元素。
3. 固定 `TILE = 32`，拖动 `N` 从 `512` 增至 `4096`：观察读取总量按 $N^3$ 暴增，但**分块算术强度恒定为 `8.0 FLOP/B`**，验证 $\text{AI}_{\text{tiled}} = T / 4$ 与 $N$ 无关的渐近结论。

<div data-widget="pz-tiled-matmul"></div>

---

### 5. 为什么滑窗循环内必须放置两道 `cuda.syncthreads()`？

这是 Tiled GEMM 最核心的并发正确性证明。同一个线程块内的多个 Warp 由 SM 调度器**异步独立执行**，硬件不保证任何两个 Warp 处于相同的循环进度。在 `for s in range(0, size, TPB):` 循环体内，共享内存 `a_shared`、`b_shared` 被全部线程反复读写，存在两类截然不同的数据冒险（Data Hazard）：

| 同步屏障位置 | 消除的冒险类型 | 若缺失该屏障的确定性故障时序 |
| :--- | :--- | :--- |
| **第 1 道 `cuda.syncthreads()`**（全局载入完成后、内层 `k` 循环前） | **RAW（Read-After-Write，写后读冒险）** | Warp 0 写完自己负责的槽位后立即进入 `for k in range(TPB)` 读取同一行的 `a_shared[li, k]`，但负责写入该槽位的 Warp 1 尚未完成 HBM 载入，导致 Warp 0 读到未初始化垃圾值或上一轮旧数据 |
| **第 2 道 `cuda.syncthreads()`**（内层 `k` 循环完成后、下一轮 `s` 载入前） | **WAR（Write-After-Read，读后写冒险）** | Warp 0 率先算完第 $p$ 轮的部分内积，直接跨入第 $p + 1$ 轮并向 `a_shared[li, lj]` 写入新 Tile 数据；而 Warp 1 仍在执行第 $p$ 轮的 `k` 循环，读到的第 $p$ 轮数据已被第 $p + 1$ 轮覆盖篡改 |

<div class="takeaway">

**为什么 Test 1 掩盖不了缺失第 2 道屏障的 Bug？**

在 Test 1（`SIZE = 2, TPB = 3`）中，外层循环 `for s in range(0, 2, 3)` 只执行 **1 轮**（`s = 0`），不存在下一轮对 `a_shared` / `b_shared` 的覆盖写回，因此漏写第 2 道 `cuda.syncthreads()` 在 Test 1 中不会暴露任何错误。一旦进入 Test 2（`SIZE = 8`，共 3 轮）或在真实 GPU 上面对多 Warp 调度（例如 `TPB = 16` 有 8 个 Warp、`TPB = 32` 有 32 个 Warp），缺失第 2 道屏障将立刻触发 WAR 竞争，导致矩阵乘结果出现随机且不可复现的数值损坏。同时在 `lib.py` 的符号追踪机制中，第 2 道 `syncthreads()` 也负责将当前轮的共享内存写入提交到时间步快照。

</div>

此外，**两道 `cuda.syncthreads()` 必须严格位于所有线程无条件到达的统一控制流路径上**。若错误地写成：

```python
if i < size and j < size:
    for s in range(0, size, TPB):
        ...
        cuda.syncthreads()  # 致命错误：尾块越界线程永远不会到达此处！
```

在 Test 2 的 `Block (2, 2)` 中，有 5 个线程满足 `i >= 8` 或 `j >= 8`，它们直接跳过 `if` 块提前退出，而其余 4 个活跃线程在屏障处无限等待这 5 个已退出的线程，造成**硬件级永久死锁（Deadlock）**。正确的做法是让全部线程共同进入 `for s in range(0, size, TPB):` 循环并共同执行两道屏障，仅把全局内存读写和累加保护在各自的 `if` Guard 内部。

---

## 进阶硬件洞察：从教学 Tiled GEMM 到生产级库

掌握本题的 2D 分块框架后，理解工业界 cuBLAS / CUTLASS / Triton GEMM 内核只需再跨越三层硬件优化：

1. **Warp 合并访存与维度绑定**：
   `GPU-Puzzles` 的起始代码将 `i` 绑定到 `.x`、`j` 绑定到 `.y`。在真实行主序 C/PyTorch 张量中，同 Warp 相邻线程沿 `threadIdx.x` 递增，应将 `threadIdx.x` 映射到**列维（最内层连续维 `col`）**、`threadIdx.y` 映射到**行维（`row`）**，从而使 `a[row, s + tx]` 和 `b[s + ty, col]` 的全局加载全部合并为单次 128 B 缓存行事务。
2. **Shared Memory Bank Conflict 与 Padding**：
   NVIDIA GPU 的 Shared Memory 划分为 32 个宽度为 4 B 的存储体（Bank）。当 `TPB = 32` 且声明 `shared[(32, 32)]` 时，同一列 `b_shared[k, col]` 中所有元素落在同一列地址，按列访问 `a_shared` 若跨步为 32 的倍数会触发 **32-way Bank Conflict**。经典工程解法是声明 `cuda.shared.array((TPB, TPB + 1), numba.float32)`，额外增加 1 列 Padding 错开行步长，使同列元素均匀分散到 32 个不同 Bank。
3. **从线程级 Shared Memory 分块到 Register Tiling 与 Tensor Core**：
   本题每个线程只算 1 个输出元素，每次 FMA（2 FLOPs）需执行 2 次 Shared Memory 读取（8 B），在 `TPB = 32` 下虽然解除了 HBM 瓶颈，却会撞上 Shared Memory 带宽墙。生产级 CUDA 内核会进一步引入 **2D Register Tiling（Thread Coarsening）**，让每个线程在寄存器中维护一个 $8 \times 8$ 的输出子块，每次从 Shared Memory 读取 $8 + 8 = 16$ 个标量即可执行 $8 \times 8 = 64$ 次 FMA（复用率再放大 $4\times$），再配合双缓冲流水（`cp.async`）隐藏访存延迟。而在块级抽象中，[Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/) 通过 `tl.dot(a_tile, b_tile)` 直接将上述 Shared Memory 排布、Bank Conflict 规避与 Tensor Core MMA 指令交由编译器自动生成。

| 维度 | GPU Puzzle 14（CUDA 线程级手写） | Triton Puzzle 11（块级编译抽象） |
| :--- | :--- | :--- |
| 编程粒度 | 单线程标量坐标 `(i, j)` 与 `(local_i, local_j)` | 单 Program 负责 `(B0, B1)` 整块张量 |
| 共享内存管理 | 手动声明 `a_shared, b_shared` 与协作搬运 | 编译器自动在 SRAM/寄存器间调度加载 |
| 同步屏障 | 必须手写双 `cuda.syncthreads()` 防 RAW/WAR | 块内同步由 Triton 编译器自动插入 |
| 核心计算原语 | 手写标量 `for k in range(TPB): acc += ...` | 单条 `acc += tl.dot(x_tile, y_tile)` 映射 Tensor Core |
| 边界处理 | 搬运 Guard + 零填充 + 写回 Guard | `tl.load(..., mask=..., other=0.0)` + `tl.store(..., mask=...)` |

---

## 完整参考题解与逐行剖析

建议先按上游提示分两步完成：第一步只考虑单块情形通过 Test 1；第二步引入外层滑窗循环与双屏障同时通过 Test 1 与 Test 2，确认 `Score (Max Per Thread)` 中 Test 2 的 `Global Reads` 严格等于 `6`，再展开对照参考题解。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 阶段一：单块原型（仅适用于 $N \le \text{TPB}$ 的 Test 1）

按照题目提示，先假设整个矩阵能装进单个 `TPB × TPB` 共享内存块中，只需搬运 1 轮、同步 1 次：

```python
def mm_oneblock_simple(cuda):
    def call(out, a, b, size: int) -> None:
        a_shared = cuda.shared.array((TPB, TPB), numba.float32)
        b_shared = cuda.shared.array((TPB, TPB), numba.float32)

        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y

        if i < size and j < size:
            a_shared[local_i, local_j] = a[i, j]
            b_shared[local_i, local_j] = b[i, j]
        cuda.syncthreads()

        if i < size and j < size:
            acc = 0.0
            for k in range(size):
                acc += a_shared[local_i, k] * b_shared[k, local_j]
            out[i, j] = acc

    return call
```

当矩阵扩大到 `SIZE = 8 > TPB = 3` 时，单块缓存只能容纳 $3 \times 3$ 元素，必须把上述单次搬运升级为沿公共维 `k` 的多轮滑窗累加。

---

### 阶段二：完整验证题解（同时通过 Test 1 与 Test 2，Hard Case 严格 6 次 Global Reads）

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

        acc = 0.0
        for s in range(0, size, TPB):
            if i < size and s + local_j < size:
                a_shared[local_i, local_j] = a[i, s + local_j]
            else:
                a_shared[local_i, local_j] = 0.0

            if s + local_i < size and j < size:
                b_shared[local_i, local_j] = b[s + local_i, j]
            else:
                b_shared[local_i, local_j] = 0.0

            cuda.syncthreads()

            if i < size and j < size:
                for k in range(TPB):
                    if s + k < size:
                        acc += a_shared[local_i, k] * b_shared[k, local_j]

            cuda.syncthreads()

        if i < size and j < size:
            out[i, j] = acc

    return call
```

### 逐行机制剖析

1. **`acc = 0.0`**
   在线程私有寄存器中初始化部分内积累加器。整个滑窗循环的所有乘加运算全部在寄存器内完成，完全避免对全局内存 `out[i, j]` 反复执行读-改-写。
2. **`for s in range(0, size, TPB):`**
   沿矩阵乘法的公共规约维（`a` 的列维、`b` 的行维）以步长 `TPB = 3` 滑动窗口。
   - 在 Test 1（`size = 2`）下：`s` 取 `[0]`，共 1 轮。
   - 在 Test 2（`size = 8`）下：`s` 取 `[0, 3, 6]`，共 3 轮。
   注意块内所有线程（含越界线程）循环次数完全一致，确保不会发生控制流分歧导致屏障失配。
3. **`a_shared[local_i, local_j] = a[i, s + local_j]` 与独立 Guard + 零填充**
   当前线程将全局子块 $A^{(b_x, s/T)}$ 中对应 `(local_i, local_j)` 的元素搬入共享内存。Guard 条件 `i < size and s + local_j < size` 与 `j` 完全无关；越界槽位显式写 `0.0`，防止残留上一轮数据或未初始化值。
4. **`b_shared[local_i, local_j] = b[s + local_i, j]` 与独立 Guard + 零填充**
   对称地将全局子块 $B^{(s/T, b_y)}$ 中对应槽位搬入共享内存，Guard 条件 `s + local_i < size and j < size` 与 `i` 完全无关。
5. **第 1 道 `cuda.syncthreads()`**
   消除 **RAW 冒险**：强制等待本块内全部 9 个线程把当前轮的 `a_shared` 与 `b_shared` 写入完毕，然后才允许任何线程读取他人搬运的数据。
6. **`if i < size and j < size:` + `for k in range(TPB): if s + k < size: acc += a_shared[local_i, k] * b_shared[k, local_j]`**
   - 外层 `if i < size and j < size:` 仅保护计算本身（不包裹屏障），避免无效输出线程做无意义的共享内存读取。
   - 内层 `for k in range(TPB):` 配合 `if s + k < size:` 精确执行当前窗口内的有效乘积累加：在 Test 1 中仅执行 `k = 0, 1`（4 次 Shared Reads），在 Test 2 的末轮 `s = 6` 中仅执行 `k = 0, 1`（总计 16 次 Shared Reads）。
   - **工程变体对比**：在真实 CUDA C++ / Numba 生产内核中，由于前面已经做了 `else: ... = 0.0` 零填充，去掉 `if s + k < size:` 直接无分支跑满 `for k in range(TPB):`（依赖 $0 \times 0 = 0$）可以完全消除内层循环分支判断，方便编译器展开指令；其代价仅是在尾块末轮多执行 2 次零值 Shared Reads（在 `lib.py` 中会显示为 Test 1 `Shared Reads = 6`、Test 2 `Shared Reads = 18`，且符号追踪会绘制指向未写入缓存槽的空连线）。上面给出的版本同时保留零填充与 `s + k < size` 守卫，兼顾硬件安全性与 `lib.py` 精确追踪得分。
7. **第 2 道 `cuda.syncthreads()`**
   消除 **WAR 冒险**：强制等待本块所有线程完成当前轮 `k` 循环对 `a_shared`、`b_shared` 的全部读取，再进入下一轮 `s + TPB` 覆写这两块共享内存。
8. **`if i < size and j < size: out[i, j] = acc`**
   全部滑窗轮次结束后，仅由合法输出坐标线程将寄存器累加结果一次性写回全局显存，总计恰好 **1 次 Global Write**。

### 访存得分与朴素基线对照

| 指标（`Block 0 0` Max Per Thread） | Test 1 朴素基线 | Test 1 分块题解 | Test 2 朴素基线 | Test 2 分块题解 |
| :--- | :---: | :---: | :---: | :---: |
| **Global Reads** | `4` | **`2`**（$-50\%$） | `16` | **`6`**（$-62.5\%$） |
| **Global Writes** | `1` | `1` | `1` | `1` |
| **Shared Reads** | `0` | `4` | `0` | `16` |
| **Shared Writes** | `0` | `2` | `0` | `6` |

</details>

---

## 常见错误、陷阱与工程排查清单

Tiled GEMM 的 Bug 极具隐蔽性——很多错误在 `SIZE = 2`（单块、单轮）或对称输入矩阵上能侥幸通过，但一到多块大矩阵或真实多 Warp GPU 上就会立刻崩溃或产生静默错误。

| 错误类型 | 典型错误代码 | 底层后果与症状 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. 漏写第 2 道 `syncthreads()`** | 循环末尾不调用第二次 `cuda.syncthreads()` | 引发 **WAR 竞争**：快 Warp 进入下一轮 `s` 覆写 `a_shared`/`b_shared`，破坏慢 Warp 当前轮的内积读取；Test 1 因只有 1 轮会侥幸通过，Test 2 与真实 GPU 必错 | 循环内必须成对使用两道 `cuda.syncthreads()`：搬运后一道防 RAW，计算后一道防 WAR |
| **2. 把 `syncthreads()` 放进越界 Guard 内** | `if i < size and j < size:` 包裹整个 `for s` 循环 | Test 2 尾块（如 `Block 2 2`）中 `i >= 8` 或 `j >= 8` 的线程跳过屏障提前退出，其余线程永久挂起（**Deadlock**），且还会漏搬运同块有效线程需要的 `a`/`b` 元素 | 所有线程无条件进入 `for s` 并共同到达两道屏障；仅将全局读写与累加放入独立 Guard |
| **3. 既未零填充又漏掉 `s + k < size`** | 搬运越界时不写 `0.0`，且内层直接 `for k in range(TPB)` | 末轮 `s = 6` 时，`k = 2` 对应的 `a_shared[li, 2]` 与 `b_shared[2, lj]` 残留第 2 轮（`s = 3`）的旧值，被错误累加进最终结果，造成全矩阵所有元素偏大 | 搬运越界分支显式写 `0.0`，并建议在 `lib.py` 中配合 `if s + k < size:` |
| **4. 滑动维与局部坐标错配** | 写成 `a[i, s + local_i]` 或 `b[s + local_j, j]` | 对 `a` 来说同一行内不同列线程反复读同一列元素，导致 `a_shared` 载入转置后的错误切片；因为本题 `inp2 = inp1.T` 具有对称性，部分对称位置可能掩盖错误但非对角元素出错 | 牢记**槽位下标与滑动轴对齐**：`a_shared[local_i, local_j] ← a[i, s + local_j]`，`b_shared[local_i, local_j] ← b[s + local_i, j]` |
| **5. 共享内存误用全局下标** | `a_shared[i, j] = a[i, s + local_j]` | `Block 0 0` 外所有块的全局坐标 `i >= 3` 或 `j >= 3` 超出 `(3, 3)` 静态共享内存范围，触发 `IndexError` / 非法共享内存访问 | Shared Memory 是块内私有空间，下标永远只能使用 `local_i, local_j, k ∈ [0, TPB)` |
| **6. 直接向 `out[i, j]` 累加** | 省去 `acc`，每轮写 `out[i, j] += a_shared[...] * b_shared[...]` | 将单次 Global Write 恶化为 $N$ 次全局内存读-改-写，严重拉高 `Global Reads / Writes` 计数并摧毁带宽优势 | 使用标量局部变量 `acc = 0.0` 在寄存器中累加，循环结束后一次性写回 `out[i, j] = acc` |

---

## 工程自检问答

{% details 自检 1：如果将 Test 2 的矩阵规模扩大为 N = 1024、分块尺寸设为 TPB = 32，单个线程需要执行多少次 Global Reads？与朴素矩阵乘法相比，全网格的 HBM 读取总字节数（FP32）各是多少？ %}

1. **滑窗轮数与单线程 Global Reads**：
   $$P = \left\lceil \frac{1024}{32} \right\rceil = 32\ \text{轮}$$
   每轮每个线程各读取 1 个 `a` 元素与 1 个 `b` 元素，因此单线程总计：
   $$R_{\text{thread}} = 2 \times 32 = 64\ \text{次 Global Reads}$$
   （朴素实现单线程需 $2 \times 1024 = 2048$ 次，严格缩减 $32\times$。）
2. **全网格 HBM 读取总字节数（FP32，每元素 4 B）**：
   - **朴素实现**：
     $$Q_{\text{naive}}^{\text{read}} = 2 \times 1024^3 \times 4\ \text{B} = 8 \times 1024^3\ \text{B} = 8\ \text{GiB} \approx 8.59\ \text{GB}$$
   - **分块实现（`TPB = 32`）**：
     $$Q_{\text{tiled}}^{\text{read}} = \frac{8\ \text{GiB}}{32} = 256\ \text{MiB} \approx 0.27\ \text{GB}$$
   （可以在上方交互计算器中将 `N = 1024`、`TILE = 32` 对照核验数值！）

{% enddetails %}

{% details 自检 2：在 Test 2（SIZE = 8, TPB = 3, Grid = Coord(3, 3)）中，Block (1, 2) 负责输出矩阵的哪一块区域？该块内是否存在输出越界但仍必须从全局显存加载数据的线程？请举例说明。 %}

1. **`Block (1, 2)` 覆盖的全局坐标范围**：
   - 行坐标 $i = 1 \times 3 + \text{local\_i} \in \{3, 4, 5\}$（全部 `< 8`，无行越界）。
   - 列坐标 $j = 2 \times 3 + \text{local\_j} \in \{6, 7, \mathbf{8}\}$（`local_j = 2` 时 $j = 8$ 越界）。
   - 因此该块负责计算输出子块 `out[3:6, 6:8]`（共 $3 \times 2 = 6$ 个有效输出元素）。
2. **输出越界但仍必须参与全局加载的线程**：
   **存在！** 以线程 `(local_i = 0, local_j = 2)` 为例，其全局输出坐标为 `(i = 3, j = 8)`，因 $j = 8 \ge 8$ 属于输出越界线程，最终不会写入 `out`。但在滑窗第 1 轮（`s = 0`）和第 2 轮（`s = 3`）中：
   - 搬运 `a_shared[0, 2]` 的条件是 `i < 8 and s + local_j < 8`：在 `s = 0` 时为 `3 < 8 and 2 < 8`（**成立**），必须负责加载 `a[3, 2]`；在 `s = 3` 时为 `3 < 8 and 5 < 8`（**成立**），必须负责加载 `a[3, 5]`！
   - 若错误地用 `if i < size and j < size:` 拦截了该线程，`a_shared[0, 2]` 将丢失 `a[3, 2]` 与 `a[3, 5]`，直接导致同块有效线程 `(0, 0)` 与 `(0, 1)` 计算 `out[3, 6]`、`out[3, 7]` 时结果错误。

{% enddetails %}

{% details 自检 3：为什么在单块 1 线程 1 元素的设定下，不能通过把 TPB 无限增大到 128 来获得 128× 的 HBM 带宽缩减？请从硬件约束量化说明。 %}

将 `TPB` 增至 $128$ 会同时触犯两道硬性硬件墙：

1. **单 Block 最大线程数上限**：NVIDIA GPU 单个 Thread Block 最多允许 **1024 个线程**。2D 正方形块满足 $T^2 \le 1024 \implies T \le 32$；`TPB = 128` 需要 $128^2 = 16384$ 个线程，核函数直接无法启动（`cudaErrorInvalidConfiguration`）。
2. **SM Shared Memory 容量上限**：FP32 下每块需占用 $8 T^2$ 字节。当 $T = 128$ 时，单块就需要 $8 \times 128^2 = 131072\ \text{B} = 128\ \text{KiB}$ 的共享内存，已超过大多数 GPU 单个 SM 的默认静态 Shared Memory 配额（48 KiB），即便通过动态扩展勉强容纳也只能常驻 1 个 Block，导致 Occupancy 暴跌无法隐藏访存延迟。

突破 $T = 32$ 的工程正道是 **Thread Coarsening（寄存器分块）**：保持单块线程数在 128–256（例如 $16 \times 16$），让每个线程在寄存器中负责计算一个 $8 \times 8$ 的输出微块（Micro-tile），从而在线程数合规的前提下支撑 $128 \times 128$ 的 Shared Memory 分块尺寸。

{% enddetails %}

---

## 知识衔接

- **上一步回顾**：[GPU Puzzle 13：Axis Sum（批处理二维轴规约）](../gpu-p13-axis-sum/) 与 [GPU Puzzle 10：Dot Product（共享内存向量点积）](../gpu-p10-dot-product/)——从单向量内积与批量轴规约，自然过渡到矩阵乘法的批量行列内积与二维数据复用。
- **双轨对照（Triton 块级实现）**：[Triton Puzzle 11：Matrix Multiplication（3D 批处理矩阵乘）](../triton-p11-matmul/)——看同一套分块滑窗思想如何在 Triton 中化简为 `for k in range(0, MID, B_MID)` 与单条 Tensor Core 原语 `tl.dot`，并进一步延伸到 [Triton Puzzle 12：Quantized Matrix Mult（W4A16 量化矩阵乘）](../triton-p12-quant-matmul/)。
- **开启 Triton 轨道**：如果你是按顺序完成全部 14 道 CUDA GPU Puzzles，下一步即可无缝进入 [Triton Puzzle 1：Constant Add](../triton-p01-const-add/)，体验从标量线程级向块级 SPMD 的范式跃迁。
