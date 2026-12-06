---
title: GPU Puzzle 4：Map 2D（二维张量线程索引）
---

本节将 [GPU Puzzle 3：Guards](../gpu-p03-guards/) 中的一维越界保护推广到二维张量：单线程块不再是一条一维线程线，而是由 `(cuda.threadIdx.x, cuda.threadIdx.y)` 构成的二维线程网格，核函数必须同时在两个坐标轴上施加越界守卫，防止空闲线程访问非法显存或触发行主序地址混叠。

## 问题规约、张量形状与原版数据流图

上游题目要求如下：实现一个 GPU 核函数，将二维方阵 `a` 的每个位置加 10 后写入输出矩阵 `out`；输入 `a` 为二维方阵，且启动的线程总数大于矩阵元素总数。

数学规约（复用自 [GPU Puzzle 1：Map](../gpu-p01-map/) 的 `map_spec`）为：

$$\text{out}[i, j] = a[i, j] + 10, \qquad \forall\, (i, j) \in \{0, 1, \dots, \text{size} - 1\}^2$$

下表汇总本题的张量规格、线程启动配置与测试预期：

| 规格项 | 符号 / 表达式 | 形状或配置值 | 数值内容与硬件语义 |
| :--- | :--- | :--- | :--- |
| **方阵边长** | `SIZE` / `size` | `2`（标量参数） | 通过 `args=[SIZE]` 显式传入核函数；CUDA 核内不查询 `a.shape` |
| **输入张量** | `a` | `(2, 2)` | `np.arange(4).reshape((2, 2))` $\implies \begin{bmatrix} 0 & 1 \\ 2 & 3 \end{bmatrix}$，驻留全局显存 |
| **输出张量** | `out` | `(2, 2)` | 初始全零矩阵 $\begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix}$，期望结果 $\begin{bmatrix} 10 & 11 \\ 12 & 13 \end{bmatrix}$ |
| **网格维度** | `blockspergrid` | `Coord(1, 1)`（默认） | 仅启动 1 个线程块 `Block (0, 0)` |
| **块内线程维度** | `threadsperblock` | `Coord(3, 3)` | 共 $3 \times 3 = 9$ 个线程，`threadIdx.x` 与 `threadIdx.y` 均取值 $\{0, 1, 2\}$ |
| **有效 / 屏蔽线程** | 有效区域 vs 越界区 | `4` 活跃 / `5` 屏蔽 | 仅左上 $2 \times 2$ 线程合法读写，右侧与底侧共 5 个线程必须静默退出 |

![GPU Puzzle 4（Map 2D）原版 Chalk 数据流初始图：顶部 3×3 彩色机器人矩阵表示 Coord(3, 3) 线程块中的 9 个独立 CUDA 线程，下方 Block 0 0 内并列展示 2×2 输入矩阵 a 与 2×2 输出矩阵 out；解题后仅 4 个合法线程建立从 a 到 out 的一一映射连线](/assets/images/gpu/gpu_puzzle_4_map_2d_c24_1.svg)

图解说明：

- **顶部 $3 \times 3$ 彩色机器人矩阵**：对应 `Coord(3, 3)` 中的 9 个线程。`lib.py` 按 `y` 为外层、`x` 为内层依次编号并着色（从左上 `(0, 0)` 的红色渐变至右下 `(2, 2)` 的蓝色）。
- **下方 `Block 0 0` 区域**：左侧为 $2 \times 2$ 输入矩阵 `a`，右侧为 $2 \times 2$ 输出矩阵 `out`。当前起始代码尚未填写计算逻辑，因此无连线；补全核函数后，左上角 4 个线程分别绘制一条从 `a[local_i, local_j]` 指向 `out[local_i, local_j]` 的同色有向边，其余 5 个越界线程不产生任何访存连线。

<div class="takeaway">

**本题通关硬指标（`problem.show()` 计分表）**：单线程最大访存开销为 **Global Reads = 1**、**Global Writes = 1**、**Shared Reads = 0**、**Shared Writes = 0**；全部 4 个输出元素与 `map_spec(a)` 误差在 `assert_allclose` 容差内，且 5 个越界线程零访存、零越界异常。

</div>

## 上游起始代码与测试脚手架

以下完整保留上游 Notebook（Cells 14、24、25）中的参考规范、起始核函数骨架与双模测试调用：

```python
def map_spec(a):
    return a + 10


def map_2D_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y
        # FILL ME IN (roughly 2 lines)

    return call


SIZE = 2
out = np.zeros((SIZE, SIZE))
a = np.arange(SIZE * SIZE).reshape((SIZE, SIZE))
problem = CudaProblem(
    "Map 2D", map_2D_test, [a], out, [SIZE], threadsperblock=Coord(3, 3), spec=map_spec
)
problem.show()
```

```python
problem.check()
```

脚手架关键细节：

1. **高阶工厂签名 `map_2D_test(cuda)`**：`problem.show()` 注入纯 Python 符号模拟器 `Cuda`，按 9 个线程坐标逐一追踪访存并渲染 SVG；`problem.check()` 注入真实 `numba.cuda`（或在无物理显卡时由 `NUMBA_ENABLE_CUDASIM=1` 接管）编译并校验数值。
2. **标量尺寸参数 `[SIZE]`**：`CudaProblem` 的第 5 个位置参数 `args=[SIZE]` 会解包并追加到核函数末尾，对应 `call(out, a, size)` 中的 `size`。
3. **未填代码时的基线输出**：`problem.show()` 打印全零访存计分表，`problem.check()` 输出：
   ```text
   Failed Tests.
   Yours: [[0. 0.]
    [0. 0.]]
   Spec : [[10 11]
    [12 13]]
   ```

## 硬件执行模型、二维寻址与数学推导

### 1. 二维线程块坐标与 Warp 线性化映射

CUDA 允许程序员以最多三维坐标 $(t_x, t_y, t_z)$ 组织线程块，但在流多处理器（SM）的硬件调度器内部，线程块的所有线程仍被扁平化为一维序列，按每 32 个连续线程划分成一个 Warp 以 SIMT 方式锁步发射指令。对于尺寸为 $(D_x, D_y) = (\text{blockDim}.x, \text{blockDim}.y)$ 的二维线程块，线程坐标集合为笛卡尔积：

$$\mathcal{T} = \{0, 1, \dots, D_x - 1\} \times \{0, 1, \dots, D_y - 1\}, \qquad |\mathcal{T}| = D_x \cdot D_y$$

硬件将二维坐标 $(t_x, t_y)$ 映射为块内一维线性线程号 $\text{tid}_{\text{flat}}$ 时，遵循 **$x$ 轴变化最快**的约定：

$$\text{tid}_{\text{flat}}(t_x, t_y) = t_y \cdot D_x + t_x$$

`upstream-gpu/lib.py` 中的 `Coord.enumerate()` 严格复刻了这一硬件遍历顺序（外层循环 `y`，内层循环 `x`）。将本题参数 $D_x = 3, D_y = 3, \text{size} = 2$ 代入，全部 9 个线程的执行轨迹如下表所示：

| 线性号 $\text{tid}_{\text{flat}}$ | `local_i` (`threadIdx.x`) | `local_j` (`threadIdx.y`) | `local_i < 2` | `local_j < 2` | 联合守卫结果 | 执行动作 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `0` | `0` | `True` | `True` | **通过** | `out[0, 0] = a[0, 0] + 10`（`0 → 10`） |
| `1` | `1` | `0` | `True` | `True` | **通过** | `out[1, 0] = a[1, 0] + 10`（`2 → 12`） |
| `2` | `2` | `0` | `False` | `True` | **屏蔽** | 跳过访存（$x$ 轴越界） |
| `3` | `0` | `1` | `True` | `True` | **通过** | `out[0, 1] = a[0, 1] + 10`（`1 → 11`） |
| `4` | `1` | `1` | `True` | `True` | **通过** | `out[1, 1] = a[1, 1] + 10`（`3 → 13`） |
| `5` | `2` | `1` | `False` | `True` | **屏蔽** | 跳过访存（$x$ 轴越界） |
| `6` | `0` | `2` | `True` | `False` | **屏蔽** | 跳过访存（$y$ 轴越界） |
| `7` | `1` | `2` | `True` | `False` | **屏蔽** | 跳过访存（$y$ 轴越界） |
| `8` | `2` | `2` | `False` | `False` | **屏蔽** | 跳过访存（双轴同时越界） |

### 2. 双维越界守卫与有效线程利用率推导

<div class="formula-card">
<div class="box-label">核心推导：二维边界守卫谓词与有效线程占比</div>

由于 CUDA 线程索引是非负无符号整数（$t_x \ge 0,\; t_y \ge 0$），二维张量形状 $(N_x, N_y)$ 对应的合法索引域为：

$$\mathcal{D} = \{0, 1, \dots, N_x - 1\} \times \{0, 1, \dots, N_y - 1\}$$

线程 $(t_x, t_y) \in \mathcal{D}$ 当且仅当两轴边界条件同时成立（逻辑与 $\land$）：

$$G(t_x, t_y) \iff (t_x < N_x) \land (t_y < N_y)$$

对于本题的方阵情形（$N_x = N_y = N = \text{size}$，$D_x = D_y = D$），有效线程占比由一维的线性衰减变为二维的**平方衰减**：

$$\eta_{1\text{D}} = \frac{N}{D}, \qquad \eta_{2\text{D}} = \frac{|\mathcal{D}|}{|\mathcal{T}|} = \frac{N^2}{D^2} = \left(\frac{N}{D}\right)^2$$

被守卫屏蔽的空闲线程数量为：

$$|\mathcal{T} \setminus \mathcal{D}| = D^2 - N^2 = (D - N)(D + N)$$

代入本题数值 $N = 2, D = 3$：

$$\eta_{2\text{D}} = \left(\frac{2}{3}\right)^2 = \frac{4}{9} \approx 44.4\%, \qquad |\mathcal{T} \setminus \mathcal{D}| = 3^2 - 2^2 = 5$$

</div>

从硬件执行角度看，由于 $D_x \cdot D_y = 9 \le 32$，全部 9 个线程落在同一个 Warp 中。当 Warp 执行到 `if local_i < size and local_j < size:` 时，硬件为每条通道（Lane）计算谓词位（Predicate Mask）：4 条活跃通道的谓词为 `1`，发射全局加载与写回指令；5 条越界通道的谓词为 `0`，在访存阶段被硬件掩码静默屏蔽，不向显存控制器发送任何事务。

下面通过交互式 Guard 检查器观察单轴边界截断机制，再将其推广到二维笛卡尔积：

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

**动手实验建议**：

1. 将**有效张量长度 N** 设为 `2`、**Block 内线程数 TPB** 设为 `4`，观察单轴条件下仅有 50% 的线程进入计算、其余线程标记为 `GUARD`；若在二维中双轴均按此比例溢出，有效利用率会从 $50\%$ 骤降至 $(50\%)^2 = 25\%$。
2. 逐步增大 `N` 直至 `N = TPB`（如 `N = 8, TPB = 8`），观察 `GUARD` 槽位归零、越界风险转为“恰好对齐”的临界状态；当 `N < TPB` 时，一旦缺少 Guard 即会触发越界写内存崩溃。

### 3. 行主序物理地址展开与合并访存分析

虽然 Python 和 Numba CUDA 允许直接写出二维下标 `a[r, c]`，但 GPU 全局显存（HBM）本质上是一段连续的一维字节地址空间。对于 C-contiguous（行主序，Row-Major）布局、形状为 $(M, N)$、单元素字节宽为 $w$ 的二维张量，逻辑坐标 $(r, c)$ 到物理字节地址的线性映射为：

$$\text{addr}(a[r, c]) = \text{base}_a + \bigl(r \cdot \text{stride}_0 + c \cdot \text{stride}_1\bigr) \cdot w = \text{base}_a + (r \cdot N + c) \cdot w$$

其中第 0 维（行）步长 $\text{stride}_0 = N$，第 1 维（列）步长 $\text{stride}_1 = 1$ 为内存连续维。将相邻两个 Warp 通道的增量 $\Delta t_x = 1$（固定 $t_y$ 不变）代入两种不同的坐标绑定方式，即可看出显著的硬件访存差异：

1. **绑定方式 A（Puzzle 4 起始代码约定：`local_i = threadIdx.x, local_j = threadIdx.y`，访问 `a[local_i, local_j]`）**：
   $$\Delta \text{addr}_{\Delta t_x = 1} = \bigl((t_x + 1) \cdot N + t_y\bigr) \cdot w - \bigl(t_x \cdot N + t_y\bigr) \cdot w = N \cdot w$$
   同一 Warp 内相邻线程访问的地址间隔了整整一行（步长 $N$）。当矩阵很大时，这种跨步访问（Strided Access）会破坏**访存合并**（Memory Coalescing），导致单条 Warp 加载指令裂变为多次离散缓存行请求。
2. **绑定方式 B（生产级 CUDA 约定：`col = threadIdx.x, row = threadIdx.y`，访问 `a[row, col]`）**：
   $$\Delta \text{addr}_{\Delta t_x = 1} = \bigl(t_y \cdot N + (t_x + 1)\bigr) \cdot w - \bigl(t_y \cdot N + t_x\bigr) \cdot w = 1 \cdot w$$
   同一 Warp 内 32 个相邻线程访问 32 个严格连续的内存地址。对 FP32（$w = 4\text{ B}$）而言，32 个线程的访问恰好合并为 1 条 128 字节的 L1/L2 缓存行事务，带宽利用率最大化。

| 对比维度 | 方式 A：`a[threadIdx.x, threadIdx.y]`（本题起始模板） | 方式 B：`a[threadIdx.y, threadIdx.x]`（生产 CUDA 规范） |
| :--- | :--- | :--- |
| **相邻 Warp 通道步长** | $\Delta \text{addr} = N \cdot w$（跨行步长访问） | $\Delta \text{addr} = w$（单位步长连续访问） |
| **大规模矩阵访存合并** | 差（$N$ 较大时最多退化为 32 倍冗余事务） | 最优（32 线程合并为 1 次 128 B 缓存行事务） |
| **方阵 $(N, N)$ 数值结果** | 正确（双射覆盖 $\{0,\dots,N-1\}^2$） | 正确（双射覆盖 $\{0,\dots,N-1\}^2$） |
| **矩形 $(M, N)$ 扩展建议** | 需将 `blockDim.x` 对齐行数 $M$，不利于带宽 | `blockDim.x` 对齐列数 $N$、`blockDim.y` 对齐行数 $M$ |

<div class="intuition-box">
<div class="box-label">为什么 GPU-Puzzles 模板写成 local_i = threadIdx.x？</div>

因为 `lib.py` 的 Chalk 绘图函数 `table(name, r, c)` 在平面坐标系中把下标 `i` 沿水平 `x` 轴平移、把 `j` 沿垂直 `y` 轴平移；同时本题输入是方阵，$(t_x, t_y)$ 与 $(t_y, t_x)$ 都是 $\{0,\dots,N-1\}^2$ 上的双射，因此遵循起始模板写 `out[local_i, local_j] = a[local_i, local_j] + 10` 既完全匹配题图连线，又能顺利通过 `problem.check()`。但在真实 GPU 算子工程（以及后续 [Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) 的 2D 指针构造）中，务必牢记将最内层连续维度绑定到最快变化的轴（`threadIdx.x` 或 `offs_0`），以获得满速合并访存。

</div>

## 完整参考题解与逐行剖析

<details><summary>展开完整参考题解与逐行剖析</summary>

```python
def map_2D_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y
        if local_i < size and local_j < size:
            out[local_i, local_j] = a[local_i, local_j] + 10

    return call
```

### 逐行执行剖析

1. `local_i = cuda.threadIdx.x` 与 `local_j = cuda.threadIdx.y`：每个线程从硬件特殊寄存器（PTX 中的 `%tid.x`、`%tid.y`）读取自身在当前 Block 内的二维局部坐标，开销为单周期寄存器读。
2. `if local_i < size and local_j < size:`：同时校验两个维度的上界。在 `SIZE = 2`、`Coord(3, 3)` 下，仅 `(0, 0)`、`(1, 0)`、`(0, 1)`、`(1, 1)` 四个线程通过判断；其余 5 个线程直接跳过分支体结束执行。
3. `out[local_i, local_j] = a[local_i, local_j] + 10`：合法线程各自执行 1 次全局显存读取（`a[local_i, local_j]`）、1 次标量加法（`+ 10`）与 1 次全局显存写回（`out[local_i, local_j]`）。由于 4 个合法线程的写回目标两两互斥，不存在写写竞态（Write-Write Race Condition），也无需共享内存或 `cuda.syncthreads()`。

### 验证结果

运行 `problem.show()` 后，计分表输出如下：

```text
# Map 2D

   Score (Max Per Thread):
   |  Global Reads | Global Writes |  Shared Reads | Shared Writes |
   |             1 |             1 |             0 |             0 |
```

运行 `problem.check()` 输出 `Passed Tests!`，输出矩阵为 `[[10., 11.], [12., 13.]]`。

### 生产级推广（非方阵 + 合并访存写法）

面对真实工程中任意形状为 `(rows, cols)` 的行主序二维张量，应传入两个维度边界并将 `threadIdx.x` 绑定至列维 `col`：

```python
def map_2D_coalesced(out, a, rows, cols) -> None:
    col = cuda.threadIdx.x  # 对应最内层连续维（stride = 1），保障 Warp 合并访存
    row = cuda.threadIdx.y  # 对应外层行维（stride = cols）
    if row < rows and col < cols:
        out[row, col] = a[row, col] + 10
```

</details>

## 常见工程陷阱与排错清单

| 陷阱类型 | 错误代码示例 | `lib.py` / 真实 GPU 故障表现 | 根因与修复方式 |
| :--- | :--- | :--- | :--- |
| **漏掉第二维 Guard** | `if local_i < size:` | `show()` 报 `IndexError: index 2 is out of bounds for axis 1`；真实 GPU 产生**行回绕地址混叠**或静默破坏相邻内存 | 线程 `(0, 2)`、`(1, 2)` 绕过检查；必须使用 `local_i < size and local_j < size` |
| **逻辑 `or` 误替 `and`** | `if local_i < size or local_j < size:` | 放行 `(0, 2), (1, 2), (2, 0), (2, 1)` 共 4 个越界线程，仅拦截 `(2, 2)` | 仅当双轴同时合法才可访存，必须用逻辑与 `and` |
| **Off-by-One 边界等号** | `if local_i <= size and local_j <= size:` | 下标 `2` 越界（合法范围 `0..size-1`） | 0-based 索引上界必须使用严格小于 `<` |
| **读写坐标转置错位** | `out[local_i, local_j] = a[local_j, local_i] + 10` | 不报错但 `check()` 失败：`Yours: [[10, 12], [11, 13]]` | 计算结果变为 $a^T + 10$；读写下标必须保持同序 |
| **把 2D 数组当 1D 索引** | `out[local_i] = a[local_i] + 10` | `lib.py` 立即触发 `AssertionError: Wrong number of indices` | `Table` 与 Numba 设备数组均严格校验索引维度数 |
| **核内调用 Host Python / NumPy** | `if local_i < a.shape[0]:` 或 `out = a + 10` | Numba 编译失败或仅重绑定局部变量、原 `out` 全零 | 设备核函数只能使用显式传入的 `size` 与标量原地赋值 |
| **在分歧分支内调用同步屏障** | `if local_i < size and local_j < size: ... cuda.syncthreads()` | 本题无需同步；若带入后续共享内存题会在真实 GPU 上造成 **Block 永久死锁** | `cuda.syncthreads()` 必须位于全 Block 线程无条件共同抵达的代码路径上 |

重点剖析**行回绕地址混叠**（Trap 1 在真实 GPU 上的静默危害）：假设误写成单轴守卫 `if local_i < size:`，在 `SIZE = 2`、行主序布局下，合法线程 `(1, 0)` 访问的线性偏移为：

$$\text{offset}(1, 0) = 1 \times 2 + 0 = 2$$

而漏网的越界线程 `(0, 2)` 按同样公式计算出的线性偏移为：

$$\text{offset}(0, 2) = 0 \times 2 + 2 = 2$$

在无边界检查的原生 C++/CUDA 或关闭边界检查的设备内存中，这两个不同线程会同时读写同一个物理地址 `base + 2 * w`，形成数据竞争；而另一个漏网线程 `(1, 2)` 则会计算偏移 $1 \times 2 + 2 = 4$，直接写穿 `out` 数组尾部，污染紧邻的其他张量显存。

## 工程自检题

<details><summary>自检 1：如果忘记检查 local_j &lt; size，在真实 GPU 上哪两个线程会越界？它们各自会命中哪个线性元素偏移？</summary>

当仅写 `if local_i < size:`（`size = 2`、`threadsperblock = Coord(3, 3)`）时，`local_i` $\in \{0, 1\}$ 且 `local_j = 2` 的两个线程会越界：

1. 线程 `(0, 2)` 计算行主序偏移 $0 \times 2 + 2 = 2$，非法**混叠**到有效元素 `a[1, 0]` / `out[1, 0]` 的物理地址，与合法线程 `(1, 0)` 发生读写竞争。
2. 线程 `(1, 2)` 计算行主序偏移 $1 \times 2 + 2 = 4$，直接**越过数组末尾**（合法偏移仅为 `0, 1, 2, 3`），在真实 GPU 上可能静默破坏相邻分配的显存，或触发 `CUDA_ERROR_ILLEGAL_ADDRESS`。

</details>

<details><summary>自检 2：将本题扩展到 1024×1024 的 FP32 方阵并采用 (32, 32) 线程块时，a[tx, ty] 与 a[ty, tx] 在单个 Warp（32 线程）上的全局内存加载事务数相差多少？</summary>

1. 采用 `a[ty, tx]`（`tx` 绑定列维）：同一 Warp 的 32 个线程满足 $t_y$ 相同、$t_x = 0, 1, \dots, 31$，访问的字节地址连续跨度为 $32 \times 4\text{ B} = 128\text{ B}$。若基址 128 字节对齐，只需 **1 次 128 B 缓存行事务**（或 4 个 32 B 扇区）即可完成全部 32 线程的加载。
2. 采用 `a[tx, ty]`（`tx` 绑定行维）：相邻线程地址间隔 $1024 \times 4\text{ B} = 4096\text{ B}$，远超 128 B 缓存行长度。32 个线程落在 32 条互不相交的缓存行中，被迫拆分为 **32 次独立内存事务**，有效带宽利用率骤降至 $1/32$（仅 3.125%）。

</details>

<details><summary>自检 3：当矩阵尺寸扩大到 SIZE = 5 而单个线程块仍固定为 Coord(3, 3) 时，单块为何失效？需要多少个 Block，二维全局坐标与 Guard 应如何改写？</summary>

单个 `Coord(3, 3)` 线程块每维最多覆盖 3 个索引（`0, 1, 2`），无法覆盖 `SIZE = 5` 的第 `3, 4` 行与列。此时必须启动二维 Grid，各轴 Block 数量向上取整：

$$G_x = \left\lceil \frac{5}{3} \right\rceil = 2, \qquad G_y = \left\lceil \frac{5}{3} \right\rceil = 2 \implies \texttt{blockspergrid = Coord(2, 2)}$$

同时将局部坐标升级为全局坐标并沿用双维 Guard：

```python
i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
if i < size and j < size:
    out[i, j] = a[i, j] + 10
```

这正是后续 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) 的核心内容；在此之前，下一章 [GPU Puzzle 5：Broadcast](../gpu-p05-broadcast/) 将先利用已掌握的二维线程块与双维 Guard 实现向量外积广播加法。

</details>
