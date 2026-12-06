---
title: GPU Puzzle 5：Broadcast（二维广播外积加）
---

GPU Puzzle 5 将 [GPU Puzzle 4：Map 2D](../gpu-p04-map-2d/) 的二维线程索引与双维越界守卫推进到**非同形张量的广播运算**：两个输入不再是与输出同形的二维矩阵，而是形状分别为 `(SIZE, 1)` 与 `(1, SIZE)` 的二维单轴向量，输出则是它们的广播外积和 `(SIZE, SIZE)`。本题直接揭示了 NumPy/PyTorch 广播机制在底层 CUDA 标量线程模型中的真实形态——**无数据拷贝的 stride-0 显式索引**，同时检验你对多维张量下标维度约束与越界保护的掌握。

## 1. 题目规格、张量形状与原始数据流图

**上游题目定义**（GPU-Puzzles Cell 26）：实现一个 CUDA 核函数，将输入 `a` 与 `b` 相加并写入输出矩阵 `out`。输入 `a` 和 `b` 是向量（在测试脚手架中被 reshape 为二维单列/单行张量），且启动的线程总数多于输出矩阵的有效位置数。

下表汇总本题的全部张量规格、数值与并行启动配置：

| 参数 / 对象 | 形状与类型 | 测试初始值 | 角色与内存约束 |
| :--- | :--- | :--- | :--- |
| `SIZE` | Python `int` | `2` | 方阵边长，作为标量参数 `size` 传入核函数 |
| `a` | `(2, 1)`，2D 张量 | `[[0], [1]]` | 由 `np.arange(2).reshape(2, 1)` 构造，沿列维（轴 1）广播 |
| `b` | `(1, 2)`，2D 张量 | `[[0, 1]]` | 由 `np.arange(2).reshape(1, 2)` 构造，沿行维（轴 0）广播 |
| `out` | `(2, 2)`，2D `float64` | `[[0., 0.], [0., 0.]]` | 输出矩阵，参考真值 `zip_spec(a, b) = a + b = [[0, 1], [1, 2]]` |
| `blockspergrid` | `Coord(1, 1)`（默认） | 单 Block | 仅启动 1 个线程块 `Block 0 0` |
| `threadsperblock` | `Coord(3, 3)` | $3 \times 3 = 9$ 线程 | 覆盖 $3 \times 3$ 坐标网格，比 $2 \times 2$ 有效输出多出 5 个越界线程 |

![GPU Puzzle 5 Broadcast 初始数据流图：顶部 3×3 彩色机器人对应 Coord(3, 3) 线程块内的 9 个独立 CUDA 线程；Block 0 0 左侧依次绘制形状为 (2, 1) 的输入 a 与形状为 (1, 2) 的输入 b，右侧为形状为 (2, 2) 的输出矩阵 out](/assets/images/gpu/gpu_puzzle_5_broadcast_c27_1.svg)

**如何准确阅读上游 Chalk 图解**：

- **顶部 9 个彩色机器人**：对应 `threadsperblock = Coord(3, 3)` 中的全部 9 个线程。根据 `lib.py` 中 `Coord.enumerate()` 的枚举规则（外层遍历 `y`、内层遍历 `x`），每个 `(threadIdx.x, threadIdx.y)` 坐标分配了唯一的颜色，后续从 `a`/`b` 指向 `out` 的连线颜色即标识负责该计算的线程。
- **输入张量朝向约定**：`lib.py` 的 `table(name, r, c)` 将第 0 维 `i` 沿水平方向平移、第 1 维 `j` 沿垂直方向平移。因此形状为 `(2, 1)` 的 `a` 绘制为横向 2 格，形状为 `(1, 2)` 的 `b` 绘制为纵向 2 格，形状为 `(2, 2)` 的 `out` 绘制为 $2 \times 2$ 网格。
- **未作答时的初始输出**：空白核函数执行 `problem.show()` 后，单线程最大访存统计 `Score (Max Per Thread)` 全部为 `0`；执行 `problem.check()` 失败，报告 `Yours: [[0., 0.], [0., 0.]]` 与 `Spec: [[0, 1], [1, 2]]` 不一致。

## 2. 上游初始代码与测试脚手架

以下完整保留上游 Notebook（Cell 17 的 `zip_spec` 与 Cells 27–28 的 `broadcast_test` 及验证代码）：

```python
# 参考规范（定义于 Puzzle 2 / Cell 17，本题直接复用）
def zip_spec(a, b):
    return a + b


# Puzzle 5 初始核函数脚手架与测试用例（Cells 27-28）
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
problem.check()
```

<div class="intuition-box">

<div class="box-label">关键前置细节：a 与 b 是 2D 数组而非 1D 数组</div>

尽管题干将 `a` 与 `b` 称为向量，但测试代码显式执行了 `.reshape(SIZE, 1)` 与 `.reshape(1, SIZE)`，因此二者在内存元数据中的秩（`ndim`）均为 `2`：

- 在 `lib.py` 的符号追踪器 `Table.__getitem__` 中，存在强制维度检查 `assert len(index) == len(self.size), "Wrong number of indices"`。若写成一维索引 `a[local_i]`，运行 `problem.show()` 会直接断言失败。
- 在真实 Numba CUDA 编译器中，对二维设备数组传入单个下标 `a[local_i]` 返回的是长度为 1 的 **1D 数组切片视图**，而非浮点/整数标量，无法与标量相加或赋值回 `out[local_i, local_j]`。
- 因此，核函数中必须使用完整的二维下标：`a[local_i, 0]` 与 `b[0, local_j]`。

</div>

## 3. 广播寻址的数学推导与硬件访存机制

### 3.1 从 NumPy 广播规则到显式 Stride-0 地址公式

在高层张量框架（NumPy / PyTorch）中，对形状为 $(M, 1)$ 的张量 $A$ 与形状为 $(1, N)$ 的张量 $B$ 执行 `A + B` 时，广播并不会在显存中预先把 $A$ 与 $B$ 复制膨胀为两张 $(M, N)$ 的临时大矩阵（那会白白耗费 $2MN$ 的额外显存容量与带宽），而是通过**将长度为 1 的维度步长置零**（Zero-Stride）实现零拷贝逻辑扩展。

设张量按 C 语言行主序（Row-Major）连续存储，元素字节宽度为 $s$。一般形状为 $(D_0, D_1)$ 的二维张量，其元素步长元组为 $(\text{stride}_0, \text{stride}_1) = (D_1, 1)$，位置 $(r, c)$ 的线性元素偏移为：

$$\text{offset}(r, c) = r \cdot \text{stride}_0 + c \cdot \text{stride}_1 = r \cdot D_1 + c$$

将其分别应用到本题的三个张量（$M = N = \text{SIZE}$）：

1. **输出矩阵 `out`**，物理形状 $(M, N)$，步长 $(N, 1)$：
   $$\text{offset}_{\text{out}}(i, j) = i \cdot N + j \cdot 1$$
2. **输入列向量 `a`**，物理形状 $(M, 1)$，原始步长 $(1, 1)$；沿第 1 维广播至长度 $N$ 时，将第 1 维逻辑步长置为 $0$：
   $$\text{offset}_a(i, j) = i \cdot 1 + j \cdot 0 = i \quad \Longleftrightarrow \quad \texttt{a[i, 0]}$$
3. **输入行向量 `b`**，物理形状 $(1, N)$，原始步长 $(N, 1)$；沿第 0 维广播至长度 $M$ 时，将第 0 维逻辑步长置为 $0$：
   $$\text{offset}_b(i, j) = i \cdot 0 + j \cdot 1 = j \quad \Longleftrightarrow \quad \texttt{b[0, j]}$$

因此，输出矩阵 $O \in \mathbb{R}^{M \times N}$ 在任意有效坐标 $(i, j)$ 处的标量计算公式为：

$$O_{i, j} = A_{i, 0} + B_{0, j}, \quad \forall i \in \{0, \dots, M-1\},\ j \in \{0, \dots, N-1\}$$

代入本题测试数据 $A = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$、$B = \begin{bmatrix} 0 & 1 \end{bmatrix}$（$M = N = 2$），逐项展开验证：

$$O = \begin{bmatrix} A_{0,0} + B_{0,0} & A_{0,0} + B_{0,1} \\ A_{1,0} + B_{0,0} & A_{1,0} + B_{0,1} \end{bmatrix} = \begin{bmatrix} 0 + 0 & 0 + 1 \\ 1 + 0 & 1 + 1 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix}$$

这正是 `zip_spec(a, b)` 的精确输出。

<div class="formula-card">

<div class="box-label">核心映射公式：2D 线程坐标域、双轴守卫与广播索引</div>

给定线程块尺寸 $(T_x, T_y) = (\text{blockDim}.x, \text{blockDim}.y) = (3, 3)$ 与方阵边长 $\text{size} = 2$：

$$\mathcal{T} = \{(i, j) \mid 0 \le i < T_x,\ 0 \le j < T_y\}, \qquad |\mathcal{T}| = T_x T_y = 9$$

$$\mathcal{V} = \{(i, j) \in \mathcal{T} \mid i < \text{size} \land j < \text{size}\}, \qquad |\mathcal{V}| = \text{size}^2 = 4$$

被越界守卫屏蔽的空闲线程数量由容斥原理给出：

$$|\mathcal{T} \setminus \mathcal{V}| = T_x T_y - \text{size}^2 = (T_x - \text{size})T_y + T_x(T_y - \text{size}) - (T_x - \text{size})(T_y - \text{size}) = 3 + 3 - 1 = 5$$

对每个满足守卫谓词 $G(i, j) \equiv (i < \text{size}) \land (j < \text{size})$ 的活跃线程 $(i, j)$，其执行的原子映射为：

$$\text{Thread}(i, j):\quad \texttt{out[i, j]} \leftarrow \texttt{a[i, 0]} + \texttt{b[0, j]}$$

</div>

### 3.2 2D 线程网格执行全景与边界守卫模拟

将 `Coord(3, 3)` 的全部 9 个线程按 `Coord.enumerate()` 顺序展开，可以清晰看到 4 个活跃计算线程与 5 个被守卫拦截线程的精确分工：

| 线程编号 `tt` | `local_i` (`x`) | `local_j` (`y`) | 守卫 `i < 2 and j < 2` | 读取地址 | 写入地址与结果 |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 0 | `0` | `0` | 成立（活跃） | `a[0, 0] (=0)`、`b[0, 0] (=0)` | `out[0, 0] = 0` |
| 1 | `1` | `0` | 成立（活跃） | `a[1, 0] (=1)`、`b[0, 0] (=0)` | `out[1, 0] = 1` |
| 2 | `2` | `0` | 不成立（屏蔽） | 无访存 | 跳过（防止 `a[2, 0]` 与 `out[2, 0]` 越界） |
| 3 | `0` | `1` | 成立（活跃） | `a[0, 0] (=0)`、`b[0, 1] (=1)` | `out[0, 1] = 1` |
| 4 | `1` | `1` | 成立（活跃） | `a[1, 0] (=1)`、`b[0, 1] (=1)` | `out[1, 1] = 2` |
| 5 | `2` | `1` | 不成立（屏蔽） | 无访存 | 跳过（防止 `a[2, 0]` 与 `out[2, 1]` 越界） |
| 6 | `0` | `2` | 不成立（屏蔽） | 无访存 | 跳过（防止 `b[0, 2]` 与 `out[0, 2]` 越界） |
| 7 | `1` | `2` | 不成立（屏蔽） | 无访存 | 跳过（防止 `b[0, 2]` 与 `out[1, 2]` 越界） |
| 8 | `2` | `2` | 不成立（屏蔽） | 无访存 | 跳过（双维同时越界） |

二维联合守卫 `(local_i < size) and (local_j < size)` 在结构上是两条独立 1D 边界守卫的笛卡尔积。使用下方交互式 Guard 检查器观察单轴上有效长度与线程数不对齐时的屏蔽行为：

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

> **动手观察提示**：先将有效张量长度 `N` 拖至 `2`、将 `TPB` 拖至 `4`，观察 `tid = 0, 1` 映射有效写入而尾部 `tid >= 2` 全部进入 `GUARD` 屏蔽态（若缺少 Guard 则触发越界写内存）；再逐步增大 `N` 直至 `N = TPB`，体会满载执行与存在尾部屏蔽线程两种工况的切换。将这一 1D 逻辑同时施加于 `threadIdx.x` 与 `threadIdx.y`，即得到本题 $3 \times 3$ Block 中 $2 \times 2 = 4$ 个活跃线程与 $5$ 个屏蔽线程的完整边界结构。

### 3.3 真实 GPU 硬件视角：广播读、数据复用与访存合并

在单块小规模测试之上，从 SM 硬件执行与显存子系统视角审视 Broadcast 核函数，可以提炼出三个在后续高性能算子中反复出现的底层规律：

1. **多对一广播读（Fan-out Read）无竞态，无需 `syncthreads()`**：
   上表中，`a[0, 0]` 同时被线程 `(0, 0)` 与 `(0, 1)` 读取，`b[0, 1]` 同时被线程 `(0, 1)` 与 `(1, 1)` 读取。在 CUDA 内存模型中，多线程并发读取同一只读全局地址（Read-Read）完全合法且不存在数据竞争；同时输出端 `out[local_i, local_j]` 满足线程与地址的一一双射，不存在写冲突（Write-Write）。因此本核函数无需共享内存，也不应调用 `cuda.syncthreads()`。
2. **输入元素的硬件广播与片上缓存命中**：
   当输入规模扩大到 $M \times N$ 时，全部活跃线程共发出 $2MN$ 次逻辑全局读指令与 $MN$ 次全局写指令，但底层源数据总量只有 $M + N$ 个元素——`a` 中每个标量被复用 $N$ 次，`b` 中每个标量被复用 $M$ 次。在真实 NVIDIA GPU 上，同一 Warp 内多个线程同时请求同一地址时，LD/ST 单元会自动将其合并为单次 L1 Cache 行访问并向对应线程通道广播（Warp Broadcast），大幅降低流向 HBM 的实际物理流量。
3. **生产级 CUDA 中的 `x/y` 轴绑定与访存合并（Memory Coalescing）**：
   在 CUDA 硬件中，一个 Warp 包含 32 个连续线程，其线性线程号定义为：
   $$\text{tid}_{\text{linear}} = \text{threadIdx}.y \cdot \text{blockDim}.x + \text{threadIdx}.x$$
   因此 **`threadIdx.x` 是 Warp 内变化最快的维度**。对于 C-order 行主序矩阵 `out[row, col]`，物理内存地址沿 `col` 方向步长为 1 连续排布。
   - **本题约定**（`local_i = threadIdx.x` 作行号、`local_j = threadIdx.y` 作列号）：当 `threadIdx.x` 加 1 时，`out[local_i, local_j]` 的物理地址跳跃步长为 `SIZE`（跨行非连续写），仅在小尺寸教学与配合 `problem.show()` 坐标展示时使用。
   - **生产级大规模矩阵写法**（`row = threadIdx.y`, `col = threadIdx.x`）：同 Warp 内相邻线程拥有相同 `row` 与连续 `col`，于是写入 `out[row, col]` 与读取 `b[0, col]` 均达成步长为 1 的**完全合并访存**，而读取 `a[row, 0]` 则在同一 Warp 内坍缩为**单地址硬件广播**。

### 3.4 跨体系对照：CUDA 标量广播 vs Triton 块级广播

本题与 Triton 轨道的 [Triton Puzzle 3：Outer Vector Add](../triton-p03-outer-add/)、[Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) 计算的是完全一致的数学公式 $O_{i, j} = A_i + B_j$，对比二者可清晰区分 SIMT 与 SPMD 的设计哲学：

| 对比维度 | GPU Puzzle 5（CUDA 线程级 SIMT） | Triton Puzzle 3 / 4（Triton 块级 SPMD） |
| :--- | :--- | :--- |
| **编程对象** | 单个标量线程 `(local_i, local_j)` | 单个程序块，同时处理 $(B_1, B_0)$ 的张量 Tile |
| **输入形态与广播方式** | 显式零下标索引：`a[local_i, 0] + b[0, local_j]` | 升维切片广播：`x[None, :] + y[:, None]` |
| **输出地址构造** | 依赖 Numba 2D 数组元数据 `out[local_i, local_j]` | 显式行主序指针网格 `z_ptr + offs_1[:, None] * N0 + offs_0[None, :]` |
| **越界保护原语** | 标量控制流守卫 `if local_i < size and local_j < size:` | 2D 布尔掩码 `(offs_1[:, None] < N1) & (offs_0[None, :] < N0)` |
| **大尺寸多块扩展** | 升级为 `blockIdx * blockDim + threadIdx`（见后续 P6/P7） | 升级为 2D `tl.program_id(0/1)` 网格切块（见 Triton P4） |

## 4. 完整参考题解与访存计分验证

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码

```python
def broadcast_test(cuda):
    def call(out, a, b, size) -> None:
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y
        if local_i < size and local_j < size:
            out[local_i, local_j] = a[local_i, 0] + b[0, local_j]

    return call
```

### 逐行剖析

1. `local_i = cuda.threadIdx.x` / `local_j = cuda.threadIdx.y`：读取当前线程在 `Coord(3, 3)` 线程块内的二维局部坐标，取值范围均为 $\{0, 1, 2\}$。
2. `if local_i < size and local_j < size:`：双轴联合越界守卫。必须使用逻辑与 `and`，确保只有落在有效矩形 $[0, \text{size}) \times [0, \text{size})$ 内的 4 个线程继续执行，拦截其余 5 个边界线程，防止对 `a`、`b` 或 `out` 产生非法下标访问。
3. `out[local_i, local_j] = a[local_i, 0] + b[0, local_j]`：显式按 stride-0 规则完成广播相加。`a` 沿第 0 维取 `local_i`、第 1 维固定为 `0`；`b` 第 0 维固定为 `0`、沿第 1 维取 `local_j`；结果写入当前线程独占的输出位置 `out[local_i, local_j]`。

### 预期 `problem.show()` 计分与连线拓扑

运行 `problem.show()` 后，Block `(0, 0)` 统计得到的单线程最大访存次数如下：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| **2** | **1** | **0** | **0** |

在更新后的 Chalk 数据流图中，可以看到清晰的扇出拓扑：

- `a[0, 0]` 发出 2 条连线，分别流向 `out[0, 0]`（线程 `(0, 0)`）与 `out[0, 1]`（线程 `(0, 1)`）；
- `a[1, 0]` 发出 2 条连线，分别流向 `out[1, 0]`（线程 `(1, 0)`）与 `out[1, 1]`（线程 `(1, 1)`）；
- `b[0, 0]` 发出 2 条连线，分别流向 `out[0, 0]` 与 `out[1, 0]`；
- `b[0, 1]` 发出 2 条连线，分别流向 `out[0, 1]` 与 `out[1, 1]`；
- 位于 `local_i == 2` 或 `local_j == 2` 的 5 个多余线程不产生任何连线。

### 预期 `problem.check()` 输出

```text
Passed Tests!
```

最终输出矩阵 `out` 为 `[[0., 1.], [1., 2.]]`，与 `zip_spec(a, b)` 完全一致。

</details>

## 5. 常见错误、隐蔽陷阱与工程排查

在实现和调试二维广播核函数时，以下五类错误最容易出现，其中第 3 类和第 5 类在初学者代码中尤其隐蔽：

| 错误类型 | 错误代码片段 | 触发后果与底层机理 | 正确修正 |
| :--- | :--- | :--- | :--- |
| **1. 一维下标误用** | `out[local_i, local_j] = a[local_i] + b[local_j]` | `a` 形状为 `(2, 1)`、`b` 为 `(1, 2)`；`lib.py` 立即报 `AssertionError: Wrong number of indices`，Numba CUDA 因返回 1D 切片视图无法标量相加而报错 | 显式写出二维下标：`a[local_i, 0] + b[0, local_j]` |
| **2. 守卫漏轴或误用 `or`** | `if local_i < size or local_j < size:` | 线程 `(0, 2)` 满足 `local_i < 2`，进入分支后读取 `b[0, 2]` 并写 `out[0, 2]` 触发越界崩溃 | 双轴严格取交集：`if local_i < size and local_j < size:` |
| **3. 轴错位被对称测试掩盖** | `out[local_j, local_i] = a[local_i, 0] + b[0, local_j]` | 默认输入 `a=[[0],[1]]`、`b=[[0,1]]` 生成的真值矩阵 `[[0,1],[1,2]]` 恰好对称（$O = O^\top$），`problem.check()` 会**误判通过**！一旦换成非对称输入（如 `a=[[0],[10]]`, `b=[[1,2]]`），结果会错误转置为 `[[1,11],[2,12]]`（正确应为 `[[1,2],[11,12]]`） | 始终对齐输出维度与输入维度：`out[local_i, local_j]` 对应 `a[local_i, 0]` 和 `b[0, local_j]`，并用非对称数据复测 |
| **4. 输出索引固定引发写竞态** | `out[local_i, 0] = a[local_i, 0] + b[0, local_j]` | 同一行内多个 `local_j` 线程并发写入同一地址 `out[local_i, 0]`，造成 Write-Write 数据竞争（结果取决于调度顺序），且其余列保持为 0 | 保证输出坐标由完整二维线程索引唯一确定：`out[local_i, local_j]` |
| **5. 在条件分支内滥用同步屏障** | 在 `if local_i < size and local_j < size:` 内调用 `cuda.syncthreads()` | 本题只读输入、独占写入，完全不需要屏障；将 `syncthreads()` 放入存在线程分歧的 `if` 分支中，在真实 GPU 上会导致 5 个屏蔽线程永不到达屏障，引发整个 Block 永久死锁 | 删除多余的 `cuda.syncthreads()`；凡需要块内同步的核函数，屏障必须位于所有线程共同到达的收敛路径上 |

## 6. 工程自检（Self-Check）

{% details 自检 1：如果将题目推广为非方阵广播，输入 a 形状为 (M, 1)、b 形状为 (1, N) 且 M != N，核函数参数、守卫条件与启动配置需要如何修改？ %}

1. **核函数参数**：不能再只传单个标量 `size`，必须同时传入两个维度上界 `size_m` 与 `size_n`，签名为 `def call(out, a, b, size_m, size_n) -> None:`。
2. **双轴独立守卫**：将守卫条件更新为 `if local_i < size_m and local_j < size_n:`，分别约束 `local_i` 与 `a` 的第 0 维、`local_j` 与 `b` 的第 1 维。
3. **启动配置与多块扩展**：若单 Block 可以覆盖，需满足 `threadsperblock.x >= M` 且 `threadsperblock.y >= N`；若 $M$ 或 $N$ 超出单个 Block 的线程上限（真实 CUDA 硬件中单 Block 最多 1024 个线程），则必须引入 2D Grid 全局索引（下一题 [GPU Puzzle 6：Blocks](../gpu-p06-blocks/) 与 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) 的核心内容）：
   - `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`
   - `j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y`
   - 网格尺寸取向上取整：$\text{grid}_x = \lceil M / T_x \rceil$，$\text{grid}_y = \lceil N / T_y \rceil$。

{% enddetails %}

{% details 自检 2：多个线程同时读取 a[local_i, 0] 与 b[0, local_j] 会产生竞态条件吗？什么场景下才有必要把它们先搬进 Shared Memory？ %}

1. **不会产生竞态条件**：竞态条件要求至少有一个线程对共享地址执行写操作。本题中 `a` 和 `b` 全程只读，而写入目标 `out[local_i, local_j]` 按线程坐标两两互斥，因此既无 Read-After-Write 依赖，也无 Write-After-Write 冲突。
2. **是否需要 Shared Memory 的量化判断**：
   - 对单次广播加法（每个输出只做 1 次浮点加，属于典型的 **Memory-Bound** 算子），现代 GPU 的 L1 Cache 与 Warp Broadcast 已经能以极低延迟复用 `a[i, 0]` 和 `b[0, j]`，强行把它们拷贝进 Shared Memory 反而增加 `syncthreads()` 屏障开销与额外指令，几乎没有收益。
   - 只有当单个元素在块内被**反复重用几十次且伴随高计算密度**（例如 [GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) 的 Tiled GEMM 中每个分块元素参与 `TPB` 次乘加），或者需要避免跨线程无规律的 L1 缓存抖动时，显式 Shared Memory 缓存才能带来显著的全局带宽压缩。

{% enddetails %}

{% details 自检 3：为什么在 4096 × 4096 的大规模矩阵广播中，将 threadIdx.x 绑定到列维（col）比绑定到行维（row）带宽利用率高得多？ %}

在 CUDA 硬件上，同一 Warp 内的 32 个线程沿 `threadIdx.x` 连续递增。在 C-order 行主序矩阵 `out[row, col]`（`float32`，每元素 4 字节）中：

- **若 `row = threadIdx.x`, `col = threadIdx.y`**（跨行写入）：同 Warp 内 32 个线程写入的地址间隔为 $4096 \times 4 = 16384$ 字节，落在 32 个彼此分散的 128 字节缓存行中，一次写操作被迫分裂为 **32 次独立显存事务**，有效带宽利用率骤降至理论值的约 $4 / 128 = 3.1\%$（若以 32 字节 sector 计为 $4 / 32 = 12.5\%$）。
- **若 `row = threadIdx.y`, `col = threadIdx.x`**（同行连续写入）：同 Warp 内 32 个线程写入连续的 $32 \times 4 = 128$ 字节，正好合并为 **1 次 128 字节内存事务**；同时对 `b[0, col]` 的读取也是完美的单次合并读，而对 `a[row, 0]` 的读取因为 32 个线程访问同一地址，直接触发单次缓存行读取加 Warp 硬件广播。

{% enddetails %}

<div class="takeaway">

**本节核心收束**

- **广播的底层本质是零步长寻址**：形状 `(SIZE, 1)` 与 `(1, SIZE)` 的广播相加在 CUDA 核函数中直接表现为 `a[local_i, 0] + b[0, local_j]`，无需复制张量即可实现 $M + N \to MN$ 的数据扇出。
- **维度与守卫必须严格匹配**：二维数组必须传满二维下标；当 `threadsperblock` 大于输出尺寸时，必须用 `if local_i < size and local_j < size:` 拦截所有越界线程，且切勿在分歧分支内放入 `cuda.syncthreads()`。
- **警惕对称测试用例与访存合并方向**：用非对称输入验证能立刻抓出 `i/j` 轴颠倒；进入生产级大规模 2D CUDA 核函数开发时，优先让 `threadIdx.x` 对应最内层连续列维以最大化显存合并效率。

</div>

<div class="next-section">

上一题：[GPU Puzzle 4：Map 2D（二维张量线程索引）←](../gpu-p04-map-2d/) ｜ 下一题：[GPU Puzzle 6：Blocks（1D 线程块全局寻址）→](../gpu-p06-blocks/)

</div>
