---
title: GPU Puzzle 1：Map（逐元素并行映射）
---

本节实现第一个 CUDA 核函数（Kernel）：对长度为 $N$ 的一维输入向量 $a$ 的每个元素加常数 $10$，结果写入输出向量 $\text{out}$。启动配置为**每个元素恰好分配 $1$ 个线程**，所有线程位于同一个线程块（Thread Block）内并发执行。

## 题目规格与张量布局

给定一维向量 $a \in \mathbb{R}^{N}$，核函数需满足逐元素映射规范（Specification）：

$$\text{out}[i] = a[i] + 10, \qquad \forall i \in \{0, 1, \dots, N - 1\}$$

本题固定使用单块一维启动网格，具体输入输出形态、线程配置及 `lib.py` 符号追踪器的访存指标如下表所示：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入张量 `a`** | 形状 `(4,)`，值 `[0, 1, 2, 3]` | `np.arange(SIZE)` 生成的一维向量（默认 `int64`） |
| **输出张量 `out`** | 形状 `(4,)`，初值 `[0., 0., 0., 0.]` | `np.zeros((SIZE,))` 预分配的全局内存缓冲区（默认 `float64`） |
| **参考规范 `map_spec`** | `a + 10` | 期望输出 `[10., 11., 12., 13.]` |
| **网格尺寸 `blockspergrid`** | `Coord(1, 1)`（默认） | 仅启动 $1$ 个 Thread Block，即 `blockIdx.x = 0` |
| **块内线程 `threadsperblock`** | `Coord(4, 1)` | 沿 $x$ 轴启动 $4$ 个线程，`threadIdx.x` $\in \{0, 1, 2, 3\}$ |
| **最优访存指标（单线程峰值）** | Global Reads = `1`，Global Writes = `1` | Shared Reads = `0`，Shared Writes = `0`，零冗余访存 |

![GPU Puzzle 1 (Map) 数据流与线程映射图：顶部 4 个不同颜色的机器人代表 Block (0, 0) 内 threadIdx.x 分别为 0、1、2、3 的 4 个线程；每个线程以对应颜色读取输入向量 a 的第 i 格，加 10 后写回输出向量 out 的第 i 格](/assets/images/gpu/gpu_puzzle_1_map_c14_1.svg)

读懂上图需要掌握 `lib.py` 可视化图例的三个约定：

- **顶部彩色机器人序列**：按 `Coord(4, 1)` 从左到右枚举出的 $4$ 个独立线程（颜色依次对应 `threadIdx.x = 0, 1, 2, 3`）。
- **灰色外框 `Block 0 0`**：代表单个线程块 `(blockIdx.x=0, blockIdx.y=0)` 内的全部访存活动。
- **有向连线与色框**：`a` 单元格内的彩色圆点表示该颜色线程执行了一次全局读（Global Read），弧线指向 `out` 单元格的彩色边框表示该线程执行了一次全局写（Global Write）。常数 `+ 10` 在寄存器中直接完成，不产生额外访存连线。

## 原始起始代码与测试框架

上游 Notebook 通过 `numba`、`numpy` 以及教学追踪库 `lib.py`（提供 `CudaProblem` 与 `Coord`）构造评测环境。以下为 Puzzle 1 完整的起始代码与校验入口：

```python
def map_spec(a):
    return a + 10


def map_test(cuda):
    def call(out, a) -> None:
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 1 lines)

    return call


SIZE = 4
out = np.zeros((SIZE,))
a = np.arange(SIZE)
problem = CudaProblem(
    "Map", map_test, [a], out, threadsperblock=Coord(SIZE, 1), spec=map_spec
)
problem.show()
```

完成填充后，调用以下命令在真实 CUDA 运行时（或 Numba CUDA 模拟器）上执行数值正确性校验：

```python
problem.check()
```

<div class="intuition-box">
<div class="box-label">关键机制：为什么代码长得像 Python，本质却是受限 CUDA C？</div>

1. **受限设备端子集**：虽然使用 Python 语法编写，但 `call` 会被 `numba.cuda.jit` 编译为运行在 GPU 流多处理器（SM）上的 PTX 机器码。你**不能**使用列表推导式、动态内存分配、`a.shape` / `a.size` 等 NumPy 属性查询（数组维度若需要会通过标量参数显式传入），也**不能**通过 `return` 返回结果。全部题目仅需基础标量运算（`+`、`*` 等）、简单数组索引、局部变量、`for` 循环与 `if` 条件分支。
2. **双模依赖注入 `map_test(cuda)`**：外层工厂函数接收 `cuda` 参数而非硬编码 `@numba.cuda.jit`，目的是让同一份 `call` 代码同时支持两种运行路径：
   - 调用 `problem.show()` 时，`lib.py` 传入纯 Python 模拟的 `Cuda` 对象，逐线程符号执行并绘制 Chalk 数据流图与访存计分表；
   - 调用 `problem.check()` 时，`lib.py` 传入真正的 `numba.cuda`，编译并按 `jitfn[(1, 1), (4, 1)](out, a)` 启动核函数，最后用 `np.testing.assert_allclose` 对比 `map_spec(a)`。

</div>

## 硬件执行模型、坐标映射与数学推导

### 从时间循环到空间展开：SIMT 执行模型

在 CPU 标量串行实现中，向量加常数是一个沿时间轴迭代的循环：

```python
for i in range(SIZE):
    out[i] = a[i] + 10
```

GPU 采用 **SIMT**（Single Instruction, Multiple Threads，单指令多线程）架构，将上述循环沿**硬件线程空间**展开：

- 开发者编写的核函数 `call(out, a)` 描述的是**单个线程**的执行逻辑，而不是整个数组的循环。
- 启动配置 `blockspergrid = Coord(1, 1)`、`threadsperblock = Coord(4, 1)` 指示 GPU 调度器实例化 $4$ 个并发线程。
- 这 $4$ 个线程被打包进同一个 Warp（NVIDIA GPU 上每个 Warp 物理宽度为 $32$ 线程，此处仅前 $4$ 个通道激活），锁步执行相同的指令流；唯一区分每个线程身份的，是硬件寄存器中只读内置变量 `cuda.threadIdx.x` 的取值。

### 线程坐标、内存地址与访存强度推导

<div class="formula-card">
<div class="box-label">数学推导：1D 线性线程映射、连续地址步长与算术强度</div>

**1. 通用 1D 全局坐标退化**

在 CUDA 的一维网格层次中，任意线程的全局线性编号由块编号 $\text{blockIdx}.x$、块宽度 $\text{blockDim}.x$ 与块内线程号 $\text{threadIdx}.x$ 共同决定：

$$i = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x$$

代入本题启动参数 $\text{blockspergrid} = (1, 1)$ 与 $\text{threadsperblock} = (4, 1)$，有唯一块编号 $\text{blockIdx}.x = 0$、块宽 $\text{blockDim}.x = 4$，以及 $\text{threadIdx}.x \in \{0, 1, 2, 3\}$，因此全局坐标直接退化为块内局部坐标：

$$i = 0 \cdot 4 + \text{threadIdx}.x = \text{threadIdx}.x = \text{local\_i}$$

由此建立线程集合 $T = \{0, 1, 2, 3\}$ 到数组索引集合 $I = \{0, 1, 2, 3\}$ 的**严格双射** $f(t) = t$：每个位置恰好被 $1$ 个线程读取并写入，既无遗漏（全覆盖），也无冲突（无竞争）。

**2. 连续物理地址与合并访存（Memory Coalescing）**

设数组基地址为 $\text{base}_a$ 与 $\text{base}_{\text{out}}$，单个元素字节宽度为 $s = \text{sizeof}(T)$。线程 $t = \text{threadIdx}.x$ 访问的字节地址为：

$$\text{addr}_a(t) = \text{base}_a + t \cdot s, \qquad \text{addr}_{\text{out}}(t) = \text{base}_{\text{out}} + t \cdot s$$

相邻线程的访存地址差为常数单位步长：

$$\Delta \text{addr} = \text{addr}(t + 1) - \text{addr}(t) = s$$

当 Warp 内相邻线程访问相邻地址时，内存控制器可将 $32$ 个线程的加载/存储指令合并（Coalesce）为最少数量的连续显存事务（32 字节扇区 / 128 字节缓存行），使 HBM 有效带宽利用率接近理论峰值。

**3. 算术强度（Arithmetic Intensity）与性能瓶颈**

每个元素执行 $1$ 次标量加法（$1\text{ FLOP}$），产生 $1$ 次全局内存读与 $1$ 次全局内存写（共搬运 $2s$ 字节数据）。算术强度为：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Transferred}} = \frac{1}{2s}\;\text{FLOP/B}$$

以标准单精度浮点 FP32（$s = 4\text{ B}$）计，$\text{AI} = \frac{1}{8} = 0.125\text{ FLOP/B}$，远低于现代 GPU 的计算-带宽脊点（通常超过 $100\text{ FLOP/B}$）。因此 `Map` 属于纯粹的**显存带宽受限**（Memory-Bound）算子：优化的关键不在减少算术指令，而在保证合并访存与消除冗余读写。

</div>

### 交互实验：精确 1:1 映射与越界临界点

使用下方交互模拟器观察 `Map` 核函数在精确对齐与线程冗余两种状态下的行为差异：

- **实验 1（复现本题配置）**：将有效张量长度 `N` 调至 `4`，将块内线程数 `TPB` 调至 `4`。观察 `tid=0..3` 与 `out[0..3]` 形成精确 1:1 满载映射，无空转线程且无越界风险。
- **实验 2（预演越界风险）**：保持 `N = 4`，将 `TPB` 拖大至 `6` 或 `8`。观察 `tid >= 4` 的线程落入数组有效边界之外；若代码仍沿用本题不加条件判断的直接索引写法，就会立刻触发越界写内存错误——这正是 [GPU Puzzle 3：Guards](../gpu-p03-guards/) 引入边界守卫的直接动因。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

### 跨范式对照：CUDA 线程级 vs Triton 块级

对比本题与 Triton 轨的对应入门题 [Triton Puzzle 1：Constant Add](../triton-p01-const-add/)，可以清晰看到两种抽象粒度的分野：

| 对比维度 | GPU Puzzle 1（Numba CUDA · 线程级） | Triton Puzzle 1（Triton · 块级） |
| :--- | :--- | :--- |
| **核心索引构造** | `local_i = cuda.threadIdx.x`（单标量） | `offs = tl.arange(0, B0)`（长度为 $2^k$ 的偏移向量） |
| **内存读写语句** | `out[local_i] = a[local_i] + 10` | `x = tl.load(x_ptr + offs)` 与 `tl.store(z_ptr + offs, x + 10)` |
| **并行维度位置** | 隐式分布在 `threadsperblock` 的多个线程之间 | 显式向量化在单个 Program 实例的张量块内 |
| **底层执行结果** | 每个线程发出 1 条标量 `ld.global` / `st.global`，硬件按 Warp 自动合并 | Triton 编译器自动将块级向量操作拆解并调度到 Warp 与寄存器 |

## 参考题解与逐行剖析

在查看参考答案前，建议先确认自己能否在不引入循环、不调用任何 NumPy 方法的前提下，用 **1 行赋值语句**完成核心逻辑。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码

```python
def map_spec(a):
    return a + 10


def map_test(cuda):
    def call(out, a) -> None:
        local_i = cuda.threadIdx.x
        out[local_i] = a[local_i] + 10

    return call
```

### 逐线程执行轨迹剖析

当 `problem.check()` 或 `problem.show()` 按 `blockspergrid=Coord(1, 1)`、`threadsperblock=Coord(4, 1)` 启动时，$4$ 个线程并发执行同一份 `call(out, a)`，各线程状态如下：

| 线程实例 | `cuda.threadIdx.x` | 读取全局内存 `a[local_i]` | 寄存器计算 `a[local_i] + 10` | 写回全局内存 `out[local_i]` |
| :--- | :--- | :--- | :--- | :--- |
| **Thread 0** | `0` | 读取 `a[0]`（值 `0`） | `0 + 10 = 10` | 写入 `out[0] = 10.0` |
| **Thread 1** | `1` | 读取 `a[1]`（值 `1`） | `1 + 10 = 11` | 写入 `out[1] = 11.0` |
| **Thread 2** | `2` | 读取 `a[2]`（值 `2`） | `2 + 10 = 12` | 写入 `out[2] = 12.0` |
| **Thread 3** | `3` | 读取 `a[3]`（值 `3`） | `3 + 10 = 13` | 写入 `out[3] = 13.0` |

### 双模式底层行为与访存计分

1. **在 `lib.py` 符号执行模式（`problem.show()`）中**：
   - `a[local_i]` 触发 `Table.__getitem__`，先校验下标维度与上界，返回符号对象 `Scalar(("a", local_i))`；
   - `+ 10` 触发 `Scalar.__add__`，因右操作数为 Python 标量常数，返回 `ScalarHistory("id", [Scalar(("a", local_i))])`；
   - `out[local_i] = ...` 触发 `Table.__setitem__`，将该依赖边登记到 `out.incoming`；
   - 最终 `problem.score()` 统计的单线程最大访存次数为：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| `1` | `1` | `0` | `0` |

2. **在真实 CUDA 执行模式（`problem.check()`）中**：
   - 核函数被 Numba 编译为单线程 3 条核心微操作：全局加载 `ld.global`、寄存器立即数加法 `add`、全局存储 `st.global`；
   - 各线程写入互不相交的内存地址，无需同步屏障即可保证确定性结果 `[10., 11., 12., 13.]`，通过 `np.testing.assert_allclose`。

</details>

## 常见错误与工程陷阱

即使是最简的 1 行核函数，初学者从 Python/NumPy 思维切换到 CUDA SIMT 思维时仍高频踩中以下 5 类陷阱：

| 陷阱类别 | 典型错误写法 | 底层根因与实际后果 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **NumPy 整数组操作** | `out = a + 10` 或 `return a + 10` | GPU 设备端不支持动态分配新数组，且重绑定局部变量 `out` 不会修改外部缓冲区；CUDA 核函数返回值必须为 `None` | 使用标量索引原地写入：`out[local_i] = a[local_i] + 10` |
| **在核内重套全量循环（数据竞态）** | `for i in range(4): out[i] = a[i] + 10` | 混淆了 CPU 循环与 SIMT 线程展开；$4$ 个线程各自遍历全部 $4$ 个元素，导致 Global Reads/Writes 暴涨至 $4\times$，并产生 $4$ 个线程并发写同一地址的**写-写数据竞态（Write-Write Race）** | 由线程坐标 `local_i` 直接定位唯一负责的元素，绝不在单元素映射核中遍历全局数组 |
| **写地址索引写死（竞争覆盖）** | `out[0] = a[local_i] + 10` | $4$ 个线程同时写 `out[0]`，硬件不保证写入顺序，结果非确定，且 `out[1..3]` 保持为 `0.0` | 读写下标必须保持一致或遵循明确的映射关系 |
| **隐含的越界假设（无 Guard）** | 直接复用本题代码到 `TPB > SIZE` 场景 | 本题省略边界判断仅因 `threadsperblock.x == SIZE` 且 `blockspergrid.x == 1` 恰好对齐；真实场景通常按 32/128/256 线程对齐启动，无 Guard 将越界覆写相邻显存或触发 `CUDA_ERROR_ILLEGAL_ADDRESS` | 当线程总数可能超过数据长度时，必须添加 `if i < size:`（见 [GPU Puzzle 3：Guards](../gpu-p03-guards/)） |
| **多余的屏障同步** | 在赋值前后插入 `cuda.syncthreads()` | 本题线程间完全无数据依赖，插入屏障只会强制整个 Block 等待最慢线程，白白引入调度停顿 | 仅在使用 Shared Memory 进行跨线程数据交换时使用 `cuda.syncthreads()`（见 [GPU Puzzle 8：Shared Memory](../gpu-p08-shared/)） |

## 工程自测题

完成本节后，尝试独立回答以下 3 个问题再展开解析核对：

<details><summary>Q1：如果误将核函数写成 for i in range(4): out[i] = a[i] + 10，problem.check() 为什么“看似可能通过”，它错在哪里？</summary>

由于本题所有线程写入同一个位置 `out[i]` 的计算结果恰好都是相同的确定值 `a[i] + 10`，即使发生并发覆盖竞态，最终内存里留下的数值碰巧仍等于 `[10., 11., 12., 13.]`，因此仅看最终数值的 `problem.check()` 可能无法暴露这个严重 Bug。

但从硬件与 `problem.show()` 视角看，该写法存在三重致命错误：

1. **访存量放大 $4\times$**：`problem.score()` 会立刻暴露每个线程执行了 `4` 次 Global Reads 和 `4` 次 Global Writes，而非最优的 `1` 次读、`1` 次写；
2. **完全丧失并行意义**：原本 $O(1)$ 并行步长退化为每线程 $O(N)$ 串行遍历，随着 $N$ 增大算力与带宽全部浪费在重复计算上；
3. **非幂等操作立即出错**：一旦操作变成 `out[i] += 10` 或规约累加，并发读-改-写竞态会立刻导致结果随机损坏。

</details>

<details><summary>Q2：为什么 CUDA 核函数必须声明为 -> None，而不能像普通 Python 函数那样返回计算好的数组？</summary>

CUDA 核函数采用**异步发射**（Asynchronous Launch）模型：Host（CPU）将核函数启动命令推入 CUDA Stream 队列后立刻返回继续执行后续代码，并不等待 Device（GPU）计算完成。此时计算结果尚未产生，也没有可供 CPU 直接接收的栈返回值通道。因此所有计算输出必须事先在全局显存中分配好缓冲区（即本例的 `out`），以指针参数形式传入核函数，由 GPU 线程原地写回后再经显式或隐式同步读回。

</details>

<details><summary>Q3：若向量长度扩大到 N = 1,000,000，还能继续用 Puzzle 1 的“单 Block + threadIdx.x”方案吗？</summary>

不能。现代 NVIDIA GPU 对单个 Thread Block 的最大线程数有严格硬件上限——通常为 `1024`（`maxThreadsPerBlock = 1024`），超过该值会在内核启动时直接报错 `CUDA_ERROR_INVALID_VALUE`。

处理超过单个 Block 容量的大规模张量，必须同时引入两项机制：

1. 将网格扩展为多个 Block，按 $\text{blockspergrid} = \lceil N / \text{TPB} \rceil$ 启动，并使用全局索引公式 $i = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x$（详见 [GPU Puzzle 6：Blocks](../gpu-p06-blocks/)）；
2. 由于 $\lceil N / \text{TPB} \rceil \cdot \text{TPB} \ge N$，最后一个 Block 通常存在多余线程，因此必须配合 `if i < size:` 越界守卫（详见 [GPU Puzzle 3：Guards](../gpu-p03-guards/)）。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

GPU Puzzle 1 确立了 CUDA 编程最底层的第一性原理：**用线程坐标替代串行循环下标**，让每个线程对各自负责的内存地址执行独立、合并的加载—计算—写回操作。

- **继续下一题**：[GPU Puzzle 2：Zip](../gpu-p02-zip/) —— 扩展到双输入向量 `a` 与 `b` 的同索引对齐读取与合并访存；
- **边界安全进阶**：[GPU Puzzle 3：Guards](../gpu-p03-guards/) —— 解决线程数大于数组长度时的越界访问问题；
- **双轨对照学习**：[Triton Puzzle 1：Constant Add](../triton-p01-const-add/) —— 对比同一算子在 Triton 块级 SPMD 抽象下的写法差异。

</div>
