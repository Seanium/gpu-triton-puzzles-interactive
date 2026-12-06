---
title: GPU Puzzles 1–4：Map、Zip、Guards 与 2D 线程索引
---

本篇对应 Sasha Rush 原版 **GPU Puzzles** 的开篇与前四道基础题（**Puzzle 1: Map**、**Puzzle 2: Zip**、**Puzzle 3: Guards**、**Puzzle 4: Map 2D**）。这四道题都在**单个线程块（Single Block）**内完成，目标是建立最核心的 GPU 编程思维转变：从 CPU 视角的“单线程 `for` 循环遍历数组”，切换到 GPU 的 **SIMT（Single Instruction, Multiple Threads，单指令多线程）** 视角——编写一份核函数（Kernel），由硬件同时在成百上千个线程上并发执行，每个线程仅通过自身的硬件坐标寄存器 `cuda.threadIdx` 决定自己负责处理哪一块数据。

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">Puzzle 1 · Map</div>
1D 单输入逐元素映射，建立 <code>cuda.threadIdx.x</code> 到全局内存地址的一一映射与合并访存直觉。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">Puzzle 2 · Zip</div>
1D 双输入逐元素相加，分析双全局读流的访存计数、寄存器暂存与带宽受限特征。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">Puzzle 3 · Guards</div>
当线程数大于张量长度时，引入边界守卫谓词防越界，剖析 Warp 谓词执行与线程束分化。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">Puzzle 4 · Map 2D</div>
二维线程块 <code>(threadIdx.x, threadIdx.y)</code> 双维边界守卫，以及 Row-Major 内存布局下的合并访存法则。
</div>
</div>

## 前置导读：Numba CUDA 约束与实验框架

原版 GPU Puzzles 采用 **Numba CUDA**，它将 Python 语法的一个严格受限子集即时编译（JIT）为底层 PTX 虚拟指令与 GPU 机器码（SASS）。虽然代码外表类似 Python，但执行语义与原生 CUDA C++ 几乎完全等价。

![GPU Puzzles 官方导图：CUDA 线程网格、线程块与全局内存映射概览](/assets/images/gpu/cuda.png)

<div markdown="1" class="intuition-box">
<div class="box-label">设备端核函数编码铁律（原题 Warning）</div>

1. **禁止高级 Python / NumPy 特性**：核函数运行在 GPU 设备端（Device），不能使用列表推导式、动态内存分配，也**不能**访问 `a.shape`、`a.size` 或 `len(a)` 等 NumPy 元数据属性（当核函数需要数组维度时，宿主端会将其作为标量参数显式传入，例如 `size`）。
2. **仅使用底层标量与显式控制流**：所有 14 道题都只需要基本算术运算（`+`、`*`、整除、取模等）、显式数组下标访问、`for` 循环、`if` 条件判断以及线程私有标量局部变量（编译后直接驻留在线程私有寄存器 Register File 中）。
3. **核函数无返回值（`-> None`）**：CUDA 核函数异步发射到 GPU 流（Stream）中执行，无法通过 `return` 回传张量；计算结果必须原地写入预先分配在全局显存（HBM / Global Memory）中的输出缓冲区 `out`。

</div>

在原版 `lib.py` 框架中，每道题都通过 `CudaProblem(name, fn, inputs, out, args, blockspergrid, threadsperblock, spec)` 封装，并提供两个入口：

- **`problem.show()`**：使用纯 Python 符号追踪器（`Table` / `Scalar` / `Cuda`）按 `blockspergrid` 与 `threadsperblock` 逐块、逐线程模拟执行，输出两部分信息：
  1. **访存评分表（Score, Max Per Thread）**：统计单线程最坏情况下的 `Global Reads`、`Global Writes`、`Shared Reads`、`Shared Writes`。
  2. **数据流连线图（Chalk SVG）**：顶部带颜色的机器人圆点代表块内各个线程（颜色按 `Coord(x, y).enumerate()` 依次映射，先沿 `x` 轴递增、再沿 `y` 轴递增），同色圆点与连线直观展示每个线程从输入数组读取了哪个单元、写入了哪个输出单元。
- **`problem.check()`**：调用 `numba.cuda.jit(fn)[blockspergrid.tuple(), threadsperblock.tuple()](out, *inputs, *args)` 在真实 GPU 上启动核函数，并用 `np.testing.assert_allclose(x, spec(*inputs))` 验证计算结果与参考 `spec` 是否完全一致。

---

## Puzzle 1：Map {#puzzle-1-map}

### 原题规格与约束

实现一个 GPU 核函数，将一维向量 `a` 中每个位置的元素加 `10` 并写入输出向量 `out`。每个元素位置恰好分配 1 个线程。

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
problem.check()
```

| 配置项 | 精确取值 | 说明 |
| :--- | :--- | :--- |
| 参考规范 `spec` | `map_spec(a) = a + 10` | 逐元素加常数 10 |
| 核函数签名 | `call(out, a) -> None` | 仅接收输出缓冲区与单输入向量 |
| 测试张量 | `SIZE = 4`，`a = [0, 1, 2, 3]`，`out = zeros(4)` | 期望输出 `[10, 11, 12, 13]` |
| Grid / Block 配置 | `blockspergrid = Coord(1, 1)`，`threadsperblock = Coord(4, 1)` | 单块 4 线程，精确对齐 `SIZE` |
| 预期代码量 | 约 1 行 | 无越界线程，无需边界判断 |

### 原版可视化图解

![GPU Puzzle 1 (Map) 原版数据流图解：4 个线程各自通过 threadIdx.x 一对一读取输入向量 a 并写入输出向量 out](/assets/images/gpu/gpu_puzzle_1_map_c14_1.svg)

观察上图：顶部有 4 个不同颜色的线程节点，对应 `cuda.threadIdx.x` 分别为 $0, 1, 2, 3$。下方 `Block 0 0` 中，每个线程用相同颜色从输入向量 `a` 的第 $i$ 格拉出一条数据流，直接写入输出向量 `out` 的第 $i$ 格，没有任何跨线程交叉。

### 索引与内存推导

<div markdown="1" class="formula-card">
<div class="box-label">1D 单块双射索引映射</div>

在 `blockspergrid = (1, 1)`、`threadsperblock = (SIZE, 1)` 的配置下，块内唯一线程索引为：

$$\text{local\_i} = \text{threadIdx.x} \in \{0, 1, \dots, \text{SIZE} - 1\}$$

由于线程数与张量元素数严格相等（$\text{blockDim.x} = \text{SIZE}$），每个线程只需独立完成对应下标处的全局读、寄存器标量加与全局写：

$$\text{out}[\text{local\_i}] = a[\text{local\_i}] + 10$$

- **单线程访存开销（Score）**：Global Reads = $1$，Global Writes = $1$，Shared Reads = $0$，Shared Writes = $0$。
- **数据竞争分析**：不同线程写入的全局地址 $\text{out}[0], \text{out}[1], \dots, \text{out}[\text{SIZE}-1]$ 两两互斥，天然不存在写写竞争（WAW Data Race）。

</div>

{% details 思路提示（先思考再展开） %}
1. 不要把 `call` 想象成“处理整个数组的函数”，而要把它看作“**单个线程要执行的指令模板**”。
2. 硬件会并发启动 4 份 `call`，唯一区别在于每份实例读到的内建寄存器 `cuda.threadIdx.x` 不同（分别为 `0, 1, 2, 3`）。
3. 既然已经给了 `local_i = cuda.threadIdx.x`，直接用它对 `a` 取值、加 `10`，再赋值到 `out` 的相同位置即可。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
def map_test(cuda):
    def call(out, a) -> None:
        local_i = cuda.threadIdx.x
        out[local_i] = a[local_i] + 10

    return call
```

**逐行执行剖析**：
- **第 3 行 `local_i = cuda.threadIdx.x`**：读取当前线程在 Block 内 X 维度的硬件特殊寄存器（PTX 指令 `mov.u32 %r1, %tid.x`），存入线程私有寄存器 `local_i`。
- **第 4 行 `out[local_i] = a[local_i] + 10`**：
  1. 计算全局地址 `base(a) + local_i * sizeof(dtype)`，发起全局内存加载指令（`LDG`）将标量读入寄存器；
  2. 在流多处理器（SM）的 ALU/FPU 上执行标量加常数 `10`；
  3. 计算全局地址 `base(out) + local_i * sizeof(dtype)`，发起全局内存存储指令（`STG`）写回显存。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **常见误区：在核函数里写 `for i in range(4)`**。在 GPU SIMT 模型中，循环维度已经被映射到了并行线程维度。如果在 `call` 内部再遍历整个数组，所有 4 个线程会同时重复计算并覆盖同一批地址，既引发写竞争又白白浪费 $4\times$ 的显存带宽。
- **合并访存（Memory Coalescing）**：在 NVIDIA GPU 上，线程以 **32 个为一组组成一个 Warp** 锁步发射指令。当一个 Warp 内相邻线程（$\text{threadIdx.x} = 0, 1, \dots, 31$）访问连续地址 `a[0], a[1], ..., a[31]` 时（步长 $\text{stride} = 1$），对于 FP32 数据，32 个标量恰好构成连续的 $32 \times 4\text{ B} = 128\text{ B}$，完美对齐单个 L1/L2 缓存行（Cache Line）。加载/存储单元（LSU）会将这 32 次独立请求合并为 1 次显存事务，实现接近硬件峰值的带宽利用率。
- **算术强度（Arithmetic Intensity）与带宽瓶颈**：每个元素仅执行 1 次浮点加法（1 FLOP），却需要读 1 次、写 1 次全局显存（FP32 下为 $8\text{ B}$，NumPy 默认 FP64 下为 $16\text{ B}$）。算术强度仅为 $1/8 = 0.125\text{ FLOP/B}$（FP32），远低于现代 GPU 数百 FLOP/B 的屋顶线拐点（Ridge Point），属于纯粹的 **Memory-Bound（显存带宽受限）** 核函数。

---

## Puzzle 2：Zip {#puzzle-2-zip}

### 原题规格与约束

实现一个核函数，将两个等长一维向量 `a` 和 `b` 对应位置的元素相加，并将结果写入 `out`。每个元素位置恰好分配 1 个线程。

```python
def zip_spec(a, b):
    return a + b


def zip_test(cuda):
    def call(out, a, b) -> None:
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 1 lines)

    return call


SIZE = 4
out = np.zeros((SIZE,))
a = np.arange(SIZE)
b = np.arange(SIZE)
problem = CudaProblem(
    "Zip", zip_test, [a, b], out, threadsperblock=Coord(SIZE, 1), spec=zip_spec
)
problem.show()
problem.check()
```

| 配置项 | 精确取值 | 说明 |
| :--- | :--- | :--- |
| 参考规范 `spec` | `zip_spec(a, b) = a + b` | 两向量逐元素求和 |
| 核函数签名 | `call(out, a, b) -> None` | 接收输出数组及两个等长输入向量 |
| 测试张量 | `SIZE = 4`，`a = [0, 1, 2, 3]`，`b = [0, 1, 2, 3]` | 期望输出 `[0, 2, 4, 6]` |
| Grid / Block 配置 | `blockspergrid = Coord(1, 1)`，`threadsperblock = Coord(4, 1)` | 单块 4 线程，精确对齐 `SIZE` |
| 预期代码量 | 约 1 行 | 每线程 2 次全局读、1 次全局写 |

### 原版可视化图解

![GPU Puzzle 2 (Zip) 原版数据流图解：每个线程同时读取向量 a 与 b 的两条全局数据流并汇入输出向量 out](/assets/images/gpu/gpu_puzzle_2_zip_c17_1.svg)

相比 Puzzle 1，每个输出格子 `out[i]` 现在汇聚了来自 `a[i]` 与 `b[i]` 的**两条同色连线**，清晰对应每个线程执行 2 次 Global Read 与 1 次 Global Write。

### 索引与内存推导

<div markdown="1" class="formula-card">
<div class="box-label">双输入同构地址映射</div>

对所有 $\text{local\_i} = \text{threadIdx.x} \in \{0, 1, \dots, \text{SIZE}-1\}$：

$$\text{out}[\text{local\_i}] = a[\text{local\_i}] + b[\text{local\_i}]$$

- **单线程访存开销（Score）**：Global Reads = $2$，Global Writes = $1$，Shared Reads = $0$，Shared Writes = $0$。
- **总线访存总量**：相比 Map 的 $2 \cdot \text{SIZE}$ 个元素传输，Zip 需传输 $3 \cdot \text{SIZE}$ 个元素（2 读 1 写）。

</div>

{% details 思路提示（先思考再展开） %}
1. `a`、`b`、`out` 三者具有完全相同的一维长度与下标对齐关系。
2. 线程 `local_i` 同时负责读取 `a[local_i]` 和 `b[local_i]`，相加后写回 `out[local_i]`。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
def zip_test(cuda):
    def call(out, a, b) -> None:
        local_i = cuda.threadIdx.x
        out[local_i] = a[local_i] + b[local_i]

    return call
```

**逐行执行剖析**：
- **第 3 行 `local_i = cuda.threadIdx.x`**：获取当前线程在块内的 X 坐标。
- **第 4 行 `out[local_i] = a[local_i] + b[local_i]`**：当前线程连续发出两条相互独立的全局加载指令（分别加载 `a[local_i]` 与 `b[local_i]` 到两个私有寄存器），待两个操作数都从显存返回后执行加法并写回 `out[local_i]`。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **指令级并行（ILP）掩盖访存延迟**：由于读取 `a[local_i]` 与 `b[local_i]` 彼此没有数据依赖，编译器通常会将两条 `LDG` 指令背靠背连续发射（Back-to-Back Issue），然后再在 `FADD` 指令处等待两者的 Scoreboard 就绪位。这种把两次显存访问的数百个时钟周期延迟重叠起来的技术，是 GPU 隐藏高 HBM 延迟的基础手段之一。
- **更低的算术强度**：Zip 每完成 1 次加法需要搬运 3 个标量（FP32 下 $12\text{ B}$），算术强度进一步降至 $1/12 \approx 0.083\text{ FLOP/B}$。这也是后续深度学习编译器（如 Triton、TorchInductor）极力推行**算子融合（Kernel Fusion）**的根本原因——把连续多个 Map/Zip 融合进同一个核函数，中间结果留在寄存器中，避免反复写回和重读 HBM。
- **隐含脆弱假设**：Puzzle 1 与 Puzzle 2 都隐含了 $\text{blockDim.x} = \text{SIZE}$ 的强假设。一旦实际启动的线程数超过张量长度，上述代码就会直接越界访问非法地址——这正是 Puzzle 3 要解决的核心问题。

---

## Puzzle 3：Guards {#puzzle-3-guards}

### 原题规格与约束

实现一个核函数，将向量 `a` 的每个位置加 `10` 并存入 `out`。与 Puzzle 1 的关键区别在于：**启动的线程数多于数组元素个数**（8 个线程处理长度为 4 的向量）。

```python
def map_guard_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 2 lines)

    return call


SIZE = 4
out = np.zeros((SIZE,))
a = np.arange(SIZE)
problem = CudaProblem(
    "Guard",
    map_guard_test,
    [a],
    out,
    [SIZE],
    threadsperblock=Coord(8, 1),
    spec=map_spec,
)
problem.show()
problem.check()
```

| 配置项 | 精确取值 | 说明 |
| :--- | :--- | :--- |
| 参考规范 `spec` | `map_spec(a) = a + 10` | 逐元素加常数 10 |
| 核函数签名 | `call(out, a, size) -> None` | 新增标量参数 `size` 告知有效长度 |
| 测试张量与标量参数 | `SIZE = 4`，`a = [0, 1, 2, 3]`，额外 `args = [SIZE]` | 有效下标仅为 `0, 1, 2, 3` |
| Grid / Block 配置 | `blockspergrid = Coord(1, 1)`，`threadsperblock = Coord(8, 1)` | 块内启动 8 个线程，其中 4 个越界 |
| 预期代码量 | 约 2 行 | 引入 `if` 边界守卫 |

### 原版可视化图解

![GPU Puzzle 3 (Guards) 原版数据流图解：顶部启动了 8 个线程，但仅前 4 个线程通过 Guard 参与 a 到 out 的读写](/assets/images/gpu/gpu_puzzle_3_guards_c21_1.svg)

请注意对比上图与 Puzzle 1 的图解：顶部排列了 **8 个**线程圆点（`tid = 0..7`），但下方 `a` 和 `out` 只有 4 个元素。线程 `4, 5, 6, 7` 没有任何连线——它们被边界守卫（Guard）安全屏蔽，未发起任何全局内存读写。

### 索引与内存推导

<div markdown="1" class="formula-card">
<div class="box-label">1D 边界守卫谓词（Boundary Guard Predicate）</div>

设线程块尺寸为 $T = \text{blockDim.x} = 8$，有效张量长度为 $N = \text{size} = 4$。硬件启动的线程索引集合为：

$$\text{local\_i} = \text{threadIdx.x} \in \{0, 1, 2, 3, 4, 5, 6, 7\}$$

数组合法地址空间为 $[0, N) = \{0, 1, 2, 3\}$。因为硬件寄存器 `threadIdx.x` 恒为非负整数（$\text{local\_i} \ge 0$），有效活跃线程集合由严格小于条件界定：

$$\mathcal{P}(\text{local\_i}) \equiv (\text{local\_i} < \text{size})$$

- 当 $\mathcal{P}(\text{local\_i}) = \text{True}$（$\text{local\_i} \in \{0, 1, 2, 3\}$）：执行 `out[local_i] = a[local_i] + 10`，Global Reads = $1$，Global Writes = $1$。
- 当 $\mathcal{P}(\text{local\_i}) = \text{False}$（$\text{local\_i} \in \{4, 5, 6, 7\}$）：跳过所有内存访问，Global Reads = $0$，Global Writes = $0$。

</div>

通过下方交互模拟器拖动有效张量长度 `N` 与 Block 内线程数 `TPB`，直观观察哪些线程处于活跃计算状态、哪些线程被 `GUARD` 拦截，以及缺失 Guard 时的越界风险：

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

{% details 思路提示（先思考再展开） %}
1. 为什么函数签名从 `call(out, a)` 变成了 `call(out, a, size)`？因为在 GPU 核函数中无法读取 `a.shape[0]`，必须依靠显式传入的 `size` 判断当前线程是否越界。
2. 数组下标从 `0` 开始，合法范围是 `0, 1, ..., size - 1`。用一条 `if` 语句把 `out[local_i] = a[local_i] + 10` 包裹起来即可。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
def map_guard_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        if local_i < size:
            out[local_i] = a[local_i] + 10

    return call
```

**逐行执行剖析**：
- **第 3 行 `local_i = cuda.threadIdx.x`**：所有 8 个线程都会执行该行，分别拿到 `0` 到 `7`。
- **第 4 行 `if local_i < size:`**：在硬件上生成每个线程独立的谓词寄存器（Predicate Register，`%p1`）。线程 `0..3` 的 `%p1 = 1`，线程 `4..7` 的 `%p1 = 0`。
- **第 5 行 `out[local_i] = a[local_i] + 10`**：仅谓词为真的通道（Active Lanes）真正向内存子系统发出 `LDG` 和 `STG` 请求；被屏蔽的通道不会触发任何访存，也不修改显存。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **为什么真实 GPU 内核几乎总会有“多余线程”？**
  CUDA 硬件以 **32 线程的 Warp** 为最小执行单元，通常要求 `threadsperblock` 取 32 的整数倍（如 128、256、512）以最大化 SM 的硬件占用率（Occupancy）。但真实机器学习任务的张量维度 $N$ 往往不是 32 或 256 的整数倍（例如词表大小 $N = 50257$ 或任意序列长度）。按照向上取整公式 $\lceil N / \text{TPB} \rceil$ 启动网格后，最后一个线程块的尾部必然存在 $(\lceil N / \text{TPB} \rceil \cdot \text{TPB} - N)$ 个越界线程。因此，**边界 Guard 是几乎所有实用 CUDA 核函数的标准标配**。
- **Off-by-One 错误（`<=` 与 `<`）**：误写 `if local_i <= size:` 会放行 `local_i == size` 这 1 个越界线程。在 `lib.py` 的模拟器中会立刻触发 `assert False, "bad size"`；但在真实 GPU 上，越界 1 个元素往往**不会立即报错**，而是静默篡改相邻显存分配块的数据（Silent Data Corruption），或产生难以定位的异步 `CUDA_ERROR_ILLEGAL_ADDRESS`。
- **Warp Divergence（线程束分化）与谓词执行（Predicated Execution）**：
  当同一 Warp 内部分线程满足 `local_i < size`、另一部分不满足时，硬件通过 **32-bit 活跃执行掩码（Active Mask）** 控制哪些通道生效。对于本例这种无 `else` 且分支体极短的 Guard，编译器不会生成昂贵的分支跳转指令，而是直接采用 **指令谓词化（Predication，如 `@%p1 ld.global`、`@%p1 st.global`）**——非活跃通道在对应周期空转屏蔽。更重要的是，在一个包含数千个 Warp 的网格中，只有**末尾最多 1 个 Warp** 会出现部分通道屏蔽，对整体吞吐量的影响几乎为零。
- **提前预警（为后续共享内存章节埋下伏笔）**：这里的 `if local_i < size:` 内部不包含同步屏障；从 Puzzle 8 开始引入 `cuda.syncthreads()` 后，必须牢记**绝不可将 `cuda.syncthreads()` 放在会导致部分线程跳过的 `if` 分支内部**，否则到达屏障的线程将无限等待被 Guard 跳过的线程，导致整个线程块永久死锁（Deadlock）。

---

## Puzzle 4：Map 2D {#puzzle-4-map-2d}

### 原题规格与约束

实现一个核函数，将二维**方阵** `a` 中每个位置的元素加 `10` 并存入二维输出数组 `out`。在二维网格的**两个方向**上，启动的线程数都多于张量维度。

```python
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
problem.check()
```

| 配置项 | 精确取值 | 说明 |
| :--- | :--- | :--- |
| 参考规范 `spec` | `map_spec(a) = a + 10` | 对 2D 方阵逐元素加 10 |
| 核函数签名 | `call(out, a, size) -> None` | 给定 `local_i = cuda.threadIdx.x`、`local_j = cuda.threadIdx.y` |
| 测试张量与标量参数 | `SIZE = 2`，`a = [[0, 1], [2, 3]]`，`args = [SIZE]` | 期望输出 `[[10, 11], [12, 13]]` |
| Grid / Block 配置 | `blockspergrid = Coord(1, 1)`，`threadsperblock = Coord(3, 3)` | 块内启动 $3 \times 3 = 9$ 线程，有效位置仅 $2 \times 2 = 4$ 个 |
| 预期代码量 | 约 2 行 | 必须同时守卫 `local_i` 与 `local_j` 两个维度 |

### 原版可视化图解

![GPU Puzzle 4 (Map 2D) 原版数据流图解：3x3 共 9 个线程中，仅左上角 2x2 的 4 个线程通过双维 Guard 访问二维数组](/assets/images/gpu/gpu_puzzle_4_map_2d_c24_1.svg)

观察顶部 $3 \times 3$ 排布的 9 个线程圆点：仅坐标落在 $\{0, 1\} \times \{0, 1\}$ 的 4 个线程与下方 $2 \times 2$ 矩阵 `a`、`out` 建立连线；右侧一列（`local_i == 2`）和底部一行（`local_j == 2`）的 5 个线程全部被双维 Guard 拦截。

### 索引与内存推导

<div markdown="1" class="formula-card">
<div class="box-label">2D 线程坐标域与双维联合 Guard</div>

CUDA 允许一个 Block 在硬件上声明为最多三维的逻辑索引空间 `(threadIdx.x, threadIdx.y, threadIdx.z)`。本题配置 `threadsperblock = Coord(3, 3)`，所有 9 个线程的二维坐标构成的笛卡尔积为：

$$(\text{local\_i}, \text{local\_j}) = (\text{threadIdx.x}, \text{threadIdx.y}) \in \{0, 1, 2\} \times \{0, 1, 2\}$$

而 $2 \times 2$ 方阵的合法索引集合为 $\{0, \dots, \text{size}-1\} \times \{0, \dots, \text{size}-1\}$。因此，线程合法的充要条件是两维下标**同时**小于 `size`（逻辑与 $\land$）：

$$\mathcal{P}(\text{local\_i}, \text{local\_j}) \equiv (\text{local\_i} < \text{size}) \land (\text{local\_j} < \text{size})$$

满足条件时执行二维元素更新：

$$\text{out}[\text{local\_i}, \text{local\_j}] = a[\text{local\_i}, \text{local\_j}] + 10$$

- **活跃线程数**：$2 \times 2 = 4$ 个线程（$(0,0),(1,0),(0,1),(1,1)$）。
- **被屏蔽线程数**：$3 \times 3 - 2 \times 2 = 5$ 个线程（$(2,0),(2,1),(0,2),(1,2),(2,2)$）。
- **单线程访存开销（Score）**：Global Reads = $1$，Global Writes = $1$，Shared Reads = $0$，Shared Writes = $0$。

</div>

{% details 思路提示（先思考再展开） %}
1. 二维数组在 Numba CUDA 中支持直接使用 `a[local_i, local_j]` 与 `out[local_i, local_j]` 语法进行二维下标访问（底层编译器会自动根据步长折叠成线性地址）。
2. 检查越界条件时，请确认坐标 `(0, 2)` 和 `(2, 0)` 是否合法——它们虽然有一维小于 `2`，但另一维已经越界，因此必须用逻辑与 `and` 连接两个条件。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
def map_2D_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        local_j = cuda.threadIdx.y
        if local_i < size and local_j < size:
            out[local_i, local_j] = a[local_i, local_j] + 10

    return call
```

**逐行执行剖析**：
- **第 3–4 行**：分别读取硬件寄存器 `threadIdx.x` 与 `threadIdx.y`。
- **第 5 行 `if local_i < size and local_j < size:`**：仅当两个维度都严格位于 `[0, size)` 内时才放行，精准排除右边缘（`local_i == 2`）、下边缘（`local_j == 2`）及右下角（`(2, 2)`）共 5 个越界线程。
- **第 6 行 `out[local_i, local_j] = a[local_i, local_j] + 10`**：Numba 在编译期依据传入 NumPy 数组的描述符（包含维度与步长 `strides`）自动生成线性偏移计算 `base + local_i * stride_0 + local_j * stride_1`，完成全局读、加 `10` 与全局写回。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **致命逻辑 Bug：把 `and` 误写成 `or` 或漏写一维检查**。
  若误写为 `if local_i < size or local_j < size:`，则 `(0, 2)`、`(1, 2)`、`(2, 0)`、`(2, 1)` 四个单边越界线程依然会通过检查并触发非法内存访问。同理，面对生产环境中的非方阵 $M \times N$，绝不能共用单个 `size`，而应显式传入 `(M, N)` 并写成 `if row < M and col < N:`。

#### 进阶硬件洞察：`threadIdx.x` 映射行还是映射列？（2D 合并访存法则）

在物理硬件上，2D 线程块始终按 **X 优先（X-fastest）** 的固定规则线性化为 1D Warp 序列（原版 `lib.py` 的 `Coord.enumerate()` 也严格复现了这一硬件顺序）：

$$\text{linear\_tid} = \text{threadIdx.y} \cdot \text{blockDim.x} + \text{threadIdx.x}$$

这意味着**同一个 Warp 内部相邻的 32 个线程，变化最快的是 `threadIdx.x`（每次加 1），而 `threadIdx.y` 保持不变**。另一方面，NumPy 与 PyTorch 默认采用 **Row-Major（行优先 / C-order）** 存储，二维矩阵元素 `a[row, col]` 的物理字节地址为：

$$\text{addr}(a[\text{row}, \text{col}]) = \text{base}(a) + (\text{row} \cdot N + \text{col}) \cdot \text{sizeof}(\text{dtype})$$

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>教学坐标写法：a[threadIdx.x, threadIdx.y]</h4>
与原版脚手架命名 <code>local_i = threadIdx.x, local_j = threadIdx.y</code> 及 Chalk 2D 坐标系直观对齐。但在大规模行优先矩阵（如 $N = 1024$）上，同一 Warp 内相邻线程（<code>threadIdx.x</code> 递增）跨行访问同一列，相邻线程物理地址间隔高达 $N \times 4\text{ B} = 4096\text{ B}$（<strong>非合并跨步访存</strong>），会产生多达 32 次独立显存事务。
</div>
<div markdown="1" class="compare-card">
<h4>生产级合并写法：a[threadIdx.y, threadIdx.x]</h4>
令 <code>row = threadIdx.y</code>、<code>col = threadIdx.x</code>。同一 Warp 内相邻线程的 <code>col</code> 连续递增 1，访问的物理地址完全连续（步长为 1 个元素），硬件内存控制器可将其完美合并为单次 128B Cache Line 事务。对本题方阵而言，两种索引顺序数学结果完全等价，但后者在真实 GPU 上带宽高出数倍至十余倍。
</div>
</div>

在 GPU Puzzles 后续涉及 2D 坐标的题目（如 Puzzle 5、7、14）中，请继续保持对“脚手架逻辑坐标系”与“物理 Row-Major 合并轴”之间区别的清醒认识——到 Triton Puzzles（Part 6 起）我们显式构造 2D 指针偏移 `off_0[:, None] * N1 + off_1[None, :]` 时，这一内存布局直觉将直接决定访存效率。

---

## 本章小结与下节预告

| 题目 | 维度 | 启动配置 `(Grid, Block)` | 每线程最大访存 `(GR / GW / SR / SW)` | 边界守卫谓词 | 核心硬件概念 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **P1 · Map** | 1D | `(1,1)`, `(4,1)` | `1 / 1 / 0 / 0` | 无（$T = N$） | SIMT 映射、1D 合并访存、带宽受限 |
| **P2 · Zip** | 1D | `(1,1)`, `(4,1)` | `2 / 1 / 0 / 0` | 无（$T = N$） | 双输入流 ILP 隐藏延迟、算术强度下降 |
| **P3 · Guards** | 1D | `(1,1)`, `(8,1)` | `1 / 1 / 0 / 0` | `local_i < size` | Warp 粒度冗余线程、谓词执行与越界防护 |
| **P4 · Map 2D** | 2D | `(1,1)`, `(3,3)` | `1 / 1 / 0 / 0` | `local_i < size and local_j < size` | 2D 线程坐标、`linear_tid` 规则与 Row-Major 合并访存 |

<div markdown="1" class="takeaway">
<strong>核心要点回顾</strong>：这 4 道题全部运行在<strong>单个线程块</strong>之内（<code>blockspergrid = Coord(1, 1)</code>），但在真实 CUDA 硬件上，单个 Block 最多只能容纳 <strong>1024 个线程</strong>。一旦张量长度超过单块上限（例如上百万个元素），我们就必须启动多个 Block 并引入二级全局寻址公式 <code>blockIdx * blockDim + threadIdx</code>。在下一章 <strong>Part 2（GPU Puzzles 5–7）</strong> 中，我们将先用 2D 线程坐标实现张量广播（Broadcast），随后正式跨越单块限制，进入 1D 与 2D 多块分治（Blocks / Blocks 2D）。
</div>
