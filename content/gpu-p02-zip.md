---
title: GPU Puzzle 2：Zip（双向量逐元素相加）
---

在 [GPU Puzzle 1：Map](../gpu-p01-map/) 中，每个线程对单个输入向量 `a` 执行加常数映射 `a[i] + 10`。**GPU Puzzle 2：Zip** 将单输入一元映射扩展为**双输入二元逐元素算子**（Element-wise Binary Op）：在同一线程块内，每个线程以相同的 1D 线程坐标 `cuda.threadIdx.x` 同时索引两个全局内存向量 `a` 与 `b`，将两者相加后写回输出向量 `out`。

尽管核心实现依然只有一行，但 Zip 是深度学习中所有逐元素双输入核（如残差连接 `x + y`、门控乘法 `a * b`、梯度累加）的最小原型。本节将从张量规格、`lib.py` 符号追踪机制、Warp 合并访存与 Roofline 算术强度出发，建立完整的硬件级认知。

## 题目规格、张量布局与原版数据流图

### 任务定义与数学规范

- **题目要求**（上游原文）：Implement a kernel that adds together each position of `a` and `b` and stores it in `out`. You have 1 thread per position.
- **数学定义**：给定两个等长一维向量 $a, b \in \mathbb{R}^{N}$（本题测试规模 $N = \text{SIZE} = 4$），计算输出向量 $\text{out} \in \mathbb{R}^{N}$：

$$\text{out}[i] = a[i] + b[i], \quad \forall i \in \{0, 1, \dots, N-1\}$$

### 启动配置与硬件访存指标

下表汇总了 Puzzle 2 的张量规格、CUDA 网格启动参数以及 `lib.py` 符号追踪器对应的单线程访存指标：

| 维度 | 具体规格 | 硬件与框架说明 |
| :--- | :--- | :--- |
| **输入张量** | `a`: shape `(4,)`；`b`: shape `(4,)` | 均由 `np.arange(4)` 初始化为 `[0, 1, 2, 3]`，分别位于全局内存（Global Memory）两段独立基址 |
| **输出张量** | `out`: shape `(4,)` | 由 `np.zeros((4,))` 初始化，内核通过原地写回更新 |
| **Grid 配置** | `blockspergrid = Coord(1, 1)`（默认值） | 仅启动 1 个线程块 `Block(0, 0)`，因此 `cuda.blockIdx.x == 0` |
| **Block 配置** | `threadsperblock = Coord(4, 1)` | 块内启动 $4 \times 1 = 4$ 个线程，线程数与元素数严格 $1:1$ 对齐 |
| **额外标量参数** | 无（`args = ()`） | 本题无需传入 `size`，边界恰好对齐（越界保护将在 [GPU Puzzle 3：Guards](../gpu-p03-guards/) 引入） |
| **目标访存得分** | Global Reads = `2`，Global Writes = `1`，Shared Reads = `0`，Shared Writes = `0` | 单线程最大值（Max Per Thread）；相比 Puzzle 1 的 `1 Read / 1 Write`，多出 1 次对 `b` 的全局读 |

![GPU Puzzle 2（Zip）原版 Chalk 初始结构图：顶部 4 个彩色机器人对应 Block(0, 0) 内 threadIdx.x = 0, 1, 2, 3 四个并行线程；左侧上下排列两个长度为 4 的全局输入向量 a 与 b，右侧为长度为 4 的输出向量 out；填入内核逻辑后，每个线程会分别从同索引位置的 a[local_i] 与 b[local_i] 引出两条同色数据流边并汇聚至 out[local_i]](/assets/images/gpu/gpu_puzzle_2_zip_c17_1.svg)

<div class="intuition-box">

<div class="box-label">如何阅读原版 Chalk 数据流图</div>

上游 Notebook 在执行初始空白代码（Cell 17）时生成的正是上图：此时 `out` 中没有任何写入边（`Global Reads = 0`、`Global Writes = 0`）。当你补全核函数后再次运行 `problem.show()`：

1. 顶部 4 个机器人按 `Coord(4, 1).enumerate()` 从左到右依次分配红、橙、黄、黄绿四种颜色，分别代表 `threadIdx.x = 0, 1, 2, 3`。
2. 每个线程会在向量 `a` 的第 `local_i` 格和向量 `b` 的第 `local_i` 格各落下一个同色圆点，再通过两条同色弧线汇入 `out` 的第 `local_i` 格并用同色粗框标出写目标。
3. 所有弧线互相平行、互不交叉，直观表明**任意两个线程之间既没有数据依赖，也没有共享同一输出单元的写冲突**。

</div>

## 原版起始代码与测试脚手架

以下为上游 Notebook（Cells 17 & 19）的完整起始代码与校验入口（未作任何删节）：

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
```

完成核函数填写后，调用以下校验单元将真实 CUDA 内核（或 `NUMBA_ENABLE_CUDASIM=1` 模拟器）的计算结果与 `zip_spec(a, b)` 逐元素比对：

```python
problem.check()
```

### 测试框架如何绑定双输入参数

在 `upstream-gpu/lib.py` 中，`CudaProblem` 通过解包列表 `[a, b]` 将参数传入 `call(out, a, b)`：

1. **符号追踪模式（`problem.show()` $\to$ `run_python()`）**：框架按 `args = ["a", "b", "c", "d"]` 依次将输入包装为 `Table("a", a)` 与 `Table("b", b)`，输出包装为 `Table("out", out)`。当线程执行 `a[local_i] + b[local_i]` 时：
   - `Table.__getitem__` 先检查维度匹配与上界，分别返回符号对象 `Scalar(("a", local_i))` 与 `Scalar(("b", local_i))`；
   - `Scalar.__add__` 识别到右操作数同样是 `Scalar`（不同于 Puzzle 1 中的整型常量 `10`），因此构造出包含**两个源地址**的 `ScalarHistory("+", [Scalar(("a", local_i)), Scalar(("b", local_i))])`；
   - `Table.__setitem__` 将该历史记录写入 `out.incoming`，最终由 `score()` 统计出单线程 `Global Reads = 2`、`Global Writes = 1`。
2. **数值校验模式（`problem.check()` $\to$ `run_cuda()`）**：框架将真实 `numba.cuda` 注入 `zip_test`，编译 `@cuda.jit` 核函数并按 `[(1, 1), (4, 1)]` 启动，随后用 `np.testing.assert_allclose(out, a + b)` 验证全部 4 个元素均为 `[0, 2, 4, 6]`。

## 硬件执行模型、寻址与访存复杂度推导

### 第一步：单块 1D 全局索引简化与字节地址映射

CUDA 的通用一维全局线程索引公式为：

$$i = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x$$

在本题的启动配置下，`blockspergrid = Coord(1, 1)` 决定了所有线程均满足 $\text{blockIdx}.x = 0$，且 `threadsperblock = Coord(4, 1)` 决定了 $\text{blockDim}.x = 4$ 且 $\text{threadIdx}.x \in \{0, 1, 2, 3\}$。代入通用公式得：

$$i = 0 \cdot 4 + \text{threadIdx}.x = \text{threadIdx}.x = \text{local\_i}$$

因此，线程坐标 `local_i` 与三个张量的元素下标构成严格双射 $f: \{0,1,2,3\} \to \{0,1,2,3\}$，$f(t) = t$。

进一步展开到显存物理/虚拟字节地址：设每个张量元素占用 $s$ 字节（FP32 下 $s = 4$，FP64 下 $s = 8$），三个张量在全局内存中的起始基址分别为 $\text{base}_a$、$\text{base}_b$ 与 $\text{base}_{\text{out}}$，则编号为 $t = \text{threadIdx}.x$ 的线程在本次执行中访问的三处字节地址为：

$$\begin{aligned}
\text{addr}_a(t) &= \text{base}_a + t \cdot s \\
\text{addr}_b(t) &= \text{base}_b + t \cdot s \\
\text{addr}_{\text{out}}(t) &= \text{base}_{\text{out}} + t \cdot s
\end{aligned}$$

对任意两个相邻线程 $t$ 与 $t + 1$，在同一数组上的地址差分恒为单个元素宽度：

$$\Delta \text{addr}_a = \text{addr}_a(t+1) - \text{addr}_a(t) = s, \quad \Delta \text{addr}_b = s, \quad \Delta \text{addr}_{\text{out}} = s$$

这种步长为 1 个元素的连续访问模式满足 **全局内存合并访问**（Coalesced Memory Access）的最优条件。

### 第二步：SIMT 指令流水与单线程无竞态证明

在 GPU 的流多处理器（SM）上，同一 Warp（32 个线程为一组；本题只有 4 个有效线程，全部落在 Warp 0 的前 4 条 Lane 上）以锁步方式执行同一指令流。单个线程对 `out[local_i] = a[local_i] + b[local_i]` 的底层指令流水可拆解为 4 个步骤：

1. **第一次全局加载（`LDG`）**：从 $\text{addr}_a(t)$ 读取元素至线程私有寄存器 $r_a$；
2. **第二次全局加载（`LDG`）**：从 $\text{addr}_b(t)$ 读取元素至线程私有寄存器 $r_b$；
3. **ALU 标量加法（`FADD` / `IADD`）**：在线程所属 CUDA Core 上计算 $r_c \leftarrow r_a + r_b$；
4. **全局存储（`STG`）**：将 $r_c$ 写回 $\text{addr}_{\text{out}}(t)$。

**为何完全不需要 `cuda.syncthreads()`？** 考察任意两个不同线程 $t_1 \neq t_2$ 的读写集合：

- 读集合：$R(t) = \{a[t], b[t]\}$；
- 写集合：$W(t) = \{\text{out}[t]\}$。

由于输入与输出张量占据互不相交的内存区域，且写地址映射 $t \mapsto \text{out}[t]$ 为单射，故对所有 $t_1 \neq t_2$ 恒有：

$$W(t_1) \cap W(t_2) = \emptyset \quad (\text{无 WAW 写冲突}), \qquad W(t_1) \cap R(t_2) = \emptyset \quad (\text{无 RAW/WAR 跨线程依赖})$$

各线程之间完全独立，因此既不需要片上共享内存（Shared Memory），也不需要任何块内同步屏障。

### 第三步：Warp 访存事务数与 Roofline 算术强度推导

将规模推广到真实 GPU 上的大规模 FP32 向量（元素宽度 $s = 4\text{ B}$，每个 Warp 满载 32 个活跃线程），逐项推导 Zip 与 Map 的带宽效率差异：

<div class="formula-card">

<div class="box-label">核心推导：Warp 合并事务与 Roofline 算术强度对比</div>

**1. 单个 Warp 的连续字节跨度与缓存行事务数**

当基址按 128 B 对齐时，一个满载 Warp（32 线程）访问任意一个 FP32 数组的字节跨度为：

$$L_{\text{warp}} = 32 \times 4\text{ B} = 128\text{ B}$$

现代 NVIDIA GPU 的 L1 缓存行宽度为 $128\text{ B}$，L2/HBM 最小访存扇区（Sector）为 $32\text{ B}$。因此单条向量化访问只需：

$$N_{\text{sector}} = \frac{128\text{ B}}{32\text{ B}} = 4 \text{ 个扇区（即恰好 1 条 L1 缓存行事务）}$$

整个 Zip 核函数每个 Warp 共执行 2 次 `LDG`（读 `a`、读 `b`）与 1 次 `STG`（写 `out`），合计仅产生 $3 \times 128\text{ B} = 384\text{ B}$ 的有效流量，**缓存行利用率为 $100\%$，无任何浪费字节**。

**2. 算术强度（Arithmetic Intensity, AI）的显式展开**

每个输出元素完成 $1\text{ FLOP}$（一次加法），需要搬运的全局内存总字节数为：

$$\begin{aligned}
B_{\text{Map}} &= (1\text{ read} + 1\text{ write}) \times s = 2s \text{ Bytes} \\
B_{\text{Zip}} &= (2\text{ reads} + 1\text{ write}) \times s = 3s \text{ Bytes}
\end{aligned}$$

代回算术强度定义 $\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}}$（以 FP32，$s = 4\text{ B}$ 为例）：

$$\text{AI}_{\text{Map}} = \frac{1}{2 \times 4} = 0.125\text{ FLOP/B}, \qquad \text{AI}_{\text{Zip}} = \frac{1}{3 \times 4} = \frac{1}{12} \approx 0.0833\text{ FLOP/B}$$

以一块 HBM 带宽 $\text{BW}_{\text{HBM}} = 2000\text{ GB/s}$、FP32 峰值算力 $P_{\text{peak}} = 60\text{ TFLOP/s}$ 的典型数据中心 GPU 为例，其硬件拐点（Ridge Point）为：

$$\text{AI}_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}} = \frac{60 \times 10^{12}}{2000 \times 10^{9}} = 30\text{ FLOP/B}$$

由于 $\text{AI}_{\text{Zip}} \approx 0.0833 \ll 30$，Zip 的理论可达吞吐被死死压在带宽屋檐下：

$$\text{Perf}_{\text{Zip}} = \min\big(P_{\text{peak}},\ \text{AI}_{\text{Zip}} \times \text{BW}_{\text{HBM}}\big) = \frac{1}{12} \times 2000 \approx 166.7\text{ GFLOP/s}$$

这仅占 GPU 算力峰值的 $0.28\%$。且输入元素复用因子 $R = 1$（每个 `a[i]` 与 `b[i]` 全局只读一次），因此**任何片上 Shared Memory 缓存都无法降低 Zip 的 HBM 访存量**；在工程中加速此类算子的唯一途径是**算子融合**（如将 `a + b` 与前后的激活函数或归一化融进同一个核函数，避免中间结果往返 HBM——这正是 [Triton Puzzle 5：Fused Outer Multiplication](../triton-p05-fused-outer-mul/) 的核心思想）。

</div>

### 第四步：单块 1:1 线程对齐交互验证与越界预演

在进入题解之前，使用下方交互模拟器直观检验线程数 `TPB` 与向量长度 `N` 之间的对齐关系：

- **复现 Puzzle 2 工况**：将 **有效张量长度 N** 设为 `4`、**Block 内线程数 TPB** 设为 `4`，观察 `tid=0..3` 与 `out[0..3]` 形成零空转的精确 $1:1$ 满载映射；
- **预演 Puzzle 3 风险**：保持 `N = 4` 不变，将 **TPB** 拖高至 `8`（或将 `N` 降至 `3`），观察末尾多出的线程如何在缺少 Guard 时立刻触发越界写内存风险。

<div class="interactive-widget" data-widget="pz-thread-grid"></div>

### 横向对比：从 Map 到 Zip 再到 Guards 与 Triton

| 题目 | 核函数签名 | 每线程/每块访存特征 | 越界保护 | 核心演进点 |
| :--- | :--- | :--- | :--- | :--- |
| [GPU P1：Map](../gpu-p01-map/) | `call(out, a)` | 1 Global Read，1 Global Write | 无需（$N = \text{TPB}$） | 建立单块 1D `threadIdx.x` 标量映射 |
| **GPU P2：Zip（本题）** | `call(out, a, b)` | **2 Global Reads**，1 Global Write | 无需（$N = \text{TPB}$） | 双基址指针同索引对齐读、合并访存与低算术强度特征 |
| [GPU P3：Guards](../gpu-p03-guards/) | `call(out, a, size)` | 1 Global Read，1 Global Write | `if local_i < size:` | 打破 $N = \text{TPB}$ 假设，引入线程边界守卫与 Warp 掩码 |
| [GPU P5：Broadcast](../gpu-p05-broadcast/) | `call(out, a, b, size)` | 2 Global Reads，1 Global Write | 双维 Guard | 同样是 `zip_spec(a, b)`，但两输入不再同索引，而是 2D 外积广播 |
| [Triton P1：Const Add](../triton-p01-const-add/) | `add_kernel(x_ptr, z_ptr, N0, B0)` | 块级向量 `tl.load` / `tl.store` | 单块对齐（P2 引入 `mask`） | 从单线程标量寻址抬升为 Block 级向量指针寻址 |

## 完整参考题解与逐行剖析

建议先独立在脑中或本地补全 `# FILL ME IN` 处的一行代码，再展开下方折叠卡片核对参考实现与 `lib.py` 运行输出。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现代码

```python
def zip_spec(a, b):
    return a + b


def zip_test(cuda):
    def call(out, a, b) -> None:
        local_i = cuda.threadIdx.x
        out[local_i] = a[local_i] + b[local_i]

    return call


SIZE = 4
out = np.zeros((SIZE,))
a = np.arange(SIZE)
b = np.arange(SIZE)
problem = CudaProblem(
    "Zip", zip_test, [a, b], out, threadsperblock=Coord(SIZE, 1), spec=zip_spec
)
problem.show()
```

### 逐行剖析

1. **`local_i = cuda.threadIdx.x`**
   从硬件特殊寄存器（PTX 中的 `%tid.x`）读取当前线程在 Block 内的 X 轴局部编号。由于本题启动了 `Coord(4, 1)`，4 个并行线程拿到的 `local_i` 依次为 `0`、`1`、`2`、`3`。
2. **`out[local_i] = a[local_i] + b[local_i]`**
   - 线程 `local_i` 从全局内存读取 `a[local_i]` 与 `b[local_i]` 两个标量进入寄存器；
   - 在线程私有的算术逻辑单元上执行一次标量加法；
   - 将结果原地写回全局内存槽位 `out[local_i]`。
   - **为什么不用 `if local_i < size:`？** 本题 `call(out, a, b)` 签名并未传入 `size`，且测试配置严格保证了 `threadsperblock.x == SIZE == 4`，不存在多余线程。但在任何生产环境核函数以及从 Puzzle 3 开始的所有题目中，都必须传入长度参数并显式加上边界守卫。

### `problem.show()` 预期计分表与数值验证

运行 `problem.show()` 后，终端输出的单线程最大访存计分表如下：

```text
# Zip

   Score (Max Per Thread):
   |  Global Reads | Global Writes |  Shared Reads | Shared Writes |
   |             2 |             1 |             0 |             0 |
```

运行 `problem.check()` 后，4 个线程并行写回的结果为：

- `local_i = 0`: `out[0] = a[0] + b[0] = 0 + 0 = 0.0`
- `local_i = 1`: `out[1] = a[1] + b[1] = 1 + 1 = 2.0`
- `local_i = 2`: `out[2] = a[2] + b[2] = 2 + 2 = 4.0`
- `local_i = 3`: `out[3] = a[3] + b[3] = 3 + 3 = 6.0`

与 `zip_spec(a, b) = np.array([0, 2, 4, 6])` 完全一致，输出 `Passed Tests!`。

</details>

## 常见错误与工程陷阱诊断

即便是单行核函数，初学者在将 Python/NumPy 心智迁移到 CUDA SIMT 模型时，也常踩中以下五类典型陷阱：

| 陷阱类别 | 错误写法示例 | 实际后果（`lib.py` / 真实 CUDA） | 正确修法与底层原理 |
| :--- | :--- | :--- | :--- |
| **1. 误用 NumPy 整数组语义或 `return`** | `out = a + b` 或 `return a[local_i] + b[local_i]` | `out` 参数是原地写回指针；重绑定局部变量 `out` 不会修改全局内存，而 Numba CUDA 核函数禁止返回非 `None` 值，直接编译报错 | 严格使用标量下标原地写入 `out[local_i] = ...`，核函数返回类型恒为 `None` |
| **2. 线程轴写错导致写-写竞态（WAW Race）** | `i = cuda.threadIdx.y` 后写 `out[i] = a[i] + b[i]` | 在 `Coord(4, 1)` 中 4 个线程的 `threadIdx.y` 全为 `0`，全部并发写 `out[0]` 形成写竞态，且 `out[1..3]` 保持 `0` 校验失败 | 1D 线程块在 `Coord(SIZE, 1)` 中沿 X 轴展开，必须读取 `cuda.threadIdx.x` |
| **3. 越界访问（Out-of-Bounds）** | 将 `threadsperblock` 改为 `Coord(8, 1)` 却无边界守卫 | `local_i >= 4` 的线程越界读取 `a[4..7]`、`b[4..7]` 并覆写 `out` 之后的内存；`lib.py` 抛 `AssertionError: bad size`，真实 GPU 触发 `CUDA_ERROR_ILLEGAL_ADDRESS` 或静默内存损坏 | 传入 `size` 参数并加上守卫 `if local_i < size:`（见 [GPU Puzzle 3：Guards](../gpu-p03-guards/)） |
| **4. 画蛇添足引入 Shared Memory 且漏同步** | 先写 `shared[local_i] = a[local_i]` 随即读取但忘写 `cuda.syncthreads()` | `lib.py` 立即抛出 `AssertionError: You may be reading/writing from an un'synced array`；即便加了同步也无法减少任何 Global Read（复用率 $R=1$） | 仅当多个线程需要**重复读取同一批全局内存元素**（复用率 $R > 1$，如 [GPU Puzzle 9：Pooling](../gpu-p09-pooling/)）时才使用 Shared Memory |
| **5. 非连续跨步索引破坏合并访存** | 将数据按非单位步长映射（如交错读取 `a[local_i * stride]`） | 相邻线程访问地址间隔 $s \cdot \text{stride}$ 字节，原本 1 条 128 B 缓存行可满足的 Warp 请求裂变为多条扇区事务，有效 HBM 带宽按步长成倍下降 | 保持相邻 `threadIdx.x` 映射到连续内存地址（Unit Stride），确保 Warp 级 Coalescing |

## 工程自检问答

{% details 自检 1：如果把测试代码中的核函数错写成 `out[local_i] = a[local_i] + a[local_i]`，能通过 `problem.check()` 吗？如何排查这类“测试数据巧合”漏洞？ %}

1. **会意外通过默认数值测试！** 因为上游起始代码中 `a = np.arange(SIZE)` 与 `b = np.arange(SIZE)` 恰好相等，均为 `[0, 1, 2, 3]`，所以 `a + a` 与 `a + b` 的数值结果都是 `[0, 2, 4, 6]`，`problem.check()` 不会报错。
2. **但 `problem.show()` 会瞬间暴露问题**：在 Chalk 数据流图中，所有弧线都只会从向量 `a` 出发（每个格子里出现两根重叠的连线），而向量 `b` 的 4 个格子完全空白、没有任何圆点或连线。
3. **工程教训**：编写核函数单元测试时，切忌让不同输入张量使用相同数据（如全 `1`、全 `0` 或相同的 `arange`）。应当使用不同随机种子（例如 `a = np.random.randn(SIZE)`、`b = np.random.randn(SIZE)`）以打破对称性，防止错读指针或转置下标被巧合掩盖。

{% enddetails %}

{% details 自检 2：为什么 Zip 的算术强度比 Map 更低，且使用 Shared Memory 完全无法加速 Zip？ %}

1. **算术强度公式对比**：在 FP32（$s = 4\text{ B}$）下，Map 与 Zip 每个输出元素都只执行 $1\text{ FLOP}$，但 Map 搬运 $2 \times 4 = 8\text{ B}$（$\text{AI} = 0.125\text{ FLOP/B}$），Zip 搬运 $3 \times 4 = 12\text{ B}$（$\text{AI} \approx 0.0833\text{ FLOP/B}$），因此 Zip 的显存带宽压力是 Map 的 $1.5\times$。
2. **数据复用率为 1**：Shared Memory 降低 HBM 流量的前提是“加载一次、被 Block 内线程复用 $R > 1$ 次”。在 Zip 中，`a[i]` 与 `b[i]` 各自仅被线程 `i` 读取一次后就不再被任何其他线程使用（$R = 1$）。若强行中转到 Shared Memory，Global Reads 依然是 `2`，反而多出 `Shared Writes`、`Shared Reads` 以及 `cuda.syncthreads()` 屏障延迟。

{% enddetails %}

{% details 自检 3：如果要把 Zip 扩展到长度为 $N = 10000$ 的长向量，当前 `zip_test` 需要做哪两项结构性改造？ %}

单块线程数受硬件上限约束（现代 NVIDIA GPU 单 Block 最多 1024 个线程），因此长度 $N = 10000$ 无法塞进单个 Block。必须同时完成两项改造：

1. **引入多 Block 二级寻址**（对应 [GPU Puzzle 6：Blocks](../gpu-p06-blocks/)）：配置 `threadsperblock = Coord(TPB, 1)`（如 `TPB = 256`）与 `blockspergrid = Coord((N + TPB - 1) // TPB, 1)`，在核函数内计算全局坐标 `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`。
2. **引入越界守卫 Guard**（对应 [GPU Puzzle 3：Guards](../gpu-p03-guards/)）：由于 $\lceil 10000 / 256 \rceil \times 256 = 10240 > 10000$，最后一个 Block 的末尾 240 个线程会超出数组边界，因此必须传入 `size` 并在读写前加 `if i < size:` 保护。

{% enddetails %}

<div class="takeaway">

**本节核心收束**：GPU Puzzle 2（Zip）用最简结构定型了双输入逐元素核的三大硬件原则——**同索引连续寻址触发 Warp 合并访存**、**单射写回与不相交读写集保证零同步无竞态**、以及 **数据复用率 $R=1$ 决定了纯逐元素二元算子受限于 HBM 带宽且无法靠 Shared Memory 加速**。下一步进入 [GPU Puzzle 3：Guards](../gpu-p03-guards/)，打破“线程数恰好等于元素数”的理想假设，直面越界边界保护与 Warp 谓词屏蔽机制。

</div>
