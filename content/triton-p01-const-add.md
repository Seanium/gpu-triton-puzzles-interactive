---
title: Triton Puzzle 1：Constant Add（单块向量加常数）
---

本节实现第一个 OpenAI Triton 核函数：对长度为 $N_0 = 32$ 的一维浮点向量 $x$ 逐元素加常数 $10$，结果写回输出向量 $z$。与 CUDA 按单个标量线程编写逻辑不同，Triton 以**程序块**（Program Instance / Tile）为最小编程单元；本题满足块大小 $B_0 = N_0 = 32$，单个 Program 实例一次性完成整条向量的加载、算术运算与写回。

## 题目规格与张量布局

给定一维单精度浮点向量 $x \in \mathbb{R}^{N_0}$，核函数需满足逐元素加常数规范（Specification）：

$$z_i = 10 + x_i \quad \text{for } i = 1 \ldots N_0$$

> 注：原题数学公式沿用 1-based 记号 $i = 1 \ldots N_0$；在 Python 与 Triton 线性内存寻址中，对应的零基下标集合为 $k \in \{0, 1, \dots, N_0 - 1\}$。

本题仅使用单个 Program ID 轴，且块尺寸 `B0` 严格等于向量长度 `N0`，具体张量形态与评测框架配置如下表：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入张量 `x`** | `Float32[Tensor, "32"]` | 由 `test()` 按 `torch.rand(32) - 0.5` 生成，值域 $[-0.5, 0.5)$ |
| **输出张量 `z`** | `Float32[Tensor, "32"]` | 预分配的同形状全局显存缓冲区，由 `tl.store` 原地写回 |
| **参考规范 `add_spec`** | `x + 10.` | 逐元素加浮点常数 `10.0` |
| **尺寸参数 `nelem`** | `{"N0": 32}` | 向量有效长度 $N_0 = 32$ |
| **分块参数 `B`（默认）** | `{"B0": 32}` | 编译期常量 `B0: tl.constexpr`，满足 $B_0 = N_0 = 2^5$ |
| **启动网格 `grid`** | `(1, 1, 1)` | $\text{cdiv}(32, 32) = 1$，整个内核仅启动 $1$ 个 Program 实例 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 同时经 `triton_viz` 访存追踪器验证零越界访问 |

![Triton Puzzle 1 (Constant Add) 块级数据流示意图：左侧粉色圆角矩形 x 标有数字 1，右侧绿色圆角矩形 z 标有数字 1，表示单个 Program 实例（块 1）一次性读取整条长度为 B0=N0=32 的输入向量 x，加常数 10 后完整写回输出向量 z](/assets/images/triton/triton_puzzle_1_constant_add_c14_0.png)

图中粉色矩形 `x` 与绿色矩形 `z` 均只包含编号为 `1` 的**唯一数据块**，直观对应本题的两个核心边界前提：

- **无多块切分**：向量长度 $N_0$ 与块宽度 $B_0$ 完全相等，沿第 0 轴只需 $1$ 个 Program 实例即可全覆盖，无需跨块偏移计算。
- **零尾部填充**：$B_0 = 32$ 本身就是 $2$ 的幂且与 $N_0$ 精确对齐，不存在越界槽位（将在 [Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/) 中放开这一前提）。

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 15）中 Puzzle 1 的完整起始代码与评测入口：

```python
def add_spec(x: Float32[Tensor, "32"]) -> Float32[Tensor, "32"]:
    "This is the spec that you should implement. Uses typing to define sizes."
    return x + 10.

@triton.jit
def add_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # TODO: add implementation
    return

test(add_kernel, add_spec, nelem={"N0": 32}, viz=True)
```

评测函数 `test(puzzle, puzzle_spec, nelem={}, B={"B0": 32}, viz=True)` 来自上游 Notebook Cell 3，运行在 Triton CPU 解释器（`TRITON_INTERPRET=1`）上，执行以下五步自动链路：

1. **解析 `jaxtyping` 签名**：通过 `inspect.signature(add_spec)` 读取参数 `x` 的形状 `[32]` 与返回值形状 `[32]`，分别为 `x_ptr` 与 `z_ptr` 分配 `torch.rand(32) - 0.5` 张量。
2. **推导 3D 启动网格**：按公式
   ```python
   grid = lambda meta: (
       triton.cdiv(nelem["N0"], meta["B0"]),
       triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
       triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
   )
   ```
   代入 `N0 = 32` 与默认 `B0 = 32`，得到 `grid = (1, 1, 1)`。
3. **带追踪器启动核函数**：调用 `triton_viz.trace("tracer")(add_kernel)[grid](x, z, B0=32, N0=32)`。传入的 PyTorch 张量 `x` 和 `z` 在 Triton 内核入口处自动解包为其首元素地址指针 `x_ptr` 与 `z_ptr`。
4. **数值比对与越界审计**：将核函数原地修改后的 `z` 与 `add_spec(x)` 的输出 `z_` 按 `rtol=1e-3, atol=1e-3` 做 `torch.allclose` 校验，并由 `triton-viz` 检查每次 `tl.load` / `tl.store` 是否越出合法内存边界。
5. **可视化色标**：在 `triton-viz` 浏览器视图中，被 `tl.load` 读取的 `x` 单元高亮为**蓝色**，被 `tl.store` 写入的 `z` 单元高亮为**橙色**。

<div class="intuition-box">
<div class="box-label">关键机制：为什么参数签名里必须写 B0: tl.constexpr？</div>

1. **编译期静态展开**：被标注为 `tl.constexpr` 的参数不会作为运行期寄存器传入 GPU，而是作为**编译期常量**直接嵌入 Triton IR（中间表示）。Triton 编译器必须借此在编译阶段确定寄存器块大小、Shared Memory 布局以及 Warp 内线程数据划分；每传入一个不同的 `B0`（如 `32` vs `64`），JIT 编译器会各自特化编译一份机器码。
2. **2 的幂硬约束**：`tl.arange(start, end)` 要求 `start` 和 `end` 均为编译期常量，且长度 `end - start` 必须是 $2^m$（如 $8, 16, 32, 64$）。若误写 `tl.arange(0, N0)`，由于运行期整数参数 `N0` 在编译期不可知，JIT 会直接抛出类型错误。

</div>

## 硬件执行模型、块级寻址与数学推导

### 从标量线程到块级 SPMD：Triton 指针向量抽象

在底层 GPU 硬件上，一段 Triton 内核最终仍会编译为运行在流多处理器（SM）上的 PTX/SASS 机器码，由若干 Warp（每 Warp 32 个物理线程）协同执行。但 Triton 将编程模型抬升为**块级 SPMD**（Single Program, Multiple Data）：

- 核函数 `add_kernel` 描述的不是单个线程对单个标量 `x[i]` 的操作，而是**单个 Program 实例对整块张量**（Block Tensor）的向量化流水线。
- 传入的 `x_ptr` 与 `z_ptr` 只是指向张量首元素的标量基地址指针（类型 `!tt.ptr<f32>`）。要在内存中定位一块连续元素，必须先用 `tl.arange(0, B0)` 构造整数偏移向量，再通过指针加法 `x_ptr + offs` 广播生成**指针向量**（Tensor of Pointers），最后交给 `tl.load` 与 `tl.store` 执行向量化全局内存事务。
- 块内的 Warp 映射、寄存器分片、Shared Memory 调度与块内同步屏障均由 Triton 编译器自动生成，开发者无需手动编写线程级循环或 `syncthreads()`。

### 网格退化、字节步长、合并访存与算术强度推导

<div class="formula-card">
<div class="box-label">数学推导：单块退化、128 字节合并访存与带宽受限证明</div>

**1. 网格尺寸 `cdiv` 与尾部越界槽位退化**

给定向量长度 $N_0 \in \mathbb{Z}^+$ 与块宽 $B_0 \in \mathbb{Z}^+$，第 0 轴启动的 Program 数量由向上取整除法 `triton.cdiv` 决定：

$$G_0 = \left\lceil \frac{N_0}{B_0} \right\rceil = \left\lfloor \frac{N_0 + B_0 - 1}{B_0} \right\rfloor$$

代入本题参数 $N_0 = 32$、$B_0 = 32$：

$$G_0 = \left\lfloor \frac{32 + 32 - 1}{32} \right\rfloor = \left\lfloor \frac{63}{32} \right\rfloor = 1$$

因此仅存在唯一程序编号 $\text{pid}_0 = \text{tl.program\_id}(0) = 0$。通用的 1D 块级全局偏移向量表达式为：

$$\mathbf{offs} = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1]$$

代入 $\text{pid}_0 = 0$ 与 $B_0 = 32$，全局偏移退化为纯局部偏移：

$$\mathbf{offs} = [0, 1, \dots, 31]$$

计算尾部越界槽位数 $T_{\text{tail}}$：

$$T_{\text{tail}} = G_0 \cdot B_0 - N_0 = 1 \times 32 - 32 = 0$$

可见全部 $32$ 个槽位严格满足 $0 \le \text{offs}_k < N_0$，与目标向量建立严格的一一对应（双射），不存在任何越界读写。

**2. 指针算术字节缩放与 128 字节缓存行合并（Memory Coalescing）**

设 `x_ptr` 与 `z_ptr` 的物理显存基地址分别为 $\text{base}_x$ 与 $\text{base}_z$，单精度浮点 `float32` 字节宽度为 $s = 4\text{ B}$。Triton 的指针加法与 C/C++ 一致，自动按元素字节宽度缩放，而非按字节逐一偏移。第 $k \in \{0, 1, \dots, 31\}$ 个槽位对应的物理字节地址为：

$$\text{addr}_x(k) = \text{base}_x + \text{offs}_k \cdot s = \text{base}_x + 4k$$

$$\text{addr}_z(k) = \text{base}_z + \text{offs}_k \cdot s = \text{base}_z + 4k$$

相邻槽位满足单位步长连续性：

$$\Delta \text{addr} = \text{addr}(k + 1) - \text{addr}(k) = 4\text{ B}$$

整个块覆盖的连续字节跨度恰好为：

$$B_0 \cdot s = 32 \times 4\text{ B} = 128\text{ B}$$

在 NVIDIA GPU 显存子系统中，单个 L1 Cache Line 宽度恰好为 $128\text{ B}$（对应 4 个 $32\text{ B}$ HBM 扇区）。当 Triton 编译器将该 32 元素块加载/存储降低为 1 个 32 线程 Warp 执行时，32 条并发访存请求自动合并为**单次 128 字节连续显存事务**，不产生任何非对齐分裂与带宽浪费。

**3. 算术强度（Arithmetic Intensity）与 Roofline 瓶颈判定**

对长度 $N_0$ 的 FP32 向量执行 `z = x + 10.0`：

- 总浮点运算量：$\text{FLOPs} = N_0$（每个元素 $1$ 次 FP32 加法，本题共 $32\text{ FLOPs}$）；
- 片外 HBM 读写总字节数：读取 $x$ 占 $4 N_0\text{ B}$，写回 $z$ 占 $4 N_0\text{ B}$，合计 $\text{Bytes}_{\text{HBM}} = 8 N_0\text{ B}$（本题共 $256\text{ B}$）。

由此得算术强度：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} = \frac{N_0}{8 N_0} = \frac{1}{8} = 0.125\;\text{FLOP/B}$$

现代数据中心 GPU 的计算—带宽脊点（Ridge Point）通常超过 $100\text{ FLOP/B}$，本算子 $\text{AI} = 0.125\text{ FLOP/B}$ 远低于脊点，属于典型的**显存带宽受限（Memory-Bound）算子**。实测性能完全由有效 HBM 带宽决定，而合并访存与后续高阶题目中的**算子融合**（把多个低 AI 算子合并在同一次读写周期内完成）正是突破该瓶颈的核心手段。

</div>

### 交互实验：满载对齐块与越界掩码临界点

使用下方 Triton 偏移与掩码模拟器（底层固定 $2 \times 4 = 8$ 槽位块，可直观观察线性指针偏移 `ptr+k` 与布尔掩码 `MASK=0` 的切换），对比精确对齐与尾部越界两种状态：

- **实验 1（复现本题的精确对齐态）**：将 `Program ID` 设为 `(0, 0)`，将有效行数 `N0` 调至 `2`、有效列数 `N1` 调至 `4`。观察 8 个槽位生成严格连续的线性偏移 `ptr+0` 至 `ptr+7`，有效访存占比 `100%`（`8/8`），无任何 `MASK=0` 槽位——与本题 `N0 = B0 = 32` 的单块满载状态完全同构。
- **实验 2（打破对齐，预演 Puzzle 2）**：保持 `Program ID = (0, 0)`，将 `N1` 从 `4` 降为 `3`（或将 `Program ID` 切至 `(0, 1)`）。观察不满足边界条件的槽位立刻转为 `MASK=0`；由于 Triton 块边长必须为 $2$ 的幂，只要有效尺寸不能被块宽整除，就必须同时引入 `tl.program_id` 与 `mask` 保护（详见 [Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/)）。

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

### 跨范式对照：Triton Puzzle 1 vs GPU Puzzle 1

将本题与 CUDA 轨道的对应入门题 [GPU Puzzle 1：Map](../gpu-p01-map/) 并排对照，可以清晰看到两种抽象层级在代码形态与编译职责上的分野：

| 对比维度 | Triton Puzzle 1（Triton · 块级 SPMD） | GPU Puzzle 1（Numba CUDA · 线程级 SIMT） |
| :--- | :--- | :--- |
| **编程抽象单位** | 单个 Program 实例处理整块向量（长度 $B_0 = 32$） | 单个标量线程处理 $1$ 个元素 |
| **索引生成语句** | `offs = tl.arange(0, B0)`（1D 整数偏移张量） | `local_i = cuda.threadIdx.x`（标量整数） |
| **核心读写与计算** | `x = tl.load(x_ptr + offs)`；`tl.store(z_ptr + offs, x + 10.0)` | `out[local_i] = a[local_i] + 10` |
| **网格配置方式** | `grid = (1, 1, 1)` + 编译期常量 `B0: tl.constexpr = 32` | `blockspergrid = (1, 1)` + `threadsperblock = (4, 1)` |
| **尺寸硬约束** | `B0` 必须为编译期 $2$ 的幂 | `threadsperblock` 不强制为 $2$ 的幂（上限 1024） |
| **合并访存保证** | 向量化块操作由 Triton 编译器自动映射到连续 Warp 通道 | 开发者需确保相邻 `threadIdx.x` 映射到相邻数组下标 |

## 参考题解与逐行剖析

在展开参考代码之前，先自行检查能否仅用 `tl.arange`、`tl.load`、`+` 与 `tl.store` 四个原语，在 **4 行以内**完成 `add_kernel`。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码（标准解）

```python
@triton.jit
def add_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # 1. 生成编译期确定长度的偏移向量 [0, 1, ..., B0 - 1]
    offs = tl.arange(0, B0)
    # 2. 通过指针广播构造 32 个连续元素地址，从全局显存加载整块 FP32 数据
    x = tl.load(x_ptr + offs)
    # 3. 在片上寄存器块内对 32 个元素并行加常数 10.0
    z = x + 10.0
    # 4. 将计算结果写回输出张量 z_ptr 对应的连续地址
    tl.store(z_ptr + offs, z)
```

**工程防御写法（附带边界掩码）**：本题保证 `B0 == N0 == 32`，因此省略 `mask` 可安全通过 `test()` 与 `triton_viz`。但在生产级内核中，推荐顺手补上边界掩码以兼容任意 $N_0 \le B_0$：

```python
@triton.jit
def add_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    offs = tl.arange(0, B0)
    mask = offs < N0
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    z = x + 10.0
    tl.store(z_ptr + offs, z, mask=mask)
```

当 $N_0 = B_0 = 32$ 时，`mask` 全为 `True`，两者访存轨迹与数值结果完全等价。

### 逐行 IR 类型、张量形态与执行剖析

以评测默认配置 `N0 = 32, B0 = 32, grid = (1, 1, 1)` 启动后，唯一 Program 实例（`pid_0 = 0`）的逐行执行状态如下：

| 行号与代码 | 变量形状 | Triton IR 静态类型 | 硬件 / 解释器底层行为 |
| :--- | :--- | :--- | :--- |
| `offs = tl.arange(0, B0)` | `(32,)` | `tensor<32xi32>` | 在片上寄存器生成编译期已知长度的连续整数索引 `[0, 1, ..., 31]`，无全局显存访问 |
| `x_ptr + offs` | `(32,)` | `tensor<32x!tt.ptr<f32>>` | 将标量基地址 `x_ptr` 广播到 32 个通道，自动按 `sizeof(float32) = 4` 字节步长计算 32 个有效地址 |
| `x = tl.load(x_ptr + offs)` | `(32,)` | `tensor<32xf32>` | 发射单次 128 字节合并全局读，将 `x[0..31]` 载入片上寄存器；`triton-viz` 将 `x` 的 32 格标为**蓝色** |
| `z = x + 10.0` | `(32,)` | `tensor<32xf32>` | 标量立即数 `10.0` 广播为长度 32 的浮点块，在 SM ALU 寄存器级完成 32 次并行 `add.f32`，零显存流量 |
| `tl.store(z_ptr + offs, z)` | 无返回值 | `void` | 发射单次 128 字节合并全局写，原地覆写 `z[0..31]`；`triton-viz` 将 `z` 的 32 格标为**橙色** |

### 为什么不直接写死 `tl.arange(0, 32)`？

虽然在本题 `B0 = 32` 下硬编码 `tl.arange(0, 32)` 也能通过当前测试，但将 `B0` 参数化后：

1. 调用方修改 `test(add_kernel, add_spec, nelem={"N0": 64}, B={"B0": 64})` 时内核无需改动即可自动重新编译适配；
2. 遵循 Triton 自动调优（`@triton.autotune`）接口规范——所有块尺寸都应经由 `tl.constexpr` 参数注入，而非在内核体内写死魔数。

</details>

## 常见错误与工程陷阱

即使是最简的 4 行 Triton 核函数，从 PyTorch/NumPy 或原生 CUDA 切换过来时仍高频踩中以下 6 类错误：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **将运行期变量传入 `tl.arange`** | `offs = tl.arange(0, N0)` | `N0` 是运行期标量参数而非编译期常量，Triton 无法在编译期确定寄存器块形状，直接抛出 `ValueError: arange's arguments must be of type tl.constexpr` | 始终传入编译期常量 `tl.arange(0, B0)`，若 `N0 < B0` 则配合 `mask = offs < N0` 裁剪 |
| **对指针偏移手动乘字节宽度（Stride 错误）** | `tl.load(x_ptr + offs * 4)` | Triton 指针加法已内置 `sizeof(dtype)` 缩放；额外乘 `4` 会导致地址跨步 $16\text{ B}$，最大访问下标达 $31 \times 4 = 124 \ge 32$，`triton-viz` 立即报 `Invalid Access` | 指针偏移一律使用**元素个数步长**（1D 连续张量步长为 `1`，直接写 `x_ptr + offs`） |
| **越界无 Mask 保护（Out-of-Bounds 隐患）** | 将本题无 `mask` 代码直接用于 `N0 = 20, B0 = 32` 或多块尾部 | 尾部偏移 `20..31` 越出张量内存边界，解释器报 `Invalid Access`，物理 GPU 上会静默踩坏相邻显存或触发非法访存异常 | 只要存在 $N_0$ 不能被 $B_0$ 整除的可能，必须在 `tl.load` 与 `tl.store` 中同时传入 `mask = offs < N0` |
| **多块场景漏加 `pid * B0`（写-写竞态）** | 在 `grid = (G, 1, 1)` 时仍仅写 `offs = tl.arange(0, B0)` | 全部 $G$ 个 Program 并发读写相同的 `[0..B0-1]` 区间，引发**写-写数据竞态（Write-Write Race）**，且 `[B0..N0-1]` 完全未被计算 | 多块内核必须引入 `pid = tl.program_id(0)` 并计算 `offs = pid * B0 + tl.arange(0, B0)` |
| **混淆 `tl.store` 参数顺序或试图 `return`** | `tl.store(z, z_ptr + offs)` 或 `return x + 10.0` | `tl.store` 签名为 `(pointer, value, mask=None)`，颠倒参数会报类型错误；核函数采用异步发射，无法通过 `return` 向宿主端回传张量 | 严格按 `tl.store(z_ptr + offs, z)` 原地写入输出缓冲区，核函数不返回值 |
| **套用 CUDA 思维寻找 `syncthreads()`** | 试图调用 `tl.syncthreads()` 或疑惑加载后是否缺同步 | Triton 隐藏了块内线程划分，同一 Program 内的操作按 SSA 数据流依赖有序执行，必要的块内同步由编译器在降低到 PTX 时自动插入 | 块内无需手动同步；跨 Program 协作才需考虑全局原子操作或拆分核函数 |

## 工程自测题

完成本节后，尝试独立回答以下 3 个问题再展开解析核对：

<details><summary>Q1：如果把测试规格改为 Float32[Tensor, "24"]（N0 = 24），能否把 B0 设为 24 来沿用 Puzzle 1 的无 mask 写法？</summary>

**不能。** Triton 强制要求 `tl.arange(0, B0)` 的块长度 `B0` 必须是 **$2$ 的正整数次幂**（$1, 2, 4, 8, 16, 32, \dots$）。若传入 `B0 = 24`，编译器在执行 `tl.arange(0, 24)` 时会直接报错拒绝编译。

正确做法是将 `B0` 向上取整至最近的 $2$ 的幂（`B0 = 32`），并构造布尔掩码 `mask = offs < N0` 传给 `tl.load(x_ptr + offs, mask=mask, other=0.0)` 与 `tl.store(z_ptr + offs, z, mask=mask)`，安全屏蔽 `[24..31]` 这 $8$ 个尾部槽位。

</details>

<details><summary>Q2：在 add_kernel 签名中，为什么 x_ptr 和 z_ptr 传入的是 PyTorch Tensor，但在内核里却只能做指针加偏移而不能写 x_ptr[offs]？</summary>

当宿主端调用 `add_kernel[grid](x, z, N0=32, B0=32)` 时，Triton 运行时不会把 Python 的 `torch.Tensor` 元数据对象（如 `shape`、`stride`、`ndim`）整体传入 GPU，而是只提取其底层显存首地址指针 `x.data_ptr()` 与元素数据类型传入核函数。因此内核看到的 `x_ptr` 只是一个扁平的 1D 标量基地址指针（`!tt.ptr<f32>`），既没有维度信息，也不支持 Python 下标切片 `x_ptr[offs]`；所有显存访问都必须显式完成“基址 + 元素偏移”指针运算后再交由 `tl.load` / `tl.store` 执行。

</details>

<details><summary>Q3：在 Triton 中，单个 Program 实例处理 B0 = 32 个元素时，是不是在 GPU 上只用 1 个线程串行循环 32 次？</summary>

**不是。** Program Instance 对应的是硬件上的 **Thread Block（CTA）**，而不是单个标量线程。Triton 编译器会根据 `num_warps`（默认 `4`，即 128 个物理线程；小块场景下可由编译器按需调度）把长度为 `B0 = 32` 的向量块并行分配给 Warp 中的 32 个物理线程，每个线程各自持有一个或多个元素的寄存器副本，以 SIMT 方式同步发射一条 128 字节合并加载、一条并行浮点加法和一条 128 字节合并存储指令。开发者写的是块级代码，硬件跑的依然是满宽度的 Warp 并行。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 1 建立了块级 GPU 编程的最小闭环：**以 `tl.constexpr` 定义 $2$ 的幂块宽 → 用 `tl.arange` 与基地址相加构造连续指针向量 → 通过 `tl.load` / 寄存器块运算 / `tl.store` 完成合并访存**。

- **继续下一题**：[Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/) —— 当 $N_0 = 200 > B_0 = 32$ 时，引入 `tl.program_id(0)` 跨块分片与 `mask = offs < N0` 尾部防越界；
- **维度进阶预告**：[Triton Puzzle 3：Outer Vector Add](../triton-p03-outer-add/) —— 利用 `[:, None]` 与 `[None, :]` 升维广播构造 2D 指针矩阵；
- **双轨对照学习**：[GPU Puzzle 1：Map](../gpu-p01-map/) —— 对比同一算子在 Numba CUDA 线程级 SIMT 抽象下的实现。

</div>
