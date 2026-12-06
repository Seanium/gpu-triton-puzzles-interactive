---
title: GPU Puzzles × Triton Puzzles 交互精学指南
---

GPU 算力（Tensor Core 与 SIMT ALU）与片外高带宽显存（HBM）之间的速率鸿沟，决定了现代深度学习内核的根本瓶颈在于**数据搬运效率**而非纯浮点计算量。仅调用 PyTorch 高层算子很难看清线程调度、合并访存、片上 SRAM 复用与同步屏障如何在硬件上协同工作。

本指南完整整合 Sasha Rush 的 [GPU-Puzzles](https://github.com/srush/GPU-Puzzles)（基于 Numba CUDA 的 14 道线程级谜题，姊妹篇为 [Tensor-Puzzles](https://github.com/srush/Tensor-Puzzles)）与 [Triton-Puzzles](https://github.com/srush/Triton-Puzzles)（与 Tejas Ramesh、Keren Zhou 基于 [OpenAI Triton](https://github.com/openai/triton/) 和 [Triton-Viz](https://github.com/Deep-Learning-Profiling-Tools/triton-viz) 构建的 12 道块级谜题），共 26 个独立精讲章节。全书从单块向量加常数起步，逐步推导并实现共享内存滑窗池化、跨块 Halo 一维卷积、并行树形扫描、分块矩阵乘（Tiled GEMM）、数值稳定 Online Softmax、融合 FlashAttention 以及 W4A16（INT4）位解包量化矩阵乘。

<div class="guide-hero-grid">
<div class="guide-card accent-blue">
<div class="guide-card-title">14 题 CUDA 线程级 SIMT</div>
<p>逐线程控制 <code>threadIdx</code>、<code>blockIdx</code>、<code>cuda.shared.array</code> 与 <code>syncthreads()</code>，直面边界守卫、竞态条件、Halo 光晕加载与全局访存次数硬指标。</p>
</div>
<div class="guide-card accent-green">
<div class="guide-card-title">12 题 Triton 块级 SPMD</div>
<p>转向以 Tile（Block）为粒度的向量化编程，掌握 <code>tl.program_id</code>、2D 指针广播、幂次掩码、算子融合前反向核、FlashAttention 与 INT4 位解包。</p>
</div>
<div class="guide-card accent-amber">
<div class="guide-card-title">原版图解 + 交互硬件模拟器</div>
<p>保留全部 Chalk 数据流图与 Triton-Viz 访存视图，并按章配套交互式边界守卫、归约树步进、分块访存与位解包计算器。</p>
</div>
<div class="guide-card accent-red">
<div class="guide-card-title">零 GPU 本地调试与验证</div>
<p>拆解 <code>lib.py</code> 符号追踪器、<code>NUMBA_ENABLE_CUDASIM=1</code> 与 <code>TRITON_INTERPRET=1</code> 解释器内核，无物理显卡即可本地跑通全部 26 题。</p>
</div>
</div>

使用下方交互地图筛选轨道（`全部题目` / `GPU Puzzles (CUDA)` / `Triton Puzzles (Block)`），点击任意卡片即可直达对应单题精讲页。建议先切换至 `GPU Puzzles (CUDA)` 观察从单线程索引到 2D 分块 GEMM 的演进脉络，再切换至 `Triton Puzzles (Block)` 对照块级编程如何将共享内存与同步细节交由编译器接管。

<div class="interactive-widget" data-widget="pz-roadmap"></div>

## 双轨执行模型：CUDA 线程级 SIMT 与 Triton 块级 SPMD

两套题库面向完全相同的 GPU 物理内存层次，差异仅在于暴露给开发者的编程抽象层级：

- **硬件执行与存储层次**：GPU 由若干流多处理器（SM）构成；每个 SM 并发驻留多个线程块（Thread Block / CTA）；块内线程每 32 个组成一个 Warp，按 SIMT（单指令多线程）方式锁步发射指令。存储由快到慢依次为线程私有**寄存器文件**、块内共享的片上 **Shared Memory / SRAM**、跨 SM 共享的 L2 缓存，以及大容量高延迟的片外 **HBM（Global Memory）**。
- **GPU-Puzzles（Numba CUDA）**：控制粒度下沉到**单个标量线程**。你编写的 `call(...)` 在每个线程上各自执行一次，唯一区别是硬件注入的标量坐标 `cuda.threadIdx` 与 `cuda.blockIdx`。你必须显式声明片上共享内存数组、手动插入 `cuda.syncthreads()` 同步屏障，并亲自组织规约树与分块滑窗。
- **Triton-Puzzles（OpenAI Triton）**：控制粒度抬升到**单个程序块（Program Instance / Tile）**。每个 `tl.program_id(axis)` 对应一个在 SM 上执行的块级 SPMD 实例，函数内直接操作边长为 $2^k$ 的张量块（Block Pointer 与 Block Tensor）。Shared Memory 分配、Warp 合并访存、Bank Conflict 规避与块内屏障均由 Triton 编译器自动生成；开发者聚焦于**多维指针偏移构造、越界掩码与片上算子融合**。

![GPU-Puzzles 标志图：3×3 彩色机器人网格对应一个 2D Thread Block（Coord(3, 3)）内的 9 个独立 CUDA 线程，各持唯一 (threadIdx.x, threadIdx.y) 坐标并按 SIMT 方式并行执行同一核函数](/assets/images/gpu/cuda.png)

![Triton-Puzzles 标志图：Triton 块级访存抽象——单个 Program 实例通过一条向量化 tl.load 指令，将多维张量中的一个连续 2×4 切片直接载入片上寄存器块](/assets/images/triton/triton_intro_c0_0.png)

<div class="compare-grid">
<div class="compare-card">
<h4>CUDA 线程级 SIMT（GPU-Puzzles · 14 题）</h4>

- **最小编程对象**：单个标量线程（`threadIdx.x/y`），每次索引读写一个标量元素 `a[i]`。
- **并行层级**：Grid（`blockspergrid`）→ Block（`threadsperblock`）→ Thread。
- **片上缓存管理**：显式声明 `cuda.shared.array(TPB, numba.float32)`，在写后读之间显式调用 `cuda.syncthreads()`。
- **越界防护方式**：标量分支守卫 `if i < size:`；严禁将 `syncthreads()` 放入存在线程分歧的条件分支中。
- **核心训练目标**：线程到内存的二级映射、Warp 分歧、Shared Memory 同步竞态、Halo 边界加载与 Tiled GEMM 访存压缩。

</div>
<div class="compare-card">
<h4>Triton 块级 SPMD（Triton-Puzzles · 12 题）</h4>

- **最小编程对象**：单个 Program 实例（`tl.program_id(0/1/2)`），内部按向量块处理 $(B_0,)$ 或 $(B_1, B_0)$ 张量。
- **并行层级**：3D Program Grid（由 `triton.cdiv(N, B)` 向上取整确定）→ 块内向量化操作（编译器映射到 Warp 与 SRAM）。
- **片上缓存管理**：编译器自动管理寄存器块与 Shared Memory 复用，开发者通过 `for` 循环沿长维度分块累加并用 `tl.dot` 调用矩阵乘单元。
- **越界防护方式**：向 `tl.load(ptr, mask=..., other=...)` 与 `tl.store(ptr, val, mask=...)` 传入布尔掩码；所有 `tl.arange` 长度必须为 $2$ 的幂。
- **核心训练目标**：行主序多维指针广播、数值稳定填充值 `other`、算子融合前反向核、Online Softmax / FlashAttention 与 INT4 位解包。

</div>
</div>

下表从 8 个架构与工程维度给出两套体系的精确对照：

| 架构维度 | GPU-Puzzles（Numba CUDA · SIMT） | Triton-Puzzles（OpenAI Triton · SPMD） |
| :--- | :--- | :--- |
| **执行粒度** | 单线程执行标量指令，每个 Block 含 `TPB` 个线程 | 单 Program 实例处理整块 Tile（如 $B_0=32$ 或 $16\times 16$ 块） |
| **全局坐标表达式** | `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`（标量） | `offs = tl.program_id(0) * B0 + tl.arange(0, B0)`（1D 向量） |
| **核函数启动方式** | `jitfn[blockspergrid, threadsperblock](out, *inputs, *args)` | `kernel[grid](*ptrs, **B, **nelem)`，`grid` 返回 3 元组 |
| **块尺寸硬约束** | `TPB` 须为编译期字面常量（静态共享内存需求），不强制为 $2^k$ | `tl.arange(0, B)` 的 `B` **必须为 $2$ 的幂**（如 16、32、64） |
| **越界防护机制** | 标量控制流 `if i < size:` 拦截非法访存 | 向量谓词 `mask = offs < N0` + 填充值 `other=0.0` 或 `-float('inf')` |
| **片上共享与同步** | 显式 `cuda.shared.array(...)` + 显式 `cuda.syncthreads()` | 编译器自动管理 Shared Memory 分配、流水线与块内屏障 |
| **矩阵乘原语** | 线程内标量循环 `for k in range(TPB): acc += a_s[li, k] * b_s[k, lj]` | 块级原语 `tl.dot(a_block, b_block)`（要求块边长 $\ge 16$） |
| **本地可视化与审计** | `lib.py`（纯 CPU 符号执行 + Chalk SVG 数据流图 + 每线程访存计分表） | `TRITON_INTERPRET=1` + `triton_viz`（读蓝/写橙 3D 交互浏览器） |

<div class="intuition-box">
<div class="box-label">Numba CUDA 核函数语法子集约束（GPU-Puzzles 全局必读）</div>

原版 Notebook Cell 12 特别强调：Numba CUDA 代码外观类似 Python，但会直接编译为底层 CUDA PTX/SASS 指令，**不能**在 `call(...)` 中使用列表推导式、切片归约或查询 NumPy 属性（如 `a.shape`、`a.size`；张量尺寸一律通过标量参数如 `size`、`a_size` 显式传入）。核函数内仅允许基本算术运算（`+`、`*` 等）、简单标量下标索引、`for` 循环、`if` 条件分支与局部标量变量。完整语言参考见 [NUMBA CUDA Guide](https://numba.readthedocs.io/en/stable/cuda/index.html) 与 [Triton Docs](https://triton-lang.org/main/index.html)。

</div>

## 核心索引几何、步长布局与访存强度推导

全部 26 道谜题的底层代码都建立在四组数学关系之上：**向上取整网格划分**、**标量与块级坐标等价映射**、**行主序线性步长展开**以及**算术强度判据**。下面将原教材略去的中间推导完整展开。

### 1. 网格尺寸向上取整 `cdiv` 与尾部越界槽位推导

给定长度 $N \in \mathbb{Z}^+$ 的张量维度与每块覆盖宽度 $B \in \mathbb{Z}^+$，所需最小 Block 数为 $\lceil N / B \rceil$。在整数除法下，`triton.cdiv(N, B)` 与 CUDA 网格配置普遍采用：

$$G = \left\lceil \frac{N}{B} \right\rceil = \left\lfloor \frac{N + B - 1}{B} \right\rfloor = \text{cdiv}(N, B)$$

**推导验证**：由带余除法写 $N = qB + r$，其中 $q = \lfloor N / B \rfloor \in \mathbb{Z}_{\ge 0}$，$r \in \{0, 1, \dots, B - 1\}$。分两种情况代入：

1. 若 $r = 0$（整除），则 $\lceil N/B \rceil = q$，且
   $$\left\lfloor \frac{qB + B - 1}{B} \right\rfloor = q + \left\lfloor \frac{B - 1}{B} \right\rfloor = q + 0 = q$$
2. 若 $1 \le r \le B - 1$（非整除），则 $\lceil N/B \rceil = q + 1$，此时 $B \le r + B - 1 \le 2B - 2 < 2B$，故
   $$\left\lfloor \frac{qB + r + B - 1}{B} \right\rfloor = q + \left\lfloor \frac{r + B - 1}{B} \right\rfloor = q + 1$$

两类情形严格成立。启动 $G$ 个 Block 后，全局槽位总数为 $G \cdot B$，落在最后一个 Block（$b = G - 1$）尾部的**越界槽位数**为：

$$T_{\text{tail}} = G \cdot B - N = (B - r) \bmod B$$

例如 `N0 = 200, B0 = 32` 时，$200 = 6 \times 32 + 8$，于是 $G = 7$，总槽位 $224$，最后一个 Block（`pid = 6`）的局部索引 `8..31` 对应全局索引 `200..223`，共 $T_{\text{tail}} = 24$ 个越界槽位必须被 Guard 或 `mask` 严格拦截。

### 2. 从 CUDA 标量索引到 Triton 向量块指针与行主序展开

<div class="formula-card">
<div class="box-label">核心映射公式：1D / 2D / 3D 行主序线性偏移与双维掩码</div>

设 1D 向量长度为 $N_0$，每块宽度为 $B_0$（CUDA 中记为 `blockDim.x`）：

$$\text{CUDA 标量线程：}\quad i = b_x \cdot D_x + t_x, \qquad \text{guard: } i < N_0$$

$$\text{Triton 块级向量：}\quad \mathbf{offs}_0 = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1], \qquad \mathbf{mask}_0 = (\mathbf{offs}_0 < N_0)$$

在 PyTorch 与 NumPy 默认的 **C 连续行主序**（Row-Major）内存布局中，多维逻辑坐标按最内层维度连续排列：

- **2D 张量** $A \in \mathbb{R}^{N_1 \times N_0}$（$N_1$ 行、$N_0$ 列），行步长 $\text{stride}_1 = N_0$，列步长 $\text{stride}_0 = 1$：
  $$\text{offset}_{2\text{D}}(r, c) = r \cdot N_0 + c$$
- **3D 批处理张量** $X \in \mathbb{R}^{N_2 \times N_1 \times N_0}$，批步长 $\text{stride}_2 = N_1 N_0$，行步长 $\text{stride}_1 = N_0$，列步长 $\text{stride}_0 = 1$：
  $$\text{offset}_{3\text{D}}(b, r, c) = b \cdot (N_1 N_0) + r \cdot N_0 + c$$

在 Triton 中，利用 NumPy 风格的升维广播构造 2D Tile 偏移与掩码矩阵：记列向量 $\mathbf{r} = (\text{pid}_1 B_1 + [0, \dots, B_1 - 1])^\top \in \mathbb{Z}^{B_1 \times 1}$、行向量 $\mathbf{c} = \text{pid}_0 B_0 + [0, \dots, B_0 - 1] \in \mathbb{Z}^{1 \times B_0}$，则广播生成的 $(B_1, B_0)$ 指针偏移矩阵 $P$ 与布尔掩码矩阵 $M$ 的第 $(u, v)$ 个元素为：

$$P_{u, v} = (\text{pid}_1 B_1 + u) \cdot N_0 + (\text{pid}_0 B_0 + v)$$

$$M_{u, v} = \mathbb{I}[\text{pid}_1 B_1 + u < N_1] \land \mathbb{I}[\text{pid}_0 B_0 + v < N_0]$$

**Triton-Puzzles 轴命名约定**：全书遵循从最内层（连续内存维）到最外层（由右向左）的编号习惯——`N0 / B0` 通常对应最内层列维，`N1 / B1` 对应行维，`N2 / B2` 对应 Batch 维（个别如 P7/P8/P11 会在题目 `spec` 中显式重新指定各轴含义，务必先核对 `jaxtyping` 签名）。

</div>

### 3. 算术强度与片上复用：26 题背后统一的硬件优化主线

衡量内核受限于显存带宽（Memory-Bound）还是受限于算力（Compute-Bound）的一阶指标是**算术强度（Arithmetic Intensity）**：

$$\text{AI} = \frac{\text{总浮点运算量 (FLOPs)}}{\text{片外 HBM 读写总字节数 (Bytes}_{\text{HBM}}\text{)}}$$

根据 Roofline 模型，实际吞吐上限满足：

$$\text{Perf} \le \min\big(\text{Peak FLOP/s},\; \text{AI} \times \text{BW}_{\text{HBM}}\big)$$

两条轨道的高阶题目本质都在通过**片上缓存复用**压低分母 $\text{Bytes}_{\text{HBM}}$：

1. **算子融合（Triton P5–P6）**：将外积乘法与 ReLU 合并于同一寄存器块内完成，省去中间矩阵写回 HBM 再读出的额外 $2 N_1 N_0 \cdot 4\text{ B}$ 流量。
2. **滑窗与分块缓存（GPU P9–P14、Triton P10–P11）**：以 $N \times N$ 的 FP32 矩阵乘为例，朴素实现计算 $2N^3$ 次浮点运算却需读取 $2N^3$ 个元素，算术强度仅 $\text{AI}_{\text{naive}} = \frac{2N^3}{2N^3 \cdot 4} = 0.25\text{ FLOP/B}$；引入边长 $T$ 的片上分块后，每个输入块被复用 $T$ 次，HBM 读取量降为 $2N^3 / T$ 个元素，算术强度线性放大 $T$ 倍：
   $$\text{AI}_{\text{tiled}} = \frac{2N^3}{(2N^3 / T) \cdot 4} = \frac{T}{4}\text{ FLOP/B}$$
3. **流式在线规约与低比特打包（Triton P8–P9、P12）**：FlashAttention 通过单遍 Online Softmax 避免将 $O(T^2)$ 注意力权重矩阵物化到 HBM；W4A16 量化矩阵乘将权重按 4-bit 打包进 `int32`，直接将权重 HBM 搬运量相对 FP16 压缩 $4\times$（相对 FP32 压缩 $8\times$），在寄存器内解包反量化后立即送入乘加单元。

## 零 GPU 本地测试框架与可视化引擎解剖

两套题库均内置无需物理 NVIDIA GPU 的本地验证与可视化引擎。在写第一行核函数之前，理解底层测试框架如何追踪读写与判定错误，可以大幅降低排错成本。

### GPU-Puzzles 引擎：`lib.py` 双模执行、时间片快照与访存计分

原版 GPU-Puzzles Notebook（Cells 8–10）的完整初始化代码与 [Colab 运行入口](https://colab.research.google.com/github/srush/GPU-Puzzles/blob/main/GPU_puzzlers.ipynb) 如下：

```python
!pip install -qqq git+https://github.com/chalk-diagrams/planar git+https://github.com/danoneata/chalk@srush-patch-1
!wget -q https://github.com/srush/GPU-Puzzles/raw/main/robot.png https://github.com/srush/GPU-Puzzles/raw/main/lib.py

import numba
import numpy as np
import warnings
from lib import CudaProblem, Coord

warnings.filterwarnings(
    action="ignore", category=numba.NumbaPerformanceWarning, module="numba"
)
```

每道 GPU 谜题都要求返回一个闭包工厂 `def xxx_test(cuda): def call(...): ... return call`，而非直接加 `@numba.cuda.jit` 装饰器。原因是 `lib.py` 中的 `CudaProblem` 会向同一份核函数注入两种不同的 `cuda` 实现：

1. **数值校验模式 `problem.check()` → `run_cuda()`**：注入真实的 `numba.cuda`，经 `numba.cuda.jit(fn)` 编译后按 `[blockspergrid.tuple(), threadsperblock.tuple()]` 启动，并用 `np.testing.assert_allclose(x, y)` 与 NumPy 规范 `spec(*self.inputs)` 比对。
2. **纯 CPU 符号追踪与绘图模式 `problem.show()` → `run_python()`**：不依赖 GPU，在纯 Python 中按双重循环枚举每个 Block 与 Thread，将输入输出包装为符号对象 `Table`：
   ```python
   for _, block in self.blockspergrid.enumerate():
       results[block] = {}
       for tt, pos in self.threadsperblock.enumerate():
           a = [Table(name, inp) for name, inp in zip(["a", "b", "c", "d"], self.inputs)]
           out = Table("out", self.out)
           c = Cuda(block, self.threadsperblock, pos)
           fn(c)(out, *a, *self.args)
           c.finish()
           results[block][pos] = (tt, a, c, out)
   ```

`lib.py` 中有四个直接影响做题报错与计分的关键机制：

- **`Coord(x, y)` 枚举顺序**：`Coord.enumerate()` 外层遍历 `i in range(self.y)`、内层遍历 `j in range(self.x)`，依次生成 `Coord(j, i)` 与颜色序号 `tt`（对应图顶部的彩色机器人图标）。
- **`Table`、`Scalar` 与 `ScalarHistory` 符号算符**：读取 `a[idx]` 时，`Table.__getitem__` 校验下标维度和越界后返回记录来源坐标的 `Scalar(("a", *idx))`；算术运算 `+` / `*` 生成 `ScalarHistory` 收集所有源 `Scalar`（与 Python 标量常数运算不增加额外读边）；写入 `out[idx] = val` 时将 `(idx, ScalarHistory)` 记入 `incoming`（写入字面常数如 `shared[li] = 0` 会被直接跳过，不画连线）。
- **`RefList` 与 `cuda.syncthreads()` 的时间片版本机制**：调用 `cuda.shared.array(size, dtype)` 会创建初始表 `Table("S0", zeros)` 并封装进 `RefList`。每次调用 `cuda.syncthreads()`，框架归档本轮 `incoming`，并向 `RefList.refs` 追加带撇号的新版本表 `S0'`、`S0''`……。绘图函数 `draw_base` 仅渲染 `range(1, c.rounds())` 的已同步版本——因此一旦写入共享内存后漏写 `cuda.syncthreads()`，`c.rounds()` 保持为 `1`，连线函数 `myconnect` 立即触发断言错误：
  ```text
  AssertionError: ('S0', 0): You may be reading/writing from an un'synced array
  ```
- **单线程最大访存计分表 `score(results)`**：扫描 `Block (0, 0)` 内全部线程的 `incoming` 边，统计**单线程最大值（Max Per Thread）**：写 `out` 记 `Global Writes`，写 `S*` 记 `Shared Writes`，读来源以 `"S"` 开头记 `Shared Reads`，其余记 `Global Reads`。GPU P9（1 Global Read）、P10/P11（2 Global Reads）与 P14（6 Global Reads）的硬性达标线即由此统计。

### Triton-Puzzles 引擎：`TRITON_INTERPRET=1` 与完整 `test()` 脚手架

Triton-Puzzles 全程运行在 Triton 的 CPU 解释器模式（`TRITON_INTERPRET=1`）上，通过 `triton_viz.trace("tracer")` 拦截每次 `tl.load` 与 `tl.store`，同步完成数值校验、越界审计与 3D 张量可视化。以下为原版 Notebook（Cells 1–3）的完整安装与测试脚手架代码：

```python
# 安装与导入（Cells 1-2）
!pip install -U git+https://github.com/Deep-Learning-Profiling-Tools/triton-viz
!pip install jaxtyping

import torch
import triton
from torch import Tensor
import triton.language as tl
import jaxtyping
from jaxtyping import Float32, Int32
import triton_viz
import inspect

# 可视化与自动测试框架（Cell 3）
def triton_viz_launch():
    # Colab 辅助启动器；本地运行时可替换为 triton_viz.launch(share=False)
    import time
    triton_viz.launch(share=True)
    try:
        while True:
            time.sleep(100)
    except KeyboardInterrupt:
        pass

def test(puzzle, puzzle_spec, nelem={}, B={"B0": 32}, viz=True):
    B = dict(B)
    if "N1" in nelem and "B1" not in B:
        B["B1"] = 32
    if "N2" in nelem and "B2" not in B:
        B["B2"] = 32

    triton_viz.clear()
    torch.manual_seed(0)
    signature = inspect.signature(puzzle_spec)
    args = {}
    for n, p in signature.parameters.items():
        print(p)
        args[n + "_ptr"] = ([d.size for d in p.annotation.dims], p)
    args["z_ptr"] = ([d.size for d in signature.return_annotation.dims], None)

    tt_args = []
    for k, (v, t) in args.items():
        tt_args.append(torch.rand(*v) - 0.5)
        if t is not None and t.annotation.dtypes[0] == "int32":
            tt_args[-1] = torch.randint(-100000, 100000, v)

    grid = lambda meta: (
        triton.cdiv(nelem["N0"], meta["B0"]),
        triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
        triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
    )

    triton_viz.trace("tracer")(puzzle)[grid](*tt_args, **B, **nelem)
    z = tt_args[-1]
    tt_args = tt_args[:-1]
    z_ = puzzle_spec(*tt_args)
    match = torch.allclose(z, z_, rtol=1e-3, atol=1e-3)
    print("Results match:", match)
    failures = None
    if viz:
        failures = triton_viz_launch()
    if not match or failures:
        if failures:
            print("Invalid Access:", failures)
        print("Yours:", z)
        print("Spec:", z_)
        print(torch.isclose(z, z_))
        return
    print("Correct!")
```

注意 `test(...)` 隐藏的两个重要工程约定：
1. 若 `nelem` 包含 `N1` 或 `N2` 而 `B` 未显式指定 `B1` / `B2`，框架默认补全 `B1 = 32`、`B2 = 32`（例如 Triton P3、P4、P5、P6）。
2. 输入张量形状与数据类型直接由 `puzzle_spec` 的 `jaxtyping` 注解推导：`Float32` 生成均匀分布于 $[-0.5, 0.5)$ 的随机浮点张量（包含正负数，可有效检验 ReLU 与 Softmax 数值稳定性），`Int32` 生成 $[-100000, 100000)$ 的随机整数张量（用于 P12 的 4-bit 打包权重与偏移量）。

<div class="formula-card">
<div class="box-label">无物理 GPU 本地一键环境配置</div>

```bash
# 1. GPU-Puzzles 本地配置：show() 纯 Python 运行；开启 CUDASIM 后 check() 也可在 CPU 跑通
pip install numba numpy colour git+https://github.com/chalk-diagrams/planar git+https://github.com/danoneata/chalk@srush-patch-1
export NUMBA_ENABLE_CUDASIM=1   # 必须在 import numba 之前设置

# 2. Triton-Puzzles 本地配置：强制使用 Triton CPU 解释器 + 本地 Web 可视化
pip install torch triton jaxtyping git+https://github.com/Deep-Learning-Profiling-Tools/triton-viz
export TRITON_INTERPRET=1
# 本地运行可视化时，将 triton_viz.launch(share=True) 改为 triton_viz.launch(share=False) 访问 127.0.0.1:8000
```

</div>

## Triton 四大入门热身内核与 `triton-viz` 读图规范

在进入 Triton Puzzle 1 之前，原版教材（Cells 4–11）通过 4 个递进式热身内核演示了 Triton 的核心访存原语与 `triton-viz` 界面读法。

### 热身 1：1D 掩码加载 `tl.load` 与解释器 `print` 调试

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(x_ptr):
    range = tl.arange(0, 8)
    # print works in the interpreter
    print(range)
    x = tl.load(x_ptr + range, range < 5, 0)
    print(x)

demo[(1, 1, 1)](torch.ones(4, 3))
triton_viz_launch()
```

两条关键硬件语义：
1. **块尺寸必须为 2 的幂**：无法编写 `tl.arange(0, 5)`，必须先分配 `tl.arange(0, 8)`，再传入 `mask = range < 5` 与 `other = 0`，将后 3 个越界槽位安全屏蔽并填 `0`，终端输出 `[1. 1. 1. 1. 1. 0. 0. 0.]`。
2. **底层指针是扁平 1D 线性地址**：对于形状 `(4, 3)` 的行主序张量，偏移 `0..4` 依次跨越第 0 行的 3 个元素（索引 `0, 1, 2`）与第 1 行的前 2 个元素（索引 `3, 4`）。

![triton-viz 在 Colab 终端中的启动日志：上方打印 Triton 解释器内 range 与掩码加载后的 x 张量，红框标出需要打开的 Cloudflare tunnel URL（本地运行改用 triton_viz.launch(share=False)）](/assets/images/triton/triton_introduction_c4_0.png)

![triton-viz Kernel Explorer 对 1D tl.load 的 3D 访存视图：4×3 输入张量中，被 mask = range < 5 实际读取的前 5 个行主序单元呈蓝色，被掩码屏蔽的其余 7 个单元呈灰色](/assets/images/triton/triton_introduction_c4_1.png)

### 热身 2：利用广播构造 2D 指针网格与双维联合掩码

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(x_ptr):
    i_range = tl.arange(0, 8)[:, None]
    j_range = tl.arange(0, 4)[None, :]
    range = i_range * 4 + j_range
    # print works in the interpreter
    print(range)
    x = tl.load(x_ptr + range, (i_range < 4) & (j_range < 3), 0)
    print(x)

demo[(1, 1, 1)](torch.ones(4, 4))
triton_viz_launch()
```

这里 `i_range` 形状为 `(8, 1)`、`j_range` 形状为 `(1, 4)`，按行步长 `4` 广播相加后生成 `(8, 4)` 偏移矩阵 `range`；双维边界条件必须用按位与 `&` 组合成 `(i_range < 4) & (j_range < 3)`（不能写 Python 关键字 `and`），仅加载 4×4 矩阵的左上角 4×3 子区域，其余 20 个槽位以 `0` 填充。

### 热身 3：1D 掩码写回 `tl.store`（橙色写回高亮）

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(z_ptr):
    range = tl.arange(0, 8)
    z = tl.store(z_ptr + range, 10, range < 5)

z = torch.ones(4, 3)
demo[(1, 1, 1)](z)
print(z)
triton_viz_launch()
```

注意参数顺序：`tl.store(ptr, value, mask)` 的第 2 参数为待写数值，第 3 参数为布尔掩码。在 `triton-viz` 中遵循固定色标——**蓝色代表 `tl.load` 读取，橙色代表 `tl.store` 写入，灰色代表被掩码屏蔽未触碰的元素**。

![triton-viz Kernel Explorer 对 tl.store(z_ptr + range, 10, range < 5) 的可视化：4×3 张量中被写入数值 10 的前 5 个行主序单元高亮为橙色，其余 7 个受掩码保护保持原值 1 的单元呈灰色](/assets/images/triton/triton_introduction_c8_0.png)

### 热身 4：`tl.program_id(0)` 跨块并行切片

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(x_ptr):
    pid = tl.program_id(0)
    range = tl.arange(0, 8) + pid * 8
    x = tl.load(x_ptr + range, range < 20)
    print("Print for each", pid, x)

x = torch.ones(2, 4, 4)
demo[(3, 1, 1)](x)
triton_viz_launch()
```

单个 Block 受片上寄存器与 SRAM 容量限制，处理大张量时需启动多块 Grid。此处 `x` 共 $2 \times 4 \times 4 = 32$ 个元素，`grid=(3, 1, 1)` 启动 3 个 Program：`pid = 0` 读取 `[0..7]`，`pid = 1` 读取 `[8..15]`，`pid = 2` 读取 `[16..19]`（`20..23` 被 `range < 20` 屏蔽）。在 `triton-viz` 左侧 `Program IDs` 面板拖动 `X` 滑块，即可逐块检查各实例的访存足迹。

{% details 展开完整参考题解与逐行剖析 %}

下面给出同一任务——**1D 多块向量加常数（$N_0 = 200$，块宽 $B_0 = 32$，即 $G = \lceil 200 / 32 \rceil = 7$ 个 Block）**——在 CUDA（Numba）与 Triton 下的完整可运行对照实现，并逐行解剖其硬件映射等价性。

**实现 A：Numba CUDA 线程级 SIMT（对应 GPU P6 范式）**

```python
def map_block_ref(cuda):
    def call(out, a, size) -> None:
        # 1. 每个线程仅计算自己的单个标量全局坐标 i ∈ [0, 223]
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        # 2. 标量分支 Guard：拦截第 7 块中 i ∈ [200, 223] 的 24 个越界线程
        if i < size:
            # 3. 单个标量读、寄存器加常数、单个标量写
            out[i] = a[i] + 10.0

    return call
```

**实现 B：OpenAI Triton 块级 SPMD（对应 Triton P2 范式）**

```python
@triton.jit
def add_block_ref(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # 1. 获取当前 Block 编号 pid ∈ {0, 1, ..., 6}
    pid = tl.program_id(0)
    # 2. 一次性构造长度为 B0=32（2 的幂）的连续全局偏移向量
    offs = pid * B0 + tl.arange(0, B0)
    # 3. 向量化布尔掩码：在 pid=6 时前 8 位为 True，后 24 位为 False
    mask = offs < N0
    # 4. 向量化合并加载：越界槽位填 0.0，不触发非法 HBM 读事务
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # 5. 片上寄存器块逐元素加 10.0
    z = x + 10.0
    # 6. 掩码写回：确保越界地址不被覆写
    tl.store(z_ptr + offs, z, mask=mask)
```

**逐行等价剖析**：

1. **并行维度对齐**：CUDA 启动 `blockspergrid=(7, 1), threadsperblock=(32, 1)` 共 224 个标量线程；Triton 启动 `grid=(7, 1, 1)` 共 7 个 Program，每个 Program 内部处理长度 `B0=32` 的向量块，两者覆盖的全局索引集合均为 $\{0, 1, \dots, 223\}$。
2. **合并访存（Coalescing）**：相邻 `threadIdx.x` 与相邻 `tl.arange(0, B0)` 槽位均访问连续 4 字节地址，32 个 FP32 元素恰好打包成单个 128 字节缓存行事务（Cache Line Transaction），达到最高 HBM 带宽利用率。
3. **热身 Demo 2 的 2D 广播推广**：当从 1D 推广到 $(N_1, N_0)$ 矩阵时，CUDA 只需增加 `j = blockIdx.y * blockDim.y + threadIdx.y` 并写 `if i < N1 and j < N0:`；Triton 则将两个 1D 偏移向量升维为 `offs_1[:, None]` 与 `offs_0[None, :]`，按行步长 `N0` 线性组合 `offs_1[:, None] * N0 + offs_0[None, :]`，并用 `(offs_1[:, None] < N1) & (offs_0[None, :] < N0)` 实施双维掩码保护。

{% enddetails %}

## 26 题双轨完整索引与能力进阶路线

下表汇总全部 14 道 GPU Puzzles 与 12 道 Triton Puzzles 的函数入口、张量形状、硬件/算法核心考点及各单题精讲页直达链接。

### 轨道 A：GPU Puzzles（CUDA 线程级 SIMT · 14 题）

| 题号 | 题目名称 | 入口函数与测试规格 | 核心硬件与算法考点 | 单题精讲 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU P01** | Map | `map_test` · $N=4$，`TPB=(4,1)` | 单块 1D `cuda.threadIdx.x` 标量映射 | [进入 GPU P01](gpu-p01-map/) |
| **GPU P02** | Zip | `zip_test` · $N=4$，`TPB=(4,1)` | 双输入张量 `a, b` 对齐读取与合并访存 | [进入 GPU P02](gpu-p02-zip/) |
| **GPU P03** | Guards | `map_guard_test` · $N=4$，`TPB=(8,1)` | 线程数大于元素数时的边界守卫与 Warp 掩码 | [进入 GPU P03](gpu-p03-guards/) |
| **GPU P04** | Map 2D | `map_2D_test` · $2\times 2$，`TPB=(3,3)` | 2D 线程坐标 `threadIdx.x/y` 与双维越界守卫 | [进入 GPU P04](gpu-p04-map-2d/) |
| **GPU P05** | Broadcast | `broadcast_test` · `a:(2,1), b:(1,2)`，`TPB=(3,3)` | 2D 网格实现列向量与行向量外积广播加 | [进入 GPU P05](gpu-p05-broadcast/) |
| **GPU P06** | Blocks | `map_block_test` · $N=9$，`Grid=(3,1), TPB=(4,1)` | 1D 二级全局坐标 `blockIdx.x * blockDim.x + threadIdx.x` | [进入 GPU P06](gpu-p06-blocks/) |
| **GPU P07** | Blocks 2D | `map_block2D_test` · $5\times 5$，`Grid=(2,2), TPB=(3,3)` | 2D Grid × 2D Block 全局坐标与尾部块越界裁剪 | [进入 GPU P07](gpu-p07-blocks-2d/) |
| **GPU P08** | Shared | `shared_test` · $N=8$，`Grid=(2,1), TPB=(4,1)` | 静态 `cuda.shared.array(TPB, float32)` 与 `syncthreads()` | [进入 GPU P08](gpu-p08-shared/) |
| **GPU P09** | Pooling | `pool_test` · $N=8$，`TPB=(8,1)` | 3 元素滑窗求和，每线程严格 1 次 Global Read | [进入 GPU P09](gpu-p09-pooling/) |
| **GPU P10** | Dot Product | `dot_test` · $N=8$，`TPB=(8,1)` | 共享内存逐元素乘积缓存与规约写回（2 读 1 写） | [进入 GPU P10](gpu-p10-dot-product/) |
| **GPU P11** | 1D Conv | `conv_test` · Test1 `6/3`，Test2 `15/4`，`TPB=8` | 共享内存 Halo 光晕区跨块预加载与卷积核缓存（2 读 1 写） | [进入 GPU P11](gpu-p11-conv1d/) |
| **GPU P12** | Prefix Sum | `sum_test` · Test1 `N=8`，Test2 `N=15`，`TPB=8` | 共享内存 $O(\log \text{TPB})$ 并行归约树与防死锁屏障 | [进入 GPU P12](gpu-p12-prefix-sum/) |
| **GPU P13** | Axis Sum | `axis_sum_test` · `BATCH=4, SIZE=6`，`Grid=(1,4), TPB=(8,1)` | 沿 `blockIdx.y` 批次并行 + 块内树形规约与零填充 | [进入 GPU P13](gpu-p13-axis-sum/) |
| **GPU P14** | MatMul | `mm_oneblock_test` · Test1 `2×2`，Test2 `8×8`，`TPB=3` | 2D 分块滑窗 GEMM、双 `syncthreads()` 与 6 次 Global Read 极限 | [进入 GPU P14](gpu-p14-matmul/) |

### 轨道 B：Triton Puzzles（Block 级 SPMD · 12 题）

| 题号 | 题目名称 | 核函数与张量规格 | 核心硬件与算法考点 | 单题精讲 |
| :--- | :--- | :--- | :--- | :--- |
| **Triton P01** | Constant Add | `add_kernel` · `x:(32)`，`N0=32, B0=32` | 单 Block `tl.arange`、`tl.load` 与 `tl.store` 基本流水 | [进入 Triton P01](triton-p01-const-add/) |
| **Triton P02** | Constant Add Block | `add_mask2_kernel` · `x:(200)`，`N0=200, B0=32` | 1D `tl.program_id(0)` 分片与 `mask = offs < N0` 尾部防越界 | [进入 Triton P02](triton-p02-const-add-block/) |
| **Triton P03** | Outer Vector Add | `add_vec_kernel` · `x:(32), y:(32)`，`N0=N1=32` | 2D 广播 `x[None,:] + y[:,None]` 与行主序偏移 `j*N0 + i` | [进入 Triton P03](triton-p03-outer-add/) |
| **Triton P04** | Outer Vector Add Block | `add_vec_block_kernel` · `x:(100), y:(90)`，`N0=100, N1=90` | 2D `program_id(0/1)` 分块与双维联合掩码 `&` | [进入 Triton P04](triton-p04-outer-add-block/) |
| **Triton P05** | Fused Outer Mul | `mul_relu_block_kernel` · `x:(100), y:(90)`，`N0=100, N1=90` | 外积乘与 `tl.where(val > 0, val, 0)` 寄存器级算子融合 | [进入 Triton P05](triton-p05-fused-outer-mul/) |
| **Triton P06** | Fused Outer Mul Bwd | `mul_relu_block_back_kernel` · `x:(90,100), y:(90), dz:(90,100)` | 链式法则手写融合反向核：按前向符号门控梯度 `dx` | [进入 Triton P06](triton-p06-fused-bwd/) |
| **Triton P07** | Long Sum | `sum_kernel` · `x:(4,200)`，`B0=1, B1=32, T=200` | 沿超长序列维 `T` 的分块 `for` 循环与 `tl.sum` 累加 | [进入 Triton P07](triton-p07-long-sum/) |
| **Triton P08** | Long Softmax | `softmax_kernel` · `x:(4,200)`，`B0=1, B1=32, T=200` | 数值稳定减最大值、`tl.exp2` 换底与 2-Pass Online Softmax | [进入 Triton P08](triton-p08-long-softmax/) |
| **Triton P09** | Simple FlashAttention | `flashatt_kernel` · `q,k,v:(200)`，`B0=64, T=200` | 单循环 Online Softmax 重缩放、免物化 $O(T^2)$ 注意力矩阵 | [进入 Triton P09](triton-p09-flashattn/) |
| **Triton P10** | 2D Convolution | `conv2d_kernel` · `x:(4,8,8), k:(4,4)`，`B0=1` | 2D 滑窗偏移构造、越界零填充掩码与卷积核广播 | [进入 Triton P10](triton-p10-conv2d/) |
| **Triton P11** | Matrix Multiplication | `dot_kernel` · `x,y:(4,32,32)`，`B0=B1=B_MID=16, B2=1` | 3D 批处理 Grid、沿 `MID` 分块循环与 `tl.dot` 矩阵乘累加 | [进入 Triton P11](triton-p11-matmul/) |
| **Triton P12** | Quantized MatMul | `quant_dot_kernel` · `W:int32(32,8), act:(64,32)`，`FPINT=8, GROUP=8` | INT4 位解包（`>>` 与 `& 0xF`）、分组反量化与融合 GEMM | [进入 Triton P12](triton-p12-quant-matmul/) |

### 双轨同构算法对照表

若希望按算法主题交叉学习，可对照以下五组同构题目，直接观察线程级与块级抽象的写法演化：

| 算法模式 | GPU-Puzzles（线程级实现） | Triton-Puzzles（块级实现） | 抽象跃迁要点 |
| :--- | :--- | :--- | :--- |
| **1D/2D 分块寻址** | [GPU P03](gpu-p03-guards/) / [P06](gpu-p06-blocks/) / [P07](gpu-p07-blocks-2d/) | [Triton P02](triton-p02-const-add-block/) / [P04](triton-p04-outer-add-block/) | 标量 `if` 守卫 → 向量布尔 `mask` 谓词 |
| **外积广播运算** | [GPU P05](gpu-p05-broadcast/) | [Triton P03](triton-p03-outer-add/) / [P05](triton-p05-fused-outer-mul/) | 双标量坐标索引 → `[:, None]` 与 `[None, :]` 指针广播 |
| **多维归约求和** | [GPU P12](gpu-p12-prefix-sum/) / [P13](gpu-p13-axis-sum/) | [Triton P07](triton-p07-long-sum/) / [P08](triton-p08-long-softmax/) | 手写 Shared Memory 归约树与同步 → 块循环累加 + `tl.sum` / `tl.max` |
| **滑窗局部卷积** | [GPU P09](gpu-p09-pooling/) / [P11](gpu-p11-conv1d/) | [Triton P10](triton-p10-conv2d/) | 手动加载 Halo 光晕区 + 同步 → 滑窗偏移张量 + 越界 `other=0.0` |
| **分块矩阵乘** | [GPU P14](gpu-p14-matmul/) | [Triton P11](triton-p11-matmul/) / [P12](triton-p12-quant-matmul/) | 手动双 `syncthreads()` 滑窗搬运 → 沿 `MID` 迭代 + `tl.dot`（Tensor Core） |

## 高频内核缺陷清单与入门自检

在 26 道谜题的调试过程中，超过 90% 的失败源自以下五类底层缺陷：

| 缺陷类别 | 典型错误写法 | 硬件 / 框架后果 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **尾部越界读写** | 省略 `if i < size:` 或漏传 `tl.load`/`tl.store` 的 `mask` | 真实 GPU 触发非法显存访问或静默踩坏相邻张量；`triton_viz` 报 `Invalid Access` | 严格对每个独立维度构造边界守卫或按位与 `&` 组合掩码 |
| **条件分支内屏障死锁** | 将 `cuda.syncthreads()` 写入 `if i < size:` 或 `if local_i < step:` 内部 | 被分支跳过的线程永不到达屏障，真实 GPU 上整个 Block 永久死锁 | 屏障必须位于所有线程必经的统一控制流路径上，仅对读写语句加条件 |
| **掩码填充值选错单位元** | Softmax 求最大值时对越界槽位填 `other=0.0` | 当输入行全为负数时，`0.0` 胜出成为伪最大值，整行归一化结果全部失真 | 加法/卷积/矩阵乘用 `other=0.0`，求最大值（Softmax/FlashAttention）必须用 `other=-float('inf')` |
| **行主序步长乘错轴** | 形状 `(N1, N0)` 张量误写 `offs_1 * N1 + offs_0` 或把 `N0`/`N1` 互换 | 访问错位元素或越界崩溃，且在方阵测试（$N_1 = N_0$）下可能被掩盖 | 永远用**该维之后所有内层维度的乘积**作步长：2D 行偏移乘列数 `N0` |
| **非静态或非幂次尺寸** | CUDA `shared.array(size, ...)` 传运行期变量；Triton 写 `tl.arange(0, 6)` | Numba 编译失败；Triton 报 shape 必须为 2 的幂错误 | CUDA 用编译期常量 `TPB`；Triton 向上取 2 的幂配合 `mask` 裁剪 |

{% details 自检 1：处理长度 N0=200、块宽 B0=32 的 1D 张量时，需要多少个 Block？CUDA 与 Triton 的越界防护在控制流上有何本质差异？ %}

1. **Block 数量与尾部槽位**：$\lceil 200 / 32 \rceil = \lfloor (200 + 31) / 32 \rfloor = 7$ 个 Block，共覆盖 $224$ 个槽位。前 6 个 Block（索引 `0..191`）全部有效；第 7 个 Block 覆盖 `192..223`，其中 `200..223` 共 **24 个尾部槽位越界**。
2. **CUDA 控制流差异**：通过标量 `if i < size:` 屏蔽最后 24 个线程的访存；若核函数后续需要 `cuda.syncthreads()`，必须先退出该 `if` 分支再调用同步屏障，否则在物理 GPU 上发生死锁。
3. **Triton 向量谓词差异**：由于 `tl.arange(0, 32)` 长度固定为 2 的幂，必须通过 `mask = offs < N0` 传给 `tl.load(..., mask=mask, other=...)` 和 `tl.store(..., mask=mask)`；且 `other` 必须选取对应算子的数学单位元（求和用 `0.0`，取最大值用 `-float('inf')`）。

{% enddetails %}

{% details 自检 2：为什么 lib.py 能在纯 CPU 上抓出漏写 cuda.syncthreads()，而 triton_viz 能定位行主序步长写反？ %}

1. **`lib.py` 的时间片版本机制**：`Shared.array` 返回封装了表列表的 `RefList`，初始仅含未同步表 `S0`。只有调用 `cuda.syncthreads()` 才会推进生成已同步表 `S0'`、`S0''`。绘图函数 `draw_base` 只渲染已同步表，若写入共享内存后未同步就读取或退出，`myconnect` 找不到图元即抛出 `You may be reading/writing from an un'synced array`。
2. **`triton_viz` 的地址区间拦截机制**：在 `TRITON_INTERPRET=1` 解释器逐个执行 Program 实例时，`triton_viz.trace("tracer")` 记录每次 `tl.load`/`tl.store` 中所有 `mask == True` 槽位的线性字节偏移，并与目标 PyTorch 张量的合法内存范围核对。一旦步长写反导致有效偏移越界，立刻报告 `Invalid Access` 并在 3D 张量网格中以错位的蓝/橙块直观呈现。

{% enddetails %}

{% details 自检 3：对形状为 (90, 100) 的行主序张量（N1=90 行，N0=100 列），使用块尺寸 B1=32, B0=32 切分时，Program Grid 维度、pid=(2, 1) 负责的行列范围以及有效元素数分别是多少？ %}

1. **Grid 维度**：$\text{grid}_0 = \text{cdiv}(100, 32) = 4$（沿列轴 $N_0$），$\text{grid}_1 = \text{cdiv}(90, 32) = 3$（沿行轴 $N_1$），故 `grid = (4, 3, 1)`，共启动 $12$ 个 Program 实例。
2. **`pid_0 = 2, pid_1 = 1` 的坐标范围**：
   - 列索引 $\mathbf{offs}_0 = 2 \times 32 + [0..31] = [64..95]$，全部满足 $< 100$（32 列有效）。
   - 行索引 $\mathbf{offs}_1 = 1 \times 32 + [0..31] = [32..63]$，全部满足 $< 90$（32 行有效）。
   - 有效元素数为 $32 \times 32 = 1024$，全部落入内部完整块。
3. **对比尾部角块 `pid_0 = 3, pid_1 = 2`**：列索引 `[96..127]` 仅 4 列有效（`96..99`），行索引 `[64..95]` 仅 26 行有效（`64..89`），该块仅 $26 \times 4 = 104$ 个元素通过双维掩码 `(offs_1[:, None] < 90) & (offs_0[None, :] < 100)`，其余 $920$ 个槽位被屏蔽。

{% enddetails %}

<div class="takeaway">

**核心要点**：两条轨道并非彼此割裂的 API 手册，而是同一套 GPU 硬件原理在两种抽象尺度上的镜像——先在 GPU Puzzles 中把 `threadIdx`、`blockIdx`、Shared Memory 同步与访存计数练到肌肉记忆，再在 Triton Puzzles 中用块级指针广播、幂次掩码与片上算子融合重构高阶 AI 算子。

</div>

<div class="next-section">

开始第一题：[GPU Puzzle 1：Map（逐元素并行映射） →](gpu-p01-map/)

</div>
