---
title: Triton Puzzle 7：Long Sum（超长维度循环分块规约）
---

前六道 Triton 题目均属于**无循环单步算子**：每个 Program 实例将输入分块一次性载入片上寄存器，完成逐元素或广播运算后直接写回。然而在神经网络实际计算（如 LayerNorm 均值方差、Softmax 归一化分母、长序列池化与矩阵内积）中，待规约维度长度 $T$ 往往远超单块宽度 $B_1$，既无法满足 `tl.arange` 的 $2$ 的幂静态长度要求，也受限于流多处理器（SM）有限的片上寄存器与 SRAM 容量。

本节通过 **Long Sum** 引入 Triton 核心范式——**块内 `for` 循环分块规约**：沿批次维度 $N_0$ 启动一维并行 Program 网格，每个 Program 独占 `B0` 行数据，在内部以固定步长 `B1` 顺序滑窗遍历长度为 $T$ 的规约轴，在片上寄存器中持续累加局部和，最终仅执行一次合并写回，全程无需跨块同步或全局原子操作。

## 题目规格、张量形状与原版数据流图

给定二维单精度浮点矩阵 $x \in \mathbb{R}^{N_0 \times T}$，核函数需沿最后一个维度（行内长度为 $T$ 的序列轴）求和，输出长度为 $N_0$ 的一维向量 $z \in \mathbb{R}^{N_0}$：

$$z_i = \sum_{j=1}^{T} x_{i, j} \quad \text{for } i = 1 \ldots N_0$$

> 注：原题公式沿用 1-based 数学记号 $i = 1 \ldots N_0, \; j = 1 \ldots T$；在 PyTorch 与 Triton 线性显存布局中，对应的零基坐标为行下标 $i \in \{0, 1, \dots, N_0 - 1\}$ 与列下标 $j \in \{0, 1, \dots, T - 1\}$，且矩阵 $x$ 按行主序连续存储，步长（stride）为 `(T, 1)`。

本题仅激活第 0 维 Program 轴（沿批次维并行），沿规约维 `T` 在每个 Program 内部按 `B1 < T` 分块循环处理。具体张量形态与测试配置如下表：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入张量 `x`** | `Float32[Tensor, "4 200"]` | 行主序连续显存布局，元素按 `torch.rand(4, 200) - 0.5` 生成，行步长为 `T = 200` |
| **输出张量 `z`** | `Float32[Tensor, "4"]` | 预分配的 1D 全局显存缓冲区，每个批次写入 1 个 FP32 标量总和 |
| **参考规范 `sum_spec`** | `x.sum(1)` | 沿 `dim = 1`（列轴）规约求和，消除长度 200 的维度 |
| **尺寸参数 `nelem`** | `{"N0": 4, "N1": 32, "T": 200}` | 批次数 $N_0 = 4$，实际规约轴长度 $T = 200$（`N1 = 32` 仅用于控制测试网格第 1 维为 `1`） |
| **分块参数 `B`** | `{"B0": 1, "B1": 32}` | 编译期常量 `B0 = 1`（每 Program 负责 1 行）、`B1 = 32`（每轮循环加载 32 列） |
| **启动网格 `grid`** | `(4, 1, 1)` | $\text{cdiv}(4, 1) = 4$，$\text{cdiv}(32, 32) = 1$，$\text{cdiv}(1, 1) = 1$；共启动 4 个并行 Program |
| **循环分块轮数 $K$** | $\lceil 200 / 32 \rceil = 7$ | 前 6 轮满载读取 32 个有效元素，第 7 轮（$i = 192$）读取 8 个有效元素并屏蔽 24 个越界槽位 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 数值误差在容差内，且 `triton_viz` 访存追踪器报告零越界读写 |

![Triton Puzzle 7 (Long Sum) 块级循环规约示意图：左侧矩形 x 沿纵轴按批次划分为编号 1、2、3 的三个并行 Program 条带，每个条带沿横轴（超长维度 T）从左至右由 1 个实线蓝色块与多个虚线蓝色块组成，表示同一个 Program 实例通过 for 循环顺序分块加载并累加（最右侧虚线块超出 x 边界，对应尾部 mask 零填充保护）；右侧绿色竖条 z 标注 1、2、3，表示各 Program 在循环结束后一次性写回最终归约结果](/assets/images/triton/triton_puzzle_7_long_sum_c32_0.png)

解读原版示意图中的三个核心视觉编码：

- **纵向不同数字（`1` / `2` / `3`）= 空间并行**：不同批次条带映射到不同的 `tl.program_id(0)`，彼此在独立的 SM 线程块上并发执行，无数据依赖。
- **横向相同数字的实线块 → 虚线块 = 时间串行循环**：同一行的实线块与后续虚线块标有相同编号，代表由**同一个 Program 实例**通过 `for` 循环分批载入长度为 `B1` 的切片并在寄存器中就地累加，而不是启动多个并行块沿横轴切分。
- **右侧虚线越界与绿色写回柱**：最右侧虚线块略微超出黑色外框，直观提示 $T$ 未必被 $B_1$ 整除（本题 $200 = 6 \times 32 + 8$），尾部越界槽位必须经由 `mask` 屏蔽并填充加法单位元 `other=0.0`；整条循环全部结束后，每个 Program 才向右侧绿色输出向量 `z` 写入一次最终结果。

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 33）中 Puzzle 7 的完整参考规范、起始核函数模板与评测调用：

```python
def sum_spec(x: Float32[Tensor, "4 200"]) -> Float32[Tensor, "4"]:
    return x.sum(1)

@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    # TODO: add implementation
    return

test(sum_kernel, sum_spec, B={"B0": 1, "B1": 32}, nelem={"N0": 4, "N1": 32, "T": 200})
```

上游提示原文同样言简意赅：*"Hint: You will need a for loop for this problem. These work and look the same as in Python."*

<div class="intuition-box">
<div class="box-label">接口解惑：为什么核函数签名里同时有 N1 和 T，且测试传入 N1 = 32？</div>

对照 Cell 3 中通用评测函数 `test()` 的启动网格计算逻辑即可彻底看清原因：

```python
grid = lambda meta: (
    triton.cdiv(nelem["N0"], meta["B0"]),
    triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
    triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
)
```

- 测试框架按 `nelem` 中的键把参数原样以关键字形式透传给核函数，同时要求网格第 1 轴为 `cdiv(N1, B1)`。
- 本题只希望沿批次维 $N_0$ 启动并行 Program，**不希望**沿规约维再切分第二条并行网格轴；因此测试调用故意设置 `N1 = 32` 与 `B1 = 32` 相等，使 `grid[1] = cdiv(32, 32) = 1`，从而在保持 `grid = (4, 1, 1)` 单轴并行的同时，把循环分块尺寸 `B1 = 32` 作为 `tl.constexpr` 注入核函数。
- **核心警示**：在核函数内部，输入矩阵 `x` 的真实列数（也是相邻两行之间的内存步长）是 `T = 200`，而非 `N1 = 32`；`N1` 在 `sum_kernel` 实现体中**不应被用作行步长或循环上界**。

</div>

## 硬件执行模型、循环分块寻址与数学推导

### 为什么用 Program 内循环替代沿 `T` 的二维并行网格？

当输入矩阵形状为 $(N_0, T)$ 且 $T \gg B_1$ 时，存在两种架构选择：一是沿 $(N_0, T)$ 启动二维网格，二是仅沿 $N_0$ 启动一维网格并在每个 Program 内用 `for` 循环遍历 $T$。从 GPU 硬件执行第一性原理出发，单 Program 循环分块具有三项结构优势：

1. **片上寄存器容量与 $2$ 的幂约束解耦**：单块 SM 的寄存器文件容量有限（例如 Ampere/Hopper 架构每 SM 共 64K 个 32 位寄存器），且 `tl.arange(0, B1)` 强制块宽为编译期 $2$ 的幂。通过将单次载入窗口固定在较小的 $B_1$（如 $32, 64, 128$），内核就能以恒定 $O(B_0 B_1)$ 片上存储处理任意长度（包括非 $2$ 的幂、甚至上百万长度）的 $T$，杜绝寄存器溢出（Register Spilling）到本地显存。
2. **消除跨块写入竞态与全局原子锁**：GPU 硬件不提供跨 Thread Block（CTA）的轻量同步屏障。如果沿 $T$ 轴拆分成 $K$ 个独立 Program 并行求和，各 Program 写回同一个 `z[i]` 时必须依赖全局 `tl.atomic_add`（在 L2 缓存处串行化且破坏浮点加法确定性），或者被迫拆成两阶段内核（第一阶段写回 $N_0 \times K$ 个中间局部和到 HBM，第二阶段重新读回再规约）。
3. **片上寄存器常驻累加器**：在单 Program 循环模式下，累加器 `acc` 全程驻留在 SM 寄存器文件内，整个规约过程只发生一次最终 HBM 写回，中间状态零落盘、零原子争用。

### 数学推导：分块分解、二维指针映射、合并访存与算术强度

<div class="formula-card">
<div class="box-label">数学推导：循环分块恒等式、延迟归约等价性与带宽瓶颈定量分析</div>

**1. 尾部零填充与分块求和代数分解**

设规约轴长度为 $T \in \mathbb{Z}^+$，循环分块宽度为 $B_1 = 2^m$，总迭代轮数由向上取整除法给出：

$$K = \left\lceil \frac{T}{B_1} \right\rceil = \left\lfloor \frac{T + B_1 - 1}{B_1} \right\rfloor$$

代入本题参数 $T = 200, \; B_1 = 32$：

$$K = \left\lfloor \frac{200 + 32 - 1}{32} \right\rfloor = \left\lfloor \frac{231}{32} \right\rfloor = 7$$

尾部越界槽位数为：

$$T_{\text{tail}} = K \cdot B_1 - T = 7 \times 32 - 200 = 24$$

为将非整除边界统一纳入定长 $B_1$ 向量化运算，定义长度为 $K B_1$ 的零延拓序列 $\tilde{x}_{i, j}$：

$$\tilde{x}_{i, j} = \begin{cases} x_{i, j}, & 0 \le j < T \\ 0, & T \le j < K B_1 \end{cases}$$

由于 $0$ 是实数加法的**单位元**（$a + 0 = a$），延拓后的区间求和严格等于原规约和。令 $j = k B_1 + r$（其中块序号 $k \in \{0, \dots, K-1\}$，块内偏移 $r \in \{0, \dots, B_1 - 1\}$），利用有限和的结合律得到**逐块即时归约形式**（方案一）：

$$z_i = \sum_{j=0}^{T-1} x_{i, j} = \sum_{j=0}^{K B_1 - 1} \tilde{x}_{i, j} = \sum_{k=0}^{K-1} \underbrace{\left( \sum_{r=0}^{B_1 - 1} \tilde{x}_{i, \, k B_1 + r} \right)}_{\text{第 } k \text{ 轮内执行 } \texttt{tl.sum(x, axis=1)}}$$

进一步交换有限二重求和次序，得到**寄存器向量延迟归约形式**（方案二）：

$$z_i = \sum_{r=0}^{B_1 - 1} \underbrace{\left( \sum_{k=0}^{K-1} \tilde{x}_{i, \, k B_1 + r} \right)}_{\text{循环内仅做逐元素 } \texttt{acc += x}}$$

该恒等式在实数域上完全等价，但在硬件执行上存在本质差异：方案一在循环内调用 $K$ 次 `tl.sum`（每次都需触发 Warp Shuffle 蝴蝶规约或跨 Warp Shared Memory 归约），而方案二将 $K$ 次跨通道归约压缩为循环结束后的**单次 `tl.sum`**，循环体内部仅剩纯寄存器并行加法指令 `add.f32`。

**2. 二维行主序指针偏移矩阵与 128 字节合并访存**

记第 0 轴程序编号为 $\text{pid}_0 = \text{tl.program\_id}(0) \in \{0, \dots, G_0 - 1\}$，其中 $G_0 = \lceil N_0 / B_0 \rceil$。批次行偏移向量与有效行掩码为（形状均为 `(B0,)`）：

$$\mathbf{off}_0 = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1], \qquad \mathbf{m}_0 = (\mathbf{off}_0 < N_0)$$

在第 $k$ 轮迭代（循环起点 $i = k B_1 \in \{0, 32, 64, 96, 128, 160, 192\}$），列偏移向量与有效列掩码为（形状均为 `(B1,)`）：

$$\mathbf{off}_1^{(k)} = i + [0, 1, \dots, B_1 - 1], \qquad \mathbf{m}_1^{(k)} = (\mathbf{off}_1^{(k)} < T)$$

矩阵 $x$ 形状为 $(N_0, T)$ 且行主序连续，元素 $(p, r)$ 对应的全局二维坐标为 $(\text{off}_0[p], \; \text{off}_1^{(k)}[r])$，通过广播外和构造形状为 `(B0, B1)` 的线性偏移矩阵与二维联合布尔掩码：

$$\mathbf{Off}^{(k)}[p, r] = \text{off}_0[p] \cdot T + \text{off}_1^{(k)}[r]$$

$$\mathbf{M}^{(k)}[p, r] = m_0[p] \land m_1^{(k)}[r]$$

设 `x_ptr` 物理基地址为 $\text{base}_x$，单精度浮点字节宽 $s = 4\text{ B}$，则物理字节地址为：

$$\text{addr}_x^{(k)}(p, r) = \text{base}_x + 4 \cdot \left(\text{off}_0[p] \cdot T + i + r\right)$$

沿最内层列维 $r$ 计算相邻槽位的字节跨度：

$$\Delta_r \text{addr}_x = \text{addr}_x^{(k)}(p, r + 1) - \text{addr}_x^{(k)}(p, r) = 4\text{ B}$$

单轮单行读取 $B_1 = 32$ 个连续 `float32` 元素恰好占据：

$$B_1 \cdot s = 32 \times 4\text{ B} = 128\text{ B}$$

与 NVIDIA GPU 单个 L1 Cache Line（$128\text{ B}$，4 个 $32\text{ B}$ HBM 扇区）完美对齐。当 $T$ 为 $32$ 的倍数时，每轮加载均合并为单次满带宽事务；即便 $T = 200$ 使第 1、2、3 行基址偏移 $200 \times 4 = 800\text{ B}$（非 128 字节整倍对齐，但为 32 字节扇区整倍对齐），L1/L2 仍以最小扇区数高效合并，无跨步离散访存惩罚。

**3. 算术强度（Arithmetic Intensity）与 Roofline 瓶颈**

对整个 $(N_0, T)$ 输入张量执行 `Long Sum`：

- **有效浮点运算量**：每行做 $T - 1$ 次 FP32 加法，总计 $\text{FLOPs} = N_0 (T - 1)$（本题 $4 \times 199 = 796\text{ FLOPs}$）。
- **片外 HBM 总读写字节数**：读取 $x$ 占 $4 N_0 T\text{ B}$，每行循环结束后仅写回 1 个标量到 $z$ 占 $4 N_0\text{ B}$，合计：

$$\text{Bytes}_{\text{HBM}} = 4 N_0 T + 4 N_0 = 4 N_0 (T + 1)\;\text{B}$$

（本题为 $4 \times 4 \times 201 = 3216\text{ B}$）。由此得算术强度：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} = \frac{N_0 (T - 1)}{4 N_0 (T + 1)} = \frac{T - 1}{4(T + 1)}$$

代入 $T = 200$ 得 $\text{AI} = \frac{199}{804} \approx 0.2475\;\text{FLOP/B}$；即使 $T \to \infty$，算术强度上界也仅为 $0.25\;\text{FLOP/B}$，远低于现代 GPU 超过 $100\;\text{FLOP/B}$ 的计算—带宽脊点。因此 `Long Sum` 属于**纯粹的显存带宽受限（Memory-Bound）算子**，性能上限由 HBM 顺序读吞吐量决定。

</div>

### 交互实验：循环分块二维偏移与尾部零填充掩码

在 `sum_kernel` 的每一轮 `for` 循环中，当前切片的二维偏移公式 `off = off_0[:, None] * T + off_1[None, :]` 与二维掩码 `mask = mask_0[:, None] & mask_1[None, :]` 在结构上与二维网格分块完全同构——区别仅在于列块编号从并行 `pid_1` 换成了循环轮次 $k = i / B_1$。使用下方模拟器，将 `N1` 视为规约轴长度 `T`、将 `pid_1` 视为循环轮次 $k$，动手观察三种边界状态：

- **实验 1（前序满载迭代 $k = 0$）**：将 `N0` 设为 `3`、`N1`（即 `T`）设为 `5`，将 `Program ID` 调至 `(0, 0)`。观察第 0 行地址为 `ptr+0..ptr+3`、第 1 行地址为 `ptr+5..ptr+8`（行步长严格等于 `N1 = 5`），有效访存占比 `100%`（`8/8`），对应本题前 6 轮（$i = 0, 32, \dots, 160$）的满载读取。
- **实验 2（尾部非对齐迭代 $k = 1$，类比 $T = 200, i = 192$）**：保持 `N0 = 3, N1 = 5`，将 `Program ID` 切至 `(0, 1)`。此时列坐标跨至 `[4, 5, 6, 7]`，仅列 `4` 满足 `off_1 < 5`（有效占比骤降至 `25%`），其余 6 格全部变为 `MASK=0`。在 `Long Sum` 中，这些 `MASK=0` 槽位必须通过 `other=0.0` 填零，否则脏数据会直接污染后续累加器。
- **实验 3（批次维非整除 $N_0 \bmod B_0 \ne 0$）**：保持 `N0 = 3, N1 = 5`，将 `Program ID` 切至 `(1, 0)`。观察行 `g0 = 2` 有效而行 `g0 = 3` 整行 `MASK=0`——这正是 `mask` 必须联合 `mask_0[:, None] & mask_1[None, :]` 且最终写回 `tl.store` 必须携带 `mask=mask_0` 的根本原因，从而确保核函数在任意 `B0 > 1` 下同样严格安全。

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

### 跨范式对照：Triton Puzzle 7 vs GPU Puzzle 13（Axis Sum）

在 CUDA 线程级轨道中，与本题语义最接近的是 [GPU Puzzle 13：Axis Sum](../gpu-p13-axis-sum/)（沿批次矩阵最后一维求和）。将两者并排对照，可以清楚看到两种编程范式处理长规约轴时的根本差异：

| 对比维度 | Triton Puzzle 7（Long Sum · 块级 SPMD） | GPU Puzzle 13（Axis Sum · 线程级 SIMT） |
| :--- | :--- | :--- |
| **超长规约轴 $T > B_1$ 的处理** | 单 Program 内用 `for i in range(0, T, B1)` 顺序分块，单遍内核直接输出最终形状 `(N0,)` | 沿 `blockIdx.x` 切分多块，每块仅输出一段局部和 `(BATCH, cdiv(SIZE, TPB))`，长轴需二阶段规约 |
| **批次维度并行映射** | `pid_0 = tl.program_id(0)`，单 Program 可同时处理 `B0` 个批次（`B0` 可为 1 或更大 $2$ 的幂） | `batch = cuda.blockIdx.y`，每个 Thread Block 固定处理 1 个批次 |
| **片上规约实现方式** | 一行 `tl.sum(x, axis=1)`，由编译器自动降级为 Warp `shfl.sync.bfly` 蝴蝶交换 + 跨 Warp SMEM 树形归约 | 手动声明 `cuda.shared.array(TPB, float32)`，手写 $\log_2(\text{TPB})$ 轮步长翻倍树形循环 |
| **块内同步原语** | 零手写同步，编译器按 SSA 数据流在必要处自动插入 `bar.sync` | 每轮树形规约前后必须手动调用 `cuda.syncthreads()`，漏写即产生读写竞态 |
| **尾部越界零填充** | `tl.load(x_ptr + off, mask=mask, other=0.0)` 声明式掩码 | 显式分支 `if i < size: cache[local_i] = a[batch, i] else: cache[local_i] = 0.0` |
| **后续高阶算子演进** | 直接作为 [Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/) 与 [Triton Puzzle 9：Simple FlashAttention](../triton-p09-flashattn/) 的流式循环骨架 | 为理解 GPU 底层共享内存归约树与 Bank 冲突提供硬件心智模型 |

## 参考题解与逐行剖析

在展开参考实现前，建议先按以下四步自行构思完整代码：（1）计算 `off_0` 与 `mask_0`；（2）在循环外分配 FP32 累加器；（3）以步长 `B1` 循环遍历 `[0, T)`，构造二维偏移 `off_0[:, None] * T + off_1[None, :]` 与联合掩码并带 `other=0.0` 加载；（4）循环结束后沿 `off_0` 写回 `z_ptr`。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 方案一：标准循环内归约解（直接对应分块求和递推）

```python
@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    # 1. 沿批次维（第 0 轴）分配当前 Program 负责的 B0 行偏移与边界掩码
    pid_0 = tl.program_id(0)
    off_0 = pid_0 * B0 + tl.arange(0, B0)        # 形状: (B0,)
    mask_0 = off_0 < N0                          # 形状: (B0,)

    # 2. 在片上寄存器中初始化 FP32 累加器（必须放在循环外）
    acc = tl.zeros((B0,), dtype=tl.float32)      # 形状: (B0,)

    # 3. 沿规约轴 T 以固定块宽 B1 顺序滑窗遍历
    for i in range(0, T, B1):
        off_1 = i + tl.arange(0, B1)             # 形状: (B1,)
        mask_1 = off_1 < T                       # 形状: (B1,)

        # 构造 (B0, B1) 二维行主序偏移矩阵（行步长必须是 T，而非 N1）
        off = off_0[:, None] * T + off_1[None, :]
        mask = mask_0[:, None] & mask_1[None, :]

        # 越界槽位强制填 0.0（加法单位元），避免垃圾值污染求和
        x = tl.load(x_ptr + off, mask=mask, other=0.0)

        # 沿第 1 轴（列维 B1）规约为形状 (B0,) 的局部和并累加
        acc += tl.sum(x, axis=1)

    # 4. 循环全部结束后一次性写回全局显存
    tl.store(z_ptr + off_0, acc, mask=mask_0)
```

### 方案二：进阶延迟归约解（消除循环内重复 Warp Shuffle）

利用前文推导的二重求和交换律，可以先将二维累加器 `acc` 维持为 `(B0, B1)` 形状，在循环体内只做零同步的寄存器逐元素向量加法 `acc += x`，退出循环后再统一调用一次 `tl.sum(acc, axis=1)`：

```python
@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    mask_0 = off_0 < N0

    # 2D 向量寄存器累加器：每条通道独立累计隔步元素
    acc = tl.zeros((B0, B1), dtype=tl.float32)

    for i in range(0, T, B1):
        off_1 = i + tl.arange(0, B1)
        mask_1 = off_1 < T
        off = off_0[:, None] * T + off_1[None, :]
        mask = mask_0[:, None] & mask_1[None, :]
        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        acc += x                                 # 纯寄存器并行加法，无跨线程规约开销

    # 整个核函数仅执行 1 次块内规约（替代方案一的 ceil(T / B1) 次）
    z = tl.sum(acc, axis=1)
    tl.store(z_ptr + off_0, z, mask=mask_0)
```

> 工程提示：在现代独立 GPU 上编写生产级 Triton 内核时，还可将 `range(0, T, B1)` 替换为 `tl.range(0, T, B1, num_stages=3)`，显式指示编译器启用异步拷贝软件流水线（Software Pipelining），把下一轮的 `tl.load` 延迟隐藏在当前轮的计算之中。在 `Triton-Puzzles` 的 `triton-viz` 解释器环境中，使用标准 Python `range(0, T, B1)` 兼容性最佳。

### 两种方案的硬件与数值权衡对比

| 评估维度 | 方案一（循环内即时 `tl.sum`） | 方案二（循环内向量累加 + 循环外单次 `tl.sum`） |
| :--- | :--- | :--- |
| **`tl.sum` 规约调用次数** | $K = \lceil T / B_1 \rceil$ 次（本题 7 次） | 恒为 $1$ 次（规约同步次数压缩 $K\times$） |
| **累加器寄存器占用** | $B_0$ 个 FP32（本题仅 1 个，4 B） | $B_0 \times B_1$ 个 FP32（本题 32 个，128 B） |
| **适用分块规模** | 当 $B_0 \times B_1$ 很大（寄存器吃紧）时更省寄存器、利于维持高 Occupancy | 当 $B_0 \times B_1$ 适中（如 $1 \times 32$ 到 $4 \times 1024$）时消除循环内 Shuffle/Barrier 延迟，实测吞吐更高 |
| **超长 $T$ 浮点舍入精度** | 单标量长链顺序累加，误差随 $K$ 线性累积 | 等价于 $B_1$ 路分组求和再汇总，有效减缓长序列大数吃小数误差 |

### 逐行 IR 类型、张量形态与执行剖析（以方案一、`B0=1, B1=32, T=200` 为例）

| 代码语句 | 张量形状 | Triton IR 静态类型 | 硬件 / 解释器底层执行行为 |
| :--- | :--- | :--- | :--- |
| `off_0 = pid_0 * B0 + tl.arange(0, B0)` | `(1,)` | `tensor<1xi32>` | 标量 `pid_0` 与编译期向量 `[0]` 相加，生成当前 Program 负责的行号 `[pid_0]` |
| `acc = tl.zeros((B0,), dtype=tl.float32)` | `(1,)` | `tensor<1xf32>` | 在片上寄存器分配 1 个初始化为 `0.0` 的 FP32 累加槽位，无显存访问 |
| `off_1 = i + tl.arange(0, B1)` | `(32,)` | `tensor<32xi32>` | 生成当前滑窗列索引 `[i, i+1, ..., i+31]` |
| `off = off_0[:, None] * T + off_1[None, :]` | `(1, 32)` | `tensor<1x32xi32>` | `off_0[:, None]`（`(1,1)`）乘行步长 `200` 后与 `off_1[None, :]`（`(1,32)`）广播相加 |
| `mask = mask_0[:, None] & mask_1[None, :]` | `(1, 32)` | `tensor<1x32xi1>` | 生成二维布尔谓词矩阵，精确拦截行越界与列尾部越界 |
| `x = tl.load(x_ptr + off, mask=mask, other=0.0)` | `(1, 32)` | `tensor<1x32xf32>` | 指针广播为 `tensor<1x32x!tt.ptr<f32>>`，发射 128 B 合并全局读；掩码为 `False` 的通道不触碰显存并直接置 `0.0` |
| `acc += tl.sum(x, axis=1)` | `(1,)` | `tensor<1xf32>` | 沿第 1 轴规约 32 个 FP32 为 `(1,)` 局部和（单 Warp 内编译为 5 级 `shfl.sync.bfly` 蝴蝶规约），再加到 `acc` |
| `tl.store(z_ptr + off_0, acc, mask=mask_0)` | 无返回值 | `void` | 循环结束后将最终总和一次性写入 `z[pid_0]`；`triton-viz` 中 `z[pid_0]` 高亮为**橙色** |

### 完整迭代轨迹追踪（以 `pid_0 = 2` 第 2 批次为例）

当 `pid_0 = 2` 时，`off_0 = [2]`，该行在扁平显存中的起始元素偏移为 $2 \times 200 = 400$（对应全局合法区间 `[400, 599]`）。7 轮循环的访存区间与掩码分布如下：

| 迭代轮次 $k$ | 循环起点 $i$ | 列偏移 `off_1` | 线性指针偏移 `x_ptr + off` | 有效读取元素数 | `other=0.0` 零填充槽位数 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0` | `[0 .. 31]` | `[400 .. 431]` | `32` | `0` |
| `1` | `32` | `[32 .. 63]` | `[432 .. 463]` | `32` | `0` |
| `2` | `64` | `[64 .. 95]` | `[464 .. 495]` | `32` | `0` |
| `3` | `96` | `[96 .. 127]` | `[496 .. 527]` | `32` | `0` |
| `4` | `128` | `[128 .. 159]` | `[528 .. 559]` | `32` | `0` |
| `5` | `160` | `[160 .. 191]` | `[560 .. 591]` | `32` | `0` |
| `6`（尾部） | `192` | `[192 .. 223]` | 仅 `[592 .. 599]` 实际访存 | `8` | `24`（`off_1 ∈ [200..223]`） |

7 轮累计读取有效元素 $6 \times 32 + 8 = 200$ 个，精确覆盖 `[400 .. 599]` 且对 `[600 .. 623]`（属于第 3 行开头的数据！）零触碰、零串扰。

</details>

## 常见错误与工程陷阱

`Long Sum` 是整套题库中第一道同时涉及**循环状态管理、二维跨步寻址与归约单位元保护**的核函数，以下 7 类高频缺陷极易在调试时引发静默数值错误或越界报警：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **遗漏 `other=0.0`（尾部脏数据污染）** | `x = tl.load(x_ptr + off, mask=mask)` | 未指定 `other` 时，被掩码屏蔽的 24 个尾部槽位在硬件上包含未初始化寄存器垃圾值（甚至残留 `NaN`），随后被 `tl.sum` 加进总和导致结果随机漂移 | 规约加载必须显式传入对应算子的单位元：求和填 `other=0.0` |
| **行步长误写成 `N1` 或 `B1`（Stride 错误）** | `off = off_0[:, None] * N1 + off_1[None, :]` | `N1 = 32` 仅是测试框架占位参数，真实矩阵每行有 `T = 200` 个元素；乘 `32` 会导致 `pid_0 = 1` 错误读取 `x[0, 32..199]` 与 `x[1, 0..31]`，仅第 0 行碰巧正确、其余行全部错位 | 2D 行主序行步长严格等于内层真实长度 `T`：`off_0[:, None] * T + off_1[None, :]` |
| **循环上界误用 `N1` 或试图 `tl.arange(0, T)`** | `for i in range(0, N1, B1):` 或 `tl.arange(0, T)` | 用 `N1 = 32` 作为上界只循环 1 轮就退出，丢失后 168 个元素；将运行期且非 $2$ 的幂的 `T = 200` 传入 `tl.arange` 会直接触发编译期异常 | 固定使用 `for i in range(0, T, B1):` 与 `i + tl.arange(0, B1)` 组合 |
| **将 `acc` 初始化误放进循环体内部** | 把 `acc = tl.zeros(...)` 写在 `for` 循环第一行 | 每轮迭代都把前面累计的部分和清零，循环结束时 `acc` 里只剩下最后一轮尾部 `[192..199]` 8 个元素的和 | 累加器初始化必须置于 `for` 循环之外，循环内仅执行 `+=` 更新 |
| **`tl.sum` 遗漏 `axis=1` 或写反为 `axis=0`** | `acc += tl.sum(x)` 或 `acc += tl.sum(x, axis=0)` | 省略 `axis` 会把整个 `(B0, B1)` 块拍扁成 0D 标量（在 `B0 > 1` 时把多个批次混加在一起）；写成 `axis=0` 则沿批次维规约并返回形状 `(B1,)`，与 `acc` 形状 `(B0,)` 不匹配报错 | 明确指定 `tl.sum(x, axis=1)`，确保始终沿长度为 `B1` 的列轴规约并保留 `(B0,)` 批次维 |
| **将 `tl.store` 放进循环内或误用 2D 网格无原子加** | 循环体内反复调用 `tl.store`，或在 `grid=(4, 7)` 下并发写 `z_ptr + off_0` | 循环内 `tl.store` 制造 $K\times$ 冗余全局显存写放大；若错误沿 `T` 启动多个并行 Program 又直接 `tl.store` 到同一地址，会引发严重的**写-写数据竞态（Write-Write Race）** | 单 Program 模式下 `tl.store` 必须放在循环结束后执行一次；跨 Program 分段归约必须使用 `tl.atomic_add` 或双阶段归约内核 |
| **套用 CUDA 思维寻找 `syncthreads()`** | 在 `tl.load` 与 `tl.sum` 之间尝试调用 `tl.syncthreads()` | Triton 块级抽象不暴露线程级屏障原语；`tl.sum` 对应的 Warp 蝴蝶交换及跨 Warp Shared Memory 归约屏障均由编译器在降低至 PTX 时自动插入 | 专注块级数据流依赖与循环不变量，无需手写同步原语 |

## 工程自测题

独立思考以下 4 个系统与算法问题，再展开解析核对理解深度：

<details><summary>Q1：如果将本题的规约算子从求和（sum）替换为求乘积（prod）或求最大值（max，即下一题 Softmax 的第一步），tl.load 中的 other 参数分别应该填什么？为什么？</summary>

必须严格填写对应二元结合算子的**数学单位元（Identity Element）**，确保被 `mask = False` 屏蔽的尾部填充槽位在进入块内归约时不改变真实有效元素的计算结果：

- **求积（`prod`）**：填 `other=1.0`（乘法单位元，$a \times 1 = a$）。若沿用 `other=0.0`，只要存在任意 1 个尾部越界槽位，整行乘积会被直接清零。
- **求最大值（`max`）**：填 `other=-float("inf")`（或 `tl.load(..., other=-float("inf"))`，因为 $\max(a, -\infty) = a$）。若误填 `other=0.0`，当某一行全部元素都是负数（例如 `[-3.2, -1.5, -0.8]`）时，真实最大值应为 `-0.8`，但 `0.0` 会错误胜出成为虚假最大值。
- **求最小值（`min`）**：填 `other=float("inf")`，因为 $\min(a, +\infty) = a$。

</details>

<details><summary>Q2：如果把测试启动配置改成 B={"B0": 4, "B1": 32}（使 grid 变为 (1, 1, 1)），或者改为 N0 = 5、B0 = 4（非整除批次），上述参考代码需要修改吗？</summary>

**一行都不需要修改，两种配置均可直接通过。** 原因在于参考实现同时满足三个通用化条件：

1. 批次维偏移与掩码由编译期常量 `B0` 参数化生成：`off_0 = pid_0 * B0 + tl.arange(0, B0)`，`mask_0 = off_0 < N0`。
2. 循环内使用二维联合掩码 `mask = mask_0[:, None] & mask_1[None, :]`：当 `N0 = 5, B0 = 4` 且 `pid_0 = 1` 时，`off_0 = [4, 5, 6, 7]`，第 `5, 6, 7` 整行均被 `mask_0` 屏蔽为 `False` 且读入 `0.0`，不会越界访问非法显存。
3. 最终写回携带行掩码 `tl.store(z_ptr + off_0, acc, mask=mask_0)`，只把有效的 `z[4]` 写回，安全跳过 `5, 6, 7` 三个越界写槽位。

</details>

<details><summary>Q3：在真实数据中心 GPU（例如拥有 108 个 SM 的 A100）上，当批次数很小而规约轴极长（如 N0 = 4, T = 10^6）时，本题的单轴网格 grid = (4, 1, 1) 会暴露什么性能瓶颈？工业界如何解决？</summary>

**瓶颈是严重的 SM 算力与 HBM 带宽欠饱和（Wave Underutilization）**。`grid = (4, 1, 1)` 在整个 GPU 上只启动了 4 个 Thread Block，108 个 SM 中有 104 个处于完全空闲状态，仅靠 4 个 SM 远不足以打满 HBM 显存控制器的并发请求队列，实测带宽可能不足硬件峰值的 10%。

工业界（如 PyTorch Inductor 与 Triton 生产算子库）的标准解法是 **Split-K / 两阶段规约（Two-Stage Reduction）**：

1. **阶段一（并行分段）**：将长度 $T$ 切分为 $S$ 段（如选 $S = 64$，使总块数 $N_0 \times S = 256 \ge 2 \times \text{SM 数}$），启动二维网格 `(cdiv(N0, B0), S)`。每个 Program 仅循环处理长度为 $\lceil T / S \rceil$ 的子区间，将分段局部和写入临时缓冲区 `partial[N0, S]`（或直接对 `z_ptr` 执行 `tl.atomic_add`，视精度确定性要求而定）。
2. **阶段二（汇聚收尾）**：启动一次极轻量的归约内核对形状为 `(N0, S)` 的 `partial` 做最终求和。虽然增加了极小的 $8 N_0 S$ 字节临时读写开销，却换来了全卡 SM 并发与接近峰值的 HBM 读吞吐量。

</details>

<details><summary>Q4：既然方案二（循环内 acc += x + 循环外单次 tl.sum）减少了规约同步次数，为什么不是所有尺寸下都无脑选方案二？设 B0 = 16, B1 = 2048，算一下累加器会占用多少片上资源？</summary>

计算方案二中 2D 累加器 `acc = tl.zeros((B0, B1), dtype=tl.float32)` 的字节占用：

$$16 \times 2048 \times 4\;\text{B} = 131{,}072\;\text{B} = 128\;\text{KiB}$$

而在 NVIDIA Ampere / Hopper 架构中，**整个 SM 的寄存器文件总容量为 256 KiB**（65,536 个 32 位寄存器），且单个 Thread Block 最多只能使用全部寄存器文件的一部分（通常单线程上限 255 寄存器）。仅累加器 `acc` 一项就吃掉 128 KiB（加上加载缓冲 `x` 与地址偏移张量将瞬间超过 256 KiB 上限），直接迫使编译器将大量变量**溢出（Spill）到高延迟的片外 Local Memory**，性能反而断崖式暴跌。

相比之下，方案一的 1D 累加器 `acc` 仅占 $16 \times 4\text{ B} = 64\text{ B}$，几乎零寄存器压力。因此在真实性能调优中，需根据 `B0 * B1` 规模在“减少循环内规约开销”与“控制寄存器压力、维持高 Occupancy”之间权衡，并通过 `@triton.autotune` 实测选型。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 7 完成了从“无循环映射”到“**片上寄存器流式循环规约**”的关键跨越：沿批次维 `pid_0` 并行，沿超长维度 `T` 以步长 `B1` 顺序分块，借助二维广播指针 `off_0[:, None] * T + off_1[None, :]`、联合掩码加 `other=0.0` 单位元保护以及 `tl.sum(..., axis=1)`，在不引入原子锁的前提下以 $O(B_0 B_1)$ 恒定片上存储归约任意长序列。

- **回顾上一题**：[Triton Puzzle 6：Fused Outer Mul Backward](../triton-p06-fused-bwd/) —— 二维网格上的前向符号门控与融合反向梯度核；
- **继续下一题**：[Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/) —— 在本题循环分块框架上叠加数值稳定减最大值、`tl.exp2` 换底以及 2-Pass Online Softmax 递推重缩放；
- **高阶流式延伸**：[Triton Puzzle 9：Simple FlashAttention](../triton-p09-flashattn/) —— 将循环分块规约推广至单循环融合注意力，消除 $O(T^2)$ 中间注意力矩阵显存物化；
- **双轨对照学习**：[GPU Puzzle 13：Axis Sum](../gpu-p13-axis-sum/) —— 对比同一批处理轴规约在 CUDA 线程级共享内存树形规约中的底层实现。

</div>
