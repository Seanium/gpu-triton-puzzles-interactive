---
title: "Triton Puzzles 7–8：Long Sum 与 Long Softmax"
---

在前六道 Triton 题中，每个 Program（对应 GPU 上的一个 Thread Block）只执行**单次** `tl.load` 与 `tl.store`，将一块固定大小的数据映射到输出张量。然而在实际深度学习算子中，规约轴（Reduction Axis，如序列长度 $T$、词表大小 $V$ 或特征维度 $D$）往往远大于单次可加载到片上 SRAM / 寄存器中的块大小 `B1`。

本章的 **Puzzle 7（Long Sum）** 与 **Puzzle 8（Long Softmax）** 引入了 Triton 编程中最核心的结构范式：**在单个 Program 内部通过分块循环（Chunked Loop）沿长轴流式规约**，并在此基础上完整推导出支撑现代 FlashAttention 的核心数学工具——**Online Softmax 在线重缩放算法**。

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">从单块映射到流式规约</div>

用 `pid_0` 切分批次轴 `N0`，在 Program 内部通过 `for t in tl.range(0, T, B1):` 沿长轴 `T` 分片扫描并累积片上状态，规避跨 Block 全局同步。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">掩码填充值的代数语义</div>

规约算子的 `other=` 绝非随手填 `0.0`：求和必须填加法单位元 `0.0`，而 Softmax 必须填 $-\infty$，同时满足 $\max$ 单位元与 $\exp(-\infty)=0$。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">Online Softmax 2-Pass 压缩</div>

借助动态最大值重缩放恒等式 $l_{\text{new}} = l_{\text{old}} e^{m_{\text{old}} - m_{\text{new}}} + \sum e^{x - m_{\text{new}}}$，将安全 Softmax 从 3 遍 HBM 读取压缩为 2 遍。
</div>
</div>

---

## Puzzle 7：Long Sum（超长行规约求和）

### 原题规格与约束

本关要求对一个二维批次矩阵 $x \in \mathbb{R}^{N_0 \times T}$ 沿列方向（即长度为 $T$ 的序列轴）求和，输出长度为 $N_0$ 的一维向量 $z$：

$$z_i = \sum_{j=0}^{T-1} x_{i, j} \qquad \text{for } i = 0, \dots, N_0 - 1$$

原题的 PyTorch 参考规范（`sum_spec`）、Kernel 签名与测试启动参数如下：

```python
def sum_spec(x: Float32[Tensor, "4 200"]) -> Float32[Tensor, "4"]:
    return x.sum(1)

@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    # TODO: add implementation
    return

test(sum_kernel, sum_spec, B={"B0": 1, "B1": 32}, nelem={"N0": 4, "N1": 32, "T": 200})
```

结合测试框架 `test()` 的启动逻辑，本关的关键硬件网格与约束参数如下表所示：

| 参数 / 维度 | 数值 / 表达式 | 含义与硬件映射 |
| :--- | :--- | :--- |
| 输入 `x` 形状与步长 | `(4, 200)`，行主序连续 | 行步长 $\text{stride}_0 = T = 200$，列步长 $\text{stride}_1 = 1$ |
| 输出 `z` 形状 | `(4,)` | 每行规约为 1 个 FP32 标量 |
| 分块参数 `B` | `B0 = 1`, `B1 = 32` | 每个 Program 负责 `B0` 行；每次迭代沿 `T` 加载 `B1` 列 |
| 网格 `grid` | `(cdiv(4, 1), cdiv(32, 32), 1) = (4, 1, 1)` | 仅沿 `axis=0` 启动 4 个并行 Program（`pid_0` $\in \{0, 1, 2, 3\}$） |
| 占位参数 `N1 = 32` | `cdiv(N1, B1) = 1` | 仅供 `test()` 保持 `grid[1]=1` 且不覆盖 `B1`，Kernel 内部实际沿 `T=200` 循环 |
| 迭代次数 | $\lceil T / B_1 \rceil = \lceil 200 / 32 \rceil = 7$ | 前 6 块满载 32 元素，第 7 块 `[192, 224)` 仅前 8 个有效 |

### 原版可视化图解

![Triton Puzzle 7 原版图解：每个 Program 负责矩阵 x 中的 B0 行（同一编号 1/2/3 的蓝色块），沿行内用虚线分块 B1 依次循环读取并规约为右侧绿色向量 z 中的对应元素](/assets/images/triton/triton_puzzle_7_long_sum_c32_0.png)

观察上图中的边框语义：
- **实线蓝色块（左列 1、2、3）**代表不同的并行 Program（由 `tl.program_id(0)` 区分），它们被 GPU 调度器分发到不同 SM 上并发执行。
- **同行内的虚线蓝色块**全部标注相同的编号（1、1、1 等），表示它们由**同一个 Program** 在 `for` 循环的不同迭代中依次加载到片上寄存器中累加，无需任何跨 Block 通信或原子操作（`tl.atomic_add`）。
- **右侧绿色列向量**表示循环结束后，每个 Program 将最终规约得到的 `B0` 个标量一次性写回全局显存 `z_ptr`。

### 索引、内存与分块累加推导

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · 2D 指针网格、双维掩码与分块迭代</div>

设当前 Program 编号为 `pid_0 = tl.program_id(0)`。虽然测试中 `B0 = 1`，但良好的 Triton 习惯是按任意 2 的幂次 `B0` 编写通用二维索引：

1. **行坐标与行掩码**（循环外计算一次即可）：

$$\text{off}_0 = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1] \in \mathbb{Z}^{B_0}, \qquad \text{mask}_0 = (\text{off}_0 < N_0)$$

2. **第 $k$ 次循环迭代（$t = k \cdot B_1 \in \{0, 32, 64, 96, 128, 160, 192\}$）的列坐标与列掩码**：

$$\text{off}_1(t) = t + [0, 1, \dots, B_1 - 1] \in \mathbb{Z}^{B_1}, \qquad \text{mask}_1(t) = (\text{off}_1(t) < T)$$

3. **二维行主序线性偏移与联合掩码**（广播构造 `(B0, B1)` 网格）：

$$\text{off}(t) = \text{off}_0[:, \text{None}] \cdot T + \text{off}_1(t)[\text{None}, :] \in \mathbb{Z}^{B_0 \times B_1}$$

$$\text{mask}(t) = \text{mask}_0[:, \text{None}] \land \text{mask}_1(t)[\text{None}, :] \in \{\text{False}, \text{True}\}^{B_0 \times B_1}$$

4. **分块加载与累加不变式**：
   对最后一个分块 $t = 192$，`off_1` 覆盖 $[192, 223]$，其中 $[200, 223]$ 越界（共 24 个槽位）。调用 `tl.load(x_ptr + off, mask=mask, other=0.0)` 后，越界位置被确定性地置为加法单位元 $0.0$，从而保证：

$$\sum_{t \in \{0, B_1, \dots\}} \sum_{c=0}^{B_1-1} \tilde{x}_{i, t+c} = \sum_{j=0}^{T-1} x_{i, j} + \underbrace{\sum_{j=T}^{\lceil T/B_1 \rceil B_1 - 1} 0.0}_{=0} = z_i$$

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">硬件直觉 · 为什么要把累加器放在寄存器里，而非多启 Block 用原子加？</div>

如果沿 $T$ 方向额外切分 `grid[1] = cdiv(T, B1)` 个 Program，就必须使用 `tl.atomic_add` 往同一个 `z_ptr[i]` 竞争写入。全局显存原子加会引发严重的 L2 Cache 串行化争用，且浮点加法不满足结合律会导致非确定性舍入误差。而单个 Program 内循环累加将中间状态 `acc` 完全留在 **SM 寄存器文件（Register File）**中，每行只产生**一次**最终 HBM 写回，延迟最低且结果完全确定。
</div>

### 分步提示

{% details 思路提示（先思考再展开） %}
1. **确定并行轴与循环轴**：`pid_0 = tl.program_id(0)` 决定当前 Program 处理哪些行（`off_0`），而长度为 `T` 的列轴由 `for t in tl.range(0, T, B1):` 逐块推进。
2. **注意行步长**：`x` 的形状是 `(N0, T)`，因此二维偏移中行索引乘的步长是 **`T`**，千万不要误乘成签名里的占位参数 `N1`！
3. **初始化累加器**：在循环前初始化 `acc = tl.zeros((B0,), dtype=tl.float32)`（或二维累加器 `tl.zeros((B0, B1), dtype=tl.float32)`）。
4. **正确设置 `other`**：在 `tl.load` 中务必传入 `other=0.0`，防止尾块 `[200, 224)` 读入垃圾值污染求和结果。
5. **规约与写回**：对每个 `(B0, B1)` 分块沿 `axis=1` 做 `tl.sum(..., axis=1)` 降维到 `(B0,)`，循环结束后用 `tl.store(z_ptr + off_0, acc, mask=mask_0)` 写回。
{% enddetails %}

### 完整参考题解与逐行剖析

{% details 完整参考题解与逐行剖析 %}

下面给出两种等价且 100% 通过验证的写法：**方案 A（逐块规约）**结构直观，直接衔接 Puzzle 8 的在线规约模式；**方案 B（先二维寄存器累加、循环后单次规约）**在真实 GPU 上指令开销更低。

**方案 A：逐块 `tl.sum` 规约（直观基线）**

```python
@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)

    # 1. 计算当前 Program 负责的行偏移与行边界掩码，shape: (B0,)
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    mask_0 = off_0 < N0

    # 2. 在寄存器中初始化每行的标量累加器，shape: (B0,)
    acc = tl.zeros((B0,), dtype=tl.float32)

    # 3. 沿序列轴 T 以步长 B1 分块流式扫描
    for t in tl.range(0, T, B1):
        off_1 = t + tl.arange(0, B1)                # shape: (B1,)
        mask_1 = off_1 < T                          # shape: (B1,)

        # 构造 (B0, B1) 的二维内存偏移与联合掩码（行步长为 T）
        off = off_0[:, None] * T + off_1[None, :]   # shape: (B0, B1)
        mask = mask_0[:, None] & mask_1[None, :]    # shape: (B0, B1)

        # 越界槽位必须填充加法单位元 0.0
        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        # 沿列轴 (axis=1) 块内规约得到 (B0,) 并累加到 acc
        acc += tl.sum(x, axis=1)

    # 4. 循环结束后，将最终行和一次性写回 z_ptr，shape: (B0,)
    tl.store(z_ptr + off_0, acc, mask=mask_0)
```

**方案 B：二维寄存器分块累加 + 循环外单次 `tl.sum`（GPU 性能更优）**

```python
@triton.jit
def sum_kernel_opt(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    mask_0 = off_0 < N0

    # 保持 (B0, B1) 二维累加器，循环内部仅执行纯向量 FADD
    acc = tl.zeros((B0, B1), dtype=tl.float32)
    for t in tl.range(0, T, B1):
        off_1 = t + tl.arange(0, B1)
        mask_1 = off_1 < T
        off = off_0[:, None] * T + off_1[None, :]
        mask = mask_0[:, None] & mask_1[None, :]
        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        acc += x

    # 离开循环后仅执行一次跨线程 Warp Shuffle 树规约
    z = tl.sum(acc, axis=1)
    tl.store(z_ptr + off_0, z, mask=mask_0)
```

**逐行剖析要点**：
- `for t in tl.range(0, T, B1):` 是 Triton 3.x 的标准循环原语（支持软件流水线参数 `num_stages`）；若在旧版 Triton 2.x 解释器中运行，等价于 Python 内置的 `range(0, T, B1)`。
- 每次迭代 `t` 的取值依次为 `0, 32, 64, 96, 128, 160, 192`。在末次迭代 `t = 192` 时，`off_1` 为 `[192, ..., 223]`，`mask_1` 仅前 8 项为 `True`，其余 24 项被 `other=0.0` 安全清零。
- 对比方案 A 与方案 B：方案 A 在 7 次循环中触发了 7 次 `tl.sum`（每次底层都会展开为 $\log_2(32) = 5$ 步 Warp Shuffle 指令 `SHFL.DOWN`）；方案 B 将循环内变为纯逐元素 `FADD`，只在循环结束后触发 **1 次**跨通道规约，且对超长序列的分块求和（Blocked Summation）在数值误差上也显著优于顺序累加。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

1. **误用 `N1` 替代 `T` 作为行步长或掩码边界**：原题签名为了兼容通用 `test()` 框架携带了 `N1 = 32`，但 `x` 的真实内存布局是 `(N0, T) = (4, 200)`。若误写成 `off_0[:, None] * N1 + off_1[None, :]` 或 `off_1 < N1`，会直接读取错位行并在 `32` 处截断整个序列。
2. **遗漏 `other=0.0` 导致未定义行为**：在 Triton 中不指定 `other` 时，被 mask 掉的寄存器元素内容是未定义的（在真实 GPU 上会保留旧寄存器中的脏数据），累加后必然破坏结果。
3. **合并访存（Memory Coalescing）分析**：`off_1` 在最内层维度连续递增（步长为 1），因此每个 Warp 的 32 个线程在单次 `tl.load` 中访问连续的 $32 \times 4 = 128\text{ B}$ 地址区间，恰好命中一条完整的 GPU L1/L2 Cache Line，达到 100% 合并访存效率。
4. **硬件瓶颈定性**：本算子的算术强度（Arithmetic Intensity）仅为 $\frac{1\text{ FLOP}}{4\text{ Bytes}} = 0.25\text{ FLOP/Byte}$，属于典型的 **HBM 带宽受限（Memory-Bound）**算子；实际工程中通常会增大 `B1`（如 `1024` 或 `2048`）以提升指令级并行（ILP）与内存延迟隐藏能力。

---

## Puzzle 8：Long Softmax（超长序列在线 Softmax）

### 原题规格与约束

本关要求对二维 Logits 矩阵 $x \in \mathbb{R}^{N_0 \times T}$ 逐行计算数值稳定的 Softmax，输出与输入同形状的概率矩阵 $z \in \mathbb{R}^{N_0 \times T}$：

$$z_{i, j} = \text{softmax}(x_{i, 0}, \dots, x_{i, T-1})_j = \frac{\exp(x_{i, j} - m_i)}{\sum_{k=0}^{T-1} \exp(x_{i, k} - m_i)}, \qquad m_i = \max_{0 \le k < T} x_{i, k}$$

原题给出的 PyTorch 参考规范（`softmax_spec`）、Kernel 签名、内置常量 `log2_e` 及测试调用如下：

```python
def softmax_spec(x: Float32[Tensor, "4 200"]) -> Float32[Tensor, "4 200"]:
    x_max = x.max(1, keepdim=True)[0]
    x = x - x_max
    x_exp = x.exp()
    return x_exp / x_exp.sum(1, keepdim=True)

@triton.jit
def softmax_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    log2_e = 1.44269504
    # TODO: add implementation
    return

test(softmax_kernel, softmax_spec, B={"B0": 1, "B1": 32},
     nelem={"N0": 4, "N1": 32, "T": 200})
```

| 参数 / 约束 | 规格说明 |
| :--- | :--- |
| 输入 `x` 与输出 `z` 形状 | 均为 `(4, 200)`（注意：与 P7 不同，`z` 不再降维，而是完整写回 2D 矩阵） |
| 启动配置 | `B0 = 1`, `B1 = 32`, `N0 = 4`, `N1 = 32`, `T = 200`，`grid = (4, 1, 1)` |
| 硬件指令建议 | 推荐使用 `tl.exp2` 配合恒等式 $\exp(u) = 2^{\log_2(e) \cdot u}$，其中 `log2_e = 1.44269504` |
| 算法进阶要求 | 常规 Safe Softmax 需要 **3 次循环**；使用 Online Softmax 重缩放技巧可优化为 **2 次循环** |

### 原版可视化图解

![Triton Puzzle 8 原版图解：每个 Program（编号 1/2/3）沿长度 T 以步长 B1 分块循环读取输入 x（左），并在归一化遍历后按相同分块结构写回输出矩阵 z（右）](/assets/images/triton/triton_puzzle_8_long_softmax_c35_0.png)

与 Puzzle 7 的图解对比，右侧输出 `z` 从一维细条变成了与 `x` 完全同构的二维虚线分块矩阵：因为整个长度为 $T$ 的行无法一次性驻留在 `B1` 大小的寄存器块中，我们必须在获得全局归一化统计量后，再次按 `B1` 分块遍历并写回每一段 `z`。

### 数值稳定性、掩码语义与 Online Softmax 完整推导

#### 1. 为什么朴素单遍 `exp(x)` 会灾难性溢出？

IEEE 754 浮点数的有限指数范围决定了直接计算 $\exp(x)$ 极易上溢（Overflow）为 $+\infty$：
- **FP32**：最大有限值约为 $3.4028 \times 10^{38}$，其自然对数 $\ln(3.4028 \times 10^{38}) \approx 88.72$。只要任意一个 Logit 满足 $x_{i,j} > 88.72$，`exp(x)` 即刻变为 `+inf`，随后的归一化计算 $\frac{\infty}{\infty}$ 会直接产出 **`NaN`**，污染整行梯度与推理输出。
- **FP16**：最大有限值仅为 $65504$，$\ln(65504) \approx 11.09$——在注意力打分 $Q K^\top$ 或大词表分类头中，Logit 超过 $11.1$ 几乎是常态。

利用 Softmax 的**平移不变性**，对整行同时减去最大值 $m = \max_k x_k$：

$$\text{softmax}(x)_j = \frac{e^{x_j - m}}{\sum_{k=0}^{T-1} e^{x_k - m}}$$

此时所有指数满足 $x_j - m \le 0$，因此 $e^{x_j - m} \in (0, 1]$，**上溢在数学上被彻底消除**；同时至少存在一个最大值位置满足 $e^{m - m} = e^0 = 1$，保证分母 $\sum_k e^{x_k - m} \ge 1$，**下溢导致的除零异常也被彻底消除**。

#### 2. 为什么 `tl.load` 的 `other=` 必须是 `-float("inf")` 而不是 `0.0`？

这是从 Puzzle 7 过渡到 Puzzle 8 时最隐蔽、最致命的错误。以末块 `t = 192`（有效索引 `192..199`，越界槽位 `200..223` 共 24 个）为例对比两种填充值：

| 填充值 `other=` | 对 `tl.max(x, axis=1)` 的影响 | 对指数和 $\sum e^{x - m}$ 的影响 | 结果正确性 |
| :--- | :--- | :--- | :--- |
| **`other=0.0`（错误！）** | 若整行或当前块所有有效值均为负数（例如 `[-0.4, -0.1]`），最大值会被错误拉高为 `0.0` | **必然出错**：即使有效值全为正（设 $m=0.4$），24 个越界槽位会计算 $e^{0.0 - 0.4} \approx 0.6703$，向分母凭空注入 $24 \times 0.6703 \approx 16.09$ 的虚假质量！ | **完全错误** |
| **`other=-float("inf")`（正确）** | $-\infty$ 是 $\max$ 运算的单位元：$\max(a, -\infty) = a$ | 对任意有限 $m$，$(-\infty) - m = -\infty$，而 $\exp(-\infty) = 2^{-\infty} = 0.0$，恰好是加法单位元！ | **严格精确** |

#### 3. 为什么 GPU 上优先使用 `tl.exp2` 而非 `tl.exp`？

NVIDIA GPU 的特殊函数单元（SFU，Special Function Unit）在硬件电路层面原生实现的是以 2 为底的指数指令 `EX2`（PTX 中的 `ex2.approx.f32`），而非以 $e$ 为底的指数运算。利用换底公式：

$$\exp(u) = e^u = \left(2^{\log_2 e}\right)^u = 2^{\log_2(e) \cdot u}, \qquad \log_2(e) \approx 1.44269504$$

在 Triton 中显式调用 `tl.exp2(u * log2_e)` 可直接编译为单条乘加指令 + 单条硬件 `MUFU.EX2` 指令，避免额外的软件多项式逼近开销。注意常量 `1.44269504` 的截断误差约为 $8.9 \times 10^{-10}$，远低于 FP32 的机器精度 $\varepsilon_{\text{fp32}} \approx 1.19 \times 10^{-7}$。

#### 4. 从 3-Pass Safe Softmax 到 2-Pass Online Softmax 的数学推导

由于 $T = 200 > B_1 = 32$，最直接的 Safe Softmax 需要对显存中的 $x$ 执行 **3 遍循环（3-Pass）**：
- **Pass 1**：遍历所有块求全局行最大值 $m = \max_j x_{i, j}$；
- **Pass 2**：再次遍历所有块求指数和 $l = \sum_j e^{x_{i, j} - m}$；
- **Pass 3**：第三次遍历所有块，计算 $z_{i, j} = e^{x_{i, j} - m} / l$ 并写回 `z_ptr`。

总计每行需要 $3T$ 次 HBM 读取 + $T$ 次 HBM 写入 = **$4T$ 次显存访问**。能否将 Pass 1 和 Pass 2 合并为单遍扫描？答案正是 Milakov & Gimelshein (2018) 提出的 **Online Softmax**！

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · Online Softmax 在线重缩放恒等式（2-Pass 压缩）</div>

设我们在处理完前 $k-1$ 个分块后，已在寄存器中维护了截至目前的局部最大值 $m_{\text{old}} = m^{(k-1)}$ 与以 $m_{\text{old}}$ 为基准的局部指数和：

$$l_{\text{old}} = \sum_{j \in \text{tiles } 0 \dots k-1} e^{x_j - m_{\text{old}}}$$

当第 $k$ 个分块 $x^{(k)}$ 加载入片上后：

1. **更新运行最大值**：先求当前块局部最大值 $m_k = \max_{j \in \text{tile } k} x_j$，再与旧最大值合并：

$$m_{\text{new}} = \max(m_{\text{old}},\, m_k)$$

2. **基准平移重缩放（Rescaling）**：利用指数的乘法分解性质（这也正是原题提示 $\exp(x_j - m) = \exp(x_j - m/2)/\exp(m/2)$ 的一般化形式）：

$$e^{x_j - m_{\text{new}}} = e^{(x_j - m_{\text{old}}) + (m_{\text{old}} - m_{\text{new}})} = e^{x_j - m_{\text{old}}} \cdot e^{m_{\text{old}} - m_{\text{new}}}$$

3. **合并旧分母与新分块指数和**：将重缩放因子 $e^{m_{\text{old}} - m_{\text{new}}}$ 提到求和号外，得到核心递推式：

$$l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + \sum_{j \in \text{tile } k} e^{x_j - m_{\text{new}}}$$

4. **数值安全边界证明**：
   - 由于 $m_{\text{new}} = \max(m_{\text{old}}, m_k) \ge m_{\text{old}}$，必有 $m_{\text{old}} - m_{\text{new}} \le 0$，因此重缩放系数 $\alpha = e^{m_{\text{old}} - m_{\text{new}}} \in [0, 1]$，**永远不会发生上溢**！
   - **首轮迭代边界检验**：初始化 $m_{\text{old}} = -\infty$、$l_{\text{old}} = 0.0$。首轮加载有效块后 $m_{\text{new}}$ 为有限值，于是 $m_{\text{old}} - m_{\text{new}} = -\infty$，$\alpha = 2^{-\infty} = 0.0$，$l_{\text{old}} \cdot \alpha = 0.0 \times 0.0 = 0.0$（不会产生 `0 * inf = NaN`），结果精确退化为首块的指数和 $\sum_{j \in \text{tile } 0} e^{x_j - m_{\text{new}}}$。

5. **结合 `exp2` 的最终更新方程**：

$$\alpha = 2^{\log_2(e) \cdot (m_{\text{old}} - m_{\text{new}})}, \qquad l_{\text{new}} = l_{\text{old}} \cdot \alpha + \sum_{j \in \text{tile } k} 2^{\log_2(e) \cdot (x_j - m_{\text{new}})}$$

</div>

通过上述 Online 递推，我们只需 **Pass 1** 即可同时拿到精确的最终全局最大值 $m$ 与归一化分母 $l$，随后 **Pass 2** 再次加载各分块计算 $z_{i,j} = 2^{\log_2(e) \cdot (x_{i,j} - m)} / l$ 并写回显存。每行 HBM 访问从 $4T$ 降至 **$3T$**（读取量直接减少 33%）。

下面的交互式模拟器直观对比了**朴素 Softmax 溢出**、**3-Pass Safe Softmax** 与 **2-Pass Online Softmax 逐块重缩放**的每一步数值演化过程，建议动手调节输入尺度与分块大小，观察 $m_{\text{old}} \to m_{\text{new}}$ 变化时 $l$ 如何被系数 $e^{m_{\text{old}} - m_{\text{new}}}$ 精确修正：

<div class="interactive-widget" data-widget="pz-online-softmax"></div>

### 分步提示

{% details 思路提示（先思考再展开） %}
1. **先写通 3-Pass，再升级为 2-Pass**：如果你是第一次接触 Online Softmax，可以先用 3 个并列的 `for t in tl.range(0, T, B1):` 循环（求 max $\to$ 求 exp sum $\to$ 归一化 store）跑通正确性，再把前两个循环合二为一。
2. **状态初始化**：用 `m = tl.full((B0,), -float("inf"), dtype=tl.float32)` 初始化行最大值，用 `l = tl.zeros((B0,), dtype=tl.float32)` 初始化分母累加器。
3. **区分 `tl.max` 与 `tl.maximum`**：对单个 `(B0, B1)` 张量沿轴归约用 `tl.max(x, axis=1)`；对两个 `(B0,)` 张量逐元素取较大值必须用 **`tl.maximum(m, tile_max)`**！
4. **广播维度对齐**：`x` 的形状是 `(B0, B1)`，而 `m`、`m_new`、`l` 的形状是 `(B0,)`，做减法与除法时必须写 `x - m_new[:, None]` 和 `/ l[:, None]`。
5. **警惕重缩放符号**：一定是 `m - m_new`（非正数），而不是 `m_new - m`！
{% enddetails %}

### 完整参考题解与逐行剖析

{% details 完整参考题解与逐行剖析 %}

**推荐解法：2-Pass Online Softmax（融合最大值与指数和归约）**

```python
@triton.jit
def softmax_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    log2_e = 1.44269504

    # 1. 计算当前 Program 负责的行偏移与行掩码，shape: (B0,)
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    mask_0 = off_0 < N0

    # 2. 初始化在线规约状态：全局运行最大值 m 与运行分母 l，shape: (B0,)
    m = tl.full((B0,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((B0,), dtype=tl.float32)

    # 3. Pass 1：单遍流式扫描，同步求出最终的全局行最大值 m 与指数和 l
    for t in tl.range(0, T, B1):
        off_1 = t + tl.arange(0, B1)                # shape: (B1,)
        mask_1 = off_1 < T                          # shape: (B1,)
        off = off_0[:, None] * T + off_1[None, :]   # shape: (B0, B1)
        mask = mask_0[:, None] & mask_1[None, :]    # shape: (B0, B1)

        # 越界元素填 -inf：保证不污染 tile_max 且 exp2(-inf) == 0.0
        x = tl.load(x_ptr + off, mask=mask, other=-float("inf"))

        # 计算当前分块最大值并与历史最大值合并
        tile_max = tl.max(x, axis=1)                # shape: (B0,)
        m_new = tl.maximum(m, tile_max)             # shape: (B0,)

        # 在线重缩放旧分母：m - m_new <= 0，保证 rescale 落在 [0, 1] 绝不溢出
        rescale = tl.exp2((m - m_new) * log2_e)     # shape: (B0,)
        # 以新最大值 m_new 为基准计算当前块的指数并沿列求和
        p = tl.exp2((x - m_new[:, None]) * log2_e)  # shape: (B0, B1)
        l = l * rescale + tl.sum(p, axis=1)         # shape: (B0,)
        m = m_new

    # 4. Pass 2：使用最终精确的 m 与 l 对各分块归一化并写回 z_ptr
    for t in tl.range(0, T, B1):
        off_1 = t + tl.arange(0, B1)                # shape: (B1,)
        mask_1 = off_1 < T                          # shape: (B1,)
        off = off_0[:, None] * T + off_1[None, :]   # shape: (B0, B1)
        mask = mask_0[:, None] & mask_1[None, :]    # shape: (B0, B1)

        x = tl.load(x_ptr + off, mask=mask, other=-float("inf"))
        z = tl.exp2((x - m[:, None]) * log2_e) / l[:, None]  # shape: (B0, B1)
        tl.store(z_ptr + off, z, mask=mask)
```

**对照参考：3-Pass Safe Softmax（便于与 2-Pass 对比 HBM 读取次数）**

```python
@triton.jit
def softmax_3pass_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    log2_e = 1.44269504
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    mask_0 = off_0 < N0

    # Pass 1: 仅求行最大值 m
    m = tl.full((B0,), -float("inf"), dtype=tl.float32)
    for t in tl.range(0, T, B1):
        off_1 = t + tl.arange(0, B1)
        off = off_0[:, None] * T + off_1[None, :]
        mask = mask_0[:, None] & (off_1 < T)[None, :]
        x = tl.load(x_ptr + off, mask=mask, other=-float("inf"))
        m = tl.maximum(m, tl.max(x, axis=1))

    # Pass 2: 仅求指数和 l
    l = tl.zeros((B0,), dtype=tl.float32)
    for t in tl.range(0, T, B1):
        off_1 = t + tl.arange(0, B1)
        off = off_0[:, None] * T + off_1[None, :]
        mask = mask_0[:, None] & (off_1 < T)[None, :]
        x = tl.load(x_ptr + off, mask=mask, other=-float("inf"))
        l += tl.sum(tl.exp2((x - m[:, None]) * log2_e), axis=1)

    # Pass 3: 归一化写回
    for t in tl.range(0, T, B1):
        off_1 = t + tl.arange(0, B1)
        off = off_0[:, None] * T + off_1[None, :]
        mask = mask_0[:, None] & (off_1 < T)[None, :]
        x = tl.load(x_ptr + off, mask=mask, other=-float("inf"))
        z = tl.exp2((x - m[:, None]) * log2_e) / l[:, None]
        tl.store(z_ptr + off, z, mask=mask)
```

**逐行剖析与正确性检验**：
- 在 2-Pass 版本中，当 `t = 0`（首个分块）执行时：
  - 若 `off_0 < N0`（有效行），`tile_max` 为有限浮点数，因此 `m_new = tile_max`；`m - m_new = -inf`；`rescale = tl.exp2(-inf) = 0.0`；`l = 0.0 * 0.0 + sum(p)` 严格等于首块局部指数和。
  - 若 `B0 > 1` 且存在 `off_0 >= N0` 的填充行，该行所有加载值均为 `-inf`，虽会在该无效行内部产生 `(-inf) - (-inf) = NaN`，但 Pass 2 的 `tl.store(..., mask=mask)` 中对应行掩码恒为 `False`，绝不会写入或污染显存。
- 末块 `t = 192` 的 24 个越界列在 Pass 1 中被加载为 `-inf`，计算 `p = tl.exp2((-inf - m_new) * log2_e) = 0.0`，对 `l` 零贡献；在 Pass 2 中同样被 `mask` 阻挡，不触发越界写入。
- 最终输出精度方面，由于 `exp2((x - m) * log2_e)` 与 `exp(x - m)` 的相对误差在 $10^{-7}$ 量级，远小于测试框架的 `rtol=1e-3, atol=1e-3` 容差。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

| 对比维度 | 朴素 1-Pass Softmax | 3-Pass Safe Softmax | 2-Pass Online Softmax |
| :--- | :--- | :--- | :--- |
| 数值稳定性 | 极易上溢（FP32 $x>88.7$，FP16 $x>11.1$ 即 `NaN`） | 完全稳定 | 完全稳定 |
| 每行 HBM 访存量 | $2T$（1 读 1 写，但不可用） | $4T$（3 读 1 写） | **$3T$（2 读 1 写，读取降 33%）** |
| 片上状态开销 | $O(B_0)$ | $O(B_0)$ | $O(B_0)$（仅多维护 1 个 `rescale` 寄存器） |
| 额外计算代价 | 无 | 无 | 每块多 1 次 `exp2` 与 1 次 `FMUL`（完全被 HBM 延迟掩盖） |

1. **常见编码踩坑清单**：
   - **`other=0.0` 幽灵质量 Bug**：把 Puzzle 7 的 `other=0.0` 复制到 Puzzle 8，会导致所有越界槽位贡献 $e^{-m} > 0$，分母严重偏大，整行概率之和远小于 1。
   - **混淆 `tl.max` 与 `tl.maximum`**：`tl.max(tensor, axis=1)` 是沿轴规约算子；比较两个同形状张量必须调用 `tl.maximum(a, b)`。
   - **重缩放指数写反符号**：将 `m - m_new` 误写成 `m_new - m` 会使指数非负，不仅数学错误，还会在 `m = -inf` 的首轮产生 `exp2(+inf) = +inf` 与 `0 * inf = NaN`。
   - **忘记 Pass 2 的 `tl.store` 掩码**：即使输入 `tl.load` 加了掩码，输出 `tl.store(z_ptr + off, z, mask=mask)` 若漏掉 `mask`，末块会直接越界覆盖下一行甚至非法显存地址。
2. **为什么 Puzzle 8 无法继续压缩到 1-Pass？以及它如何通向 Puzzle 9（FlashAttention）？**
   - 在独立的 Softmax 算子中，必须向 HBM 完整写出 $N_0 \times T$ 的概率矩阵 $z$。在读取完最后一个分块之前，全局的最终 $m$ 与 $l$ 尚未确定，因此已经滑过的早期分块 $x^{(0)}, x^{(1)}, \dots$ 无法提前写出最终概率——除非把整行 $T$ 全部缓存在片上 SRAM/寄存器中（当 $T$ 达到数万甚至十万上下文长度时这在硬件上不可行），否则 **2-Pass 是独立长序列 Softmax 的下界**。
   - 然而在 Transformer 的自注意力计算 $O = \text{softmax}(Q K^\top) V$ 中，我们**并不需要把中间概率矩阵写回 HBM**，只需要最终加权和 $O$！下一章的 **Puzzle 9（Simple FlashAttention）** 将把 Online Softmax 的同一个重缩放因子 $e^{m_{\text{old}} - m_{\text{new}}}$ 直接作用于输出累加器 $O_{\text{old}}$，从而彻底消除 Pass 2，把整套注意力规约压缩进**单遍循环（1-Pass）**！
