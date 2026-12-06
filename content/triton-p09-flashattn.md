---
title: Triton Puzzle 9：Simple FlashAttention（分块融合注意力）
---

本节实现标量版 FlashAttention 融合核函数：给定长度为 $N_0 = T = 200$ 的一维查询向量 $q$、键向量 $k$ 与值向量 $v$，在不将 $N_0 \times T$ 注意力分数矩阵与概率矩阵写回 HBM 的前提下，仅用**单重 `for` 循环**完成在线分块 Softmax 归一化与加权求和。该核函数是现代大模型推理与训练中 FlashAttention-2 算法在头维度 $d = 1$ 下的最小完整原型。

## 题目规格、张量布局与上游勘误

给定单精度浮点向量 $q \in \mathbb{R}^{N_0}$、$k \in \mathbb{R}^{T}$ 与 $v \in \mathbb{R}^{T}$，上游 Notebook（Cell 37）给出的数学描述如下：

$$z_{i} = \sum_{j} \text{softmax}(q_1 k_1, \ldots, q_T k_T)_j v_{j} \quad \text{for } i = 1 \ldots N_0$$

对照参考实现 `flashatt_spec` 中的外积矩阵 `x = q[:, None] * k[None, :]` 可知，第 $i$ 个输出分量由固定的 $q_i$ 与全部键元素 $k_1, \dots, k_T$ 计算注意力分数，严格的数学规范为：

$$z_i = \sum_{j=1}^{T} \text{softmax}\!\left(q_i k_1, \, q_i k_2, \, \ldots, \, q_i k_T\right)_j v_j = \frac{\sum_{j=1}^{T} \exp(q_i k_j - m_i)\, v_j}{\sum_{j=1}^{T} \exp(q_i k_j - m_i)}, \qquad m_i = \max_{1 \le j \le T}(q_i k_j)$$

> 注：在常规多头注意力 $Q, K, V \in \mathbb{R}^{T \times d}$ 中，注意力打分为矩阵乘法 $S = Q K^\top / \sqrt{d}$。本题令头维度 $d = 1$（且省略缩放系数 $1/\sqrt{1} = 1$），矩阵乘 $Q K^\top$ 退化为外积 $S_{i,j} = q_i k_j$，矩阵乘 $P V$ 退化为逐行加权求和 $\sum_j P_{i,j} v_j$，从而将注意力焦点完全集中在**分块在线 Softmax 重缩放**这一核心机制上。

张量形态与评测框架配置如下表：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入张量 `q`** | `Float32[Tensor, "200"]` | 查询向量，$N_0 = 200$，由 `torch.rand(200) - 0.5` 生成，值域 $[-0.5, 0.5)$ |
| **输入张量 `k`** | `Float32[Tensor, "200"]` | 键向量，序列长度 $T = 200$，值域 $[-0.5, 0.5)$ |
| **输入张量 `v`** | `Float32[Tensor, "200"]` | 值向量，序列长度 $T = 200$，值域 $[-0.5, 0.5)$ |
| **输出张量 `z`** | `Float32[Tensor, "200"]` | 预分配的一维全局显存输出缓冲区，与 `q` 同形状 |
| **尺寸参数 `nelem`** | `{"N0": 200, "T": 200}` | `N0` 为 Query 长度，`T` 为 Key/Value 序列长度 |
| **分块参数 `B`** | `{"B0": 64}` | 编译期常量 `B0: tl.constexpr = 64`（$2^6$），同时作为 Query 行分块宽与 Key/Value 列循环步长 |
| **实际启动网格 `grid`** | `(4, 1, 1)` | $\text{cdiv}(N_0, B_0) = \lceil 200 / 64 \rceil = 4$，沿第 0 轴启动 4 个 Program 实例 |
| **每 Program 循环次数** | $M = 4$ 轮 | `range(0, 200, 64)` 依次扫描 $[0, 64)$、$[64, 128)$、$[128, 192)$、$[192, 200)$ |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 同时经 `triton-viz` 追踪器校验全部 `tl.load` / `tl.store` 零越界 |

![Triton Puzzle 9 (Simple FlashAttention) 分块数据流示意图：左侧由上至下依次排列浅蓝色向量 q、浅粉色向量 k 与浅黄色向量 v，右侧为浅绿色输出向量 z；每个向量沿长度方向被切分为若干块宽为 B0=64 的圆角矩形块，首块为实线边框、后续块为虚线边框且均标注数字 1，示意按分块流式扫描输入序列而不物化完整的二维注意力矩阵](/assets/images/triton/triton_puzzle_9_simple_flashattention_c38_0.png)

<div class="intuition-box">
<div class="box-label">上游 Notebook 原题三处笔误勘误（必读）</div>

对照 `Triton-Puzzles.ipynb`（Cell 3、Cell 37、Cell 39）源码，原题题面文本与实际评测代码之间存在三处已知笔误，编写核函数时必须以 `flashatt_spec` 和 `test()` 实际运行时行为为准：

1. **公式下标笔误**：题面将第 $i$ 行写成了 $\text{softmax}(q_1 k_1, \ldots, q_T k_T)_j$，但 `flashatt_spec` 中的 `x = q[:, None] * k[None, :]` 明确是 $q_i k_j$（第 $i$ 个查询与全部 $T$ 个键配对）。
2. **"Uses zero programs" 与实际 `grid = (4, 1, 1)` 的矛盾**：题面称“Uses zero programs”且示意图将全部块标为 `1`，但 `test()` 的网格计算公式 `triton.cdiv(nelem["N0"], meta["B0"])` 对 `N0=200, B0=64` 实际发射 `grid = (4, 1, 1)`。唯有借助 `pid_0 = tl.program_id(0)` 让 4 个 Program 并行切分 `q` 与 `z`，每个 Program 才能如题面提示的那样仅用 **1 重 `for` 循环**扫描 `k, v` 完成计算；若忽略 `pid_0`，不仅被迫写成二重嵌套循环，还会让 4 个 Program 并发覆写同一片 `z` 显存，造成写-写竞态与 4 倍算力浪费。
3. **"`B1 < T`" 与核函数签名不一致**：题面沿用 [Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/) 的措辞提到 `B1 < T`，但 `flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr)` 与 `test(..., B={"B0": 64})` 中**并不存在 `B1` 参数**。因此在核函数内部，编译期常量 `B0 = 64` 复用为两个角色：Query 行块宽 $B_r = B_0$ 与 Key/Value 扫描步长 $B_c = B_0$。

</div>

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 39）中 Puzzle 9 的完整起始代码与评测入口：

```python
def flashatt_spec(q: Float32[Tensor, "200"], k: Float32[Tensor, "200"], v: Float32[Tensor, "200"]) -> Float32[Tensor, "200"]:
    x = q[:, None] * k[None, :]
    x_max = x.max(1, keepdim=True)[0]
    x = x - x_max
    x_exp = x.exp()
    soft =  x_exp  / x_exp.sum(1, keepdim=True)
    return (v[None, :] * soft).sum(1)

@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):
    # TODO: add implementation
    return

test(flashatt_kernel, flashatt_spec, B={"B0": 64},
     nelem={"N0": 200, "T": 200})
```

分析 `flashatt_spec` 与 `test()` 的运行时执行链路：

1. **张量初始化与传参**：`test()` 解析 `flashatt_spec` 的 `jaxtyping` 注解，生成 4 个形状均为 `(200,)` 的 FP32 张量 `q, k, v, z`（初值服从 $U[-0.5, 0.5)$），并将它们的底层首地址指针 `q_ptr, k_ptr, v_ptr, z_ptr` 与标量参数 `N0=200, T=200, B0=64` 传入核函数。
2. **一维分块网格发射**：由于 `nelem` 中未指定 `N1` 与 `N2`，`test()` 按 `grid = (triton.cdiv(200, 64), 1, 1) = (4, 1, 1)` 启动 4 个并行 Program 实例：
   - `pid_0 = 0` 负责 `q[0..63]` → 写回 `z[0..63]`；
   - `pid_0 = 1` 负责 `q[64..127]` → 写回 `z[64..127]`；
   - `pid_0 = 2` 负责 `q[128..191]` → 写回 `z[128..191]`；
   - `pid_0 = 3` 负责 `q[192..199]`（槽位 `200..255` 必须由 `q_mask` 屏蔽）→ 写回 `z[192..199]`。
3. **朴素参考实现的性能症结**：`flashatt_spec` 虽然只有 6 行 PyTorch 代码，但每一步都在全局显存（HBM）中分配并读写完整的 $200 \times 200$ 二维张量（`x`、平移后的 `x`、`x_exp`、`soft`、`v * soft`），产生了 5 次以上的 $O(N_0 T)$ 级 HBM 往返流量。当序列长度扩展至真实 LLM 场景（如 $T = 32768$ 或 $131072$）时，仅存储一个 FP16 注意力矩阵就需要数 GB 至数十 GB 显存，直接触发 OOM 或陷入严重的显存带宽瓶颈。

## 硬件执行模型、Online Softmax 数学推导与 HBM IO 证明

### 单循环融合的硬件数据流

要在单个核函数中彻底消除 $N_0 \times T$ 中间矩阵的 HBM 物化，关键在于**固定片上 Query 块、流式扫描 Key/Value 块**：

1. **片上常驻（Outer Parallelism）**：每个 Program 实例 `pid_0` 在进入循环前，仅从 HBM 加载一次属于自己的 Query 分块 $\mathbf{q} \in \mathbb{R}^{B_0}$，并在寄存器中初始化三个长度为 $B_0$ 的运行统计量：当前行极大值 $\mathbf{m}_i$、当前归一化分母 $\boldsymbol{\ell}_i$ 与当前未归一化输出分子累加器 $\tilde{\mathbf{o}}_i$。
2. **流式滑窗（Inner Single Loop）**：沿序列维 $j \in \{0, B_0, 2B_0, \dots\}$ 以步长 $B_0$ 启动**单重 `for` 循环**。每次迭代仅加载一块长度为 $B_0$ 的 $\mathbf{k}_t, \mathbf{v}_t$，在片上寄存器中即时构造局部二维分数块 $S^{(t)} \in \mathbb{R}^{B_0 \times B_0}$，完成在线重缩放并累加到 $(\mathbf{m}_i, \boldsymbol{\ell}_i, \tilde{\mathbf{o}}_i)$ 后立即丢弃 $S^{(t)}$ 与 $P^{(t)}$，全程零中间矩阵落盘 HBM。
3. **循环外延迟归一化**：所有 $M = \lceil T / B_0 \rceil$ 个 $K/V$ 分块扫描完毕后，执行一次逐元素除法 $\mathbf{z} = \tilde{\mathbf{o}}_i / \boldsymbol{\ell}_i$ 并写回 HBM。

### Online Softmax 融合递推的完整数学推导

在 [Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/) 中，输出是整个概率分布矩阵 $P \in \mathbb{R}^{N_0 \times T}$，因此即便用在线算法合并了最大值的求取与分母的累加，仍需第 2 遍扫描才能写出所有 $P_{i,j}$。而在 FlashAttention 中，**我们根本不需要输出 $P_{i,j}$，只需要它的加权和 $z_i = \sum_j P_{i,j} v_j$**——这使得整个算子可以进一步压缩为**严格单遍（1-Pass / 1-Loop）**。

<div class="formula-card">
<div class="box-label">数学推导：单循环 Online FlashAttention 递推公式与归纳正确性证明</div>

**1. 序列分块与前缀运行统计量定义**

将 Key/Value 下标集合 $\{1, 2, \dots, T\}$ 划分为 $M = \lceil T / B_0 \rceil$ 个互不相交的连续分块 $\mathcal{B}_1, \mathcal{B}_2, \dots, \mathcal{B}_M$，记前 $t$ 个分块的并集为 $\mathcal{U}_t = \bigcup_{r=1}^{t} \mathcal{B}_r$（约定 $\mathcal{U}_0 = \emptyset$）。

固定某一行查询 $i \in \{1, \dots, N_0\}$，记注意力分数为 $s_{i,j} = q_i k_j$。定义处理完前 $t$ 块后的三个运行统计量：

- **前缀行极大值**：
  $$m_i^{(t)} = \max_{j \in \mathcal{U}_t} s_{i,j} \qquad \left(m_i^{(0)} = -\infty\right)$$
- **以 $m_i^{(t)}$ 平移后的前缀分母（配分函数）**：
  $$\ell_i^{(t)} = \sum_{j \in \mathcal{U}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right) \qquad \left(\ell_i^{(0)} = 0\right)$$
- **以 $m_i^{(t)}$ 平移后的未归一化加权分子（FlashAttention-2 形式）**：
  $$\tilde{o}_i^{(t)} = \sum_{j \in \mathcal{U}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right) v_j \qquad \left(\tilde{o}_i^{(0)} = 0\right)$$

**2. 从第 $t - 1$ 块推进到第 $t$ 块的精确代数恒等式**

当载入第 $t$ 个分块 $\mathcal{B}_t$ 时，先在片上计算该块的局部行极大值：

$$m_{i,\text{blk}}^{(t)} = \max_{j \in \mathcal{B}_t} s_{i,j}$$

由极大值的结合律，更新后的前缀极大值为：

$$m_i^{(t)} = \max\!\left(m_i^{(t-1)}, \; m_{i,\text{blk}}^{(t)}\right)$$

将 $\ell_i^{(t)}$ 按 $\mathcal{U}_t = \mathcal{U}_{t-1} \cup \mathcal{B}_t$ 拆分，并在第一项指数中加减旧极大值 $m_i^{(t-1)}$：

$$\begin{aligned}
\ell_i^{(t)} &= \sum_{j \in \mathcal{U}_{t-1}} \exp\!\left(s_{i,j} - m_i^{(t)}\right) + \sum_{j \in \mathcal{B}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right) \\
&= \sum_{j \in \mathcal{U}_{t-1}} \exp\!\left((s_{i,j} - m_i^{(t-1)}) + (m_i^{(t-1)} - m_i^{(t)})\right) + \sum_{j \in \mathcal{B}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right) \\
&= \underbrace{\exp\!\left(m_i^{(t-1)} - m_i^{(t)}\right)}_{\alpha_i^{(t)}} \cdot \underbrace{\sum_{j \in \mathcal{U}_{t-1}} \exp\!\left(s_{i,j} - m_i^{(t-1)}\right)}_{\ell_i^{(t-1)}} + \sum_{j \in \mathcal{B}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right)
\end{aligned}$$

对未归一化输出分子 $\tilde{o}_i^{(t)}$ 执行完全相同的拆解与指数分解：

$$\begin{aligned}
\tilde{o}_i^{(t)} &= \sum_{j \in \mathcal{U}_{t-1}} \exp\!\left(s_{i,j} - m_i^{(t)}\right) v_j + \sum_{j \in \mathcal{B}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right) v_j \\
&= \exp\!\left(m_i^{(t-1)} - m_i^{(t)}\right) \cdot \sum_{j \in \mathcal{U}_{t-1}} \exp\!\left(s_{i,j} - m_i^{(t-1)}\right) v_j + \sum_{j \in \mathcal{B}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right) v_j \\
&= \alpha_i^{(t)} \tilde{o}_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} \exp\!\left(s_{i,j} - m_i^{(t)}\right) v_j
\end{aligned}$$

**3. 终态等价性与永不溢出保证**

- **终态精确性**：当 $t = M$ 时，$\mathcal{U}_M = \{1, \dots, T\}$ 且 $m_i^{(M)} = \max_{1 \le j \le T} s_{i,j} = m_i$。因此在循环结束后仅需执行一次除法：
  $$z_i = \frac{\tilde{o}_i^{(M)}}{\ell_i^{(M)}} = \frac{\sum_{j=1}^{T} \exp(s_{i,j} - m_i) v_j}{\sum_{j=1}^{T} \exp(s_{i,j} - m_i)}$$
  在精确算术下与全局双遍 `flashatt_spec` 恒等，无任何近似误差。
- **永不溢出证明**：由定义恒有 $m_i^{(t)} \ge m_i^{(t-1)}$ 与 $m_i^{(t)} \ge s_{i,j}\;(\forall j \in \mathcal{B}_t)$，因此指数自变量严格非正：
  $$m_i^{(t-1)} - m_i^{(t)} \le 0 \implies \alpha_i^{(t)} \in [0, 1]$$
  $$s_{i,j} - m_i^{(t)} \le 0 \implies \tilde{p}_{i,j}^{(t)} = \exp\!\left(s_{i,j} - m_i^{(t)}\right) \in [0, 1]$$
  所有指数调用的结果均被严格锁定在 $[0, 1]$ 区间内，从根源杜绝上溢（`Inf`）及由此导致的 `Inf / Inf = NaN`。
- **与 FlashAttention-1 逐步归一化形式的等价性**：若记每步已归一化输出为 $o_i^{(t)} = \tilde{o}_i^{(t)} / \ell_i^{(t)}$，将 $\tilde{o}_i^{(t-1)} = \ell_i^{(t-1)} o_i^{(t-1)}$ 代入上式即得 FlashAttention-1 的递推式：
  $$o_i^{(t)} = \frac{\alpha_i^{(t)} \ell_i^{(t-1)} o_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} \tilde{p}_{i,j}^{(t)} v_j}{\ell_i^{(t)}}$$
  FlashAttention-2 改为维护未归一化的 $\tilde{o}_i^{(t)}$、将除法推迟到循环结束统一执行，不仅少做了 $M - 1$ 次高延迟浮点除法与乘法，也减少了逐步舍入误差的累积。

**4. GPU 硬件换底优化：`tl.exp2` 与 SFU 指令映射**

NVIDIA GPU 特殊功能单元（SFU）原生提供以 $2$ 为底的快速指数指令 `ex2.approx.f32`，自然指数需通过换底恒等式转换：

$$\exp(x) = 2^{x \log_2 e}, \qquad \log_2 e \approx 1.44269504$$

由于 $\log_2 e > 0$ 单调保序，还可进一步在进入循环前预先计算 $\hat{q}_i = q_i \cdot \log_2 e$，使片上分数直接处于以 $2$ 为底的尺度 $\hat{s}_{i,j} = \hat{q}_i k_j$，从而在循环体内直接调用 `tl.exp2(m_i - m_new)` 与 `tl.exp2(s - m_new[:, None])`，彻底省去循环内的重复乘法。

</div>

### 交互实验：朴素 `exp` 溢出边界 vs Online Softmax 恒定数值稳态

使用下方交互验证面板，拖动 `输入 Logit 峰值 scale` 滑块，直观观测不同精度下朴素指数计算的崩溃临界点与在线重缩放的数值稳态：

- **实验 1（验证 FP16 溢出阈值）**：将 `scale` 从 `10` 拖至 `12`。FP16 最大有限正数为 $65504$，其自然对数 $\ln(65504) \approx 11.09$；一旦 `scale > 11`，朴素 `exp(s)` 立即溢出为 `Inf → NaN`，在大模型 FP16 推理中直接摧毁整行注意力输出。
- **实验 2（验证 FP32 溢出阈值）**：继续将 `scale` 拖过 `88`（例如 `89` 或 `100`）。FP32 最大有限正数为 $3.4028 \times 10^{38}$，其自然对数 $\ln(3.4028 \times 10^{38}) \approx 88.72$；此时即便在 FP32 精度下朴素 `exp(s)` 也会瞬间崩溃。
- **实验 3（观察 Online 不变量）**：无论将 `scale` 调至 `1` 还是 `120`，观察右侧 `Online exp(x - m_new)` 始终恒定为 `1.000 (永不溢出)`，主分量概率恒精确锁定在 $e^0 / (e^0 + e^{-2}) \approx 0.8808$，印证上文 $\tilde{p}_{i,j}^{(t)} \in [0, 1]$ 的数学边界。

<div data-widget="pz-online-softmax"></div>

### 片上寄存器占用与 HBM IO 复杂度证明

FlashAttention 提速的本质并非减少浮点运算量（FLOPs 甚至因在线重缩放略有增加），而是通过**算子融合与片上分块把显存读写复杂度从二次方压缩至亚二次方**。

<div class="formula-card">
<div class="box-label">数学推导：Puzzle 9 具体字节流量与通用 FlashAttention HBM IO 复杂度证明</div>

**1. 本题参数（$N_0 = T = 200, \; B_0 = 64$）的精确 HBM 流量对比**

- **分块融合核 `flashatt_kernel`**：
  启动网格数为 $G_0 = \lceil N_0 / B_0 \rceil = \lceil 200 / 64 \rceil = 4$。
  - 每个 Program 仅读取 1 次所属的 $q$ 分块（有效合计 $N_0$ 个 FP32）并写回 1 次 $z$ 分块（有效合计 $N_0$ 个 FP32）；
  - 每个 Program 在循环内流式扫描全部 $k$ 和 $v$ 各 1 遍（每 Program $2T$ 个 FP32，$G_0$ 个 Program 共 $2 G_0 T$ 个 FP32）。
  - 总 HBM 元素访问量：
    $$\text{Elem}_{\text{Flash}} = 2 N_0 + 2 \left\lceil \frac{N_0}{B_0} \right\rceil T = 2 \times 200 + 2 \times 4 \times 200 = 2{,}000\text{ floats} = 8.0\text{ KB}$$
- **朴素未融合实现 `flashatt_spec`**：
  单个 $200 \times 200$ 浮点矩阵包含 $40{,}000$ 个 FP32（$160\text{ KB}$）。逐算子执行外积写入 `x`、归约读取 `x`、减最大值读写 `x`、求指数读写 `x_exp`、归一化读写 `soft`、乘加归约读取 `soft`，仅 $200 \times 200$ 中间矩阵的读写就高达 $8 \sim 10$ 趟：
  $$\text{Elem}_{\text{Naive}} \approx 8 N_0 T \sim 10 N_0 T = 320{,}000 \sim 400{,}000\text{ floats} \approx 1.28 \sim 1.60\text{ MB}$$
  即使在 $T = 200$ 的教学小规模上，融合核已将 HBM 流量压低了 **$160\times \sim 200\times$**。

**2. 单个 Program 的片上 SRAM / 寄存器峰值占用**

在 `B0 = 64`、FP32（$4\text{ B}$）下，单个 Program 同时驻留片上的张量总容量为：

- 2D 局部块 `s` 与 `p`（形状 $64 \times 64$）：各自占用 $64 \times 64 \times 4\text{ B} = 16\text{ KB}$（且 `p` 计算完成后 `s` 生命周期结束，编译器可复用寄存器/SRAM）；
- 1D 向量 `q, k, v, m_i, l_i, acc`（长度 $64$）：合计 $6 \times 64 \times 4\text{ B} = 1.5\text{ KB}$。

总工作集约 $18 \sim 34\text{ KB}$，完全落入现代 GPU 单 SM 片上寄存器文件（$256\text{ KB}$）与 Shared Memory（$164 \sim 228\text{ KB}$）之内，绝不发生向 HBM 的寄存器溢出（Register Spilling）。

**3. 推广至生产级多头注意力（$Q, K, V \in \mathbb{R}^{N \times d}$，片上 SRAM 容量 $M$）**

设每个 Program 处理 $B_r$ 行 $Q$ 与 $B_c$ 列 $K, V$。为使 $Q_i \in \mathbb{R}^{B_r \times d}$、$K_j, V_j \in \mathbb{R}^{B_c \times d}$ 与 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$ 均驻留片上，取：

$$B_r = \Theta\!\left(\frac{M}{d}\right), \qquad B_c = \Theta\!\left(\frac{M}{d}\right)$$

外层共有 $T_r = \lceil N / B_r \rceil = \Theta(Nd / M)$ 个 $Q$ 分块；每个 $Q$ 分块读写自身的 $Q_i, O_i$ 共 $\Theta(B_r d)$，并流式读完整个 $K, V$ 共 $\Theta(Nd)$。汇总全部 $T_r$ 个分块的 HBM 访问总量：

$$\text{IO}_{\text{Flash}} = \sum_{i=1}^{T_r} \Theta(B_r d + Nd) = \Theta\!\left(Nd + \frac{N^2 d^2}{M}\right)$$

与标准注意力的 $\text{IO}_{\text{Naive}} = \Theta(Nd + N^2)$ 对比，当 $d^2 \ll M$ 时（例如 H100 单 SM 可用 SRAM $M \approx 228\text{ KB} \approx 1.14 \times 10^5$ 个 FP16 元素，而常见头维度 $d = 128 \implies d^2 = 16{,}384$），HBM 读写量按因子 $M / d^2 \approx 7\times$ 严格下降，彻底消除 $O(N^2)$ 显存占用。

</div>

### 纵向演进对照：Puzzle 8 → Puzzle 9 → 生产级 FlashAttention-2

将本节与前序 [Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/) 及真实大模型中的 FlashAttention-2 横向对照，可以清晰看清算法结构的一脉相承：

| 对比维度 | Triton Puzzle 8（Long Softmax） | Triton Puzzle 9（Simple FlashAttention） | 生产级 FlashAttention-2（Triton / CUDA） |
| :--- | :--- | :--- | :--- |
| **输入形状** | $x: (N_0, T) = (4, 200)$ | $q, k, v: (200,)$（即 $d = 1$） | $Q, K, V: (B, H, N, d)$（常见 $d = 64 / 128$） |
| **并行网格轴** | 1D 沿批维度 `N0` 切分 | 1D 沿 Query 维 `N0` 切分（`grid = (4, 1, 1)`） | 3D 沿 `(cdiv(N, B_r), H, B)` 并行切分 |
| **循环遍数** | 2 遍（第 1 遍求 $m, \ell$，第 2 遍写 $P$） | **1 遍**（单循环同步更新 $m, \ell, \tilde{o}$） | **1 遍**（因果掩码下仅扫下三角分块，减半算力） |
| **打分计算** | 直接读取预存 logits $x$ | 2D 广播外积 `q[:, None] * k[None, :]` | Tensor Core 矩阵乘 `tl.dot(q, tl.trans(k)) * scale` |
| **值聚合计算** | 无（直接输出概率矩阵 $P$） | `tl.sum(p * v[None, :], axis=1)` | Tensor Core 矩阵乘 `tl.dot(p.to(v.dtype), v)` |
| **片上运行状态** | `m_i`, `l_i` | `m_i`, `l_i`, `acc`（形状 `(B0,)`） | `m_i`, `l_i` `(B_r,)` 与 FP32 `acc` `(B_r, d)` |
| **HBM 复杂度** | $\Theta(N_0 T)$（必须写出 $P$） | $\Theta(N_0 + \frac{N_0 T}{B_0})$（免物化 $S, P$） | $\Theta(Nd + \frac{N^2 d^2}{M})$（支持反向重计算） |

## 参考题解与逐行剖析

在展开参考代码之前，先自行检查三个核心细节：（1）`q_mask` 与 `k_mask` 分别作用在哪些操作上；（2）为什么越界列必须在 `s` 中被替换为 `-float("inf")` 而不能留作 `0.0`；（3）每轮循环中 `m_new`、`alpha`、`p`、`l_i`、`acc` 的更新顺序是否存在数据覆盖依赖。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码（标准单循环 `tl.exp2` 解）

```python
@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):
    # 1. 沿第 0 轴切分 Query 块：grid = (cdiv(N0, B0), 1, 1) = (4, 1, 1)
    pid_0 = tl.program_id(0)
    q_offs = pid_0 * B0 + tl.arange(0, B0)
    q_mask = q_offs < N0

    # 2. 一次性将当前 Program 负责的 Query 块载入片上寄存器
    q = tl.load(q_ptr + q_offs, mask=q_mask, other=0.0)

    # 3. 初始化 Online Softmax 与未归一化输出累加器（FlashAttention-2 延迟归一化形式）
    log2_e = 1.44269504
    m_i = tl.full((B0,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((B0,), dtype=tl.float32)
    acc = tl.zeros((B0,), dtype=tl.float32)

    # 4. 单重循环流式扫描 Key / Value 分块（步长为 B0 = 64）
    for j_start in range(0, T, B0):
        k_offs = j_start + tl.arange(0, B0)
        k_mask = k_offs < T

        k = tl.load(k_ptr + k_offs, mask=k_mask, other=0.0)
        v = tl.load(v_ptr + k_offs, mask=k_mask, other=0.0)

        # 构造 (B0, B0) 局部注意力分数块：行对应 q，列对应 k
        s = q[:, None] * k[None, :]
        # 关键防污染：将越界 k 列置为 -inf，确保 exp2(-inf) = 0，不污染极大值与分母
        s = tl.where(k_mask[None, :], s, -float("inf"))

        # 计算当前分块的行极大值，并与历史极大值合并
        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)

        # 计算旧统计量的重缩放因子 alpha ∈ [0, 1] 与当前分块未归一化权重 p ∈ [0, 1]
        alpha = tl.exp2((m_i - m_new) * log2_e)
        p = tl.exp2((s - m_new[:, None]) * log2_e)

        # 在线修正并累加分母 l_i 与分子 acc
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha + tl.sum(p * v[None, :], axis=1)
        m_i = m_new

    # 5. 循环结束后仅执行 1 次归一化除法，并受掩码保护写回 z
    z = acc / l_i
    tl.store(z_ptr + q_offs, z, mask=q_mask)
```

### 硬件优化变体：循环外预缩放 `q` 消除重复乘 `log2_e`

由于 $\log_2 e > 0$，将 `log2_e` 提前乘入 `q`（`q = tl.load(...) * 1.44269504`）后，整个循环内的分数与运行极大值均直接以 $2$ 为底度量，循环体可省去两次向量乘法：

```python
    q = tl.load(q_ptr + q_offs, mask=q_mask, other=0.0) * 1.44269504
    # ... 循环体内直接写：
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s - m_new[:, None])
```

两者在数值上完全等价（在 FP64/FP32 校验下最大误差与 `flashatt_spec` 保持在机器精度量级），预缩放写法也是生产级 Triton FlashAttention 核函数的标准惯用法。

### 逐行张量形态、Triton IR 静态类型与硬件执行剖析

以 `N0 = 200, T = 200, B0 = 64, grid = (4, 1, 1)` 为例，每个 Program 的核心语句执行状态如下：

| 语句 | 变量形状 | Triton IR 静态类型 | 硬件 / 解释器底层行为 |
| :--- | :--- | :--- | :--- |
| `q_offs = pid_0 * B0 + tl.arange(0, B0)` | `(64,)` | `tensor<64xi32>` | 生成当前 Program 负责的 64 个全局 Query 下标 |
| `q = tl.load(q_ptr + q_offs, mask=q_mask, other=0.0)` | `(64,)` | `tensor<64xf32>` | 发射 2 条 128 B 合并全局读（$64 \times 4 = 256\text{ B}$），越界槽位填 `0.0` |
| `m_i = tl.full((B0,), -float("inf"), ...)` | `(64,)` | `tensor<64xf32>` | 片上寄存器初始化运行极大值，零显存访存 |
| `k = tl.load(...)` / `v = tl.load(...)` | `(64,)` | `tensor<64xf32>` | 每轮循环各发射 256 B 合并读；4 个 Program 并发读取同一块 `k, v` 时高度命中 L2 Cache |
| `s = q[:, None] * k[None, :]` | `(64, 64)` | `tensor<64x64xf32>` | `(64, 1)` 与 `(1, 64)` 广播相乘，在片上寄存器生成 4096 个局部注意力分数 |
| `s = tl.where(k_mask[None, :], s, -float("inf"))` | `(64, 64)` | `tensor<64x64xf32>` | 屏蔽尾部越界列，不触碰全局显存 |
| `m_ij = tl.max(s, axis=1)` | `(64,)` | `tensor<64xf32>` | 沿列轴执行块内 Warp/Shared 归约求行极大值 |
| `m_new = tl.maximum(m_i, m_ij)` | `(64,)` | `tensor<64xf32>` | 逐元素合并历史与当前分块的行极大值 |
| `alpha = tl.exp2((m_i - m_new) * log2_e)` | `(64,)` | `tensor<64xf32>` | 经 SFU `ex2.approx.f32` 计算历史状态衰减系数 $\alpha \in [0, 1]$ |
| `p = tl.exp2((s - m_new[:, None]) * log2_e)` | `(64, 64)` | `tensor<64x64xf32>` | `m_new[:, None]` 沿列广播，计算当前块未归一化权重 $p \in [0, 1]$ |
| `l_i = l_i * alpha + tl.sum(p, axis=1)` | `(64,)` | `tensor<64xf32>` | 旧分母重缩放后叠加当前块行和 |
| `acc = acc * alpha + tl.sum(p * v[None, :], axis=1)` | `(64,)` | `tensor<64xf32>` | 旧输出分子重缩放后叠加当前块加权值行和 |
| `z = acc / l_i` | `(64,)` | `tensor<64xf32>` | 循环外仅执行 1 次逐元素除法完成最终归一化 |
| `tl.store(z_ptr + q_offs, z, mask=q_mask)` | 无返回值 | `void` | 仅将 `q_offs < 200` 的有效元素写回 HBM |

### 尾部块边界数值轨迹追踪（`pid_0 = 3`, `j_start = 192`）

当最后一块 `pid_0 = 3` 执行到最后一轮循环 `j_start = 192` 时，两侧均同时存在 56 个越界槽位，逐项检验不会出现任何越界或 `NaN`：

1. **Query 侧（`q_offs = [192..255]`）**：前 8 个槽位（`192..199`）`q_mask = True` 载入真实值；后 56 个槽位（`200..255`）`q_mask = False` 填入 `0.0`。
2. **Key / Value 侧（`k_offs = [192..255]`）**：前 8 列（`192..199`）`k_mask = True` 载入真实 `k, v`；后 56 列（`200..255`）`k_mask = False` 填入 `0.0`，随后 `tl.where` 将 `s` 的后 56 列强制改写为 `-inf`。
3. **无 `NaN` 传播验证**：
   - 对任意一行（包括被填充为 `0.0` 的 `q` 越界行），前 8 列分数均为有限实数，因此 `m_ij` 与 `m_new` 严格有限，不会出现 `(-inf) - (-inf) = NaN`；
   - 后 56 列满足 `(-inf) - m_new = -inf`，于是 `p = tl.exp2(-inf) = 0.0`；
   - 计算 `p * v[None, :]` 时，后 56 列为 `0.0 * 0.0 = 0.0`（由于 `v` 加载时已设 `other=0.0`，绝不会出现 `0.0 * NaN` 或未初始化垃圾值乘零的问题）；
   - 写回阶段 `tl.store(..., mask=q_mask)` 严格丢弃后 56 个越界槽位，仅将 `z[192..199]` 写入合法显存。

</details>

## 常见错误与工程陷阱

实现分块 Online FlashAttention 时，以下 7 类错误覆盖了绝大多数测试失败与数值崩溃场景：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **越界 `k` 列未掩码为 $-\infty$（Softmax 污染）** | 只在 `tl.load(k_ptr + ...)` 中设 `other=0.0`，未对 `s` 调用 `tl.where` | 对 `k_offs >= T` 的 56 个尾部槽位，`s = q * 0.0 = 0.0`，经指数运算变为 $\exp(0 - m_{\text{new}}) > 0$；不仅把 $56$ 个幽灵权重塞进分母 `l_i`，当真实分数全为负时还会把 `m_new` 错误拉高到 `0.0`，导致 `z` 系统性偏小、`torch.allclose` 失败 | 在求 `m_ij` 前必须执行 `s = tl.where(k_mask[None, :], s, -float("inf"))`，使越界列权重严格等于 `0.0` |
| **漏加 `q_mask` 或 `k_mask`（Out-of-Bounds 越界）** | 仅写 `tl.load(q_ptr + q_offs)` 或 `tl.store(z_ptr + q_offs, z)` | $N_0 = T = 200$ 不能被 $B_0 = 64$ 整除（$4 \times 64 = 256 > 200$），`pid_0 = 3` 与 `j_start = 192` 会读写下标 `200..255`，`triton-viz` 直接报 `Invalid Access`，真机 GPU 可能踩坏相邻显存 | `q`、`k`、`v` 的 `tl.load` 与 `z` 的 `tl.store` 全部强制绑定对应布尔掩码，加载时显式指定 `other=0.0` |
| **误信“Uses zero programs”漏写 `pid_0`（写-写竞态）** | 不调用 `tl.program_id(0)`，而用二重循环处理全部 `N0` 和 `T` | `test()` 实际以 `grid = (4, 1, 1)` 启动 4 个 Program；若全部忽略 `pid_0`，4 个 Program 将并发覆写同一片 `z[0..199]` 触发**写-写数据竞态**，同时违背单循环设计并白费 $4\times$ 算力 | 使用 `pid_0 = tl.program_id(0)` 切分 `q` 与 `z`，每 Program 内仅写 1 重 `for j_start in range(0, T, B0)` 循环 |
| **混淆 `tl.max` 与 `tl.maximum`** | 写成 `m_new = tl.max(m_i, m_ij)` | `tl.max(tensor, axis=...)` 是沿指定轴的**归约算子**，第二个参数要求是轴整数；对两个同形张量逐元素取较大值必须用 `tl.maximum` | 分块内行最大用 `tl.max(s, axis=1)`，跨块更新极大值用 `tl.maximum(m_i, m_ij)` |
| **将 `m_i` 错误初始化为 `0.0`** | `m_i = tl.zeros((B0,), dtype=tl.float32)` | 若某行真实分数全部为负且绝对值较大（例如 $s_{i,j} \in [-120, -100]$），初值 `0.0` 会把 `m_new` 锁死在 `0.0`，导致 `exp(s - 0.0)` 全部下溢为 `0.0`，最终触发 `0.0 / 0.0 = NaN` | 必须初始化为负无穷 `tl.full((B0,), -float("inf"), dtype=tl.float32)` |
| **广播轴写反（转置 / Stride 错位）** | 写成 `s = q[None, :] * k[:, None]` 或 `s - m_new[None, :]` | `q[None, :] * k[:, None]` 将 `k` 放到了第 0 轴、`q` 放到了第 1 轴，后续 `axis=1` 归约实际上对 `q` 做了 Softmax；`m_new[None, :]` 则把第 $i$ 行的极大值错减到了第 $i$ 列 | 严格锁定维度约定：**第 0 轴为 Query 行（`[:, None]`），第 1 轴为 Key 列（`[None, :]`）**，所有行归约统一使用 `axis=1` |
| **忘记重缩放 `acc` 或提前覆盖 `m_i`** | 先写 `m_i = m_new` 再算 `alpha = tl.exp2((m_i - m_new) * log2_e)`，或漏乘 `acc * alpha` | 提前覆盖 `m_i` 会使 `m_i - m_new` 恒等于 `0`、`alpha` 恒等于 `1`，彻底失效；漏乘 `acc * alpha` 会导致旧块分子与新块分子处于不同指数基准面，结果严重漂移 | 严格按 `m_new` → `alpha` / `p` → 更新 `l_i` 与 `acc` → 最后写回 `m_i = m_new` 的顺序执行；块内数据依赖由 Triton 编译器自动插入同步屏障，无需手写 `syncthreads()` |

## 工程自测题

完成本节后，尝试独立推演以下 4 个工程问题，再展开解析核对：

<details><summary>Q1：既然加载 k 和 v 时已经写了 other=0.0，为什么还必须在构造分数矩阵 s 之后额外执行 tl.where(k_mask[None, :], s, -float("inf"))？</summary>

因为加法恒等元（`0.0`）与指数/Softmax 的零权重原像（$-\infty$）不同：

- `tl.load(k_ptr + k_offs, mask=k_mask, other=0.0)` 只保证了越界 `k` 槽位是安全的有限数 `0.0`，不会触发非法访存或读入脏内存中的 `NaN`；
- 但在 Softmax 中，分数为 `0.0` 的元素对应的非归一化权重是 $\exp(0.0 - m_{\text{new}}) > 0$，而不是 `0`！在 `j_start = 192` 时存在 $256 - 200 = 56$ 个越界列，若不掩码为 $-\infty$，这 $56$ 个虚拟键会平白为分母 `l_i` 增加 $56 \cdot \exp(-m_{\text{new}})$，同时当该行所有真实分数都小于 `0` 时还会把 `m_new` 错误拉高到 `0.0`。
- 只有把越界分数显式设为 $-\infty$，才同时满足 $\max(a, -\infty) = a$（不影响极大值）与 $\exp(-\infty - m_{\text{new}}) = 0$（不影响分母与分子）。

</details>

<details><summary>Q2：第 1 轮循环（j_start = 0）开始时 m_i = -inf，计算 m_i - m_new 会产生 NaN 吗？什么注意力变体下真的会产生 NaN，生产内核如何防护？</summary>

在**本题的无因果掩码全注意力**下不会产生 `NaN`：因为 $T = 200 \ge 1$，第 1 个分块 `j_start = 0` 至少包含 1 个有效键（实际上 64 列全有效），且 `q, k` 均为有限值，所以第 1 轮的 `m_ij` 与 `m_new` 必定是有限实数。按 IEEE 754 规则：

$$(-\infty) - m_{\text{new}} = -\infty \implies \text{exp2}(-\infty) = 0.0 \implies \ell_i \cdot 0.0 = 0.0, \quad \tilde{o}_i \cdot 0.0 = 0.0$$

但在**带自定义稀疏掩码或全被遮蔽的局部块**（例如某些滑动窗口 / 文档隔离掩码下，某一行 Query 在当前整个 $K$ 块中全部被 mask 为 $-\infty$）时，若历史极大值 $m_i = -\infty$ 且当前块 $m_{i,\text{blk}} = -\infty$，则 $m_{\text{new}} = -\infty$，此时 $m_i - m_{\text{new}} = (-\infty) - (-\infty) = \text{NaN}$！

生产级 FlashAttention-2 的标准防线有两条：
1. 对因果注意力（Causal Attention），循环上界直接截断为 `j_start <= (pid_0 + 1) * B0`，保证每行在第 1 个处理块内至少可见对角线上的自身 token，因此 $m_{\text{new}}$ 必为有限值；
2. 对任意稀疏掩码，可将空块保护写为 `alpha = tl.where(m_new == -float("inf"), 0.0, tl.exp2((m_i - m_new) * log2_e))`（或用足够小的有限哨兵值如 `-1e20` 配合安全除法 `tl.where(l_i > 0, acc / l_i, 0.0)`）。

</details>

<details><summary>Q3：为什么本题（以及 FlashAttention-2）选择外层并行切分 Q、内层循环遍历 K/V，而不是像 FlashAttention-1 那样外层遍历 K/V、内层遍历 Q？</summary>

对比两种循环方向在 HBM 写回与片上状态持久化上的差异：

- **外层固定 $Q$（并行 `pid_0`）、内层循环 $K, V$（本题与 FlashAttention-2）**：
  每个 Program 独占一块 $Q_i$ 与 $O_i$，运行统计量 `m_i, l_i, acc` 全程驻留在**片上寄存器**内，循环期间**零 HBM 写操作**，仅在循环结束时向 HBM 一次性写入最终结果 `z`（且各 Program 写区间互不重叠，无需任何原子锁）。
- **外层循环 $K, V$、内层循环 $Q$（FlashAttention-1 原始论文伪代码）**：
  每切换一个 $K_j, V_j$ 分块，内层都要重新遍历所有 $Q_i$，不得不把中间态 `O_i, m_i, l_i` 反复从 HBM 读出、修正后再写回 HBM，带来额外的 $\Theta(T_c \cdot N d)$ 次 HBM 读写流量，且难以在 $Q$ 维度上直接并行发射无竞态的独立 Program。

这也是 FlashAttention-2 相比 FlashAttention-1 显著提升吞吐与简化并行调度的关键架构演进之一。

</details>

<details><summary>Q4：从本题的标量注意力（d = 1）升级到真实大模型的 FlashAttention-2（例如 d = 64 或 128、BF16/FP16），核函数需要改动哪四处？</summary>

核心的 Online Softmax 递推公式（`m_new`、`alpha`、`l_i`、`acc`）**一行都不用改**，仅需将向量加载与标量乘法升级为二维矩阵块操作：

1. **2D 块加载与步长寻址**：`q` 从 `(B_r,)` 变为 `(B_r, d)`，`k, v` 从 `(B_c,)` 变为 `(B_c, d)`，指针偏移需引入特征维步长 `stride_m, stride_d`（或使用 `tl.make_block_ptr`）。
2. **打分外积升级为 Tensor Core 矩阵乘**：将 `s = q[:, None] * k[None, :]` 替换为 `s = tl.dot(q, tl.trans(k)) * (1.0 / math.sqrt(d))`（或合并缩放因子 `(1.0 / math.sqrt(d)) * log2_e`）。
3. **值加权求和升级为矩阵乘累加**：`acc` 形状从 `(B_r,)` 变为 FP32 `(B_r, d)`，重缩放写作 `acc = acc * alpha[:, None]`，值聚合从 `tl.sum(p * v[None, :], axis=1)` 升级为 `acc += tl.dot(p.to(v.dtype), v)`（利用 FP16/BF16 Tensor Core 乘加 + FP32 累加器）。
4. **3D 启动网格支持 Batch 与 Multi-Head**：网格扩展为 `(cdiv(N, B_r), num_heads, batch_size)`，通过 `pid_1` 与 `pid_2` 定位对应样本与注意力头的基地址指针。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 9 以不到 25 行代码完整落地了 FlashAttention 的心脏：**外层用 `tl.program_id(0)` 固定 Query 块于片上寄存器，内层用单重循环流式扫描 Key/Value 块，通过重缩放因子 $\alpha = \exp(m_{\text{old}} - m_{\text{new}}) \in [0, 1]$ 同步修正分母 $\ell_i$ 与未归一化分子 $\tilde{o}_i$，在不物化 $O(N_0 T)$ 中间矩阵的前提下将 HBM 流量压低两个数量级**。

- **回看前置递推**：[Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/) —— 巩固数值稳定 Softmax、`tl.exp2` 换底与在线统计量构造；
- **继续下一题**：[Triton Puzzle 10：Two Dimensional Convolution](../triton-p10-conv2d/) —— 转向二维空间特征图的滑窗指针偏移与卷积核广播；
- **升级 Tensor Core 矩阵块**：[Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/) —— 掌握 `tl.dot` 分块矩阵乘，补齐迈向真实多头 FlashAttention-2 的最后一块拼图；
- **双轨对照学习**：[GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) —— 对比 CUDA 线程级分块滑窗与 Triton 块级循环在同步屏障和片上缓存管理上的本质分野。

</div>
