---
title: Triton Puzzle 9：Simple FlashAttention 全量精解
---

前两题（Puzzle 7 与 Puzzle 8）已经打通了超长序列的分块循环归约（Streaming Reduction）与安全数值稳定 Softmax。来到 **Triton Puzzle 9: Simple FlashAttention**，我们将迈出最关键的一步：把 **注意力打分（$QK^\top$）、在线归一化（Online Softmax）与加权求和（$PV$）** 彻底融合进**单一循环（Single Loop）**中，全程在片上寄存器 / SRAM 内完成计算，彻底避免在 HBM（高带宽显存）中实例化 $N_0 \times T$ 的注意力权重矩阵。

---

## 一、原题规格、约束与测试框架核对

### 1.1 原题数学定义与 PyTorch 参考规范（Spec）

在标准注意力机制中，若头维度退化为标量（$d = 1$），查询向量 $q \in \mathbb{R}^{N_0}$、键向量 $k \in \mathbb{R}^{T}$ 与值向量 $v \in \mathbb{R}^{T}$ 的输出向量 $z \in \mathbb{R}^{N_0}$ 定义为：

$$
s_{i, j} = q_i k_j, \qquad z_i = \sum_{j=0}^{T-1} \operatorname{softmax}\!\big(s_{i, 0}, s_{i, 1}, \dots, s_{i, T-1}\big)_j \, v_j \qquad (i = 0, \dots, N_0 - 1)
$$

原题 `Triton-Puzzles.ipynb`（Cell 39）给出的可执行规范 `flashatt_spec`、内核签名与测试调用如下：

```python
def flashatt_spec(
    q: Float32[Tensor, "200"],
    k: Float32[Tensor, "200"],
    v: Float32[Tensor, "200"],
) -> Float32[Tensor, "200"]:
    x = q[:, None] * k[None, :]                 # [200, 200] 显式物化注意力分数矩阵
    x_max = x.max(1, keepdim=True)[0]           # [200, 1]   行最大值
    x = x - x_max
    x_exp = x.exp()                             # [200, 200] 显式物化指数矩阵
    soft = x_exp / x_exp.sum(1, keepdim=True)   # [200, 200] 显式物化注意力概率矩阵
    return (v[None, :] * soft).sum(1)           # [200]      按列加权归约

@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):
    # TODO: add implementation
    return

test(flashatt_kernel, flashatt_spec, B={"B0": 64},
     nelem={"N0": 200, "T": 200})
```

### 1.2 原版可视化图解与启动配置解析

![Triton Puzzle 9 原版图解：q、k、v 与输出 z 均按块大小 B0 切分，对每个 q 分块，循环滑窗加载 k、v 分块并在片上在线融合累加，最终一次性写回 z](/assets/images/triton/triton_puzzle_9_simple_flashattention_c38_0.png)

结合测试框架 `test(...)`（Cell 3）的网格计算公式：

```python
grid = lambda meta: (
    triton.cdiv(nelem["N0"], meta["B0"]),          # cdiv(200, 64) = 4
    triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),  # 1
    triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),  # 1
)
```

本题的实际硬件执行约束与参数规格汇总如下：

| 配置项 | 精确值 / 约束 | 硬件与实现含义 |
| :--- | :--- | :--- |
| **输入张量形状与类型** | `q: [200]`, `k: [200]`, `v: [200]`（`float32`） | `test()` 按 `torch.rand(*v) - 0.5` 生成 $[-0.5, 0.5)$ 区间数据 |
| **输出张量形状与类型** | `z: [200]`（`float32`） | 验证条件 `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` |
| **尺寸元参数** | `N0 = 200`, `T = 200`, `B0 = 64`（`tl.constexpr`） | `200` 不是 `64` 的整数倍，最后一块有效长度仅 $200 - 192 = 8$，余下 $56$ 槽位越界 |
| **实际 Grid 启动维度** | `(4, 1, 1)`（即 `pid_0 ∈ {0, 1, 2, 3}`） | 4 个 Program 并行切分 `q` 与 `z`，每个 Program 负责长度 $B_0 = 64$ 的一段查询 |
| **循环结构要求** | **单一 `for` 循环**遍历 `range(0, T, B0)` | 每次迭代仅加载一块 `[B0]` 的 `k` 与 `v`，片上构造 `[B0, B0]` 临时分数块，**零 HBM 中间矩阵物化** |

<div markdown="1" class="intuition-box">
<div class="box-label">原题 Notebook 文本勘误与测试框架核对</div>

如果你直接在 Colab 或本地运行原版 `Triton-Puzzles.ipynb`，会发现 Cell 37 的文字说明与 Cell 39 的可执行代码存在三处细微笔误，务必以可执行代码 `flashatt_spec` 和 `test()` 为准：

1. **公式下标**：Cell 37 写作 $\operatorname{softmax}(q_1 k_1, \dots, q_T k_T)$，缺少查询下标 $i$；由 `flashatt_spec` 的 `q[:, None] * k[None, :]` 可确认精确定义是第 $i$ 行与所有键的乘积 $q_i k_0, \dots, q_i k_{T-1}$。
2. **块大小参数名**：Cell 37 文字提到 `B1 < T`，但 `flashatt_kernel` 的函数签名仅接收单一编译期常量 `B0: tl.constexpr`（`nelem` 中未传入 `N1`，故 `test()` 不会注入 `B1`）。因此在循环 `T` 维度时直接使用 `B0` 作为步长即可。
3. **Program 数量**：Cell 37 写作 *"Uses zero programs"*，原意是强调即使只启动单个 Program 也能通过双重循环算完；但 `test()` 的 `grid` 实际启动了 $\lceil 200 / 64 \rceil = 4$ 个 Program。**正确且符合 FlashAttention 硬件并行的做法**是用 `pid_0 = tl.program_id(0)` 并行切分 `q`（避免 4 个 Program 重复计算并竞态覆盖同一段 `z_ptr`），再在每个 Program 内用 **1 层循环**流式扫描 `k`、`v`。

</div>

---

## 二、为什么必须融合？HBM I/O 瓶颈与片上分块动机

先看 `flashatt_spec` 的朴素逐算子执行路径在 GPU 显存层级上究竟发生了什么：

1. 计算 $S = q k^\top \in \mathbb{R}^{N_0 \times T}$，将整个 $N_0 \times T$ 矩阵写回 HBM；
2. 从 HBM 读回 $S$ 计算行最大值 $m$ 与 $\exp(S - m)$，再写回 HBM；
3. 从 HBM 读回指数矩阵做行求和归一化得 $P \in \mathbb{R}^{N_0 \times T}$，写回 HBM；
4. 从 HBM 读回 $P$ 与 $v$ 计算 $z = P v$，写回 HBM。

这导致 HBM 读写量达到 $\Theta(N_0 T)$（当 $N_0 = T = N$ 时为 $O(N^2)$），而标量注意力的有效浮点计算量也仅为 $O(N^2)$——算术强度低到极点，内核完全受限于 **Memory Bandwidth Bound（显存带宽受限）**。

FlashAttention 的核心硬件思想是 **Tiling（分块）+ Kernel Fusion（算子融合）**：
- 每个 Program 把自己的查询块 $q_{\text{blk}} \in \mathbb{R}^{B_0}$ 一次性读入片上寄存器，并在整个循环期间常驻片上；
- 外层不产生任何 $N_0 \times T$ 显存缓冲区，而是沿着键/值序列维度 $T$ 以步长 $B_0$ 流式拉取 $k_{\text{blk}}, v_{\text{blk}} \in \mathbb{R}^{B_0}$；
- 在片上寄存器中即时生成尺寸仅 $B_0 \times B_0$（$64 \times 64 \times 4\text{ B} = 16\text{ KiB}$）的局部得分块 $S_{\text{blk}}$，立刻归约更新三个长度为 $B_0$ 的运行态向量 $(m, l, o)$，随即丢弃 $S_{\text{blk}}$；
- 循环结束后只需把最终结果 $z_{\text{blk}} = o / l$ 写回 HBM 一次。

| 指标 | 朴素多核实现（`flashatt_spec`） | 融合分块实现（Simple FlashAttention） |
| :--- | :--- | :--- |
| **HBM 中间矩阵占用** | $O(N_0 T)$（存 $S, P$ 等矩阵） | **$0$**（仅需片上 $O(B_0^2)$ 寄存器/SRAM） |
| **HBM 总读取量（元素数）** | $\ge 3 N_0 T + N_0 + 2T$ | $N_0 + 2 \lceil N_0 / B_0 \rceil T$ |
| **HBM 总写入量（元素数）** | $\ge 3 N_0 T + N_0$ | **$N_0$**（仅最终写出 `z`） |
| **以 $N_0=T=4096, B_0=64$ 为例** | 读写 $> 10^8$ 个 FP32（$> 400\text{ MB}$） | 读写 $\approx 5.3 \times 10^5$ 个 FP32（$\approx 2.1\text{ MB}$，**缩减约 $190\times$**） |

---

## 三、Online Softmax 与输出重缩放（Output Rescaling）严格数学证明

要在**单趟（Single-Pass）**遍历 `k`、`v` 分块的过程中同时算出精确的 Softmax 权重与加权和 $z_i$，面临的核心困难在于：**处理第 $t$ 块时，我们并不知道后续分块里是否会出现更大的注意力分数 $s_{i, j}$**。

如果事后出现了更大的最大值 $m_{\text{new}} > m_{\text{old}}$，此前累积的所有 $\exp(s_{i, j} - m_{\text{old}})$ 的基准偏移就已经过时了。Online Softmax 与 FlashAttention 的精妙之处在于：利用指数函数的乘法可分解性 $\exp(a - b) = \exp(a - c)\cdot \exp(c - b)$，只需乘以一个**标量重缩放因子（Rescaling Factor）** $\alpha = \exp(m_{\text{old}} - m_{\text{new}})$，就能以 $O(1)$ 的代价把历史累积的分母 $l$ 与分子 $o$ 一次性修正到最新最大值基准上！

### 3.1 递推公式全览

<div markdown="1" class="formula-card">
<div class="box-label">核心递推公式 · Online Softmax + 未归一化输出重缩放（FlashAttention-2 范式）</div>

固定任意查询行 $i \in \{0, \dots, N_0 - 1\}$，将键/值索引集 $\{0, \dots, T-1\}$ 划分为 $K = \lceil T / B_0 \rceil$ 个互不相交的连续分块 $\mathcal{B}_1, \dots, \mathcal{B}_K$，其中 $\mathcal{B}_t = \{(t-1)B_0, \dots, \min(tB_0, T)-1\}$。记前 $t$ 块的并集为 $\mathcal{U}_t = \bigcup_{r=1}^{t} \mathcal{B}_r$。

**初始化（$t = 0$）：**

$$
m_i^{(0)} = -\infty, \qquad l_i^{(0)} = 0, \qquad o_i^{(0)} = 0
$$

**第 $t$ 块迭代（$t = 1, \dots, K$）：** 计算当前分块得分 $s_{i, j} = q_i k_j$（对越界列 $j \ge T$ 强制掩码置为 $s_{i, j} = -\infty$），依次更新：

$$
m_i^{(t)} = \max\!\Big(m_i^{(t-1)},\; \max_{j \in \mathcal{B}_t} s_{i, j}\Big)
$$

$$
\alpha_i^{(t)} = \exp\!\big(m_i^{(t-1)} - m_i^{(t)}\big) \in [0, 1]
$$

$$
p_{i, j}^{(t)} = \exp\!\big(s_{i, j} - m_i^{(t)}\big) \quad \text{（越界列 } j \ge T \text{ 时 } \exp(-\infty - m_i^{(t)}) = 0\text{）}
$$

$$
l_i^{(t)} = \alpha_i^{(t)} l_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} p_{i, j}^{(t)}
$$

$$
o_i^{(t)} = \alpha_i^{(t)} o_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} p_{i, j}^{(t)} v_j
$$

**循环结束后唯一一次归一化（$t = K$）：**

$$
z_i = \frac{o_i^{(K)}}{l_i^{(K)}}
$$

</div>

### 3.2 数学归纳法严格证明

**归纳假设（Loop Invariant）**：对任意 $t \in \{1, \dots, K\}$，处理完前 $t$ 个分块后，寄存器中保存的三元组 $(m_i^{(t)}, l_i^{(t)}, o_i^{(t)})$ 精确满足：

$$
m_i^{(t)} = \max_{j \in \mathcal{U}_t} s_{i, j}, \qquad l_i^{(t)} = \sum_{j \in \mathcal{U}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big), \qquad o_i^{(t)} = \sum_{j \in \mathcal{U}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big) v_j
$$

**第一步：归纳奠基（$t = 0 \to 1$）**

因为序列非空（$T \ge 1$），首块 $\mathcal{B}_1$ 至少包含一个有效键，因此局部最大值 $\tilde{m}_i^{(1)} = \max_{j \in \mathcal{B}_1} s_{i, j}$ 为有限实数：
- $m_i^{(1)} = \max(-\infty, \tilde{m}_i^{(1)}) = \max_{j \in \mathcal{B}_1} s_{i, j} = \max_{j \in \mathcal{U}_1} s_{i, j}$；
- 由 IEEE-754 浮点语义，$\alpha_i^{(1)} = \exp(-\infty - m_i^{(1)}) = \exp(-\infty) = 0$，故 $\alpha_i^{(1)} l_i^{(0)} = 0 \cdot 0 = 0$ 且 $\alpha_i^{(1)} o_i^{(0)} = 0 \cdot 0 = 0$；
- 对所有越界槽位 $j \ge T$，由于 $s_{i, j} = -\infty$，有 $p_{i, j}^{(1)} = \exp(-\infty - m_i^{(1)}) = 0$；又因加载 $v$ 时设 `other=0.0`，乘积 $p_{i, j}^{(1)} v_j = 0 \cdot 0 = 0$，不会污染求和项；
- 于是 $l_i^{(1)} = \sum_{j \in \mathcal{B}_1} \exp(s_{i, j} - m_i^{(1)})$，$o_i^{(1)} = \sum_{j \in \mathcal{B}_1} \exp(s_{i, j} - m_i^{(1)}) v_j$，基例成立。

**第二步：归纳递推（$t - 1 \to t$，$t \ge 2$）**

假设第 $t - 1$ 步的不变式成立。进入第 $t$ 步时：

1. **最大值结合律**：

$$
m_i^{(t)} = \max\!\Big(\max_{j \in \mathcal{U}_{t-1}} s_{i, j},\; \max_{j \in \mathcal{B}_t} s_{i, j}\Big) = \max_{j \in \mathcal{U}_{t-1} \cup \mathcal{B}_t} s_{i, j} = \max_{j \in \mathcal{U}_t} s_{i, j}
$$

2. **分母重缩放（Milakov & Gimelshein, 2018）**：将 $\alpha_i^{(t)} = \exp(m_i^{(t-1)} - m_i^{(t)})$ 乘入 $l_i^{(t-1)}$：

$$
\begin{aligned}
l_i^{(t)} &= \exp\!\big(m_i^{(t-1)} - m_i^{(t)}\big) \sum_{j \in \mathcal{U}_{t-1}} \exp\!\big(s_{i, j} - m_i^{(t-1)}\big) + \sum_{j \in \mathcal{B}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big) \\
&= \sum_{j \in \mathcal{U}_{t-1}} \exp\!\big((s_{i, j} - m_i^{(t-1)}) + (m_i^{(t-1)} - m_i^{(t)})\big) + \sum_{j \in \mathcal{B}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big) \\
&= \sum_{j \in \mathcal{U}_{t-1}} \exp\!\big(s_{i, j} - m_i^{(t)}\big) + \sum_{j \in \mathcal{B}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big) = \sum_{j \in \mathcal{U}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big)
\end{aligned}
$$

3. **分子重缩放（FlashAttention 输出累加器）**：完全同理，由于标量 $\alpha_i^{(t)}$ 与求和变量 $j$ 无关，可直接分配进加权和：

$$
\begin{aligned}
o_i^{(t)} &= \exp\!\big(m_i^{(t-1)} - m_i^{(t)}\big) \sum_{j \in \mathcal{U}_{t-1}} \exp\!\big(s_{i, j} - m_i^{(t-1)}\big) v_j + \sum_{j \in \mathcal{B}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big) v_j \\
&= \sum_{j \in \mathcal{U}_{t-1}} \exp\!\big(s_{i, j} - m_i^{(t)}\big) v_j + \sum_{j \in \mathcal{B}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big) v_j = \sum_{j \in \mathcal{U}_t} \exp\!\big(s_{i, j} - m_i^{(t)}\big) v_j
\end{aligned}
$$

**第三步：终态结论（$t = K$，此时 $\mathcal{U}_K = \{0, \dots, T-1\}$）**

$$
z_i = \frac{o_i^{(K)}}{l_i^{(K)}} = \frac{\sum_{j=0}^{T-1} \exp\!\big(s_{i, j} - m_i^{(K)}\big) v_j}{\sum_{j=0}^{T-1} \exp\!\big(s_{i, j} - m_i^{(K)}\big)} = \sum_{j=0}^{T-1} \frac{\exp(s_{i, j})}{\sum_{r=0}^{T-1} \exp(s_{i, r})} v_j
$$

并且整个计算过程中，每一次进入 $\exp(\cdot)$ 的自变量都严格满足 $m_i^{(t-1)} - m_i^{(t)} \le 0$ 以及 $s_{i, j} - m_i^{(t)} \le 0$，因此所有指数输出被死死锁在 $[0, 1]$ 区间内，**绝对不可能发生上溢（Overflow）**。

### 3.3 与 Milakov–Gimelshein、FlashAttention-1 / FlashAttention-2 的代数等价性

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>Milakov & Gimelshein (2018) · Online Softmax</h4>

仅维护 $(m_i^{(t)}, l_i^{(t)})$ 两个状态，把标准 3-pass Softmax（求 max → 求 sum → 归一化）压缩成 **2-pass**（第一遍同步算完全局 $m$ 和 $l$，第二遍写出概率矩阵 $P$）。但单独做 Softmax 仍需把 $P$ 写回 HBM。

</div>
<div markdown="1" class="compare-card">
<h4>FlashAttention-1 (Dao et al., 2022) · 步步归一化</h4>

在每轮循环内维持**已归一化**输出 $\tilde{o}_i^{(t)} = o_i^{(t)} / l_i^{(t)}$：

$$
\tilde{o}_i^{(t)} = \frac{l_i^{(t-1)} \alpha_i^{(t)} \tilde{o}_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} p_{i,j}^{(t)} v_j}{l_i^{(t)}}
$$

每块都要先乘 $l_i^{(t-1)}$ 再除以 $l_i^{(t)}$，引入了额外的非矩阵乘法向量指令。

</div>
<div markdown="1" class="compare-card">
<h4>FlashAttention-2 (Dao, 2023) & 本题 · 延迟归一化</h4>

将上式两边同乘 $l_i^{(t)}$ 并令 $o_i^{(t)} \triangleq l_i^{(t)} \tilde{o}_i^{(t)}$，立即化简为本题的**未归一化递推**：

$$
o_i^{(t)} = \alpha_i^{(t)} o_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} p_{i,j}^{(t)} v_j
$$

循环体内彻底消除除法，仅在循环结束后做唯一一次 $z_i = o_i^{(K)} / l_i^{(K)}$，显著降低非 Tensor Core 标量指令占比。

</div>
</div>

### 3.4 交互验证：朴素 Softmax 溢出 vs Online Softmax 重缩放

拖动下方滑块观察当输入 Logit 峰值突破 FP16（$\approx 11.09$）与 FP32（$\approx 88.72$）指数上溢阈值时，朴素 `exp(x)` 如何崩溃为 `Inf/NaN`，而 Online Softmax 始终将主分量指数锁定在 $1.000$：

<div class="interactive-widget" data-widget="pz-online-softmax"></div>

---

## 四、分步引导与完整参考题解

在查看参考代码之前，先按“指针与掩码 → 累加器初始化 → 循环体广播归约 → 终态归一化写回”四个步骤自行推导一遍。

{% details 思路提示（先思考再展开） %}

1. **确定每个 Program 的职责范围**：
   - 启动网格为 `(cdiv(N0, B0), 1, 1)`，用 `pid_0 = tl.program_id(0)` 定位当前查询分块：
     `off_q = pid_0 * B0 + tl.arange(0, B0)`，`mask_q = off_q < N0`。
   - 在循环**开始之前**一次性加载 `q = tl.load(q_ptr + off_q, mask=mask_q, other=0.0)`，形状为 `[B0]`，此后常驻寄存器。
2. **初始化三个长度为 `[B0]` 的 FP32 运行态向量**：
   - `m = tl.full([B0], -float("inf"), dtype=tl.float32)`（运行最大值）
   - `l = tl.zeros([B0], dtype=tl.float32)`（指数分母累加器）
   - `acc = tl.zeros([B0], dtype=tl.float32)`（未归一化输出累加器）
3. **单层 `for` 循环流式扫描 `k` 与 `v`**：
   - `for j_start in range(0, T, B0):`
   - 构造列偏移 `off_kv = j_start + tl.arange(0, B0)` 与列掩码 `mask_kv = off_kv < T`。
   - 加载 `k` 与 `v`（形状均为 `[B0]`，越界填充 `other=0.0`）。
   - 用广播构造 2D 局部得分块：`s = q[:, None] * k[None, :]`（形状 `[B0, B0]`，行对应 `q`，列对应 `k`）。
   - **极其关键的一步**：把越界列置为负无穷——`s = tl.where(mask_kv[None, :], s, -float("inf"))`，否则越界列上的 `0.0` 会产生 $\exp(0 - m_{\text{new}}) > 0$ 的幽灵权重！
4. **更新 `(m, l, acc)` 并在循环后归一化写回**：
   - 沿列维度（`axis=1`）求局部最大值 `m_block = tl.max(s, axis=1)`，再取 `m_new = tl.maximum(m, m_block)`。
   - 计算 `alpha = tl.exp(m - m_new)`（形状 `[B0]`）与 `p = tl.exp(s - m_new[:, None])`（形状 `[B0, B0]`）。
   - 更新 `l = alpha * l + tl.sum(p, axis=1)` 与 `acc = alpha * acc + tl.sum(p * v[None, :], axis=1)`，令 `m = m_new`。
   - 循环结束后计算 `z = acc / l`，用 `tl.store(z_ptr + off_q, z, mask=mask_q)` 写回。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

#### 实现版本 A：标准 `tl.exp` 清晰版（100% 匹配 `flashatt_spec`）

```python
@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):
    # 1. 每个 Program 负责一个长度为 B0 的查询分块 q[pid_0*B0 : (pid_0+1)*B0]
    pid_0 = tl.program_id(0)
    off_q = pid_0 * B0 + tl.arange(0, B0)     # [B0]
    mask_q = off_q < N0                        # [B0]

    # 一次性把 q 分块读入片上寄存器，整个循环期间不再重复访问 HBM
    q = tl.load(q_ptr + off_q, mask=mask_q, other=0.0)  # [B0]

    # 2. 初始化 Online Softmax 三元组状态（全程 FP32 常驻寄存器）
    m = tl.full([B0], -float("inf"), dtype=tl.float32)  # 当前行最大值
    l = tl.zeros([B0], dtype=tl.float32)                # 当前行指数分母和
    acc = tl.zeros([B0], dtype=tl.float32)              # 当前行未归一化输出和

    # 3. 单层循环：沿序列维度 T 流式加载 k、v 分块
    for j_start in range(0, T, B0):
        off_kv = j_start + tl.arange(0, B0)             # [B0]
        mask_kv = off_kv < T                            # [B0]

        # 显式传入 other=0.0，确保越界槽位不含未定义值或 NaN/Inf
        k = tl.load(k_ptr + off_kv, mask=mask_kv, other=0.0)  # [B0]
        v = tl.load(v_ptr + off_kv, mask=mask_kv, other=0.0)  # [B0]

        # 片上广播计算 [B0, B0] 局部注意力分数：s[i, j] = q[i] * k[j]
        s = q[:, None] * k[None, :]                     # [B0, B0]
        # 必须将越界列 j >= T 置为 -inf，使后续 exp(s - m_new) 严格等于 0.0
        s = tl.where(mask_kv[None, :], s, -float("inf"))

        # Online Softmax 状态更新
        m_block = tl.max(s, axis=1)                     # [B0] 沿键维(列)归约
        m_new = tl.maximum(m, m_block)                  # [B0] 更新全局行最大值

        alpha = tl.exp(m - m_new)                       # [B0] 历史状态重缩放因子 ∈ [0, 1]
        p = tl.exp(s - m_new[:, None])                  # [B0, B0] 当前块未归一化权重 ∈ [0, 1]

        l = alpha * l + tl.sum(p, axis=1)               # [B0] 更新分母
        acc = alpha * acc + tl.sum(p * v[None, :], axis=1)  # [B0] 更新分子
        m = m_new                                       # 推进最大值状态

    # 4. 循环结束后唯一一次除法归一化，并按 mask_q 安全写回 HBM
    z = acc / l                                         # [B0]
    tl.store(z_ptr + off_q, z, mask=mask_q)
```

#### 逐行张量形状与数值流追踪（以 `N0=200, T=200, B0=64` 为例）

| 代码行 | 张量形状 | 数值 / 硬件行为要点 |
| :--- | :--- | :--- |
| `off_q = pid_0 * B0 + tl.arange(0, B0)` | `[64]` | 4 个 Program 分别覆盖 `[0..63]`, `[64..127]`, `[128..191]`, `[192..255]` |
| `s = q[:, None] * k[None, :]` | `[64, 64]` | `q[:, None]` 形状 `[64, 1]`，`k[None, :]` 形状 `[1, 64]`，片上外积共 $4096$ 个 FP32（$16\text{ KiB}$） |
| `s = tl.where(mask_kv[None, :], s, -float("inf"))` | `[64, 64]` | 在第 4 轮迭代 `j_start=192` 时，列 `0..7` 保留真实得分，列 `8..63` 置为 `-inf` |
| `m_block = tl.max(s, axis=1)` | `[64]` | `axis=1` 是键维度；首轮 `j_start=0` 至少有一个有效键，故 `m_block` 必为有限数 |
| `alpha = tl.exp(m - m_new)` | `[64]` | 首轮 `m = -inf` 得 `exp(-inf) = 0.0`；后续因 `m <= m_new` 得 `alpha ∈ (0, 1]` |
| `p = tl.exp(s - m_new[:, None])` | `[64, 64]` | 广播减法时必须写成 `m_new[:, None]`（形状 `[64, 1]`），与行维度对齐 |
| `tl.sum(p * v[None, :], axis=1)` | `[64]` | `v[None, :]` 沿行广播，第 $j$ 列乘以 $v_j$ 后沿列归约求和，等价于矩阵-向量乘 $P_{\text{blk}} v_{\text{blk}}$ |
| `tl.store(z_ptr + off_q, z, mask=mask_q)` | `[64]` | 第 4 个 Program 仅写出索引 `192..199`，阻止 `200..255` 越界写穿显存 |

---

#### 实现版本 B：SFU 硬件加速 `tl.exp2` + 循环外预缩放版（与 Puzzle 8 / FlashAttention-2 同源）

GPU 的特殊函数单元（SFU）原生执行单指令以 2 为底的指数 `EX2.APPROX.F32`，而自然指数 `tl.exp(x)` 编译后需先做一次乘法 $x \cdot \log_2(e)$ 再调 `EX2`。利用正数标量乘法保序性（$\lambda = \log_2 e \approx 1.44269504 > 0$）：

$$
\tilde{q}_i = \lambda q_i \implies \tilde{s}_{i, j} = \tilde{q}_i k_j = \lambda s_{i, j}, \quad \tilde{m}_i = \max_j \tilde{s}_{i, j} = \lambda m_i, \quad 2^{\tilde{s}_{i,j} - \tilde{m}_i} = e^{s_{i,j} - m_i}
$$

只需在**循环外**把 `q` 乘以一次 `log2_e`，就能把循环内每一次 `exp` 都替换成零额外乘法的 `tl.exp2`：

```python
@triton.jit
def flashatt_kernel(q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr):
    pid_0 = tl.program_id(0)
    off_q = pid_0 * B0 + tl.arange(0, B0)
    mask_q = off_q < N0

    log2_e = 1.44269504
    # 将 log2(e) 融合进循环外的 q（生产 FlashAttention-2 会把 (1/sqrt(d)) * log2(e) 一并乘入）
    q = tl.load(q_ptr + off_q, mask=mask_q, other=0.0) * log2_e

    m = tl.full([B0], -float("inf"), dtype=tl.float32)
    l = tl.zeros([B0], dtype=tl.float32)
    acc = tl.zeros([B0], dtype=tl.float32)

    for j_start in range(0, T, B0):
        off_kv = j_start + tl.arange(0, B0)
        mask_kv = off_kv < T
        k = tl.load(k_ptr + off_kv, mask=mask_kv, other=0.0)
        v = tl.load(v_ptr + off_kv, mask=mask_kv, other=0.0)

        s = q[:, None] * k[None, :]
        s = tl.where(mask_kv[None, :], s, -float("inf"))

        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(s - m_new[:, None])

        l = alpha * l + tl.sum(p, axis=1)
        acc = alpha * acc + tl.sum(p * v[None, :], axis=1)
        m = m_new

    tl.store(z_ptr + off_q, acc / l, mask=mask_q)
```

在 `N0 = 200, T = 200, B0 = 64` 下的数值误差验证：版本 A 与 `flashatt_spec` 最大绝对误差处于机器精度级（FP32 下 $< 10^{-6}$），版本 B 最大绝对误差同样 $< 10^{-6}$，均远低于测试阈值 `atol = 1e-3`。

{% enddetails %}

---

## 五、从 1D 标量 Puzzle 9 跨越到生产级 2D 多头 FlashAttention-2

Puzzle 9 绝不是一个“玩具练习题”——它与生产级大语言模型（LLM）中的 **Triton FlashAttention-2** 具有**完全一对一的算法同构性**。只要把标量乘 `q[:, None] * k[None, :]` 升级为矩阵乘 `tl.dot(q, tl.trans(k))`，把向量累加 `tl.sum(p * v[None, :], axis=1)` 升级为 `tl.dot(p, v)`，再挂上 Batch × Head 并行网格与因果掩码，你就写出了真正跑在 Tensor Core 上的 FlashAttention-2！

### 5.1 逐组件一一映射对照表

| 核心组件 | Triton Puzzle 9（1D 标量注意力） | 生产级 2D 多头 FlashAttention-2 |
| :--- | :--- | :--- |
| **张量形状** | $q \in \mathbb{R}^{N_0},\; k, v \in \mathbb{R}^{T},\; z \in \mathbb{R}^{N_0}$ | $Q, K, V, O \in \mathbb{R}^{B \times H \times N \times d}$（头维 $d \in \{64, 128\}$） |
| **Grid 并行划分** | `(cdiv(N0, B0), 1, 1)` | `(cdiv(N_q, BLOCK_M), B * H, 1)`（查询分块 × 独立注意力头并行） |
| **常驻片上块** | `q: [B0]`，`acc: [B0]`，`m, l: [B0]` | `q: [BLOCK_M, D]`，`acc: [BLOCK_M, D]`，`m, l: [BLOCK_M]` |
| **流式加载块** | `k: [B0]`，`v: [B0]` | `k: [BLOCK_N, D]`，`v: [BLOCK_N, D]` |
| **注意力打分 $S$** | `s = (q * log2_e)[:, None] * k[None, :]` | `s = tl.dot(q, tl.trans(k)) * (sm_scale * log2_e)`（走 **Tensor Core**） |
| **掩码逻辑** | 仅序列尾部越界：`off_kv < T` 置 `-inf` | 尾部越界 + 因果下三角掩码：`off_q[:, None] >= off_kv[None, :]` |
| **状态更新 $(m, l)$** | `alpha = tl.exp2(m - m_new)`，`l = alpha * l + tl.sum(p, axis=1)` | **逐字完全相同！**（`m, l` 依然是长度为 `BLOCK_M` 的 1D FP32 向量） |
| **输出累加 $O$** | `acc = alpha * acc + tl.sum(p * v[None, :], axis=1)` | `acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)`（走 **Tensor Core**） |
| **终态写回** | `z = acc / l` | `o = acc / l[:, None]`（FP32 除完后按需 cast 回 FP16/BF16） |
| **HBM I/O 复杂度** | $O\!\big(N_0 + \frac{N_0 T}{B_0}\big)$ | $O\!\big(\frac{N^2 d^2}{M_{\text{SRAM}}}\big)$（当 $M_{\text{SRAM}} \gg d$ 时比标准 $O(N^2 + Nd)$ 低一个数量级） |

### 5.2 生产级 FlashAttention-2 核心骨架（观察与 Puzzle 9 的同构处）

```python
@triton.jit
def flash_attn_v2_fwd_skeleton(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_bh, stride_n, stride_d,
    N_CTX, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)     # 对应 Puzzle 9 的 pid_0（查询分块索引）
    pid_bh = tl.program_id(1)    # Batch * Head 索引，直接平移基址指针

    base = pid_bh * stride_bh
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    # 1. 加载 Q 块 [BLOCK_M, HEAD_DIM] 并常驻片上（提前融合 sm_scale * log2(e)）
    q_ptrs = Q_ptr + base + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)
    qk_scale = sm_scale * 1.44269504

    # 2. 初始化完全同构的三个 FP32 状态：区别仅在于 acc 扩展为 2D [BLOCK_M, HEAD_DIM]
    m = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # 3. 单层循环流式扫描 K、V（若是 Causal Attention，上界可截断为 (pid_m + 1) * BLOCK_M！）
    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_mask = offs_n[:, None] < N_CTX
        k = tl.load(K_ptr + base + offs_n[:, None] * stride_n + offs_d[None, :] * stride_d, mask=kv_mask, other=0.0)
        v = tl.load(V_ptr + base + offs_n[:, None] * stride_n + offs_d[None, :] * stride_d, mask=kv_mask, other=0.0)

        # 标量外积升级为 Tensor Core GEMM：[BLOCK_M, D] @ [D, BLOCK_N] -> [BLOCK_M, BLOCK_N]
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(offs_n[None, :] < N_CTX, s, -float("inf"))

        # Online Softmax 重缩放（与 Puzzle 9 完全一致！）
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(s - m_new[:, None])

        l = alpha * l + tl.sum(p, axis=1)
        # 注意广播维度：alpha[:, None] 形状 [BLOCK_M, 1] 乘到 [BLOCK_M, HEAD_DIM] 上
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    # 4. 终态归一化写回 O
    o = acc / l[:, None]
    o_ptrs = O_ptr + base + offs_m[:, None] * stride_n + offs_d[None, :] * stride_d
    tl.store(o_ptrs, o.to(O_ptr.dtype.element_ty), mask=offs_m[:, None] < N_CTX)
```

<div markdown="1" class="intuition-box">
<div class="box-label">硬件性能洞察 · 为什么生产 FlashAttention-2 要用 FP16/BF16 输入 + FP32 累加器？</div>

1. **Tensor Core 吞吐倍率**：在 NVIDIA A100 / H100 上，FP16/BF16 Tensor Core 的 `MMA` 峰值算力是 FP32 SIMT FMA 的 $8\times \sim 16\times$。因此 `tl.dot(q, tl.trans(k))` 与 `tl.dot(p.to(v.dtype), v)` 会把操作数保持在 FP16/BF16，但内部累加器（`s` 与 `acc`）以及在线状态（`m`, `l`）**必须保持 FP32**，防止长序列累加舍入误差及 `exp2` 精度损失。
2. **外层并行 `Q`、内层流式 `K/V` 的 Warp 调度优势**：相比 FlashAttention-1 把 `K/V` 放外循环、`Q` 放内循环（导致每个 `Q` 块被反复读写回 HBM 累加），FlashAttention-2 改为**每个 Thread Block（Program）独占一个 `Q` 块、循环扫描 `K/V`**——这与我们 Puzzle 9 用 `pid_0` 并行划分 `q`、内层循环扫 `k/v` 的数据流完全一致！结果是 `acc` 终生驻留片上寄存器，零原子加（Atomic Add），零中间 HBM 写回。
3. **块尺寸 `B0`（`BLOCK_M / BLOCK_N`）的 SRAM 与寄存器权衡**：块越大，每个 `k/v` 块被 `B0` 个查询复用的倍率越高，HBM 流量按 $1/B_0$ 下降；但片上暂存矩阵 `s`、`p` 的大小按 $B_0^2$ 二次方增长。一旦超过 SM 的寄存器文件（64K 32-bit 寄存器/SM）或 Shared Memory 容量，就会触发 **Register Spilling（寄存器溢出到本地显存）** 或导致并行驻留块数（Occupancy）骤降，性能反而断崖式下跌。

</div>

---

## 六、常见踩坑与交互排错练习

以下三道排错题均来自编写 FlashAttention 内核时最高频的真实 Bug。请先独立推演错误现象与数学后果，再展开验证。

{% details 排错练习 1：加载 k 时已经写了 other=0.0，如果漏掉 s = tl.where(mask_kv[None, :], s, -float('inf')) 会发生什么？ %}

#### 错误代码片段

```python
k = tl.load(k_ptr + off_kv, mask=mask_kv, other=0.0)
v = tl.load(v_ptr + off_kv, mask=mask_kv, other=0.0)
s = q[:, None] * k[None, :]
# BUG：缺少 s = tl.where(mask_kv[None, :], s, -float("inf")) !
```

#### 症状与定量数学剖析

这段代码**既不会越界崩溃，也不会输出 `NaN`**，但 `test()` 的 `torch.allclose` 必然失败，且所有输出元素 $z_i$ 都会被系统性地**向 0 压缩约 $22\%$**！

原因如下（代入本题精确参数 `T = 200, B0 = 64`）：

1. 第 4 轮迭代（`j_start = 192`）覆盖索引 `192..255`，其中后 **$256 - 200 = 56$ 列越界**。
2. 由于 `k` 越界填充为 `0.0`，这 56 列的得分变成 $s_{i, j} = q_i \cdot 0 = 0.0$。
3. **第一重灾难（分母膨胀）**：因为 `test()` 生成的 $q_i, k_j \in [-0.5, 0.5)$，所有有效得分都在 $[-0.25, 0.25]$ 附近，于是越界槽位上的指数权重为：

$$
p_{i, j} = \exp(0.0 - m_i) \approx \exp(0) = 1.0 \quad (\text{而非 } 0.0!)
$$

这 56 个幽灵槽位白白给分母 $l_i$ 增加了约 $56 \cdot \exp(-m_i)$ 的额外权重；而分子 `acc` 因为对应位置 `v = 0.0`，乘积 $p_{i, j} \cdot 0 = 0$ 并未增加！
4. **第二重灾难（最大值污染）**：如果某一行查询的所有有效得分碰巧全为负数（例如 $q_i \approx 0.4$ 而所有 $k_j < 0$），这 56 个 `0.0` 还会把行最大值 $m_i$ 错误地抬高到 $0.0$！
5. **最终量化后果**：在 `T = 200, B0 = 64` 的默认测试分布下，有效分母与错误分母之比约为：

$$
\frac{z_{\text{bug}}}{z_{\text{spec}}} \approx \frac{200}{200 + 56} = \frac{200}{256} = 0.78125
$$

**核心铁律**：在任何带 Mask 的 Softmax / FlashAttention 中，加法归约（`sum` / `v` 加载）的越界中性元是 `0.0`，而 **Softmax 指数前的 Logit 越界中性元永远是 `-float("inf")`**（因为 $\exp(-\infty) = 0$）。

{% enddetails %}

{% details 排错练习 2：为什么 m 初始化为 -float('inf') 在本题完全安全，但在带因果/稀疏掩码的通用 FlashAttention 中可能触发 NaN？ %}

#### 现象追踪（IEEE-754 浮点语义陷阱）

假设我们把 Puzzle 9 改造成支持任意布尔掩码（如滑动窗口注意力或自定义稀疏掩码），使得某一行 $i$ 在某个分块 $\mathcal{B}_t$ 里**全部 $B_0$ 列都被掩码置为 `-float("inf")`**。

如果这恰好发生在**首个分块（$t = 1$）**，或者前 $t$ 块全被屏蔽：
- 此时进入迭代时 $m = -\infty$，且当前块局部最大值 $m_{\text{block}} = \max(-\infty, \dots, -\infty) = -\infty$；
- 于是 $m_{\text{new}} = \max(-\infty, -\infty) = -\infty$；
- 接下来计算重缩放因子与指数权重时：

$$
\alpha = \exp\!\big(m - m_{\text{new}}\big) = \exp\!\big((-\infty) - (-\infty)\big) = \exp(\text{NaN}) = \text{NaN}
$$

$$
p_{i, j} = \exp\!\big((-\infty) - (-\infty)\big) = \text{NaN}
$$

一旦 `l` 或 `acc` 沾上哪怕一个 `NaN`，即便后续分块出现大量合法的有限键，整个查询行的输出也会永久变成 `NaN`！

#### 为什么本题不会触发，以及生产级修复方案

- **本题安全原因**：Puzzle 9 无稀疏/因果掩码，且首块 `j_start = 0` 在 $T = 200 \ge 1$ 时包含 64 个全部有效的键，因此第 1 轮迭代 `m_block` 必定为有限实数，`m_new` 从第 1 轮起就永远严格大于 $-\infty$，之后永远不会出现 $(-\infty) - (-\infty)$。
- **生产级防御方案（二选一）**：
  1. **Causal Attention 跳过全掩码块**：循环上界直接写为 `for start_n in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):`，对角线块至少包含主对角元素 `i == j` 有效，首块（`start_n = 0`）所有行都至少能看到第 0 列，天然规避全 `-inf` 块；
  2. **通用任意稀疏掩码安全守卫**：用 `tl.where` 保护全屏蔽块（或使用有限极小哨兵值）：

```python
m_new = tl.maximum(m, m_block)
# 若整行截至当前仍无任何有效键（m_new == -inf），强行令 alpha=0, p=0 防止 (-inf) - (-inf) = NaN
valid_row = m_new > -float("inf")
alpha = tl.where(valid_row, tl.exp(m - m_new), 0.0)
p = tl.where(valid_row[:, None], tl.exp(s - m_new[:, None]), 0.0)
```

{% enddetails %}

{% details 排错练习 3：以下三个极易手滑的编码错误，分别会导致什么错误结果？ %}

请依次诊断下面三行常见误写：

1. **误写 A（归约轴写反）**：把 `m_block = tl.max(s, axis=1)` 和 `tl.sum(p, axis=1)` 写成 `axis=0`。
2. **误写 B（漏乘 `alpha` 到 `acc`）**：写了 `l = alpha * l + tl.sum(p, axis=1)`，但 `acc` 写成 `acc = acc + tl.sum(p * v[None, :], axis=1)`。
3. **误写 C（忘记对 `v` 传入 `other=0.0`）**：写成 `v = tl.load(v_ptr + off_kv, mask=mask_kv)`（在旧版 Triton 或特定后端中未指定 `other`）。

#### 诊断解析

- **误写 A（`axis=0` vs `axis=1`）**：
  在 `s = q[:, None] * k[None, :]` 中，第 0 维（行）是查询索引 $i$，第 1 维（列）是键索引 $j$。`axis=0` 会把不同查询 $q_0, \dots, q_{63}$ 混在一起归约，算出每个键在 64 个查询里的最大值，完全违背逐行 Softmax 语义；更隐蔽的是，因为 `s` 是方阵 `[B0, B0]`，`axis=0` 和 `axis=1` 的输出形状**都是 `[B0]`**，不会触发任何编译或形状报错，只能靠数值测试发现！
- **误写 B（漏掉 `alpha * acc`）**：
  只要第 $t$ 块出现了新的行最大值 $m_i^{(t)} > m_i^{(t-1)}$，历史分母 $l_i^{(t-1)}$ 被乘以 $\alpha < 1$ 缩小到了新基准 $\exp(\cdot - m_i^{(t)})$，但历史分子 $o_i^{(t-1)}$ 仍停留在旧基准 $\exp(\cdot - m_i^{(t-1)})$ 上（比正确值大了 $1/\alpha = \exp(m_i^{(t)} - m_i^{(t-1)})$ 倍）。结果是早出现的分块权重被指数级夸大，最终输出严重偏离参考值。**口诀：`l` 和 `acc` 必须始终共享完全相同的重缩放因子 `alpha`**。
- **误写 C（省略 `v` 的 `other=0.0`）**：
  虽然我们已经在 `s` 上把越界列置为 `-inf` 使 `p = 0.0`，但如果未显式指定 `other=0.0`，在部分 Triton 后端或未初始化寄存器中，被掩码屏蔽的 `v` 槽位可能残留未定义比特模式（例如恰巧对应 `NaN` 或 `Inf`）。按照 IEEE-754 规则，`0.0 * Inf = NaN`、`0.0 * NaN = NaN`！显式写 `other=0.0` 零额外硬件开销，却能彻底封死这一隐蔽数值炸弹。

{% enddetails %}

---

## 七、本章要点小结

<div markdown="1" class="takeaway">

1. **融合本质**：Simple FlashAttention 通过 `pid_0` 并行切分查询 `q`，并用单层 `for` 循环流式拉取 `k`、`v`，将 $N_0 \times T$ 的注意力矩阵完全消解在片上 `[B0, B0]` 寄存器块中，HBM 中间内存占用降为 $0$。
2. **三态不变式**：全程只需维护长度为 `B0` 的 FP32 三元组 $(m, l, o)$；每遇到更大最大值时用同一个标量因子 $\alpha = \exp(m_{\text{old}} - m_{\text{new}}) \in [0, 1]$ 同步重缩放 $l$ 与 $o$，循环结束后仅做一次 $z = o / l$（即 FlashAttention-2 的延迟归一化范式）。
3. **掩码中性元纪律**：`k` / `v` 越界加载用 `other=0.0`，而注意力得分 `s` 在送入 `max` 与 `exp` 前必须用 `tl.where(mask_kv[None, :], s, -float("inf"))` 屏蔽，否则越界槽位会以 $\exp(0 - m)$ 污染 Softmax 分母。
4. **直通生产 FlashAttention-2**：把 `q[:, None] * k[None, :]` 与 `tl.sum(p * v[None, :], axis=1)` 分别替换为 `tl.dot(q, tl.trans(k))` 与 `tl.dot(p.to(v.dtype), v)`，并将 `sm_scale * log2_e` 融合到 `tl.exp2`，即可无缝过渡到现代 GPU Tensor Core 上运行的生产级 FlashAttention-2。

</div>
