---
title: Triton Puzzle 8：Long Softmax（长序列分块与 Online Softmax）
---

本节实现面向超长序列的分块 **Softmax** 核函数：对形状为 $(N_0, T) = (4, 200)$ 的批次 Logits 矩阵沿序列维 $T$ 计算数值稳定的概率分布，输出同形状张量 $z \in \mathbb{R}^{N_0 \times T}$。当序列长度 $T$ 超出单块容量 $B_1$ 时，单个 Program 实例必须以步长 $B_1$ 循环扫描整行；本题先建立 **Safe Softmax**（减最大值防溢出）与 `tl.exp2` 换底映射，再进一步将 **3-Pass** 循环压缩为 **2-Pass Online Softmax**，为下一节 [Triton Puzzle 9：Simple FlashAttention](../triton-p09-flashattn/) 的单循环在线重缩放奠定代数基础。

## 题目规格与张量布局

给定批次 Logits 矩阵 $x \in \mathbb{R}^{N_0 \times T}$，核函数需对每一行 $i \in \{1, \dots, N_0\}$ 独立计算长度为 $T$ 的 Softmax：

$$z_{i, j} = \operatorname{softmax}(x_{i, 1}, \dots, x_{i, T})_j = \frac{\exp(x_{i, j} - m_i)}{\sum_{k=1}^{T} \exp(x_{i, k} - m_i)}, \quad m_i = \max_{1 \le k \le T} x_{i, k}$$

> 注：上游原题采用 1-based 数学记号 $z_{i, j} = \text{softmax}(x_{i,1} \ldots x_{i, T}) \text{ for } i = 1 \ldots N_0$；在 PyTorch 与 Triton 零基行主序（Row-Major）显存布局中，行索引为 $i \in \{0, \dots, N_0 - 1\}$，列索引为 $j \in \{0, \dots, T - 1\}$，元素 $(i, j)$ 的线性偏移为 $i \cdot T + j$。

本题仅使用单个 Program ID 轴（沿批次维 `N0` 并行），块宽 `B0` 控制每个 Program 负责的行数，块宽 `B1 < T` 控制沿序列维 `T` 的分块循环步长。完整规格与评测配置如下表：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入张量 `x`** | `Float32[Tensor, "4 200"]` | 由 `test()` 按 `torch.rand(4, 200) - 0.5` 生成，行主序连续存储 |
| **输出张量 `z`** | `Float32[Tensor, "4 200"]` | 与 `x` 形状完全相同的输出缓冲区，每行元素和为 $1$ |
| **参考规范 `softmax_spec`** | 减行最大值 → `exp()` → 除以行和 | 标准数值稳定 Safe Softmax |
| **尺寸参数 `nelem`** | `{"N0": 4, "N1": 32, "T": 200}` | 批大小 $N_0 = 4$，序列长度 $T = 200$；`N1 = 32` 仅用于向 `test()` 触发 `B1` 维度 |
| **分块参数 `B`** | `{"B0": 1, "B1": 32}` | 每 Program 处理 $B_0 = 1$ 行，每次循环加载 $B_1 = 32$ 列 |
| **启动网格 `grid`** | `(4, 1, 1)` | $\text{cdiv}(4, 1) = 4$，$\text{cdiv}(32, 32) = 1$，共启动 $4$ 个独立 Program |
| **单行分块迭代次数** | $\lceil T / B_1 \rceil = \lceil 200 / 32 \rceil = 7$ | 前 $6$ 块满载 $32$ 元素，第 $7$ 块有效 $8$ 元素、尾部 $24$ 槽位需掩码屏蔽 |
| **指数加速约束** | `tl.exp2` + `log2_e = 1.44269504` | 利用 $\exp(u) = 2^{\log_2(e) \cdot u}$ 映射至 GPU SFU 原生 `EX2` 指令 |
| **进阶循环优化** | 3 Loops → 2 Loops | 通过指数平移重缩放将最大值归约与分母累加合并为单次扫描 |

![Triton Puzzle 8 (Long Softmax) 块级数据流示意图：左侧浅蓝色矩阵 x 与右侧浅绿色矩阵 z 具有相同的二维分块结构，每一行由同一个 Program 实例（编号 1、2、3）负责，首个分块为实线边框、后续分块为虚线边框，表示每个 Program 沿序列维 T 以步长 B1 循环迭代读取 x 并在完成归一化后逐块写回 z](/assets/images/triton/triton_puzzle_8_long_softmax_c35_0.png)

将示意图与前一节 [Triton Puzzle 7：Long Sum](../triton-p07-long-sum/) 对照，可以立即抓住结构差异：

- **同构分块并行**：输入 `x` 与输出 `z` 按行划分给不同 Program 实例（图中编号 `1`、`2`、`3` 对应不同的 `pid_0`），每行内的实线块与虚线块代表同一 Program 在 `for` 循环中依次滑过的长度为 `B1` 的序列切片。
- **输入输出同形状导致二次访问**：Puzzle 7 的输出是标量向量 `z[i]`，单次循环累加完即可直接写回；而本题输出 `z[i, j]` 保留了完整的序列维 `T`，但每个元素的归一化分母 $\ell_i$ 直到扫描完最后一个切片才最终确定，因此当 $T > B_1$ 且整行无法常驻寄存器时，必须执行**多趟**（Multi-Pass）显存扫描。

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 36）中 Puzzle 8 的完整起始代码与评测入口：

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

test(softmax_kernel, softmax_spec, B={"B0": 1, "B1":32},
     nelem={"N0": 4, "N1": 32, "T": 200})
```

<div class="intuition-box">
<div class="box-label">评测框架细节：为什么签名和 nelem 里多出一个未使用的 N1 = 32？</div>

观察上游 `test()` 函数的网格推导逻辑：

```python
grid = lambda meta: (
    triton.cdiv(nelem["N0"], meta["B0"]),
    triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
    triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
)
```

本题沿序列维 `T` 不应拆成多个并行 Program（跨 Program 归约最大值和分母需要全局同步与原子开销），而应由单个 Program 在内部用 `for` 循环顺序扫描。将 `N1` 设为与 `B1` 相等的 `32`，一方面保证 `grid[1] = cdiv(32, 32) = 1`（第 1 轴退化为单块），另一方面把编译期常量 `B1 = 32` 传入核函数作为内层分块宽度。因此核函数体内只需使用 `N0`、`T`、`B0`、`B1`，无需读取 `N1`。

</div>

## 数值稳定性、硬件指令与 2-Pass Online Softmax 推导

### 1. 为什么必须减最大值与使用 `tl.exp2`

直接按数学定义计算 $\frac{\exp(x_{i, j})}{\sum_k \exp(x_{i, k})}$ 在 IEEE-754 有限精度浮点下极易发生**上溢**（Overflow）并产生 `Inf / Inf = NaN`：

- **FP16 上溢阈值**：最大有限值为 $(2 - 2^{-10}) \times 2^{15} = 65504$，只要某个 logit 满足 $x_{i, j} > \ln(65504) \approx 11.09$，`exp(x)` 即溢出为 `Inf`。
- **FP32 上溢阈值**：最大有限值为 $(2 - 2^{-23}) \times 2^{127} \approx 3.4028 \times 10^{38}$，当 $x_{i, j} > \ln(3.4028 \times 10^{38}) \approx 88.72$ 时，`exp(x)` 同样溢出为 `Inf`。

利用指数平移不变性，对分子分母同乘 $\exp(-m_i)$（其中 $m_i = \max_k x_{i, k}$）：

$$\frac{\exp(x_{i, j})}{\sum_{k=1}^{T} \exp(x_{i, k})} = \frac{\exp(x_{i, j}) \cdot \exp(-m_i)}{\sum_{k=1}^{T} \exp(x_{i, k}) \cdot \exp(-m_i)} = \frac{\exp(x_{i, j} - m_i)}{\sum_{k=1}^{T} \exp(x_{i, k} - m_i)}$$

变换后所有指数输入满足 $x_{i, k} - m_i \le 0$，因此每一项严格落在 $(0, 1]$ 区间内，**彻底杜绝上溢**；同时至少存在一个索引 $k^*$ 使 $x_{i, k^*} - m_i = 0$，确保分母 $\ell_i \ge \exp(0) = 1$，**彻底杜绝分母下溢除零**。

在硬件执行层面，GPU 流多处理器（SM）中的特殊函数单元（SFU）原生提供的是以 $2$ 为底的快速指数指令 `EX2.APPROX.F32`（因为 IEEE-754 浮点数本身以 $2$ 为底编码，整数部分直接映射为阶码移位，只需对小数部分做查表插值）。对任意实数 $u$，令 $y = e^u$ 并两边取 $\log_2$：

$$\log_2 y = \log_2(e^u) = u \cdot \log_2 e \implies \exp(u) = 2^{\log_2(e) \cdot u}$$

其中常数 $\log_2 e = \frac{1}{\ln 2} \approx 1.4426950408889634$，单精度截断即起始代码中预设的 `log2_e = 1.44269504`。在 Triton 中显式调用 `tl.exp2(log2_e * (x - m))` 可直接生成硬件 `EX2` 指令，避免额外的自然底数换算开销。

### 2. 从 3-Pass 到 2-Pass：Online Softmax 完整代数推导

将序列 $x_{i, 0 \dots T-1}$ 按步长 $B_1$ 切分为 $K = \lceil T / B_1 \rceil$ 个互不相交的分块 $\mathcal{I}_1, \mathcal{I}_2, \dots, \mathcal{I}_K$（本题 $K = \lceil 200 / 32 \rceil = 7$）。

- **3-Pass Safe Softmax**（朴素三循环）：
  1. 第 1 遍读取 `x`：逐块更新全局行最大值 $m_i = \max_{t=1}^{K} \max_{k \in \mathcal{I}_t} x_{i, k}$；
  2. 第 2 遍读取 `x`：利用已确定的 $m_i$，逐块累加分母 $\ell_i = \sum_{t=1}^{K} \sum_{k \in \mathcal{I}_t} \exp(x_{i, k} - m_i)$；
  3. 第 3 遍读取 `x` 并写回 `z`：逐块计算 $z_{i, j} = \exp(x_{i, j} - m_i) / \ell_i$。

为什么必须读第 2 遍 `x`？因为第 1 遍扫描到分块 $\mathcal{I}_t$ 时，还不知道后面分块是否会出现更大的最大值。但上游提示给出了核心恒等式：

$$\exp(x_i - m) = \exp\!\left(x_i - \frac{m}{2} - \frac{m}{2}\right) = \frac{\exp(x_i - m/2)}{\exp(m/2)}$$

这揭示了指数函数的**乘法重缩放性质**：当最大值基准发生更新时，已累加的旧指数和无需重算，只需整体乘以一个标量修正因子即可无缝对齐到新基准。下面将其严格推广到任意相邻分块迭代 $t - 1 \to t$。

<div class="formula-card">
<div class="box-label">数学推导：Online Softmax 递推公式、基准重缩放与数值有界性证明</div>

**1. 状态定义与边界初值**

记前 $t$ 个分块的并集为 $\mathcal{U}_t = \bigcup_{r=1}^{t} \mathcal{I}_r$，定义截至第 $t$ 块的局部最大值与局部归一化分母：

$$m^{(t)} = \max_{k \in \mathcal{U}_t} x_k, \qquad \ell^{(t)} = \sum_{k \in \mathcal{U}_t} \exp\!\left(x_k - m^{(t)}\right)$$

初始状态（空集 $\mathcal{U}_0 = \varnothing$）置为：

$$m^{(0)} = -\infty, \qquad \ell^{(0)} = 0$$

**2. 局部最大值的结合律更新**

读入第 $t$ 块 $\mathcal{I}_t$ 后，先求块内最大值 $m_{\text{tile}}^{(t)} = \max_{k \in \mathcal{I}_t} x_k$，由 $\max$ 的结合律得：

$$m^{(t)} = \max\!\left(m^{(t-1)},\; m_{\text{tile}}^{(t)}\right)$$

**3. 归一化分母的在线重缩放推导**

将 $\ell^{(t)}$ 按历史集合 $\mathcal{U}_{t-1}$ 与当前分块 $\mathcal{I}_t$ 拆分为两项：

$$\ell^{(t)} = \sum_{k \in \mathcal{U}_{t-1}} \exp\!\left(x_k - m^{(t)}\right) + \sum_{k \in \mathcal{I}_t} \exp\!\left(x_k - m^{(t)}\right)$$

对第一项中的每个指数进行加减配项，插入上一轮基准 $m^{(t-1)}$：

$$\begin{aligned}
\exp\!\left(x_k - m^{(t)}\right)
&= \exp\!\left(\bigl(x_k - m^{(t-1)}\bigr) - \bigl(m^{(t)} - m^{(t-1)}\bigr)\right) \\
&= \frac{\exp\!\left(x_k - m^{(t-1)}\right)}{\exp\!\left(m^{(t)} - m^{(t-1)}\right)} \\
&= \exp\!\left(x_k - m^{(t-1)}\right) \cdot \exp\!\left(m^{(t-1)} - m^{(t)}\right)
\end{aligned}$$

因子 $\alpha^{(t)} \triangleq \exp\!\left(m^{(t-1)} - m^{(t)}\right)$ 与求和哑指标 $k$ 无关，可直接提取到求和号外：

$$\begin{aligned}
\sum_{k \in \mathcal{U}_{t-1}} \exp\!\left(x_k - m^{(t)}\right)
&= \exp\!\left(m^{(t-1)} - m^{(t)}\right) \sum_{k \in \mathcal{U}_{t-1}} \exp\!\left(x_k - m^{(t-1)}\right) \\
&= \ell^{(t-1)} \cdot \exp\!\left(m^{(t-1)} - m^{(t)}\right)
\end{aligned}$$

代回即得完整的 **Online Softmax 递推关系**（Milakov & Gimelshein, 2018）：

$$\ell^{(t)} = \ell^{(t-1)} \cdot \exp\!\left(m^{(t-1)} - m^{(t)}\right) + \sum_{k \in \mathcal{I}_t} \exp\!\left(x_k - m^{(t)}\right)$$

代入换底公式 $\exp(u) = 2^{\log_2(e) \cdot u}$，得到 Triton 实现采用的 `exp2` 递推形式：

$$\ell^{(t)} = \ell^{(t-1)} \cdot 2^{\log_2(e)\cdot\left(m^{(t-1)} - m^{(t)}\right)} + \sum_{k \in \mathcal{I}_t} 2^{\log_2(e)\cdot\left(x_k - m^{(t)}\right)}$$

**4. 归纳正确性与全程无溢出界**

- **有界性**：因为 $m^{(t)} = \max(m^{(t-1)}, m_{\text{tile}}^{(t)}) \ge m^{(t-1)}$，必有 $m^{(t-1)} - m^{(t)} \le 0$，从而重缩放系数 $\alpha^{(t)} \in [0, 1]$（当 $m^{(t-1)} = -\infty$ 且 $m^{(t)}$ 有限时 $\alpha^{(1)} = 0$，保证 $\ell^{(0)} \cdot \alpha^{(1)} = 0$）；对所有 $k \in \mathcal{I}_t$ 同样有 $x_k - m^{(t)} \le 0$，因此块内各项满足 $2^{\log_2(e)(x_k - m^{(t)})} \in (0, 1]$。
- **终态等价性**：迭代完全部 $K$ 个分块后，$\mathcal{U}_K = \{0, 1, \dots, T - 1\}$，故 $m^{(K)} = m_i$ 且 $\ell^{(K)} = \sum_{k=0}^{T-1} \exp(x_{i,k} - m_i) \in [1, T]$，与全局两遍扫描结果数学严格等价。

</div>

### 3. 2D 指针寻址、掩码填充值与 HBM 显存带宽分析

在每个 Program（编号 `pid_0`）内，第 `start_j` 次循环访问的是输入矩阵的 $(B_0 \times B_1)$ 二维切片：

- **批次行偏移**：`batch_offs = pid_0 * B0 + tl.arange(0, B0)`，形状 `(B0,)`，行掩码 `batch_mask = batch_offs < N0`。
- **序列列偏移**：`col_offs = start_j + tl.arange(0, B1)`，形状 `(B1,)`，列掩码 `col_mask = col_offs < T`。
- **2D 行主序线性偏移与联合掩码**：
  $$\text{offs}_{r, c} = \text{batch\_offs}_r \cdot T + \text{col\_offs}_c, \qquad \text{mask}_{r, c} = (\text{batch\_offs}_r < N_0) \land (\text{col\_offs}_c < T)$$
- **越界填充值必须为 $-\infty$**：在最后一块 `start_j = 192` 中，`col_offs = [192, ..., 223]` 有 $24$ 个越界槽位（$j \ge 200$）。若 `tl.load` 误设 `other=0.0`，会产生双重数值污染：
  1. 当该行所有真实 logit 均为负数时，`tl.max` 会被虚假的 `0.0` 覆盖，导致最大值错误；
  2. 即使最大值正确，越界槽位仍会贡献 $\exp(0.0 - m_i) > 0$ 到分母 $\ell_i$ 中，使整行概率和严格小于 $1$。

  将 `other=-float("inf")` 传入 `tl.load` 后，$-\infty$ 既是 $\max$ 运算的单位元（$\max(a, -\infty) = a$），又满足 $\exp(-\infty - m_i) = 0$，自动作为求和的零元被消除。

**HBM 访存流量对比**（以 FP32、每元素 $4\text{ B}$、矩阵规模 $N_0 \times T$ 计）：

| 算法变体 | 读取 `x` 次数 | 写回 `z` 次数 | HBM 总流量 | `x` 读取开销降幅 | 适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **3-Pass Safe Softmax** | $3$ 次 | $1$ 次 | $16 N_0 T\text{ B}$ | 基准 | 教学对照、逻辑最直观 |
| **2-Pass Online Softmax（本题进阶）** | $2$ 次 | $1$ 次 | $12 N_0 T\text{ B}$ | **减少 33.3%**（总流量 **-25%**） | 长序列独立 Softmax（$T > B_1$） |
| **1-Pass Fused Online Softmax** | $1$ 次 | 仅写加权输出 | $O(N_0 d)$ 写回 | 消除二次重读 | 下游直接归约（如 [Puzzle 9：FlashAttention](../triton-p09-flashattn/)） |

> 注：当独立输出整个 $z \in \mathbb{R}^{N_0 \times T}$ 且整行无法全部缓存于片上寄存器 / SRAM 时，**2-Pass 是信息论下界**——因为在看到最后一个分块前无法确定最终的 $m_i$ 与 $\ell_i$，只能在第 2 遍重读 `x` 并逐块归一化写回 `z`。

### 交互实验：朴素 Softmax 溢出临界点 vs Online 重缩放

拖动下方控件中的 `输入 Logit 峰值 scale` 滑块（范围 `1` 至 `120`），观察不同精度下朴素 `exp(x)` 的溢出崩塌与 Online Softmax 的数值不变性：

- **实验 1（双精度安全区）**：将 `scale` 调至 `8`（$\le 11$）。FP16 与 FP32 的朴素 `exp(s)` 均保持有限值，与 Online 版本结果一致。
- **实验 2（跨越 FP16 悬崖）**：将 `scale` 从 `11` 推至 `12`（跨过 $\ln(65504) \approx 11.09$）。FP16 朴素 `exp(s)` 立刻变为 `Inf → NaN`，而 FP32 仍维持有限指数；在大模型混合精度训练中，这就是注意力分数未做减最大值即崩塌的直接原因。
- **实验 3（跨越 FP32 悬崖）**：将 `scale` 从 `88` 推至 `89`（跨过 $\ln(3.40 \times 10^{38}) \approx 88.72$）。此时 FP32 朴素 `exp(s)` 也溢出为 `Inf → NaN`，但 `Online exp(x - m_new)` 始终锁定在 `1.000 (永不溢出)`，精确主分量概率稳定保持 `0.8808`。

<div data-widget="pz-online-softmax"></div>

## 参考题解与逐行剖析

在展开参考代码之前，可以先在草稿纸上独立写出 2-Pass 核函数的第 1 遍循环：确认 `x_max` 与 `l` 的初值、形状，以及 `alpha` 在首块（`x_max == -inf`）和全掩码行（`batch_mask == False`）下的无 `NaN` 行为。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 方案 A（推荐）：2-Pass Online Softmax 参考实现

```python
@triton.jit
def softmax_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    log2_e = 1.44269504

    # 1. 构造当前 Program 负责的批次行偏移与有效行掩码，形状均为 (B0,)
    batch_offs = pid_0 * B0 + tl.arange(0, B0)
    batch_mask = batch_offs < N0

    # 2. 初始化在线统计量：行最大值 x_max = -inf，归一化分母 l = 0.0
    x_max = tl.full((B0,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((B0,), dtype=tl.float32)

    # 3. Pass 1（融合在线扫描）：单遍遍历 T，同时求得全局 x_max 与重缩放分母 l
    for start_j in range(0, T, B1):
        col_offs = start_j + tl.arange(0, B1)
        mask = batch_mask[:, None] & (col_offs[None, :] < T)
        offs = batch_offs[:, None] * T + col_offs[None, :]
        # 越界槽位填 -inf：对 tl.max 为单位元，对 exp2 为零元
        x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))

        tile_max = tl.max(x, axis=1)
        new_max = tl.maximum(x_max, tile_max)
        # 基准未变（含全掩码行 -inf == -inf）时直接取 1.0，避免 (-inf) - (-inf) 产生 NaN
        alpha = tl.where(x_max == new_max, 1.0, tl.exp2(log2_e * (x_max - new_max)))
        # 对有效槽位计算 2^(log2_e * (x - new_max))，掩码外显式归零
        tile_exp = tl.where(mask, tl.exp2(log2_e * (x - new_max[:, None])), 0.0)

        l = l * alpha + tl.sum(tile_exp, axis=1)
        x_max = new_max

    # 4. Pass 2（归一化回写）：利用最终 x_max 与 l 逐块计算并写回 z
    for start_j in range(0, T, B1):
        col_offs = start_j + tl.arange(0, B1)
        mask = batch_mask[:, None] & (col_offs[None, :] < T)
        offs = batch_offs[:, None] * T + col_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))

        z = tl.exp2(log2_e * (x - x_max[:, None])) / l[:, None]
        tl.store(z_ptr + offs, z, mask=mask)
```

### 逐行张量形状、Triton IR 与数值轨迹剖析

以评测默认配置 `N0 = 4, N1 = 32, T = 200, B0 = 1, B1 = 32` 启动 `grid = (4, 1, 1)`，任一 Program（例如 `pid_0 = 2` 负责矩阵第 2 行）内部各变量的静态形状与运行时行为如下：

| 代码语句 | 变量形状 | 数据类型 | 底层语义与边界保障 |
| :--- | :--- | :--- | :--- |
| `batch_offs = pid_0 * B0 + tl.arange(0, B0)` | `(1,)` | `int32` | 通用化写法同时兼容 `B0 = 1` 与 `B0 > 1` 的多行批处理 |
| `x_max = tl.full((B0,), -float("inf"), ...)` | `(1,)` | `float32` | 驻留于片上寄存器，避免把 `0.0` 当初值导致全负 logit 行出错 |
| `offs = batch_offs[:, None] * T + col_offs[None, :]` | `(1, 32)` | `int32` | 行步长为 `T = 200`，列步长为 `1`，沿列维连续访问触发 128 B 合并访存 |
| `x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))` | `(1, 32)` | `float32` | 末块 `start_j = 192` 中索引 `200..223` 置为 `-inf`，不触碰非法显存 |
| `tile_max = tl.max(x, axis=1)` | `(1,)` | `float32` | 沿列轴（`axis=1`）执行块内 Warp 级归约最大值 |
| `alpha = tl.where(x_max == new_max, 1.0, ...)` | `(1,)` | `float32` | 首块 `x_max = -inf < new_max` 得 `exp2(-inf) = 0.0`；全掩码行 `-inf == -inf` 得 `1.0`，零 `NaN` |
| `tile_exp = tl.where(mask, tl.exp2(...), 0.0)` | `(1, 32)` | `float32` | `new_max[:, None]` 升维至 `(1, 1)` 与 `(1, 32)` 广播相减，再送入 SFU `EX2` |
| `l = l * alpha + tl.sum(tile_exp, axis=1)` | `(1,)` | `float32` | 先按 $\alpha \in [0, 1]$ 将历史分母重缩放至 `new_max` 基准，再叠加当前块指数和 |
| `z = tl.exp2(log2_e * (x - x_max[:, None])) / l[:, None]` | `(1, 32)` | `float32` | Pass 2 使用最终全局 `x_max` 与 `l`，对每个分块执行一次 `EX2` 与一次除法 |
| `tl.store(z_ptr + offs, z, mask=mask)` | 无返回值 | `void` | 仅向 `batch_offs < N0` 且 `col_offs < T` 的合法槽位写回概率分布 |

### 方案 B（对照）：3-Pass Safe Softmax 基线实现

为方便对照理解 Online 重缩放省去的第 2 遍显存扫描，下面给出等价的 3 循环基线写法（两者数值误差在 FP32 舍入级 $< 10^{-6}$，均可通过 `test()`）：

```python
@triton.jit
def softmax_3pass_kernel(x_ptr, z_ptr, N0, N1, T, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    log2_e = 1.44269504
    batch_offs = pid_0 * B0 + tl.arange(0, B0)
    batch_mask = batch_offs < N0

    # Loop 1: 求全局行最大值 x_max
    x_max = tl.full((B0,), -float("inf"), dtype=tl.float32)
    for start_j in range(0, T, B1):
        col_offs = start_j + tl.arange(0, B1)
        mask = batch_mask[:, None] & (col_offs[None, :] < T)
        offs = batch_offs[:, None] * T + col_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
        x_max = tl.maximum(x_max, tl.max(x, axis=1))

    # Loop 2: 固定 x_max，累加归一化分母 l
    l = tl.zeros((B0,), dtype=tl.float32)
    for start_j in range(0, T, B1):
        col_offs = start_j + tl.arange(0, B1)
        mask = batch_mask[:, None] & (col_offs[None, :] < T)
        offs = batch_offs[:, None] * T + col_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
        tile_exp = tl.where(mask, tl.exp2(log2_e * (x - x_max[:, None])), 0.0)
        l += tl.sum(tile_exp, axis=1)

    # Loop 3: 计算最终概率并写回 z
    for start_j in range(0, T, B1):
        col_offs = start_j + tl.arange(0, B1)
        mask = batch_mask[:, None] & (col_offs[None, :] < T)
        offs = batch_offs[:, None] * T + col_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
        z = tl.exp2(log2_e * (x - x_max[:, None])) / l[:, None]
        tl.store(z_ptr + offs, z, mask=mask)
```

</details>

## 常见错误与工程陷阱

在实现长序列分块 Softmax 时，以下 7 类 Bug 覆盖了 95% 以上的测试失败与数值异常：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **越界 `other` 误填 `0.0`** | `tl.load(..., mask=mask, other=0.0)` | 末块 $24$ 个越界槽位变为 `0.0`：全负行会污染 `x_max`，且每槽位向分母注入 $\exp(-m_i) > 0$，导致输出和偏小、`allclose` 失败 | `tl.load` 必须设 `other=-float("inf")`，并在求和前用 `tl.where(mask, tile_exp, 0.0)` 兜底 |
| **`x_max` 初值误设为 `0.0`** | `x_max = tl.zeros((B0,), dtype=tl.float32)` | 若某行全部 logit 均小于 `0`（例如全在 `[-5, -1]`），`x_max` 会被卡在 `0.0`；更隐蔽的是在 `test()` 均匀分布 `[-0.5, 0.5)` 下偶然碰不到，但遇到负偏置数据时立刻失效 | 始终初始化为 `tl.full((B0,), -float("inf"), dtype=tl.float32)` |
| **漏乘换底常数 `log2_e`** | `tl.exp2(x - x_max[:, None])` | 实际算成了以 $2$ 为底的 $2^{x - m}$ 而非 $e^{x - m}$，概率分布被错误压平，无法通过 `torch.allclose` | 严格传入 `tl.exp2(log2_e * (x - x_max[:, None]))`，且 `alpha` 重缩放同样必须乘 `log2_e` |
| **行步长（Stride）误用 `B1` 或 `N1`** | `offs = batch_offs[:, None] * N1 + col_offs[None, :]` | `x` 的物理形状为 `(N0, T) = (4, 200)`，相邻两行间隔 `T = 200` 个元素；乘 `N1 = 32` 会导致不同 Program 读写重叠内存，引发严重的**数据竞态**（Race Condition）与结果错乱 | 行主序二维偏移一律按真实列宽乘以 `T`：`batch_offs[:, None] * T + col_offs[None, :]` |
| **重缩放因子符号写反** | `tl.exp2(log2_e * (new_max - x_max))` | `new_max >= x_max` 导致指数为正：本应缩小历史分母却将其放大，且首块 `new_max - (-inf) = +inf` 直接把 `l` 炸成 `0.0 * inf = NaN` | 必须写旧减新 `x_max - new_max`（非正数），确保 $\alpha \in [0, 1]$ |
| **维度广播错位（漏写 `[:, None]`）** | `x - x_max` 或 `tile_exp / l` | 当 `B0 > 1` 时，`x` 形状为 `(B0, B1)`，`x_max` 形状为 `(B0,)`，直接相减会触发形状不匹配编译错误；即使 `B0 = 1` 也不符合通用维度规范 | 对 `(B0,)` 的行向量统一通过 `x_max[:, None]` 与 `l[:, None]` 显式升维至 `(B0, 1)` |
| **误用 `tl.store` 漏传 `mask` 或试图跨 Program 同步** | `tl.store(z_ptr + offs, z)` 或按 `pid_1` 拆分 `T` 后寻找 `syncthreads()` | 末块无 `mask` 写入会在 `triton-viz` 直接报 `Invalid Access`（越界踩坏下一行首部 24 个元素！）；而 Triton 无跨 Program 屏障，块内循环归约由编译器自动处理线程同步，切勿将 `T` 拆给多个 Program | `tl.load` 与 `tl.store` 必须成对传入 `mask`；整行归约收拢在单个 Program 的 `for` 循环内完成 |

## 工程自测题

完成实现后，独立思考以下 3 个问题并展开核对：

<details><summary>Q1：如果把测试参数改为 B0 = 3（不能整除 N0 = 4），参考题解里为什么要在计算 alpha 时写 tl.where(x_max == new_max, 1.0, ...)？</summary>

当 `N0 = 4, B0 = 3` 时，`grid[0] = cdiv(4, 3) = 2`：第 1 个 Program（`pid_0 = 1`）负责行索引 `[3, 4, 5]`，其中行 `4` 和行 `5` 的 `batch_mask` 全为 `False`。

对这两条无效行，`tl.load(..., other=-float("inf"))` 加载的整块数据全为 `-inf`，于是 `tile_max = -inf`、`new_max = -inf`。若直接计算 `x_max - new_max`，在 IEEE-754 算术中 `(-inf) - (-inf) = NaN`，进而污染 `alpha` 和 `l`。加入 `tl.where(x_max == new_max, 1.0, ...)` 后，由于 IEEE-754 规定 `-inf == -inf` 为 `True`，无效行直接取 `alpha = 1.0`，再配合 `tl.where(mask, tile_exp, 0.0)`，全程不会在寄存器中产生任何 `NaN`。

</details>

<details><summary>Q2：在 2-Pass Online Softmax 中，能否把循环步长里的 x - new_max 改写成先算 exp2(log2_e * x) 再在末尾除以 exp2(log2_e * x_max)？</summary>

**绝对不能。** 尽管代数上 $\frac{\exp(x)}{\exp(m)} = \exp(x - m)$ 恒成立，但在有限精度浮点计算中，只要输入里存在超过 $88.72$（FP32）或 $11.09$（FP16）的 logit，先算分子 `exp(x)` 就会立刻溢出为 `Inf`，最终得到 `Inf / Inf = NaN`。Safe Softmax 与 Online Softmax 的本质是在**指数域（减法）完成归一化基准对齐**后再进入 `exp2`，从而保证每一次指数运算的输入都严格满足 $\le 0$。

</details>

<details><summary>Q3：既然 2-Pass Online Softmax 已经把扫描次数从 3 次降到了 2 次，为什么下一节 FlashAttention（Triton Puzzle 9）能进一步压到 1 个循环？</summary>

区别在于**是否需要把 Softmax 概率矩阵 $P_{i, j}$ 写回 HBM**。

- 在本节（Long Softmax）中，任务要求完整输出 $z_{i, j} = P_{i, j} \in \mathbb{R}^{N_0 \times T}$；由于第 1 遍扫到前几个分块时最终分母 $\ell_i$ 尚未收敛，必须在第 2 遍重读 `x` 才能写出最终的 $z_{i, j}$。
- 而在 FlashAttention 中，输出不是 $P_{i, j}$ 本身，而是与 Value 向量的线性加权和 $o_i = \sum_j P_{i, j} v_j$。由于加权和的分子 $u_i^{(t)} = \sum_{k \in \mathcal{U}_t} \exp(s_k - m^{(t)}) v_k$ 与分母 $\ell_i^{(t)}$ 满足**完全相同的线性重缩放律** $u_i^{(t)} = u_i^{(t-1)} \cdot \alpha^{(t)} + \sum_{k \in \mathcal{I}_t} \exp(s_k - m^{(t)}) v_k$，因此只需在单遍循环中同步维护 $(m_i, \ell_i, u_i)$ 三个寄存器状态，循环结束时做一次 $o_i = u_i / \ell_i$ 写回即可，彻底省去第 2 遍扫描与 $O(T^2)$ 显存物化。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 8 完成了长序列规约从**线性累加**到**非线性数值稳定归约**的关键跃迁：**`other=-inf` 屏蔽尾部越界 → `tl.exp2(log2_e * ...)` 直达 GPU SFU → 利用 $\alpha = 2^{\log_2(e)(m_{\text{old}} - m_{\text{new}})}$ 在线重缩放将 3-Pass 压缩为 2-Pass，减少 33.3% 输入显存读取**。

- **回顾前置题目**：[Triton Puzzle 7：Long Sum](../triton-p07-long-sum/) —— 沿序列维 `T` 分块循环与基础 `tl.sum` 累加模式；
- **继续下一题**：[Triton Puzzle 9：Simple FlashAttention](../triton-p09-flashattn/) —— 将本节的 Online Softmax 重缩放律直接延伸至 Value 加权累加，实现单循环免物化注意力核函数；
- **双轨对照学习**：[GPU Puzzle 13：Axis Sum](../gpu-p13-axis-sum/) —— 对比 CUDA 显式 Shared Memory 树形归约与 Triton 块级 `tl.max` / `tl.sum` 原语的设计分野。

</div>
