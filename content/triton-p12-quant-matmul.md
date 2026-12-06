---
title: Triton Puzzle 12：Quantized Matrix Mult（INT4 量化矩阵乘）
---

本节实现低比特权重量化矩阵乘法（Quantized Matrix Multiplication）的片上融合核函数：权重矩阵以 4-bit 整数形式紧凑打包存储于 `int32` 数组中（每个 `int32` 容纳 `FPINT = 8` 个权重），每 `GROUP = 8` 个权重共享 1 个 FP32 缩放因子 `scale` 与 1 个 4-bit 偏移零点 `offset`（同样按 8 个一组打包进 `int32`），激活矩阵 `activation` 则保持标准 FP32 存储。核函数在片上寄存器中即时完成**位解包（Bit Unpacking）与线性反量化（Dequantization）**，直接送入 `tl.dot` 累加，避免将反量化后的完整浮点权重矩阵写回 HBM。该模式是大模型推理引擎（如 GPTQ、AWQ、Marlin 与 bitsandbytes W4A16 内核）的最小完整原型。

## 题目规格、张量布局与上游勘误

给定分组量化参数 `scale`、`offset`（题面与图示称 `shift`）、位打包权重 `weight` 与浮点激活 `activation`，上游 Notebook（Cell 46）给出的数学表达式为：

$$z_{j, k} = \sum_{l} sc_{j, \frac{l}{g}} (w_{j, l} - sh_{j, \frac{l}{g}}) \times y_{l, k} \quad \text{for } i = 1\ldots N_2,\; j = 1\ldots N_0,\; k = 1\ldots N_1$$

对照参考规范 `quant_dot_spec`（0-based 下标）写出严格等价的矩阵乘与位解包定义：设 $\text{FPINT} = 32 / 4 = 8$、分组大小 $G = \text{GROUP} = 8$，对任意输出坐标 $(j, k) \in \{0, \dots, N_0 - 1\} \times \{0, \dots, N_1 - 1\}$ 与内积下标 $l \in \{0, \dots, \text{MID} - 1\}$，记分组下标 $g = \lfloor l / G \rfloor$，则：

$$z_{j, k} = \sum_{l=0}^{\text{MID}-1} \widehat{W}_{j, l} \cdot y_{l, k}, \qquad \widehat{W}_{j, l} = \text{scale}_{j, g} \cdot \left(w_{j, l} - \text{offset}_{j, g}\right)$$

其中 4-bit 无符号权重 $w_{j, l} \in \{0, 1, \dots, 15\}$ 与 4-bit 无符号零点 $\text{offset}_{j, g} \in \{0, 1, \dots, 15\}$ 分别从底层打包 `int32` 张量按位提取：

$$w_{j, l} = \left(W^{\text{packed}}_{j, \, \lfloor l / \text{FPINT} \rfloor} \gg 4(l \bmod \text{FPINT})\right) \mathbin{\&} \text{0xF}$$

$$\text{offset}_{j, g} = \left(O^{\text{packed}}_{j, \, \lfloor g / \text{FPINT} \rfloor} \gg 4(g \bmod \text{FPINT})\right) \mathbin{\&} \text{0xF}$$

张量形态、内存步长与评测框架配置汇总如下：

| 规格项 | 参数值 / 张量形态 | 数据类型与初始化 | 说明 |
| :--- | :--- | :--- | :--- |
| **缩放因子 `scale`** | `Float32[Tensor, "32 8"]` | FP32，`torch.rand - 0.5` | 逻辑形态 `(N0, MID // GROUP)`，行步长 `MID // GROUP = 8` |
| **分组零点 `offset`** | `Int32[Tensor, "32"]` | 有符号 INT32，`randint(-1e5, 1e5)` | 逻辑形态 `(N0, MID // (GROUP * FPINT))`，本题 `64 // 64 = 1` 退化为 1D |
| **打包权重 `weight`** | `Int32[Tensor, "32 8"]` | 有符号 INT32，`randint(-1e5, 1e5)` | 逻辑形态 `(N0, MID // FPINT)`，行步长 `MID // FPINT = 8`；解包后为 `(32, 64)` |
| **输入激活 `activation`** | `Float32[Tensor, "64 32"]` | FP32，`torch.rand - 0.5` | 逻辑形态 `(MID, N1)`，行步长 `N1 = 32` |
| **输出矩阵 `z`** | `Float32[Tensor, "32 32"]` | FP32，预分配输出缓冲区 | 逻辑形态 `(N0, N1)`，行步长 `N1 = 32` |
| **打包与分组常量** | `FPINT = 8`, `GROUP = 8` | 编译期整数常量 | 每 `int32` 打包 8 个 4-bit 值；每 8 个权重共享 1 组 `(scale, offset)` |
| **尺寸参数 `nelem`** | `{"N0": 32, "N1": 32, "MID": 64}` | 标量整数 | `N0` 为左矩阵行数，`N1` 为右矩阵列数，`MID` 为内积归约维 |
| **分块参数 `B`** | `{"B0": 16, "B1": 16, "B_MID": 64}` | `tl.constexpr` | 输出分块 $16 \times 16$；内积步长 `B_MID = 64` 恰好等于 `GROUP * FPINT` |
| **实际启动网格 `grid`** | `(2, 2, 1)` | 2D Program Grid | $\text{cdiv}(32, 16) \times \text{cdiv}(32, 16) \times 1$，共 4 个并行 Program 实例 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | `triton-viz` 零越界追踪 | 需同时通过数值容差与全部 `tl.load`/`tl.store` 地址边界检查 |

![Triton Puzzle 12 (Quantized Matrix Mult) 分组量化与 4-bit 位打包映射示意图：自上而下依次展示真实浮点权重 true weight（浅蓝色块）、按 8 槽位 4-bit 打包的 weight、同样按 8×4-bit 打包的偏移量 shift（首槽标注位宽 4）以及每组 1 个 32-bit 浮点缩放因子 scale（标注位宽 32）；红色连线标明同一分组内的相邻权重取自同一 weight int32 的不同 4-bit 槽位，但共享同一个 4-bit shift 槽位与同一个 32-bit scale，跨分组后则切换至下一组 shift 槽位与下一块 scale](/assets/images/triton/triton_puzzle_12_quantized_matrix_mult_c47_0.png)

<div class="intuition-box">
<div class="box-label">上游 Notebook 规格细节与勘误（编写前必读）</div>

对照 `Triton-Puzzles.ipynb`（Cell 3、Cell 46、Cell 48），有五处易混淆细节须以 `quant_dot_spec` 与 `test()` 的实际语义为准：

1. **公式残留批处理下标 `N2`**：Cell 46 公式末尾沿用了 [Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/) 的 `i = 1...N_2`，但 `quant_dot_spec` 与 `quant_dot_kernel` 均为**纯二维矩阵乘**，无 Batch 维，核函数仅使用 `pid_0` 与 `pid_1`。
2. **整除记号与命名对齐**：公式中的 $\frac{l}{g}$ 表示向下取整的整除 `l // GROUP`；题面正文和图示称零点为 `shift`（$sh$），而代码参数名为 `offset`。
3. **分组方向定位**：题面描述 "for the column of weight" 容易误解为按列纵向分组。实际看 `quant_dot_spec` 的 `scale.expand(-1, 8, GROUP).view(-1, 64)` 可知，分组沿每行 $j$ 内部的**列下标 $l \in [0, 64)$**（即内积归约维 `MID`）横向连续切分，每行分为 $64 / 8 = 8$ 组。
4. **坐标轴命名沿袭 Puzzle 11**：与 P3–P6（`N0` 为列、`N1` 为行）相反，本题与 [Triton Puzzle 11](../triton-p11-matmul/) 一致——**`N0 / B0 / pid_0` 对应输出行维**（权重行），**`N1 / B1 / pid_1` 对应输出列维**（激活列）。
5. **`FPINT == GROUP == 8` 的巧合与 `B_MID = 64` 的选型逻辑**：本题恰好满足每个 `int32` 容纳的权重数（`FPINT = 8`）等于分组大小（`GROUP = 8`），因此 1 个 `offset` 的 `int32` 打包了 8 个分组的零点，正好覆盖 $8 \times 8 = 64$ 个连续权重——这正是测试配置将 `B_MID` 设为 `64` 的直接原因。但编写通用内核时，仍应区分 `MID // FPINT` 与 `MID // GROUP`，避免将两者硬编码混为一谈。

</div>

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 48）中 Puzzle 12 的完整起始代码与评测入口：

```python
FPINT = 32 // 4
GROUP = 8

def quant_dot_spec(scale : Float32[Tensor, "32 8"],
                   offset : Int32[Tensor, "32"],
                   weight: Int32[Tensor, "32 8"],
                   activation: Float32[Tensor, "64 32"]) -> Float32[Tensor, "32 32"]:
    offset = offset.view(32, 1)
    def extract(x):
        over = torch.arange(8) * 4
        mask = 2**4 - 1
        return (x[..., None] >> over) & mask
    scale = scale[..., None].expand(-1, 8, GROUP).contiguous().view(-1, 64)
    offset = extract(offset)[..., None].expand(-1, 1, 8, GROUP).contiguous().view(-1, 64)
    return ( scale * (extract(weight).view(-1, 64) - offset))  @ activation

@triton.jit
def quant_dot_kernel(scale_ptr, offset_ptr, weight_ptr, activation_ptr,
                     z_ptr, N0, N1, MID, B0: tl.constexpr, B1: tl.constexpr, B_MID: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    # TODO: add implementation

test(quant_dot_kernel, quant_dot_spec, B={"B0": 16, "B1": 16, "B_MID": 64},
                                       nelem={"N0": 32, "N1": 32, "MID": 64})
```

拆解 `quant_dot_spec` 与 `test()` 的运行时执行链路：

1. **有符号整型输入注入**：`test()` 读取 `jaxtyping` 注解后，对 `Float32` 参数（`scale`、`activation`、`z`）调用 `torch.rand(*v) - 0.5`，而对 `Int32` 参数（`offset`、`weight`）调用 `torch.randint(-100000, 100000, v)`。这意味着底层传入的 `int32` 字中**约有一半为负数（最高位 bit 31 为 1）**，位解包逻辑必须对负数严格免疫。
2. **参考实现的张量变换轨迹**：
   - `extract(x)` 将输入在末维升维为 `(..., 1)`，与位移向量 `over = [0, 4, 8, 12, 16, 20, 24, 28]` 广播右移并与 `mask = 15`（`0xF`）按位与，在末尾展开出长度为 8 的 4-bit 槽位维：
     - `extract(weight)`：`(32, 8)` → `(32, 8, 8)` → `.view(-1, 64)` 得 `(32, 64)`；
     - `extract(offset)`：先 `.view(32, 1)`，再解包得 `(32, 1, 8)`，接着 `[..., None].expand(-1, 1, 8, 8).contiguous().view(-1, 64)` 将每个分组的零点复制 `GROUP = 8` 份，得 `(32, 64)`；
     - `scale`：`(32, 8, 1)` → `.expand(-1, 8, 8).contiguous().view(-1, 64)` 将每个缩放因子复制 8 份，得 `(32, 64)`。
3. **朴素 PyTorch 实现的内存墙瓶颈**：`quant_dot_spec` 每一步都通过 `.contiguous()` 和逐元素运算在 HBM 中分配并读写完整的 `(32, 64)` 浮点中间张量（展开后的 `scale`、`offset`、`weight` 以及反量化结果），共产生多次全精度矩阵落盘。放在 70B 级大模型推理中，这种先反量化再调 cuBLAS GEMM 的拆解写法不仅吃光显存容量，而且 HBM 流量甚至高于直接读取 FP16 权重。

## 硬件执行模型、位解包数学推导与带宽收益证明

### 1. 4-bit 位打包布局与有符号 `int32` 算术右移证明

<div class="formula-card">
<div class="box-label">数学推导：32-bit 二进制补码打包与算术右移掩码不变性</div>

**1. 低位优先（Little-Endian Nibble）打包编码**

在一个 32-bit 机器字中顺序打包 $\text{FPINT} = 8$ 个无符号 4-bit 整数 $q_0, q_1, \dots, q_7 \in \{0, 1, \dots, 15\}$，其无符号 32-bit 解释为：

$$P_u = \sum_{s=0}^{7} q_s \cdot 2^{4s}, \qquad 0 \le P_u \le 2^{32} - 1$$

当该 32 位比特串以有符号 `int32`（二进制补码）读入寄存器时，最高位 $b_{31} = \lfloor q_7 / 8 \rfloor \in \{0, 1\}$ 为符号位，数值表示为：

$$P = P_u - b_{31} \cdot 2^{32} = -b_{31} \cdot 2^{31} + \sum_{k=0}^{30} b_k \cdot 2^k$$

**2. 算术右移 + 掩码 `0xF` 对正负数严格等价的证明**

对任意槽位 $s \in \{0, 1, \dots, 7\}$，令位移量 $d = 4s \in \{0, 4, 8, 12, 16, 20, 24, 28\}$。在硬件（CUDA/PTX `shr.s32`）与 PyTorch/Triton 中，有符号 `int32` 的 `>>` 执行**算术右移**：将所有比特右移 $d$ 位，并用符号位 $b_{31}$ 填充高 $d$ 位（即位 $31, 30, \dots, 32 - d$）。右移后的第 $m$ 位（$0 \le m \le 31$）为：

$$\text{bit}_m(P \gg 4s) = \begin{cases} b_{4s + m}, & 0 \le m \le 31 - 4s \\ b_{31}, & 32 - 4s \le m \le 31 \end{cases}$$

检验 $m \in \{0, 1, 2, 3\}$（最低 4 位）：由于 $s \le 7$，恒有 $31 - 4s \ge 31 - 28 = 3$，因此**无论 $s$ 取何值，符号扩展填充位均严格落在 $m \ge 4$ 的高位区间**，绝不侵占低 4 位！随后执行按位与 `0xF`（二进制 `0000...0000_1111`），将 $m \in \{4, \dots, 31\}$ 全部清零，仅保留 $m \in \{0, 1, 2, 3\}$：

$$\left(P \gg 4s\right) \mathbin{\&} \text{0xF} = \sum_{m=0}^{3} b_{4s + m} \cdot 2^m = q_s \in \{0, 1, \dots, 15\}$$

因此，不论底层 `int32` 是正数还是负数，`(P >> (4 * s)) & 0xF` 都能在 **2 条单周期整数指令**（`SHR` + `AND`）内无损提取目标 4-bit 槽位，且无需任何分支或类型强转成 `uint32`。

**3. 通用分组索引映射（兼容任意 `FPINT` 与 `GROUP`）**

对逻辑权重坐标 $(j, l)$（其中 $0 \le j < N_0,\; 0 \le l < \text{MID}$），由带余除法可得四组张量的精确地址与位移映射：

$$\begin{aligned}
\text{weight 词下标与位移：}&\quad p = \left\lfloor \frac{l}{\text{FPINT}} \right\rfloor, \qquad \text{shift}_w = 4 \cdot (l \bmod \text{FPINT}) \\
\text{scale 分组下标：}&\quad g = \left\lfloor \frac{l}{\text{GROUP}} \right\rfloor \\
\text{offset 词下标与位移：}&\quad o = \left\lfloor \frac{g}{\text{FPINT}} \right\rfloor = \left\lfloor \frac{l}{\text{GROUP} \cdot \text{FPINT}} \right\rfloor, \qquad \text{shift}_o = 4 \cdot (g \bmod \text{FPINT})
\end{aligned}$$

以本题 `FPINT = 8, GROUP = 8, MID = 64` 代入：$p = \lfloor l / 8 \rfloor = g \in \{0, \dots, 7\}$，$o = \lfloor l / 64 \rfloor = 0$。也就是说，每行的单个 `offset[j]` 打包了全部 8 组的 4-bit 零点，而每个 `weight[j, p]` 打包的 8 个权重恰好构成第 $p$ 组。

</div>

使用下方交互面板动态验证单字位解包与线性反量化过程：

- 拖动 **提取第 k 个 4-bit 槽位** 从 `k = 0` 扫到 `k = 7`，观察右移位数按 `4k = 0, 4, 8, ..., 28` 递增，以及同一 `int32` 打包字中不同 4-bit 二进制半字节（Nibble）如何被 `& 0xF` 独立剥离；
- 固定槽位后滑动 **分组零点 `zero_point`**（`0..15`），观察当 `q < z`、`q = z`、`q > z` 时反量化权重 $w = s(q - z)$ 的符号翻转——非对称零点允许 4-bit 无符号数精确表示 $0$ 值并适配偏态权重分布；
- 调节 **分组缩放因子 `scale`**（`0.05..1.00`），观察量化网格步长 $\Delta = s$ 与可表示动态范围 $[-sz,\; s(15 - z)]$ 的线性缩放关系。

<div data-widget="pz-int4-unpack"></div>

### 2. HBM 带宽压缩、有效位宽与 Roofline 算术强度推导

量化矩阵乘之所以能在 LLM 推理中带来近线性加速，根本原因在于将片外 HBM 权重搬运量压缩了接近 $4\times$（相对 FP16）或 $8\times$（相对 FP32），同时把反量化开销隐藏在片上寄存器 ALU 的空余算力中。

<div class="formula-card">
<div class="box-label">系统性能推导：有效位宽（BPW）、单块 HBM 字节数与 Decode Roofline</div>

**1. 计入元数据后的有效每权重位宽（Bits Per Weight, BPW）**

设权重位宽为 $b_w$、缩放因子位宽为 $b_s$、零点位宽为 $b_z$、分组大小为 $G$，则平均每个逻辑权重消耗的 HBM 存储位数为：

$$\text{BPW}(G) = b_w + \frac{b_s + b_z}{G}$$

- **本题规格**（$b_w = 4, b_s = 32, b_z = 4, G = 8$）：
  $$\text{BPW}(8) = 4 + \frac{32 + 4}{8} = 8.5\text{ bit/weight}$$
  以单个 Program 处理的 $(B_0, B_{\text{MID}}) = (16, 64)$ 权重分块（共 $1024$ 个权重）计，紧凑加载方案的 HBM 实际读取字节数为：
  - `weight`：$(16 \times 8) \times 4\text{ B} = 512\text{ B}$
  - `scale`：$(16 \times 8) \times 4\text{ B} = 512\text{ B}$
  - `offset`：$(16 \times 1) \times 4\text{ B} = 64\text{ B}$
  - **合计 `1,088 B`**，相比未压缩 FP32 权重块（$16 \times 64 \times 4 = 4,096\text{ B}$）压缩 **$3.76\times$**（纯权重部分压缩 $8\times$）。
- **生产级大模型 W4A16 规格**（如 GPTQ/AWQ：$b_w = 4, b_s = 16, b_z = 4, G = 128$）：
  $$\text{BPW}(128) = 4 + \frac{16 + 4}{128} = 4.15625\text{ bit/weight}$$
  相对 FP16（$16\text{ bit}$）实现 **$3.85\times$** 实测显存容量与带宽压缩（相对 FP32 达 $7.70\times$），元数据摊销不足 $4\%$。

**2. 为什么必须算子融合（Unfused vs Fused Decode Roofline）**

考察自回归解码阶段的窄激活矩阵乘 $Z_{(N_0 \times N_1)} = \widehat{W}_{(N_0 \times K)} Y_{(K \times N_1)}$，其中 $N_1$ 为批处理 Token 数（通常 $N_1 \in [1, 16]$），满足 $N_1 \ll N_0, K$。总浮点运算量为 $2 N_0 K N_1$ FLOPs，权重搬运远主导激活与输出搬运：

- **FP16 标准 GEMM**（权重读取 $2 N_0 K\text{ B}$）：
  $$\text{AI}_{\text{FP16}} \approx \frac{2 N_0 K N_1}{2 N_0 K} = N_1 \text{ FLOP/B}$$
- **片上融合 W4A16 核函数**（权重 + 元数据读取 $\approx 0.52 N_0 K\text{ B}$）：
  $$\text{AI}_{\text{fused}} \approx \frac{2 N_0 K N_1}{0.52 N_0 K} \approx 3.85\, N_1 \text{ FLOP/B}$$
- **非融合 PyTorch 写法**（先读 $0.52 N_0 K\text{ B}$ 反量化并**写回** $2 N_0 K\text{ B}$ FP16 权重到 HBM，再由 GEMM **重读** $2 N_0 K\text{ B}$）：
  $$\text{AI}_{\text{unfused}} \approx \frac{2 N_0 K N_1}{(0.52 + 2 + 2) N_0 K} \approx 0.44\, N_1 \text{ FLOP/B}$$

在 Roofline 的 Memory-Bound 区间（实测吞吐 $\text{Perf} = \text{AI} \times \text{BW}_{\text{HBM}}$），融合内核相比 FP16 提速 **$3.85\times$**，而拆分成两步的非融合实现反而比纯 FP16 **慢了 $2.26\times$**！这正是必须在单核函数内用寄存器完成解包与 `tl.dot` 融合的硬件第一性原理。

</div>

### 3. 两种 Triton 加载架构的工程权衡

在 Triton 中将打包权重送入 `tl.dot(w, act)`，存在两种等价但硬件效率截然不同的指针构造策略：

| 对比维度 | 策略 A：紧凑加载 + 寄存器位解包 + `tl.reshape`（推荐） | 策略 B：展开坐标直接寻址（Duplicate Gather） |
| :--- | :--- | :--- |
| **`weight` 加载形态** | `(B0, B_MID // FPINT)` = `(16, 8)`（128 个 `int32`） | `(B0, B_MID)` = `(16, 64)`，按 `offs_l // FPINT` 重复指向同一地址 |
| **`scale` / `offset` 加载形态** | `(16, 8)` 与 `(16, 1)`，零冗余地址请求 | 均为 `(16, 64)`，每元素被重复请求 8 次 / 64 次 |
| **硬件访存与指令压力** | 发射最少合并访存事务，指针寄存器占用压低 $8\times$；解包广播全在片上寄存器完成 | 生成 $8\times$ 指针矩阵并依赖 L1 Cache 合并重复读，消耗大量地址寄存器与 `LDG` 发射槽 |
| **`triton-viz` 审计表现** | 每个打包字严格读取 1 次，清晰呈现 4-bit 带宽压缩 | 同一打包字被高亮读取 8 次（`offset` 被读 64 次） |
| **`B_MID` 尺寸要求** | 要求 `B_MID` 为 `GROUP * FPINT`（即 `64`）的 2 的幂次倍数 | 支持任意 2 的幂次 `B_MID`（包括 `16` 或 `32`） |

策略 A 兼顾真正的 HBM 事务压缩与低寄存器压力，也是生产级 Triton 量化内核的标准写法；下文主参考题解采用策略 A，并同时附上策略 B 的小分块适配方案。

## 完整参考题解与逐行剖析

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现（策略 A：紧凑加载 + 片上寄存器解包 + `tl.reshape`）

```python
@triton.jit
def quant_dot_kernel(scale_ptr, offset_ptr, weight_ptr, activation_ptr,
                     z_ptr, N0, N1, MID, B0: tl.constexpr, B1: tl.constexpr, B_MID: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # 编译期常量：每 int32 打包 8 个 4-bit 值，每 8 个权重共享 1 组 (scale, offset)
    FPINT = 8
    GROUP = 8
    G_PER_BLK = B_MID // GROUP                # 每内积块含多少个分组: 64 // 8 = 8
    W_PER_BLK = B_MID // FPINT                # 每内积块含多少个打包 weight int32: 64 // 8 = 8
    OFF_PER_BLK = B_MID // (GROUP * FPINT)    # 每内积块含多少个打包 offset int32: 64 // 64 = 1

    # 输出块 (B0, B1) 对应的全局行列索引与边界掩码
    offs_0 = pid_0 * B0 + tl.arange(0, B0)    # (B0,)  输出/权重行索引 j ∈ [0, N0)
    offs_1 = pid_1 * B1 + tl.arange(0, B1)    # (B1,)  输出/激活列索引 k ∈ [0, N1)
    mask_0 = offs_0 < N0
    mask_1 = offs_1 < N1

    # 4-bit 槽位右移表: [0, 4, 8, 12, 16, 20, 24, 28]
    shifts = tl.arange(0, FPINT) * 4          # (8,)

    # 在片上寄存器初始化 FP32 输出累加块
    acc = tl.zeros((B0, B1), dtype=tl.float32)

    # 沿内积归约维 MID 以步长 B_MID 滑窗累加
    for l_start in range(0, MID, B_MID):
        # 1. 紧凑加载分组缩放因子 scale: (B0, G_PER_BLK) = (16, 8)
        offs_g = (l_start // GROUP) + tl.arange(0, G_PER_BLK)
        scale_ptrs = scale_ptr + offs_0[:, None] * (MID // GROUP) + offs_g[None, :]
        scale_mask = mask_0[:, None] & (offs_g[None, :] < (MID // GROUP))
        scale = tl.load(scale_ptrs, mask=scale_mask, other=0.0)

        # 2. 紧凑加载并解包分组零点 offset: (B0, OFF_PER_BLK) -> (B0, G_PER_BLK) = (16, 8)
        offs_off = (l_start // (GROUP * FPINT)) + tl.arange(0, OFF_PER_BLK)
        offset_ptrs = offset_ptr + offs_0[:, None] * (MID // (GROUP * FPINT)) + offs_off[None, :]
        offset_mask = mask_0[:, None] & (offs_off[None, :] < (MID // (GROUP * FPINT)))
        offset_packed = tl.load(offset_ptrs, mask=offset_mask, other=0)
        offset_q = (offset_packed[:, :, None] >> shifts[None, None, :]) & 0xF
        offset = tl.reshape(offset_q, (B0, G_PER_BLK))

        # 3. 紧凑加载并解包 4-bit 权重 weight: (B0, W_PER_BLK) -> (B0, W_PER_BLK, FPINT)
        offs_w = (l_start // FPINT) + tl.arange(0, W_PER_BLK)
        weight_ptrs = weight_ptr + offs_0[:, None] * (MID // FPINT) + offs_w[None, :]
        weight_mask = mask_0[:, None] & (offs_w[None, :] < (MID // FPINT))
        weight_packed = tl.load(weight_ptrs, mask=weight_mask, other=0)
        weight_q = (weight_packed[:, :, None] >> shifts[None, None, :]) & 0xF

        # 4. 片上寄存器按分组反量化（先对齐至 (B0, G_PER_BLK, GROUP) 以兼容 GROUP != FPINT）
        weight_q = tl.reshape(weight_q, (B0, G_PER_BLK, GROUP))
        w = scale[:, :, None] * (weight_q - offset[:, :, None]).to(tl.float32)
        w = tl.reshape(w, (B0, B_MID))        # (B0, B_MID) = (16, 64)

        # 5. 加载浮点激活矩阵分块 activation: (B_MID, B1) = (64, 16)
        offs_l = l_start + tl.arange(0, B_MID)
        act_ptrs = activation_ptr + offs_l[:, None] * N1 + offs_1[None, :]
        act_mask = (offs_l[:, None] < MID) & mask_1[None, :]
        act = tl.load(act_ptrs, mask=act_mask, other=0.0)

        # 6. 分块矩阵乘累加: (16, 64) @ (64, 16) -> (16, 16)
        # 注：在支持 TF32 的物理 GPU 上，可传 input_precision="ieee"（Triton 3.x）确保严格 FP32 精度
        acc += tl.dot(w, act)

    # 7. 将累加结果写回全局显存 z: (B0, B1) = (16, 16)
    z_ptrs = z_ptr + offs_0[:, None] * N1 + offs_1[None, :]
    z_mask = mask_0[:, None] & mask_1[None, :]
    tl.store(z_ptrs, acc, mask=z_mask)
```

> **关于小 `B_MID` 场景的策略 B 备选写法**：若测试或业务要求 `B_MID < GROUP * FPINT`（例如 `B_MID = 16` 或 `32`，此时 `B_MID // 64 = 0` 无法构造 `tl.arange(0, OFF_PER_BLK)`），可改用展开坐标 `offs_l = l_start + tl.arange(0, B_MID)` 直接索引：
>
> ```python
> offs_g = offs_l // GROUP
> scale = tl.load(scale_ptr + offs_0[:, None] * (MID // GROUP) + offs_g[None, :],
>                 mask=mask_0[:, None] & (offs_l[None, :] < MID), other=0.0)
> offs_off = offs_g // FPINT
> off_shift = (offs_g % FPINT) * 4
> offset = (tl.load(offset_ptr + offs_0[:, None] * (MID // (GROUP * FPINT)) + offs_off[None, :],
>                   mask=mask_0[:, None] & (offs_l[None, :] < MID), other=0) >> off_shift[None, :]) & 0xF
> offs_w = offs_l // FPINT
> w_shift = (offs_l % FPINT) * 4
> weight_q = (tl.load(weight_ptr + offs_0[:, None] * (MID // FPINT) + offs_w[None, :],
>                     mask=mask_0[:, None] & (offs_l[None, :] < MID), other=0) >> w_shift[None, :]) & 0xF
> w = scale * (weight_q - offset).to(tl.float32)
> ```
>
> 该写法省去了 `tl.reshape` 且对任意 2 的幂次 `B_MID` 均合法，但会产生 $8\times$–$64\times$ 的冗余指针加载请求；当 `B_MID >= GROUP * FPINT` 时，应优先使用主解（策略 A）。

### 逐行张量形态、Triton IR 静态类型与硬件执行剖析

以评测默认参数 `N0 = 32, N1 = 32, MID = 64, B0 = 16, B1 = 16, B_MID = 64, grid = (2, 2, 1)` 为例，单个 Program 实例的完整执行轨迹如下：

| 语句 | 张量形态 | Triton IR 静态类型 | 硬件 / 解释器底层行为 |
| :--- | :--- | :--- | :--- |
| `offs_0 = pid_0 * B0 + tl.arange(0, B0)` | `(16,)` | `tensor<16xi32>` | `pid_0 = 0` 取行 `0..15`，`pid_0 = 1` 取行 `16..31` |
| `offs_1 = pid_1 * B1 + tl.arange(0, B1)` | `(16,)` | `tensor<16xi32>` | `pid_1 = 0` 取列 `0..15`，`pid_1 = 1` 取列 `16..31` |
| `shifts = tl.arange(0, FPINT) * 4` | `(8,)` | `tensor<8xi32>` | 编译期常量寄存器向量 `[0, 4, 8, 12, 16, 20, 24, 28]` |
| `scale = tl.load(scale_ptrs, ...)` | `(16, 8)` | `tensor<16x8xf32>` | 合并读取 128 个 FP32（512 B），越界填 `0.0` |
| `offset_packed = tl.load(offset_ptrs, ...)` | `(16, 1)` | `tensor<16x1xi32>` | 仅读取 16 个 `int32`（64 B）；每行 1 个字覆盖全部 8 组零点 |
| `(offset_packed[:, :, None] >> shifts[None, None, :]) & 0xF` | `(16, 1, 8)` | `tensor<16x1x8xi32>` | 寄存器内算术右移 + `0xF` 掩码，解出全部 128 个 4-bit 零点 |
| `offset = tl.reshape(offset_q, (B0, G_PER_BLK))` | `(16, 8)` | `tensor<16x8xi32>` | 按行主序压平，与 `scale` 的 `(16, 8)` 形态严格对齐 |
| `weight_packed = tl.load(weight_ptrs, ...)` | `(16, 8)` | `tensor<16x8xi32>` | 合并读取 128 个打包 `int32`（512 B），替代 4,096 B 浮点读 |
| `weight_q = (weight_packed[:, :, None] >> ...) & 0xF` | `(16, 8, 8)` | `tensor<16x8x8xi32>` | 寄存器内并行展开为 1,024 个 4-bit 整数权重 |
| `w = scale[:, :, None] * (weight_q - offset[:, :, None]).to(tl.float32)` | `(16, 8, 8)` | `tensor<16x8x8xf32>` | `scale` 与 `offset` 沿第 2 轴广播至组内 8 个权重并转 FP32 乘法 |
| `w = tl.reshape(w, (B0, B_MID))` | `(16, 64)` | `tensor<16x64xf32>` | 保持行主序逻辑排列，生成 `tl.dot` 左操作数块（严禁 `can_reorder=True`） |
| `act = tl.load(act_ptrs, ...)` | `(64, 16)` | `tensor<64x16xf32>` | 合并读取激活分块（4,096 B），行步长为 `N1 = 32` |
| `acc += tl.dot(w, act)` | `(16, 16)` | `tensor<16x16xf32>` | 块级矩阵乘累加（2,048 次 FMA，即 32,768 FLOPs） |
| `tl.store(z_ptrs, acc, mask=z_mask)` | 无返回值 | `void` | 将 `(16, 16)` 结果块按行步长 `N1 = 32` 一次性写回 HBM |

### 单元素对齐验证：追踪逻辑坐标 $(j = 0, l = 11)$

验证主解中 `tl.reshape` 与 `quant_dot_spec` 逐比特等价：

1. **在 `quant_dot_spec` 中**：
   - `l = 11 = 1 * 8 + 3` → 取自 `weight[0, 1]` 的第 `3` 个槽位（右移 `3 * 4 = 12` 位后 `& 0xF`）；
   - 分组号 `g = 11 // 8 = 1` → 缩放因子为 `scale[0, 1]`，零点取自 `offset[0]` 的第 `1` 个槽位（右移 `1 * 4 = 4` 位后 `& 0xF`）。
2. **在 `quant_dot_kernel` 中**：
   - `weight_q[0, 1, 3]` 对应 `(weight_packed[0, 1] >> shifts[3]) & 0xF`，即 `(weight[0, 1] >> 12) & 0xF`；
   - `scale[:, :, None]` 在 `[0, 1, 3]` 广播得到 `scale[0, 1]`；
   - `offset_q[0, 0, 1]` 对应 `(offset[0] >> shifts[1]) & 0xF`，经 `reshape(16, 8)` 成为 `offset[0, 1]`，再经 `offset[:, :, None]` 在 `[0, 1, 3]` 广播得到相同零点；
   - 经 `tl.reshape(w, (16, 64))` 按 C 顺序展平：`(0, 1, 3)` 映射至 `(0, 1 * 8 + 3) = (0, 11)`，随即在 `tl.dot(w, act)` 中与 `act[11, k]` 相乘。三者坐标精确重合。

</details>

## 常见错误与工程陷阱

实现分组 4-bit 量化矩阵乘时，以下 7 类底层错误几乎覆盖了所有数值漂移、编译失败与越界问题：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **压缩维步长未除以打包系数（Stride / Out-of-Bounds 错误）** | 写成 `weight_ptr + offs_0[:, None] * MID + offs_w[None, :]` 或 `scale_ptr + offs_0[:, None] * MID + ...` | `weight` 与 `scale` 每行实际仅存 `MID // 8 = 8` 个元素，乘以 `MID = 64` 会使第 1 行直接跳出整个张量内存范围，`triton-viz` 立即报 `Invalid Access` | 严格按各张量压缩后的列数计算行步长：`weight` 乘 `MID // FPINT`，`scale` 乘 `MID // GROUP`，`offset` 乘 `MID // (GROUP * FPINT)` |
| **漏写 `& 0xF` 或误用 `% 16` 解包有符号负数** | 仅写 `weight_packed >> shifts`，或写成 `(weight_packed >> shifts) % 16` | `test()` 用 `randint(-100000, 100000)` 生成有符号 `int32`：漏写 `& 0xF` 会保留高位与其他槽位以及算术右移引入的符号位 `1`；在 C/Triton 中负整数 `% 16` 采用向零截断，结果落在 `[-15, 0]` 而非 `[0, 15]`，彻底破坏数值 | 必须使用按位与掩码 `(x >> shifts) & 0xF`（等价于 `& 15`），单周期硬件执行且对正负补码均严格正确 |
| **误用 `tl.reshape(..., can_reorder=True)` 或广播维颠倒** | 写成 `tl.reshape(w, (B0, B_MID), can_reorder=True)`，或把 `scale[:, None, :]` 当作分组广播 | `can_reorder=True` 允许编译器为省寄存器重排而打乱元素逻辑次序，导致解包权重列号 $l$ 与 `activation` 行号失配；`scale[:, None, :]` 会把第 $g$ 组缩放因子错乘到每个组的第 $g$ 个位置而非整组 | 保持默认 `can_reorder=False` 以维护行主序语义；广播必须把长度为 `1` 的维度放在组内元素维（第 2 轴）：`scale[:, :, None]` 与 `offset[:, :, None]` |
| **矩阵轴命名反转（`N0`/`N1` 与 P3–P6 混淆）** | 输出写回写成 `z_ptr + offs_0[:, None] * N0 + offs_1[None, :]` 或把 `pid_0` 当作列维 | 本题 `N0 = N1 = 32` 为方阵，行步长错写 `N0` 在默认测试中会被**静默掩盖**，一旦改为非方阵（如 `N0 = 32, N1 = 64`）立即越界或写错行 | 永远按目标张量形状 `(N0, N1)` 取内层列数 `N1` 作行步长：`offs_0[:, None] * N1 + offs_1[None, :]` |
| **在 `@triton.jit` 函数体内写 `x: tl.constexpr = 8`** | 函数体局部赋值写 `FPINT: tl.constexpr = 8` | `tl.constexpr` 仅用于核函数参数签名；部分 Triton 版本 AST 解析器不支持函数体内的类型注解赋值（`AnnAssign`），直接报编译错误 | 核函数体内直接写普通整数赋值 `FPINT = 8`、`GROUP = 8`（或直接引用全局常量），由编译器在编译期自动常量折叠 |
| **物理 GPU 上 `tl.dot` 的 TF32 截断精度漂移** | 在 Ampere/Hopper 显卡上运行 FP32 `tl.dot(w, act)` 未显式指定精度 | NVIDIA Ampere+ 上 `tl.dot(fp32, fp32)` 默认启用 TF32（尾数从 23-bit 截断为 10-bit），内积累加误差可能逼近甚至略超 `rtol=1e-3, atol=1e-3`（CPU 解释器 `TRITON_INTERPRET=1` 走精确 FP32 不会暴露） | 若在物理 GPU 上验证严格 FP32 规范，传入 `tl.dot(w, act, input_precision="ieee")`（Triton 3.x）或 `allow_tf32=False`（Triton 2.x） |
| **同步屏障与并发竞态辨析（对比 CUDA）** | 疑惑是否需要手动 `syncthreads()`，或误把多个 Program 映射到同一输出块 | 与 [GPU Puzzle 14](../gpu-p14-matmul/) 不同，Triton 编译器会自动完成片上 Shared Memory 暂存、Warp 间同步屏障（相当于自动插入 `syncthreads`）与 Tensor Core 调度；但若忘记用 `pid_0`/`pid_1` 切分输出矩阵，或将来扩展 Split-K 并行沿 `MID` 切分却未用 `tl.atomic_add`，就会立即产生**写-写数据竞态** | 确保 `(pid_0, pid_1)` 将输出矩阵 `z` 划分为互不相交的 `(B0, B1)` 块；仅当多 Program 累加同一输出块（Split-K）时才需原子加归约 |

## 工程自测题

完成本节后，独立推演以下 4 道高频工程问题，再展开解析核对：

<details><summary>Q1：test() 用 torch.randint(-100000, 100000, ...) 给 weight 和 offset 填入大量负 int32，为什么 (x >> (4 * s)) & 0xF 仍然能精确还原 0..15 的无符号 4-bit 槽位，而把 & 0xF 换成 % 16 却会算错？</summary>

1. **算术右移 + `& 0xF` 的比特级不变性**：对负 `int32`，最高位符号位 $b_{31} = 1$。算术右移 `4 * s` 位（$s \in \{0,\dots,7\}$，故位移至多为 $28$）会在高位 `31 .. 32 - 4s` 补入 `1`，但该补位区间最低只到第 `4` 位（当 $s = 7$ 时，$32 - 28 = 4$），绝不会覆盖低 4 位（位 `0..3`）。随后的 `& 0xF`（二进制 `0b1111`）将位 `4..31` 全部清零，因此留下的低 4 位严格等于原数位 `4s .. 4s+3` 所表示的无符号整数 $\{0, \dots, 15\}$。
2. **为什么 `% 16` 会出错**：Python 与 PyTorch 的取模采用向下取整（Floor Division），`(-1) % 16 == 15`；而 Triton（遵循 C/LLVM 整数语义）的 `%` 采用向零截断（Truncated Division），`(-1) % 16 == -1`！一旦 `x` 为负，`(x >> 28) = -1`，`(-1) % 16` 产出 `-1` 而不是 `15`，导致所有最高槽位（以及右移后仍为负的其余槽位）反量化完全错误。因此位提取必须使用 `& 0xF`。

</details>

<details><summary>Q2：本题恰好满足 FPINT = GROUP = 8。如果升级到真实大模型常见的 GPTQ / AWQ 布局（GROUP = 128, FPINT = 8, MID = 4096, B_MID = 128），weight、scale、offset 三个张量的形态、行步长以及核函数中的 reshape 链条分别变成什么？</summary>

按通用公式代入 `N0 = 4096, MID = 4096, FPINT = 8, GROUP = 128, B_MID = 128`：

1. **张量形态与行步长**：
   - `weight`：`(N0, MID // 8) = (4096, 512)`，行步长 `512`；每块加载 `(B0, 128 // 8) = (B0, 16)` 个 `int32`。
   - `scale`：`(N0, MID // 128) = (4096, 32)`，行步长 `32`；每块加载 `(B0, 128 // 128) = (B0, 1)` 个 FP16/FP32。
   - `offset`：`(N0, MID // (128 * 8)) = (4096, 4)`，行步长 `4`（每个 `int32` 覆盖 $8 \times 128 = 1024$ 个权重）。
2. **`reshape` 与加载适配要点**：
   - `weight_q` 解包后形态为 `(B0, 16, 8)`，总元素 `B0 * 128`。经 `tl.reshape(weight_q, (B0, 1, 128))` 重排为 `(B0, G_PER_BLK, GROUP)` 后，即可直接与 `scale[:, :, None]`（`(B0, 1, 1)`）和对应的单组 `offset`（`(B0, 1, 1)`）广播反量化，再 `tl.reshape(..., (B0, 128))` 送入 `tl.dot`。
   - 注意此时 `B_MID = 128 < GROUP * FPINT = 1024`，单块只用到 `offset` 中 1 个 `int32` 里的**某 1 个 4-bit 槽位**，因此在 `offset` 端应改用标量偏移 `off_word = l_start // 1024` 与单槽位移 `off_shift = ((l_start // 128) % 8) * 4` 提取单个 `(B0, 1)` 零点，无需一次性展开整个 `offset` 字。

</details>

<details><summary>Q3：为什么上游测试配置将 Puzzle 11 的 B_MID = 16 提高到了 Puzzle 12 的 B_MID = 64？如果强行把 B_MID 改回 16，主参考题解的哪一行会失败？</summary>

1. **设为 `B_MID = 64` 的原因**：每个 `offset` 的 `int32` 打包了 `FPINT = 8` 个分组零点，每个分组涵盖 `GROUP = 8` 个权重，因此**单个 `offset` 机器字的最小完整覆盖跨度是 `GROUP * FPINT = 64` 个内积元素**。令 `B_MID = 64` 可以让每轮循环恰好完整消费每行 1 个 `offset` `int32`、8 个 `scale` 与 8 个 `weight` `int32`，没有任何跨块拆字开销。
2. **改回 `B_MID = 16` 的失败点**：主解中 `OFF_PER_BLK = B_MID // (GROUP * FPINT) = 16 // 64 = 0`，随后 `tl.arange(0, 0)` 会立即触发编译/运行时错误（Triton 要求 `tl.arange` 长度为正的 2 的幂次）。此时需按上文策略 B（或对 `offset` 单独改用 `((l_start // GROUP + tl.arange(0, G_PER_BLK)) % FPINT) * 4` 按槽位提取）来适配小 `B_MID`。

</details>

<details><summary>Q4：在 7B 模型单批自回归解码（batch = 1，激活几乎为向量）场景下，把全连接层从 FP16 改为 W4A16（GROUP = 128, FP16 scale, INT4 zero_point）并在 Triton 单核内融合反量化，相比非融合实现（先反量化到 HBM 再调 cuBLAS）理论上能快多少倍？</summary>

单批解码处于极端 Memory-Bound 区间，端到端延迟几乎正比于权重相关的 HBM 读写总字节数：

1. **融合 W4A16 内核**：每个权重从 HBM 读取的等效位宽为 $4 + (16 + 4)/128 = 4.15625\text{ bit} \approx 0.5195\text{ B}$，反量化在寄存器完成、零中间写回。
2. **非融合实现**（先读打包权重和参数到片上解包，写回 FP16 权重 `2 B/weight` 到 HBM，再由 cuBLAS 读出 `2 B/weight`）：总 HBM 流量为 $0.5195 + 2 + 2 = 4.5195\text{ B/weight}$。
3. **理论带宽加速比**：
   - 融合 W4A16 相对非融合 W4A16：$4.5195 / 0.5195 \approx \mathbf{8.7\times}$；
   - 融合 W4A16 相对原生 FP16：$2.0 / 0.5195 \approx \mathbf{3.85\times}$。

这也解释了为什么量化算法必须与底层融合核函数配套落地——脱离融合内核，低比特存储只能省静态显存容量，无法兑现推理吞吐收益。

</details>

<div class="takeaway">
<div class="box-label">核心收束与双轨回顾</div>

Triton Puzzle 12 为整套 26 题画上了现代 AI 系统工程的收官句号：**通过紧凑加载打包 `int32`（`weight`、`offset`）与分组 `scale`，利用两指令单周期算术右移掩码 `(x >> shifts) & 0xF` 在片上寄存器完成无损 4-bit 解包与分组反量化，经保序 `tl.reshape` 直接喂给 `tl.dot`，彻底消除反量化权重落盘 HBM 的带宽开销**。

- **回看标准分块矩阵乘**：[Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/) —— 对照无量化 3D 批处理 `tl.dot` 分块循环结构；
- **回看另一大融合里程碑**：[Triton Puzzle 9：Simple FlashAttention](../triton-p09-flashattn/) —— 对比“免物化中间注意力矩阵”与“免物化反量化权重矩阵”两大算子融合范式；
- **双轨对照底层硬件**：[GPU Puzzle 14：Matrix Multiply](../gpu-p14-matmul/) —— 回到 CUDA 线程级视角，重温显式 Shared Memory 滑窗与双 `syncthreads()` 屏障如何被 Triton 编译器封装到一条 `tl.dot` 之后；
- **返回总览地图**：[GPU × Triton Puzzles 交互精学指南总览](../) —— 检索全部 26 题双轨索引与能力进阶路线。

</div>
