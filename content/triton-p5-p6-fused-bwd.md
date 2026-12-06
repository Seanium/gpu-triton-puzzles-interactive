---
title: Triton Puzzles 5–6：Fused Outer Mul 与反向传播
---

在 Triton Puzzles 1–4 中，我们掌握了 `tl.program_id`、`tl.arange`、2D 指针网格广播与越界掩码（Mask）。从本章开始，我们进入 GPU 高性能内核最核心的两大工程主题：**算子融合（Kernel Fusion）**与**融合反向传播（Fused Backward + Activation Recomputation）**。

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">Puzzle 5 · 融合外积乘 + ReLU</div>

将外积乘法与 ReLU 激活合并进同一个 2D 分块内核，中间矩阵全程停留在片上寄存器（Register File），HBM 显存读写量直降 **$3\times$**。

</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">Puzzle 6 · 融合反向传播（求 dx）</div>

手写 `z = relu(x * y[:, None])` 的反向核函数：不在显存保存前向中间激活，而是在寄存器中即时重算门控条件 `x * y > 0` 并按链式法则直接输出 `dx`。

</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">从 1D 向量到 2D 矩阵的规格切换</div>

Puzzle 5 的输入 `x` 是 1D 向量 `(100,)`，而 Puzzle 6 的输入 `x` 变为 2D 矩阵 `(90, 100)`——精准对照 `spec` 是避免指针越界与维度错配的前提。

</div>
</div>

---

## Puzzle 5：Fused Outer Multiplication（融合外积乘与 ReLU）

### 原题规格与约束

Puzzle 5 要求对一个行向量 $x$（长度 $N_0$）与一个列向量 $y$（长度 $N_1$）计算外积，并在**同一个 Triton 内核**内直接融合 ReLU 非线性激活。原题数学定义如下（注：原题数学式采用 1-based 下标 $1\ldots N_0$，实际 PyTorch 与 Triton 实现均为 0-based 下标 $0\ldots N_0 - 1$）：

$$z_{j, i} = \operatorname{relu}(x_i \times y_j) \quad \text{for } i = 1\ldots N_0,\ j = 1\ldots N_1$$

**上游参考规格（`mul_relu_block_spec`）与内核启动配置：**

```python
def mul_relu_block_spec(
    x: Float32[Tensor, "100"],
    y: Float32[Tensor, "90"]
) -> Float32[Tensor, "90 100"]:
    return torch.relu(x[None, :] * y[:, None])

@triton.jit
def mul_relu_block_kernel(
    x_ptr, y_ptr, z_ptr,
    N0, N1,
    B0: tl.constexpr, B1: tl.constexpr
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    # TODO: add implementation
    return

test(mul_relu_block_kernel, mul_relu_block_spec, nelem={"N0": 100, "N1": 90})
```

| 配置项 | 具体参数 / 约束 | 说明 |
| :--- | :--- | :--- |
| 输入张量 `x` | `Float32[100]`（$N_0 = 100$） | 沿输出矩阵列方向（最内层连续维）广播 |
| 输入张量 `y` | `Float32[90]`（$N_1 = 90$） | 沿输出矩阵行方向（外层维，步长 `stride = N0`）广播 |
| 输出张量 `z` | `Float32[90, 100]`（$N_1 \times N_0$） | 行优先（Row-major）存储，元素 $(j, i)$ 偏移为 $j \cdot N_0 + i$ |
| 默认分块尺寸 | `B0 = 32`，`B1 = 32` | 测试框架 `test()` 在未显式传入 `B` 时自动将 `B0, B1` 设为 `32` |
| 启动 Grid | `(cdiv(100, 32), cdiv(90, 32), 1) = (4, 3, 1)` | 共启动 $4 \times 3 = 12$ 个 2D Program 实例 |
| 测试数值分布 | `torch.rand(*shape) - 0.5` $\in [-0.5, 0.5)$ | 同时覆盖正值与负值，确保 ReLU 截断分支被充分检验；输出缓冲区初始化为非零随机值，所有有效位置必须完整覆写 |

### 原版可视化图解

![Triton Puzzle 5：2D 分块外积乘与 ReLU 融合的块网格与越界区域示意图](/assets/images/triton/triton_puzzle_5_fused_outer_multiplication_c26_0.png)

观察原版示意图中的几何对应关系：

1. **蓝色向量 `x`**：被划分为 $4$ 个长度为 $B_0 = 32$ 的块（编号 $1\text{–}4$），总覆盖 $4 \times 32 = 128$ 个槽位，因此第 $4$ 个块（`pid_0 = 3`）有 $128 - 100 = 28$ 个槽位超出黑色外框（有效范围 $N_0 = 100$）。
2. **粉色向量 `y`**：被划分为 $3$ 个长度为 $B_1 = 32$ 的块（编号 $1\text{–}3$），总覆盖 $3 \times 32 = 96$ 个槽位，因此第 $3$ 个块（`pid_1 = 2`）有 $96 - 90 = 6$ 个槽位超出黑色外框（有效范围 $N_1 = 90$）。
3. **绿色输出矩阵 `z`**：形成 $3 \times 4$ 共 $12$ 个 $32 \times 32$ 的 2D 分块。左上角块 `(pid_1=0, pid_0=0)`（图中标为 `1,1`）完全落在有效张量内部；而最右一列（`pid_0 = 3`）和最底一行（`pid_1 = 2`）的分块均悬垂在张量边界之外，必须通过 2D 掩码拦截越界写回。

### 算子融合（Kernel Fusion）的 HBM 带宽与算术强度推导

在 PyTorch 急切执行（Eager Mode）下，`torch.relu(x[None, :] * y[:, None])` 会被拆分为两个独立启动的 GPU 内核：先启动乘法内核将中间矩阵 `tmp` 完整写入 HBM，再启动 ReLU 内核将 `tmp` 从 HBM 完整读回、清零负值后再把 `z` 写回 HBM。

<div markdown="1" class="formula-card">
<div class="box-label">HBM 访存量与算术强度（Arithmetic Intensity）定量推导</div>

设输入为 FP32（每元素 $4\text{ Bytes}$），输出矩阵尺寸为 $N_1 \times N_0$，并假设输入向量在 L2 Cache 充分命中（冷访存下界）：

1. **非融合双内核（Unfused: OuterMul + ReLU）**：
   - **Kernel 1（OuterMul）**：读 $x$（$N_0$）、读 $y$（$N_1$），**写中间矩阵 `tmp`（$N_1 N_0$）**。
   - **Kernel 2（ReLU）**：**读中间矩阵 `tmp`（$N_1 N_0$）**，写最终输出 $z$（$N_1 N_0$）。
   - 总 HBM 访存字节数：

$$\text{Bytes}_{\text{unfused}} = 4 \cdot \big((N_0 + N_1) + 3 N_1 N_0\big)$$

2. **融合单内核（Fused Triton Kernel）**：
   - 读 $x$（$N_0$）、读 $y$（$N_1$）进入片上寄存器；在寄存器内直接完成 `prod = x[None, :] * y[:, None]` 与 `z = tl.where(prod > 0, prod, 0.0)`，**中间矩阵 `prod` 从未离开寄存器文件（Register File）**；仅将 $z$（$N_1 N_0$）写回 HBM 一次。
   - 总 HBM 访存字节数：

$$\text{Bytes}_{\text{fused}} = 4 \cdot \big((N_0 + N_1) + N_1 N_0\big)$$

3. **带宽压缩比与算术强度变化**：
   - 每个输出元素执行 $1$ 次浮点乘与 $1$ 次比较选择（约 $2\text{ ops}$）。当 $N_0, N_1 \gg 1$ 时，$N_0 + N_1 \ll N_1 N_0$：

$$\frac{\text{Bytes}_{\text{unfused}}}{\text{Bytes}_{\text{fused}}} \approx \frac{3 N_1 N_0}{N_1 N_0} = 3\times$$

$$\text{AI}_{\text{unfused}} \approx \frac{2 N_1 N_0}{12 N_1 N_0} = 0.167\text{ ops/Byte} \quad \longrightarrow \quad \text{AI}_{\text{fused}} \approx \frac{2 N_1 N_0}{4 N_1 N_0} = 0.50\text{ ops/Byte}$$

</div>

| 指标对比 | 非融合两步执行（Mul → HBM → ReLU） | Puzzle 5 融合单内核 | 硬件收益 |
| :--- | :--- | :--- | :--- |
| 内核启动次数 | $2$ 次（含两次 Host-Device 调度与同步栅栏） | $1$ 次 | 消除一次 Launch Overhead |
| 显存中需物化的中间矩阵 | `tmp` 占 $4 N_1 N_0$ Bytes | $0$ Bytes（仅驻留于各 SM 寄存器） | 峰值显存占用减半 |
| 小规模测试（$90 \times 100$）冷访存 | $108{,}760\text{ B}$ | $36{,}760\text{ B}$ | 访存量降低 $2.96\times$ |
| 真实大模型规模（$4096 \times 4096$） | $192.03\text{ MB}$ | $64.03\text{ MB}$ | 节省 $128\text{ MB}$ HBM 流量（**$3.0\times$**） |

<div markdown="1" class="intuition-box">
<div class="box-label">硬件性能本质：为何 3× HBM 流量削减几乎等价于 3× 加速</div>

现代数据中心 GPU（如 NVIDIA A100/H100）的 FP32 算力与 HBM 带宽之比（Roofline 拐点 / Ridge Point）通常超过 $10\text{–}30\text{ FLOP/Byte}$（Tensor Core 下更是 $> 100\text{ FLOP/Byte}$）。无论是 $0.167$ 还是 $0.50\text{ ops/Byte}$，外积乘加 ReLU 都处于极度 **Memory-Bound（显存带宽受限）** 区域——计算单元几乎全程空闲，执行时间由 HBM 传输字节数直接决定。因此，消除中间矩阵的一写一读，在真实 GPU 上可直接换来接近 $3\times$ 的端到端加速。

</div>

### 2D 指针索引与掩码推导

对于任意一个 Program 实例 `(pid_0, pid_1)`：

<div markdown="1" class="formula-card">
<div class="box-label">Puzzle 5 块内坐标、指针偏移与掩码公式</div>

1. **一维轴偏移与一维掩码**：

$$\text{off}_0 = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1], \qquad \text{mask}_0 = (\text{off}_0 < N_0)$$

$$\text{off}_1 = \text{pid}_1 \cdot B_1 + [0, 1, \dots, B_1 - 1], \qquad \text{mask}_1 = (\text{off}_1 < N_1)$$

2. **片上寄存器广播与融合计算**（张量形状变化一目了然）：
   - `x` 加载后形状为 `(B0,)`，升维 `x[None, :]` 变为 `(1, B0)`；
   - `y` 加载后形状为 `(B1,)`，升维 `y[:, None]` 变为 `(B1, 1)`；
   - 乘法 `prod = x[None, :] * y[:, None]` 自动广播为 `(B1, B0)`；
   - 融合 ReLU：`z = tl.where(prod > 0, prod, 0.0)`，保持 `(B1, B0)` 不变。
3. **二维行优先写回偏移与联合掩码**（形状均为 `(B1, B0)`）：

$$\text{off}_z = \text{off}_1[:, \text{None}] \cdot N_0 + \text{off}_0[\text{None}, :]$$

$$\text{mask}_z = \text{mask}_1[:, \text{None}] \mathbin{\&} \text{mask}_0[\text{None}, :]$$

</div>

{% details 思路提示（先思考再展开） %}

1. **复用 Puzzle 4 的 2D 分块骨架**：本题的加载、广播与写回寻址与 Puzzle 4（Outer Vector Add Block）完全一致，唯一的算术差异是把加法 `+` 替换为乘法 `*` 再衔接 ReLU。
2. **明确轴与步长**：`z` 的形状是 `(90, 100) = (N1, N0)`，即第 0 维（行）长度为 `N1`，第 1 维（列）长度为 `N0`。因此行偏移 `off_1` 需要乘以行跨度（stride）`N0`，列偏移 `off_0` 跨度为 `1`。
3. **在 Triton 中表达 ReLU**：Triton 的 `tl` 命名空间里没有 `tl.relu` 内置函数；请使用 `tl.where(prod > 0, prod, 0.0)` 或 `tl.maximum(prod, 0.0)`，注意常量写成浮点数 `0.0` 以维持 `fp32` 类型。
4. **越界加载填充值**：在 `tl.load(..., mask=..., other=0.0)` 中显式指定 `other=0.0`，避免未初始化的越界通道把脏数据或 `NaN` 带入寄存器运算。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
@triton.jit
def mul_relu_block_kernel(
    x_ptr, y_ptr, z_ptr,
    N0, N1,
    B0: tl.constexpr, B1: tl.constexpr
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # 1. 计算当前 2D Block 负责的列坐标 off_0 (B0,) 与行坐标 off_1 (B1,)
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    off_1 = pid_1 * B1 + tl.arange(0, B1)
    mask_0 = off_0 < N0
    mask_1 = off_1 < N1

    # 2. 从 HBM 分别加载 1D 向量切片到寄存器，越界通道填 0.0
    x = tl.load(x_ptr + off_0, mask=mask_0, other=0.0)   # shape: (B0,)
    y = tl.load(y_ptr + off_1, mask=mask_1, other=0.0)   # shape: (B1,)

    # 3. 寄存器内 2D 广播外积乘 + 融合 ReLU（零 HBM 中间写回）
    prod = x[None, :] * y[:, None]                       # shape: (B1, B0)
    z = tl.where(prod > 0, prod, 0.0)                    # 等价于 tl.maximum(prod, 0.0)

    # 4. 计算行优先 2D 线性地址与联合边界掩码，一次性写回 HBM
    off_z = off_1[:, None] * N0 + off_0[None, :]         # shape: (B1, B0)
    mask_z = mask_1[:, None] & mask_0[None, :]           # shape: (B1, B0)
    tl.store(z_ptr + off_z, z, mask=mask_z)
```

**逐行要点剖析：**

- **第 10–13 行**：`off_0` 对应列维 `N0`（`stride = 1`），`off_1` 对应行维 `N1`（`stride = N0`）。两个 1D 掩码分别保护各自的 1D 向量加载，绝不能互换。
- **第 16–17 行**：每个 Program 只加载 $B_0 = 32$ 个 `x` 元素与 $B_1 = 32$ 个 `y` 元素（合计 $64$ 个 FP32，仅 $256\text{ B}$），却能在片上合成 $B_1 \times B_0 = 1024$ 个输出元素，数据复用率高达 $16\times$。
- **第 20–21 行**：`tl.where(prod > 0, prod, 0.0)` 在编译为 PTX 时会生成无分支的谓词选择指令（`setp.gt.f32` + `selp.f32`），不会产生任何 Warp 分支发散（Warp Divergence）。对于有限浮点数，`tl.maximum(prod, 0.0)` 与之完全等价（二者仅在输入为 `-0.0` 或 `NaN` 时有细微语义差别，且 `tl.where` 在所有版本的 `triton-viz` 解释器中兼容性最稳妥）。
- **第 24–26 行**：`off_z` 中乘以的是 `N0`（列数，即每行的元素个数），而不是 `N1` 或 `B0`。`mask_z` 通过按位与 `&` 将行有效性与列有效性广播组合为 `(B1, B0)` 布尔矩阵，精确屏蔽悬垂块中所有越界写入。

{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **踩坑 1：用 1D 总长度掩码 `off_z < N0 * N1` 代替 2D 联合掩码**。这是 2D 内核最隐蔽的致命 Bug。当 `pid_0 = 3`、`pid_1 = 0` 时，第 $0$ 行的越界列 `off_0 = 100` 对应的线性地址是 `0 * 100 + 100 = 100 < 9000`，`off_z < N0 * N1` 判定为 `True`！结果该块会把第 $0$ 行的越界垃圾数据**覆写到第 $1$ 行的合法位置 `z[1, 0]`**，造成相邻行数据静默损坏。必须严格使用 `(off_1[:, None] < N1) & (off_0[None, :] < N0)`。
- **踩坑 2：误用 Python 关键字 `and` 组合掩码**。Triton 张量掩码的逐元素逻辑与必须使用按位运算符 `&`（并注意运算符优先级：比较运算符 `<` 优先级高于 `&`，但显式加括号 `(off_1[:, None] < N1) & (off_0[None, :] < N0)` 更不易出错）。
- **硬件洞察 · 写合并（Coalesced Write）与轴映射**：将 `pid_0` / `B0` 绑定在连续列维 `N0` 上，使得同一 Warp 内连续线程在 `tl.store` 时访问相邻的 4 字节地址，自然合并为最少的 128-byte Cache Line 事务；同时，`x` 的同一切片被纵向 3 个块共享、`y` 的同一切片被横向 4 个块共享，均可在 L2 Cache 中高效命中，无需反复穿透到 HBM。

---

## Puzzle 6：Fused Outer Multiplication - Backwards（融合反向传播）

### 原题规格与约束

Puzzle 6 要求手写融合乘加 ReLU 的**反向传播内核（Backward Kernel）**，给定前向输入 `x`、`y` 以及上游回传梯度 `dz`，计算输出梯度 `dx`。

<div markdown="1" class="intuition-box">
<div class="box-label">审题必读：Puzzle 6 与 Puzzle 5 的张量形状发生了关键变化！</div>

请务必以原题的 PyTorch 参考规格 `mul_relu_block_back_spec` 与示意图为准，**不要沿用 Puzzle 5 中 `x` 为 1D 向量的惯性思维**：

- 在 Puzzle 5 中，`x` 是 1D 向量 `(100,)`，计算外积 `x[None, :] * y[:, None]`。
- 在 **Puzzle 6** 中，`x` 是 **2D 矩阵 `(90, 100)`**（即 $N_1 \times N_0$），`y` 是 **1D 向量 `(90,)`**（即 $N_1$），前向计算为矩阵每一行乘以对应标量再过 ReLU：`z = torch.relu(x * y[:, None])`！
- 原题文字描述中写着 *"multiplies a matrix with a row vector"*，且原题公式里的下标简写为了 $x_i \times y_j$ 与 $dx_{i, j}$；但对照下方 PyTorch `spec` 与原版图解可以看到，精确的 0-based 数学关系是：

$$z_{j, i} = \operatorname{relu}(x_{j, i} \times y_j), \qquad \mathrm{d}x_{j, i} = \frac{\partial z_{j, i}}{\partial x_{j, i}} \cdot \mathrm{d}z_{j, i}, \qquad j \in [0, N_1),\ i \in [0, N_0)$$

</div>

**上游参考规格（`mul_relu_block_back_spec`）与内核启动配置：**

```python
def mul_relu_block_back_spec(
    x: Float32[Tensor, "90 100"],
    y: Float32[Tensor, "90"],
    dz: Float32[Tensor, "90 100"]
) -> Float32[Tensor, "90 100"]:
    x = x.clone()
    y = y.clone()
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    z = torch.relu(x * y[:, None])
    z.backward(dz)
    dx = x.grad
    return dx

@triton.jit
def mul_relu_block_back_kernel(
    x_ptr, y_ptr, dz_ptr, dx_ptr,
    N0, N1,
    B0: tl.constexpr, B1: tl.constexpr
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    # TODO: add implementation
    return

test(mul_relu_block_back_kernel, mul_relu_block_back_spec, nelem={"N0": 100, "N1": 90})
```

| 配置项 | 具体参数 / 约束 | 说明 |
| :--- | :--- | :--- |
| 输入张量 `x` | `Float32[90, 100]`（$N_1 \times N_0$） | **2D 矩阵**，行跨度为 `N0 = 100`，列跨度为 `1` |
| 输入张量 `y` | `Float32[90]`（$N_1$） | **1D 向量**，按行索引 $j$ 广播到整行（`y[:, None]`） |
| 上游梯度 `dz` | `Float32[90, 100]`（$N_1 \times N_0$） | 与前向输出 $z$ 同形的 2D 梯度矩阵 $\frac{\partial \mathcal{L}}{\partial z}$ |
| 输出梯度 `dx` | `Float32[90, 100]`（$N_1 \times N_0$） | 仅输出 `x.grad`（**不计算 `dy`**） |
| 默认分块与 Grid | `B0 = 32, B1 = 32`，`grid = (4, 3, 1)` | 与 Puzzle 5 相同的 $3 \times 4$ 分块布局 |

### 原版可视化图解

![Triton Puzzle 6：2D 矩阵与向量融合乘法 ReLU 反向传播（计算 dx）的张量分块示意图](/assets/images/triton/triton_puzzle_6_fused_outer_multiplication__c29_0.png)

对照原版图解确认每个张量的分块结构：

1. **左上蓝色 $3 \times 4$ 块网格**：对应 2D 输入矩阵 `x`（以及同形的 2D 上游梯度 `dz`），每个 Program `(pid_0, pid_1)` 均读取一个 $B_1 \times B_0 = 32 \times 32$ 的 2D 瓦片（Tile）。
2. **左下粉色 $3$ 块向量**：对应长度为 $N_1 = 90$ 的 1D 向量 `y`，由 `pid_1` 索引加载长度为 $B_1 = 32$ 的切片，随后沿列维广播为 `(B1, 1)`。
3. **右侧绿色 $3 \times 4$ 块网格**：对应 2D 输出梯度 `dx`，与 `x`、`dz` 共享完全相同的 2D 地址网格 `off_2d` 与联合边界掩码 `mask_2d`。

### 链式法则、ReLU 次梯度与前向重算（Rematerialization）推导

设标量损失为 $\mathcal{L}$，上游传入梯度为 $\mathrm{d}z_{j, i} = \frac{\partial \mathcal{L}}{\partial z_{j, i}}$。由于 `x` 本身已是 $N_1 \times N_0$ 的 2D 矩阵，元素 $x_{j, i}$ **只**流入单一输出 $z_{j, i}$（不存在跨列扇出/复用），因此无需任何规约求和，逐元素应用单变量链式法则即可：

<div markdown="1" class="formula-card">
<div class="box-label">链式法则与 ReLU 次梯度完整推导</div>

将前向计算拆解为两步：

$$u_{j, i} = x_{j, i} \cdot y_j, \qquad z_{j, i} = \operatorname{ReLU}(u_{j, i}) = \max(u_{j, i}, 0)$$

依据链式法则，损失对 $x_{j, i}$ 的偏导数为：

$$\mathrm{d}x_{j, i} = \frac{\partial \mathcal{L}}{\partial x_{j, i}} = \frac{\partial \mathcal{L}}{\partial z_{j, i}} \cdot \frac{\partial z_{j, i}}{\partial u_{j, i}} \cdot \frac{\partial u_{j, i}}{\partial x_{j, i}}$$

逐项展开局部导数：

1. **ReLU 的局部导数（PyTorch 次梯度约定）**：在不可微点 $u = 0$ 处，PyTorch 的 `relu` 反向算子采用**严格大于零**判据，即次梯度取 $0$：

$$\frac{\partial z_{j, i}}{\partial u_{j, i}} = \mathbf{1}[u_{j, i} > 0] = \begin{cases} 1, & x_{j, i} \cdot y_j > 0 \\ 0, & x_{j, i} \cdot y_j \le 0 \end{cases}$$

2. **乘法对 $x_{j, i}$ 的局部导数**：

$$\frac{\partial u_{j, i}}{\partial x_{j, i}} = y_j$$

3. **合并得到最终融合反向公式**：

$$\mathrm{d}x_{j, i} = \mathbf{1}[x_{j, i} \cdot y_j > 0] \cdot y_j \cdot \mathrm{d}z_{j, i} = \begin{cases} y_j \cdot \mathrm{d}z_{j, i}, & x_{j, i} \cdot y_j > 0 \\ 0, & x_{j, i} \cdot y_j \le 0 \end{cases}$$

</div>

**为什么本核函数只求 `dx` 而不求 `dy`？**

如果同时需要求 `y.grad`，由于标量 $y_j$ 广播参与了第 $j$ 行全部 $N_0$ 个输出的计算，按多元链式法则必须沿列轴累加所有分支的梯度：

$$\mathrm{d}y_j = \sum_{i = 0}^{N_0 - 1} \mathbf{1}[x_{j, i} \cdot y_j > 0] \cdot x_{j, i} \cdot \mathrm{d}z_{j, i}$$

当 $N_0 > B_0$ 时，同一行的数据被切分在多个不同的 `pid_0` Program 中，无法仅靠单次 `tl.store` 完成——必须引入 **块内 `for` 循环归约**（这正是下一章 **Puzzle 7：Long Sum** 的核心主题）或全局原子加 `tl.atomic_add`。因此 Puzzle 6 刻意将 `x` 设为 2D 矩阵并只输出 `dx`，让你在不引入跨块归约的前提下先掌握融合反向与片上重算！

**融合反向的 HBM 带宽与显存节省分析（Activation Recomputation）：**

注意 `mul_relu_block_back_kernel` 的参数列表中**并没有传入前向输出 `z` 或前向乘积 `u`**——内核选择在寄存器中即时重算 `u = x * y[:, None]` 来恢复 ReLU 门控掩码。对比 PyTorch 非融合自动微分的两步反向内核：

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>非融合反向（ReLU_bwd → HBM → Mul_bwd）</h4>

- **Kernel 1（`relu_bwd`）**：读保存的 `z`（$N_1 N_0$）+ 读 `dz`（$N_1 N_0$）+ **写中间梯度 `du`（$N_1 N_0$）**。
- **Kernel 2（`mul_bwd` 求 `dx`）**：**读 `du`（$N_1 N_0$）** + 读 `y`（$N_1$）+ 写 `dx`（$N_1 N_0$）。
- 总冷访存量：$\mathbf{5 N_1 N_0 + N_1}$ 个元素（$20 N_1 N_0 + 4 N_1$ Bytes），且需额外开辟 $4 N_1 N_0$ Bytes 临时显存存放 `du`。

</div>
<div markdown="1" class="compare-card">
<h4>Puzzle 6 融合反向（片上重算门控）</h4>

- **单内核完成全部链式法则**：读 `x`（$N_1 N_0$）+ 读 `y`（$N_1$）+ 读 `dz`（$N_1 N_0$）+ 写 `dx`（$N_1 N_0$）。
- 在寄存器内仅多花 $1$ 条 `mul.f32` 重算 `u = x * y[:, None]`，彻底消除 `du` 的 HBM 往返。
- 总冷访存量：$\mathbf{3 N_1 N_0 + N_1}$ 个元素（$12 N_1 N_0 + 4 N_1$ Bytes），**HBM 流量直接削减 $40\%$（$1.67\times$ 带宽节省）**！

</div>
</div>

{% details 思路提示（先思考再展开） %}

1. **先核对每个指针的维度**：`x_ptr`、`dz_ptr`、`dx_ptr` 全部指向 `(N1, N0)` 的 2D 矩阵，共用同一个 `off_2d = off_1[:, None] * N0 + off_0[None, :]` 与 `mask_2d`；只有 `y_ptr` 指向 `(N1,)` 的 1D 向量，使用 `off_1` 与 `mask_1`。
2. **广播方向别写反**：`y` 的长度是 `N1`（行维），加载后形状是 `(B1,)`，与 `(B1, B0)` 的 `x` 或 `dz` 运算时必须写成 `y[:, None]`（形状 `(B1, 1)`），而不是 `y[None, :]`。
3. **门控条件看乘积符号，不是各自符号**：必须先算出前向预激活值 `u = x * y[:, None]`，再判断 `u > 0`。千万不要写成 `(x > 0) & (y[:, None] > 0)`——因为负负得正！
4. **用单次 `tl.where` 合并门控与乘法**：写成 `dx = tl.where(u > 0, y[:, None] * dz, 0.0)`，既省去一条浮点乘法指令，又避免当死神经元遇到极大/非有限上游梯度时产生 `0.0 * inf = NaN`。

{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
@triton.jit
def mul_relu_block_back_kernel(
    x_ptr, y_ptr, dz_ptr, dx_ptr,
    N0, N1,
    B0: tl.constexpr, B1: tl.constexpr
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # 1. 计算列/行坐标与 1D/2D 边界掩码
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    off_1 = pid_1 * B1 + tl.arange(0, B1)
    mask_0 = off_0 < N0
    mask_1 = off_1 < N1

    off_2d = off_1[:, None] * N0 + off_0[None, :]        # shape: (B1, B0)
    mask_2d = mask_1[:, None] & mask_0[None, :]          # shape: (B1, B0)

    # 2. 加载 2D 矩阵块 x, dz 与 1D 向量切片 y
    x = tl.load(x_ptr + off_2d, mask=mask_2d, other=0.0)   # shape: (B1, B0)
    y = tl.load(y_ptr + off_1, mask=mask_1, other=0.0)     # shape: (B1,)
    dz = tl.load(dz_ptr + off_2d, mask=mask_2d, other=0.0) # shape: (B1, B0)

    # 3. 寄存器内重算前向乘积 u = x * y[:, None]，再应用链式法则求 dx
    y_col = y[:, None]                                     # shape: (B1, 1)
    u = x * y_col                                          # shape: (B1, B0)
    dx = tl.where(u > 0, y_col * dz, 0.0)                  # shape: (B1, B0)

    # 4. 将梯度写回 dx_ptr 对应的 2D 瓦片
    tl.store(dx_ptr + off_2d, dx, mask=mask_2d)
```

**逐行要点剖析：**

- **第 16–17 行**：`x`、`dz`、`dx` 具有完全一致的物理布局 `(90, 100)`，复用同一套 `off_2d` 与 `mask_2d` 不仅让代码清晰，也让编译器（LLVM/PTX）复用相同的地址寄存器，降低寄存器压力（Register Pressure）。
- **第 20–22 行**：`x` 与 `dz` 均按行优先连续访存加载（沿 `off_0` 方向相邻线程访问连续 4-byte 内存，满足全局内存合并访问），`y` 只需加载 32 个元素即可供整个 $32 \times 32$ 瓦片复用 $32$ 次。
- **第 25–27 行**：
  - `u = x * y_col` 在寄存器内重算前向预激活值。
  - 若分步写为 `drelu = tl.where(u > 0, 1.0, 0.0); dx = drelu * y_col * dz`，在数值正常时结果一致，但多消耗一次 `mul.f32` 指令，且在 IEEE-754 浮点语义下若 `dz` 为 `Inf`/`NaN` 而 `u <= 0` 时会出现 `0.0 * Inf = NaN` 的梯度污染。
  - 直接写作 `dx = tl.where(u > 0, y_col * dz, 0.0)` 只需 1 次乘法 `y_col * dz` + 1 次谓词选择 `selp.f32`，指令更精简且数值更稳健。
- **第 30 行**：使用 `mask_2d` 将结果写回 `dx_ptr + off_2d`，保证 `triton-viz` 追踪零越界访问，且通过 `torch.allclose(dx, dx_, rtol=1e-3, atol=1e-3)` 验证。

{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **踩坑 1：把 ReLU 激活条件错写成 `(x > 0) & (y[:, None] > 0)`**。由于测试数据来自 `torch.rand(...) - 0.5` $\in [-0.5, 0.5)$，大约有 **$25\%$ 的元素满足 $x_{j, i} < 0$ 且 $y_j < 0$**。此时它们的乘积 $u_{j, i} = x_{j, i} y_j > 0$，ReLU 处于**激活区**，正确梯度应为 $y_j \cdot \mathrm{d}z_{j, i}$（非零）；若错写成 `(x > 0) & (y[:, None] > 0)`，这 $25\%$ 的元素会被错误置零导致测试失败！
- **踩坑 2：沿用 Puzzle 5 的 1D 方式加载 `x`**。如果在 Puzzle 6 中误写了 `x = tl.load(x_ptr + off_0, mask=mask_0)`，则所有行都会错误地只读取 `x` 的第 $0$ 行，导致第 $1\text{–}89$ 行的 ReLU 门控全部算错。
- **踩坑 3：ReLU 在零点使用 `>=` 而非 `>`**。PyTorch 的 `torch.relu` 反向实现严格定义 $\operatorname{ReLU}'(0) = 0$。写成 `u >= 0` 在随机浮点下虽偶发命中，但在包含精确 `0.0` 的稀疏张量或边界测试中会与 PyTorch Autograd 产生偏差。
- **硬件洞察 · 重算（Rematerialization）权衡**：在现代 GPU 上，1 次 FP32 乘法延迟极低且吞吐高达数十 TFLOPS，而从 HBM 额外读取一个 $N_1 \times N_0$ 矩阵的代价高出两个数量级。用“寄存器内 1 次重算乘法”换取“免去中间梯度 `du` 的 HBM 写回与重读”，正是 FlashAttention 与 PyTorch `torch.compile`（Inductor）实现反向加速的共同底层原则。

---

## 本章全景对照：Puzzle 5 vs Puzzle 6

| 对比维度 | Puzzle 5：Fused Outer Mul | Puzzle 6：Fused Outer Mul - Backwards |
| :--- | :--- | :--- |
| **核心计算** | $z_{j, i} = \operatorname{ReLU}(x_i \cdot y_j)$ | $\mathrm{d}x_{j, i} = \mathbf{1}[x_{j, i} y_j > 0] \cdot y_j \cdot \mathrm{d}z_{j, i}$ |
| **输入形状** | `x: (N0,)`, `y: (N1,)` | `x: (N1, N0)`, `y: (N1,)`, `dz: (N1, N0)` |
| **输出形状** | `z: (N1, N0)` | `dx: (N1, N0)` |
| **启动 Grid** | `(cdiv(N0, B0), cdiv(N1, B1), 1) = (4, 3, 1)` | `(cdiv(N0, B0), cdiv(N1, B1), 1) = (4, 3, 1)` |
| **是否需要跨块通信/归约** | 否（纯 2D 分块逐元素） | 否（求 `dx` 无需归约；若求 `dy` 则需沿 $N_0$ 归约） |
| **融合前 vs 融合后 HBM 流量** | $3 N_1 N_0 + N_0 + N_1 \to N_1 N_0 + N_0 + N_1$（**$3\times$ 缩减**） | $5 N_1 N_0 + N_1 \to 3 N_1 N_0 + N_1$（**$1.67\times$ 缩减**） |
| **核心 GPU 技术** | 寄存器内算子融合、零中间矩阵物化 | 链式法则融合、前向预激活片上重算、无分支 `selp` 门控 |

至此，所有 1D/2D 逐元素与融合内核都无需循环即可完成。在下一章 **Triton Puzzles 7–8** 中，我们将正式跨入**超长序列维度的 `for` 循环分块归约**（Long Sum 与 Online Softmax），解开类似上述 `dy` 跨块求和以及大规模 Softmax 数值稳定性的核心密码。
