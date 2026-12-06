---
title: Triton Puzzle 6：Fused Outer Mul Backward（反向传播核）
---

本节实现第一个手写**融合反向传播**（Fused Backward）Triton 核函数 `mul_relu_block_back_kernel`：针对二维矩阵 $x \in \mathbb{R}^{90 \times 100}$ 与列广播向量 $y \in \mathbb{R}^{90}$ 的前向融合运算 $z = \operatorname{ReLU}(x \odot y_{[:, \text{None}]})$，在给定上游梯度 $dz \in \mathbb{R}^{90 \times 100}$ 的条件下，于单个 2D 分块内核内同步完成前向激活门控重算与链式法则求导，直接输出输入梯度 $dx \in \mathbb{R}^{90 \times 100}$。

与 [Triton Puzzle 5：Fused Outer Multiplication](../triton-p05-fused-outer-mul/) 读取两条 1D 向量并输出一张 2D 矩阵不同，本题同时处理**两张 2D 矩阵**（`x` 与 `dz`）和**一条行对齐 1D 向量**（`y`），核心工程收益在于消除传统自动微分拆分为两个独立内核所产生的中间梯度张量 `du` 的 HBM 读写往返。

## 题目规格、张量布局与原版图示

上游 Notebook（Cell 28）给出的题目描述与数学规范如下：使用两个 Program ID 轴对计算空间进行二维分块，块尺寸 `B0` 小于 `N0`，块尺寸 `B1` 小于 `N1`，上游链式法则梯度 `dz` 的形状为 `N1` 行 `N0` 列：

$$f(x, y) = \operatorname{relu}(x_i \times y_j) \quad \text{for } i = 1 \ldots N_0,\ j = 1 \ldots N_1$$

$$dx_{i, j} = f_x'(x, y)_{i, j} \times dz_{i, j}$$

<div class="intuition-box">
<div class="box-label">勘误与精确对齐：原题文本记号 vs. PyTorch Spec 真实形态</div>

阅读上游 Cell 28 文字与 Cell 30 代码时，必须注意原题沿用自 Puzzle 5 的两处记号简写，实际实现须严格以 `mul_relu_block_back_spec` 的 `jaxtyping` 签名为准：

1. **输入 `x` 是 2D 矩阵而非 1D 向量**：Cell 28 文本称“vector `x` length `N0`”并写为 $x_i$，但在 Cell 30 的规范函数中，`x` 的真实类型是 `Float32[Tensor, "90 100"]`，即形状为 $(N_1, N_0) = (90, 100)$ 的二维矩阵。
2. **向量 `y` 沿列轴广播，行主序下标为 $(j, i)$**：`y` 的形状为 `(90,)`（长度 $N_1$），前向表达式 `torch.relu(x * y[:, None])` 将其扩展为 `(90, 1)` 后与 `(90, 100)` 的 `x` 逐元素相乘。在零基行主序坐标下，第 $j$ 行（$0 \le j < N_1$）、第 $i$ 列（$0 \le i < N_0$）的精确前向与梯度关系为：

$$z_{j, i} = \operatorname{ReLU}(x_{j, i} \cdot y_j), \qquad dx_{j, i} = \frac{\partial z_{j, i}}{\partial x_{j, i}} \cdot dz_{j, i}$$

</div>

本题全部张量形态、分块网格配置与评测判据汇总如下表：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入矩阵 `x`** | `Float32[Tensor, "90 100"]` | 形状 $(N_1, N_0)$，行步长 `N0 = 100`，列步长 `1`，值域 $[-0.5, 0.5)$ |
| **输入向量 `y`** | `Float32[Tensor, "90"]` | 形状 $(N_1,)$，沿第 1 维广播为 `y[:, None]`（形状 `(90, 1)`） |
| **上游梯度 `dz`** | `Float32[Tensor, "90 100"]` | 形状 $(N_1, N_0)$，即标量损失 $\mathcal{L}$ 对前向输出 $z$ 的偏导 $\partial \mathcal{L} / \partial z$ |
| **输出梯度 `dx`** | `Float32[Tensor, "90 100"]` | 对应核函数参数 `dx_ptr`，存放 $\partial \mathcal{L} / \partial x$，不计算 `dy` |
| **尺寸参数 `nelem`** | `{"N0": 100, "N1": 90}` | `N0` 为内层连续列维，`N1` 为外层行维（遵循 Triton-Puzzles 右到左轴命名） |
| **分块参数 `B`（默认）** | `{"B0": 32, "B1": 32}` | `test()` 检测到 `"N1" in nelem` 后自动补全 `B1 = 32` |
| **启动网格 `grid`** | `(4, 3, 1)` | $G_0 = \lceil 100 / 32 \rceil = 4$，$G_1 = \lceil 90 / 32 \rceil = 3$，共 $12$ 个 Program 实例 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 与 PyTorch Autograd `x.grad` 逐元素比对，并经 `triton_viz` 审计零越界访问 |

![Triton Puzzle 6 (Fused Outer Multiplication Backward) 分块数据流示意图：左上角 3 行 4 列蓝色圆角块网格（左上块标有 1,1）覆盖白色矩阵边框并在右侧与底侧略微溢出，对应被 (B1, B0)=(32, 32) 切分的 2D 输入矩阵 x 与上游梯度 dz；左下角横向排列的 3 个粉色圆角块（依次标有 1、2、3）对应长度为 N1=90 的 1D 向量 y；右侧 3 行 4 列绿色圆角块网格（左上块标有 1,1）对应同形态切分的 2D 输出梯度矩阵 dx](/assets/images/triton/triton_puzzle_6_fused_outer_multiplication__c29_0.png)

结合原版图示可以直观核对 2D 分块几何：

- **3×4 二维网格（蓝色与绿色）**：左上蓝色块阵表示形状 $(90, 100)$ 的 2D 输入张量（`x` 与同布局的 `dz`），右侧绿色块阵表示同形状的梯度输出 `dx`。水平方向 $4$ 块覆盖 $4 \times 32 = 128 > 100$ 列，竖直方向 $3$ 块覆盖 $3 \times 32 = 96 > 90$ 行；图示中第 $4$ 列与第 $3$ 行色块超出底层的白色张量边界框，精确对应需要布尔掩码屏蔽的越界尾部。
- **3 块行向切片（粉色 `1, 2, 3`）**：左下角 $3$ 个粉色块对应长度为 $N_1 = 90$ 的向量 `y`，仅沿 `pid_1 ∈ {0, 1, 2}` 切片。同一行上的 $4$ 个列块（`pid_0 = 0, 1, 2, 3`）共享同一段长度为 `B1 = 32` 的 `y` 切片，并在片上寄存器内向列维广播。

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 30）中 Puzzle 6 的完整规范函数、核函数骨架与测试调用：

```python
def mul_relu_block_back_spec(x: Float32[Tensor, "90 100"], y: Float32[Tensor, "90"],
                             dz: Float32[Tensor, "90 100"]) -> Float32[Tensor, "90 100"]:
    x = x.clone()
    y = y.clone()
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    z = torch.relu(x * y[:, None])
    z.backward(dz)
    dx = x.grad
    return dx

@triton.jit
def mul_relu_block_back_kernel(x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    # TODO: add implementation
    return

test(mul_relu_block_back_kernel, mul_relu_block_back_spec, nelem={"N0": 100, "N1": 90})
```

评测入口 `test(...)`（Cell 3）在本题中的执行链路包含四个关键细节：

1. **三输入一输出指针绑定**：`test()` 反射读取 `mul_relu_block_back_spec` 的参数表，依次构造 `x`（`90×100`）、`y`（`90`）、`dz`（`90×100`），再依据返回值注解分配输出缓冲区（`90×100`）作为第 4 个位置参数传入 `mul_relu_block_back_kernel`，自动绑定到形参 `dx_ptr`。
2. **零对称随机分布覆盖正负半轴**：四个张量均按 `torch.rand(*v) - 0.5` 生成，元素均匀分布在 $[-0.5, 0.5)$。由此，乘积 $x_{j, i} \cdot y_j$ 约有 $50\%$ 为正、$50\%$ 为负，能够充分验证 ReLU 反向门控在激活区与截断区的正确切换。
3. **以向量-雅可比积（VJP）作为黄金标准**：规范函数构造计算图后调用 `z.backward(dz)`，由 PyTorch Autograd 引擎计算标量损失隐式反向传播的向量-雅可比积 $J_x^{\top} dz$，并提取 `x.grad` 作为基准答案 `z_`。
4. **网格与双维追踪审计**：`test()` 计算 `grid = (triton.cdiv(100, 32), triton.cdiv(90, 32), 1) = (4, 3, 1)`，通过 `triton_viz.trace("tracer")` 启动 12 个 Program 实例；除数值误差满足 `rtol=1e-3, atol=1e-3` 外，任一 `tl.load` 或 `tl.store` 触及合法张量范围之外都会触发 `Invalid Access` 失败。

## 数学推导、2D 分块寻址与融合访存分析

### 1. 链式法则、ReLU 分段导数与 IEEE-754 选择原语

<div class="formula-card">
<div class="box-label">数学推导：融合外积乘 ReLU 的局部雅可比与链式法则展开</div>

设前向复合函数拆分为**广播乘法**与 **ReLU 激活**两级：

$$u_{j, i} = x_{j, i} \cdot y_j, \qquad z_{j, i} = \operatorname{ReLU}(u_{j, i}) = \max(0, u_{j, i}) = \begin{cases} u_{j, i}, & u_{j, i} > 0 \\ 0, & u_{j, i} \le 0 \end{cases}$$

其中 $j \in \{0, 1, \dots, N_1 - 1\}$，$i \in \{0, 1, \dots, N_0 - 1\}$。给定标量目标函数 $\mathcal{L}(z)$ 及其上游梯度 $dz_{j, i} = \frac{\partial \mathcal{L}}{\partial z_{j, i}}$，根据多元微积分链式法则：

$$dx_{j, i} = \frac{\partial \mathcal{L}}{\partial x_{j, i}} = \sum_{j'=0}^{N_1 - 1} \sum_{i'=0}^{N_0 - 1} \frac{\partial \mathcal{L}}{\partial z_{j', i'}} \cdot \frac{\partial z_{j', i'}}{\partial x_{j, i}}$$

由于前向输出 $z_{j', i'}$ 仅依赖同坐标元素 $x_{j', i'}$ 而与所有 $(j', i') \ne (j, i)$ 无关，雅可比矩阵 $\frac{\partial z}{\partial x}$ 严格为**对角矩阵**，即当 $(j', i') \ne (j, i)$ 时 $\frac{\partial z_{j', i'}}{\partial x_{j, i}} = 0$。双重求和坍缩为单一项：

$$dx_{j, i} = dz_{j, i} \cdot \frac{\partial z_{j, i}}{\partial u_{j, i}} \cdot \frac{\partial u_{j, i}}{\partial x_{j, i}}$$

分别展开两级局部偏导：

1. **ReLU 分段导数（次梯度约定）**：在 $u \ne 0$ 处 $\operatorname{ReLU}$ 光滑可微；在 $u = 0$ 处其 Clarke 次微分集合为 $[0, 1]$。PyTorch `torch.relu` 反向实现统一取右开左闭的次梯度 $\left.\frac{d}{du}\operatorname{ReLU}(u)\right|_{u=0} = 0$，因此必须使用**严格大于号** `u > 0`：
   $$\frac{\partial z_{j, i}}{\partial u_{j, i}} = \mathbb{I}(u_{j, i} > 0) = \begin{cases} 1, & x_{j, i} \cdot y_j > 0 \\ 0, & x_{j, i} \cdot y_j \le 0 \end{cases}$$
2. **乘法局部偏导**：将 $y_j$ 视为对 $x_{j, i}$ 的常量系数，直接得：
   $$\frac{\partial u_{j, i}}{\partial x_{j, i}} = \frac{\partial (x_{j, i} \cdot y_j)}{\partial x_{j, i}} = y_j$$

代回链式法则，得到融合反向核的最终闭式表达式：

$$dx_{j, i} = dz_{j, i} \cdot \mathbb{I}(x_{j, i} \cdot y_j > 0) \cdot y_j = \begin{cases} y_j \cdot dz_{j, i}, & x_{j, i} \cdot y_j > 0 \\ 0, & x_{j, i} \cdot y_j \le 0 \end{cases}$$

</div>

在 Triton 中，上述分段表达式存在两种等价的代数写法，但在底层指令数与 IEEE-754 边界行为上存在关键差异：

| 表达式写法 | PTX 级指令语义 | 浮点运算数（每元素） | 当 `u <= 0` 且 `dz = Inf/NaN` 时的结果 |
| :--- | :--- | :--- | :--- |
| `df = tl.where(u > 0, 1.0, 0.0); dx = df * y[:, None] * dz` | `setp` + `selp` + 两次 `mul.f32` | 3 次乘法（含算 `u`）+ 1 次比较 + 1 次选择 | `0.0 * Inf = NaN`（异常污染梯度） |
| `dx = tl.where(u > 0, y[:, None] * dz, 0.0)` | `setp` + 一次 `mul.f32` + `selp.f32` | 2 次乘法（含算 `u`）+ 1 次比较 + 1 次选择 | 严格返回 `0.0`（门控屏蔽非有限值） |

因此生产级反向核优先采用单次 `tl.where(u > 0, y[:, None] * dz, 0.0)`，既减少一条浮点乘法指令，又避免零乘无穷产生的 `NaN` 传播。

<details><summary>展开推导：为什么本题只输出 dx，而同时求 dy 会引发跨块归约与竞态？</summary>

在前向运算 $z_{j, i} = \operatorname{ReLU}(x_{j, i} \cdot y_j)$ 中，标量 $y_j$ 沿第 $1$ 维被广播到整行全部 $N_0 = 100$ 个输出元素 $z_{j, 0}, z_{j, 1}, \dots, z_{j, N_0 - 1}$。根据自动微分的一条普适对偶定律：**前向的广播（Broadcast）在反向必然对应归约（Reduction）**。

对 $y_j$ 应用多元链式法则，雅可比矩阵不再是对角阵，必须沿全部 $N_0$ 列求和：

$$dy_j = \frac{\partial \mathcal{L}}{\partial y_j} = \sum_{i=0}^{N_0 - 1} \frac{\partial \mathcal{L}}{\partial z_{j, i}} \cdot \frac{\partial z_{j, i}}{\partial u_{j, i}} \cdot \frac{\partial u_{j, i}}{\partial y_j} = \sum_{i=0}^{N_0 - 1} dz_{j, i} \cdot \mathbb{I}(x_{j, i} \cdot y_j > 0) \cdot x_{j, i}$$

在当前 `grid = (4, 3, 1)` 的 2D 分块拓扑下，同一行块 `pid_1` 被横向拆分为 $G_0 = 4$ 个独立并发的 Program 实例（`pid_0 = 0, 1, 2, 3`）：

- **求 `dx` 完全无跨块依赖**：4 个列块各自写入互不相交的列区间 `[0..31]`、`[32..63]`、`[64..95]`、`[96..99]`，零通信、零竞态。
- **求 `dy` 存在跨块写冲突**：4 个列块都会对同一段内存地址 `dy_ptr + off_1` 贡献部分和。如果直接调用 `tl.store`，将产生严重的**写-写数据竞态**（后完成块覆盖先完成块）；若要正确累加，要么引入 `tl.atomic_add`（增加显存原子锁竞争且浮点累加顺序非确定），要么改用固定行维、沿列维 `for` 循环归约的单轴内核——后者正是下一题 [Triton Puzzle 7：Long Sum](../triton-p07-long-sum/) 要引入的核心编程范式。

</details>

### 2. 2D 网格划分、行主序指针步长与四类块区域

<div class="formula-card">
<div class="box-label">索引几何：行主序 2D 指针公式、合并访存与尾部掩码统计</div>

**1. 网格维度与有效/越界槽位精确核算**

给定 $N_0 = 100$、$N_1 = 90$ 与默认块尺寸 $B_0 = 32$、$B_1 = 32$：

$$G_0 = \left\lceil \frac{N_0}{B_0} \right\rceil = \left\lceil \frac{100}{32} \right\rceil = 4 \quad (\text{pid}_0 \in \{0, 1, 2, 3\})$$

$$G_1 = \left\lceil \frac{N_1}{B_1} \right\rceil = \left\lceil \frac{90}{32} \right\rceil = 3 \quad (\text{pid}_1 \in \{0, 1, 2\})$$

全部 $G_0 \times G_1 = 12$ 个 Program 实例共覆盖 $(G_1 B_1) \times (G_0 B_0) = 96 \times 128 = 12{,}288$ 个逻辑槽位，其中有效元素为 $N_1 \times N_0 = 9{,}000$ 个，被双维掩码屏蔽的越界槽位共 $12{,}288 - 9{,}000 = 3{,}288$ 个（占比 $26.76\%$）。按边界位置可分为四类块：

- **内部满载块**（$\text{pid}_0 \in \{0, 1, 2\},\ \text{pid}_1 \in \{0, 1\}$，共 $6$ 块）：每块有效 $32 \times 32 = 1{,}024$ 槽位，合计 $6{,}144$；
- **右边界块**（$\text{pid}_0 = 3,\ \text{pid}_1 \in \{0, 1\}$，共 $2$ 块）：列有效宽 $100 - 96 = 4$，每块有效 $32 \times 4 = 128$ 槽位，合计 $256$；
- **底边界块**（$\text{pid}_0 \in \{0, 1, 2\},\ \text{pid}_1 = 2$，共 $3$ 块）：行有效高 $90 - 64 = 26$，每块有效 $26 \times 32 = 832$ 槽位，合计 $2{,}496$；
- **右下角块**（$\text{pid}_0 = 3,\ \text{pid}_1 = 2$，共 $1$ 块）：有效区域 $26 \times 4 = 104$ 槽位。

四类区块求和验证：$6{,}144 + 256 + 2{,}496 + 104 = 9{,}000 = N_1 \times N_0$，严格无重无漏。

**2. 行主序线性偏移与双维联合掩码**

构造 1D 轴偏移向量与 1D 掩码：

$$\mathbf{off}_0 = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1], \qquad \mathbf{mask}_0 = (\mathbf{off}_0 < N_0)$$

$$\mathbf{off}_1 = \text{pid}_1 \cdot B_1 + [0, 1, \dots, B_1 - 1], \qquad \mathbf{mask}_1 = (\mathbf{off}_1 < N_1)$$

PyTorch 对形状为 `(N1, N0)` 的连续二维张量采用 **C-order 行主序存储**：行步长 $\text{stride}_0 = N_0$，列步长 $\text{stride}_1 = 1$。通过升维广播将两个 1D 偏移合成形状为 `(B1, B0)` 的 2D 元素偏移矩阵与 2D 联合掩码矩阵：

$$\mathbf{off}_{2\text{D}}[r, c] = \mathbf{off}_1[r] \cdot N_0 + \mathbf{off}_0[c] \qquad (0 \le r < B_1,\ 0 \le c < B_0)$$

$$\mathbf{mask}_{2\text{D}}[r, c] = \big(\mathbf{off}_1[r] < N_1\big) \land \big(\mathbf{off}_0[c] < N_0\big)$$

**3. 硬件合并访存与向量 `y` 的寄存器复用**

- **2D 张量 `x`、`dz`、`dx` 的合并访存**：固定局部行 $r$，相邻列槽位 $c$ 与 $c+1$ 对应的物理字节地址差 $\Delta \text{addr} = 1 \times 4\text{ B} = 4\text{ B}$。每行 $B_0 = 32$ 个元素恰好填满单个 $128\text{ B}$ GPU L1 缓存行，编译为 Warp 内单条合并向量访存指令。
- **1D 向量 `y` 的 $B_0\times$ 寄存器复用**：每个 Program 仅沿行维加载一条连续的 `32` 元素切片 `y = tl.load(y_ptr + off_1, mask=mask_1)`（单次 $128\text{ B}$ 事务），在寄存器内经 `y[:, None]` 复用于该块内全部 $B_0 = 32$ 列，相比把 `y` 预扩展成 2D 矩阵后再读取，对 `y` 的显存流量降低 $32\times$（整张矩阵跨 $G_0 = 4$ 列块读入同一段 `y` 时还可高度命中 L2 缓存）。

</div>

### 3. 交互实验：2D 指针偏移、双维联合掩码与四类块区域切换

使用下方 Triton 2D 偏移与掩码模拟器直观验证行主序偏移与双维掩码的协同裁剪。注意符号映射：模拟器界面中的 `N0` 表示行数、`N1` 表示列数（固定 $2 \times 4$ 块），与本题 `Triton-Puzzles` 的右到左命名（`N1` 为行数、`N0` 为列数）互为转置，但其行主序公式 `row * cols + col` 与双维 `&` 掩码逻辑完全一致。

建议按以下三组参数依次操作观察区域状态切换：

- **实验 1（内部满载块）**：设有效行数 `N0 = 3`、有效列数 `N1 = 6`，将 `Program ID` 拨至 `(0, 0)`。观察 8 个槽位全部有效（`8/8`，`100%`），线性地址在行内连续递增 `ptr+0..3`、`ptr+6..9`，行间跨度严格等于有效列宽 `6`。
- **实验 2（单边裁剪块）**：保持 `N0 = 3, N1 = 6`，将 `Program ID` 依次拨至 `(0, 1)`（右边界）与 `(1, 0)`（底边界）。观察 `(0, 1)` 中右两列变为 `MASK=0`（`4/8` 有效），`(1, 0)` 中底行整行变为 `MASK=0`（`4/8` 有效）。
- **实验 3（右下角双维裁剪块）**：保持 `N0 = 3, N1 = 6`，将 `Program ID` 拨至 `(1, 1)`。观察行越界与列越界掩码同时生效，仅左上 `1×2 = 2` 个槽位保留有效指针（`25%`），其余 `6` 个槽位全部被双维联合掩码安全截断——这与本题 `(pid_0=3, pid_1=2)` 右下角块仅 `104/1024` 槽位有效的硬件形态完全同构。

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

### 4. 算子融合收益：寄存器级重计算 vs. 非融合双核反向

为什么不在前向或反向把中间变量 $u = x \odot y_{[:, \text{None}]}$ 与中间梯度 $du = \mathbb{I}(u > 0) \odot dz$ 写入 HBM，而是选择在反向核内**重新计算**一次 `x * y[:, None]`？直接从 HBM 流量与 Roofline 算术强度给出定量答案：

<div class="compare-grid">
<div class="compare-card">
<h4>非融合两阶段反向（PyTorch Eager 拆核）</h4>

1. **Kernel 1（`relu_backward`）**：读取保存的 $u$（或 $z$）与 $dz$，写出中间梯度张量 $du \in \mathbb{R}^{N_1 \times N_0}$ 至 HBM（$3 \times 4 N_1 N_0 = 12 N_1 N_0\text{ B}$）。
2. **Kernel 2（`mul_backward_x`）**：重新从 HBM 读取 $du$ 与向量 $y$，写出最终梯度 $dx$（$8 N_1 N_0 + 4 N_1\text{ B}$）。
3. **总计**：$2$ 次内核启动 + 分配 $4 N_1 N_0\text{ B}$ 中间缓冲 `du` + **$20 N_1 N_0 + 4 N_1\text{ B}$** 显存流量。

</div>
<div class="compare-card">
<h4>融合单核反向（Triton 重算门控）</h4>

1. **单次内核（`mul_relu_block_back_kernel`）**：一次分块读取 $x$、$y$、$dz$，在寄存器内重算 `u = x * y[:, None]` 并执行 `tl.where(u > 0, y[:, None] * dz, 0.0)`，直接写回 $dx$。
2. **中间张量零物化**：$u$ 与 $du$ 全程驻留 SM 寄存器文件，永不落盘 HBM。
3. **总计**：$1$ 次内核启动 + $0\text{ B}$ 中间缓冲 + **$12 N_1 N_0 + 4 N_1\text{ B}$** 唯一显存流量（L2 命中 $y$）。

</div>
</div>

代入本题尺寸 $N_1 = 90,\ N_0 = 100$（$9{,}000$ 个 FP32 元素）及任意大尺寸渐近极限：

| 性能指标 | 非融合两核反向 | 融合单核反向（本题） | 收益变化 |
| :--- | :--- | :--- | :--- |
| **总 HBM 读写量（通式）** | $20 N_1 N_0 + 4 N_1\text{ B}$ | $12 N_1 N_0 + 4 N_1\text{ B}$ | 流量压缩 **$1.67\times$**（节省 $40\%$） |
| **本题具体流量（`90×100`）** | $180{,}360\text{ B} \approx 176.1\text{ KiB}$ | $108{,}360\text{ B} \approx 105.8\text{ KiB}$ | 减少 $72{,}000\text{ B}$ 片外读写 |
| **额外中间显存分配（`du`）** | $36{,}000\text{ B}$ | $0\text{ B}$ | 消除临时张量分配与释放开销 |
| **每元素 FP32 乘法次数** | $1$ 次（`y * du`） | $2$ 次（`x * y` 重算 + `y * dz`） | 多消耗 $1$ 条极廉价的寄存器指令 |
| **算术强度（Arithmetic Intensity）** | $\approx \frac{1}{20} = 0.050\text{ FLOP/B}$ | $\approx \frac{2}{12} \approx 0.167\text{ FLOP/B}$ | 仍远低于 GPU 脊点，纯带宽受限 |

由于算术强度仅约 $0.167\text{ FLOP/B}$（远低于现代 GPU $>100\text{ FLOP/B}$ 的计算—带宽脊点），多余的 $1$ 次寄存器级浮点乘法几乎完全被 HBM 访存延迟掩盖。以极低的片上算力重算（Activation Recomputation）换取 $40\%$ 的片外显存带宽削减，正是 FlashAttention 与现代编译融合框架（如 `torch.compile` / Triton）反向优化的共同底层原理。

## 参考题解与逐行剖析

在展开参考代码之前，先自行检查能否同时满足四个约束：① `off_2d` 使用行步长 `N0` 而非 `N1`；② `y` 使用 1D 偏移 `off_1` 与掩码 `mask_1` 加载后再经 `y[:, None]` 广播；③ ReLU 导数严格判定 `> 0`；④ `tl.load` 与 `tl.store` 均受对应掩码保护。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码（标准融合解）

```python
@triton.jit
def mul_relu_block_back_kernel(
    x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # 1. 生成列维 (N0) 与行维 (N1) 的全局偏移向量及 1D 越界掩码
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    off_1 = pid_1 * B1 + tl.arange(0, B1)
    mask_0 = off_0 < N0
    mask_1 = off_1 < N1

    # 2. 按行主序 (N1, N0) 构造 2D 线性偏移矩阵与双维联合掩码，形状均为 (B1, B0)
    off_2d = off_1[:, None] * N0 + off_0[None, :]
    mask_2d = mask_1[:, None] & mask_0[None, :]

    # 3. 合并加载 2D 切片 x、dz 与 1D 切片 y；越界槽位安全填充 0.0
    x = tl.load(x_ptr + off_2d, mask=mask_2d, other=0.0)
    y = tl.load(y_ptr + off_1, mask=mask_1, other=0.0)
    dz = tl.load(dz_ptr + off_2d, mask=mask_2d, other=0.0)

    # 4. 寄存器内重算前向乘积 u = x * y[:, None]，融合 ReLU 门控与链式法则求导
    u = x * y[:, None]
    dx = tl.where(u > 0, y[:, None] * dz, 0.0)

    # 5. 按 2D 联合掩码将梯度写回 dx_ptr
    tl.store(dx_ptr + off_2d, dx, mask=mask_2d)
```

**显式链式法则等价写法（便于教学对照）**：若希望把局部导数 $f_x'(x, y)$ 单独拆出以直接对应题面公式 $dx = f_x'(x, y) \times dz$，可写成：

```python
    df = tl.where(x * y[:, None] > 0, 1.0, 0.0)
    dx = df * y[:, None] * dz
```

在有限浮点数输入下两者结果完全一致；但在工程实践中推荐上方主解的单次 `tl.where(u > 0, y[:, None] * dz, 0.0)`，以节省 1 次浮点乘法并屏蔽 `0.0 * Inf = NaN` 边界异常。

### 逐行 IR 类型、张量形态与执行剖析

以 `N0 = 100, N1 = 90, B0 = 32, B1 = 32` 启动 `grid = (4, 3, 1)` 后，每个 Program 实例内部的逐行静态类型与硬件执行语义如下：

| 行号与代码 | 张量形状 | Triton IR 静态类型 | 硬件 / 解释器底层行为 |
| :--- | :--- | :--- | :--- |
| `off_0 = pid_0 * B0 + tl.arange(0, B0)` | `(32,)` | `tensor<32xi32>` | 生成当前列块覆盖的 32 个列号；如 `pid_0 = 3` 时为 `[96..127]` |
| `off_1 = pid_1 * B1 + tl.arange(0, B1)` | `(32,)` | `tensor<32xi32>` | 生成当前行块覆盖的 32 个行号；如 `pid_1 = 2` 时为 `[64..95]` |
| `mask_0 = off_0 < N0` / `mask_1 = off_1 < N1` | `(32,)` | `tensor<32xi1>` | 生成 1D 布尔谓词；`pid_0=3` 仅前 4 位为 `True`，`pid_1=2` 仅前 26 位为 `True` |
| `off_2d = off_1[:, None] * N0 + off_0[None, :]` | `(32, 32)` | `tensor<32x32xi32>` | 广播合成行主序线性偏移矩阵；最大有效下标 `89 * 100 + 99 = 8999` |
| `mask_2d = mask_1[:, None] & mask_0[None, :]` | `(32, 32)` | `tensor<32x32xi1>` | 双维逻辑与掩码；右下角块 `(3, 2)` 仅 `26 × 4 = 104` 格为 `True` |
| `x = tl.load(x_ptr + off_2d, mask=mask_2d, other=0.0)` | `(32, 32)` | `tensor<32x32xf32>` | 按行连续合并加载 `x` 块至寄存器；`triton-viz` 有效格高亮为**蓝色** |
| `y = tl.load(y_ptr + off_1, mask=mask_1, other=0.0)` | `(32,)` | `tensor<32xf32>` | 单次 128 B 合并加载 32 个 `y` 元素；有效格高亮为**蓝色** |
| `dz = tl.load(dz_ptr + off_2d, mask=mask_2d, other=0.0)` | `(32, 32)` | `tensor<32x32xf32>` | 与 `x` 复用完全相同的偏移与掩码加载 `dz` 块；有效格高亮为**蓝色** |
| `u = x * y[:, None]` | `(32, 32)` | `tensor<32x32xf32>` | 将 `y` 升维至 `(32, 1)` 并在寄存器内沿列维广播，与 `x` 执行并行 `mul.f32` |
| `dx = tl.where(u > 0, y[:, None] * dz, 0.0)` | `(32, 32)` | `tensor<32x32xf32>` | 比较 `u > 0` 生成 `tensor<32x32xi1>` 门控，经 `selp.f32` 在寄存器内零分支选出 `y * dz` 或 `0.0` |
| `tl.store(dx_ptr + off_2d, dx, mask=mask_2d)` | 无返回值 | `void` | 按 `mask_2d` 合并写回有效梯度槽位；`triton-viz` 有效格高亮为**橙色** |

### 四象限符号数值手算校验

任取单个元素坐标 $(j, i)$，核对 `x`、`y` 符号四象限与零边界下核函数输出与 PyTorch Autograd 的一致性：

| 场景 | $x_{j, i}$ | $y_j$ | $dz_{j, i}$ | 前向 $u = x_{j,i} y_j$ | `u > 0` 门控 | 输出 $dx_{j, i}$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **第一象限（同正）** | $+0.4$ | $+0.5$ | $-0.3$ | $+0.20$ | `True` | $0.5 \times (-0.3) = -0.15$ |
| **第三象限（同负）** | $-0.4$ | $-0.5$ | $+0.3$ | $+0.20$ | `True` | $(-0.5) \times 0.3 = -0.15$ |
| **异号截断区** | $+0.4$ | $-0.5$ | $+0.3$ | $-0.20$ | `False` | $0.0$ |
| **零边界点（$u=0$）** | $0.0$ | $+0.5$ | $+0.3$ | $0.0$ | `False` | $0.0$（与 `torch.relu` 次梯度一致） |

特别注意**第三象限（$x < 0, y < 0$）**：尽管 $x_{j, i}$ 本身为负，但乘积 $x_{j, i} y_j > 0$ 通过了 ReLU 激活，此时不能仅凭 `x > 0` 做门控，必须判断完整前向乘积 `x * y[:, None] > 0`！

</details>

## 常见错误与工程陷阱

编写多张量 2D 融合反向核时，以下 8 类错误最为高频，覆盖了步长错位、广播错轴、越界掩码、数值边界与并发语义：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **行主序步长轴反转（Stride 错误）** | `off_2d = off_0[:, None] * N1 + off_1[None, :]` | `x` 的真实形状为 `(N1, N0) = (90, 100)`，行步长为 `N0 = 100` 而非 `N1 = 90`；颠倒轴后既读错转置位置，又在 `(99, 89)` 处算出 `99*90+89=8999` 错位映射导致结果完全不匹配 | 牢记 `(rows, cols) = (N1, N0)` 布局，行偏移乘列宽：`off_1[:, None] * N0 + off_0[None, :]` |
| **受前向惯性误判 `x` 为 1D 向量** | `x = tl.load(x_ptr + off_0, mask=mask_0)` | 照搬 [Triton Puzzle 5](../triton-p05-fused-outer-mul/) 的 1D 读取，但本题 `x` 是 `(90, 100)` 的 2D 矩阵，该写法只读取了第 `0` 行并重复广播给所有 90 行 | 对 `x` 与 `dz` 均使用 2D 偏移 `off_2d` 与联合掩码 `mask_2d` 加载 |
| **向量 `y` 广播维度写反** | `y[None, :]`（形状 `(1, 32)`）与 `x` 相乘 | 将第 $j$ 行的标量 $y_j$ 错广播到第 $i$ 列，导致 $x_{j, i}$ 乘以错误的 $y_i$；且在 `pid_0 = 3`（列号 `96..99`）时与 `y` 长度 `90` 逻辑错配 | `y` 沿行维 `off_1` 加载后，使用 `y[:, None]`（形状 `(32, 1)`）向列维广播 |
| **错用 `x > 0` 或 `u >= 0` 替代 `u > 0`** | `tl.where(x > 0, ...)` 或 `tl.where(u >= 0, ...)` | 写 `x > 0` 会错误丢弃 $x < 0, y < 0$ 时的正乘积梯度并放行 $x > 0, y < 0$ 的负乘积；写 `u >= 0` 在 $u = 0$ 处输出 `y * dz` 而 PyTorch Autograd 输出 `0.0` | 严格以完整乘积做开区间判定：`tl.where(x * y[:, None] > 0, y[:, None] * dz, 0.0)` |
| **单维掩码漏做逻辑与（Out-of-Bounds）** | `mask=mask_1[:, None]` 或省略 `tl.store` 掩码 | 仅遮挡行越界会放任 `pid_0 = 3` 的列 `[100..127]` 跨行踩踏下一行开头元素（甚至越出整个张量末尾），`triton-viz` 立即报 `Invalid Access` | 2D 张量的 `tl.load` 与 `tl.store` 均必须传入双维联合掩码 `mask_1[:, None] & mask_0[None, :]` |
| **忽略 `tl.load` 的 `other=0.0` 填充** | `tl.load(x_ptr + off_2d, mask=mask_2d)` | 未指定 `other` 时被掩码槽位值为未定义垃圾数据（可能含 `NaN`/`Inf`）；虽在本题纯逐元素核中被 `tl.store(..., mask=mask_2d)` 丢弃，但一旦后续扩展规约（如 `tl.sum` 求 `dy`）会立刻污染整块结果 | 养成固定传入安全中性填充值 `other=0.0` 的工程习惯 |
| **误把 `y` 与 `dx` 写混或尝试同时无锁写 `dy`** | 在 2D 网格里直接写 `tl.store(dy_ptr + off_1, ...)` | 同一行上的 $G_0 = 4$ 个列块（`pid_0 = 0..3`）并发覆写相同 `dy_ptr + off_1` 地址，引发严重的**写-写数据竞态（Write-Write Race）** | 本题仅需写回无冲突的 `dx_ptr`；若扩展 `dy`，须改用单轴列循环归约或 `tl.atomic_add` |
| **套用 CUDA 思维寻找 `syncthreads()`** | 疑惑加载 `x, y, dz` 后计算 `u` 前是否缺同步屏障 | Triton 的 Program 内部遵循 SSA 数据流依赖，块内线程映射与必要的 PTX `bar.sync` 由编译器自动插桩，不存在用户级 `tl.syncthreads()` | 无需手写块内同步；只需保证每个张量的指针偏移、广播维度与掩码严格对齐 |

## 工程自测题

完成本节后，尝试独立推演以下 4 个问题再展开解析核对：

<details><summary>Q1：若前向代码已经把输出 z = relu(x * y[:, None]) 存进了 HBM，在只求 dx 的前提下，能否把反向核的输入 x 换成 z，直接用 tl.where(z > 0, y[:, None] * dz, 0.0)？</summary>

**数学上严格等价，但在实际自动微分系统中有两层权衡。**

1. **数学等价性验证**：对任意实数 $u = x_{j, i} \cdot y_j$，由于 $z = \max(0, u)$：
   - 当 $u > 0$ 时，$z = u > 0$，故 `z > 0` 为 `True`；
   - 当 $u \le 0$ 时，$z = 0$，故 `z > 0` 为 `False`。
   因此充要条件 $z_{j, i} > 0 \iff x_{j, i} \cdot y_j > 0$ 严格成立！且把输入 `x` 替换为 `z` 后，HBM 读取字节数不变（仍是 $4 N_1 N_0\text{ B}$），反而省掉了寄存器内的 `x * y[:, None]` 乘法。
2. **为什么实际训练框架（如 PyTorch Autograd）常仍保留 `x` 而非 `z`**：一旦同时需要计算参数/向量梯度 $dy_j = \sum_i dz_{j, i} \cdot \mathbb{I}(u_{j, i} > 0) \cdot x_{j, i}$，公式中显式出现了 $x_{j, i}$（无法在 $y_j = 0$ 或截断区由 $z$ 恢复）。此时若前向已为 `dy` 保存了激活输入 `x`，复用 `x` 重算门控 `x * y[:, None] > 0` 就能省下整张激活输出张量 `z` 的显存驻留（Activation Memory），以 $1$ 次零开销寄存器乘法换取显存峰值下降。

</details>

<details><summary>Q2：为什么把乘法与 ReLU 反向融合后，算术强度从 0.050 FLOP/B 仅提升到 0.167 FLOP/B，依然是 Memory-Bound，却能获得接近 1.67× 的实测加速？</summary>

在 Roofline 模型中，只要算子仍处于**显存带宽受限区**（$\text{AI} < \text{Ridge Point}$），其执行时间由下式决定：

$$T \approx \frac{\text{Bytes}_{\text{HBM}}}{\text{BW}_{\text{HBM}}}$$

与算术强度是否跨过脊点无关，性能提升倍率**正比于 HBM 总读写字节数的缩减倍率**。将 `relu_backward` 与 `mul_backward_x` 融合后，彻底消除了中间梯度张量 `du` 的一次写回（$4 N_1 N_0\text{ B}$）与一次重读（$4 N_1 N_0\text{ B}$），使总片外访存从 $20 N_1 N_0\text{ B}$ 降至 $12 N_1 N_0\text{ B}$，因此在带宽受限区内直接兑现 $\frac{20}{12} \approx 1.67\times$ 的端到端吞吐收益（小张量下还额外省去 1 次 GPU 内核启动延迟）。

</details>

<details><summary>Q3：在 mul_relu_block_back_kernel 中，为什么不需要像 GPU Puzzle 14 那样把 y 显式拷贝到 Shared Memory？编译器底层是如何处理 y 的？</summary>

在 Numba CUDA（如 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) 与 [GPU Puzzle 8：Shared Memory](../gpu-p08-shared/)）中，每个线程只看到一个标量元素，必须手动声明 `cuda.shared.array` 并插入 `cuda.syncthreads()` 才能让同一行的 32 个线程复用同一个 `y[j]` 而不重复访问全局显存。

在 Triton 的块级 SPMD 模型中，代码只写了一次 `y = tl.load(y_ptr + off_1, mask=mask_1)`。Triton 编译器在将 IR 降低（Lowering）到 GPU 线程布局（Blocked Layout）时，会自动分析 `y` 的形状 `(32,)` 与下游 `y[:, None]` 广播到 `(32, 32)` 的数据流，生成最优的片上广播指令（直接通过 Warp Shuffle、Shared Memory 自动暂存或只读纹理/常量缓存广播到对应线程寄存器），并自动插入所需的块内同步屏障。

</details>

<details><summary>Q4：在 3×4 网格中，把测试的 block 参数改为 B={"B0": 64, "B1": 16} 后，参考题解的代码需要修改吗？网格尺寸与有效槽位占比会如何变化？</summary>

**参考代码一行都无需修改**，因为 `B0` 和 `B1` 均通过 `tl.constexpr` 参数化传入，且 `off_2d` 依赖运行期真实列宽 `N0` 而非 `B0`。

网格与掩码统计变化如下：
- 网格尺寸变为 $G_0 = \lceil 100 / 64 \rceil = 2$，$G_1 = \lceil 90 / 16 \rceil = 6$，共 $2 \times 6 = 12$ 个 Program 实例；
- 覆盖总槽位数为 $(6 \times 16) \times (2 \times 64) = 96 \times 128 = 12{,}288$，与 `B0=32, B1=32` 时的有效槽位占比（$9{,}000 / 12{,}288 = 73.24\%$）恰好相同；
- 但在硬件访存特征上，`B0 = 64` 使每行连续宽度扩大到 $64 \times 4 = 256\text{ B}$（2 个连续 L1 Cache Line），同时由于 $G_0$ 从 $4$ 减半为 $2$，全局范围内重复读取 `y` 的块次数减少一半（每个 `y` 切片在单个 Program 寄存器内被复用 $64\times$ 而非 $32\times$）。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 6 建立了**手写融合反向核**（Fused Backward Kernel）的标准范式：**以 2D 联合掩码合并加载前向输入与上游梯度 → 在片上寄存器内重算激活门控（`u = x * y[:, None] > 0`） → 用 `tl.where` 零分支应用链式法则并直接写回 `dx`**，以极廉价的寄存器重算消除中间梯度张量 `du` 的 HBM 读写往返，将带宽占用削减 $40\%$。

- **回顾前向融合**：[Triton Puzzle 5：Fused Outer Multiplication](../triton-p05-fused-outer-mul/) —— 对照前向 1D×1D 外积融合与本题 2D×1D 反向融合的张量布局差异；
- **继续下一题**：[Triton Puzzle 7：Long Sum](../triton-p07-long-sum/) —— 引入块内 `for` 循环沿超长维度分块累加与 `tl.sum` 轴规约，解决前向广播维度（如本节延展出的 `dy`）在反向所需的跨块归约问题；
- **双轨对照学习**：[GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) —— 对比 CUDA 线程级 2D 分块坐标展开与 Triton 2D 指针广播掩码。

</div>
