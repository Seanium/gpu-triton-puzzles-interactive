---
title: Triton Puzzle 4：Outer Vector Add Block（2D 分块外积向量加法）
---

本节将 [Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/) 的跨块分片掩码机制与 [Triton Puzzle 3：Outer Vector Add](../triton-p03-outer-add/) 的 2D 广播外积运算合二为一：将长度 $N_0 = 100$ 的行向量 $x$ 与长度 $N_1 = 90$ 的列向量 $y$ 相加，生成形状为 $(90, 100)$ 的输出矩阵 $z$。由于两个维度均大于块宽（$B_0 = 32 < N_0$，$B_1 = 32 < N_1$）且互不相等，内核必须同时启用双 Program ID 轴 `pid_0`、`pid_1`，执行严格的行主序步长寻址与双维联合掩码裁剪。

## 题目规格与张量布局

给定一维单精度浮点向量 $x \in \mathbb{R}^{N_0}$ 与 $y \in \mathbb{R}^{N_1}$，核函数需满足二维外积加法规范（Specification）：

$$z_{j, i} = x_i + y_j \quad \text{for } i = 1 \ldots N_0,\; j = 1 \ldots N_1$$

> 注：原题数学式采用 1-based 下标 $i = 1 \ldots N_0,\; j = 1 \ldots N_1$；在 Python 与 Triton 零基线性内存中，对应列下标 $i \in \{0, 1, \dots, N_0 - 1\}$ 与行下标 $j \in \{0, 1, \dots, N_1 - 1\}$。

本题同时使用两个 Program Block 轴，且满足 $B_0 < N_0$、$B_1 < N_1$。非方阵输入 $(N_1 = 90,\; N_0 = 100)$ 使得任意行主序步长写反或轴绑定错误都无法被巧合掩盖，具体规格如下表：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入向量 `x`** | `Float32[Tensor, "100"]` | 行向量方向输入，沿轴 0（列维）分布，值域 $[-0.5, 0.5)$ |
| **输入向量 `y`** | `Float32[Tensor, "90"]` | 列向量方向输入，沿轴 1（行维）分布，值域 $[-0.5, 0.5)$ |
| **输出矩阵 `z`** | `Float32[Tensor, "90 100"]` | C 连续行主序 2D 张量，共 $N_1 = 90$ 行、$N_0 = 100$ 列（9000 个元素） |
| **参考规范 `add_vec_block_spec`** | `x[None, :] + y[:, None]` | `(1, 100) + (90, 1)` 广播为 `(90, 100)` |
| **尺寸参数 `nelem`** | `{"N0": 100, "N1": 90}` | `N0` 为最内层列数，`N1` 为外层行数 |
| **分块参数 `B`（默认）** | `{"B0": 32, "B1": 32}` | `test()` 检测到 `"N1" in nelem` 时自动补齐 `B1 = 32` |
| **启动网格 `grid`** | `(4, 3, 1)` | $\text{cdiv}(100, 32) = 4$，$\text{cdiv}(90, 32) = 3$，共启动 12 个 Program 实例 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 同时经 `triton_viz` 访存追踪器验证零越界读与零越界写 |

![Triton Puzzle 4 (Outer Vector Add Block) 2D 分块数据流示意图：左上输入向量 x 被切分为 4 个蓝色块（编号 1 至 4，第 4 块向右超出 x 边界），左下输入向量 y 被切分为 3 个粉色块（编号 1 至 3，第 3 块向右超出 y 边界），右侧输出矩阵 z 被 3 行 × 4 列共 12 个绿色 2D 数据块覆盖（左上块标为 1,1），其中最右列 3 个块与最底行 4 个块明显超出矩阵边界，需要双维联合掩码裁剪](/assets/images/triton/triton_puzzle_4_outer_vector_add_block_c23_0.png)

原版示意图中最值得注意的几何细节是**越界溢出区**的精确对应关系：

- **向量 `x`（4 个蓝色块）**：前 3 块完全落入有效区 `[0..95]`，第 4 块（`pid_0 = 3`）覆盖 `[96..127]`，尾部 28 个槽位向右伸出 `x` 边界。
- **向量 `y`（3 个粉色块）**：前 2 块完全落入有效区 `[0..63]`，第 3 块（`pid_1 = 2`）覆盖 `[64..95]`，尾部 6 个槽位伸出 `y` 边界。
- **矩阵 `z`（$3 \times 4 = 12$ 个绿色 2D 块）**：最右侧一整列（`pid_0 = 3`）在列维越界，最底端一整行（`pid_1 = 2`）在行维越界，右下角单块（`pid_0 = 3, pid_1 = 2`）在行列两维同时越界。

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 24）中 Puzzle 4 的完整起始代码与测试入口：

```python
def add_vec_block_spec(x: Float32[Tensor, "100"], y: Float32[Tensor, "90"]) -> Float32[Tensor, "90 100"]:
    return x[None, :] + y[:, None]

@triton.jit
def add_vec_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    # TODO: add implementation
    return

test(add_vec_block_kernel, add_vec_block_spec, nelem={"N0": 100, "N1": 90})
```

对照上游测试框架 `test(puzzle, puzzle_spec, nelem={}, B={"B0": 32}, viz=True)`（Cell 3），调用上述最后一行时宿主端执行以下完整链路：

1. **自动补齐 `B1`**：`test()` 仅默认提供 `B={"B0": 32}`，检测到 `"N1" in nelem and "B1" not in B` 后，自动注入 `B["B1"] = 32`。
2. **解析签名与分配张量**：按 `add_vec_block_spec` 的 `jaxtyping` 标注依次分配 `x`（形状 `(100,)`）、`y`（形状 `(90,)`）以及输出缓冲区 `z`（形状 `(90, 100)`），初始内容为 `torch.rand(*shape) - 0.5`。由于 `z` 并非零初始化，**任何漏写的有效元素都会保留随机垃圾值**，从而立刻暴露在数值比对中。
3. **计算 2D 启动网格**：
   ```python
   grid = lambda meta: (
       triton.cdiv(nelem["N0"], meta["B0"]),
       triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
       triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
   )
   ```
   代入 `N0=100, B0=32, N1=90, B1=32`，网格确定为 `grid = (4, 3, 1)`。其中第 0 轴长度 4 对应 `pid_0 = tl.program_id(0)`，第 1 轴长度 3 对应 `pid_1 = tl.program_id(1)`。
4. **追踪与校验**：`triton_viz.trace("tracer")` 拦截全部 12 个 Program 实例的每一次 `tl.load` 与 `tl.store`，验证所有 `mask == True` 槽位均落在各自张量物理边界内，随后执行 `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)`。

<div class="intuition-box">
<div class="box-label">轴命名约定预警：Triton-Puzzles 的右向左（Inner-First）编号</div>

与传统矩阵记号“第 0 维是行、第 1 维是列”相反，Triton-Puzzles 遵循**由内向外**（右向左）的连续内存轴编号：

- **轴 0**（`pid_0`、`N0`、`B0`）绑定到最内层连续内存维——即矩阵 `z` 的**列维**（步长 $\text{stride} = 1$）与行向量 `x`（长度 `N0 = 100`）；
- **轴 1**（`pid_1`、`N1`、`B1`）绑定到外层跨行维——即矩阵 `z` 的**行维**（步长 $\text{stride} = N_0 = 100$）与列向量 `y`（长度 `N1 = 90`）。

在编写任何 2D 核函数前，先对照 `spec` 返回值标注 `Float32[Tensor, "90 100"]` 与 `nelem={"N0": 100, "N1": 90}` 确认哪个参数是行、哪个参数是列，是避免步长错位的第一道防线。

</div>

## 硬件执行模型、2D 索引几何与数学推导

### 1. 2D 网格划分与 12 个 Tile 的四类边界形态

<div class="formula-card">
<div class="box-label">数学推导：双轴 cdiv 网格、Tile 分类计数与行主序 2D 寻址</div>

**第一步：双轴网格尺寸与坐标映射**

沿列轴（$N_0 = 100,\; B_0 = 32$）与行轴（$N_1 = 90,\; B_1 = 32$）分别应用向上取整除法：

$$G_0 = \text{cdiv}(N_0, B_0) = \left\lfloor \frac{100 + 32 - 1}{32} \right\rfloor = \left\lfloor \frac{131}{32} \right\rfloor = 4$$

$$G_1 = \text{cdiv}(N_1, B_1) = \left\lfloor \frac{90 + 32 - 1}{32} \right\rfloor = \left\lfloor \frac{121}{32} \right\rfloor = 3$$

由此共启动 $G_0 \times G_1 = 12$ 个独立的 Program 实例，由二维坐标 $(\text{pid}_0, \text{pid}_1) \in \{0, 1, 2, 3\} \times \{0, 1, 2\}$ 唯一标识。对任意实例 $(\text{pid}_0, \text{pid}_1)$，其负责的局部列索引 $v \in \{0, \dots, B_0 - 1\}$ 与局部行索引 $u \in \{0, \dots, B_1 - 1\}$ 映射到全局 1D 偏移向量：

$$\mathbf{off}_x(v) = \text{pid}_0 \cdot B_0 + v, \qquad \mathbf{off}_y(u) = \text{pid}_1 \cdot B_1 + u$$

对应的 1D 有效边界掩码为：

$$\mathbf{mask}_x(v) = \mathbb{I}[\mathbf{off}_x(v) < N_0], \qquad \mathbf{mask}_y(u) = \mathbb{I}[\mathbf{off}_y(u) < N_1]$$

**第二步：行主序 2D 线性偏移与双维联合掩码**

输出张量 $z \in \mathbb{R}^{N_1 \times N_0}$ 在显存中按 C 连续行主序展平：第 $j$ 行起始于第 $j \cdot N_0$ 个元素，第 $j$ 行第 $i$ 列元素位于线性偏移 $j \cdot N_0 + i$ 处。借助升维广播将形状为 $(B_1,)$ 的 $\mathbf{off}_y$ 转为列向量 $(B_1, 1)$、将形状为 $(B_0,)$ 的 $\mathbf{off}_x$ 转为行向量 $(1, B_0)$，即可构造 $(B_1, B_0)$ 指针偏移矩阵 $P$ 与布尔掩码矩阵 $M$：

$$P_{u, v} = \mathbf{off}_y(u) \cdot N_0 + \mathbf{off}_x(v) = (\text{pid}_1 B_1 + u) \cdot N_0 + (\text{pid}_0 B_0 + v)$$

$$M_{u, v} = \mathbf{mask}_y(u) \land \mathbf{mask}_x(v) = \mathbb{I}[\text{pid}_1 B_1 + u < N_1] \land \mathbb{I}[\text{pid}_0 B_0 + v < N_0]$$

**第三步：不相交覆盖（Disjoint Partition）与单射性证明**

取任意两个不同 Program 实例 $(\text{pid}_0, \text{pid}_1) \ne (\text{pid}_0', \text{pid}_1')$ 及其通过掩码 $M_{u,v} = 1$ 与 $M_{u',v'} = 1$ 的任意有效槽位。因为两者的全局行号 $j = \text{pid}_1 B_1 + u \in [0, N_1 - 1]$ 与全局列号 $i = \text{pid}_0 B_0 + v \in [0, N_0 - 1]$ 满足：

$$0 \le i < N_0 \implies \left\lfloor \frac{j \cdot N_0 + i}{N_0} \right\rfloor = j,\quad (j \cdot N_0 + i) \bmod N_0 = i$$

而商和余数唯一确定 $(\text{pid}_1, u) = (\lfloor j / B_1 \rfloor, j \bmod B_1)$ 与 $(\text{pid}_0, v) = (\lfloor i / B_0 \rfloor, i \bmod B_0)$，因此 $P_{u, v}$ 在有效掩码域上是**严格单射**——全部 12 个 Program 写入的显存地址集合两两互不相交，且其并集恰好等于 $[0, N_1 N_0 - 1]$。

**第四步：若缺失列掩码 $i < N_0$ 为何会破坏单射性？**

反设省略 $\mathbf{mask}_x$ 而仅做一维总长检查 $P_{u, v} < N_1 N_0$。考察 $(\text{pid}_0 = 3, \text{pid}_1 = 0)$ 的第 $u = 0$ 行、第 $v = 4$ 列（此时 $\mathbf{off}_x(4) = 96 + 4 = 100 \ge N_0$）：

$$P_{0, 4} = 0 \cdot 100 + 100 = 100 < 9000$$

该地址越过第 0 行末尾，**非法回绕**到线性地址 `100`（即 $z[1, 0]$），与 $(\text{pid}_0 = 0, \text{pid}_1 = 0)$ 的有效槽位 $u = 1, v = 0$（$P_{1, 0} = 1 \cdot 100 + 0 = 100$）发生冲突，直接制造跨 Program 写-写竞态！这从数学上严格证明：2D 分块寻址必须采用**双维独立比较再按位与**的掩码形式。

</div>

将本题全部 12 个 Program 实例按边界位置归类，可精确核算每一个 Tile 的有效槽位与被屏蔽的越界槽位：

| Tile 类别 | `(pid_0, pid_1)` 范围 | 块数 | 行范围 `off_y`（有效行） | 列范围 `off_x`（有效列） | 单块有效槽位 / 1024 | 类别有效元素合计 | 类别被屏蔽槽位 |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **内部完整块** | `pid_0 ∈ {0,1,2}`，`pid_1 ∈ {0,1}` | 6 | `[0..31]` / `[32..63]`（32 行） | `[0..31]` / `[32..63]` / `[64..95]`（32 列） | `1024`（100.0%） | `6144` | `0` |
| **右边界尾块** | `pid_0 = 3`，`pid_1 ∈ {0,1}` | 2 | `[0..31]` / `[32..63]`（32 行） | `[96..127]`（仅 4 列 `96..99`） | `128`（12.5%） | `256` | `1792` |
| **底边界尾块** | `pid_0 ∈ {0,1,2}`，`pid_1 = 2` | 3 | `[64..95]`（仅 26 行 `64..89`） | `[0..95]`（32 列） | `832`（81.3%） | `2496` | `576` |
| **右下角双越界块** | `pid_0 = 3`，`pid_1 = 2` | 1 | `[64..95]`（仅 26 行 `64..89`） | `[96..127]`（仅 4 列 `96..99`） | `104`（10.2%） | `104` | `920` |
| **全局合计** | `grid = (4, 3, 1)` | **12** | $N_1 = 90$ 行 | $N_0 = 100$ 列 | — | **$9000 = 90 \times 100$** | **$3288$** |

### 2. 片上寄存器广播、数据复用与合并访存分析

在硬件微架构层面，本题之所以选择 **2D 分块（$B_1 \times B_0$）** 而非按行 1D 分块（$1 \times B_0$），根本原因在于**片上寄存器数据复用**与**写回合并访存**的双重收益：

<div class="formula-card">
<div class="box-label">硬件性能推导：2D 分块复用倍率、合并写事务与算术强度</div>

**1. 输入向量在寄存器内的免费广播复用**

每个 Program 实例只从显存加载 1 条长度为 $B_0 = 32$ 的 `x` 切片（$128\text{ B}$，恰好 1 条 L1 缓存行）与 1 条长度为 $B_1 = 32$ 的 `y` 切片（$128\text{ B}$，恰好 1 条 L1 缓存行）。随后 `x[None, :] + y[:, None]` 完全在 SM 的寄存器文件内完成外积广播：

- 每个载入寄存器的 $x_i$ 在本块内被复用 $B_1 = 32$ 次；
- 每个载入寄存器的 $y_j$ 在本块内被复用 $B_0 = 32$ 次。

在整个 $G_0 \times G_1 = 4 \times 3$ 网格上，跨块总访存元素数（不计 L2 缓存命中时）为：

- 读取 `x` 的总元素数：$G_1 \cdot N_0 = 3 \times 100 = 300$ 个 FP32（$1200\text{ B}$）；若退化为 $B_1 = 1$ 的 1D 写法，需重复读取 $90 \times 100 = 9000$ 次，多耗 $30\times$ 读流量。
- 读取 `y` 的总元素数：$G_0 \cdot N_1 = 4 \times 90 = 360$ 个 FP32（$1440\text{ B}$）；若退化为 $B_0 = 1$ 的 1D 写法，需重复读取 $100 \times 90 = 9000$ 次，多耗 $25\times$ 读流量。
- 写回 `z` 的总元素数：$N_1 \cdot N_0 = 9000$ 个 FP32（$36000\text{ B}$）。

**2. 算术强度与瓶颈转移**

总有效浮点运算量 $\text{FLOPs} = N_1 N_0 = 9000$，总访存字节数 $\text{Bytes}_{\text{total}} = 4 \cdot (G_1 N_0 + G_0 N_1 + N_1 N_0) = 38640\text{ B}$，算术强度为：

$$\text{AI} = \frac{N_1 N_0}{4\big(N_1 N_0 + \lceil N_1/B_1 \rceil N_0 + \lceil N_0/B_0 \rceil N_1\big)} = \frac{9000}{38640} \approx 0.233\;\text{FLOP/B}$$

当 $N_0, N_1 \gg B_0, B_1$ 时，其渐近极限为：

$$\text{AI}_{\infty} = \frac{1}{4\left(1 + \frac{1}{B_1} + \frac{1}{B_0}\right)} \xrightarrow{B_0=B_1=32} \frac{1}{4.25} \approx 0.235\;\text{FLOP/B}$$

对比 1D 向量加常数（$\text{AI} = 0.125\text{ FLOP/B}$），算术强度接近翻倍。此时输出写回 $z$ 独占 $36000 / 38640 = 93.2\%$ 的总显存流量——核函数成为纯粹的 **Write-Dominated Memory-Bound 算子**。

**3. 输出矩阵 `z` 的合并写回（Coalesced Store）**

由于最内层维度是 `off_x`（步长 $1$），在 `P = off_y[:, None] * N0 + off_x[None, :]` 中，同一行 $u$ 内相邻列 $v$ 与 $v + 1$ 的物理字节地址差严格为：

$$\Delta \text{addr}_z = \big(P_{u, v+1} - P_{u, v}\big) \cdot 4\text{ B} = 4\text{ B}$$

因此对内部完整块而言，写回的 32 行中每一行 $32 \times 4\text{ B} = 128\text{ B}$ 都可被 Warp 打包为单次连续 128 字节缓存行写事务，不会发生跨行 Strided 写退化。

</div>

### 3. 交互实验：2D 分块偏移矩阵与四类边界掩码切换

使用下方 Triton 2D 偏移与掩码模拟器，观察 2D Tile 跨边界移动时的线性偏移计算与 `MASK=0` 裁切规律。

> **命名对照提示**：下方模拟器采用标准矩阵行优先记号——`N0` 表示有效行数（块高 `B0 = 2`）、`N1` 表示有效列数（块宽 `B1 = 4`），线性公式为 `off_0[:, None] * N1 + off_1[None, :]`。这与本题 Triton-Puzzles 的“轴 0 = 列（`N0`）、轴 1 = 行（`N1`）”在字母编号上互为镜像，但底层的“**行索引 × 列数 + 列索引**”行主序原则与双维 `&` 掩码机制完全一致。

建议依次执行以下 3 组对照操作：

- **实验 1（定位四类 Tile 状态）**：将有效行数设为 `3`、有效列数设为 `5`（两者均不可被块尺寸 `2 × 4` 整除）。依次将 `Program ID` 从 `(0, 0)` 滑到 `(0, 1)`、`(1, 0)`、`(1, 1)`，观察 4 个块依次对应本题的**内部完整块**（`8/8 = 100%`）、**右边界尾块**（`2/8 = 25%`）、**底边界尾块**（`4/8 = 50%`）与**右下角双越界块**（`1/8 = 12.5%`）。
- **实验 2（验证行主序步长随列数跳变）**：保持 `Program ID = (0, 0)`、有效行数 `3`，将有效列数从 `4` 改为 `5` 再改为 `6`。紧盯第 2 行首格 `(1, 0)` 的线性地址依次从 `ptr+4` 跳变为 `ptr+5`、`ptr+6`——直观印证行步长永远等于**总列数**，而不是总行数或块宽度。
- **实验 3（观察回绕风险源头）**：在有效行数 `3`、有效列数 `5`、块 `(0, 1)` 下，坐标 `(0, 5)` 已转为 `MASK=0`；若不加列掩码，其线性偏移 `0 * 5 + 5 = 5` 恰好等于块 `(0, 0)` 中有效单元 `(1, 0)` 的 `ptr+5`，从而触发跨块静默覆写。

<div data-widget="pz-triton-mask"></div>

### 4. 双轨对照：Triton Puzzle 4 vs GPU Puzzle 5 & 7

本题在 CUDA 轨道上对应 [GPU Puzzle 5：Broadcast](../gpu-p05-broadcast/)（2D 外积广播加）与 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/)（2D 网格跨块分片）的组合，两种抽象层级的映射关系如下：

| 架构维度 | Triton Puzzle 4（块级 SPMD） | GPU Puzzle 5 + 7（Numba CUDA · 线程级 SIMT） |
| :--- | :--- | :--- |
| **全局坐标构造** | `off_x = pid_0 * B0 + tl.arange(0, B0)`<br>`off_y = pid_1 * B1 + tl.arange(0, B1)` | `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`<br>`j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y` |
| **外积读取方式** | 1D 加载 `x`、`y` 后在片上寄存器执行 `x[None, :] + y[:, None]` | 每个 `(i, j)` 线程直接读取标量 `a[i, 0] + b[0, j]`（依赖 L1/L2 缓存广播） |
| **越界防护语法** | 向量布尔掩码 `mask_x`、`mask_y` 与双维按位与 `mask_y[:, None] & mask_x[None, :]` | 标量控制流 `if i < size and j < size:` |
| **2D 内存寻址** | 手动按行主序计算线性指针 `z_ptr + off_y[:, None] * N0 + off_x[None, :]` | Numba 封装多维数组视图，可直接下标写入 `out[i, j]` |
| **块内同步需求** | 无需手动同步，单 Program 内按 SSA 数据流有序降低到 Warp 指令 | 无 Shared Memory 共享时同样无需 `cuda.syncthreads()` |

## 参考题解与逐行剖析

在展开参考代码前，请独立检查三个关键点：（1）`off_x` 与 `off_y` 分别乘以 `B0` 还是 `B1`？（2）`off_z` 中哪一维乘以行步长 `N0`？（3）为什么 `tl.load` 与 `tl.store` 一共需要三个掩码？

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码（标准解）

```python
@triton.jit
def add_vec_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # 1. 构造列轴（x，长度 N0）与行轴（y，长度 N1）的 1D 全局偏移向量
    off_x = pid_0 * B0 + tl.arange(0, B0)
    off_y = pid_1 * B1 + tl.arange(0, B1)

    # 2. 分别构造两条输入向量的 1D 越界掩码
    mask_x = off_x < N0
    mask_y = off_y < N1

    # 3. 1D 合并加载 x 切片与 y 切片；越界槽位安全填充 0.0
    x = tl.load(x_ptr + off_x, mask=mask_x, other=0.0)
    y = tl.load(y_ptr + off_y, mask=mask_y, other=0.0)

    # 4. 利用 [None, :] 与 [:, None] 升维广播，在寄存器内完成 (B1, B0) 外积相加
    z = x[None, :] + y[:, None]

    # 5. 按行主序（列数 N0 为行步长）构造 2D 输出偏移矩阵与双维联合掩码
    off_z = off_y[:, None] * N0 + off_x[None, :]
    mask_z = mask_y[:, None] & mask_x[None, :]

    # 6. 按双维联合掩码将 (B1, B0) 结果块写回全局显存
    tl.store(z_ptr + off_z, z, mask=mask_z)
```

### 逐行 IR 类型、张量形态与执行剖析

以默认配置 `N0 = 100, N1 = 90, B0 = 32, B1 = 32` 启动 `grid = (4, 3, 1)`，取最具代表性的右下角双越界块 `pid_0 = 3, pid_1 = 2` 追踪逐行状态：

| 行号与代码 | 变量形状 | Triton IR 静态类型 | `pid=(3, 2)` 下的具体取值与底层行为 |
| :--- | :--- | :--- | :--- |
| `off_x = pid_0 * B0 + tl.arange(0, B0)` | `(32,)` | `tensor<32xi32>` | `[96, 97, ..., 127]`，列坐标偏移向量 |
| `off_y = pid_1 * B1 + tl.arange(0, B1)` | `(32,)` | `tensor<32xi32>` | `[64, 65, ..., 95]`，行坐标偏移向量 |
| `mask_x = off_x < N0` | `(32,)` | `tensor<32xi1>` | 前 4 位为 `True`（`96..99`），后 28 位为 `False`（`100..127`） |
| `mask_y = off_y < N1` | `(32,)` | `tensor<32xi1>` | 前 26 位为 `True`（`64..89`），后 6 位为 `False`（`90..95`） |
| `x = tl.load(x_ptr + off_x, mask=mask_x, other=0.0)` | `(32,)` | `tensor<32xf32>` | 仅对 `x[96..99]` 发射显存读事务，后 28 个槽位直接置 `0.0`；`triton-viz` 将 `x[96..99]` 标为蓝色 |
| `y = tl.load(y_ptr + off_y, mask=mask_y, other=0.0)` | `(32,)` | `tensor<32xf32>` | 仅对 `y[64..89]` 发射显存读事务，后 6 个槽位直接置 `0.0`；`triton-viz` 将 `y[64..89]` 标为蓝色 |
| `z = x[None, :] + y[:, None]` | `(32, 32)` | `tensor<32x32xf32>` | `(1, 32)` 与 `(32, 1)` 在片上寄存器广播相加，第 `(u, v)` 项等于 `x[96+v] + y[64+u]`，零显存访问 |
| `off_z = off_y[:, None] * N0 + off_x[None, :]` | `(32, 32)` | `tensor<32x32xi32>` | 线性元素偏移矩阵，如 `(0, 0) → 6496`（`z[64, 96]`），`(25, 3) → 8999`（`z[89, 99]`） |
| `mask_z = mask_y[:, None] & mask_x[None, :]` | `(32, 32)` | `tensor<32x32xi1>` | 左上 `26 × 4 = 104` 个元素为 `True`，其余 `920` 个尾部槽位全为 `False` |
| `tl.store(z_ptr + off_z, z, mask=mask_z)` | 无返回值 | `void` | 仅将有效 `26 × 4` 子块写回 `z[64:90, 96:100]`，屏蔽全部越界写；`triton-viz` 将该子块标为橙色 |

### 为什么不在 `tl.load` 中省略 `other=0.0`？

严格来说，在纯外积加法中，所有依赖越界输入槽位的 `z[u, v]` 最终都会被 `mask_z` 屏蔽写回，即使越界槽位读入默认 `0.0` 或未定义值也不会污染输出 `z`。但显式写出 `other=0.0` 有两个重要工程价值：

1. **避免未初始化寄存器携带 `NaN` 引发异常传播**：在后续融合算子（如 [Triton Puzzle 5：Fused Outer Multiplication](../triton-p05-fused-outer-mul/) 或带归约的算子）中，未定义浮点位若恰好解释为 `NaN` 或 `Inf`，进入乘加或规约阶段会污染整行有效结果；
2. **明确算子单位元契约**：养成每次掩码加载都显式指定 `other`（加法/乘法用 `0.0`，求最大值用 `-float('inf')`）的习惯，可直接在编码阶段消灭后续 Softmax 与 FlashAttention 题目中的高频数值缺陷。

</details>

## 常见错误与工程陷阱

本题是 Triton 2D 分块内核的基准模板，几乎所有真实算子（外积融合、2D 卷积、GEMM）都会复用这套寻址与掩码骨架。以下 7 类错误最为高频：

| 陷阱类别 | 典型错误写法 | 底层根因与故障表现 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **行主序步长乘错轴（Stride 错误）** | `off_z = off_y[:, None] * N1 + off_x[None, :]` | 误把行数 `N1=90` 当行步长。Puzzle 3 因方阵 `N0=N1=32` 巧合通过，本题 `90 × 100` 立刻发生跨行错位与数值全错 | C 连续 `(N1, N0)` 矩阵的行步长永远是**列数 `N0`**：`off_y[:, None] * N0 + off_x[None, :]` |
| **扁平总长掩码引发静默回绕与写-写竞态** | `mask_z = off_z < N0 * N1` | 如前推导，`pid=(3, 0)` 的越界列 `off_x=100` 算出 `off_z=100 < 9000`，非法回绕覆写 `z[1, 0]`，与 `pid=(0, 0)` 产生**写-写数据竞态**（Write-Write Race）且不报越界 | 必须使用双维独立比较再按位与：`mask_z = (off_y[:, None] < N1) & (off_x[None, :] < N0)` |
| **漏传 `mask_x`/`mask_y` 或 `mask_z`（越界读写）** | `tl.load(x_ptr + off_x)` 或 `tl.store(z_ptr + off_z, z)` | `pid_0=3` 越界访问 `x[100..127]`，`pid_1=2` 越界访问 `y[90..95]`，`triton-viz` 立即报 `Invalid Access`，物理 GPU 触发非法显存访问 | 两条输入加载与二维输出写回全部必须携带对应掩码 |
| **用 Python `and` 替代按位与 `&`（或漏括号）** | `mask_y[:, None] and mask_x[None, :]` 或 `off_y[:, None] < N1 & off_x[None, :] < N0` | Triton 张量不支持 Python 短路逻辑 `and`；而 `&` 优先级高于 `<`，漏写括号会被解析为 `N1 & off_x` 导致编译/逻辑错误 | 使用按位与 `&`，且比较式外加圆括号，或先存为 `mask_y` / `mask_x` 再相与 |
| **广播轴写反导致转置错位** | `z = x[:, None] + y[None, :]` | 当 `B0 == B1 == 32` 时，结果形状仍为 `(32, 32)` 不会报维度不匹配，但写入的是 $x_u + y_v$（转置结果），`torch.allclose` 静默失败 | 严格对齐 `add_vec_block_spec` 的广播方向：`x[None, :] + y[:, None]` |
| **错绑 `pid_0`/`pid_1` 或漏乘 `B0`/`B1`（竞态 + 漏写）** | `off_y = pid_1 + tl.arange(0, B1)` 或互换 `pid_0`、`pid_1` | 多个 Program 重叠写入同一子块造成写-写竞态，而其余矩阵区域未被写入（残留随机初值）；互换 `pid` 后在 `grid=(4, 3, 1)` 下会在轴 1 越界或在轴 0 漏掉最后 1 块 | 严格对照 `grid = (cdiv(N0, B0), cdiv(N1, B1), 1)`：`pid_0` 配 `B0/N0`，`pid_1` 配 `B1/N1` |
| **套用 CUDA 思维寻找 `syncthreads()`** | 担心加载 `x`/`y` 与写回 `z` 之间缺少块内或跨块同步屏障 | Triton 单 Program 内部遵循 SSA 静态单赋值数据流依赖，无需手写 `syncthreads()`；12 个 Program 的有效写回域经双维掩码裁剪后两两不相交，跨块间零数据依赖 | 不需要任何同步原语；保证写入域不相交的核心是正确的 `pid` 分块与双维掩码 |

## 工程自测题

完成实现后，独立作答以下 3 个问题再展开核对解析：

<details><summary>Q1：如果将测试规格改为 B={"B0": 64, "B1": 16}、nelem={"N0": 100, "N1": 90}，启动网格 grid 会变成多少？add_vec_block_kernel 需要修改代码吗？右下角尾块的有效槽位占比是多少？</summary>

1. **新网格尺寸**：
   $$G_0 = \text{cdiv}(100, 64) = 2,\qquad G_1 = \text{cdiv}(90, 16) = 6,\qquad \text{grid} = (2, 6, 1)$$
   共启动 $2 \times 6 = 12$ 个 Program 实例。
2. **代码无需任何修改**：因为 `B0`、`B1` 均通过 `tl.constexpr` 参数化传入，且偏移矩阵形状 `(B1, B0) = (16, 64)` 与广播 `x[None, :] + y[:, None]` 的结果形状 `(16, 64)` 严格一致，JIT 会自动重新编译特化版本。
3. **右下角尾块（`pid_0 = 1, pid_1 = 5`）有效占比**：
   - 列有效范围 `64..99`，共 $100 - 64 = 36$ 列；
   - 行有效范围 `80..89`，共 $90 - 80 = 10$ 行；
   - 有效槽位 $10 \times 36 = 360$，总槽位 $16 \times 64 = 1024$，有效占比 $360 / 1024 \approx 35.16\%$。

</details>

<details><summary>Q2：在 add_vec_block_kernel 中，为什么如果把 z = x[:, None] + y[None, :] 写反，在 B0 = 32, B1 = 32 时不会触发任何编译或形状报错，但在 B0 = 64, B1 = 16 时会立刻编译报错？</summary>

在 `z = x[:, None] + y[None, :]` 中，`x[:, None]` 形状为 `(B0, 1)`，`y[None, :]` 形状为 `(1, B1)`，广播后 `z` 的形状是 `(B0, B1)`；而随后构造的输出指针矩阵 `off_z = off_y[:, None] * N0 + off_x[None, :]` 形状是 `(B1, B0)`。

- 当 $B_0 = B_1 = 32$ 时，`(B0, B1)` 与 `(B1, B0)` 恰好同为 `(32, 32)`，`tl.store` 不会检测到任何静态形状冲突，错误会潜伏到运行期才被 `torch.allclose` 抓出；
- 当 $B_0 = 64,\; B_1 = 16$ 时，`z` 形状为 `(64, 16)` 而 `off_z` 形状为 `(16, 64)`，Triton 编译器在静态类型检查阶段就会立即因 `tl.store` 指针与值形状不匹配而报错。

这也是工程实践中测试 2D 内核时**务必选用非对称块尺寸**（$B_0 \ne B_1$）与**非方阵输入**（$N_0 \ne N_1$）的核心原因。

</details>

<details><summary>Q3：在 Triton 中写 2D 输出时，若某块处于右边界（pid_0 = 3, pid_1 = 0），只给 tl.load 加了 mask_x 和 mask_y，而 tl.store 漏写了 mask_z 但误写了 mask=off_z < N0 * N1，会出现什么具体故障？</summary>

对于 `pid_0 = 3, pid_1 = 0`，`off_y = [0..31]`，`off_x = [96..127]`。其中越界的 28 列（`100..127`）在每一行 $u \in [0, 31]$ 都会计算出：

$$\text{off\_z}[u, v] = u \cdot 100 + (96 + v) = (u + 1) \cdot 100 + (v - 4) \quad (v \in [4, 31])$$

这些地址全部落在 $[100, 3227] \subset [0, 8999]$ 内，全部绕过 `off_z < 9000` 检查，**把本属于越界槽位的 `0.0 + y[u]` 覆写到下一行的前 28 列 `z[u + 1, 0..27]` 上**！

由此同时引发两个严重后果：

1. **数值彻底破坏**：`z[1..32, 0..27]` 被 `pid=(3, 0)` 与真正拥有这些元素的 `pid=(0, 0)`、`pid=(0, 1)` 并发覆写，产生不可预测的写-写数据竞态；
2. **逃逸越界审计**：因为所有写入地址都在 `[0, 8999]` 合法显存区间内，底层显存保护机制与仅检查总缓冲边界的检测器均不会抛出越界异常，只能靠结果校验或严格的每维边界掩码规避。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 4 定型了全系列 2D 分块内核的标准五步范式：**双轴 `program_id` 生成独立 1D 全局偏移 → 独立 1D 掩码合并加载 → 寄存器内 `[:, None]` / `[None, :]` 免费广播计算 → 按列数 `N0` 步长构造行主序 2D 偏移矩阵 → 双维按位与 `&` 联合掩码安全写回**。

- **继续下一题**：[Triton Puzzle 5：Fused Outer Multiplication](../triton-p05-fused-outer-mul/) —— 复用本题完整的 2D 分块寻址骨架，在寄存器块内直接融合外积乘法与 ReLU 激活，省去中间矩阵的 HBM 往返流量；
- **前置回顾**：[Triton Puzzle 3：Outer Vector Add](../triton-p03-outer-add/) —— 对比单块 2D 广播与多块双维掩码的增量差异；
- **双轨对照学习**：[GPU Puzzle 5：Broadcast](../gpu-p05-broadcast/) 与 [GPU Puzzle 7：Blocks 2D](../gpu-p07-blocks-2d/) —— 对照 CUDA 线程级 2D 分块与标量分支守卫的实现形态。

</div>
