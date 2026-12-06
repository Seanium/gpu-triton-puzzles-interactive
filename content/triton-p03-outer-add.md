---
title: Triton Puzzle 3：Outer Vector Add（二维指针广播）
---

本节将 Triton 编程从一维向量操作推进至**二维张量构造与广播计算**：输入两条长度分别为 $N_0 = 32$ 与 $N_1 = 32$ 的一维浮点向量 $x$、$y$，通过 `[:, None]` 与 `[None, :]` 升维广播，在单个 Program 实例内完成二维外积和矩阵 $z \in \mathbb{R}^{N_1 \times N_0}$ 的计算与行主序写回。本题不引入多块切分（$B_0 = N_0,\ B_1 = N_1$），聚焦于 Triton 的二维坐标命名约定、广播张量形状推导与二维线性地址网格构建。

## 题目规格与张量布局

给定一维单精度浮点向量 $x \in \mathbb{R}^{N_0}$ 与 $y \in \mathbb{R}^{N_1}$，核函数需满足外积加法规范（Specification）：

$$z_{j, i} = x_i + y_j \quad \text{for } i = 1 \ldots B_0,\; j = 1 \ldots B_1$$

> 注：原题公式沿用 1-based 下标 $i = 1 \ldots B_0,\ j = 1 \ldots B_1$；在 Python 与 Triton 零基内存寻址中，对应 $i \in \{0, 1, \dots, B_0 - 1\}$ 与 $j \in \{0, 1, \dots, B_1 - 1\}$。请特别注意输出下标顺序为 $z_{j, i}$：$j$（向量 $y$）对应**行维（轴 0）**，$i$（向量 $x$）对应**列维（轴 1）**。

本题仅使用单个 Program 块轴配置，且块尺寸 `B0`、`B1` 分别与向量长度 `N0`、`N1` 完全相等。张量形态与测试配置如下表所示：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入向量 `x`** | `Float32[Tensor, "32"]` | 沿列维（轴 1）广播的行向量，长度 $N_0 = 32$，值域 $[-0.5, 0.5)$ |
| **输入向量 `y`** | `Float32[Tensor, "32"]` | 沿行维（轴 0）广播的列向量，长度 $N_1 = 32$，值域 $[-0.5, 0.5)$ |
| **输出矩阵 `z`** | `Float32[Tensor, "32 32"]` | 形状为 `(N1, N0)` 的连续行主序二维张量，共 $1024$ 个 FP32 元素 |
| **参考规范 `add_vec_spec`** | `x[None, :] + y[:, None]` | NumPy/PyTorch 广播外积和，输出 `(32, 32)` |
| **尺寸参数 `nelem`** | `{"N0": 32, "N1": 32}` | `N0` 为列宽（`x` 长度），`N1` 为行高（`y` 长度） |
| **分块参数 `B`（默认）** | `{"B0": 32, "B1": 32}` | `test()` 检测到 `"N1" in nelem` 时自动补全默认 `"B1": 32` |
| **启动网格 `grid`** | `(1, 1, 1)` | $\text{cdiv}(32, 32) = 1$、$\text{cdiv}(32, 32) = 1$，全局仅启动 $1$ 个 Program 实例 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 经 `triton_viz` 验证零越界读写，且数值与参考规范逐元素一致 |

![Triton Puzzle 3 (Outer Vector Add) 块级数据流示意图：左侧上方为蓝色圆角矩形 x（标有 1）、下方为粉色圆角矩形 y（标有 1），表示两个单块 1D 向量；右侧为绿色二维大矩形 z（标有 1），表示单个 Program 实例将 x 与 y 广播相加后写入完整的二维输出块 z](/assets/images/triton/triton_puzzle_3_outer_vector_add_c20_0.png)

结合上游数据流图，可以提炼出本题的三个结构特征：

- **输入 1D、输出 2D**：左侧 `x`（蓝块）与 `y`（粉块）均为长度 32 的一维连续向量，分别只需一次 1D `tl.load` 即可载入片上寄存器；右侧 `z`（绿块）是 $32 \times 32$ 的二维矩阵，需要一次 2D `tl.store` 写回。
- **单 Program 全覆盖**：三个张量均仅标有编号 `1`，说明启动网格为 `(1, 1, 1)`，不存在跨 Program 切分，也无需多块偏移叠加（多块二维网格将在 [Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) 中展开）。
- **无尾部填充但暗含轴序陷阱**：虽然 `N0 = N1 = 32` 呈正方形，使得行步长数值上恰好等于 `32`，但一旦把 `x` 与 `y` 的广播方向写反，输出矩阵就会整体转置而无法通过数值校验。

## 原始起始代码与测试框架

以下完整保留上游 `Triton-Puzzles.ipynb`（Cell 21）中 Puzzle 3 的参考规范、起始核函数脚手架与评测调用：

```python
def add_vec_spec(x: Float32[Tensor, "32"], y: Float32[Tensor, "32"]) -> Float32[Tensor, "32 32"]:
    return x[None, :] + y[:, None]

@triton.jit
def add_vec_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    # TODO: add implementation
    return

test(add_vec_kernel, add_vec_spec, nelem={"N0": 32, "N1": 32})
```

评测函数 `test(puzzle, puzzle_spec, nelem={}, B={"B0": 32}, viz=True)`（定义于上游 Cell 3）在本题中的执行链路包含四个关键细节：

1. **自动补全二维块参数 `B1`**：调用处未显式传入 `B`，函数默认 `B = {"B0": 32}`；随后检查 `if "N1" in nelem and "B1" not in B: B["B1"] = 32`，自动补齐 `B1 = 32`。
2. **三张量自动分配与指针解包**：解析 `add_vec_spec` 的 `jaxtyping` 类型标注，依次分配形状为 `(32,)` 的 `x`、`(32,)` 的 `y` 与 `(32, 32)` 的 `z`（均按 `torch.rand(*shape) - 0.5` 初始化），传入内核时自动解包为三个扁平标量指针 `x_ptr`、`y_ptr`、`z_ptr`。
3. **三维启动网格计算**：
   ```python
   grid = lambda meta: (
       triton.cdiv(nelem["N0"], meta["B0"]),
       triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
       triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
   )
   ```
   代入 `N0 = 32, B0 = 32, N1 = 32, B1 = 32`，得到 `grid = (1, 1, 1)`。
4. **追踪与校验**：经 `triton_viz.trace("tracer")(add_vec_kernel)[grid](x, y, z, B0=32, B1=32, N0=32, N1=32)` 运行后，核对输出矩阵 `z` 与 `add_vec_spec(x, y)` 是否满足 `rtol=1e-3, atol=1e-3`，并在可视化界面中以蓝色标示 `x`/`y` 读取、橙色标示 `z` 写入。

<div class="intuition-box">

<div class="box-label">核心约定：Triton Puzzles 的右到左维度命名（N0 = 列宽，N1 = 行高）</div>

上游 Notebook 在导言（Cell 4）中明确指出：**PyTorch 张量的索引维度按“列、行、深度”即从右到左（right-to-left）编号**。这一约定贯穿 Puzzle 3 至 Puzzle 12，极易与传统矩阵记号混淆：

- **轴 0 参数（`N0`, `B0`, `pid_0`）**：始终绑定张量**最右侧（内层、内存连续）的列维**，即向量 `x` 的长度与矩阵 `z` 的列数。
- **轴 1 参数（`N1`, `B1`, `pid_1`）**：绑定张量**次右侧（外层）的行维**，即向量 `y` 的长度与矩阵 `z` 的行数。
- **输出形状与步长**：因此输出张量 `z` 的 PyTorch 形状为 `(N1, N0)`——在 Puzzle 3 中为 `(32, 32)`，在非方阵的 [Triton Puzzle 4](../triton-p04-outer-add-block/) 中为 `(90, 100)`（其中 `N0 = 100, N1 = 90`）。行主序下，每跳过一行需跨过 **`N0` 个元素**，而非 `N1` 个元素。

</div>

## 硬件执行模型、二维广播与数学推导

### 升维广播代数与二维指针网格构造

在 Triton 中，基地址指针 `z_ptr` 仅指向 `z[0, 0]` 的首字节，内核并不感知 PyTorch 张量的二维 `shape` 与 `stride` 元数据。要向一块二维矩阵区域发起向量化写回，必须分两步完成：先用 `[:, None]` 与 `[None, :]` 构造**二维数据块**，再用同样的广播机制构造**二维指针地址矩阵**（这正是上游 Cell 7 二维访存演示的直接应用）。

<div class="formula-card">

<div class="box-label">数学推导：广播外积和、行主序线性化双射、数据复用与 Roofline 分析</div>

**1. 升维切片与广播形状推导**

设片上加载的两个一维块张量为 $\mathbf{x} \in \mathbb{R}^{B_0}$ 与 $\mathbf{y} \in \mathbb{R}^{B_1}$。若直接书写 `x + y`，当 $B_0 = B_1$ 时执行的是 1D 逐元素加法（输出形状 `(B0,)`），当 $B_0 \ne B_1$ 时直接触发广播形状不匹配错误。

利用 `None`（等价于 `tl.newaxis`）插入长度为 1 的虚拟轴：

$$\mathbf{x}[\text{None}, :] \in \mathbb{R}^{1 \times B_0}, \qquad \mathbf{y}[:, \text{None}] \in \mathbb{R}^{B_1 \times 1}$$

按 NumPy/Triton 广播规则，逐维取两者长度的较大值，长度为 $1$ 的轴沿另一张量的对应长度逻辑展开（零显存拷贝）：

$$(1, B_0) \oplus (B_1, 1) \longrightarrow \big(\max(1, B_1),\; \max(B_0, 1)\big) = (B_1, B_0)$$

对任意位置 $(j, i) \in \{0, \dots, B_1 - 1\} \times \{0, \dots, B_0 - 1\}$，广播加法逐元素展开为：

$$Z_{j, i} = (\mathbf{x}[\text{None}, :])_{0, i} + (\mathbf{y}[:, \text{None}])_{j, 0} = x_i + y_j$$

以 $B_0 = B_1 = 3$ 为例显式展开该二维外积和矩阵：

$$Z = \begin{bmatrix} x_0 & x_1 & x_2 \\ x_0 & x_1 & x_2 \\ x_0 & x_1 & x_2 \end{bmatrix} + \begin{bmatrix} y_0 & y_0 & y_0 \\ y_1 & y_1 & y_1 \\ y_2 & y_2 & y_2 \end{bmatrix} = \begin{bmatrix} x_0 + y_0 & x_1 + y_0 & x_2 + y_0 \\ x_0 + y_1 & x_1 + y_1 & x_2 + y_1 \\ x_0 + y_2 & x_1 + y_2 & x_2 + y_2 \end{bmatrix}$$

可见同一行 $j$ 共享 $y_j$、沿列遍历 $x_i$；同一列 $i$ 共享 $x_i$、沿行遍历 $y_j$。

**2. 行主序线性化偏移矩阵与双射性验证**

PyTorch 连续二维张量 `z`（形状 `(N1, N0)`）采用 C 语言**行主序**（Row-Major）存储：内层列维（长度 $N_0$）步长为 $s_1 = 1$，外层行维（长度 $N_1$）每增加 $1$ 行需跨过整行 $N_0$ 个元素，故步长为 $s_0 = N_0$。元素 $z_{j, i}$ 相对于首地址的线性元素偏移为：

$$\text{off}_z(j, i) = j \cdot s_0 + i \cdot s_1 = j \cdot N_0 + i$$

在 Triton 中，先生成两条 1D 整数偏移向量：

$$\mathbf{o}_x = \text{tl.arange}(0, B_0) = [0, 1, \dots, B_0 - 1], \qquad \mathbf{o}_y = \text{tl.arange}(0, B_1) = [0, 1, \dots, B_1 - 1]$$

借助同一套广播语法即可直接构造形状为 $(B_1, B_0)$ 的二维元素偏移矩阵 $\mathbf{O}_z$：

$$\mathbf{O}_z = \mathbf{o}_y[:, \text{None}] \cdot N_0 + \mathbf{o}_x[\text{None}, :] \in \mathbb{Z}^{B_1 \times B_0}$$

设 `z_ptr` 的物理显存基地址为 $\text{base}_z$，单精度浮点字节宽度 $w = 4\text{ B}$，则槽位 $(j, i)$ 的物理字节地址为：

$$\text{addr}_z(j, i) = \text{base}_z + \big(j \cdot N_0 + i\big) \cdot w = \text{base}_z + 4(j \cdot N_0 + i)$$

代入本题条件 $B_0 = N_0 = 32$、$B_1 = N_1 = 32$ 验证边界双射性：

- 最小元素偏移：$\text{off}_z(0, 0) = 0 \cdot 32 + 0 = 0$；
- 最大元素偏移：$\text{off}_z(31, 31) = 31 \cdot 32 + 31 = 992 + 31 = 1023 = N_1 N_0 - 1$；
- 唯一偏移总数：由带余除法唯一性（对任意 $0 \le k < N_1 N_0$，存在唯一 $j = \lfloor k / N_0 \rfloor$ 与 $i = k \bmod N_0$），$\mathbf{O}_z$ 严格构成 $\{0, \dots, 31\}^2 \to \{0, \dots, 1023\}$ 的双射，无越界槽位、无地址重叠写冲突。

**3. 合并访存（Coalescing）、片上数据复用与寄存器占用**

1. **向量化合并读/写**：
   - 加载 `x` 与 `y` 各读取 $32 \times 4\text{ B} = 128\text{ B}$ 连续显存，分别命中**单次 128 字节 L1 Cache Line 合并事务**。
   - 写回 `z` 时，固定任意行 $j$，相邻列槽位的字节地址增量为：
     $$\Delta_i \text{addr}_z = \text{addr}_z(j, i + 1) - \text{addr}_z(j, i) = 4\text{ B}$$
     每行 $32$ 个元素严格占据连续 $128\text{ B}$，编译器将其降低为 $32$ 条满效率的 128 字节合并存储事务（总写入 $4096\text{ B} = 4\text{ KiB}$）。
2. **片上广播复用倍率**：
   - 若在 HBM 中先把 `x` 和 `y` 物化为两张 $(N_1, N_0)$ 矩阵再相加，需读取 $2 N_1 N_0 \cdot 4\text{ B}$；而本核函数将 $x$、$y$ 载入片上寄存器后复用 $B_1$ 次与 $B_0$ 次，HBM 读取压缩倍率为：
     $$R_{\text{read}} = \frac{2 N_1 N_0}{N_0 + N_1}$$
     代入 $N_0 = N_1 = 32$ 得 $R_{\text{read}} = \frac{2 \times 1024}{64} = 32\times$（HBM 读取量由 $8192\text{ B}$ 降至 $256\text{ B}$）。
3. **片上寄存器足迹**：
   - 二维结果块 `z` 占 $32 \times 32 \times 4\text{ B} = 4096\text{ B}$（$1024$ 个 32 位寄存器），在 Triton 默认 `num_warps = 4`（$128$ 个物理线程）下，每线程仅分摊 $1024 / 128 = 8$ 个浮点寄存器，远低于现代 SM 单线程 255 个寄存器的硬件上限。但若直接把单块扩展到 $N_0 = N_1 = 1024$，仅 `z` 就需要 $4\text{ MiB}$ 寄存器，将瞬间撑爆整颗 SM 的 $256\text{ KiB}$ 寄存器文件——这正是 [Triton Puzzle 4](../triton-p04-outer-add-block/) 必须引入 2D 分块的硬件根因。

**4. 算术强度（Arithmetic Intensity）与写带宽瓶颈**

总浮点运算量为 $\text{FLOPs} = N_0 N_1$；总片外 HBM 流量包含读 $x$（$4 N_0\text{ B}$）、读 $y$（$4 N_1\text{ B}$）与写 $z$（$4 N_0 N_1\text{ B}$）：

$$\text{Bytes}_{\text{HBM}} = 4\big(N_0 + N_1 + N_0 N_1\big)$$

算术强度为：

$$\text{AI} = \frac{N_0 N_1}{4(N_0 + N_1 + N_0 N_1)} = \frac{1}{4\left(1 + \frac{1}{N_1} + \frac{1}{N_0}\right)}$$

代入 $N_0 = N_1 = 32$：

$$\text{AI} = \frac{1024}{4 \times (32 + 32 + 1024)} = \frac{1024}{4352} = \frac{4}{17} \approx 0.235\;\text{FLOP/B}$$

当 $N_0, N_1 \to \infty$ 时，$\text{AI} \to 0.25\;\text{FLOP/B}$。相较于 [Triton Puzzle 1](../triton-p01-const-add/) 的 $0.125\;\text{FLOP/B}$，片上广播几乎抹平了输入读取成本，使算术强度接近翻倍；但输出矩阵 $z$ 本身必须完整写回 HBM，决定了外积加依然是**写带宽受限**（Write Memory-Bound）算子——唯有把后续逐元素算子（如 ReLU）在寄存器内原地融合（见 [Triton Puzzle 5](../triton-p05-fused-outer-mul/)），才能进一步减少全局写回次数。

</div>

### 交互实验：2D 偏移矩阵与行步长敏感性验证

使用下方 Triton 二维偏移与掩码模拟器（底层采用 $2 \times 4$ 块演示行主序偏移构造；请注意该控件沿用常规“行×列”记号，其中**有效列数**对应本题的列宽 `N0`、**有效行数**对应本题的行高 `N1`，两者底层的行主序代数 `row[:, None] * 列宽 + col[None, :]` 完全一致），按以下步骤观察关键现象：

- **实验 1（复现本题单块满载 2D 地址网格）**：将 `Program ID` 设为 `(0, 0)`，`有效行数` 设为 `2`，`有效列数` 设为 `4`。观察 `off_0 = [0, 1]` 与 `off_1 = [0..3]` 广播生成的二维地址网格：第 0 行为 `ptr+0` 至 `ptr+3`，第 1 行为 `ptr+4` 至 `ptr+7`，有效访存占比 `100%`（`8/8`），且同一行内地址严格步长 $+1$ 连续（对应 GPU 合并写回）。
- **实验 2（验证行步长必须乘整张矩阵列宽而非块宽）**：保持 `Program ID = (0, 0)` 与 `有效行数 = 2`，将 `有效列数` 从 `4` 拉大到 `6`。观察第 0 行保持 `ptr+0..ptr+3` 不变，而第 1 行立即从 `ptr+4..ptr+7` 跳变为 `ptr+6..ptr+9`——因为每行完整宽度变为 $6$，跳过第 0 行必须跨过 `列宽 = 6`（而非块宽 `4`）。
- **实验 3（预演 Puzzle 4 的二维网格与双维联合掩码）**：将 `有效行数` 设为 `3`、`有效列数` 设为 `5`，依次拖动 `Program ID` 遍历 `(0, 0) → (0, 1) → (1, 0) → (1, 1)`，观察当张量大于单块时，行边界与列边界如何通过逻辑与 `&` 共同裁切越界槽位。

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

### 跨范式对照：Triton Puzzle 3 vs GPU Puzzle 5

将本题与 CUDA 轨道的对应广播题 [GPU Puzzle 5：Broadcast](../gpu-p05-broadcast/) 对比，能清晰看到**块级广播**与**线程级显式 Stride-0 索引**的本质差异：

| 对比维度 | Triton Puzzle 3（Triton · 块级 SPMD） | GPU Puzzle 5（Numba CUDA · 线程级 SIMT） |
| :--- | :--- | :--- |
| **输入形态** | 1D 向量 `x:(32)` 与 `y:(32)` | 2D 单轴张量 `a:(2, 1)` 与 `b:(1, 2)` |
| **并行抽象单位** | 单个 Program 实例整块处理 $32 \times 32 = 1024$ 个输出 | 每个标量线程 `(threadIdx.x, threadIdx.y)` 计算 $1$ 个标量元素 |
| **广播实现方式** | 块级升维 `x[None, :] + y[:, None]`，由编译器调度片上寄存器复用 | 线程级零步长下标 `a[local_i, 0] + b[0, local_j]`，依赖 L1 缓存广播复用 |
| **输出寻址方式** | 显式行主序指针网格 `z_ptr + off_y[:, None] * N0 + off_x[None, :]` | 框架封装二维数组下标 `out[local_i, local_j]` |
| **HBM 读取语义** | 显式仅加载一次 `x`（32 元素）与一次 `y`（32 元素） | 每个活跃线程各自发出标量读指令，靠硬件 Warp 广播/缓存合并 |
| **轴顺序约定** | 右到左：`x` 沿列维（`N0`），`y` 沿行维（`N1`），`z` 形状 `(N1, N0)` | `i = threadIdx.x` 对应 `a` 行维，`j = threadIdx.y` 对应 `b` 列维 |

## 参考题解与逐行剖析

在展开参考代码前，先确认三个核心问题：两条 1D 偏移向量长度分别取哪个 `constexpr`？计算 `z` 时 `x` 和 `y` 各自在哪个轴插 `None`？构造 `off_z` 时行偏移 `off_y[:, None]` 应当乘以 `N0` 还是 `N1`？

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码（标准解）

```python
@triton.jit
def add_vec_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    # 1. 生成列维偏移 off_x (长度 B0) 与行维偏移 off_y (长度 B1)
    off_x = tl.arange(0, B0)
    off_y = tl.arange(0, B1)
    # 2. 按行主序构造 (B1, B0) 二维线性元素偏移矩阵：行号 * 列宽(N0) + 列号
    off_z = off_y[:, None] * N0 + off_x[None, :]

    # 3. 分别加载 1D 向量 x 与 y 到片上寄存器
    x = tl.load(x_ptr + off_x)
    y = tl.load(y_ptr + off_y)
    # 4. 升维广播计算 (1, B0) + (B1, 1) -> (B1, B0)
    z = x[None, :] + y[:, None]

    # 5. 通过 2D 指针矩阵一次性合并写回输出张量 z
    tl.store(z_ptr + off_z, z)
```

**工程防御写法（附带 1D 与 2D 联合掩码）**：本题保证 `B0 == N0` 且 `B1 == N1`，省略 `mask` 可完全通过 `test()` 与 `triton_viz`。若要兼容任意 $N_0 \le B_0$、$N_1 \le B_1$ 的非满块输入（并平滑过渡至 [Triton Puzzle 4](../triton-p04-outer-add-block/)），推荐写成带完整边界掩码的版本：

```python
@triton.jit
def add_vec_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    off_x = tl.arange(0, B0)
    off_y = tl.arange(0, B1)
    off_z = off_y[:, None] * N0 + off_x[None, :]

    mask_x = off_x < N0
    mask_y = off_y < N1
    mask_z = mask_y[:, None] & mask_x[None, :]

    x = tl.load(x_ptr + off_x, mask=mask_x, other=0.0)
    y = tl.load(y_ptr + off_y, mask=mask_y, other=0.0)
    z = x[None, :] + y[:, None]

    tl.store(z_ptr + off_z, z, mask=mask_z)
```

### 逐行 IR 类型、张量形态与执行剖析

以默认测试配置 `N0 = 32, N1 = 32, B0 = 32, B1 = 32, grid = (1, 1, 1)` 运行时，唯一 Program 实例的逐行静态类型与底层行为如下：

| 代码语句 | 逻辑形状 | Triton IR 静态类型 | 硬件 / 解释器执行行为 |
| :--- | :--- | :--- | :--- |
| `off_x = tl.arange(0, B0)` | `(32,)` | `tensor<32xi32>` | 片上生成列索引 `[0, 1, ..., 31]`，零显存流量 |
| `off_y = tl.arange(0, B1)` | `(32,)` | `tensor<32xi32>` | 片上生成行索引 `[0, 1, ..., 31]`，零显存流量 |
| `off_z = off_y[:, None] * N0 + off_x[None, :]` | `(32, 32)` | `tensor<32x32xi32>` | `(32, 1)` 乘标量 `N0` 后与 `(1, 32)` 广播相加，得到行主序偏移矩阵 `0..1023` |
| `x = tl.load(x_ptr + off_x)` | `(32,)` | `tensor<32xf32>` | 发射 1 次 128 B 合并全局读，将 `x[0..31]` 载入片上寄存器；`triton-viz` 标为蓝色 |
| `y = tl.load(y_ptr + off_y)` | `(32,)` | `tensor<32xf32>` | 发射 1 次 128 B 合并全局读，将 `y[0..31]` 载入片上寄存器；`triton-viz` 标为蓝色 |
| `z = x[None, :] + y[:, None]` | `(32, 32)` | `tensor<32x32xf32>` | 寄存器内隐式广播，完成 $1024$ 次并行 FP32 加法，不产生任何片外显存访问 |
| `tl.store(z_ptr + off_z, z)` | 无返回值 | `void` | 按 32 条连续 128 B 合并写事务将 `z` 写入 `z_ptr + 0..1023`；`triton-viz` 标为橙色 |

### 为什么 `off_z` 必须乘以运行期变量 `N0`，而不是编译期常量 `B0`？

在本题中 `N0 == B0 == 32`，写 `off_y[:, None] * B0 + off_x[None, :]` 碰巧能通过当前测试用例。但这属于**隐藏的内存步长 Bug**：

- 行主序矩阵第 $j$ 行的起始位置取决于**整张物理张量在显存中的真实列数 `N0`**（即行步长 `stride_0`），而与内核分块宽度 `B0` 无关。
- 一旦进入 [Triton Puzzle 4](../triton-p04-outer-add-block/)（`N0 = 100, B0 = 32`）或任何非对齐尺寸（如 `N0 = 20, B0 = 32`），用 `B0` 代替 `N0` 会使第 1 行从错误的地址开始覆写第 0 行或留下空洞，直接导致数据损坏。因此从本题开始就应严格养成用真实张量步长 `N0` 计算行偏移的习惯。

</details>

## 常见错误与工程陷阱

从 1D 单块向量跨越到 2D 广播与指针矩阵时，以下 6 类错误最为高频：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确做法 |
| :--- | :--- | :--- | :--- |
| **广播轴颠倒（矩阵转置错误）** | `z = x[:, None] + y[None, :]` | 计算出 $z_{j, i} = x_j + y_i$，正好是规范 $x_i + y_j$ 的转置；`triton-viz` 无越界报错，但 `torch.allclose` 必然返回 `False` | 严格对照 `add_vec_spec`：`x` 沿列维展开用 `x[None, :]`，`y` 沿行维展开用 `y[:, None]` |
| **漏写升维切片（1D 误相加）** | `z = x + y` | `x` 与 `y` 均为 `(32,)`，相加得 1D 向量 `(32,)`；传入 `tl.store(z_ptr + off_z, z)` 时因指针形状 `(32, 32)` 与值形状 `(32,)` 不兼容直接报编译错误（或隐式广播出错误结果） | 显式插入轴维度：`x[None, :] + y[:, None]`，确保 `z` 静态形状与 `off_z` 同为 `(B1, B0)` |
| **行步长写错（乘 `N1` 或 `B0`）** | `off_y[:, None] * N1 + off_x[None, :]` 或 `* B0` | 在 `32×32` 方阵下错误会被掩盖；一旦矩阵变为非方阵或 $B_0 < N_0$，每行起始地址错位，引发跨行覆盖或 `Invalid Access` 越界 | 行主序下 `z` 形状为 `(N1, N0)`，行步长恒为内层列宽 `N0`：`off_y[:, None] * N0 + off_x[None, :]` |
| **二维掩码用 `and` 或遗漏一维** | `mask_z = mask_y[:, None] and mask_x[None, :]` 或仅写 `off_z < N0 * N1` | Python 关键字 `and` 不支持 Triton 布尔张量逐元素运算，直接抛出编译异常；而线性比较 `off_z < N0 * N1` 在列越界时会把下一行开头误判为合法位置（折行踩内存） | 必须用位与运算符 `&` 对双维边界分别判定：`mask_z = (off_y[:, None] < N1) & (off_x[None, :] < N0)` |
| **转置构造 `off_z` 破坏合并写** | `off_z = off_x[:, None] + off_y[None, :] * N0`（再配合转置的 `z`） | 虽然若 `z` 同步转置数值仍正确，但内层轴步长变为 $N_0 \cdot 4\text{ B} = 128\text{ B}$，相邻线程访问相隔整行，在真实 GPU 上造成严重非合并写回（Uncoalesced Store），带宽暴跌 | 保持最右侧维度对应单位步长 `1`（即 `off_x[None, :]` 放在列维），确保 Warp 级连续 128 B 合并事务 |
| **误用 CUDA 同步思维或误写多块竞态** | 寻找 `syncthreads()` 同步 `x`/`y` 加载，或在扩成多块时漏加 `pid_0 * B0` / `pid_1 * B1` | Triton 同一 Program 内由 SSA 数据流保证 `tl.load` 先于加法与 `tl.store`，编译器自动处理块内同步；但若启动 2D 多块网格却不加 `pid` 偏移，所有 Program 会并发覆写左上角 `(0..B1-1, 0..B0-1)` 区域，形成写-写竞态（Write-Write Race） | 单块内无需手动同步；多块扩展时必须为两个轴分别叠加 `pid_0 * B0` 与 `pid_1 * B1` |

## 工程自测题

完成本节后，尝试独立推演以下 3 个工程问题，再展开解析核对：

<details><summary>Q1：为什么不能用一维线性条件 off_z < N0 * N1 来替代二维联合掩码 (off_y[:, None] < N1) & (off_x[None, :] < N0)？</summary>

假设张量尺寸为 `N0 = 3, N1 = 3`（共 $9$ 个有效元素），分块大小为 `B0 = 4, B1 = 4`。看第 $0$ 行、第 $3$ 列这个**列越界**槽位 $(j=0, i=3)$：

- 它的线性偏移为 $\text{off}_z(0, 3) = 0 \times 3 + 3 = 3 < 9$！
- 如果用一维条件 `off_z < N0 * N1`，该越界槽位会被错误判定为 `True`，并把无效计算结果写入线性地址 `3`——而地址 `3` 实际上是合法元素 **`z[1, 0]`** 的物理位置，直接造成**折行写冲突与数据污染**（且同一 Program 内两个不同槽位同时向同一地址写入，触发未定义竞态）。

因此，二维张量的边界保护绝不能退化为线性总长度比较，必须对行维与列维分别做 `< N1` 与 `< N0` 检查后再用 `&` 取交集。

</details>

<details><summary>Q2：在 z = x[None, :] + y[:, None] 中，Triton 编译器是否会先在显存中分配两张 32×32 的临时矩阵来存放广播后的 x 和 y？</summary>

**不会。** `x[None, :]` 与 `y[:, None]` 只是 Triton IR 里的静态形状扩展（`tt.expand_dims`）与广播视图（`tt.broadcast`），完全不触发任何全局显存分配或 HBM 读写。

编译降低到 GPU PTX/SASS 指令时，`x`（32 个 FP32）与 `y`（32 个 FP32）直接驻留在片上寄存器（或由编译器按需经 Shared Memory / Warp Shuffle 分发给负责不同行、列的线程），每个线程直接从寄存器中取出自己对应的 $x_i$ 与 $y_j$ 执行 `add.f32`，仅把最终结果 `z` 写回全局显存。这也是整个内核片外读取量只有 $256\text{ B}$、而非 $8192\text{ B}$ 的根本原因。

</details>

<details><summary>Q3：若将本题测试改为非方阵 N0 = 64, N1 = 16（且设 B0 = 64, B1 = 16），参考题解中的 add_vec_kernel 代码需要修改哪几行？</summary>

**一行都不需要修改。** 逐项验证：

1. `off_x = tl.arange(0, B0)` 自动编译特化为长度 `64`（$2^6$，满足 2 的幂约束）；
2. `off_y = tl.arange(0, B1)` 自动编译特化为长度 `16`（$2^4$，满足 2 的幂约束）；
3. `off_z = off_y[:, None] * N0 + off_x[None, :]` 自动生成形状 `(16, 64)` 的偏移矩阵，行步长为真实列宽 `N0 = 64`，覆盖 `0..1023`；
4. `z = x[None, :] + y[:, None]` 自动广播为 `(1, 64) + (16, 1) -> (16, 64)`，与 `z` 的形状 `(N1, N0) = (16, 64)` 严格一致。

唯一需要调整的只是宿主端 `test()` 的 `nelem={"N0": 64, "N1": 16}`、`B={"B0": 64, "B1": 16}` 以及 `add_vec_spec` 的类型标注。这也再次印证了参数化 `B0`/`B1` 与使用真实步长 `N0` 的重要性。

</details>

<div class="takeaway">

<div class="box-label">核心收束与下一步</div>

Triton Puzzle 3 确立了二维块级内核的标准范式：**分别生成列/行 1D 偏移 `off_x`/`off_y` → 用 `off_y[:, None] * N0 + off_x[None, :]` 构造行主序 2D 指针矩阵 → 各自加载 1D 输入后在片上以 `x[None, :] + y[:, None]` 完成零拷贝广播计算 → 按行连续合并写回 `z`**。

- **继续下一题**：[Triton Puzzle 4：Outer Vector Add Block](../triton-p04-outer-add-block/) —— 当矩阵尺寸扩大至 `(90, 100)` 超出单块容量时，引入 2D Program Grid（`pid_0`、`pid_1`）与双维联合掩码 `mask_y[:, None] & mask_x[None, :]`；
- **算子融合预告**：[Triton Puzzle 5：Fused Outer Multiplication](../triton-p05-fused-outer-mul/) —— 在同一 2D 外积骨架内原地融合 ReLU 激活，消除中间矩阵的 HBM 读写；
- **双轨对照学习**：[GPU Puzzle 5：Broadcast](../gpu-p05-broadcast/) —— 对比同一广播外积加在 Numba CUDA 线程级 SIMT 抽象下的显式 Stride-0 下标实现。

</div>
