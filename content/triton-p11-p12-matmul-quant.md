---
title: Triton Puzzles 11–12：Matrix Mult 与 INT4 量化矩阵乘
---

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">Puzzle 11 · 3D 分块矩阵乘</div>
<p>从 CUDA 手动管理共享内存跃迁到 Triton 块级 <code>tl.dot</code>：三维程序网格 <code>(pid_0, pid_1, pid_2)</code>、K 维滑窗累加与 Tensor Core 形状约束。</p>
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">Puzzle 12 · W4A16 量化矩阵乘</div>
<p>现代大模型推理的核心算子：<code>INT32</code> 位打包（8×INT4）、移位掩码解包、分组反量化与片上 <code>tl.dot</code> 融合。</p>
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">硬件主线 · Roofline 与带宽压缩</div>
<p>定量推导 LLM Decode 阶段的内存带宽瓶颈，证明 W4A16 融合反量化为何能带来接近 4× 的 HBM 带宽压缩与解码加速。</p>
</div>
</div>

在前一章中，你已经用 Triton 写出了 FlashAttention（Puzzle 9）和 2D 卷积（Puzzle 10）。最后这两道压轴题将直击现代深度学习计算系统的心脏：**通用矩阵乘（GEMM）**与**低比特权重量化矩阵乘（W4A16 Quantized GEMM）**。

在 CUDA（GPU Puzzle 14）中，为了写出一个具备片上数据复用的分块矩阵乘，我们必须显式声明两块 `cuda.shared.array`，手动搬运每一个元素，并在每轮滑窗中插入两次 `cuda.syncthreads()` 消除读写竞态。而在 Triton 中，编译器接管了共享内存分配、异步拷贝（`cp.async`）、Bank Conflict 规避以及 Tensor Core 的 `mma` 指令调度——开发者只需以**二维/三维块张量**的视角编写索引、掩码和 `tl.dot` 循环，并在 Puzzle 12 中进一步把 **INT4 位解包 + 分组反量化**直接融合进片上寄存器流水线，避免将解压后的浮点权重写回高延迟的 HBM。

---

## Puzzle 11：Matrix Multiplication（3D 批处理分块矩阵乘）

### 1. 原题规格与约束

Puzzle 11 要求实现一个**三维批处理（Batched）分块矩阵乘法**。输入张量 $x$ 与 $y$ 均包含批量维度，输出 $z$ 为逐批矩阵乘积：

$$z_{i, j, k} = \sum_{l=0}^{\text{MID}-1} x_{i, j, l} \times y_{i, l, k} \quad \text{for } i \in [0, N_2),\; j \in [0, N_0),\; k \in [0, N_1)$$

原题给出的 PyTorch 参考规格（`dot_spec`）、Triton 内核签名（`dot_kernel`）以及测试启动配置如下：

```python
def dot_spec(
    x: Float32[Tensor, "4 32 32"],
    y: Float32[Tensor, "4 32 32"],
) -> Float32[Tensor, "4 32 32"]:
    return x @ y

@triton.jit
def dot_kernel(
    x_ptr, y_ptr, z_ptr,
    N0, N1, N2, MID,
    B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr, B_MID: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    pid_2 = tl.program_id(2)
    # TODO: add implementation

test(
    dot_kernel,
    dot_spec,
    B={"B0": 16, "B1": 16, "B2": 1, "B_MID": 16},
    nelem={"N0": 32, "N1": 32, "N2": 4, "MID": 32},
)
```

审题时务必先对齐**三个程序网格轴（Program Grid）与张量物理维度的对应关系**——这是本题最容易写反的地方：

| 逻辑符号 | 物理含义 | 所属张量维度 | 对应程序轴 | 测试规模 | 块大小 | 网格数 `cdiv(N, B)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `N2` | 批大小（Batch） | `x.shape[0]`, `y.shape[0]`, `z.shape[0]` | `pid_2 = tl.program_id(2)` | `4` | `B2 = 1` | `4` |
| `N0` | 左矩阵行数（$M$） | `x.shape[1]`, `z.shape[1]` | `pid_0 = tl.program_id(0)` | `32` | `B0 = 16` | `2` |
| `N1` | 右矩阵列数（$N$） | `y.shape[2]`, `z.shape[2]` | `pid_1 = tl.program_id(1)` | `32` | `B1 = 16` | `2` |
| `MID` | 收缩维度（$K$） | `x.shape[2]`, `y.shape[1]` | 内层 `for k` 循环分块 | `32` | `B_MID = 16` | 循环 2 步 |

测试框架 `test()` 启动的三维网格为：

$$\text{grid} = \left(\left\lceil\frac{N_0}{B_0}\right\rceil,\;\left\lceil\frac{N_1}{B_1}\right\rceil,\;\left\lceil\frac{N_2}{B_2}\right\rceil\right) = (2, 2, 4)$$

共启动 $2 \times 2 \times 4 = 16$ 个并行 Program 实例，每个 Program 独立负责输出张量 $z$ 中一个形状为 $(B_2, B_0, B_1) = (1, 16, 16)$ 的结果块。

### 2. 原版可视化图解

![Triton Puzzle 11：沿收缩维度 K 滑窗分块加载 x（蓝）与 y（红）子块，经 tl.dot 累加得到输出 z（绿）子块的示意图](/assets/images/triton/triton_puzzle_11_matrix_multiplication_c44_0.png)

观察原版图解中单批矩阵的切分方式：
- **输出张量 `z`（绿色）**：按行块 `1, 2`（对应 `pid_0`）和列块 `1, 2`（对应 `pid_1`）划分为 4 个互不重叠的输出块 `(1,1), (1,2), (2,1), (2,2)`。每个输出块由一个 Program 独占写回，彻底避免了原子加（Atomic Add）竞争。
- **左矩阵 `x`（蓝色）与右矩阵 `y`（红色）**：虚线轮廓表示沿内积收缩维度 `MID` 滑动加载的后续子块。例如负责输出块 `(1,2)` 的 Program，会在 `for k in range(0, MID, B_MID)` 循环中，依次加载 `x` 的第 1 行带上的各个 $(B_0, B_{\text{MID}})$ 子块，以及 `y` 的第 2 列带上的各个 $(B_{\text{MID}}, B_1)$ 子块，并把每次 `tl.dot` 的部分乘积累加到片上寄存器 `acc` 中。

### 3. 3D 指针步长、K 维分块累加与 `tl.dot` 硬件推导

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · 3D 行主序步长（Strides）与分块内积分解</div>

PyTorch 默认采用 C-contiguous（行主序）存储，最右侧维度步长为 $1$。三个三维张量的形状分别为：
- $x \in \mathbb{R}^{N_2 \times N_0 \times \text{MID}}$，步长为 $(\text{stride}_{x,0},\; \text{stride}_{x,1},\; \text{stride}_{x,2}) = (N_0 \cdot \text{MID},\; \text{MID},\; 1)$
- $y \in \mathbb{R}^{N_2 \times \text{MID} \times N_1}$，步长为 $(\text{stride}_{y,0},\; \text{stride}_{y,1},\; \text{stride}_{y,2}) = (\text{MID} \cdot N_1,\; N_1,\; 1)$
- $z \in \mathbb{R}^{N_2 \times N_0 \times N_1}$，步长为 $(\text{stride}_{z,0},\; \text{stride}_{z,1},\; \text{stride}_{z,2}) = (N_0 \cdot N_1,\; N_1,\; 1)$

令单个 Program 负责的三维逻辑坐标向量分别为：
- 批坐标：`off_2 = pid_2 * B2 + tl.arange(0, B2)`，形状 `(B2,)`
- 行坐标：`off_0 = pid_0 * B0 + tl.arange(0, B0)`，形状 `(B0,)`
- 列坐标：`off_1 = pid_1 * B1 + tl.arange(0, B1)`，形状 `(B1,)`
- 第 $t$ 轮滑窗的收缩维坐标：`off_k = k + tl.arange(0, B_MID)`，形状 `(B_MID,)`

通过三维广播即可构造出精确的扁平字节偏移（以元素个数计）：

$$\text{idx}_x(i, j, l) = i \cdot (N_0 \cdot \text{MID}) + j \cdot \text{MID} + l \quad \in \mathbb{Z}^{B_2 \times B_0 \times B_{\text{MID}}}$$

$$\text{idx}_y(i, l, k) = i \cdot (\text{MID} \cdot N_1) + l \cdot N_1 + k \quad \in \mathbb{Z}^{B_2 \times B_{\text{MID}} \times B_1}$$

$$\text{idx}_z(i, j, k) = i \cdot (N_0 \cdot N_1) + j \cdot N_1 + k \quad \in \mathbb{Z}^{B_2 \times B_0 \times B_1}$$

沿收缩维 $\text{MID}$ 按步长 $B_{\text{MID}}$ 切分求和（原题提示的分块恒等式）：

$$Z[i, j, k] = \sum_{b=0}^{\lceil \text{MID} / B_{\text{MID}} \rceil - 1} \left( \sum_{l = b \cdot B_{\text{MID}}}^{\min((b+1)B_{\text{MID}},\, \text{MID}) - 1} X[i, j, l] \cdot Y[i, l, k] \right) = \sum_{b} \operatorname{dot}\!\left(X^{(b)},\; Y^{(b)}\right)$$

其中每次加载越界位置（$l \ge \text{MID}$、$j \ge N_0$ 或 $k \ge N_1$）必须通过 `other=0.0` 填零，从而保证越界项对内积求和的贡献恒为 $0.0 \times 0.0 = 0.0$。

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">硬件机制 · 为什么 real GPU 上 <code>tl.dot</code> 要求 Tile 维度 $\ge 16$？</div>

在 NVIDIA Ampere / Hopper 等现代 GPU 上，Triton 会把 `tl.dot(a, b)` 降级编译（Lowering）为 Tensor Core 矩阵乘加指令（如 `mma.sync.aligned.m16n8k16` 或 Hopper 的 `wgmma.mma_async.m64nNk16`）。这些硬件指令以整个 Warp（32 个线程）或 Warp Group（128 个线程）为单位协同执行固定粒度的矩阵块计算：
1. **最小维度门槛**：Triton 编译器要求 `tl.dot` 的输入矩阵最后两维满足 $M \ge 16,\; N \ge 16,\; K \ge 16$（且均为 2 的幂），否则在真实 GPU 编译阶段会直接抛出 `AssertionError: Input shapes must be >= 16`。这正是本题测试配置刻意设置 `B0=16, B1=16, B_MID=16`（而非 8）的根本原因。
2. **累加器驻留寄存器**：`acc = tl.zeros((B2, B0, B1), dtype=tl.float32)` 分配在 SM 的片上寄存器文件（Register File）中。整个 `for k` 循环内只做片上累加，直到全部 $K$ 维子块扫完后才执行**唯一一次** HBM `tl.store`，将写带宽降至理论下限。
3. **自动 Shared Memory 流水线**：相比 CUDA Puzzle 14 手写两块 Shared Memory 与两次 `syncthreads()`，Triton 编译器在 `TritonGPU` Pass 中会自动插入共享内存缓冲（`#triton_gpu.shared`）、多阶段软件流水（`num_stages` 控制预取深度）以及同步屏障，让你用 20 行 Python 达到接近 cuBLAS 的访存复用率。

</div>

### 4. 分步引导与参考题解

{% details 思路提示（先思考再展开） %}
1. **先画清维度顺序，别把 `N0` 当成 batch**：查看 `dot_spec` 和题面描述——`N2` 才是 batch（轴 0，由 `pid_2` 与 `B2` 控制），`N0` 是行（轴 1，由 `pid_0` 与 `B0` 控制），`N1` 是列（轴 2，由 `pid_1` 与 `B1` 控制）。
2. **三维坐标广播**：利用 `[:, None, None]`、`[None, :, None]` 和 `[None, None, :]` 分别把 `off_2`、`off_0`、`off_k`（或 `off_1`）扩成三维索引网格。
3. **K 维循环与零填充掩码**：在循环前初始化 `acc = tl.zeros((B2, B0, B1), dtype=tl.float32)`。循环 `for k in range(0, MID, B_MID):` 内，加载 `x` 和 `y` 时务必传入 `other=0.0`，防止 `MID` 不能被 `B_MID` 整除时读入垃圾值污染点积。
4. **块级点积与写回**：每轮执行 `acc += tl.dot(x, y)`；循环结束后构造 `z_idx` 与 `z_mask` 并 `tl.store(z_ptr + z_idx, acc, mask=z_mask)`。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

```python
@triton.jit
def dot_kernel(
    x_ptr, y_ptr, z_ptr,
    N0, N1, N2, MID,
    B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr, B_MID: tl.constexpr,
):
    pid_0 = tl.program_id(0)  # 行块编号 -> 对应 N0 (rows of x / z)
    pid_1 = tl.program_id(1)  # 列块编号 -> 对应 N1 (cols of y / z)
    pid_2 = tl.program_id(2)  # 批块编号 -> 对应 N2 (batch axis)

    # 1. 计算当前 Program 负责的三维全局索引向量
    off_0 = pid_0 * B0 + tl.arange(0, B0)  # shape: (B0,)
    off_1 = pid_1 * B1 + tl.arange(0, B1)  # shape: (B1,)
    off_2 = pid_2 * B2 + tl.arange(0, B2)  # shape: (B2,)

    # 2. 在片上寄存器中初始化 FP32 累加器，shape: (B2, B0, B1)
    acc = tl.zeros((B2, B0, B1), dtype=tl.float32)

    # 3. 沿收缩维度 MID 按步长 B_MID 滑窗累加
    for k in range(0, MID, B_MID):
        off_k = k + tl.arange(0, B_MID)    # shape: (B_MID,)

        # 加载 x 子块: 逻辑形状 (B2, B0, B_MID)，步长 (N0 * MID, MID, 1)
        x_idx = (
            off_2[:, None, None] * (N0 * MID)
            + off_0[None, :, None] * MID
            + off_k[None, None, :]
        )
        x_mask = (
            (off_2[:, None, None] < N2)
            & (off_0[None, :, None] < N0)
            & (off_k[None, None, :] < MID)
        )
        x = tl.load(x_ptr + x_idx, mask=x_mask, other=0.0)

        # 加载 y 子块: 逻辑形状 (B2, B_MID, B1)，步长 (MID * N1, N1, 1)
        y_idx = (
            off_2[:, None, None] * (MID * N1)
            + off_k[None, :, None] * N1
            + off_1[None, None, :]
        )
        y_mask = (
            (off_2[:, None, None] < N2)
            & (off_k[None, :, None] < MID)
            & (off_1[None, None, :] < N1)
        )
        y = tl.load(y_ptr + y_idx, mask=y_mask, other=0.0)

        # 批处理块矩阵乘加: (B2, B0, B_MID) @ (B2, B_MID, B1) -> (B2, B0, B1)
        acc += tl.dot(x, y)

    # 4. 循环结束后，将最终累加结果一次性写回 HBM: shape (B2, B0, B1)
    z_idx = (
        off_2[:, None, None] * (N0 * N1)
        + off_0[None, :, None] * N1
        + off_1[None, None, :]
    )
    z_mask = (
        (off_2[:, None, None] < N2)
        & (off_0[None, :, None] < N0)
        & (off_1[None, None, :] < N1)
    )
    tl.store(z_ptr + z_idx, acc, mask=z_mask)
```

**逐行剖析与工程变体说明：**
- **为什么用 3D 形式？** 原题签名显式传入了 `B2: tl.constexpr`，且 `tl.dot` 在 Triton 2.1+/3.x 与 `triton-viz` 解释器中原生支持三维批处理矩阵乘 `(B, M, K) @ (B, K, N) -> (B, M, N)`。该写法不仅通过 `B2 = 1` 的默认测试，也对任意 2 的幂 `B2 = 2, 4` 保持 100% 正确。
- **生产级 `B2 == 1` 二维切片变体**：在工业级批处理 GEMM 内核中，通常直接把每个 batch 映射到一个独立的 `pid_2`（即固定 `B2 = 1`），通过标量基址偏移 `x_base = x_ptr + pid_2 * (N0 * MID)` 退化为纯二维 `(B0, B_MID) @ (B_MID, B1)` 的 `tl.dot`。这样做能避免三维张量在部分旧版 Triton 后端或特定 `wgmma` 路径上无法触发最优 Tensor Core 布局的问题。
- **累加精度细节**：`acc += tl.dot(x, y)` 在 Triton 3.x 中也可写作 `acc = tl.dot(x, y, acc=acc)`，两者在硬件上都会直接融合成单条累加型 MMA 指令，避免多余的寄存器加法指令。

{% enddetails %}

### 5. 常见踩坑点与硬件性能洞察

1. **踩坑点一：混淆 `N0` 与 `N2` 的步长权重**
   - 在 `x` 的形状 `(N2, N0, MID)` 中，`N2` 是最外层批维度（步长 `N0 * MID`），`N0` 是行维度（步长 `MID`）。若误按 `(N0, N2, MID)` 计算步长，测试会立即出现结果错乱甚至越界访问（`Invalid Access`）。
2. **踩坑点二：循环内 `tl.load` 遗漏 `other=0.0`**
   - 当 `MID` 不是 `B_MID` 的整数倍时（例如 `MID = 40, B_MID = 16`），最后一轮滑窗中 `off_k >= 40` 的位置若不填 `0.0`，Triton 解释器或未初始化寄存器中的脏数据（甚至 `NaN`）会被送入 `tl.dot` 污染整行结果。
3. **踩坑点三：Ampere+ GPU 上 FP32 `tl.dot` 的 TF32 精度陷阱**
   - 在真实 NVIDIA A100/H100 GPU 上，对 `tl.float32` 输入调用 `tl.dot(x, y)` 时，Triton 默认开启 **TF32**（TensorFloat-32，10 位尾数而非 IEEE FP32 的 23 位尾数）以换取 8× 吞吐。当 $K$ 较大且测试阈值较严（如 `atol=1e-5`）时，需显式传入 `input_precision="ieee"`（旧版为 `allow_tf32=False`）。
4. **硬件性能洞察：从朴素 2D Grid 到 L2 Cache Swizzling**
   - 上述代码按线性顺序映射 `(pid_0, pid_1)`。当矩阵很大时（如 $4096 \times 4096$），相邻 SM 会同时请求同一行带的 `x` 却分散请求大量不同列的 `y`，导致 L2 Cache 抖动。在官方 Triton MatMul 教程中，通常会对 `(pid_0, pid_1)` 引入 **Group Ordering（L2 Swizzling）**：把每 `GROUP_SIZE_M = 8` 行输出块聚合成一个二维超块优先调度，可使 L2 命中率显著提升、真实算力从 ~60% 跃升至 85%+ 峰值。

---

## Puzzle 12：Quantized Matrix Mult（W4A16 位解包与分组反量化矩阵乘）

Puzzle 12 是整套 26 道题中最贴近当今大语言模型（LLM）生产部署的算子：**W4A16/W4A32 分组非对称量化矩阵乘**（与 GPTQ / AWQ / bitsandbytes 的核心计算范式完全同源）。

### 1. 原题规格与压缩张量布局

在本题中，原始权重矩阵 $W \in \mathbb{R}^{N_0 \times \text{MID}}$ 不再以 32 位浮点存储，而是按**分组非对称 4-bit 量化（Group-wise Asymmetric INT4 Quantization）**压缩为三个张量：
- `weight`：每个权重占 4 bit（无符号整数 $0 \sim 15$），每 `FPINT = 32 // 4 = 8` 个连续权重沿列方向（`MID` 维）紧密打包进 **1 个 `int32`**。
- `scale`：每连续 `GROUP = 8` 个权重共享 **1 个 `float32` 缩放因子** $sc_{j, \lfloor l / g \rfloor}$。
- `offset`（题面公式与图中亦称为 `shift`）：每连续 `GROUP = 8` 个权重共享 **1 个 4-bit 零点偏移** $sh_{j, \lfloor l / g \rfloor}$；更极致的是，每 `FPINT = 8` 个分组的 4-bit 零点本身也再次位打包进 **1 个 `int32`**！
- `activation`：激活矩阵 $Y \in \mathbb{R}^{\text{MID} \times N_1}$ 保持标准浮点精度。

数学定义如下（注意原题题面公式中含无批维度的符号笔误 $i=1\dots N_2$，实际计算为 2D 矩阵乘）：

$$z_{j, k} = \sum_{l=0}^{\text{MID}-1} sc_{j,\, \lfloor l / g \rfloor} \cdot \left(w_{j, l} - sh_{j,\, \lfloor l / g \rfloor}\right) \cdot y_{l, k} \quad \text{for } j \in [0, N_0),\; k \in [0, N_1)$$

原题给出的 PyTorch 参考规格（`quant_dot_spec`）、内核签名与测试启动配置如下：

```python
FPINT = 32 // 4  # 8: 每个 int32 打包 8 个 4-bit 无符号整数
GROUP = 8        # 8: 每 8 个连续权重共享 1 个 scale 和 1 个 4-bit offset

def quant_dot_spec(
    scale: Float32[Tensor, "32 8"],
    offset: Int32[Tensor, "32"],
    weight: Int32[Tensor, "32 8"],
    activation: Float32[Tensor, "64 32"],
) -> Float32[Tensor, "32 32"]:
    offset = offset.view(32, 1)
    def extract(x):
        over = torch.arange(8) * 4
        mask = 2**4 - 1
        return (x[..., None] >> over) & mask
    scale = scale[..., None].expand(-1, 8, GROUP).contiguous().view(-1, 64)
    offset = extract(offset)[..., None].expand(-1, 1, 8, GROUP).contiguous().view(-1, 64)
    return (scale * (extract(weight).view(-1, 64) - offset)) @ activation

@triton.jit
def quant_dot_kernel(
    scale_ptr, offset_ptr, weight_ptr, activation_ptr, z_ptr,
    N0, N1, MID,
    B0: tl.constexpr, B1: tl.constexpr, B_MID: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    # TODO: add implementation

test(
    quant_dot_kernel,
    quant_dot_spec,
    B={"B0": 16, "B1": 16, "B_MID": 64},
    nelem={"N0": 32, "N1": 32, "MID": 64},
)
```

先把全部 5 个张量在通用规模 `(N0, N1, MID)` 与默认测试 `(32, 32, 64)` 下的物理形状与行步长彻底对齐：

| 张量名称 | 数据类型 | 通用物理形状 | 测试形状 | 行步长（Row Stride） | 语义说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `weight` | `int32` | `(N0, MID // 8)` | `(32, 8)` | `MID // 8` (`8`) | 每个 `int32` 存 8 个连续 4-bit 量化权重 |
| `scale` | `float32` | `(N0, MID // 8)` | `(32, 8)` | `MID // 8` (`8`) | 每 `GROUP=8` 个权重共享 1 个 FP32 缩放因子 |
| `offset` | `int32` | `(N0, MID // 64)` | `(32,)` → `(32, 1)` | `MID // 64` (`1`) | 每 8 个分组的 4-bit 零点打包成 1 个 `int32`（覆盖 64 列） |
| `activation` | `float32` | `(MID, N1)` | `(64, 32)` | `N1` (`32`) | 标准浮点激活输入 |
| `z` | `float32` | `(N0, N1)` | `(32, 32)` | `N1` (`32`) | 浮点矩阵乘输出 |

注意一个极为精巧的结构对齐：在本题中 `FPINT = 8` 且 `GROUP = 8`，且 `test()` 传入了 `B_MID = 64 = GROUP * FPINT`。这意味着：
- **1 个 `weight` 中的 `int32`** 恰好包含 **1 个完整量化分组**（8 个权重）；
- **1 个 `offset` 中的 `int32`** 恰好包含 **8 个量化分组的零点**，对应 **64 列原始权重**（即正好一个 `B_MID = 64` 的滑窗宽度！）。

### 2. 原版可视化图解与交互式位解包实验台

![Triton Puzzle 12：true weight 由位打包的 4-bit weight、分组位打包的 4-bit shift（offset）以及分组 32-bit scale 联合反量化还原的对应关系](/assets/images/triton/triton_puzzle_12_quantized_matrix_mult_c47_0.png)

结合原版图解从上至下追踪红线依赖关系：
1. **第 1 行 `true weight`（蓝色）**：逻辑上的浮点权重矩阵的某一行（长度 `MID = 64`）。注意它**永远不会完整地存在于 HBM 中**，而是按块在片上寄存器中实时重构并立即喂给 `tl.dot`。
2. **第 2 行 `weight`**：每个圆角框是 1 个 32-bit `int32`，内部划分为 8 个 4-bit 槽位（nibble）。第 1 个和第 2 个 `true weight` 分别连向第 1 个 `int32` 的第 0 号（最低 4 位）与第 1 号（第 4–7 位）槽位。
3. **第 3 行 `shift`（代码中的 `offset`）**：同样是 1 个划分为 8 个 4-bit 槽位的 `int32`。注意图中前 2 个 `true weight` **同时连向 `shift` 的同一个 4-bit 槽位**（因为它们同属第 0 组 `GROUP = 8`），而后续跨越分组的 `true weight` 则连向下一个 4-bit 槽位。
4. **第 4 行 `scale`**：每个圆角框是 1 个 32-bit `float32`。同一分组内的所有 `true weight` 共享同一个 `scale`，跨分组后切换至下一个 `scale`。

在下面的交互实验台中，拖动槽位索引 $k \in [0, 7]$、分组缩放因子 `scale` 与零点 `offset`，直观验证 32 位整型中 4-bit 位段提取 `(qw >> (4*k)) & 0xF` 与线性反量化 $w = s \cdot (q - z)$ 的逐位变换过程：

<div class="interactive-widget" data-widget="pz-int4-unpack"></div>

### 3. 位打包解包与分组反量化数学推导

<div markdown="1" class="formula-card">
<div class="box-label">核心推导 · 任意元素坐标 $(j, l)$ 的位解包与反量化公式</div>

给定逻辑权重坐标 $(j, l)$，其中 $j \in [0, N_0)$、$l \in [0, \text{MID})$：

**第一步：解包 4-bit 量化权重 $q_w(j, l)$**

由于每个 `int32` 打包 $\text{FPINT} = 8$ 个 4-bit 权重（小端位序：第 $r$ 个槽位占据第 $[4r,\, 4r+3]$ 比特位）：

$$p_w = \left\lfloor \frac{l}{8} \right\rfloor, \qquad r_w = l \bmod 8, \qquad \text{shift}_w = 4 \cdot r_w \in \{0, 4, 8, 12, 16, 20, 24, 28\}$$

$$q_w(j, l) = \left(\text{weight}[j,\, p_w] \gg \text{shift}_w\right) \mathbin{\&} \texttt{0xF} \;\in\; \{0, 1, \dots, 15\}$$

**关键正确性验证（负数 `int32` 的算术右移）：**
在测试函数 `test()` 中，`weight` 和 `offset` 通过 `torch.randint(-100000, 100000, v)` 生成，包含**负的带符号 32 位整数**（最高位 bit 31 为 1）。在二进制补码表示下，带符号右移 `>>` 会执行算术右移（高位补 1），将原始的第 $[\text{shift}_w,\, \text{shift}_w+3]$ 比特精准平移到最低 4 位（bit `0..3`）。随后按位与 `& 0xF`（即 `& 0b0000...00001111`）会将高 28 位（bit `4..31`）全部清零，因此**无论原始 `int32` 是正是负，`(x >> shift) & 0xF` 都能无损提取出对应的 4-bit 无符号整数**！

**第二步：解包分组 4-bit 零点 $q_o(j, g)$ 与加载分组缩放因子 $s(j, g)$**

首先定位权重列 $l$ 所属的量化分组编号：

$$g = \left\lfloor \frac{l}{\text{GROUP}} \right\rfloor = \left\lfloor \frac{l}{8} \right\rfloor$$

- 缩放因子直接查表：$s(j, g) = \text{scale}[j,\, g]$。
- 零点由于每 8 个分组再打包进 1 个 `int32`，需要二级坐标映射：

$$p_o = \left\lfloor \frac{g}{8} \right\rfloor = \left\lfloor \frac{l}{64} \right\rfloor, \qquad r_o = g \bmod 8, \qquad \text{shift}_o = 4 \cdot r_o$$

$$q_o(j, g) = \left(\text{offset}[j,\, p_o] \gg \text{shift}_o\right) \mathbin{\&} \texttt{0xF} \;\in\; \{0, 1, \dots, 15\}$$

**第三步：片上寄存器反量化与融合点积**

在 SM 寄存器内实时计算浮点权重块 $W_{\text{dequant}}$（形状 `B0 × B_MID`），紧接着直接输入 `tl.dot` 与激活子块相乘累加：

$$W_{\text{dequant}}[j, l] = s(j, g) \cdot \operatorname{float32}\!\left(q_w(j, l) - q_o(j, g)\right)$$

$$\text{acc} \;\mathrel{+}=\; \operatorname{tl.dot}\!\left(W_{\text{dequant}},\; A[k : k + B_{\text{MID}},\, :]\right)$$

整个过程中，$W_{\text{dequant}}$ 从未写回 HBM，实现了真正的 **Fused Dequantization + GEMM**。

</div>

<div markdown="1" class="intuition-box">
<div class="box-label">访存结构设计 · 零冗余合并加载（Coalesced + Reshape）vs 逐元素查表（Gather）</div>

在编写 `quant_dot_kernel` 时，有两种等价的张量构造方式，但在 GPU 访存效率上有本质区别：

1. **硬件最优方案（压缩态合并加载 + 片上广播 `tl.reshape`）**：
   直接在 HBM 中按压缩尺寸加载 `weight` 块 `(B0, B_MID // 8)`、`scale` 块 `(B0, B_MID // 8)` 和 `offset` 块 `(B0, B_MID // 64)`。每个物理字节**仅加载一次**（100% 合并访存，零地址重复），再在寄存器里用 `shifts = tl.arange(0, 8) * 4` 扩维解包为 `(B0, B_MID // 8, 8)`，利用 `scale[:, :, None]` 与 `o_unpacked[:, :, None]` 广播完成反量化，最后用零开销的 `tl.reshape(..., (B0, B_MID))` 展平送入 `tl.dot`。
   - 相比直接按 `(B0, B_MID)` 加载，此方案减少 **8× `weight` 加载指令、8× `scale` 加载指令、64× `offset` 加载指令**！
   - 前提：`B_MID` 需为 `GROUP * FPINT = 64` 的 2 的幂倍数（本题恰好给定 `B_MID = 64`）。
2. **通用索引方案（逐元素坐标 `off_k // 8` 查表）**：
   直接构造 `off_k = k + tl.arange(0, B_MID)`，用 `off_k // 8` 与 `off_k // 64` 构造形状均为 `(B0, B_MID)` 的指针网格去加载。优点是支持任意 `B_MID`（如 `B_MID = 16` 或 `32`），缺点是同一个 `int32` 地址会被重复发出 8 次或 64 次 Load 请求（尽管会命中 L1 Cache，但会浪费 LSU 访存指令吞吐，且在 `triton-viz` 中会记录大量重复访问）。

我们在下方以**硬件最优的压缩态合并加载方案**作为主参考题解，同时附上通用 `off_k` 查表变体以便对比。

</div>

### 4. 分步引导与参考题解

{% details 思路提示（先思考再展开） %}
1. **外层网格与循环结构**：`pid_0` 切片行 `N0`（步长 `B0`），`pid_1` 切片列 `N1`（步长 `B1`）；累加器 `acc = tl.zeros((B0, B1), dtype=tl.float32)`；外层按 `for k in range(0, MID, B_MID):` 遍历收缩维。
2. **用 `shifts = tl.arange(0, 8) * 4` 一次性向量化移位**：对形状为 `(B0, B_MID // 8)` 的 `w_packed`，做 `(w_packed[:, :, None] >> shifts[None, None, :]) & 0xF` 即可直接得到形状 `(B0, B_MID // 8, 8)` 的解包权重！注意中间维度恰好是分组数，最后一维恰好是组内 8 个元素。
3. **对 `offset` 做同样的解包并 `tl.reshape`**：加载形状 `(B0, B_MID // 64)` 的 `o_packed`（当 `B_MID = 64` 时为 `(16, 1)`），移位掩码后得到 `(B0, B_MID // 64, 8)`，用 `tl.reshape(o_unpacked, (B0, B_MID // 8))` 变为每个分组 1 个零点！
4. **先广播反量化，再展平为 2D**：此时 `scale`、`o_unpacked` 形状都是 `(B0, B_MID // 8)`，`w_unpacked` 形状是 `(B0, B_MID // 8, 8)`。先在三维下做 `scale[:, :, None] * (w_unpacked - o_unpacked[:, :, None]).to(tl.float32)`，再用 `tl.reshape(..., (B0, B_MID))` 展平后送入 `tl.dot(w_dequant, a)`！
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}

**主参考题解（硬件最优：压缩态零冗余合并加载 + `tl.reshape` 融合反量化）：**

```python
@triton.jit
def quant_dot_kernel(
    scale_ptr, offset_ptr, weight_ptr, activation_ptr, z_ptr,
    N0, N1, MID,
    B0: tl.constexpr, B1: tl.constexpr, B_MID: tl.constexpr,
):
    pid_0 = tl.program_id(0)  # 行块编号 -> 对应 N0 (rows of weight / z)
    pid_1 = tl.program_id(1)  # 列块编号 -> 对应 N1 (cols of activation / z)

    # 1. 编译期量化超参数常量（与 spec 保持一致）
    FPINT: tl.constexpr = 8               # 每个 int32 打包 8 个 4-bit 数值
    GROUP: tl.constexpr = 8               # 每 8 个权重共享 1 个 scale 和 1 个 offset
    B_G: tl.constexpr = B_MID // GROUP    # 本轮滑窗包含的分组数 (64 // 8 = 8)
    B_O: tl.constexpr = B_G // FPINT      # 本轮滑窗包含的打包 offset 个数 (8 // 8 = 1)

    off_0 = pid_0 * B0 + tl.arange(0, B0) # shape: (B0,)
    off_1 = pid_1 * B1 + tl.arange(0, B1) # shape: (B1,)
    shifts = tl.arange(0, FPINT) * 4      # [0, 4, 8, 12, 16, 20, 24, 28], shape: (8,)

    # 2. 片上 FP32 累加器，shape: (B0, B1)
    acc = tl.zeros((B0, B1), dtype=tl.float32)

    # 各压缩张量沿行方向的步长（严格支持任意 64 倍数的 MID）
    stride_g = MID // GROUP               # scale 与 weight 的行步长 (64 // 8 = 8)
    stride_o = stride_g // FPINT          # offset 的行步长 (8 // 8 = 1)

    # 3. 沿收缩维度 MID 按步长 B_MID 滑窗执行「加载 -> 位解包 -> 反量化 -> 点积」
    for k in range(0, MID, B_MID):
        # (a) 合并加载压缩态 scale 与 weight，形状均为 (B0, B_G) = (16, 8)
        off_g = k // GROUP + tl.arange(0, B_G)
        g_idx = off_0[:, None] * stride_g + off_g[None, :]
        g_mask = (off_0[:, None] < N0) & (off_g[None, :] < stride_g)

        scale = tl.load(scale_ptr + g_idx, mask=g_mask, other=0.0)    # fp32, (B0, B_G)
        w_packed = tl.load(weight_ptr + g_idx, mask=g_mask, other=0)  # int32, (B0, B_G)

        # (b) 合并加载压缩态 offset，形状为 (B0, B_O) = (16, 1)
        off_o = k // (GROUP * FPINT) + tl.arange(0, B_O)
        o_idx = off_0[:, None] * stride_o + off_o[None, :]
        o_mask = (off_0[:, None] < N0) & (off_o[None, :] < stride_o)
        o_packed = tl.load(offset_ptr + o_idx, mask=o_mask, other=0)  # int32, (B0, B_O)

        # (c) 向量化位解包：右移 + 掩码 0xF 提取无符号 4-bit 整数 (0..15)
        # w_unpacked: (B0, B_G, 8) -> 每组 8 个权重，恰好对齐 GROUP=8
        w_unpacked = (w_packed[:, :, None] >> shifts[None, None, :]) & 0xF
        # o_unpacked: (B0, B_O, 8) -> reshape 为 (B0, B_G)，每组 1 个零点
        o_unpacked = (o_packed[:, :, None] >> shifts[None, None, :]) & 0xF
        o_unpacked = tl.reshape(o_unpacked, (B0, B_G))

        # (d) 寄存器内分组反量化并展平为 2D 权重子块 (B0, B_MID)
        w_dequant = scale[:, :, None] * (w_unpacked - o_unpacked[:, :, None]).to(tl.float32)
        w_dequant = tl.reshape(w_dequant, (B0, B_MID))

        # (e) 加载浮点激活子块 activation，形状 (B_MID, B1) = (64, 16)
        off_k = k + tl.arange(0, B_MID)
        a_idx = off_k[:, None] * N1 + off_1[None, :]
        a_mask = (off_k[:, None] < MID) & (off_1[None, :] < N1)
        act = tl.load(activation_ptr + a_idx, mask=a_mask, other=0.0)

        # (f) 融合块矩阵乘加: (B0, B_MID) @ (B_MID, B1) -> (B0, B1)
        acc += tl.dot(w_dequant, act)

    # 4. 一次性写回结果 z，形状 (B0, B1)
    z_idx = off_0[:, None] * N1 + off_1[None, :]
    z_mask = (off_0[:, None] < N0) & (off_1[None, :] < N1)
    tl.store(z_ptr + z_idx, acc, mask=z_mask)
```

**张量形状逐行追踪（以默认测试 `N0=32, N1=32, MID=64, B0=16, B1=16, B_MID=64` 为例）：**
- `scale`, `w_packed`：`(16, 8)` —— 每个块仅需读取 128 个 `float32` 和 128 个 `int32`。
- `o_packed`：`(16, 1)` —— `tl.arange(0, 1)` 合法（$1 = 2^0$ 是 2 的幂），每个块仅需读取 16 个 `int32`。
- `w_unpacked`：`(16, 8, 8)` —— 第 1 维是 8 个分组，第 2 维是每组内的 8 个 4-bit 权重。
- `o_unpacked`：解包后 `(16, 1, 8)` $\xrightarrow{\texttt{tl.reshape}}$ `(16, 8)`，扩展最后一维 `[:, :, None]` 得 `(16, 8, 1)`，与 `scale[:, :, None]`（`(16, 8, 1)`）共同沿组内 8 个权重广播。
- `w_dequant`：`(16, 8, 8)` $\xrightarrow{\texttt{tl.reshape}}$ `(16, 64)`，直接与 `act`（`(64, 16)`）送入 `tl.dot`，输出 `(16, 16)` 累加至 `acc`。

---

**补充变体（支持任意 `B_MID >= 16` 的直接坐标映射写法）：**

当需要支持小于 64 的 `B_MID`（例如 `B_MID = 16` 或 `32`）时，可以直接从 `off_k` 计算分组与移位偏移，无需 `tl.reshape`：

```python
        off_k = k + tl.arange(0, B_MID)          # (B_MID,)
        off_g = off_k // 8                       # 分组索引 & weight 打包列索引
        w_shift = (off_k % 8) * 4                # weight 内部 4-bit 移位
        off_o = off_g // 8                       # offset 打包列索引
        o_shift = (off_g % 8) * 4                # offset 内部 4-bit 移位

        k_mask = (off_0[:, None] < N0) & (off_k[None, :] < MID)
        s_idx = off_0[:, None] * (MID // 8) + off_g[None, :]
        o_idx = off_0[:, None] * (MID // 64) + off_o[None, :]

        scale = tl.load(scale_ptr + s_idx, mask=k_mask, other=0.0)
        w_packed = tl.load(weight_ptr + s_idx, mask=k_mask, other=0)
        o_packed = tl.load(offset_ptr + o_idx, mask=k_mask, other=0)

        q_w = (w_packed >> w_shift[None, :]) & 0xF
        q_o = (o_packed >> o_shift[None, :]) & 0xF
        w_dequant = scale * (q_w - q_o).to(tl.float32)
```

该写法更短且不受 `B_MID >= 64` 约束，但会在寄存器地址生成阶段发出重复地址的 Load，适合作为原型验证；在追求极限带宽的生产内核中应优先采用上方的合并加载 + `tl.reshape` 架构。

{% enddetails %}

### 5. Roofline 带宽压缩推导与工业级量化内核演进（AWQ / GPTQ / Marlin）

为什么大语言模型推理必须采用 Puzzle 12 这种**片上融合反量化（On-the-fly Dequantization）**，而不是先写一个独立内核把整个 INT4 权重解压成 FP16 存入 HBM，再调用 `cuBLAS` 做矩阵乘？答案完全由 GPU 的 **Roofline 模型**决定。

<div markdown="1" class="formula-card">
<div class="box-label">性能推导 · LLM Decode 阶段的算术强度与 ~4× 显存带宽压缩</div>

考虑自回归推理（Decode 阶段）的单个线性层 $Z = W \cdot A$，其中权重 $W \in \mathbb{R}^{M \times K}$，激活 $A \in \mathbb{R}^{K \times B}$（批量大小 $B$ 很小，典型如 $B = 1 \sim 8$）。

1. **计算量（FLOPs）**：

$$\text{FLOPs} = 2 M K B$$

2. **FP16 基线的 HBM 读写总量（Bytes）**：读取权重 $2MK$ 字节 + 读写激活 $2KB + 2MB$ 字节。当 $B \ll M, K$ 时，权重搬运占绝对主导：

$$\text{Bytes}_{\text{FP16}} \approx 2 M K \implies \text{Arithmetic Intensity}_{\text{FP16}} = \frac{2 M K B}{2 M K} = B \;\text{FLOPs/Byte}$$

以 NVIDIA H100 SXM5（FP16 Tensor Core 峰值 $\approx 989\;\text{TFLOPS}$，HBM3 带宽 $\approx 3.35\;\text{TB/s}$）为例，硬件脊点（Ridge Point）高达：

$$I_{\text{ridge}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\;\text{FLOPs/Byte}$$

只要 $B < 295$，Decode 阶段就处于严重的 **Memory-Bound（带宽受限）**区间：Tensor Core 有超过 95% 的周期在空转等待 HBM 把权重搬进片上！

3. **W4A16 融合反量化的有效位宽与带宽压缩比**：

对于每组 $g$ 个 4-bit 权重，附带 1 个 FP16 `scale`（16 bit）和 1 个 INT4 `offset`（4 bit），平均每个权重的有效存储位宽为：

$$b_{\text{eff}}(g) = 4 + \frac{16 + 4}{g}\;\text{bits}$$

- 当采用工业常见分组大小 $g = 128$ 时：$b_{\text{eff}}(128) = 4 + \frac{20}{128} = 4.15625\;\text{bits}$，相比 FP16（16 bits）实现：

$$\text{Bandwidth Compression} = \frac{16}{4.15625} \approx \mathbf{3.85\times}$$

- 若采用对称量化（无 zero-point）或 $g = 256$，有效位宽逼近 $4.06\;\text{bits}$，压缩比直逼理论极限 **$4\times$**！
- （注：在 Puzzle 12 的教学测试中 `scale` 为 FP32 且 $g = 8$，此时 $b_{\text{eff}} = 4 + \frac{32 + 4}{8} = 8.5\;\text{bits}$，相对 FP32 基线实现 $\frac{32}{8.5} \approx 3.76\times$ 的带宽压缩。）

由于在 Memory-Bound 区间端到端延迟 $T \approx \text{Bytes} / \text{BW}_{\text{HBM}}$，反量化增加的少量移位与减乘指令被完全隐藏在 HBM 访存延迟之下，从而直接将 Decode 吞吐（tokens/s）提升接近 **$3.5\times \sim 4\times$**！反之，如果先解压写回 HBM 再调 cuBLAS，反而要多出一次 FP16 权重的 HBM 写入和读取（总流量暴增至 $2.25\times$ FP16），性能不升反降。

</div>

#### 从 Puzzle 12 通往工业级 W4A16 内核（AWQ / GPTQ / Marlin）

Puzzle 12 已经具备了工业级 W4A16 量化矩阵乘的完整数学骨架，而从这份 Triton 教学实现演进到 vLLM / TensorRT-LLM 中跑满近 4× 加速的 **AWQ / GPTQ / Marlin** 内核，主要还要突破以下 4 项底层硬件优化：

| 优化维度 | Puzzle 12 教学版 | 工业级内核（AWQ / Marlin / Triton W4A16） |
| :--- | :--- | :--- |
| **分组大小与元数据精度** | `GROUP = 8`，`scale` 为 FP32，`activation` 为 FP32 | `GROUP = 128`，`scale` 与 `activation` 均为 FP16/BF16，将元数据带宽占比压低至 $< 4\%$ |
| **INT4 → FP16 快速转换** | `(w >> shift) & 0xF` 后转 FP32（占用多条 INT32 ALU 与 I2F 转换指令） | **Marlin / FasterTransformer 位魔法**：使用 `lop3.b32` 掩码拼接指数位 `0x6400` 直接构造 FP16 浮点表示，再用单条 `sub.rn.f16x2` 减去偏置，绕开高延迟的 `int → float` 转换流水线 |
| **离线权重重排（Offline Repacking）** | 权重按自然行序 `0..7` 依次打包 | **Marlin 布局**：加载模型时离线按 Tensor Core `mma.m16n8k16` 寄存器碎片布局重排 4-bit 槽位，使线程加载后**无需跨线程 Shuffle 即可原地解包喂给 Tensor Core** |
| **Split-K 并行与双缓冲** | 仅在 `(N0, N1)` 上切分 Grid；当 Decode $N_1 = B = 1$ 时 SM 占用率极低 | **Split-K GEMM**：将收缩维 `MID` 切分给多个 CTA 并行计算部分和，再通过轻量化规约合并，配合 `cp.async` 多级共享内存双缓冲把所有 SM 打满 |

### 6. 常见踩坑点与硬件性能洞察

1. **踩坑点一：忘记把 `(w_unpacked - o_unpacked)` 显式转为浮点类型**
   - `w_unpacked` 和 `o_unpacked` 都是 `int32` 类型，相减结果为 `int32`（取值范围 $[-15, 15]$）。虽然部分 Triton 版本在乘以 `float32` 的 `scale` 时会隐式类型提升，但显式调用 `.to(tl.float32)`（或在 W4A16 中 `.to(tl.float16)`）能避免不同版本间的类型检查差异，并在需要 FP16 `tl.dot` 时精确控制输入精度。
2. **踩坑点二：把 `offset` 的行步长硬编码为 `1`**
   - 在默认测试 `MID = 64` 时，`offset` 形状为 `(32,)` 等价于 `(32, 1)`，行步长恰好为 `1`。但如果把 `MID` 扩大到 `128` 或 `4096`，每行需要 `MID // 64` 个打包的 `int32` 零点。务必写成 `stride_o = (MID // GROUP) // FPINT` 并乘以 `off_0[:, None]`，才能泛化到任意大模型隐藏层维度。
3. **踩坑点三：在 K 维循环外提前把完整 `weight` 反量化**
   - 千万不要试图一次性加载并反量化整个 `(B0, MID)` 的权重再做切片——在真实 LLM 中 `MID = 4096` 或 `11008`，一次性展平会立刻导致 **Register Spilling（寄存器溢出到本地显存 Local Memory）**，吞吐暴跌一个数量级。必须把解包与反量化严格限制在 `for k in range(0, MID, B_MID)` 的单个滑窗内部。
4. **踩坑点四：忽略 `tl.arange(0, N)` 的 2 的幂编译期约束**
   - 在压缩态合并加载写法中，`B_O = B_MID // (GROUP * FPINT)` 必须满足 $\ge 1$ 且是 2 的幂（如 `B_MID = 64` 时 `B_O = 1 = 2^0`，`B_MID = 128` 时 `B_O = 2 = 2^1`）。如果把 `B_MID` 调小到 `32`，`B_O` 会变成 `0` 导致编译失败；此时应改用直接坐标映射变体或调整 `GROUP`。

---

## 思考与进阶练习

{% details 练习 1：为 Puzzle 11 引入 L2 Cache Swizzling（Group Ordering） %}

**题目**：在大型 2D/3D 矩阵乘中（例如 $N_0 = 4096,\; N_1 = 4096,\; B_0 = 128,\; B_1 = 128$），网格尺寸为 $32 \times 32 = 1024$ 个输出块。假设我们把二维网格展平为一维 `pid = tl.program_id(0)`，请给出将 `pid` 按 `GROUP_M = 8` 分组映射回 `(pid_m, pid_n)` 的精确公式，并计算单个 Group 内（8 行 × 32 列 → 改为每次先扫满 8 行 × 1 列再右移）的块级数据复用比提升。

**参考解析**：

设沿行方向总块数为 $G_M = \lceil N_0 / B_0 \rceil$，沿列方向总块数为 $G_N = \lceil N_1 / B_1 \rceil$。每个超组（Super-Group）包含 `num_pid_in_group = GROUP_M * G_N` 个 Program：

```python
pid = tl.program_id(0)
num_pid_m = tl.cdiv(N0, B0)
num_pid_n = tl.cdiv(N1, B1)
num_pid_in_group = GROUP_M * num_pid_n

group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_M
group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)  # 处理最后不足 GROUP_M 行的尾组

pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

**硬件收益分析**：当 GPU 同时并发调度 64 个 Program（比如 H100 上部分 SM 波次）时：
- **朴素行主序**（先扫完一整行 32 列，再换下一行）：64 个 Program 覆盖 2 行 × 32 列，需要同时从 HBM/L2 加载 `2 个 x 行带 + 32 个 y 列带 = 34` 份权重带宽；
- **Swizzling（`GROUP_M = 8`）**：64 个 Program 紧凑覆盖 8 行 × 8 列，仅需加载 `8 个 x 行带 + 8 个 y 列带 = 16` 份数据——在同样 64 个输出块的计算量下，**L2 Cache 缺失流量直接减少超过 50%**！

{% enddetails %}

{% details 练习 2：将 Puzzle 12 扩展到 LLaMA-7B 线性层（FP16 激活、`GROUP = 128`）的带宽与 `B_MID` 选型推导 %}

**题目**：考虑 LLaMA-7B 的 `up_proj` 线性层（$N_0 = 11008,\; \text{MID} = 4096$），采用 W4A16 量化（`FPINT = 8`、`GROUP = 128`、`scale` 为 FP16、`offset` 打包为 INT32 内的 8 个 4-bit 零点）。
1. 计算该层 `weight`、`scale`、`offset` 三个压缩张量的精确形状与总显存占用（MB），并与 FP16 原始权重对比带宽压缩比。
2. 若想沿用 Puzzle 12 主参考题解的“压缩态零冗余合并加载”写法，`B_MID` 最小需要取多少？若 `B_MID` 过大导致寄存器压力过高，该如何调整 `offset` 加载策略？

**参考解析**：

1. **压缩张量形状与显存占用**：
   - `weight`（`int32`）：形状 `(11008, 4096 // 8) = (11008, 512)`，大小 $= 11008 \times 512 \times 4 \approx 22.54\;\text{MB}$。
   - `scale`（`float16`）：形状 `(11008, 4096 // 128) = (11008, 32)`，大小 $= 11008 \times 32 \times 2 \approx 0.70\;\text{MB}$。
   - `offset`（`int32`）：每行有 $32$ 个分组，打包进 `32 // 8 = 4` 个 `int32`，形状 `(11008, 4)`，大小 $= 11008 \times 4 \times 4 \approx 0.18\;\text{MB}$。
   - **总计**：$22.54 + 0.70 + 0.18 = \mathbf{23.42\;\text{MB}}$；而原始 FP16 权重为 $11008 \times 4096 \times 2 = \mathbf{90.18\;\text{MB}}$，实测显存与 HBM 带宽压缩比为 $90.18 / 23.42 \approx \mathbf{3.85\times}$！
2. **`B_MID` 约束与工程解法**：
   - 1 个打包的 `offset` `int32` 覆盖 `GROUP * FPINT = 128 * 8 = 1024` 列！如果强行令 `B_MID = 1024`，单次滑窗反量化出的 `w_dequant` 形状将高达 `(B0, 1024)`，远超 SM 寄存器容量，必然引发严重的 Register Spilling。
   - **生产解法**：选择适中的滑窗宽度（如 `B_MID = 64` 或 `128`，满足 $B_{\text{MID}} \le \text{GROUP}$）。此时单轮滑窗内所有权重**同属 1 个量化分组** `g = k // 128`！因此无需加载整个 8-slot 的 `offset` 数组：只需加载单个标量列 `o_packed = tl.load(offset_ptr + off_0 * stride_o + (g // 8))`（形状 `(B0, 1)`），再按标量移位 `((o_packed >> ((g % 8) * 4)) & 0xF)` 取出当前分组唯一的零点即可——寄存器占用极低且同样零冗余访存！

{% enddetails %}

{% details 练习 3：将 Puzzle 12 改为对称 INT4 量化（无 `offset`）的位解包改写与硬件对比 %}

**题目**：在对称 4-bit 量化（Symmetric INT4）中，权重直接映射为 4-bit 有符号整数（范围 $[-8, 7]$，或等价于固定零点 $z = 8$ 的偏置无符号编码 $w = s \cdot (q - 8)$），从而完全省去 `offset` 张量。请对比以下两种解码方案在 Triton 中的实现与硬件指令开销：
- 方案 A：以偏置无符号数（Unsigned + 固定偏置 8）存储，`w = scale * ((q - 8).to(tl.float32))`。
- 方案 B：以 4-bit 二进制补码（Two's Complement，最高位 bit 3 为符号位）存储，如何仅用两次移位完成符号扩展（Sign Extension）？

**参考解析**：

- **方案 A（固定零点 8 的偏置编码）**：
  解包代码完全复用 `(w_packed >> shifts) & 0xF`，只需把 `o_unpacked` 替换为编译期常量 `8`：
  ```python
  q_w = (w_packed[:, :, None] >> shifts[None, None, :]) & 0xF
  w_dequant = scale[:, :, None] * (q_w - 8).to(tl.float32)
  ```
  不仅彻底省去了 `offset` 的 HBM 读取、指针计算与解包移位，而且 `8` 是编译期立即数（Immediate Operand），可零额外寄存器开销地直接编码进整数减法指令 `IADD3`。
- **方案 B（4-bit 二进制补码的算术移位符号扩展）**：
  若 4-bit 槽位直接以补码存储（例如 `0b1111 = -1`、`0b1000 = -8`、`0b0111 = +7`），要把第 $r$ 个槽位（位于 bit $[4r,\, 4r+3]$）符号扩展成 32-bit 带符号整数，只需**先左移把该槽位的符号位顶到 bit 31，再算术右移 28 位**：
  ```python
  left_shifts = 28 - tl.arange(0, 8) * 4            # [28, 24, 20, 16, 12, 8, 4, 0]
  q_signed = (w_packed[:, :, None] << left_shifts[None, None, :]) >> 28
  w_dequant = scale[:, :, None] * q_signed.to(tl.float32)
  ```
  **硬件对比**：方案 B 用 `<< left_shifts` + `>> 28` 两条移位指令替代了方案 A 的 `>> shifts` + `& 0xF` + `- 8` 三条指令，少了一条整数指令且省去掩码常量；但要注意在 Triton/LLVM 中需确认张量类型为带符号 `tl.int32`（而非 `tl.uint32`），才能保证 `>> 28` 严格编译为算术右移（`SHR.S32`）而非逻辑右移（`SHR.U32`）。

{% enddetails %}
