---
title: Triton Puzzles 1–4：Constant Add、Block 与 2D 外积加
---

从本节起，我们正式从 **CUDA 线程级编程（GPU Puzzles 1–14）** 切换到 **Triton 块级编程（Triton Puzzles 1–12）**。如果说 CUDA 要求开发者手动调度每一个标量线程（`threadIdx`）、手动申请共享内存（`cuda.shared.array`）并精确安放屏障（`cuda.syncthreads()`），那么 Triton 则把编程抽象提升到了 **Program Block（对应硬件上的一个 CTA / Thread Block）** 层级：开发者只需在块内用类 NumPy 的向量化语法描述「一块连续指针的加载、计算与写回」，而块内的线程划分、寄存器分配、共享内存布局与合并访存（Memory Coalescing）均交由 Triton 编译器自动完成。

## 从 CUDA 到 Triton：块级编程模型与测试框架约定

在进入第一道题之前，先厘清 Triton 与 CUDA 在执行模型上的核心差异，以及 Sasha Rush 原版 `Triton-Puzzles` 测试框架 `test()` 的统一约定。

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>CUDA 线程级 SPMD（GPU Puzzles）</h4>

- 每个 Kernel 实例对应**单个标量线程**，通过 `blockIdx * blockDim + threadIdx` 计算单个元素坐标。
- 边界保护依赖标量分支 `if i < N:`。
- 片上数据复用必须手动声明 `cuda.shared.array` 并插入 `cuda.syncthreads()`。
</div>
<div markdown="1" class="compare-card">
<h4>Triton 块级 SPMD（Triton Puzzles）</h4>

- 每个 Kernel 实例（Program）对应**整个 Block（Tile）**，通过 `tl.program_id(axis)` 定位块坐标，再用 `tl.arange(0, B)` 生成块内偏移向量。
- 边界保护依赖向量化的布尔掩码 `mask = off < N`，作为参数传入 `tl.load` / `tl.store`。
- 编译器将 `tl.arange` 张量操作自动映射到 Warp 级 SIMT 指令与 SRAM 缓冲，无需手动同步。
</div>
</div>

### 原版测试框架 `test()` 的 Grid 与轴向约定

在 `Triton-Puzzles` 源码中，所有 12 道题都通过同一个 `test(puzzle, puzzle_spec, nelem={}, B={"B0": 32})` 驱动函数执行验证：

```python
# 默认块大小：B0=32；只要 nelem 中出现 N1/N2 且未显式覆盖，自动补齐 B1=32、B2=32
grid = lambda meta: (
    triton.cdiv(nelem["N0"], meta["B0"]),
    triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
    triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
)
triton_viz.trace("tracer")(puzzle)[grid](*tt_args, **B, **nelem)
```

<div markdown="1" class="intuition-box">
<div class="box-label">核心硬规则：2 的幂次与从右到左的轴向约定</div>

1. **块尺寸必须是编译期常量且为 2 的幂次**：`tl.arange(0, B0)` 要求 `B0` 标注为 `tl.constexpr` 且 $B_0 = 2^k$（例如 $32, 64, 128$）。这也是为什么当真实张量长度 $N_0$ 不是 2 的幂次（如 $N_0=200$ 或 $N_0=100$）时，**必须使用 `mask`** 来屏蔽尾块中越界的槽位。
2. **指针传递与扁平内存视图**：PyTorch 张量传入 `@triton.jit` 函数时，会被解包为指向首元素的底层显存基地址指针（如 `x_ptr`、`z_ptr`），不携带多维 shape 信息。所有的多维寻址都由开发者根据步长（Stride）手动计算线性偏移。
3. **本套题库的轴向约定（Right-to-Left）**：Sasha Rush 在导言中明确指出，PyTorch 行优先（Row-Major）张量在 `Triton-Puzzles` 中按**从右到左（列、行、深度）**映射到 `(N0, N1, N2)`。具体而言，在 2D 题（如 Puzzle 3、4）中，输出张量 `z` 的形状是 **`(N1, N0)`**——`N0` 对应最内层、内存连续的**列轴**（stride $= 1$），`N1` 对应外层的**行轴**（stride $= N_0$）。切勿与直觉中的 `(N0, N1)` 混淆！
</div>

---

## Puzzle 1: Constant Add（单块向量加常数）

### 原题规格与约束

向长度为 $N_0$ 的向量 `x` 的每个元素加上常数 $10$。本题只使用 1 个 Program ID 轴，且保证块大小 $B_0$ 始终等于向量长度 $N_0$：

$$z_i = 10 + x_i \quad \text{for } i = 0, \dots, N_0 - 1$$

（注：原题数学式习惯采用 1-based 下标 $i = 1 \ldots N_0$，实际 PyTorch / Triton 内存偏移均为 0-based 的 $0 \ldots N_0 - 1$。）

![Puzzle 1: Constant Add 原版图解 — 单个块（编号 1）覆盖整个输入向量 x 与输出向量 z](/assets/images/triton/triton_puzzle_1_constant_add_c14_0.png)

```python
def add_spec(x: Float32[Tensor, "32"]) -> Float32[Tensor, "32"]:
    "This is the spec that you should implement. Uses typing to define sizes."
    return x + 10.

@triton.jit
def add_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # TODO: add implementation
    return

test(add_kernel, add_spec, nelem={"N0": 32}, viz=True)
```

- **Grid 配置**：`B0 = 32`、`N0 = 32`，启动网格为 `grid = (triton.cdiv(32, 32), 1, 1) = (1, 1, 1)`，全局仅启动 1 个 Program 实例。
- **数据精度**：`x`、`z` 均为 `torch.float32`，结果校验容差为 `rtol=1e-3, atol=1e-3`。

### 块内指针算术推导

<div markdown="1" class="formula-card">
<div class="box-label">1D 单块指针寻址模型</div>

由于 $B_0 = N_0 = 32$ 且仅存在单个 Program，只需生成一条长度为 $B_0$ 的局部偏移向量：

$$\text{off}_x = \text{tl.arange}(0, B_0) = [0, 1, 2, \dots, 31]$$

Triton 的指针算术自动按元素类型宽度缩放（`x_ptr` 为 `float32*` 时，偏移 $+1$ 等价于字节地址 $+4\text{ B}$）：

$$\text{addr}_x[k] = \text{base}(x\_\text{ptr}) + k \times \text{sizeof}(\text{float32}), \quad k \in \{0, \dots, B_0 - 1\}$$

一次 `tl.load(x_ptr + off_x)` 将这 32 个连续元素批量载入寄存器文件（Register File），完成 `x + 10.0` 向量加后，通过 `tl.store(z_ptr + off_x, z)` 一次性写回 HBM。
</div>

{% details 思路提示（先思考再展开） %}
1. 用 `tl.arange(0, B0)` 构造长度为 `B0` 的一维整型偏移向量 `off_x`（为什么不能写 `tl.arange(0, N0)`？因为 `N0` 是运行期标量而非 `tl.constexpr`）。
2. 将基地址指针 `x_ptr` 与偏移向量相加，调用 `tl.load(x_ptr + off_x)` 读入整个块。
3. 执行向量标量加法 `z = x + 10.0`。
4. 调用 `tl.store(z_ptr + off_x, z)` 将结果写回目标地址。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
@triton.jit
def add_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # 1. 生成 [0, 1, ..., B0-1] 的块内偏移向量（要求 B0 为 tl.constexpr 且为 2 的幂）
    off_x = tl.arange(0, B0)
    # 2. 从 HBM 合并加载长度为 B0 的 float32 块到片上寄存器
    x = tl.load(x_ptr + off_x)
    # 3. 块内逐元素加常数（使用 10.0 保持 fp32 浮点语义）
    z = x + 10.0
    # 4. 将计算结果写回 z_ptr 对应的连续显存区间
    tl.store(z_ptr + off_x, z)
```

**逐行剖析**：
- **第 3 行**：`tl.arange(0, B0)` 并不分配显存，而是在编译期定义一个形状为 `(B0,)` 的虚拟索引张量；编译到 PTX 时，该索引直接映射为当前 Warp 内各线程的 `laneId`。
- **第 5 行**：`x_ptr + off_x` 生成形状为 `(32,)` 的指针张量（Tensor of Pointers）。本题 `N0 == B0 == 32`，所有偏移均严格落在 `[0, N0)` 内，因此省略 `mask` 不会越界（也可以防御性地传入 `mask=off_x < N0`）。
- **第 7–9 行**：`x + 10.0` 在寄存器内执行 32 路 SIMD/SIMT 浮点加法，无额外显存往返；`tl.store` 直接将 32 个 `float32`（共 $32 \times 4 = 128\text{ B}$）以单次缓存行事务写回 HBM。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **踩坑 1：把 `N0` 传给 `tl.arange(0, N0)`**：会触发编译报错（`end must be a constexpr`）。即使 `N0` 的运行期数值恰好是 32，只要函数签名中未标注 `tl.constexpr`，Triton 编译器就无法在编译期确定寄存器张量形状。
- **硬件洞察（完美合并访存）**：$B_0 = 32$ 恰好对应 NVIDIA GPU 上一个 Warp 的 32 条线程，连续 32 个 `float32` 正好占满 **128 字节（1 个 L1/L2 Cache Line）**。一次 `tl.load` 与一次 `tl.store` 各自只需发起 1 次合并内存事务，无任何带宽浪费。

---

## Puzzle 2: Constant Add Block（多块分片与 1D 越界掩码）

### 原题规格与约束

同样计算向量加常数，但此时向量长度 $N_0 = 200$ 大于单个块的大小 $B_0 = 32$。要求**不使用 `for` 循环**，而是利用 1 个 Program Block 轴并行切分输入向量：

$$z_i = 10 + x_i \quad \text{for } i = 0, \dots, N_0 - 1$$

![Puzzle 2: Constant Add Block 原版图解 — 多个固定宽度分块平铺覆盖向量 x 与 z，最后一个分块超出真实张量右边界](/assets/images/triton/triton_puzzle_2_constant_add_block_c17_0.png)

```python
def add2_spec(x: Float32[Tensor, "200"]) -> Float32[Tensor, "200"]:
    return x + 10.

@triton.jit
def add_mask2_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # TODO: add implementation
    return

test(add_mask2_kernel, add2_spec, nelem={"N0": 200})
```

- **Grid 配置**：`N0 = 200`、`B0 = 32`，启动网格为 `grid = (triton.cdiv(200, 32), 1, 1) = (7, 1, 1)`。
- **尾块越界规模**：7 个 Program 共覆盖 $7 \times 32 = 224$ 个槽位，其中 `pid_0 = 0..5` 全部合法（覆盖索引 `0..191`），而最后一个块 `pid_0 = 6` 覆盖索引 `192..223`——仅前 8 个元素（`192..199`）有效，后 24 个元素（`200..223`）越界！

### 多块全局偏移与 Predicated Mask 推导

<div markdown="1" class="formula-card">
<div class="box-label">1D 分块全局坐标与掩码公式</div>

对于沿第 0 轴启动的第 $\text{pid}_0 \in \{0, 1, \dots, \lceil N_0 / B_0 \rceil - 1\}$ 个 Program：

$$\text{off}_x = \text{pid}_0 \cdot B_0 + \text{tl.arange}(0, B_0)$$

$$\text{mask} = (\text{off}_x < N_0) \in \{\text{False}, \text{True}\}^{B_0}$$

以尾块 $\text{pid}_0 = 6$ 为例：

$$\text{off}_x = [192, 193, \dots, 199, \underbrace{200, 201, \dots, 223}_{\text{mask} = \text{False}}]$$

将 `mask` 同时传入 `tl.load` 与 `tl.store` 后，对于 `mask == False` 的槽位，GPU 硬件层面会通过**谓词执行（Predicated Memory Instructions）**直接抑制全局显存读写请求，既不会触发非法地址访问（Illegal Memory Access），也不会污染相邻张量的显存。
</div>

{% details 思路提示（先思考再展开） %}
1. 调用 `pid_0 = tl.program_id(0)` 获取当前 Program 在 Grid 第 0 轴上的编号。
2. 计算当前块负责的全局偏移：`off_x = pid_0 * B0 + tl.arange(0, B0)`。
3. 构造布尔掩码 `mask = off_x < N0`。
4. **切记**：`tl.load` 和 `tl.store` **两边都必须传入 `mask=mask`**——只保护 `load` 不保护 `store` 依然会导致越界写入！
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
@triton.jit
def add_mask2_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # 1. 获取当前块在第 0 轴上的 Program ID (0..6)
    pid_0 = tl.program_id(0)
    # 2. 计算该块对应的全局偏移向量，形状 (B0,)
    off_x = pid_0 * B0 + tl.arange(0, B0)
    # 3. 构造越界保护掩码，屏蔽 tail block 中 >= N0 的 24 个槽位
    mask = off_x < N0
    # 4. 带掩码加载（other=0.0 确保被屏蔽槽位在寄存器中为确定值）
    x = tl.load(x_ptr + off_x, mask=mask, other=0.0)
    # 5. 向量加常数
    z = x + 10.0
    # 6. 带掩码写回，避免越界覆盖 z 之后的显存
    tl.store(z_ptr + off_x, z, mask=mask)
```

**逐行剖析**：
- **第 3 行**：`tl.program_id(0)` 对应 CUDA 中的 `blockIdx.x`。在 `grid=(7, 1, 1)` 下，SM 调度器会将 7 个独立的 Program 并行分配到多个 SM 上同时执行。
- **第 9 行**：`other=0.0` 指定了 `mask == False` 的槽位在寄存器中的填充值。虽然本题后续的 `tl.store(..., mask=mask)` 不会把这些槽位写回显存，但养成显式指定 `other` 的习惯至关重要——到了 Puzzle 7（Long Sum）与 Puzzle 8（Long Softmax）执行块内归约时，遗漏 `other=0.0` 或 `other=-float('inf')` 会直接导致归约结果被脏数据污染！
- **第 13 行**：在 `triton-viz` 追踪器下，任何未加 `mask` 的越界 `tl.load` 或 `tl.store` 都会立即被标记为 `Invalid Access` 并判题失败。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **踩坑 1：只给 `tl.load` 加 `mask`，忘记给 `tl.store` 加 `mask`**：这在真实 GPU 上极其危险——`tl.store` 会把 `10.0` 写入 `z_ptr + 200..223`，静默破坏 PyTorch 显存池中紧邻 `z` 的其他张量，造成难以复现的数值错误或段错误。
- **踩坑 2：误把块偏移写成 `pid_0 + tl.arange(0, B0)`**：忘记乘以步长 `B0`，会导致 7 个块全部重叠读写 `[0..38]`，后半段 `[39..199]` 完全未被写入。
- **硬件洞察（谓词掩码 vs 分支发散）**：在 PTX 汇编层，Triton 将 `mask` 编译为 `@%p ld.global.f32` 和 `@%p st.global.f32` 谓词指令，而非 `if/else` 控制流跳转，因此同一 Warp 内只有尾块极少数无效通道被硬件静默，不存在额外分支开销，也不会引入额外的 Warp 同步成本。

---

## Puzzle 3: Outer Vector Add（单块 2D 外积加法与广播）

### 原题规格与约束

将长度为 $N_0$ 的行向量 `x` 与长度为 $N_1$ 的列向量 `y` 做外积加法，生成形状为 `(N1, N0)` 的二维矩阵 `z`。本题仅使用单块（$B_0 = N_0 = 32$，$B_1 = N_1 = 32$）：

$$z_{j, i} = x_i + y_j \quad \text{for } i = 0, \dots, B_0 - 1,\; j = 0, \dots, B_1 - 1$$

![Puzzle 3: Outer Vector Add 原版图解 — 单个块加载蓝色向量 x 与粉色向量 y，广播相加后写入单个 2D 绿色矩阵块 z](/assets/images/triton/triton_puzzle_3_outer_vector_add_c20_0.png)

```python
def add_vec_spec(x: Float32[Tensor, "32"], y: Float32[Tensor, "32"]) -> Float32[Tensor, "32 32"]:
    return x[None, :] + y[:, None]

@triton.jit
def add_vec_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    # TODO: add implementation
    return

test(add_vec_kernel, add_vec_spec, nelem={"N0": 32, "N1": 32})
```

- **Grid 配置**：`test()` 检测到 `N1` 后自动补齐 `B1 = 32`，因此 `grid = (cdiv(32, 32), cdiv(32, 32), 1) = (1, 1, 1)`。
- **形状对应关系**：`x` 的维度是 `N0`（对应列索引 $i$），`y` 的维度是 `N1`（对应行索引 $j$），输出 `z` 的维度是 `(N1, N0)`。

### 2D 广播与行优先线性地址推导

<div markdown="1" class="formula-card">
<div class="box-label">`(N1, N0)` 轴向下的 2D 广播与指针网格</div>

首先分别构造两个 1D 偏移向量并加载输入：

$$\text{off}_0 = \text{tl.arange}(0, B_0) \in \mathbb{Z}^{B_0} \quad (\text{列索引 } i)$$

$$\text{off}_1 = \text{tl.arange}(0, B_1) \in \mathbb{Z}^{B_1} \quad (\text{行索引 } j)$$

在寄存器中，利用 `None`（即 `tl.expand_dims` 语法糖）完成与 `add_vec_spec` 完全一致的 2D 广播相加：

$$x[\text{None}, :] \in \mathbb{R}^{1 \times B_0}, \quad y[:, \text{None}] \in \mathbb{R}^{B_1 \times 1} \;\Longrightarrow\; z = x[\text{None}, :] + y[:, \text{None}] \in \mathbb{R}^{B_1 \times B_0}$$

其中 $z[j, i] = x[i] + y[j]$。

接下来，如何将形状为 $(B_1, B_0)$ 的二维寄存器块 `z` 正确写回行优先存储的 PyTorch 张量 `Float32[Tensor, "N1 N0"]`？
在行优先（C-order）布局下，每行包含 $N_0$ 个元素，即 `z.stride() == (N0, 1)`。因此元素 $z[j, i]$ 在一维显存中的线性偏移为：

$$\text{off}_z[j, i] = j \cdot N_0 + i$$

用 Triton 广播写法一次性构造整个 $(B_1, B_0)$ 偏移矩阵：

$$\text{off}_z = \text{off}_1[:, \text{None}] \cdot N_0 + \text{off}_0[\text{None}, :] \in \mathbb{Z}^{B_1 \times B_0}$$

</div>

{% details 思路提示（先思考再展开） %}
1. 先用 `off_0 = tl.arange(0, B0)` 加载 `x`，用 `off_1 = tl.arange(0, B1)` 加载 `y`。
2. 对照 `add_vec_spec` 的表达式 `x[None, :] + y[:, None]`，确定输出寄存器张量 `z` 的第 0 维（行）对应 `y`（长度 `B1`），第 1 维（列）对应 `x`（长度 `B0`）。
3. 写回指针矩阵 `off_z` 的形状必须与 `z` 完全匹配，即 `(B1, B0)`：行偏移 `off_1[:, None]` 乘以每行元素个数 `N0`，再加上列偏移 `off_0[None, :]`。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
@triton.jit
def add_vec_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    # 1. 构造列偏移 off_0 (对应 x, 长度 B0) 与行偏移 off_1 (对应 y, 长度 B1)
    off_0 = tl.arange(0, B0)
    off_1 = tl.arange(0, B1)

    # 2. 分别加载 1D 向量 x 与 y（本题 B0==N0, B1==N1，无越界）
    x = tl.load(x_ptr + off_0)
    y = tl.load(y_ptr + off_1)

    # 3. 广播相加: (1, B0) + (B1, 1) -> 形状 (B1, B0)，满足 z[j, i] = x[i] + y[j]
    z = x[None, :] + y[:, None]

    # 4. 构造形状同为 (B1, B0) 的行优先 2D 偏移矩阵: 行号 j * 行宽 N0 + 列号 i
    off_z = off_1[:, None] * N0 + off_0[None, :]

    # 5. 将 (B1, B0) 整个 2D 块一次性写回 HBM
    tl.store(z_ptr + off_z, z)
```

**逐行剖析**：
- **第 7–8 行**：整个 2D 外积加只需要从 HBM 读取 $32 + 32 = 64$ 个 `float32`，而不是 $32 \times 32 \times 2 = 2048$ 次标量读取——这就是块级编程带来的 **32 倍输入访存复用**。
- **第 11 行**：`x[None, :]` 与 `y[:, None]` 只是编译期元数据视图变换（零拷贝），真正生成算术指令是在 `+` 发生时，在寄存器中展开为 $B_1 \times B_0 = 1024$ 次浮点加法。
- **第 14 行**：`off_1[:, None] * N0 + off_0[None, :]` 生成 `(B1, B0)` 的二维整型偏移矩阵，将其加到标量基指针 `z_ptr` 上后，得到 `(B1, B0)` 的指针网格，与 `z` 逐元素一一对应写入。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **踩坑 1：把 `x` 和 `y` 的广播方向写反（生成转置矩阵）**：如果写成 `z = x[:, None] + y[None, :]` 且 `off_z = off_0[:, None] * N1 + off_1[None, :]`，虽然形状仍是 `(32, 32)` 且不会报错，但写出的结果是 $z_{i,j} = x_i + y_j$（原题答案的转置），因为 `x` 和 `y` 是不同的随机向量，会直接导致 `Results match: False`。
- **踩坑 2：在方阵下被掩盖的 Stride 错写**：本题中恰好 $N_0 = N_1 = B_0 = B_1 = 32$。如果不小心写成 `off_0[:, None] * N1 + off_1[None, :]` 配合 `z = x[None, :] + y[:, None]`，数值上竟会「巧合」通过 Puzzle 3！但这种错写本质上混淆了轴 0 和轴 1，一旦进入非方阵的 Puzzle 4（$N_0 = 100, N_1 = 90$）就会立刻崩溃。务必从本题开始严格坚持：**行用 `off_1` 乘行宽 `N0`，列用 `off_0` 乘步长 `1`**。
- **硬件洞察（片上寄存器复用与合并写出）**：
  - `off_z` 的最内维是 `off_0[None, :]`（stride $= 1$），因此写回每一行 32 个 `float32` 时，Warp 内 32 条线程恰好连续访问 128 字节缓存行，实现 100% 合并写回（Coalesced Store）。
  - 对比 CUDA 的 GPU Puzzle 5（Broadcast），CUDA 需要启动 $32 \times 32$ 个线程，每个线程单独去全局显存（或 L1 缓存）读取 `a[i]` 与 `b[j]`；而在 Triton 中，单个 Program 只发 2 次 1D 向量加载，所有复用完全在片上寄存器/SRAM 内消化。

---

## Puzzle 4: Outer Vector Add Block（2D 分块外积加与二维掩码）

### 原题规格与约束

将长度为 $N_0 = 100$ 的行向量 `x` 与长度为 $N_1 = 90$ 的列向量 `y` 做外积加法，生成形状为 `(90, 100)` 的二维矩阵 `z`。使用 **2 个 Program Block 轴**（`pid_0` 与 `pid_1`），其中块尺寸 $B_0 < N_0$ 且 $B_1 < N_1$：

$$z_{j, i} = x_i + y_j \quad \text{for } i = 0, \dots, N_0 - 1,\; j = 0, \dots, N_1 - 1$$

![Puzzle 4: Outer Vector Add Block 原版图解 — x 被切分为 4 块、y 被切分为 3 块，共同构成 3×4 共 12 个 2D 输出分块，右边缘与底边缘的分块均超出黑色真实张量边界](/assets/images/triton/triton_puzzle_4_outer_vector_add_block_c23_0.png)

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

- **Grid 配置**：`N0 = 100, B0 = 32` 与 `N1 = 90, B1 = 32`，启动网格为：

  $$\text{grid} = \left(\left\lceil \frac{100}{32} \right\rceil,\; \left\lceil \frac{90}{32} \right\rceil,\; 1\right) = (4,\; 3,\; 1)$$

  共启动 $4 \times 3 = 12$ 个 Program 实例，与上方原版图解中 `z` 区域的 $3 \text{ 行} \times 4 \text{ 列}$ 绿色分块完全一一对应！
  - `pid_0` $\in \{0, 1, 2, 3\}$ 对应蓝色向量 `x` 的 4 个水平切片（列分块）；当 `pid_0 == 3` 时，`off_0 = 96..127`，仅前 4 列（`96..99`）有效。
  - `pid_1` $\in \{0, 1, 2\}$ 对应粉色向量 `y` 的 3 个垂直切片（行分块）；当 `pid_1 == 2` 时，`off_1 = 64..95`，仅前 26 行（`64..89`）有效。
  - 处于右下角 `pid_0 = 3, pid_1 = 2` 的分块同时在行、列两个方向越界，其 $32 \times 32 = 1024$ 个槽位中仅有 $26 \times 4 = 104$ 个有效！

### 2D 分块偏移网格与双维逻辑与掩码推导

<div markdown="1" class="formula-card">
<div class="box-label">2D 坐标映射、线性地址与双维掩码</div>

给定程序块坐标 $(\text{pid}_0, \text{pid}_1)$，分别在列轴（axis 0）和行轴（axis 1）构造 1D 全局索引与 1D 掩码：

$$\text{off}_0 = \text{pid}_0 \cdot B_0 + \text{tl.arange}(0, B_0), \qquad \text{mask}_0 = (\text{off}_0 < N_0) \in \{\text{False}, \text{True}\}^{B_0}$$

$$\text{off}_1 = \text{pid}_1 \cdot B_1 + \text{tl.arange}(0, B_1), \qquad \text{mask}_1 = (\text{off}_1 < N_1) \in \{\text{False}, \text{True}\}^{B_1}$$

带 1D 掩码加载两个输入分片后，在片上计算 $B_1 \times B_0$ 的局部结果块：

$$z = x[\text{None}, :] + y[:, \text{None}] \in \mathbb{R}^{B_1 \times B_0}$$

由于输出张量 `z` 的全局形状为 `(N1, N0)`，其行跨度（row stride）是**全局列宽 $N_0$**（而非块宽 $B_0$！），因此 2D 线性地址偏移矩阵与 2D 有效掩码矩阵分别为：

$$\text{off}_z = \text{off}_1[:, \text{None}] \cdot N_0 + \text{off}_0[\text{None}, :] \in \mathbb{Z}^{B_1 \times B_0}$$

$$\text{mask}_z = \text{mask}_1[:, \text{None}] \;\&\; \text{mask}_0[\text{None}, :] \in \{\text{False}, \text{True}\}^{B_1 \times B_0}$$

注意布尔逻辑运算必须使用按位与运算符 `&`（逐元素广播），而不能使用 Python 关键字 `and`（`and` 不支持张量逐元素逻辑运算）。
</div>

### 交互模拟：观察 2D 指针偏移与双维掩码如何协同工作

拖动下方模拟器中的**有效行数、有效列数**以及 **Program ID `(pid_0, pid_1)`**，观察边缘分块与右下角分块中各个槽位的全局坐标、线性指针偏移 `ptr + lin` 以及 `MASK=0` 的屏蔽区域变化。

<div class="interactive-widget" data-widget="pz-triton-mask"></div>

<div markdown="1" class="intuition-box">
<div class="box-label">轴向符号对照提示（通用行优先 vs 本题 `(N1, N0)` 约定）</div>

上面的交互模拟器演示了通用行优先矩阵 `(rows=N0, cols=N1)` 下的标准公式 `off = off_0[:, None] * N1 + off_1[None, :]` 与 `mask = (off_0[:, None] < N0) & (off_1[None, :] < N1)`。

回到 Sasha Rush 的 **Triton Puzzle 4** 时，请务必对照题目 `add_vec_block_spec` 的张量形状 **`Float32[Tensor, "90 100"]`**（即 `(N1, N0)`）：
- **行轴**是 `off_1`（上限 `N1 = 90`），对应 `pid_1`；
- **列轴**是 `off_0`（上限 `N0 = 100`），对应 `pid_0`；
- 因此本题实际写入代码的偏移公式是把行/列角色代入后的 **`off_z = off_1[:, None] * N0 + off_0[None, :]`**，掩码为 **`mask_z = mask_1[:, None] & mask_0[None, :]`**。

牢记一个永远不会出错的通用法则：**无论轴叫 `0` 还是 `1`，线性偏移永远是 `行偏移[:, None] * 总列数 + 列偏移[None, :]`，2D 掩码永远是 `(行偏移[:, None] < 总行数) & (列偏移[None, :] < 总列数)`！**
</div>

{% details 思路提示（先思考再展开） %}
1. 题干已经给出 `pid_0 = tl.program_id(0)` 与 `pid_1 = tl.program_id(1)`。确认 `test()` 的 `grid` 第一维是 `cdiv(N0, B0)`，第二维是 `cdiv(N1, B1)`，因此 `pid_0` 绑定 `N0 / B0`（`x` 的列分块），`pid_1` 绑定 `N1 / B1`（`y` 的行分块）。
2. 计算两套 1D 偏移与掩码：`off_0, mask_0` 与 `off_1, mask_1`，分别带掩码加载 `x` 和 `y`。
3. 计算 2D 局部和 `z = x[None, :] + y[:, None]`，其形状为 `(B1, B0)`。
4. 构造同为 `(B1, B0)` 形状的 2D 指针偏移 `off_z = off_1[:, None] * N0 + off_0[None, :]` 和 2D 布尔掩码 `mask_z = mask_1[:, None] & mask_0[None, :]`，最后调用 `tl.store(z_ptr + off_z, z, mask=mask_z)`。
{% enddetails %}

{% details 完整参考题解与逐行剖析 %}
```python
@triton.jit
def add_vec_block_kernel(x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    # 1. 列轴 (axis 0, 对应 x, 总长度 N0=100) 的全局偏移与 1D 掩码
    off_0 = pid_0 * B0 + tl.arange(0, B0)
    mask_0 = off_0 < N0

    # 2. 行轴 (axis 1, 对应 y, 总长度 N1=90) 的全局偏移与 1D 掩码
    off_1 = pid_1 * B1 + tl.arange(0, B1)
    mask_1 = off_1 < N1

    # 3. 带 1D 掩码分别加载当前块所需的 x 切片与 y 切片
    x = tl.load(x_ptr + off_0, mask=mask_0, other=0.0)
    y = tl.load(y_ptr + off_1, mask=mask_1, other=0.0)

    # 4. 片上 2D 广播相加: (1, B0) + (B1, 1) -> 形状 (B1, B0)
    z = x[None, :] + y[:, None]

    # 5. 构造行优先 2D 线性地址偏移: 行 j * 全局列宽 N0 + 列 i，形状 (B1, B0)
    off_z = off_1[:, None] * N0 + off_0[None, :]

    # 6. 双维边界掩码: 必须同时满足行在 [0, N1) 且列在 [0, N0)
    mask_z = mask_1[:, None] & mask_0[None, :]

    # 7. 带 2D 掩码写回全局显存
    tl.store(z_ptr + off_z, z, mask=mask_z)
```

**逐行剖析**：
- **第 7–12 行**：在 `pid_0 = 3, pid_1 = 2`（右下角尾块）时，`off_0` 为 `[96, ..., 127]`（前 4 项为 `True`），`off_1` 为 `[64, ..., 95]`（前 26 项为 `True`）。
- **第 15–16 行**：两个 1D 加载各自独立保护，避免对 `x[100..127]` 和 `y[90..95]` 发起非法全局内存读取。
- **第 22 行**：乘数必须是**全局列数 `N0`（100）**，绝不是块宽 `B0`（32）。因为 PyTorch 分配的 `z` 在显存中按完整行宽 100 连续排列，相邻两行同一列的地址差恒为 `100 * 4 = 400` 字节。
- **第 25 行**：`mask_1[:, None]` 形状 `(B1, 1)` 与 `mask_0[None, :]` 形状 `(1, B0)` 经按位与 `&` 广播后，得到 `(B1, B0)` 的二维布尔矩阵，精确框出合法的 $26 \times 4$ 矩形子区域。
{% enddetails %}

### 常见踩坑点与硬件性能洞察

- **踩坑 1（经典高发 Bug）：用一维线性边界 `off_z < N0 * N1` 替代二维掩码 `mask_1[:, None] & mask_0[None, :]`**！
  来看一个具体反例：取右上角分块 `pid_1 = 0, pid_0 = 3`，考虑其中行 $j = 0$、列 $i = 100$（列已越界！）的槽位：

  $$\text{off}_z(0, 100) = 0 \times 100 + 100 = 100 < 90 \times 100 = 9000$$

  一维判断 `off_z < 9000` 会错误地返回 `True`！结果 `tl.store` 把非法计算的 `x[100] + y[0]` 写进线性偏移 `100`——这恰好是合法元素 **`z[1, 0]`**（第 1 行第 0 列）的显存位置！它不仅不会触发越界报错，还会与 `pid_1 = 0, pid_0 = 0` 的合法写入产生**数据竞态（Data Race）**，直接写坏矩阵首列数据。**2D 张量必须对每一维分别做边界检查再取逻辑与。**
- **踩坑 2：行步长误乘 `B0` 或 `N1`**：
  - 误写 `off_1[:, None] * B0 + off_0[None, :]` 会把不同块的行地址混叠到前 32 列；
  - 误写 `off_1[:, None] * N1 + off_0[None, :]`（乘了行数 90 而非列数 100）会导致第 1 行覆盖第 0 行末尾的 `[90..99]`，整张矩阵发生斜向错位。
- **硬件洞察（为什么把 `N0` 放在最内层列轴 + 访存带宽分析）**：
  1. **合并写回**：在 `off_z = off_1[:, None] * N0 + off_0[None, :]` 中，连续变化的维度是 `off_0`（stride $= 1$）。Triton 编译器自动将每个 Warp 的 32 条线程沿最内层 `off_0` 排布，使得每次 `tl.store` 的行写回都合并为连续的 128B 缓存行请求。
  2. **全局访存压缩**：全矩阵共有 $90 \times 100 = 9000$ 个输出元素。12 个 Program 总计从 HBM 加载 `x` 仅 $3 \times 100 = 300$ 次（每个 `x` 切片被 3 行分块各读一次），加载 `y` 仅 $4 \times 90 = 360$ 次（每个 `y` 切片被 4 列分块各读一次），总输入读取仅 $660$ 个 `float32`，相比未分块标量算子需要读取 $2 \times 9000 = 18000$ 次输入，输入 HBM 流量降低了 **$27.3\times$**；整个算子的带宽瓶颈几乎完全落在不可避免的 $9000$ 次 `z` 写回上（且在 L2 Cache 命中下，`x` 和 `y` 的重复读取延迟几乎为零）。

---

## 本章核心范式小结

通过 Triton Puzzles 1–4，我们已经完整建立了 Triton 块级内核的「寻址—掩码—广播—写回」标准脚手架：

| 题目 | Grid 维度 | 块内核心原语 | 边界保护方式 | 关键硬件/内存要点 |
| :--- | :--- | :--- | :--- | :--- |
| **Puzzle 1: Constant Add** | `(1, 1, 1)` | `tl.arange(0, B0)` | $B_0 = N_0$，无越界 | `B0` 须为 `tl.constexpr` 且为 2 的幂；单 Warp 128B 合并访存 |
| **Puzzle 2: Constant Add Block** | `(cdiv(N0, B0), 1, 1)` | `pid_0 * B0 + tl.arange(0, B0)` | 1D `mask = off_x < N0` | `tl.load` 与 `tl.store` 双端均需加 `mask`；硬件谓词抑制越界访存 |
| **Puzzle 3: Outer Vector Add** | `(1, 1, 1)` | `x[None, :] + y[:, None]` | $B_0 = N_0,\; B_1 = N_1$ | 确立 `(N1, N0)` 轴向：`off_1[:, None] * N0 + off_0[None, :]` |
| **Puzzle 4: Outer Vector Add Block** | `(cdiv(N0, B0), cdiv(N1, B1), 1)` | 双轴 `pid_0`/`pid_1` + 2D 广播 | 2D `mask_1[:, None] & mask_0[None, :]` | 严禁用 `off_z < N0 * N1` 替代 2D 掩码；单块实现 $32\times$ 输入复用 |

在下一章（Part 7：Triton Puzzles 5–6）中，我们将直接复用 Puzzle 4 的 2D 分块骨架，把 ReLU 激活与反向传播梯度计算融合进单个 Kernel，体会**算子融合（Kernel Fusion）**如何彻底省去中间矩阵的 HBM 读写往返。
