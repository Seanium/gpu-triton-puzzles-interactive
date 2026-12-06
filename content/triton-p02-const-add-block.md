---
title: Triton Puzzle 2：Constant Add Block（多块向量加常数与越界掩码）
---

本节打破 [Triton Puzzle 1：Constant Add](../triton-p01-const-add/) 中“向量长度严格等于块宽且为 $2$ 的幂”的理想前提：输入向量 $x$ 的长度增至 $N_0 = 200$，而单个块宽度保持 $B_0 = 32$。由于 $N_0 > B_0$ 且 $B_0 \nmid N_0$，核函数必须沿第 0 个程序轴切分为多个并行 Program 实例，并在不使用块内 `for` 循环的前提下，通过 `tl.program_id(0)` 定位当前分块、配合布尔掩码 `mask` 精确拦截尾部越界读写。

## 题目规格与张量布局

给定一维单精度浮点向量 $x \in \mathbb{R}^{N_0}$，核函数需实现与 Puzzle 1 相同的逐元素加常数算子规范：

$$z_i = 10 + x_i \quad \text{for } i = 1 \ldots N_0$$

> 注：原题公式使用 1-based 下标 $i = 1 \ldots N_0$；在 PyTorch 与 Triton 零基连续内存中，合法元素下标集合为 $k \in \{0, 1, \dots, N_0 - 1\}$，即 $0 \le k < 200$。

本题仅使用单个 Program Block 轴（不引入核函数内部 `for` 循环），评测框架 `test()` 的完整张量形态与调度参数如下表所示：

| 规格项 | 参数值 / 形态 | 说明 |
| :--- | :--- | :--- |
| **输入张量 `x`** | `Float32[Tensor, "200"]` | 由 `test()` 按 `torch.rand(200) - 0.5` 生成，值域 $[-0.5, 0.5)$ |
| **输出张量 `z`** | `Float32[Tensor, "200"]` | 同形状预分配全局显存张量，由各 Program 实例互不重叠地原地写回 |
| **参考规范 `add2_spec`** | `x + 10.` | 对全部 $200$ 个元素逐一加浮点常数 `10.0` |
| **尺寸参数 `nelem`** | `{"N0": 200}` | 向量有效长度 $N_0 = 200$（非 $2$ 的幂，且不能被 $32$ 整除） |
| **分块参数 `B`（默认）** | `{"B0": 32}` | 编译期常量 `B0: tl.constexpr`，满足 $B_0 = 32 < N_0$ |
| **启动网格 `grid`** | `(7, 1, 1)` | $\text{cdiv}(200, 32) = \lceil 200 / 32 \rceil = 7$，沿第 0 轴并行发射 $7$ 个 Program 实例 |
| **正确性判据** | `torch.allclose(z, z_, rtol=1e-3, atol=1e-3)` | 同时经 `triton_viz` 访存追踪器验证全部 $7$ 个块零越界读写 |

![Triton Puzzle 2 (Constant Add Block) 一维多块切分示意图：左侧粉色向量 x 与右侧绿色向量 z 均被沿第 0 轴切分为编号 1、2、3、4 的多个连续子块，表示由多个并行 Program 实例各自负责一段互不重叠的定宽切片](/assets/images/triton/triton_puzzle_2_constant_add_block_c17_0.png)

对比 Puzzle 1 的单块示意图，本题图解中的 `x` 与 `z` 被切分为多个连续编号的子块（示意图画出 4 块以表达多块分片结构，实际测试中 $N_0 = 200, B_0 = 32$ 对应 7 个块），直接引出两个必须同时解决的核心问题：

- **多块坐标定位**：每个 Program 实例执行完全相同的核函数代码，必须读取 `tl.program_id(0)` 区分自身编号 $p \in \{0, 1, \dots, 6\}$，将局部偏移 `[0..31]` 平移至所属的全局切片 $[32p, 32p + 31]$。
- **尾部越界裁剪**：$7 \times 32 = 224 > 200$，最后一个 Program（`pid = 6`）生成的全局下标为 `192..223`，其中 `200..223` 共 $24$ 个槽位已越出张量内存边界，必须在读取与写回两个环节同步施加掩码保护。

## 原始起始代码与测试框架

以下为上游 `Triton-Puzzles.ipynb`（Cell 18）中 Puzzle 2 的完整起始代码与评测调用：

```python
def add2_spec(x: Float32[Tensor, "200"]) -> Float32[Tensor, "200"]:
    return x + 10.

@triton.jit
def add_mask2_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # TODO: add implementation
    return

test(add_mask2_kernel, add2_spec, nelem={"N0": 200})
```

注意评测入口 `test(add_mask2_kernel, add2_spec, nelem={"N0": 200})` 省略了 `B` 与 `viz` 参数，实际执行上游 Cell 3 的默认配置 `B={"B0": 32}, viz=True`：

1. **输入与输出张量分配**：解析 `add2_spec` 的 `jaxtyping` 注解 `Float32[Tensor, "200"]`，分别构造长度为 `200` 的输入 `x` 与输出 `z`（均初始化为 `torch.rand(200) - 0.5`）。
2. **网格推导**：调用
   ```python
   grid = lambda meta: (
       triton.cdiv(nelem["N0"], meta["B0"]),
       triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
       triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
   )
   ```
   求得 `grid = (7, 1, 1)`。
3. **追踪启动与越界审计**：通过 `triton_viz.trace("tracer")(add_mask2_kernel)[grid](x, z, B0=32, N0=200)` 依次调度 7 个 Program 实例，记录每次 `tl.load` 与 `tl.store` 中所有未被掩码屏蔽的指针地址；只要有任意一个有效槽位落出 `[0, 199]` 区间，立即报错 `Invalid Access`。
4. **数值比对与可视化**：校验 `torch.allclose(z, add2_spec(x), rtol=1e-3, atol=1e-3)`；在 `triton-viz` 界面中拖动 `Program IDs` 的 `X` 轴滑块（`0` 到 `6`），可逐块查看每个 Program 读取（蓝色）与写回（橙色）的 32 格窗口以及第 6 块尾部的 24 格灰色屏蔽区。

<div class="intuition-box">
<div class="box-label">为什么不直接写一个块宽为 200 的 Program，也不在块内写 for 循环？</div>

1. **硬件块宽与 2 的幂约束**：Triton 的 `tl.arange(0, B0)` 强制要求 `B0` 为编译期 $2$ 的幂，且单个 Program 占用的寄存器文件与片上 SRAM 容量存在严格硬件上限；若把超长向量塞进单个大块，不仅违反 $2$ 的幂约束，还会导致寄存器溢出（Register Spilling）至低速本地显存。
2. **跨 SM 并行度与延迟隐藏**：现代 GPU 包含数十至上百个流多处理器（SM）。将向量切分为多个定宽 Block 交由网格轴 `grid = (G0, 1, 1)` 并行发射，才能让硬件调度器将各 Program 实例分发到不同 SM 上并发执行，隐藏片外 HBM 访存延迟。核函数内部的 `for` 循环分块则留待存在**跨块归约依赖**时使用（详见 [Triton Puzzle 7：Long Sum](../triton-p07-long-sum/)）。

</div>

## 硬件执行模型、分块寻址与数学推导

### 网格向上取整、无冲突划分与尾部槽位推导

<div class="formula-card">
<div class="box-label">数学推导：cdiv 网格规模、区间不交性、尾部掩码与显存事务分析</div>

**1. 向上取整网格数 `triton.cdiv(N0, B0)` 推导**

设向量有效长度为 $N_0 \in \mathbb{Z}^+$，块宽为 $B_0 = 2^m \in \mathbb{Z}^+$。由带余除法将 $N_0$ 唯一写为：

$$N_0 = q B_0 + r, \qquad q = \left\lfloor \frac{N_0}{B_0} \right\rfloor \in \mathbb{Z}_{\ge 0}, \quad r \in \{0, 1, \dots, B_0 - 1\}$$

为覆盖全部 $N_0$ 个元素，第 0 轴启动的 Program 数量为向上取整商：

$$G_0 = \left\lceil \frac{N_0}{B_0} \right\rceil = \left\lfloor \frac{N_0 + B_0 - 1}{B_0} \right\rfloor$$

验证两类余数情形：

- 若 $r = 0$，则 $\lfloor (q B_0 + B_0 - 1) / B_0 \rfloor = q + \lfloor (B_0 - 1) / B_0 \rfloor = q$；
- 若 $1 \le r \le B_0 - 1$，则 $B_0 \le r + B_0 - 1 \le 2 B_0 - 2 < 2 B_0$，故 $\lfloor (q B_0 + r + B_0 - 1) / B_0 \rfloor = q + 1$。

代入本题参数 $N_0 = 200, B_0 = 32$，得 $200 = 6 \times 32 + 8$（$q = 6, r = 8$）：

$$G_0 = \left\lfloor \frac{200 + 32 - 1}{32} \right\rfloor = \left\lfloor \frac{231}{32} \right\rfloor = 7$$

**2. 块级全局偏移向量、不交性与全覆盖证明**

对编号为 $p = \text{tl.program\_id}(0) \in \{0, 1, \dots, G_0 - 1\}$ 的 Program 实例，定义全局元素偏移向量与布尔掩码向量：

$$\mathbf{offs}^{(p)} = p \cdot B_0 + [0, 1, \dots, B_0 - 1] = \big[p B_0,\; p B_0 + 1,\; \dots,\; (p + 1) B_0 - 1\big]$$

$$\mathbf{mask}^{(p)} = \big(\mathbf{offs}^{(p)} < N_0\big) \in \{\text{False}, \text{True}\}^{B_0}$$

由此可直接证明以下两条并行正确性保证：

- **两两不交（零写-写竞态）**：任取 $0 \le p_1 < p_2 \le G_0 - 1$，由于 $p_1 + 1 \le p_2$，有
  $$\max\big(\mathbf{offs}^{(p_1)}\big) = (p_1 + 1) B_0 - 1 < p_2 B_0 = \min\big(\mathbf{offs}^{(p_2)}\big)$$
  即 $\mathbf{offs}^{(p_1)} \cap \mathbf{offs}^{(p_2)} = \varnothing$。任意两个并发执行的 Program 实例绝不会写入同一显存地址，无需跨块原子锁或全局同步。
- **完备覆盖（零漏算）**：全体有效下标的并集为
  $$\bigcup_{p=0}^{G_0 - 1} \Big\{k \in \mathbf{offs}^{(p)} \;\Big|\; k < N_0\Big\} = [0, G_0 B_0) \cap [0, N_0) = \{0, 1, \dots, N_0 - 1\}$$
  其中由 $G_0 = \lceil N_0 / B_0 \rceil$ 保证了 $G_0 B_0 \ge N_0$，每个合法元素恰好被唯一一个 Program 的唯一一个通道处理一次。

**3. 尾部越界槽位与有效通道利用率**

整个 Grid 发射的总通道数为 $G_0 B_0 = 7 \times 32 = 224$，全部越界槽位均集中在末块 $p = G_0 - 1 = 6$ 的尾部：

$$T_{\text{tail}} = G_0 B_0 - N_0 = 224 - 200 = 24$$

- 末块有效通道数：$r = 8$（全局下标 `192..199`），末块有效率 $\eta_{\text{last}} = 8 / 32 = 25\%$；
- 整体有效通道占比：$\eta_{\text{total}} = \frac{N_0}{G_0 B_0} = \frac{200}{224} \approx 89.29\%$。

**4. 字节寻址、128 字节合并事务与算术强度**

单精度浮点 `float32` 宽度 $s = 4\text{ B}$。对第 $p$ 个 Program 的第 $k \in \{0, \dots, 31\}$ 个槽位，实际访问物理字节地址为：

$$\text{addr}_x(p, k) = \text{base}_x + (p \cdot B_0 + k) \cdot 4, \qquad \text{addr}_z(p, k) = \text{base}_z + (p \cdot B_0 + k) \cdot 4$$

- 对于完整块 $p \in \{0, 1, 2, 3, 4, 5\}$：32 个连续 `float32` 跨度恰好为 $32 \times 4\text{ B} = 128\text{ B}$，对齐单个 L1 Cache Line（4 个 $32\text{ B}$ HBM 扇区），经单次合并访存事务完成读写。
- 对于尾部块 $p = 6$：掩码 `mask` 在编译到 PTX/SASS 后降级为硬件谓词寄存器（Predicate Register，`@%p ld.global` / `@%p st.global`）。前 8 个激活通道访问连续 $8 \times 4\text{ B} = 32\text{ B}$（恰好 1 个 HBM 扇区），后 24 个谓词为 `False` 的通道不向显存控制器发射任何总线事务，仅在寄存器端用 `other` 值填充。
- 算术强度保持不变：读取 $200 \times 4 = 800\text{ B}$、写回 $800\text{ B}$、执行 $200\text{ FLOPs}$，得 $\text{AI} = \frac{200}{1600} = 0.125\text{ FLOP/B}$，依旧为典型的显存带宽受限（Memory-Bound）算子。

</div>

### 全部 7 个 Program 实例的分片追踪表

将 `N0 = 200, B0 = 32, grid = (7, 1, 1)` 代入上述公式，7 个并发 Program 实例的全局区间、掩码状态与有效元素数精确对应如下：

| `pid_0` | 块起始偏移 `pid_0 * B0` | 全局索引向量 `offs` | 掩码 `mask = offs < 200` | 有效元素区间 | 有效 / 屏蔽槽位数 | 块类型 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `0` | `[0, 1, ..., 31]` | 全 `True`（32 个） | `[0..31]` | `32 / 0` | 内部满载块 |
| `1` | `32` | `[32, 33, ..., 63]` | 全 `True`（32 个） | `[32..63]` | `32 / 0` | 内部满载块 |
| `2` | `64` | `[64, 65, ..., 95]` | 全 `True`（32 个） | `[64..95]` | `32 / 0` | 内部满载块 |
| `3` | `96` | `[96, 97, ..., 127]` | 全 `True`（32 个） | `[96..127]` | `32 / 0` | 内部满载块 |
| `4` | `128` | `[128, 129, ..., 159]` | 全 `True`（32 个） | `[128..159]` | `32 / 0` | 内部满载块 |
| `5` | `160` | `[160, 161, ..., 191]` | 全 `True`（32 个） | `[160..191]` | `32 / 0` | 内部满载块 |
| `6` | `192` | `[192, 193, ..., 223]` | 前 8 位 `True`，后 24 位 `False` | `[192..199]` | `8 / 24` | 尾部裁剪块 |

### 交互实验：观察多块滑移与尾部掩码临界切换

使用下方 Triton 偏移与掩码模拟器（底层采用 $B_0 = 2, B_1 = 4$ 的定宽块）亲手验证多块分片与尾部掩码机制：

- **实验 1（1D 多块分片与尾部裁剪）**：将有效行数 `N0` 设为 `1`、有效列数 `N1` 设为 `6`（将第 0 行视为长度 $6$、块宽 $4$ 的 1D 向量，满足 $\lceil 6 / 4 \rceil = 2$）。先切换 `Program ID` 至 `(0, 0)`，观察第 0 行 4 个槽位全部命中 `ptr+0..ptr+3`（类似本题 `pid_0 = 0..5` 的满载块）；再将 `Program ID` 切至 `(0, 1)`，观察第 0 行仅前 2 个槽位命中 `ptr+4, ptr+5`，后 2 个槽位立即变为 `MASK=0`——与本题 `pid_0 = 6` 中前 8 位有效、后 24 位屏蔽的结构完全同构。
- **实验 2（整除临界与多余块浪费）**：保持 `N0 = 1, Program ID = (0, 1)`，将 `N1` 从 `6` 逐步降至 `4`。当 `N1 = 4` 时，`(0, 1)` 块的有效访存占比跌至 `0%`（全部为 `MASK=0`），直观说明为何宿主端必须使用 `triton.cdiv(N0, B0)` 精确计算 Grid 尺寸，既不漏掉余数尾部，也不发射全空块。

<div data-widget="pz-triton-mask"></div>

### 跨范式对照：Triton Puzzle 2 vs GPU Puzzle 3 / Puzzle 6

本题将 CUDA 轨道中两道独立关卡的核心机制合一：既对应 [GPU Puzzle 3：Guards](../gpu-p03-guards/) 的越界守卫，又对应 [GPU Puzzle 6：Blocks](../gpu-p06-blocks/) 的一维多块寻址。下表给出两者在硬件映射与语法表达上的精确对照：

| 对比维度 | Triton Puzzle 2（块级 SPMD） | GPU Puzzle 3 & 6（Numba CUDA · 线程级 SIMT） |
| :--- | :--- | :--- |
| **块编号获取** | `pid = tl.program_id(0)` | `bx = cuda.blockIdx.x` |
| **块内偏移** | `tl.arange(0, B0)`（长度 $B_0$ 的向量） | `tx = cuda.threadIdx.x`（单个标量整数） |
| **全局坐标公式** | `offs = pid * B0 + tl.arange(0, B0)` | `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x` |
| **越界防护语法** | 向量布尔掩码 `mask = offs < N0` 分别传入 `tl.load` 与 `tl.store` | 标量控制流分支 `if i < size:` 包裹读写语句 |
| **屏蔽槽位行为** | `tl.load` 对 `False` 通道填 `other`（不访存）；`tl.store` 跳过写回 | 条件不成立的线程在硬件上由 Warp Active Mask 置为非激活态 |
| **网格计算方式** | `grid = (triton.cdiv(N0, B0), 1, 1)` | `blockspergrid = ((N + TPB - 1) // TPB, 1)` |

## 参考题解与逐行剖析

动手编写 `add_mask2_kernel` 时，先自查三个关键点：是否读取了 `tl.program_id(0)`、全局偏移是否乘以 `B0`、以及 `tl.load` 与 `tl.store` 是否都传入了基于**全局偏移**生成的 `mask`。核对完成后再展开下方完整题解。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整参考代码（标准解）

```python
@triton.jit
def add_mask2_kernel(x_ptr, z_ptr, N0, B0: tl.constexpr):
    # 1. 获取当前 Program 实例在第 0 网格轴上的编号 pid ∈ {0, 1, ..., 6}
    pid = tl.program_id(0)
    # 2. 计算当前块覆盖的 B0=32 个连续全局元素下标 [pid*B0, ..., pid*B0 + B0 - 1]
    offs = pid * B0 + tl.arange(0, B0)
    # 3. 构造布尔边界掩码，标记所有严格小于向量长度 N0 的合法槽位
    mask = offs < N0
    # 4. 掩码加载：合法槽位从全局显存读取 x[offs]，越界槽位填 0.0 且不触发 HBM 读事务
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # 5. 片上寄存器块逐元素加常数 10.0
    z = x + 10.0
    # 6. 掩码写回：仅将 mask 为 True 的合法结果写回 z[offs]，严防踩坏相邻显存
    tl.store(z_ptr + offs, z, mask=mask)
```

### 逐行 IR 类型、执行语义与边界行为剖析

以 `N0 = 200, B0 = 32, grid = (7, 1, 1)` 启动后，内部块（`pid = 0`）与尾部块（`pid = 6`）的逐行静态类型及实际数据流如下：

| 代码语句 | Triton IR 类型 | `pid = 0`（内部块）状态 | `pid = 6`（尾部块）状态 |
| :--- | :--- | :--- | :--- |
| `pid = tl.program_id(0)` | `i32`（标量） | `0` | `6` |
| `offs = pid * B0 + tl.arange(0, B0)` | `tensor<32xi32>` | `[0, 1, ..., 31]` | `[192, 193, ..., 223]` |
| `mask = offs < N0` | `tensor<32xi1>` | 32 个 `True` | 前 8 位 `True`（`192..199`），后 24 位 `False`（`200..223`） |
| `x = tl.load(x_ptr + offs, mask=mask, other=0.0)` | `tensor<32xf32>` | 1 次 128 B 合并读，载入 `x[0..31]` | 仅读 `x[192..199]`（32 B），槽位 `8..31` 寄存器填 `0.0` |
| `z = x + 10.0` | `tensor<32xf32>` | `x[0..31] + 10.0` | 前 8 位为 `x[192..199] + 10.0`，后 24 位为 `10.0` |
| `tl.store(z_ptr + offs, z, mask=mask)` | `void` | 1 次 128 B 合并写，覆写 `z[0..31]` | 仅写回 `z[192..199]`；后 24 位的 `10.0` 被掩码丢弃 |

### 关键细节：`tl.load` 中 `other=0.0` 可以省略吗？

在纯逐元素（Elementwise）算子中，若 `tl.load` 省略 `other` 参数，Triton 默认按 `None`（未定义值或解释器填 `0.0`）处理，由于随后 `tl.store(..., mask=mask)` 不会写回越界通道，本题数值测试仍可通过。但从工程规范出发，**强烈建议显式写明 `other=0.0`**：

1. 当被屏蔽槽位在物理 GPU 上残留未初始化寄存器位模式（如 `NaN` 或非规格化数 `Subnormal`）时，参与后续浮点指令可能触发慢速微码路径；
2. 进入后续带跨槽位归约的题目（如 [Triton Puzzle 7：Long Sum](../triton-p07-long-sum/) 的 `tl.sum` 或 [Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/) 的 `tl.max`）时，越界槽位会直接参与归约，必须显式填充对应算子的数学单位元（求和填 `0.0`，取最大值填 `-float('inf')`）。从 Puzzle 2 养成显式传入 `other` 的习惯，可彻底杜绝后续归约污染缺陷。

</details>

## 常见错误与工程陷阱

在从单块过渡到多块加掩码的过程中，以下 6 类错误最具代表性：

| 陷阱类别 | 典型错误写法 | 底层根因与报错表现 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **漏写 `pid * B0`（写-写数据竞态）** | `offs = tl.arange(0, B0)` | 全部 7 个 Program 并发读写相同的 `[0..31]` 区间，构成全局内存**写-写竞态（Write-Write Race）**，且 `z[32..199]` 保持初始随机值，校验直接失败 | 先取 `pid = tl.program_id(0)`，再计算 `offs = pid * B0 + tl.arange(0, B0)` |
| **仅给 `tl.load` 加掩码而漏写 `tl.store` 掩码（越界写）** | `tl.store(z_ptr + offs, z)`（无 `mask=mask`） | `pid = 6` 会把寄存器尾部 24 个 `10.0` 强行写入 `z[200..223]`，`triton-viz` 立即报错 `Invalid Access`；真实 GPU 上会静默破坏相邻张量显存 | `tl.load` 与 `tl.store` **必须同时**传入 `mask=mask` |
| **用局部偏移而非全局偏移构造掩码（掩码失效）** | `mask = tl.arange(0, B0) < N0` | 由于 $B_0 = 32 < 200$，局部偏移 `[0..31]` 恒小于 `200`，`mask` 在全部 7 个块中退化为全 `True`，`pid = 6` 的 `[200..223]` 照常越界崩溃 | 必须先加块基址再比较：`offs = pid * B0 + tl.arange(0, B0)`，`mask = offs < N0` |
| **跨块步长写错（Stride / 字节偏移错误）** | `offs = pid * B0 * 4 + tl.arange(0, B0)` 或 `offs = pid + tl.arange(0, B0)` | 前者重复乘以 `sizeof(float32)=4` 导致地址跳跃与越界；后者块间步长仅为 1，相邻 Program 严重重叠覆盖（如 `pid=0` 写 `[0..31]`，`pid=1` 写 `[1..32]`）引发竞态 | 1D 连续张量中，块起始偏移严格为元素个数 `pid * B0`，指针加法自动完成 4 字节缩放 |
| **错用 `tl.program_id(1)` 轴编号** | `pid = tl.program_id(1)` | 评测启动网格为 `grid = (7, 1, 1)`，第 1 轴长度为 `1`，`tl.program_id(1)` 恒返回 `0`，退化为全部 7 个块重复写 `[0..31]` | 1D 切分对应网格第 0 轴，必须使用 `tl.program_id(0)` |
| **误判同步需求（寻找 `syncthreads()`）** | 在 `tl.load` 后试图插入 `tl.syncthreads()` 或担心跨块顺序 | 本题各块读写区间严格两两不交，跨 Program 无需同步；单个 Program 内部的数据依赖与 Warp 级调度由 Triton 编译器自动保证，语言本身不暴露手写 `syncthreads()` | 删除冗余同步假设；仅当多块写同一归约地址时才需 `tl.atomic_add` 或拆分两阶段核函数 |

## 工程自测题

完成本节推导与编码后，先独立思考以下 3 道问题，再展开解析核对：

<details><summary>Q1：如果把测试参数改为 nelem={"N0": 200}, B={"B0": 64}，不修改 add_mask2_kernel 的任何代码，核函数是否仍然正确？此时启动几个 Program，尾部越界槽位变成多少？</summary>

**完全正确，无需修改任何内核代码。** 这正是将块宽声明为 `B0: tl.constexpr` 而非硬编码 `32` 的工程价值：

1. **新网格规模**：$G_0 = \text{cdiv}(200, 64) = \lfloor (200 + 63) / 64 \rfloor = 4$，即 `grid = (4, 1, 1)`；
2. **各块范围**：`pid = 0` 负责 `[0..63]`，`pid = 1` 负责 `[64..127]`，`pid = 2` 负责 `[128..191]`，`pid = 3` 负责 `[192..255]`；
3. **尾部越界槽位**：总通道 $4 \times 64 = 256$，尾部越界槽位数 $T_{\text{tail}} = 256 - 200 = 56$（`pid = 3` 中仅前 8 位 `192..199` 有效，后 56 位被 `mask = offs < 200` 屏蔽）。同时 JIT 会针对 `B0 = 64` 单独缓存一份特化编译产物。

</details>

<details><summary>Q2：在 add_mask2_kernel 中，如果只给 tl.store 传 mask=mask，而给 tl.load 省略 mask，为什么在真实 GPU 上极度危险且在 triton-viz 中必然报错？</summary>

省略 `tl.load` 的掩码意味着 `pid = 6` 会向物理内存地址 `base_x + 200 * 4` 至 `base_x + 223 * 4` 发出真实读请求：

1. **在 `triton-viz` 审计器中**：`triton_viz.trace("tracer")` 独立检查每一次 `tl.load` 与 `tl.store` 的有效偏移集合，只要 `tl.load` 出现任何 $\ge N_0$ 的未屏蔽偏移，就会立即标记 `Invalid Access` 并判定测试失败。
2. **在真实 GPU 硬件上**：虽然尾部越界读出的垃圾值后续会被 `tl.store` 的 `mask` 丢弃、不会污染 `z` 的数值，但只要 `x` 恰好分配在显存页（Page）的末尾边界上，越界读会直接触发 GPU 缺页异常（`CUDA error: an illegal memory access was encountered`），导致整个 CUDA 上下文崩溃。因此读、写两侧必须同时受掩码保护。

</details>

<details><summary>Q3：为什么题目特意说明“Uses one program block axis (no for loops yet)”？什么时候才必须在核函数内部引入 for 循环？</summary>

1. **本题为何不需要 `for` 循环**：输出元素 $z_i = x_i + 10$ 之间**相互独立**（零数据依赖），每个长度为 `B0` 的分块只需一次加载与一次写回即可闭环，直接通过 1D Grid 并行发射 $G_0 = \lceil N_0 / B_0 \rceil$ 个 Program 实例即可榨干多 SM 并行度，代码最简且调度开销最低。
2. **何时需要核函数内 `for` 循环**：当输出元素依赖于一条长度远超单块容量 $B$ 的**归约维度**时——例如对长度为 $T = 200$ 的整行求总和（[Triton Puzzle 7：Long Sum](../triton-p07-long-sum/)）、求 Softmax（[Triton Puzzle 8：Long Softmax](../triton-p08-long-softmax/)）或沿矩阵乘内维 $K$ 累加点积（[Triton Puzzle 11：Matrix Multiplication](../triton-p11-matmul/)）——为了在同一个 Program 的片上寄存器中持续维护累加器而避免昂贵的跨块原子操作，才会在核函数内编写步长为 `B` 的 `for` 循环滑窗遍历长维度。

</details>

<div class="takeaway">
<div class="box-label">核心收束与下一步</div>

Triton Puzzle 2 补齐了所有实用 1D GPU 核函数的标准模板：**`pid = tl.program_id(0)` 跨块定位 → `offs = pid * B0 + tl.arange(0, B0)` 构造连续全局指针偏移 → `mask = offs < N0` 同步守卫 `tl.load` 与 `tl.store`**。此后几乎每一道 Triton 谜题的每一条维度轴，都是这一 1D 分块与掩码范式的直接组合与升维。

- **回顾上一题**：[Triton Puzzle 1：Constant Add](../triton-p01-const-add/) —— 单块精确对齐时的最小闭环与 128 字节合并访存；
- **继续下一题**：[Triton Puzzle 3：Outer Vector Add](../triton-p03-outer-add/) —— 引入二维升维广播 `[:, None]` 与 `[None, :]`，构造 2D 指针矩阵；
- **双轨对照学习**：[GPU Puzzle 3：Guards](../gpu-p03-guards/) 与 [GPU Puzzle 6：Blocks](../gpu-p06-blocks/) —— 对比 Numba CUDA 中标量分支守卫与 `blockIdx.x * blockDim.x + threadIdx.x` 的线程级写法。

</div>
