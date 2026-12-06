---
title: GPU Puzzles × Triton Puzzles 交互精学指南
---

现代深度学习系统的性能天花板，本质上取决于**片外高带宽显存（HBM）与片上高速存储（Shared Memory / SRAM / 寄存器）之间的数据搬运效率**，以及**数万个并行执行单元的指令调度与访存合并质量**。停留在 PyTorch 高层算子抽象层面很难建立对这些硬件机制的直觉。

本交互指南完整整合了 Sasha Rush 团队的两套经典内核编程题库——**CUDA 线程级 14 题**（[GPU-Puzzles](https://github.com/srush/GPU-Puzzles)，基于 Numba CUDA）与 **Triton 块级 12 题**（[Triton-Puzzles](https://github.com/srush/Triton-Puzzles)，与 Tejas Ramesh、Keren Zhou 基于 [Triton-Viz](https://github.com/Deep-Learning-Profiling-Tools/triton-viz) 联合构建），共计 **26 道从零手写内核的渐进式谜题**。你将从最基础的向量加常数一路推进至共享内存并行扫描、分块矩阵乘（Tiled GEMM）、数值稳定 Online Softmax、融合 FlashAttention 以及 W4A16（INT4）位解包量化矩阵乘。

<div class="interactive-widget" data-widget="pz-roadmap"></div>

<div class="guide-hero-grid">
<div class="guide-card accent-blue">
<div class="guide-card-title">14 题 CUDA 线程级 SIMT</div>
<p>逐线程掌控 <code>threadIdx</code>、<code>blockIdx</code>、<code>cuda.shared.array</code> 与 <code>syncthreads()</code>，直面边界守卫、竞态条件、Halo 光晕加载与显存访存次数硬指标。</p>
</div>
<div class="guide-card accent-green">
<div class="guide-card-title">12 题 Triton 块级 SPMD</div>
<p>转向以 Block（Tile）为单位的向量化编程，精通 <code>tl.program_id</code>、2D 指针广播、幂次掩码 <code>mask</code>、算子融合、手写反向核、FlashAttention 与 INT4 位解包。</p>
</div>
<div class="guide-card accent-amber">
<div class="guide-card-title">原版图解 + 交互硬件模拟器</div>
<p>完整收录 Chalk 数据流图与 Triton-Viz 访存可视化截图，配合交互式边界检查器、前缀和扫描树、分块访存计算器与 FlashAttention 递推器。</p>
</div>
<div class="guide-card accent-red">
<div class="guide-card-title">零 GPU 本地运行与验证</div>
<p>深度剖析 <code>lib.py</code> 符号追踪器、<code>NUMBA_ENABLE_CUDASIM=1</code> 与 <code>TRITON_INTERPRET=1</code> 解释器机制，无需物理显卡也能本地调试全部 26 题。</p>
</div>
</div>

## 双轨执行模型全景：CUDA 线程级 SIMT vs Triton 块级 SPMD

理解这两套题库的最佳视角，是将它们视为**同一套 GPU 硬件内存层次上的两种不同抽象粒度**：GPU 硬件由多个流多处理器（SM）组成，每个 SM 上驻留若干线程块（Thread Block / CTA），块内线程以 32 线程一组的 Warp 按 SIMT（单指令多线程）方式锁步执行，共享同一块片上 Shared Memory（SRAM）与寄存器文件，并通过合并访存访问全局 HBM。

- **GPU-Puzzles（Numba CUDA）**把控制权下放到**单个标量线程**。你编写的 `call(...)` 函数会在每个线程上独立执行一次，唯一的区别在于硬件注入的标量坐标 `cuda.threadIdx` 与 `cuda.blockIdx` 不同。你需要亲自把标量搬进共享内存、插入 `cuda.syncthreads()` 同步屏障，并手动组织规约树与分块滑窗。
- **Triton-Puzzles（OpenAI Triton）**将编程单元抬升到**整个程序块（Program Instance / Tile）**。每个 `tl.program_id(axis)` 对应一个在 SM 上执行的 Block 级 SPMD 实例，函数内部操作的是长度为 $2^k$ 的张量块（Block Pointer 与 Block Tensor）。Shared Memory 分配、Warp 级访存合并、Bank Conflict 规避与同步屏障由 Triton 编译器自动生成；开发者聚焦于**指针网格构造、越界掩码（Mask）与片上算子融合**。

![GPU-Puzzles 标志图：3×3 彩色机器人矩阵对应一个 2D Thread Block（Coord(3, 3)）内的 9 个独立 CUDA 线程，每个线程持有唯一坐标并按 SIMT 方式并行执行同一份核函数代码](/assets/images/gpu/cuda.png)

![Triton-Puzzles 标志图：Triton 的块级 load 抽象——单个 Program 实例通过一条向量化的 tl.load 指令，将多维张量中的一个连续切片（此处为 2×4 共 8 个元素）直接载入片上寄存器块](/assets/images/triton/triton_intro_c0_0.png)

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>CUDA 线程级 SIMT（GPU-Puzzles · 14 题）</h4>

- **最小编程对象**：单个标量线程（`threadIdx.x/y`），每次索引读写一个标量元素 `a[i]`。
- **并行层级**：Grid（`blockspergrid`）$\to$ Block（`threadsperblock`）$\to$ Thread。
- **片上缓存管理**：显式声明 `cuda.shared.array(TPB, numba.float32)`，并手动在读写阶段之间调用 `cuda.syncthreads()`。
- **越界保护方式**：条件分支守卫 `if i < size:`；若无守卫则触发越界访存，且绝对不能把 `syncthreads()` 放进存在线程分歧的 `if` 分支中。
- **核心训练目标**：吃透线程到内存地址的双层映射、Warp 分歧、Shared Memory 同步竞态、Halo 边界加载与 Tiled GEMM 访存压缩。

</div>
<div markdown="1" class="compare-card">
<h4>Triton 块级 SPMD（Triton-Puzzles · 12 题）</h4>

- **最小编程对象**：单个程序实例（`tl.program_id(0/1/2)`），内部一次处理形状为 $(B_0,)$ 或 $(B_1, B_0)$ 的张量块。
- **并行层级**：3D Program Grid（由 `triton.cdiv(N, B)` 向上取整确定）$\to$ 块内向量化操作（编译器自动映射为 Warp 与 Shared Memory 调度）。
- **片上缓存管理**：隐式自动管理；寄存器块与 SRAM 复用由编译器完成，开发者通过 `for` 循环分块累加和 `tl.dot` 触发 Tensor Core / 矩阵乘硬件单元。
- **越界保护方式**：向 `tl.load(ptr, mask=..., other=...)` 与 `tl.store(ptr, val, mask=...)` 传入布尔掩码张量；所有 `tl.arange` 尺寸必须为 $2$ 的幂。
- **核心训练目标**：吃透多维行主序指针偏移广播、数值稳定掩码填充值（`0.0` vs `-inf`）、算子融合前反向核、Online Softmax / FlashAttention 与 INT4 位解包。

</div>
</div>

下表从硬件映射、语法原语与性能约束 7 个维度，给出两套体系的严格对照：

| 架构维度 | GPU-Puzzles（Numba CUDA · SIMT） | Triton-Puzzles（OpenAI Triton · SPMD） |
| :--- | :--- | :--- |
| **执行粒度** | 单线程执行标量指令，一个 Block 内包含 `TPB` 个线程 | 单 Program 实例操作整个 Tile（如 $B_0=32$ 或 $16\times 16$ 块） |
| **全局坐标公式** | `i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x`（标量） | `offs = tl.program_id(0) * B0 + tl.arange(0, B0)`（1D 向量） |
| **启动网格配置** | `jitfn[blockspergrid, threadsperblock](out, *inputs, *args)` | `kernel[grid](*ptrs, **B, **nelem)`，`grid` 返回 3 元组 |
| **尺寸对齐要求** | `TPB` 为编译期常量（用于静态 Shared Memory），不强制为 $2^k$（硬件建议 32 的倍数） | `tl.arange(0, B)` 的长度 `B` **必须为 $2$ 的幂**（如 16、32、64） |
| **越界防线** | 标量控制流 `if i < size:` 拦截非法读写 | 向量化谓词 `mask = offs < N0` + 填充值 `other=0.0` 或 `-float('inf')` |
| **片上共享与同步** | 显式 `cuda.shared.array(...)` + 显式 `cuda.syncthreads()` | 编译器自动管理 Shared Memory 分配、流水线与块内屏障同步 |
| **矩阵乘原语** | 线程级标量 `for k in range(TPB): acc += a_s[li, k] * b_s[k, lj]` | 块级原语 `tl.dot(a_block, b_block)`（要求块边长 $\ge 16$） |
| **本地教学可视化** | `lib.py`（符号追踪 + Chalk SVG 数据流图 + 每线程访存计分表） | `TRITON_INTERPRET=1` + `triton_viz`（3D 张量读蓝/写橙交互浏览器） |

<div markdown="1" class="formula-card">
<div class="box-label">核心映射公式：从 CUDA 标量线程索引到 Triton 向量块指针</div>

在 1D 分块（总长度 $N_0$，每块宽度 $B_0$）场景下，CUDA 线程级写法与 Triton 块级写法在数学上覆盖完全相同的全局索引集合，只是将块内循环/并行维度向量化：

$$\text{CUDA 标量线程：}\quad i = \text{blockIdx}.x \cdot \text{blockDim}.x + \text{threadIdx}.x, \quad \text{guard: } i < N_0$$

$$\text{Triton 块级向量：}\quad \mathbf{offs} = \text{pid}_0 \cdot B_0 + [0, 1, \dots, B_0 - 1], \quad \text{mask: } \mathbf{offs} < N_0$$

推广到 2D 行主序张量（形状 $N_1 \times N_0$，行步长 $\text{stride}_1 = N_0$，列步长 $\text{stride}_0 = 1$）：

$$\mathbf{ptr}_{2\text{D}} = \text{base\_ptr} + \mathbf{offs}_1[:, \text{None}] \cdot N_0 + \mathbf{offs}_0[\text{None}, :], \quad \mathbf{mask}_{2\text{D}} = (\mathbf{offs}_1[:, \text{None}] < N_1) \land (\mathbf{offs}_0[\text{None}, :] < N_0)$$

注意 Triton-Puzzles 中的维度命名约定：按 PyTorch 内存最内层到最外层（从右到左），`N0 / B0` 通常对应列维（最内层连续维度），`N1 / B1` 对应行维，`N2 / B2` 对应 Batch 维（在具体题目的 `spec` 中会明确标出）。
</div>

## 零 GPU 本地运行与可视化调试引擎深度剖析

这两套题库之所以极具教学穿透力，核心在于它们都内置了**无需物理 NVIDIA GPU 即可运行的本地执行与可视化验证引擎**。在进入具体题目之前，先彻底看清底层测试框架的工作机制，能帮你瞬间读懂所有报错与可视化图表。

### GPU-Puzzles 引擎解剖：`upstream-gpu/lib.py` 的符号追踪与 Chalk 绘图

在 `GPU-Puzzles` 中，每一道题都要求你编写一个高阶工厂函数 `def xxx_test(cuda): def call(...): ... return call`，而不是直接写死的 `@numba.cuda.jit`。原因在 `upstream-gpu/lib.py` 的 `CudaProblem` 类中一目了然——**同一份内核代码会被注入两种截然不同的 `cuda` 对象，实现“双模运行”**：

1. **真实 GPU 数值校验模式（`problem.check()` $\to$ `run_cuda()`）**：
   将真正的 `numba.cuda` 传入工厂函数，经 `numba.cuda.jit(fn)` 编译后按 `[blockspergrid.tuple(), threadsperblock.tuple()]` 启动内核，再用 `np.testing.assert_allclose(x, y)` 与 NumPy 参考规范 `spec(*self.inputs)` 比对数值。
2. **纯 CPU 符号执行与可视化追踪模式（`problem.show()` $\to$ `run_python()`）**：
   完全不需要 GPU！`run_python()` 在纯 Python 中用双重循环枚举所有 Block 和 Thread：
   ```python
   for _, block in self.blockspergrid.enumerate():
       for tt, pos in self.threadsperblock.enumerate():
           # 将 NumPy 输入/输出包装为符号表 Table("a", inp), Table("out", self.out)
           c = Cuda(block, self.threadsperblock, pos)
           fn(c)(out, *a, *self.args)
           c.finish()
   ```

`lib.py` 的符号追踪器包含四个精巧的设计细节，直接决定了你在写题时会遇到哪些报错和指标：

- **`Coord(x, y)` 枚举顺序**：`Coord.enumerate()` 外层遍历 `i in range(self.y)`、内层遍历 `j in range(self.x)`，依次生成 `Coord(j, i)` 及递增颜色编号 `tt`（对应图顶部的彩色机器人图标序列）。
- **`Table`、`Scalar` 与 `ScalarHistory` 算符重载**：
  - 每次读取 `a[idx]` 时，`Table.__getitem__` 先检查维度数量和上界，再返回一个记录来源坐标的符号对象 `Scalar(("a", *index))`。
  - 当你执行 `+` 或 `*` 时，`Scalar` 重载 `__add__` / `__mul__` 生成 `ScalarHistory`，把所有参与运算的源 `Scalar` 收集到 `inputs` 列表中（注意：与 Python 标量常数运算如 `a[i] + 10` 只会保留源 `Scalar`，不计入额外访存）。
  - 当你写入 `out[idx] = val` 或 `shared[li] = val` 时，`Table.__setitem__` 将 `(index, ScalarHistory)` 追加到该表的 `incoming` 列表；如果是写入字面常数（如 `shared[li] = 0`），`if isinstance(val, (float, int)): return` 会直接忽略连线记录。
- **`Shared`、`RefList` 与 `Cuda.syncthreads()` 的时间片快照机制**：
  - 调用 `cuda.shared.array(size, dtype)` 时，框架创建 `Table("S0", zeros)` 并包进 `RefList`。
  - 每次调用 `cuda.syncthreads()`，框架把上一阶段累积的 `incoming` 归档，并**新建一张带撇号的新表** `Table("S0'", array)` 追加到 `RefList.refs` 末尾！
  - 这就是为什么在 Chalk 生成的 SVG 数据流图中，每次 `syncthreads()` 之后共享内存都会多出一列（`S0'`、`S0''`……），并且 `draw_base` 只绘制 `range(1, c.rounds())` 的已同步表——如果你写入了 `shared` 却忘了调用 `cuda.syncthreads()`，`c.rounds()` 仍为 1，连线函数 `myconnect` 找不到目标图元，就会立刻抛出标志性断言错误：
    ```text
    AssertionError: ('S0', 0): You may be reading/writing from an un'synced array
    ```
- **访存计分表 `score(results)`**：
  `problem.show()` 在绘图前会扫描 Block `(0, 0)` 中每个线程记录的所有 `incoming` 边，统计**单线程最大访存次数（Max Per Thread）**：
  - 写入 `out` 计入 `Global Writes`，写入 `S*` 计入 `Shared Writes`；
  - 读取来源名以 `"S"` 开头计入 `Shared Reads`，否则计入 `Global Reads`。
  - 题目中的硬性优化目标（如 Pooling 的“1 次 Global Read”、Dot Product / 1D Conv 的“2 次 Global Read”、MatMul 硬测的“6 次 Global Read”）正是由此指标量化检验的！

<div markdown="1" class="intuition-box">
<div class="box-label">无 GPU 本地运行 GPU-Puzzles 技巧：NUMBA_ENABLE_CUDASIM=1</div>

`problem.show()` 本身就是纯 Python 运行，在任何 CPU 机器（包括 macOS / 无显卡笔记本）上都能直接输出计分表和 Chalk 向量图。而如果你想在没有 NVIDIA GPU 的电脑上也通过 `problem.check()` 的数值校验，只需在启动 Python / Jupyter 之前设置 Numba 官方 CUDA 模拟器环境变量：

```bash
export NUMBA_ENABLE_CUDASIM=1
python your_gpu_puzzles.py
```

开启后，`numba.cuda.jit` 会在 CPU 上用多线程真实模拟所有 Block、Shared Memory 与 `cuda.syncthreads()` 语义（注意：该环境变量必须在 `import numba` 之前生效，且模拟器仅用于小尺寸教学校验，执行速度远慢于真实 GPU）。
</div>

### Triton-Puzzles 引擎解剖：`TRITON_INTERPRET=1` 解释器与 `triton_viz` 可视化

`Triton-Puzzles` 的一大设计亮点是**全程不依赖物理 GPU**：它直接运行在 Triton 的 CPU 解释器模式（`TRITON_INTERPRET=1`）之上，并结合 `triton_viz` 拦截内核中的每一次 `tl.load` 与 `tl.store` 操作，同时完成**数值正确性校验、越界访问审计与 3D 交互可视化**。

来看官方 Notebook Cell 3 中核心测试脚手架 `test(...)` 的完整数据流：

```python
def test(puzzle, puzzle_spec, nelem={}, B={"B0": 32}, viz=True):
    # 1. 自动补全缺省块大小（N1 -> B1=32, N2 -> B2=32）
    B = dict(B)
    if "N1" in nelem and "B1" not in B:
        B["B1"] = 32
    if "N2" in nelem and "B2" not in B:
        B["B2"] = 32

    # 2. 通过 inspect + jaxtyping 类型标注自动推导每个输入张量与输出 z_ptr 的形状和 dtype
    signature = inspect.signature(puzzle_spec)
    # Float32 -> torch.rand(*shape) - 0.5；Int32 -> torch.randint(-100000, 100000, shape)

    # 3. 构造 3D Program Grid（每个维度使用 triton.cdiv 向上取整）
    grid = lambda meta: (
        triton.cdiv(nelem["N0"], meta["B0"]),
        triton.cdiv(nelem.get("N1", 1), meta.get("B1", 1)),
        triton.cdiv(nelem.get("N2", 1), meta.get("B2", 1)),
    )

    # 4. 在 triton_viz 追踪器下执行内核并校验结果与非法越界访问
    triton_viz.trace("tracer")(puzzle)[grid](*tt_args, **B, **nelem)
    match = torch.allclose(z, puzzle_spec(*tt_args[:-1]), rtol=1e-3, atol=1e-3)
```

这里的 `grid` 计算公式是理解后续全部 12 道 Triton 谜题的基石：

$$\text{grid}_d = \left\lceil \frac{N_d}{B_d} \right\rceil = \text{triton.cdiv}(N_d, B_d) = \frac{N_d + B_d - 1}{B_d} \quad (d \in \{0, 1, 2\})$$

在正式进入 Puzzle 1 前，原版教材（Cells 4–11）用 4 个极简热身内核示范了 Triton 的核心内存原语与 `triton_viz` 的界面读法：

#### 热身 1：1D 掩码加载 `tl.load` 与 `triton_viz` 隧道启动

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(x_ptr):
    range = tl.arange(0, 8)
    # 在 TRITON_INTERPRET=1 解释器模式下可以直接使用 Python print 调试！
    print(range)
    x = tl.load(x_ptr + range, range < 5, 0)
    print(x)

demo[(1, 1, 1)](torch.ones(4, 3))
triton_viz_launch()
```

注意两点硬件语义：
1. **所有 Triton 块维度都必须是 $2$ 的幂**（例如这里用 `tl.arange(0, 8)` 而不能用 `tl.arange(0, 5)`），因此必须传入掩码 `mask = range < 5` 与填充值 `other = 0`，将后 3 个越界槽位安全屏蔽并填 `0`，终端打印结果正是 `[1. 1. 1. 1. 1. 0. 0. 0.]`。
2. `x_ptr` 指向的是底层的 1D 线性存储地址。对于形状为 `(4, 3)` 的行主序（Row-Major）PyTorch 张量，连续偏移 `0..4` 会依次跨越第 0 行的 3 个元素与第 1 行的前 2 个元素。

![triton-viz 在 Colab 终端中的启动日志：顶部清晰打印了 Triton 解释器内的 range 与掩码加载后的 x 数值，红框标出需要点击访问的 Cloudflare tunnel URL（本地运行可改用 triton_viz.launch(share=False) 访问 127.0.0.1:8000）](/assets/images/triton/triton_introduction_c4_0.png)

![triton-viz Kernel Explorer 对 1D tl.load 的 3D 访存可视化：输入张量形状为 4×3（A: 4, B: 3），蓝色立方体代表被 mask = range < 5 实际读取的前 5 个行主序元素，灰色代表被掩码屏蔽未读取的元素；左侧面板可切换 Program ID 滑块并高亮对应代码行](/assets/images/triton/triton_introduction_c4_1.png)

#### 热身 2：利用广播构造 2D 指针网格与双维掩码

要读取 2D 子块（例如从 `4×4` 矩阵读取前 `4×3` 区域），先构造列向量 `i_range`（形状 $8\times 1$）与行向量 `j_range`（形状 $1\times 4$），再乘以行步长 `4` 相加得到 $8\times 4$ 的指针偏移矩阵，并用按位与 `&` 组合双维掩码：

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(x_ptr):
    i_range = tl.arange(0, 8)[:, None]
    j_range = tl.arange(0, 4)[None, :]
    range = i_range * 4 + j_range
    print(range)
    x = tl.load(x_ptr + range, (i_range < 4) & (j_range < 3), 0)
    print(x)

demo[(1, 1, 1)](torch.ones(4, 4))
```

#### 热身 3：1D 掩码写回 `tl.store`（在 `triton-viz` 中高亮为橙色）

`tl.store(ptr, value, mask)` 的参数顺序与 `tl.load` 对称（注意第 2 个参数是要写入的值，第 3 个参数才是 `mask`）。在 `triton-viz` 中，**读操作（Load）用蓝色表示，写操作（Store）用橙色表示**：

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(z_ptr):
    range = tl.arange(0, 8)
    z = tl.store(z_ptr + range, 10, range < 5)

z = torch.ones(4, 3)
demo[(1, 1, 1)](z)
print(z)
```

![triton-viz Kernel Explorer 对 tl.store(z_ptr + range, 10, range < 5) 的可视化：4×3 张量中前 5 个被实际写入数值 10 的元素高亮为橙色，其余 7 个受掩码保护保持原值 1 的元素为灰色](/assets/images/triton/triton_introduction_c8_0.png)

#### 热身 4：使用 `tl.program_id(0)` 跨多个 Program Block 并行切片

单个 Block 能加载的元素数量受限于片上寄存器与 SRAM 容量。处理更大张量（如 `2×4×4` 共 32 个元素）时，需启动多个 Program 实例（如 `grid=(3, 1, 1)`），每个实例根据 `pid = tl.program_id(0)` 计算各自的基址偏移 `pid * 8`：

```python
@triton_viz.trace("tracer")
@triton.jit
def demo(x_ptr):
    pid = tl.program_id(0)
    range = tl.arange(0, 8) + pid * 8
    x = tl.load(x_ptr + range, range < 20)
    print("Print for each", pid, x)

x = torch.ones(2, 4, 4)
demo[(3, 1, 1)](x)
```

此时 `pid=0` 负责 `[0..7]`，`pid=1` 负责 `[8..15]`，`pid=2` 负责 `[16..19]`（后 4 位被 `range < 20` 屏蔽）。在 `triton-viz` 左侧的 `Program IDs` 面板拖动 `X` 滑块，即可逐个检查每个 Block 的内存访问足迹。

<div markdown="1" class="formula-card">
<div class="box-label">本地一键环境准备（无 GPU 亦可完整运行）</div>

```bash
# 1. GPU-Puzzles 本地配置（使用 Numba CPU CUDA 模拟器跑通 check()，show() 本身纯 Python）
pip install numba numpy colour git+https://github.com/danoneata/chalk@srush-patch-1
export NUMBA_ENABLE_CUDASIM=1

# 2. Triton-Puzzles 本地配置（强制开启 Triton CPU 解释器 + 本地 Flask 可视化）
pip install torch triton jaxtyping git+https://github.com/Deep-Learning-Profiling-Tools/triton-viz
export TRITON_INTERPRET=1
# 本地运行可视化时，将 Notebook 中的 triton_viz.launch(share=True) 改为 triton_viz.launch(share=False)
```
</div>

## 26 题双轨完整课程大纲与章节直达索引

下表汇总了全部 **14 道 GPU Puzzles** 与 **12 道 Triton Puzzles** 的精确题号、函数入口、张量规格、核心硬件/算法考点以及对应精讲章节的直达链接。建议初学者按顺序先通关 GPU P1–P14 建立底层硬件直觉，再进入 Triton P1–P12 体会块级抽象的表达力与高性能算子工程；也可以对照同一算法（如 1D/2D 卷积、归约求和、分块矩阵乘）双轨互参。

### 轨道 A：GPU Puzzles（CUDA 线程级 SIMT · 14 题）

| 题号 | 题目名称 | 核心函数与测试规格 | 核心硬件与算法考点 | 对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU P1** | Map | `map_test` · $N=4$，`TPB=(4,1)` | 单块 1D `cuda.threadIdx.x` 线程索引与标量映射 | [Part 1 · 线程与越界](gpu-p1-p4-threads/) |
| **GPU P2** | Zip | `zip_test` · $N=4$，`TPB=(4,1)` | 双输入张量 `a, b` 逐位置对齐读取与写入 | [Part 1 · 线程与越界](gpu-p1-p4-threads/) |
| **GPU P3** | Guards | `map_guard_test` · $N=4$，`TPB=(8,1)` | 线程数大于元素数时的边界守卫 `if local_i < size` | [Part 1 · 线程与越界](gpu-p1-p4-threads/) |
| **GPU P4** | Map 2D | `map_2D_test` · $2\times 2$，`TPB=(3,3)` | 2D 线程索引 `threadIdx.x/y` 与双维联合越界守卫 | [Part 1 · 线程与越界](gpu-p1-p4-threads/) |
| **GPU P5** | Broadcast | `broadcast_test` · `a:(2,1), b:(1,2)`，`TPB=(3,3)` | 2D 线程网格实现列向量与行向量外积广播相加 | [Part 2 · 广播与分块](gpu-p5-p7-blocks/) |
| **GPU P6** | Blocks | `map_block_test` · $N=9$，`Grid=(3,1), TPB=(4,1)` | 1D 二级全局坐标 `blockIdx.x * blockDim.x + threadIdx.x` | [Part 2 · 广播与分块](gpu-p5-p7-blocks/) |
| **GPU P7** | Blocks 2D | `map_block2D_test` · $5\times 5$，`Grid=(2,2), TPB=(3,3)` | 2D Grid × 2D Block 全局坐标映射与尾部块越界裁剪 | [Part 2 · 广播与分块](gpu-p5-p7-blocks/) |
| **GPU P8** | Shared | `shared_test` · $N=8$，`Grid=(2,1), TPB=(4,1)` | `cuda.shared.array(TPB, float32)` 静态分配与 `syncthreads()` | [Part 3 · 共享内存归约](gpu-p8-p10-shared/) |
| **GPU P9** | Pooling | `pool_test` · $N=8$，`TPB=(8,1)` | 3 元素滑动窗口求和，每线程严格 1 次 Global Read | [Part 3 · 共享内存归约](gpu-p8-p10-shared/) |
| **GPU P10** | Dot Product | `dot_test` · $N=8$，`TPB=(8,1)` | 共享内存逐元素乘积缓存与单线程汇聚（2 读 1 写） | [Part 3 · 共享内存归约](gpu-p8-p10-shared/) |
| **GPU P11** | 1D Convolution | `conv_test` · Test1 `6/3`，Test2 `15/4`，`TPB=8` | 共享内存 Halo 光晕区跨块预加载与卷积核缓存（2 读 1 写） | [Part 4 · 卷积与前缀和](gpu-p11-p12-conv-scan/) |
| **GPU P12** | Prefix Sum | `sum_test` · Test1 `N=8`，Test2 `N=15`，`TPB=8` | 共享内存 $O(\log \text{TPB})$ 并行扫描树与防死锁屏障放置 | [Part 4 · 卷积与前缀和](gpu-p11-p12-conv-scan/) |
| **GPU P13** | Axis Sum | `axis_sum_test` · `BATCH=4, SIZE=6`，`Grid=(1,4), TPB=(8,1)` | 沿 `blockIdx.y` 批次并行 + 块内树形规约与越界零填充 | [Part 5 · 轴归约与矩阵乘](gpu-p13-p14-axis-matmul/) |
| **GPU P14** | Matrix Multiply | `mm_oneblock_test` · Test1 `2×2`，Test2 `8×8`，`TPB=3` | 2D 分块滑窗 GEMM、双 `syncthreads()` 与 6 次 Global Read 极限 | [Part 5 · 轴归约与矩阵乘](gpu-p13-p14-axis-matmul/) |

### 轨道 B：Triton Puzzles（Block 级 SPMD · 12 题）

| 题号 | 题目名称 | 核心函数与测试规格 | 核心硬件与算法考点 | 对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **Triton P1** | Constant Add | `add_kernel` · `N0=32, B0=32` | 单 Block `tl.arange`、`tl.load` 与 `tl.store` 基本流水 | [Part 6 · 块级寻址](triton-p1-p4-blocks/) |
| **Triton P2** | Constant Add Block | `add_mask2_kernel` · `N0=200, B0=32` | 1D `tl.program_id(0)` 切块与 `mask = offs < N0` 尾部防越界 | [Part 6 · 块级寻址](triton-p1-p4-blocks/) |
| **Triton P3** | Outer Vector Add | `add_vec_kernel` · `N0=32, N1=32` | 2D 广播 `x[None,:] + y[:,None]` 与行主序偏移 `j*N0 + i` | [Part 6 · 块级寻址](triton-p1-p4-blocks/) |
| **Triton P4** | Outer Vector Add Block | `add_vec_block_kernel` · `N0=100, N1=90` | 双轴 `program_id(0/1)` 分块与 2D 联合掩码 `&` 构造 | [Part 6 · 块级寻址](triton-p1-p4-blocks/) |
| **Triton P5** | Fused Outer Multiplication | `mul_relu_block_kernel` · `N0=100, N1=90` | 外积乘与 `tl.where(val > 0, val, 0)` 片上 ReLU 算子融合 | [Part 7 · 融合与反向](triton-p5-p6-fused-bwd/) |
| **Triton P6** | Fused Outer Mul - Backwards | `mul_relu_block_back_kernel` · `x:(90,100), y:(90), dz:(90,100)` | 链式法则手写融合反向核：按前向符号门控梯度 `dx` | [Part 7 · 融合与反向](triton-p5-p6-fused-bwd/) |
| **Triton P7** | Long Sum | `sum_kernel` · `x:(4,200)`，`B0=1, B1=32, T=200` | 沿超长序列维 `T` 的分块 `for` 循环与 `tl.sum` 片上累加 | [Part 8 · 长规约与 Softmax](triton-p7-p8-sum-softmax/) |
| **Triton P8** | Long Softmax | `softmax_kernel` · `x:(4,200)`，`B0=1, B1=32, T=200` | 数值稳定减最大值、`tl.exp2` 换底与 2-Pass Online Softmax | [Part 8 · 长规约与 Softmax](triton-p7-p8-sum-softmax/) |
| **Triton P9** | Simple FlashAttention | `flashatt_kernel` · `q,k,v:(200,)`，`B0=64, T=200` | 单循环 Online Softmax 递推重缩放、免写回 $O(T^2)$ 注意力矩阵 | [Part 9 · FlashAttention](triton-p9-flashattn/) |
| **Triton P10** | Two Dimensional Convolution | `conv2d_kernel` · `x:(4,8,8), k:(4,4)`，`B0=1` | 2D 滑窗四维/二维偏移构造、越界零填充掩码与卷积核广播 | [Part 10 · 2D 卷积核](triton-p10-conv2d/) |
| **Triton P11** | Matrix Multiplication | `dot_kernel` · `x,y:(4,32,32)`，`B0=B1=B_MID=16, B2=1` | 3D 批处理 Grid、沿 `MID` 维分块循环与 `tl.dot` 矩阵乘累加 | [Part 11 · MatMul 与量化](triton-p11-p12-matmul-quant/) |
| **Triton P12** | Quantized Matrix Mult | `quant_dot_kernel` · `W:int32(32,8), act:(64,32)`，`FPINT=8, GROUP=8` | INT4 位打包解包（`>>` 与 `& 0xF`）、分组反量化与融合 GEMM | [Part 11 · MatMul 与量化](triton-p11-p12-matmul-quant/) |

## 入门方向自检（Orientation Checks）

在正式开始写第一行内核之前，花两分钟检验自己是否已经建立起 CUDA 与 Triton 执行模型的关键心智边界：

{% details 自检 1：处理长度 N0=200、块大小 B0=32 的 1D 张量时，CUDA 与 Triton 各自需要启动多少个 Block？为什么二者都不能省略越界检查？ %}

1. **Block 数量完全相同**：向上取整 $\lceil 200 / 32 \rceil = 7$ 个 Block（`triton.cdiv(200, 32) == 7`），共覆盖 $7 \times 32 = 224$ 个槽位。
2. **尾部越界槽位**：前 6 个 Block（索引 `0..191`）完全在有效范围内；第 7 个 Block（`blockIdx.x == 6` / `pid_0 == 6`）覆盖全局索引 `192..223`，其中 `200..223` 共 **24 个槽位超出数组边界**。
3. **两套框架的防越界手段**：
   - 在 **CUDA（GPU-Puzzles）** 中，必须用标量条件守卫 `if i < size:` 阻止 `threadIdx.x >= 8` 的 24 个线程访问 `a[i]` 与 `out[i]`；且若后续还要调用 `cuda.syncthreads()`，**绝对不能把 `syncthreads()` 放进该 `if` 分支里**，否则被跳过的线程永远无法到达屏障，在真实 GPU 上造成整个 Block 死锁。
   - 在 **Triton（Triton-Puzzles）** 中，由于 `tl.arange(0, 32)` 长度固定为 2 的幂，无法把第 7 个 Block 缩小为 8 个元素，必须通过 `mask = offs < N0` 传给 `tl.load(..., mask=mask, other=...)` 和 `tl.store(..., mask=mask)`。更重要的是：**`other` 必须选对该算子的数学单位元**——做求和/卷积/矩阵乘时填 `0.0`，而做 Softmax 求最大值时必须填 `-float('inf')`（否则全负数输入下的 `0.0` 会污染 `tl.max`！）。

{% enddetails %}

{% details 自检 2：在无 GPU 调试中，为什么 lib.py 能抓出漏写 syncthreads()，而 triton_viz 能抓出无效内存访问与维度错误？ %}

1. **`lib.py` 的符号时间片机制**：
   `lib.py` 并非直接做数值计算，而是把共享内存 `shared` 包装为版本化的 `RefList`。线程写入的是当前表 `S0`，而绘图函数 `draw_base` 只渲染经过 `cuda.syncthreads()` 推进版本后的 `S0', S0'', ...`。如果某个线程往共享内存写入后没有调用 `syncthreads()`，直接去读或结束核函数，目标表 `S0` 不在已同步图元集合中，`myconnect` 会立即抛出 `You may be reading/writing from an un'synced array` 断言错误，同时 `Table.__getitem__ / __setitem__` 会校验下标维度与上界。
2. **`TRITON_INTERPRET=1` + `triton_viz` 的追踪拦截机制**：
   `triton_viz.trace("tracer")` 在解释器逐个 Program 实例执行时，对每一次 `tl.load` 与 `tl.store` 计算实际生效（`mask == True`）的字节地址集合，并与底层 PyTorch 张量的合法内存区间比对。若漏写 `mask` 或行主序步长（如把 `j * N0 + i` 写反为 `j * N1 + i`）导致任意有效掩码位落在张量边界外，`triton_viz` 会立即将其标记为 `Invalid Access` 并在 3D 视图中暴露错位的蓝/橙块。此外，解释器模式还允许直接在内核内使用 `print(...)` 实时打印任意块的偏移量、掩码和中间张量值。

{% enddetails %}

<div markdown="1" class="next-section">
下一章：[Part 1 · GPU Puzzles 1–4：Map、Zip、Guards 与 2D 线程索引 →](gpu-p1-p4-threads/)
</div>
