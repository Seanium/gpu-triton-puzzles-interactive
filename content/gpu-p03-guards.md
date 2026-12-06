---
title: GPU Puzzle 3：Guards（越界保护与 Warp 掩码）
---

在 [GPU Puzzle 1：Map](../gpu-p01-map/) 与 [GPU Puzzle 2：Zip](../gpu-p02-zip/) 中，启动的线程总数恰好等于张量长度（$T = N = 4$），每条线程与每个数组槽位严格一一对应。真实 GPU 核函数几乎不可能满足这种理想对齐——当启动线程数大于有效元素数（$T > N$）时，多余线程若直接按 `threadIdx.x` 访问全局显存，会立刻触发越界读写。本节通过 **Guard（边界守卫）** 建立 CUDA 线程级越界防护的标准范式，并深入剖析其在 GPU 硬件 Warp 中的谓词掩码执行机制。

## 题目规格与原始数据流图

上游题目要求如下（对应 `GPU_puzzlers.ipynb` Cell 20）：

> **Puzzle 3 - Guards**：实现一个 GPU 核函数，将输入向量 `a` 的每个位置加 `10` 并写入输出向量 `out`。当前启动的线程数多于数组元素位置数。

与 Puzzle 1 相同，本题复用参考规范 `map_spec(a) = a + 10`，但启动配置改为 **8 条线程处理 4 个元素**，同时额外向核函数传入标量参数 `size`。完整张量形状、参数与网格配置如下表所示：

| 项目 | 变量 / 配置 | 形状与取值 | 说明 |
| :--- | :--- | :--- | :--- |
| **输入张量** | `a` | `(4,)`，`[0, 1, 2, 3]` | `np.arange(SIZE)`，1D 全局显存输入向量 |
| **输出张量** | `out` | `(4,)`，初始全 `0.0` | 目标输出为 `[10., 11., 12., 13.]` |
| **长度参数** | `size` | 标量 `4`（来自 `args=[SIZE]`） | 显式传入有效元素总数 $N$，用于边界比较 |
| **网格配置** | `blockspergrid` | `Coord(1, 1)`（默认值） | 共启动 $1 \times 1 = 1$ 个 Thread Block |
| **块内线程** | `threadsperblock` | `Coord(8, 1)` | 沿 $x$ 维启动 $8$ 条线程，满足 $T = 8 > N = 4$ |
| **目标访存指标** | `Score (Max Per Thread)` | Global Reads `1` / Global Writes `1` | 活跃线程读 1 次、写 1 次；冗余线程 0 读写；Shared 读写均为 `0` |

![GPU Puzzle 3（Guard）初始数据流图：顶部 8 个彩色机器人对应 threadsperblock=Coord(8, 1) 启动的 8 条 CUDA 线程（threadIdx.x = 0..7），下方 Block 0 0 内输入向量 a 与输出向量 out 各自仅有 4 个合法元素槽位（SIZE = 4）](/assets/images/gpu/gpu_puzzle_3_guards_c21_1.svg)

观察原版 Chalk 数据流图即可直接看出本题的核心矛盾：顶部有 **8 个线程机器人**（`local_i = 0, 1, ..., 7`），而下方 `Block 0 0` 中数组 `a` 和 `out` 各自只有 **4 个方格**（索引 `0, 1, 2, 3`）。只有前 4 条线程拥有合法的数据槽位，后 4 条线程必须被边界守卫拦下，不产生任何读写连线。

## 初始代码与测试框架

上游 Notebook（Cell 21 与 Cell 22，复用 Cell 14 的 `map_spec`）给出的完整初始代码与验证入口如下：

```python
# 复用自 Puzzle 1（Cell 14）的参考规范
def map_spec(a):
    return a + 10


# Cell 21：初始核函数框架与可视化追踪
def map_guard_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 2 lines)

    return call


SIZE = 4
out = np.zeros((SIZE,))
a = np.arange(SIZE)
problem = CudaProblem(
    "Guard",
    map_guard_test,
    [a],
    out,
    [SIZE],
    threadsperblock=Coord(8, 1),
    spec=map_spec,
)
problem.show()
```

```python
# Cell 22：在 Numba CUDA 上执行数值校验
problem.check()
```

注意测试框架中两个关键接口细节：

1. **显式传递长度参数 `size`**：`CudaProblem` 的第 5 个位置参数 `args=[SIZE]` 会在调用核函数时通过 `*self.args` 展开，依次绑定到 `call(out, a, size)` 的末尾参数。在底层 C++ CUDA 中，设备端拿到的只是裸指针（如 `float* a`），本身不包含数组长度元数据；本题也沿用这一硬件约束，要求核函数必须读取显式传入的 `size`，而不是依赖 Python/NumPy 对象属性。
2. **双模运行中的越界检测差异**：执行 `problem.show()` 时，`lib.py` 通过纯 Python 循环枚举全部 8 条线程，并在 `Table.__getitem__` 与 `Table.__setitem__` 中显式检查 `if index[0] >= self.size[0]: assert False, "bad size"`。只要有任意一条线程（例如 `local_i = 4`）尝试读取 `a[4]` 或写入 `out[4]`，符号追踪器会立刻抛出断言错误并中止绘图。

## 第一性原理推导：为什么线程数必然大于元素数

在真实 GPU 编程中，线程总数大于数组长度不是刻意制造的边界特例，而是 **固定块大小启动** 与 **Warp 硬件调度粒度** 共同导致的必然结果。

<div class="formula-card">
<div class="box-label">数学推导：向上取整分块网格与冗余线程上界</div>

设待处理的一维张量长度为 $N \in \mathbb{Z}^+$，每个线程块（Thread Block）包含的固定线程数为 $B = \text{blockDim}.x$（工程上通常取 Warp 大小 $W = 32$ 的整数倍，如 $128$、$256$ 或 $512$）。为确保全部 $N$ 个元素均被覆盖，启动的线程块数量 $G = \text{gridDim}.x$ 必须满足向上取整关系：

$$G = \left\lceil \frac{N}{B} \right\rceil = \left\lfloor \frac{N + B - 1}{B} \right\rfloor$$

由此启动的总线程数为：

$$T_{\text{total}} = G \cdot B = \left\lceil \frac{N}{B} \right\rceil \cdot B \ge N$$

由于向上取整满足不等式 $\frac{N}{B} \le \left\lceil \frac{N}{B} \right\rceil < \frac{N}{B} + 1$，两边同乘 $B$ 得：

$$N \le T_{\text{total}} < N + B$$

移项即得超出有效范围的**冗余线程数**（Tail / Excess Threads）精确边界：

$$T_{\text{excess}} = T_{\text{total}} - N = \begin{cases} 0, & \text{当 } B \mid N \text{（整除）} \\ B - (N \bmod B), & \text{当 } B \nmid N \text{（非整除）} \end{cases} \in [0,\; B - 1]$$

代入 Puzzle 3 的单块参数（$N = 4$，$B = 8$）：

$$G = \left\lceil \frac{4}{8} \right\rceil = 1, \qquad T_{\text{total}} = 1 \times 8 = 8, \qquad T_{\text{excess}} = 8 - 4 = 4$$

这 $4$ 条冗余线程恰好对应最后一个（也是唯一一个）线程块尾部的局部索引 $\{4, 5, 6, 7\}$。在后续多块题目（[GPU Puzzle 6：Blocks](../gpu-p06-blocks/)）中，这一推导无需任何修改，只需将局部坐标 `local_i` 替换为全局坐标 `i = blockIdx.x * blockDim.x + threadIdx.x`。

</div>

### 索引定义域与 Guard 谓词

把启动线程的索引集合记为 $\mathcal{T}$，输入输出张量的合法地址集合记为 $\mathcal{D}$：

$$\mathcal{T} = \{0, 1, \dots, \text{blockDim}.x - 1\} = \{0, 1, 2, 3, 4, 5, 6, 7\}$$

$$\mathcal{D} = \{0, 1, \dots, \text{size} - 1\} = \{0, 1, 2, 3\}$$

因为硬件注入的线程坐标 `cuda.threadIdx.x` 恒为非负整数（$\text{local\_i} \ge 0$），判断线程坐标是否落在合法内存域 $\mathcal{D}$ 内的充要条件化简为单一上界谓词：

$$\text{local\_i} \in \mathcal{D} \iff 0 \le \text{local\_i} < \text{size} \iff \text{local\_i} < \text{size}$$

因此，每条线程 $t = \text{local\_i}$ 的分段执行语义为：

$$\text{Action}(t) = \begin{cases} \text{out}[t] \leftarrow a[t] + 10, & 0 \le t < \text{size} \\ \text{空操作（Guard 屏蔽，零全局访存）}, & \text{size} \le t < \text{blockDim}.x \end{cases}$$

将 `SIZE = 4`、`threadsperblock = Coord(8, 1)` 展开为逐线程执行追踪表：

| 线程号 `local_i` | 条件 `local_i < 4` | 全局读取 `a[local_i]` | 全局写入 `out[local_i]` | 写入数值 | 硬件执行状态 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0` | `True` | 读 `a[0] = 0` | 写 `out[0]` | `10` | 活跃（Active Lane） |
| `1` | `True` | 读 `a[1] = 1` | 写 `out[1]` | `11` | 活跃（Active Lane） |
| `2` | `True` | 读 `a[2] = 2` | 写 `out[2]` | `12` | 活跃（Active Lane） |
| `3` | `True` | 读 `a[3] = 3` | 写 `out[3]` | `13` | 活跃（Active Lane） |
| `4` | `False` | 无 | 无 | — | 屏蔽（Masked / Guarded） |
| `5` | `False` | 无 | 无 | — | 屏蔽（Masked / Guarded） |
| `6` | `False` | 无 | 无 | — | 屏蔽（Masked / Guarded） |
| `7` | `False` | 无 | 无 | — | 屏蔽（Masked / Guarded） |

### 交互模拟：观察不同 $N$ 与 $\text{TPB}$ 下的边界守卫行为

调整下方检查器中的**有效张量长度 N**与**Block 内线程数 TPB**，观察两个关键状态切换：

- 先将滑块设为 **`N = 4`、`TPB = 8`**，复现 Puzzle 3 的精确配置：观察 `tid = 0..3` 对应有效写回 `out[0..3]`，`tid = 4..7` 被 `GUARD` 拦截，且右侧指标提示无 Guard 时的越界崩溃风险。
- 再将 **`N` 从 `4` 逐步拉升至 `8`**（保持 `TPB = 8`）：观察屏蔽线程数逐一递减；当 `N == TPB` 时进入满载对齐态（零空转线程），恰好退化为 Puzzle 1 的场景。
- 最后尝试 **`N = 7`、`TPB = 8`** 等非对齐临界值：即使只多出 `1` 条尾部线程，只要缺少 Guard 仍会触发越界写内存风险。

<div data-widget="pz-thread-grid"></div>

## 底层硬件机制：SIMT 谓词掩码、Warp 分歧与越界后果

理解 `if local_i < size:` 不应停留在高级语言的分支语义，而要直接看它在 NVIDIA 流多处理器（SM）上的硬件执行路径。

<div class="intuition-box">
<div class="box-label">硬件第一性原理：Warp Active Mask 与编译期谓词化（Predication）</div>

在 NVIDIA GPU 上，线程块内的线程按每 **32 条线程组成一个 Warp** 锁步调度（SIMT，单指令多线程）。在 Puzzle 3 中，全部 8 条线程落在同一个 Warp（Warp 0）的 Lane `0..7`（Lane `8..31` 在启动时即处于关闭态）。

当 Warp 0 执行 `if local_i < size:` 时，硬件并**不会**让不同线程跳转到不同程序计数器并发运行，而是按以下两步处理：

1. **生成逐通道谓词位（Per-Lane Predicate）**：SM 的整数单元执行比较指令（PTX 层面形如 `setp.lt.s32 %p1, %r_tid, %r_size`），为每条通道写入 1 bit 谓词值。在 `SIZE = 4` 时，Lane `0..3` 的 `%p1 = 1`，Lane `4..7` 的 `%p1 = 0`，对应的 32-bit 活跃执行掩码（Active Mask）为 `0x0000000F`。
2. **谓词化指令抑制（Predicated Execution）**：由于本题的 `if` 块体极短且**不存在 `else` 分支**，NVCC/PTX 编译器通常直接生成带谓词前缀的机器指令（例如 `@%p1 ld.global`、`@%p1 add`、`@%p1 st.global`），甚至无需发射真正的控制流跳转指令。对于 `%p1 == 0` 的 Lane `4..7`，硬件在执行阶段直接屏蔽其访存请求与寄存器写回——不会向 L1/L2 Cache 或 HBM 发出任何地址事务，也不会产生二次遍历 `else` 路径的串行化开销。

换言之，单边边界守卫 `if local_i < size:` 带来的唯一代价是尾部单个 Warp 内的**通道利用率下降**（本例为 $4/32 = 12.5\%$），而不会引起双分支 Warp Divergence（分支发散）导致的指令吞吐减半。在大规模计算中（如 $N = 10^6$、$B = 256$），只有全网格的**最后一个 Block 内的最后一个 Warp** 存在部分屏蔽通道，整体额外开销接近于零。

</div>

### 无 Guard 越界访存：符号追踪器 vs 物理 GPU 行为对照

很多初学者在真实 GPU 上漏写 Guard 时，偶尔会发现小规模单元测试居然“没有报错”，误以为越界无关紧要。下表对比了不同运行环境对越界读写的真实反应：

| 运行环境 | 越界读 `a[4..7]` 的后果 | 越界写 `out[4..7]` 的后果 | 工程排查手段 |
| :--- | :--- | :--- | :--- |
| **`lib.py`（`problem.show()`）** | 立即抛出 `AssertionError: bad size` | 立即抛出 `AssertionError: bad size` | 直接根据报错堆栈定位越界行 |
| **物理 GPU（同内存页内）** | 静默读入相邻张量或未初始化垃圾数据 | **静默破坏相邻张量内存**（Silent Data Corruption），测试可能偶然通过却污染下游结果 | 启用 `compute-sanitizer --tool memcheck` 精确捕获逐字节越界 |
| **物理 GPU（跨未映射虚拟页）** | 触发硬件页错误 `CUDA_ERROR_ILLEGAL_ADDRESS` | 触发 `CUDA_ERROR_ILLEGAL_ADDRESS`，整个 CUDA 上下文进入不可恢复错误态 | `CUDA_LAUNCH_BLOCKING=1` 配合 `compute-sanitizer` 定位出错核函数 |

### 跨体系对照：CUDA 标量 Guard vs Triton 向量 Mask

将本题的线程级守卫映射到块级编程模型（对应 [Triton Puzzle 2：Constant Add Block](../triton-p02-const-add-block/)），可以看到两者在底层生成的是完全相同的硬件谓词访存逻辑，只是编程抽象粒度不同：

| 对比维度 | GPU-Puzzles（CUDA 线程级 SIMT） | Triton-Puzzles（Triton 块级 SPMD） |
| :--- | :--- | :--- |
| **索引对象** | 标量线程号 `local_i = cuda.threadIdx.x` | 长度 $B_0 = 2^k$ 的索引向量 `offs = pid * B0 + tl.arange(0, B0)` |
| **边界保护语法** | 控制流守卫 `if local_i < size:` | 布尔掩码张量 `mask = offs < N0` |
| **访存抑制位置** | 包裹整个读-算-写语句块 | 显式传入 `tl.load(ptr + offs, mask=mask, other=0.0)` 与 `tl.store(ptr + offs, val, mask=mask)` |
| **底层硬件指令** | 经编译器降级为带谓词 `@%p` 的 `LDG` / `STG` | 经 Triton-MLIR/LLVM 降级为同样带谓词掩码的向量化 `LDG` / `STG` |

## 参考题解与逐行剖析

<details><summary>展开完整参考题解与逐行剖析</summary>

### 完整验证代码

```python
def map_guard_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        if local_i < size:
            out[local_i] = a[local_i] + 10

    return call
```

### 逐行剖析

1. **`local_i = cuda.threadIdx.x`**：获取当前线程在块内 $x$ 维度的局部编号。在 `threadsperblock=Coord(8, 1)` 配置下，8 条线程并行获得 `local_i` $\in \{0, 1, 2, 3, 4, 5, 6, 7\}$。
2. **`if local_i < size:`**：建立严格的半开区间边界守卫 $[0, \text{size})$。由于 `cuda.threadIdx.x` 恒满足 $\ge 0$，该条件精确筛出索引 `0, 1, 2, 3`，并将 `4, 5, 6, 7` 全部拦截。
3. **`out[local_i] = a[local_i] + 10`**：**全局读 `a[local_i]`、标量加 `10` 与全局写 `out[local_i]` 三者全部位于 Guard 保护内部**。因此冗余线程 `4..7` 既不会触发越界写，也不会触发越界读。

### 验证输出与访存计分

运行 `problem.show()` 后，Chalk 图中仅索引 `0..3` 存在由 `a[i]` 指向 `out[i]` 的 4 条彩色连线，顶部后 4 个线程机器人无任何访存轨迹，且终端输出：

```text
# Guard

   Score (Max Per Thread):
   |  Global Reads | Global Writes |  Shared Reads | Shared Writes |
   |             1 |             1 |             0 |             0 |
```

`Score` 统计的是 Block `(0, 0)` 内**所有线程的最大值**：线程 `0..3` 各执行 1 次全局读和 1 次全局写，线程 `4..7` 均为 0 次，因此最终统计为 `1 / 1 / 0 / 0`。随后运行 `problem.check()`，`out` 计算得到 `[10., 11., 12., 13.]`，与 `map_spec(a)` 完全一致，输出 `Passed Tests!`。

### 关于提前返回写法的说明

在本题中，写成早退形式（Early Return）：

```python
def map_guard_test(cuda):
    def call(out, a, size) -> None:
        local_i = cuda.threadIdx.x
        if local_i >= size:
            return
        out[local_i] = a[local_i] + 10

    return call
```

在纯逐元素核函数中语义与 `if local_i < size:` 等价且可通过测试。但请务必注意：**一旦后续核函数引入块内共享内存与 `cuda.syncthreads()` 同步屏障，提前 `return` 将成为致命死锁隐患**（详见下方陷阱分析）。养成使用局部作用域 `if local_i < size:` 包裹访存的习惯更安全、更通用。

</details>

## 高频工程陷阱与调试清单

在编写带边界守卫的 CUDA 核函数时，以下 5 类错误最为常见：

| 陷阱类别 | 错误代码片段 | 触发后果与根因 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. Off-by-One 边界写错** | `if local_i <= size:` | `local_i == 4` 被误放行，0-indexed 合法上界是 `size - 1` 而非 `size`，触发越界 | 严格使用 `<`：`if local_i < size:` |
| **2. 只守卫写、不守卫读** | `v = a[local_i] + 10`<br>`if local_i < size: out[local_i] = v` | 线程 `4..7` 仍会执行越界全局读 `a[4..7]`，`lib.py` 报错 `bad size`，真卡可引发非法地址页错误 | 将读与写全部放入 `if local_i < size:` 内部 |
| **3. 硬编码尺寸或调 Python API** | `if local_i < 4:` 或 `len(a)` | 硬编码无法泛化到任意输入长度；CUDA 设备端裸指针规范下不可依赖动态属性 | 始终与核函数参数 `size` 比较 |
| **4. 提前 `return` 撞上同步屏障** | `if i >= size: return`<br>`...`<br>`cuda.syncthreads()` | 越界线程提前退出而未抵达屏障，其余活跃线程在 `syncthreads()` 处**永久死锁**（或未定义行为） | 仅用 `if i < size:` 守卫访存，把 `cuda.syncthreads()` 放在所有线程均可达的统一控制流处 |
| **5. 偏移索引漏检下界 / 破坏单射导致竞态** | `a[local_i - 1]` 漏检 `>= 0`；或误写 `out[local_i % size]` | 负偏移在真卡上向前越界；取模映射会让线程 `0` 与线程 `4` 同时写入 `out[0]`，产生**数据竞争（Race Condition）** | 偏移索引须双边检查 `0 <= idx < size`；保持线程到输出位置的单射关系 |

特别强调第 4 点与第 5 点：

- **同步屏障前瞻**：本题尚未涉及 `cuda.shared.array` 与 `cuda.syncthreads()`，但从 [GPU Puzzle 8：Shared Memory](../gpu-p08-shared/) 开始，所有共享内存核函数都要求**块内全部线程（包括被 Guard 屏蔽的尾部线程）共同到达每一次 `cuda.syncthreads()`**。如果把 `if i >= size: return` 留在核函数开头，代码在单块对齐测试上可能侥幸通过，一旦遇到非对齐长度就会在真实 GPU 上直接挂死。
- **竞态条件防线**：本题每个线程写入自己独享的 `out[local_i]`，不存在写冲突；切忌为了“不浪费多余线程”而写成 `out[local_i % size] = a[local_i % size] + 10`——这不仅让有效位置被重复读写两遍（在非幂等操作如 `+=` 时直接算错），更会制造多线程并发写同一地址的未定义数据竞争。

## 工程自测题

{% details 自测题 1：计算大规模非对齐启动的块数、冗余线程数与 Warp 利用率 %}

**问题**：设输入向量长度 $N = 1000$，设定每个线程块大小 $B = \text{blockDim}.x = 256$（NVIDIA GPU Warp 大小 $W = 32$）。请推导：
1. 至少需要启动多少个 Block（$G$）？总线程数 $T_{\text{total}}$ 与被 Guard 屏蔽的线程数 $T_{\text{excess}}$ 各是多少？
2. 最后一个 Block 内共有多少个 Warp？其中有多少个 Warp 满载活跃、多少个 Warp 发生部分通道屏蔽、多少个 Warp 全部被屏蔽？

**解答**：

1. 按向上取整公式计算网格大小与总线程数：
   $$G = \left\lceil \frac{1000}{256} \right\rceil = \left\lfloor \frac{1000 + 255}{256} \right\rfloor = 4$$
   $$T_{\text{total}} = 4 \times 256 = 1024, \qquad T_{\text{excess}} = 1024 - 1000 = 24$$
2. 前 3 个 Block（`blockIdx.x = 0, 1, 2`）覆盖全局索引 $[0, 767]$，全部满载执行。最后一个 Block（`blockIdx.x = 3`）包含 $256 / 32 = 8$ 个 Warp，负责全局索引 $[768, 1023]$，其中有效元素数为：
   $$N_{\text{last}} = 1000 - 3 \times 256 = 232$$
   将 $232$ 按 Warp 宽度 $32$ 分解：$232 = 7 \times 32 + 8$。因此最后一个 Block 内：
   - **7 个 Warp**（Warp 0..6，共 $224$ 条线程）全员满足 `i < 1000`，满载执行；
   - **仅 1 个 Warp**（Warp 7，全局索引 $992..1023$）出现部分屏蔽：前 $8$ 条 Lane 活跃，后 $24$ 条 Lane 被 Guard 谓词屏蔽；
   - **0 个 Warp** 全员被屏蔽。

全网格 $32$ 个 Warp 中仅有 $1$ 个 Warp 存在通道空转，整体硬件利用率高达 $1000 / 1024 \approx 97.66\%$。

{% enddetails %}

{% details 自测题 2：先读后守卫（Speculative Read）为何在 GPU 上不可接受？ %}

**问题**：有开发者认为“越界读又不修改数据，只要写入 `out` 时加 Guard 就够了”，于是写成：

```python
val = a[local_i] + 10
if local_i < size:
    out[local_i] = val
```

这段代码为什么是错误的？在 `lib.py` 和真实 GPU 上分别会发生什么？

**解答**：

- 在 **`lib.py`（`problem.show()`）** 中：`local_i = 4` 执行第一行 `a[4]` 时，直接触发 `Table.__getitem__` 的越界检查 `assert False, "bad size"`，程序立即崩溃。
- 在 **真实 NVIDIA GPU** 上：即使 `val` 随后被丢弃，硬件在执行 `a[local_i]` 时仍然会向显存子系统发出真实的虚拟地址读取请求（`LDG`）。只要 `a` 恰好紧贴在设备内存映射页（Virtual Memory Page）的尾部，读取 `a[4]` 就会踩入未映射页并触发硬件异常 `CUDA_ERROR_ILLEGAL_ADDRESS`，直接导致整个 CUDA 进程崩溃；即便落在已映射页内，也会无端消耗全局显存带宽并在 `compute-sanitizer` 下报出 `Invalid __global__ read` 错误。

结论：**Guard 必须同时保护所有全局内存读取与写入**，绝不能只保护写操作。

{% enddetails %}

{% details 自测题 3：为什么本题只需要 `local_i < size`，不需要判断 `local_i >= 0`？ %}

**问题**：如果将守卫写成 `if 0 <= local_i < size:` 与 `if local_i < size:` 有区别吗？什么场景下必须加上下界判断？

**解答**：

- 在 CUDA 硬件编程模型中，内置维度寄存器 `threadIdx.x`、`blockIdx.x`、`blockDim.x` 均为无符号非负整数，在单纯的正向映射 `local_i = cuda.threadIdx.x` 下必然满足 `local_i >= 0`，因此 `0 <= local_i` 是恒真冗余条件（编译器在静态分析中会直接优化掉）。
- 但一旦索引表达式出现**减法偏移**——例如滑动窗口池化（[GPU Puzzle 9：Pooling](../gpu-p09-pooling/)）中的 `local_i - k`，或带光晕（Halo）边界的一维卷积（[GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/)）中的 `i - radius`——计算出的有符号整数索引就可能小于 `0`。此时必须同时检查下界 `idx >= 0` 与上界 `idx < size`，否则既会在 Python/NumPy 模拟器中意外触发“负索引回绕到数组末尾”的逻辑 Bug，也会在真实 GPU 上触发向前越界访存。

{% enddetails %}

<div class="takeaway">
<div class="box-label">核心要点与下一节衔接</div>

- **核心不变量**：当启动线程数超过张量长度（$T > N$）时，必须以 `if local_i < size:` 将全部全局内存读、算、写操作包裹在合法索引域 $[0, N)$ 内；在 SM 硬件上，单边 Guard 会通过 Warp Active Mask 与谓词化指令实现低开销越界抑制。
- **工程铁律**：绝不遗漏读操作保护，绝不硬编码长度常量，并为后续引入 `cuda.syncthreads()` 保持统一同步路径。
- **下一步**：掌握了 1D 线程边界守卫后，进入 [GPU Puzzle 4：Map 2D](../gpu-p04-map-2d/)，将线程坐标与 Guard 同步推广到 `(threadIdx.x, threadIdx.y)` 二维矩阵索引。

</div>
