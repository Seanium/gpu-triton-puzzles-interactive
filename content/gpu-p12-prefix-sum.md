---
title: GPU Puzzle 12：Prefix Sum（并行树形规约与扫描）
---

在 [GPU Puzzle 10：Dot Product](../gpu-p10-dot-product/) 中，所有线程先将逐元素乘积写入共享内存，最后由 `local_i == 0` 的单个线程通过 `for` 循环串行累加完成归约。当块尺寸 `TPB` 从 8 扩大到真实 GPU 常用的 256、512 或 1024 时，单线程串行循环的深度为 $O(\text{TPB})$，块内其余 $99\%$ 以上的线程全程空等，彻底丧失并行意义。

**GPU Puzzle 12（Prefix Sum）** 引入共享内存内的**并行树形归约**（Parallel Tree Reduction / Parallel Prefix Sum Up-Sweep）：每一轮让当前活跃线程数减半、配对累加相邻部分和，将块内求和的同步深度从 $O(\text{TPB})$ 压低至 $O(\log_2 \text{TPB})$，同时处理跨 Block 分块归约与非对齐尾部块的零填充边界保护。这是 GPU 并行归约（Reduction）、前缀扫描（Scan）与下一章 [GPU Puzzle 13：Axis Sum](../gpu-p13-axis-sum/) 的核心骨架。

---

## 题目规格、张量形状与原版数据流图

### 题目要求

> **Puzzle 12 - Prefix Sum**
>
> Implement a kernel that computes a sum over `a` and stores it in `out`. If the size of `a` is greater than the block size, only store the sum of each block.
>
> We will do this using the [parallel prefix sum](https://en.wikipedia.org/wiki/Prefix_sum) algorithm in shared memory. That is, each step of the algorithm should sum together half the remaining numbers.
>
> （实现一个对一维数组 `a` 求和并写入 `out` 的核函数；当 `a` 的长度大于单个 Block 的线程数时，只需将每个 Block 各自覆盖区间的局部总和写入 `out` 的对应槽位。算法基于共享内存中的并行前缀和思想：每一步将剩余未归约的数值两两相加，使活跃数值规模减半。）

<div class="intuition-box">

<div class="box-label">概念澄清：为何题名为 Prefix Sum，输出却是每个 Block 的总和？</div>

标准并行前缀和（Blelloch Scan）由两个对称阶段构成：**上扫阶段**（Up-Sweep / Reduce Phase）自底向上逐层合并二元部分和，最终在树根得到整块总和；**下扫阶段**（Down-Sweep Phase）再自顶向下把部分和回传，生成每个位置的排他前缀和。

本题的规范函数 `sum_spec` 只要求输出每个 Block 的块总和（形状为 $\lceil N / \text{TPB} \rceil$），因此本题聚焦于实现**上扫规约树**（Up-Sweep）。对于超过单块容量的大型向量，工业界 GPU 归约与多块扫描均采用这种**分层归约**（Hierarchical Reduction）模式：第一趟核函数算出各 Block 的局部和并写入 `out`，第二趟核函数再对 `out` 继续归约或扫描，直至得到全局标量或全量前缀和。

</div>

### 双测试用例规格与启动配置

上游 Notebook 为本题设置了两组渐进式测试：**Test 1（单块恰好对齐）** 与 **Test 2（多块且尾块非对齐）**，每块线程数统一为编译期常量 `TPB = 8`：

| 参数 / 对象 | Test 1：`Sum (Simple)` | Test 2：`Sum (Full)` | 工程含义 |
| :--- | :--- | :--- | :--- |
| 块内线程数 `TPB` | `8` | `8` | 共享内存长度静态固定为 `8`（$2^3$，共 $\log_2 8 = 3$ 轮归约） |
| 输入长度 `SIZE` | `8` | `15` | 作为 `size: int` 标量传入核函数 |
| 输入张量 `inp` (`a`) | `np.arange(8)`：`[0, 1, ..., 7]` | `np.arange(15)`：`[0, 1, ..., 14]` | 1D 浮点向量，测试索引边界与非零累加 |
| 输出张量 `out` | `np.zeros(1)`，期望 `[28.0]` | `np.zeros(2)`，期望 `[28.0, 77.0]` | 长度 $\lceil N / \text{TPB} \rceil = \lfloor (N + 7) / 8 \rfloor$，每块写 1 个标量 |
| 网格布局 `blockspergrid` | `Coord(1, 1)`（1 个 Block） | `Coord(2, 1)`（2 个 Block） | `blockIdx.x` 直接作为 `out` 的写入下标 |
| 块内布局 `threadsperblock` | `Coord(8, 1)`（8 个线程） | `Coord(8, 1)`（8 个线程） | `local_i = threadIdx.x ∈ {0..7}` |
| 越界线程统计 | 0 个越界（全部 8 线程有效） | Block 1 的 `local_i = 7`（`i = 15`）越界 | 尾块越界槽位必须向 `cache` 显式填 `0`，绝不能跳过同步 |
| 目标访存上限（单线程） | `Global R=1, W=1`；`Shared R=7, W=4` | `Global R=1, W=1`；`Shared R=7, W=4` | 每线程最多 1 次全局读、1 次全局写，树形同步深度为 3 轮 |

![GPU Puzzle 12 Test 1 原版 Chalk 数据流图（Sum Simple）：顶部为单个 8 线程块（TPB = 8）的彩色线程图标，下方 Block 0 0 左侧为长度 8 的输入向量 a，右侧为长度 1 的输出槽位 out[0]，对应单块恰好对齐的并行归约结构](/assets/images/gpu/gpu_puzzle_12_prefix_sum_c58_1.svg)

![GPU Puzzle 12 Test 2 原版 Chalk 数据流图（Sum Full）：网格包含 Block 0 0 与 Block 1 0 两个线程块；Block 0 0 负责 a[0..7] 并将块总和 28 写入 out[0]，Block 1 0 负责 a[8..14]（尾部第 8 槽位越界需零填充）并将块总和 77 写入 out[1]](/assets/images/gpu/gpu_puzzle_12_prefix_sum_c61_1.svg)

<div class="intuition-box">

<div class="box-label">读图要点：从两张原版图辨认单块与多块输出映射</div>

1. **输出向量维度随 Block 数线性增长**：Test 1 的 `out` 只有 1 格（`out[0]`）；Test 2 启动了 `Coord(2, 1)` 两个块，`out` 扩展为 2 格（`out[0]` 与 `out[1]`），写入下标必须是 `cuda.blockIdx.x`，而不能写死为 `0`。
2. **共享内存版本链可视化**：原版空白起始代码尚未调用 `cuda.syncthreads()`，因此图中未展开中间的共享内存表。当你补全“加载 + 3 轮归约”共 4 次 `cuda.syncthreads()` 后，运行 `problem.show()` 会在 `a` 与 `out` 之间依次展开 4 列时间片表 `S0'` → `S0''` → `S0'''` → `S0''''`，形成肉眼可见的二叉树收敛连线。

</div>

---

## 原版起始代码与测试脚手架

以下为上游 `GPU_puzzlers.ipynb`（Cells 58–62）的完整参考规范、起始核函数与双组测试校验代码（未作任何删节）：

```python
TPB = 8
def sum_spec(a):
    out = np.zeros((a.shape[0] + TPB - 1) // TPB)
    for j, i in enumerate(range(0, a.shape[-1], TPB)):
        out[j] = a[i : i + TPB].sum()
    return out


def sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x
        # FILL ME IN (roughly 12 lines)

    return call


# Test 1

SIZE = 8
out = np.zeros(1)
inp = np.arange(SIZE)
problem = CudaProblem(
    "Sum (Simple)",
    sum_test,
    [inp],
    out,
    [SIZE],
    Coord(1, 1),
    Coord(TPB, 1),
    spec=sum_spec,
)
problem.show()
```

```python
problem.check()
```

Test 2 校验多块与非对齐尾部长度（`SIZE = 15` 不能被 `TPB = 8` 整除）：

```python
SIZE = 15
out = np.zeros(2)
inp = np.arange(SIZE)
problem = CudaProblem(
    "Sum (Full)",
    sum_test,
    [inp],
    out,
    [SIZE],
    Coord(2, 1),
    Coord(TPB, 1),
    spec=sum_spec,
)
problem.show()
```

```python
problem.check()
```

完成正确树形归约实现后，`lib.py` 对 `Block 0 0` 中所有线程统计的 `Score (Max Per Thread)` 为：

| Global Reads | Global Writes | Shared Reads | Shared Writes |
| :---: | :---: | :---: | :---: |
| `1` | `1` | `7` | `4` |

> **计分拆解**：对于持续参与每一轮归约的根节点线程（左对齐为 `local_i = 0`，右对齐为 `local_i = 7`）：加载阶段 1 次全局读 + 1 次共享写；3 轮树形累加每轮执行 2 次共享读 + 1 次共享写（共 $2 \times 3 = 6$ 次共享读、$3$ 次共享写）；最终写回阶段执行 1 次共享读 + 1 次全局写。合计 `Global Reads = 1`、`Global Writes = 1`、`Shared Reads = 6 + 1 = 7`、`Shared Writes = 1 + 3 = 4`。推广到一般 $2^d$ 块尺寸，单线程峰值访存为 $2d + 1$ 次共享读与 $d + 1$ 次共享写。

---

## 硬件坐标、归约树数学与复杂度推导

### 1. 分块输出长度与跨块区间划分

设输入一维张量长度为 $N$，块大小为 $B = \text{TPB} = 2^d$（本题 $B = 8, d = 3$）。为了覆盖所有元素，网格块数（也是输出向量 `out` 的长度）由向上取整公式确定：

$$G = \left\lceil \frac{N}{B} \right\rceil = \left\lfloor \frac{N + B - 1}{B} \right\rfloor$$

第 $b$ 个线程块（$b = \text{blockIdx}.x \in \{0, 1, \dots, G - 1\}$）负责的全局坐标区间为 $[b B,\; \min((b + 1) B,\; N))$，期望写入输出槽位 `out[b]` 的目标值为：

$$\text{out}[b] = \sum_{m = b B}^{\min((b + 1) B,\; N) - 1} a[m]$$

代入 Test 2 参数 $N = 15, B = 8$：
- 块数 $G = \lfloor (15 + 7) / 8 \rfloor = 2$。
- **Block 0**（$b = 0$）：覆盖 $[0, 8)$，共 8 个有效元素，$\text{out}[0] = \sum_{m=0}^{7} m = \frac{7 \times 8}{2} = 28$。
- **Block 1**（$b = 1$）：覆盖 $[8, 15)$，共 7 个有效元素，$\text{out}[1] = \sum_{m=8}^{14} m = \frac{(8 + 14) \times 7}{2} = 77$。

对于块内局部坐标 $t = \text{threadIdx}.x \in \{0, \dots, B - 1\}$，对应全局坐标为 $i = b B + t$。由于归约树要求整棵满二叉树的所有 $B$ 个叶节点都有确定值，加载阶段必须执行**带加法单位元填充的边界守卫**：

$$\text{cache}^{(0)}[t] = \begin{cases} a[b B + t], & b B + t < N \\ 0, & b B + t \ge N \end{cases}$$

因为 $0$ 是实数加法的单位元（$x + 0 = x$），在尾部越界位置补 $0$ 既消除了共享内存未初始化脏数据的风险，又使满二叉树归约无需在每一轮额外判断右子节点是否越界。

### 2. 并行树形归约的循环不变式推导

将第 $r$ 轮同步屏障之后（$r \in \{0, 1, \dots, d\}$，$d = \log_2 B$）共享内存数组的状态记为 $\text{cache}^{(r)}[0 \dots B - 1]$，第 $r$ 轮（$r = 1, \dots, d$）的配对步长为：

$$s_r = 2^{r - 1} \in \{1, 2, 4, \dots, B / 2\}$$

按归约收敛方向的不同，树形上扫有两种对称索引形式——**左对齐汇聚到 `cache[0]`** 与 **右对齐（Blelloch 标准上扫）汇聚到 `cache[B - 1]`**：

<div class="formula-card">

<div class="box-label">核心公式：并行归约树递推方程与归纳不变式</div>

**形式 A · 左对齐汇聚（收敛至 `cache[0]`，常用归约写法）**：

对第 $r = 1, 2, \dots, d$ 轮，令步长 $s = 2^{r - 1}$，仅当 $t \equiv 0 \pmod{2s}$ 时执行：

$$\text{cache}^{(r)}[t] = \text{cache}^{(r - 1)}[t] + \text{cache}^{(r - 1)}[t + s]$$

**循环不变式**（可用数学归纳法验证）：第 $r$ 轮同步完成后，对每个块号 $m \in \{0, 1, \dots, B / 2^r - 1\}$，位置 $t = m \cdot 2^r$ 精确保存长度为 $2^r$ 的连续区间之和：

$$\text{cache}^{(r)}\big[m \cdot 2^r\big] = \sum_{u = m \cdot 2^r}^{(m + 1) \cdot 2^r - 1} \text{cache}^{(0)}[u]$$

- **基例 $r = 0$**：$\text{cache}^{(0)}[m] = \sum_{u=m}^{m} \text{cache}^{(0)}[u]$，显然成立。
- **归纳步 $r - 1 \to r$**：设第 $r - 1$ 轮不变式成立，则对 $t = m \cdot 2^r = (2m) \cdot 2^{r-1}$ 与 $t + s = (2m + 1) \cdot 2^{r-1}$ 有：
  $$\begin{aligned}
  \text{cache}^{(r)}[m \cdot 2^r] &= \text{cache}^{(r-1)}[(2m) \cdot 2^{r-1}] + \text{cache}^{(r-1)}[(2m + 1) \cdot 2^{r-1}] \\
  &= \sum_{u = 2m \cdot 2^{r-1}}^{(2m + 1) \cdot 2^{r-1} - 1} \text{cache}^{(0)}[u] + \sum_{u = (2m + 1) \cdot 2^{r-1}}^{(2m + 2) \cdot 2^{r-1} - 1} \text{cache}^{(0)}[u] = \sum_{u = m \cdot 2^r}^{(m + 1) \cdot 2^r - 1} \text{cache}^{(0)}[u]
  \end{aligned}$$
- **终止 $r = d$**：$m = 0$，即 $\text{cache}^{(d)}[0] = \sum_{u=0}^{B - 1} \text{cache}^{(0)}[u]$。

**形式 B · 右对齐 Blelloch 上扫（收敛至 `cache[B - 1]`，与交互模拟器同构）**：

对第 $r = 1, 2, \dots, d$ 轮，步长 $s = 2^{r - 1}$，仅当 $(t + 1) \equiv 0 \pmod{2s}$ 时执行：

$$\text{cache}^{(r)}[t] = \text{cache}^{(r - 1)}[t] + \text{cache}^{(r - 1)}[t - s]$$

同理归纳可得不变式：第 $r$ 轮结束后，$\text{cache}^{(r)}[(m + 1) \cdot 2^r - 1] = \sum_{u = m \cdot 2^r}^{(m + 1) \cdot 2^r - 1} \text{cache}^{(0)}[u]$；当 $r = d$ 时，整块总和汇聚于最右端 $\text{cache}^{(d)}[B - 1]$。

</div>

### 3. 工作量 $W(B)$ 与并行深度 $D(B)$ 的工作高效性证明

在并行算法理论（PRAM / Work-Depth 模型）中，评价一个并行算法不仅要看**并行深度（Span / Depth）$D(B)$**（决定最少需要多少步串行依赖与同步），还要看**总工作量（Total Work）$W(B)$**（全部线程执行的算术操作总数，决定功耗与吞吐瓶颈）。

对 $B = 2^d$ 个元素执行上述树形归约：
1. **并行深度（同步轮次）**：每轮将待合并的部分和数量折半，共需 $d = \log_2 B$ 轮加法与同步：
   $$D(B) = \log_2 B = O(\log B)$$
2. **总工作量（加法总次数）**：第 $r$ 轮（$r = 1, \dots, d$）恰好有 $B / 2^r$ 个活跃线程各执行 1 次加法，用等比数列求和展开：
   $$\begin{aligned}
   W(B) &= \sum_{r=1}^{d} \frac{B}{2^r} = B \left(\frac{1}{2} + \frac{1}{4} + \dots + \frac{1}{2^d}\right) \\
        &= B \cdot \frac{\frac{1}{2}\left(1 - \frac{1}{2^d}\right)}{1 - \frac{1}{2}} = B \left(1 - \frac{1}{B}\right) = B - 1 = O(B)
   \end{aligned}$$

这与单线程串行求和的最优操作数 $B - 1$ **完全一致**，因此并行树形归约是严格**工作高效**（Work-Efficient）的：它没有通过浪费额外算力换取加速。下表对比三种块内求和/扫描算法的渐近复杂度（以 $B = 1024$ 为例）：

| 算法策略 | 并行深度 $D(B)$ | 总工作量 $W(B)$ | $B = 1024$ 同步深度 | $B = 1024$ 加法总数 | 工作高效性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **单线程串行循环**（Puzzle 10 朴素法） | $B - 1$ | $B - 1$ | `1023` 步 | `1023` | 是（但无并行度） |
| **Hillis-Steele 全扫描**（每步全体累加） | $\log_2 B$ | $B \log_2 B - B + 1$ | `10` 步 | `9217`（$9\times$ 膨胀） | 否（Work 非 $O(B)$） |
| **并行树形归约 / Blelloch 上扫（本题）** | $\log_2 B$ | $B - 1$ | `10` 步 | `1023` | **是（双最优）** |

---

## 交互实验：逐轮步进观察共享内存归约树

下方模拟器以长度 $B = 8$ 的示例数组 `[2, 1, 3, 4, 1, 2, 5, 1]` 演示 **Blelloch 右对齐上扫（形式 B）** 在片上 Shared Memory 中的逐轮演化过程。

**动手提示**：连续点击 `下一步 →` 从 `Step 0` 推进至 `Step 3`，重点观察三处关键变化：
1. **活跃写入槽位逐轮折半**：`Step 1 (stride=1)` 高亮 4 格（`s[1], s[3], s[5], s[7]`）→ `Step 2 (stride=2)` 高亮 2 格（`s[3], s[7]`）→ `Step 3 (stride=4)` 仅高亮 1 格（`s[7] = 19`），总加法次数恰好为 $4 + 2 + 1 = 7 = B - 1$。
2. **局部前缀不变式留存**：停在 `Step 2` 时，观察 `s[3] = 10` 恰好是前半段 `[2, 1, 3, 4]` 之和，`s[7] = 9` 是后半段 `[1, 2, 5, 1]` 之和；而在 `Step 3` 合并出总和 `19` 后，`s[3] = 10` 仍完整保留在共享内存中——这正是 Blelloch 下扫能复原全量前缀和的原因。
3. **屏障必要性**：用 `← 上一步` 与 `下一步 →` 对比 `Step 1` 和 `Step 2` 的 `s[3]`，可见 `Step 2` 必须读取 `Step 1` 刚写完的 `s[1] = 3`；若省略两轮之间的 `cuda.syncthreads()`，线程 3 可能读到旧值 `1` 导致写后读（RAW）数据竞争。

<div data-widget="pz-prefix-scan"></div>

---

## 进阶硬件洞察：Warp 分化、Bank Conflict 与全量前缀和扩展

在 `TPB = 8` 的教学场景中，单个块还不到 1 个 Warp（32 线程），左对齐、右对齐与折半步长三种树形归约的数值结果完全相同。但当块尺寸扩展到真实 GPU 生产配置（如 `TPB = 256` 或 `512`）时，**寻址方式会造成数倍的硬件吞吐差距**。

### 1. 寻址模式对 Warp 分化与 32-Bank 冲突的影响

NVIDIA GPU 将片上 Shared Memory 划分为 **32 个等宽存储体（Bank）**，每个 Bank 带宽为每周期 4 字节（32 bit），对于 FP32 数组 `cache[k]`，元素 $k$ 映射到的物理 Bank 编号为：

$$\text{bank}(k) = k \bmod 32$$

当同一 Warp 内的 32 个线程在单条指令中访问不同地址却落入**同一个 Bank** 时，硬件必须将这些请求串行化，产生 **$M$-way Bank Conflict**，吞吐下降为 $1 / M$。对比三种树形归约实现：

| 归约寻址模式 | 第 $r$ 轮判断与更新 | Warp 分化（`TPB = 256`） | Shared Memory Bank 冲突分析 | 能否直接衔接 Blelloch 下扫 |
| :--- | :--- | :--- | :--- | :--- |
| **左对齐交错寻址**（形式 A） | `stride = 1, 2, 4, ...`<br>`if local_i % (2*stride) == 0:`<br>`cache[local_i] += cache[local_i + stride]` | **严重分化**：第 1 轮开始，每个 32 线程 Warp 内都有半数偶数活跃、半数奇数掩码屏蔽，且 `%` 取模指令开销高 | **无冲突但利用率低**（若按线程索引本身读 `local_i`，偶数线程落入 16 个不同偶 Bank；但若改写为紧凑线程号 `idx = 2 * stride * local_i`，步长 $2s$ 将导致 2-way → 4-way → 32-way 严重冲突） | 需按树结构对应改写下扫 |
| **右对齐 Blelloch 上扫**（形式 B） | `stride = 1, 2, 4, ...`<br>`if (local_i + 1) % (2*stride) == 0:`<br>`cache[local_i] += cache[local_i - stride]` | **同样存在 Warp 内分化**：活跃线程按步长 $2s$ 稀疏分布在各个 Warp 中 | 与形式 A 对称；若将活跃线程压缩为连续 `tid` 并计算 `idx = 2*stride*(tid+1) - 1`，步长 $2s$ 会触发最高 32-way Bank Conflict（经典解法为每隔 32 元素插入 1 格 Padding 偏移 `idx + (idx >> 5)`） | **天然支持**：保留完整二叉树部分和，直接接 Down-Sweep |
| **顺序折半归约**（Mark Harris 方案） | `stride = TPB // 2, ..., 1`<br>`if local_i < stride:`<br>`cache[local_i] += cache[local_i + stride]` | **极低分化**：在 `stride >= 32` 的全部前期轮次中，前 `stride/32` 个 Warp **100% 满载**，其余 Warp **100% 跳过**，零 Warp 内分支分化 | **严格 0-way Bank Conflict**：同一 Warp 内连续线程 $t \in [0, 31]$ 读取 $\text{bank}(t) = t$ 与 $\text{bank}(t + s) = (t + s) \bmod 32$，均为 $\{0..31\}$ 的双射排列 | 不可（只求总和，覆盖了前缀树中间节点） |

<div class="takeaway">

**架构权衡准则**：如果你的目标仅仅是求**整块归约总和**（例如 Softmax 分母、LayerNorm 均值/方差、Cross-Entropy Loss 聚合），生产 CUDA 内核优先采用**顺序折半归约**（`stride = TPB // 2` 向下折半，并在 `stride < 32` 后改用无共享内存开销的 Warp Shuffle 指令 `__shfl_down_sync`）；如果你的目标是输出**每个位置的完整前缀和**（例如基数排序 Radix Sort、稀疏矩阵压缩流式过滤 Stream Compaction），则必须使用 **Blelloch 上扫 + 下扫**并配合 Bank Padding 消除冲突。

</div>

### 2. 扩展推导：从 Puzzle 12 补完真正的全量 Prefix Sum（Blelloch 下扫）

<details><summary>展开推导：如何在本题上扫结果之上增加 Down-Sweep 得到完整排他前缀和</summary>

以上述交互模拟器中的数组 $a = [2, 1, 3, 4, 1, 2, 5, 1]$ 为例，Up-Sweep（Step 3）结束时共享内存状态为：

$$\text{cache} = [2,\; 3,\; 3,\; 10,\; 1,\; 3,\; 5,\; \mathbf{19}]$$

要得到长度 8 的**排他前缀和**（Exclusive Prefix Sum，即 $y[k] = \sum_{u < k} a[u]$），只需紧接执行对称的 **Down-Sweep 阶段**：

1. **根节点清零**：将 `cache[B - 1]` 置为加法单位元 `0`（原总和 `19` 可先写入 `out[blockIdx.x]` 供跨块累加）：
   $$\text{cache} = [2,\; 3,\; 3,\; 10,\; 1,\; 3,\; 5,\; \mathbf{0}]$$
2. **自顶向下逐层回传**：令步长 `stride` 从 $B / 2 = 4$ 逐轮折半至 $1$；每个满足 `(local_i + 1) % (2 * stride) == 0` 的线程对节点 `R = local_i` 与左子节点 `L = local_i - stride` 执行“**左换旧根，右加旧左**”操作：
   ```python
   tmp = cache[L]
   cache[L] = cache[R]
   cache[R] = cache[R] + tmp
   ```
   - **`stride = 4`**（`L=3, R=7`）：`tmp = 10` → `cache[3] = 0`，`cache[7] = 0 + 10 = 10`：
     `[2, 3, 3, 0, 1, 3, 5, 10]`
   - **`stride = 2`**（`(1, 3)` 与 `(5, 7)`）：
     - `cache[1] = 0, cache[3] = 0 + 3 = 3`
     - `cache[5] = 10, cache[7] = 10 + 3 = 13`
     → `[2, 0, 3, 3, 1, 10, 5, 13]`
   - **`stride = 1`**（`(0,1), (2,3), (4,5), (6,7)`）：
     - `cache[0]=0, cache[1]=2`；`cache[2]=3, cache[3]=6`；`cache[4]=10, cache[5]=11`；`cache[6]=13, cache[7]=18`
     → **`[0, 2, 3, 6, 10, 11, 13, 18]`**

逐项核对：
- $y[0] = 0$
- $y[1] = 2$
- $y[2] = 2 + 1 = 3$
- $y[3] = 2 + 1 + 3 = 6$
- $y[4] = 2 + 1 + 3 + 4 = 10$
- $y[5] = 10 + 1 = 11$
- $y[6] = 11 + 2 = 13$
- $y[7] = 13 + 5 = 18$（若加上 $a[7] = 1$ 即为包含前缀和末尾的 `19`）

总同步深度为 $2 \log_2 B$，总工作量为 $2(B - 1) = O(B)$，完整实现了工作高效的全量并行前缀扫描。

</details>

---

## 完整参考题解与逐行剖析

建议先在本地自行补全 `sum_test`，确保 **Test 1（`SIZE = 8`）** 与 **Test 2（`SIZE = 15`）** 同时通过 `problem.show()` 的连线审计与 `problem.check()` 的数值校验，再展开下方题解核对细节。

<details><summary>展开完整参考题解与逐行剖析</summary>

### 参考实现 A：标准左对齐树形归约（Verified Solution）

该实现不硬编码轮次数 `3`，对任意 $2^d$ 大小的 `TPB` 均通用，且完整兼容 `lib.py` 符号追踪器与真实 `numba.cuda`：

```python
def sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        # 1. 全局内存加载至 Shared Memory，尾块越界槽位显式填 0
        if i < size:
            cache[local_i] = a[i]
        else:
            cache[local_i] = 0
        cuda.syncthreads()

        # 2. 并行树形归约：stride = 1, 2, 4（共 log2(TPB) 轮）
        stride = 1
        while stride < TPB:
            if local_i % (2 * stride) == 0:
                cache[local_i] += cache[local_i + stride]
            cuda.syncthreads()
            stride *= 2

        # 3. 每块由 0 号局部线程将块总和写入对应的 out[blockIdx.x]
        if local_i == 0:
            out[cuda.blockIdx.x] = cache[0]

    return call
```

### 逐行机制剖析

1. **阶段一：协作加载与单位元填充（`if i < size ... else: cache[local_i] = 0`）**
   - 每个有效线程仅执行 **1 次 Global Read**，把 `a[i]` 搬入片上共享内存 `cache[local_i]`。
   - 在 Test 2（`SIZE = 15, TPB = 8`）中，Block 1 的 `local_i = 7` 对应全局坐标 `i = 15 >= 15`。显式写入 `cache[7] = 0` 保证了随后 `stride = 1` 时 `local_i = 6` 读取 `cache[7]` 读到确定的加法单位元 `0`，而非残留脏数据。
   - 紧接的 `cuda.syncthreads()` 位于 `if/else` 之外，确保块内全部 8 个线程完成加载后才进入归约树。在 `lib.py` 中，这次屏障将初始表推进为已同步版本 `S0'`。
2. **阶段二：倍增步长树形合并（`while stride < TPB:`）**
   - **第 1 轮（`stride = 1`）**：满足 `local_i % 2 == 0` 的 4 个线程（`0, 2, 4, 6`）并行执行 `cache[0] += cache[1]`、`cache[2] += cache[3]`、`cache[4] += cache[5]`、`cache[6] += cache[7]`。随后全体线程执行 `cuda.syncthreads()`（`lib.py` 推进至 `S0''`）。
   - **第 2 轮（`stride = 2`）**：满足 `local_i % 4 == 0` 的 2 个线程（`0, 4`）并行执行 `cache[0] += cache[2]`、`cache[4] += cache[6]`。随后全体线程同步（`S0'''`）。
   - **第 3 轮（`stride = 4`）**：满足 `local_i % 8 == 0` 的 1 个线程（`0`）执行 `cache[0] += cache[4]`。随后全体线程同步（`S0''''`）。
   - 轮次结束时 `stride = 8`，退出 `while` 循环。注意：`cuda.syncthreads()` 必须严格位于 `if local_i % (2 * stride) == 0:` **之外**，保证未参与加法的线程同样抵达屏障，彻底杜绝死锁。
3. **阶段三：单线程写回块总和（`if local_i == 0: out[cuda.blockIdx.x] = cache[0]`）**
   - 仅 `local_i == 0` 的线程执行 **1 次 Global Write**，将 `cache[0]` 写入当前块专属输出位 `out[cuda.blockIdx.x]`（Block 0 写 `out[0] = 28.0`，Block 1 写 `out[1] = 77.0`），彻底避免块内多线程重复写同一全局地址的竞态。

### 等价验证变体

**变体 B · 右对齐 Blelloch 上扫（与本页交互模拟器 `pz-prefix-scan` 完全逐格对应）**：

```python
def sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        if i < size:
            cache[local_i] = a[i]
        else:
            cache[local_i] = 0
        cuda.syncthreads()

        stride = 1
        while stride < TPB:
            if (local_i + 1) % (2 * stride) == 0:
                cache[local_i] += cache[local_i - stride]
            cuda.syncthreads()
            stride *= 2

        if local_i == TPB - 1:
            out[cuda.blockIdx.x] = cache[TPB - 1]

    return call
```

> **边界提示**：变体 B 的写回条件必须是 `if local_i == TPB - 1:`，**切不可写成 `if i < size and local_i == TPB - 1:`**！因为在 Test 2 的 Block 1 中，`local_i = 7` 对应的 `i = 15` 恰好越界，但该线程依然存活并持有整块总和 `cache[7] = 77`。

**变体 C · 顺序折半归约（Bank-Conflict-Free，真实 CUDA 生产推荐写法）**：

```python
def sum_test(cuda):
    def call(out, a, size: int) -> None:
        cache = cuda.shared.array(TPB, numba.float32)
        i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        local_i = cuda.threadIdx.x

        if i < size:
            cache[local_i] = a[i]
        else:
            cache[local_i] = 0
        cuda.syncthreads()

        stride = TPB // 2
        while stride > 0:
            if local_i < stride:
                cache[local_i] += cache[local_i + stride]
            cuda.syncthreads()
            stride //= 2

        if local_i == 0:
            out[cuda.blockIdx.x] = cache[0]

    return call
```

三种实现在 Test 1 与 Test 2 上的 `problem.check()` 数值输出与 `lib.py` 单线程访存得分（`1 / 1 / 7 / 4`）完全一致。

</details>

---

## 常见错误、陷阱与工程排查清单

并行归约核函数涉及**多轮读写同步**与**跨块非对齐边界**，以下 6 类错误最具隐蔽性（其中多种在 `Test 1` 或 CPU 模拟器下容易侥幸过关，一上真实 GPU 或 `Test 2` 立即翻车）：

| 缺陷类型 | 典型错误写法 | 底层后果与报错症状 | 正确修复方式 |
| :--- | :--- | :--- | :--- |
| **1. 条件分支内调用 `syncthreads()`** | 把 `cuda.syncthreads()` 缩进到 `if local_i % (2 * stride) == 0:` 或 `if i < size:` 内部 | 在真实 NVIDIA GPU 上，未进入分支的线程永远不会到达屏障，整个 Block **永久死锁（Deadlock）**；在 `lib.py` 中各线程 `rounds()` 不一致导致绘图/连线崩溃 | 屏障必须位于全体线程必经的统一控制流层（`while` 内、`if` 外） |
| **2. 漏掉轮间同步或加载后同步** | 只在加载后同步一次，`while` 循环体内不加 `cuda.syncthreads()` | 发生严重的写后读（RAW）与读后写（WAR）竞态：快 Warp 在第 2 轮读取到慢 Warp 尚未更新的旧值；`lib.py` 报错或连线停留在同一时间片 | **每次共享内存写入之后、下一轮跨线程读取之前**必须插一次 `cuda.syncthreads()`（共 $1 + \log_2 \text{TPB}$ 次） |
| **3. 尾块越界槽位未显式清零** | 只写 `if i < size: cache[local_i] = a[i]`，漏掉 `else: cache[local_i] = 0` | 在 `Test 1` 恰好对齐时完全暴露不出来；在真实 GPU 上运行 `Test 2`（`SIZE = 15`）时，Block 1 的 `cache[7]` 残留前序 Block 的未初始化垃圾值，导致 `out[1]` 随机算错 | 必须显式写 `else: cache[local_i] = 0` 填入加法单位元 |
| **4. 写回下标硬编码 `out[0]`** | `if local_i == 0: out[0] = cache[0]` | `Test 1`（单块）完美通过；`Test 2`（双块）中 Block 0 与 Block 1 并发覆盖 `out[0]` 形成跨块写竞争，且 `out[1]` 始终为 `0` | 按块编号写回：`out[cuda.blockIdx.x] = cache[0]` |
| **5. 归约或写回误套 `if i < size:`** | 整段归约代码放在 `if i < size:` 内，或右对齐变体写 `if i < size and local_i == TPB - 1:` | Block 1 的 `local_i = 7`（`i = 15`）跳过屏障导致死锁；右对齐变体中 `local_i = 7` 跳过写回导致 `out[1] == 0` | 仅在读取全局数组 `a[i]` 时使用 `if i < size:`，其余同步、归约与块结果写回均以 `local_i` 控制 |
| **6. 步长错配引发原地覆盖竞态** | 写 `if local_i + stride < TPB: cache[local_i] += cache[local_i + stride]` 试图直接算全量 Hillis-Steele 扫描 | 同一轮内线程 $t$ 既写 `cache[t]` 又被线程 $t - s$ 读 `cache[t]`，属于**就地读写冲突（In-Place WAR Hazard）**；若想实现 Hillis-Steele 必须先将读结果暂存寄存器变量，同步后再写回（或使用双缓冲数组） | 树形归约通过 `local_i % (2 * stride) == 0` 或 `local_i < stride` 保证**读写下标集合严格不相交**，天然无同轮覆盖竞争 |

---

## 工程自检问答

{% details 自检 1：如果将输入长度扩展为 SIZE = 1000，块尺寸设为 TPB = 256，需要启动多少个 Block？单块内树形归约需要几轮同步？若要最终得到整个长度 1000 向量的唯一标量总和，下一步应如何组织？ %}

1. **第一趟网格配置**：
   $$G_1 = \left\lceil \frac{1000}{256} \right\rceil = \left\lfloor \frac{1000 + 255}{256} \right\rfloor = 4$$
   启动 `blockspergrid = Coord(4, 1)`、`threadsperblock = Coord(256, 1)`，输出中间向量 `out` 长度为 `4`（其中 Block 3 覆盖索引 `768..999` 共 232 个有效元素，尾部 `local_i = 232..255` 共 24 格显式填 `0`）。
2. **块内同步轮数**：
   加载后需 1 次 `syncthreads()`，归约树需 $\log_2(256) = 8$ 轮同步，单块共执行 $1 + 8 = 9$ 次 `syncthreads()`，单线程最多执行 $2 \times 8 + 1 = 17$ 次共享读与 $1 + 8 = 9$ 次共享写。
3. **跨块汇合为全局标量（两趟分层归约）**：
   CUDA 不提供跨 Block 的内置全局屏障（除非启用 Cooperative Groups）。标准做法是对长度为 4 的中间数组 `out` **再次启动同一个归约核函数**（`blockspergrid = Coord(1, 1)`，`size = 4`），即可在单块内将 4 个局部和归约为最终标量总和；或者当块数极小（如 $G_1 = 4$）时，亦可在主机端或单块原子累加 `cuda.atomic.add(final_out, 0, cache[0])` 完成收口。

{% enddetails %}

{% details 自检 2：在参考实现 A 中，第 1 轮（stride = 1）为什么不会出现“线程 0 修改 cache[0] 时被别的线程读走”或“线程 0 读 cache[1] 时线程 1 正在改 cache[1]”的数据竞争？ %}

设第 $r$ 轮步长为 $s = 2^{r-1}$，分析所有活跃线程的**写集合** $W_r$ 与**额外读集合** $R_r^{\text{other}}$：

- 活跃线程集合为 $A_r = \{t \in [0, B) \mid t \equiv 0 \pmod{2s}\}$。
- 每个活跃线程 $t \in A_r$ 读取自身的 $\text{cache}[t]$ 与邻居 $\text{cache}[t + s]$，并只写回 $\text{cache}[t]$。
- 因此，本轮所有写地址集合为 $W_r = \{2s \cdot m\}$（均为 $2s$ 的倍数），而所有跨线程读取地址集合为 $R_r^{\text{other}} = \{2s \cdot m + s\}$（模 $2s$ 均余 $s \ne 0$）。
- 两集合满足严格不相交条件：
  $$W_r \cap R_r^{\text{other}} = \varnothing$$
  且对不同活跃线程 $t_1 \ne t_2$，写入地址互异。因此同一轮内不存在任何 RAW、WAR 或 WAW 竞争，只需要在**轮与轮之间**插入 `cuda.syncthreads()`。

{% enddetails %}

{% details 自检 3：假设需要在一个非 2 次幂的块尺寸（例如 TPB = 6）上执行并行归约，直接套用 while stride < TPB 会发生什么？该如何修正？ %}

1. **直接套用的越界故障**：
   若 `TPB = 6`，在 `stride = 2` 这一轮，活跃线程 `local_i = 4`（满足 `4 % 4 == 0`）会访问 `cache[4 + 2] = cache[6]`，立即越界崩溃；在 `stride = 4` 这一轮，`local_i = 0` 会访问 `cache[4]`，而若 `cache[4]` 之前已越界或未合并 `cache[5]`，结果也会出错。
2. **两种工程修正策略**：
   - **策略一（工业界标准）**：强制将线程块尺寸 `TPB`（或共享内存缓冲区大小）向上取整为 $2$ 的幂 $P = 2^{\lceil \log_2 \text{TPB} \rceil}$（如 `6 → 8`），超出实际数据范围的槽位按本节方法显式填充 `0`——这与 Triton 强制要求 `tl.arange(0, B)` 边长为 $2$ 的幂的底层硬件动机完全一致。
   - **策略二（加显式右边界检查）**：若硬件或题目固定要求非 $2$ 次幂块长，则在每一轮归约内增加守卫 `if local_i % (2 * stride) == 0 and local_i + stride < TPB:`，同时确保初始步长与循环终止条件覆盖到 $2^{\lceil \log_2 \text{TPB} \rceil - 1}$。

{% enddetails %}

---

## 知识衔接

- **上一步回顾**：[GPU Puzzle 10：Dot Product](../gpu-p10-dot-product/)（对比单线程串行归约 $O(\text{TPB})$ 与本题树形归约 $O(\log \text{TPB})$）及 [GPU Puzzle 11：1D Convolution](../gpu-p11-conv1d/)（共享内存边界填充）。
- **下一步推进**：[GPU Puzzle 13：Axis Sum（批处理二维轴规约）](../gpu-p13-axis-sum/)——直接复用本题的共享内存树形归约骨架，并引入 `blockIdx.y` 对 2D 张量的每一行独立并行求和。
- **Triton 块级对照**：[Triton Puzzle 7：Long Sum（超长维度循环分块规约）](../triton-p07-long-sum/)——观察 Triton 如何将本页手写的 Shared Memory 归约树与同步屏障封装进单条内置块原语 `tl.sum(...)`。
