// Interactive GPU & Triton Kernel Simulators (26 Puzzles)
(function () {
  const REGISTRY = {
    'pz-roadmap'(el) {
      const TRACKS = [
        { k: 'all', t: '全部题目' },
        { k: 'gpu', t: 'GPU Puzzles (CUDA)' },
        { k: 'triton', t: 'Triton Puzzles (Block)' }
      ];
      const MODS = [
        { tr: 'gpu', u: 'gpu-p01-map/', n: 'GPU P01 · Map', d: '单块 1D threadIdx.x 逐元素映射' },
        { tr: 'gpu', u: 'gpu-p02-zip/', n: 'GPU P02 · Zip', d: '双输入向量同索引相加与合并访存' },
        { tr: 'gpu', u: 'gpu-p03-guards/', n: 'GPU P03 · Guards', d: '越界边界 Guard 保护与 Warp 掩码' },
        { tr: 'gpu', u: 'gpu-p04-map-2d/', n: 'GPU P04 · Map 2D', d: '2D 线程索引与二维越界保护' },
        { tr: 'gpu', u: 'gpu-p05-broadcast/', n: 'GPU P05 · Broadcast', d: '2D 网格张量广播外积加' },
        { tr: 'gpu', u: 'gpu-p06-blocks/', n: 'GPU P06 · Blocks', d: '1D 多块全局坐标 blockIdx × blockDim + threadIdx' },
        { tr: 'gpu', u: 'gpu-p07-blocks-2d/', n: 'GPU P07 · Blocks 2D', d: '2D 网格多块分片寻址与双维 Guard' },
        { tr: 'gpu', u: 'gpu-p08-shared/', n: 'GPU P08 · Shared', d: 'cuda.shared.array 片上共享内存与 syncthreads()' },
        { tr: 'gpu', u: 'gpu-p09-pooling/', n: 'GPU P09 · Pooling', d: '共享内存滑动窗口池化与读复用' },
        { tr: 'gpu', u: 'gpu-p10-dot-product/', n: 'GPU P10 · Dot Product', d: '共享内存向量点积与归约写回' },
        { tr: 'gpu', u: 'gpu-p11-conv1d/', n: 'GPU P11 · 1D Conv', d: 'Halo 光晕边界协作加载与 1D 卷积' },
        { tr: 'gpu', u: 'gpu-p12-prefix-sum/', n: 'GPU P12 · Prefix Sum', d: '并行树形归约扫描与屏障同步陷阱' },
        { tr: 'gpu', u: 'gpu-p13-axis-sum/', n: 'GPU P13 · Axis Sum', d: '批处理二维按行轴归约' },
        { tr: 'gpu', u: 'gpu-p14-matmul/', n: 'GPU P14 · MatMul', d: '2D 分块滑窗 GEMM 与双屏障竞态消除' },
        { tr: 'triton', u: 'triton-p01-const-add/', n: 'Triton P01 · Const Add', d: 'tl.arange 块级指针与 SPMD 基础' },
        { tr: 'triton', u: 'triton-p02-const-add-block/', n: 'Triton P02 · Const Block', d: 'tl.program_id 多块分片与 mask 保护' },
        { tr: 'triton', u: 'triton-p03-outer-add/', n: 'Triton P03 · Outer Add', d: '[:, None] 与 [None, :] 2D 指针广播' },
        { tr: 'triton', u: 'triton-p04-outer-add-block/', n: 'Triton P04 · Outer Block', d: '2D Program Grid 与双维联合掩码' },
        { tr: 'triton', u: 'triton-p05-fused-outer-mul/', n: 'Triton P05 · Fused Mul', d: '外积乘 + ReLU 寄存器级算子融合' },
        { tr: 'triton', u: 'triton-p06-fused-bwd/', n: 'Triton P06 · Backward', d: '手写融合反向传播核与链式法则' },
        { tr: 'triton', u: 'triton-p07-long-sum/', n: 'Triton P07 · Long Sum', d: '超长维度循环分块累加与 tl.sum' },
        { tr: 'triton', u: 'triton-p08-long-softmax/', n: 'Triton P08 · Long Softmax', d: 'Online Softmax 递推重缩放与数值稳定' },
        { tr: 'triton', u: 'triton-p09-flashattn/', n: 'Triton P09 · FlashAttn', d: 'Q/K/V 分块融合注意力与 HBM IO 证明' },
        { tr: 'triton', u: 'triton-p10-conv2d/', n: 'Triton P10 · Conv2D', d: '2D 特征图滑窗指针偏移与卷积核广播' },
        { tr: 'triton', u: 'triton-p11-matmul/', n: 'Triton P11 · MatMul', d: '3D 批处理分块循环与 Tensor Core tl.dot' },
        { tr: 'triton', u: 'triton-p12-quant-matmul/', n: 'Triton P12 · INT4 GEMM', d: 'W4A16 位解包反量化与融合矩阵乘' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.tr === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互题库地图 · 从 CUDA SIMT 线程到 Triton Block 编程</div>
            <div class="w-btn-group">${TRACKS.map(t => `<button type="button" class="w-btn ${t.k === cur ? 'active' : ''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.6rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.86rem;color:var(--primary);margin-bottom:0.2rem;">${m.n} →</div><div style="font-size:0.78rem;color:var(--text-muted);line-height:1.5;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'pz-thread-grid'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · CUDA 1D/2D 线程边界 Guard 检查器</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>有效张量长度 N</span><span class="w-val" data-vn>5</span></span><input type="range" min="1" max="8" step="1" value="5" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>Block 内线程数 TPB</span><span class="w-val" data-vt>8</span></span><input type="range" min="4" max="8" step="1" value="8" data-t /></label>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:0.65rem;" data-cells></div>
        <div class="w-kpis" data-kpis></div>
      `;
      const nEl = el.querySelector('[data-n]'), tEl = el.querySelector('[data-t]');
      const vn = el.querySelector('[data-vn]'), vt = el.querySelector('[data-vt]');
      const badge = el.querySelector('[data-badge]'), cells = el.querySelector('[data-cells]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const N = +nEl.value, T = +tEl.value;
        vn.textContent = N; vt.textContent = T;
        let active = 0, masked = 0;
        let html = '';
        for (let i = 0; i < T; i++) {
          const ok = i < N;
          if (ok) active++; else masked++;
          html += `<div style="min-width:58px;padding:0.45rem;border-radius:6px;text-align:center;border:1px solid ${ok ? 'var(--primary)' : 'var(--border)'};background:${ok ? 'var(--primary-soft)' : 'var(--bg-subtle)'};"><div style="font-size:0.74rem;font-weight:700;">tid=${i}</div><div style="font-size:0.7rem;color:${ok ? 'var(--primary)' : 'var(--text-muted)'};">${ok ? `out[${i}]` : 'GUARD'}</div></div>`;
        }
        cells.innerHTML = html;
        badge.textContent = active === T ? '满载执行（无空转线程）' : `${masked} 个线程被 Guard 屏蔽防越界`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">活跃计算线程</div><div class="w-kpi-val" style="color:var(--primary)">${active}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">被 Guard 屏蔽线程</div><div class="w-kpi-val">${masked}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">越界风险 (无 Guard)</div><div class="w-kpi-val" style="color:${masked > 0 ? '#dc2626' : '#16a34a'}">${masked > 0 ? '越界写内存崩溃' : '恰好对齐'}</div></div>
        `;
      }
      [nEl, tEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'pz-prefix-scan'(el) {
      const ARR = [2, 1, 3, 4, 1, 2, 5, 1];
      let step = 0;
      const STEPS = [
        { t: 'Step 0 · 加载至 Shared Memory + syncthreads()', arr: [2, 1, 3, 4, 1, 2, 5, 1], hl: [], note: '每个线程把全局内存 a[i] 搬入 shared[local_i]，同步后开始树形累加。' },
        { t: 'Step 1 · 步长 stride=1（相邻配对相加）', arr: [2, 3, 3, 7, 1, 3, 5, 6], hl: [1, 3, 5, 7], note: '奇数位累加左侧元素：shared[2k+1] += shared[2k]，再次 syncthreads()。' },
        { t: 'Step 2 · 步长 stride=2（间隔 2 归约）', arr: [2, 3, 3, 10, 1, 3, 5, 9], hl: [3, 7], note: '索引 3 汇总 [0..3]=10，索引 7 汇总 [4..7]=9，再次 syncthreads()。' },
        { t: 'Step 3 · 步长 stride=4（汇总整个 Block 总和）', arr: [2, 3, 3, 10, 1, 3, 5, 19], hl: [7], note: '索引 7 得到整个 Block 8 个元素的总和 19！仅需 log₂(8)=3 轮同步（对比串行 7 步）。' }
      ];
      function render() {
        const s = STEPS[step];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互模拟 · 共享内存并行树形归约（GPU Puzzle 12 核心步骤）</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn" data-d="-1" ${step === 0 ? 'disabled' : ''}>← 上一步</button>
              <button type="button" class="w-btn active" data-d="1" ${step === STEPS.length - 1 ? 'disabled' : ''}>下一步 →</button>
            </div>
          </div>
          <div style="font-weight:700;font-size:0.85rem;margin-bottom:0.35rem;">${s.t}</div>
          <div style="display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:4px;margin-bottom:0.6rem;">
            ${s.arr.map((v, i) => `<div style="padding:0.45rem 0.2rem;border-radius:6px;text-align:center;border:1px solid ${s.hl.includes(i) ? 'var(--primary)' : 'var(--border)'};background:${s.hl.includes(i) ? 'var(--primary-soft)' : 'var(--bg)'};"><div style="font-size:0.68rem;color:var(--text-muted);">s[${i}]</div><div style="font-weight:700;font-size:0.9rem;color:${s.hl.includes(i) ? 'var(--primary)' : 'var(--text)'};">${v}</div></div>`).join('')}
          </div>
          <div style="font-size:0.8rem;color:var(--text-muted);">${s.note}</div>
        `;
        el.querySelectorAll('[data-d]').forEach(b => b.addEventListener('click', () => { step = Math.max(0, Math.min(STEPS.length - 1, step + (+b.dataset.d))); render(); }));
      }
      render();
    },

    'pz-tiled-matmul'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算 · Tiled MatMul 共享内存复用倍率与全球访存缩减（GPU P14 / Triton P11）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>矩阵尺寸 N (N×N)</span><span class="w-val" data-vn>1024</span></span><input type="range" min="64" max="4096" step="64" value="1024" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>分块尺寸 TILE (TPB)</span><span class="w-val" data-vt>32</span></span><input type="range" min="4" max="64" step="4" value="32" data-t /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const nEl = el.querySelector('[data-n]'), tEl = el.querySelector('[data-t]');
      const vn = el.querySelector('[data-vn]'), vt = el.querySelector('[data-vt]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const N = +nEl.value, T = +tEl.value;
        vn.textContent = N; vt.textContent = `${T}×${T}`;
        const naiveReads = 2 * N * N * N;
        const tiledReads = naiveReads / T;
        const smemKB = (2 * T * T * 4) / 1024;
        const ai = (2 * N * N * N) / (tiledReads * 4);
        badge.textContent = `全球显存读取缩减 ${T}×`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">朴素 HBM 读取量</div><div class="w-kpi-val">${(naiveReads * 4 / 1e9).toFixed(2)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">分块 HBM 读取量</div><div class="w-kpi-val" style="color:#16a34a">${(tiledReads * 4 / 1e9).toFixed(2)} GB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">每块 SMEM 占用 (FP32)</div><div class="w-kpi-val">${smemKB.toFixed(1)} KiB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">分块算术强度</div><div class="w-kpi-val" style="color:var(--primary)">${ai.toFixed(1)} FLOP/B</div></div>
        `;
      }
      [nEl, tEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'pz-triton-mask'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互模拟 · Triton 2D 偏移矩阵 off = off_0[:, None] * N1 + off_1[None, :] 与掩码</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>有效行数 N0 (max 6)</span><span class="w-val" data-vr>3</span></span><input type="range" min="1" max="6" step="1" value="3" data-r /></label>
          <label class="w-field"><span class="w-field-row"><span>有效列数 N1 (max 6)</span><span class="w-val" data-vc>4</span></span><input type="range" min="1" max="6" step="1" value="4" data-c /></label>
          <label class="w-field"><span class="w-field-row"><span>Program ID (pid_0, pid_1)</span><span class="w-val" data-vp>(0, 1)</span></span><input type="range" min="0" max="3" step="1" value="1" data-p /></label>
        </div>
        <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;margin-bottom:0.55rem;" data-grid></div>
        <div class="w-kpis" data-kpis></div>
      `;
      const rEl = el.querySelector('[data-r]'), cEl = el.querySelector('[data-c]'), pEl = el.querySelector('[data-p]');
      const vr = el.querySelector('[data-vr]'), vc = el.querySelector('[data-vc]'), vp = el.querySelector('[data-vp]');
      const badge = el.querySelector('[data-badge]'), grid = el.querySelector('[data-grid]'), kpis = el.querySelector('[data-kpis]');
      const PIDS = [[0, 0], [0, 1], [1, 0], [1, 1]];
      function draw() {
        const N0 = +rEl.value, N1 = +cEl.value, [p0, p1] = PIDS[+pEl.value];
        const B0 = 2, B1 = 4; // 2x4 tile
        vr.textContent = N0; vc.textContent = N1; vp.textContent = `(${p0}, ${p1})`;
        let valid = 0, html = '';
        for (let r = 0; r < B0; r++) {
          for (let c = 0; c < B1; c++) {
            const g0 = p0 * B0 + r, g1 = p1 * B1 + c;
            const ok = g0 < N0 && g1 < N1;
            if (ok) valid++;
            const lin = g0 * N1 + g1;
            html += `<div style="padding:0.4rem 0.25rem;border-radius:6px;text-align:center;border:1px solid ${ok ? 'var(--primary)' : 'var(--border)'};background:${ok ? 'var(--primary-soft)' : 'var(--bg-subtle)'};"><div style="font-size:0.7rem;">(${g0},${g1})</div><div style="font-weight:700;font-size:0.74rem;color:${ok ? 'var(--primary)' : 'var(--text-muted)'};">${ok ? `ptr+${lin}` : 'MASK=0'}</div></div>`;
          }
        }
        grid.innerHTML = html;
        badge.textContent = `B0=2, B1=4：有效槽位 ${valid}/8`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">行偏移 off_0</div><div class="w-kpi-val">[${p0 * B0}, ${p0 * B0 + 1}]</div></div>
          <div class="w-kpi"><div class="w-kpi-label">列偏移 off_1</div><div class="w-kpi-val">[${p1 * B1}..${p1 * B1 + 3}]</div></div>
          <div class="w-kpi"><div class="w-kpi-label">有效访存占比</div><div class="w-kpi-val">${Math.round(valid / 8 * 100)}%</div></div>
        `;
      }
      [rEl, cEl, pEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'pz-online-softmax'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互验证 · 朴素 Softmax 溢出 vs Online Softmax 重缩放（Triton P8 & P9）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>输入 Logit 峰值 scale</span><span class="w-val" data-vs>80</span></span><input type="range" min="1" max="120" step="1" value="80" data-s /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const sEl = el.querySelector('[data-s]'), vs = el.querySelector('[data-vs]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const s = +sEl.value;
        vs.textContent = s;
        // FP32 exp overflows around 88.72; FP16 around 11.09
        const fp16Overflow = s > 11;
        const fp32Overflow = s > 88;
        const safeP0 = Math.exp(0) / (Math.exp(0) + Math.exp(-2));
        badge.textContent = fp32Overflow ? 'FP32 朴素 exp(x) 已溢出为 Inf/NaN！' : (fp16Overflow ? 'FP16 朴素 exp(x) 已溢出！' : '数值尚未溢出');
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">朴素 exp(${s}) [FP16]</div><div class="w-kpi-val" style="color:${fp16Overflow ? '#dc2626' : '#16a34a'}">${fp16Overflow ? 'Inf → NaN' : Math.exp(s).toFixed(1)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">朴素 exp(${s}) [FP32]</div><div class="w-kpi-val" style="color:${fp32Overflow ? '#dc2626' : '#16a34a'}">${fp32Overflow ? 'Inf → NaN' : Math.exp(s).toExponential(2)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Online exp(x - m_new)</div><div class="w-kpi-val" style="color:#16a34a">1.000 (永不溢出)</div></div>
          <div class="w-kpi"><div class="w-kpi-label">精确主分量概率</div><div class="w-kpi-val">${safeP0.toFixed(4)}</div></div>
        `;
      }
      sEl.addEventListener('input', draw);
      draw();
    },

    'pz-int4-unpack'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互解剖 · Triton Puzzle 12：INT32 位打包 8 个 INT4 权重与移位反量化</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>提取第 k 个 4-bit 槽位 (k = 0..7)</span><span class="w-val" data-vk>3</span></span><input type="range" min="0" max="7" step="1" value="3" data-k /></label>
          <label class="w-field"><span class="w-field-row"><span>分组缩放因子 scale</span><span class="w-val" data-vs>0.25</span></span><input type="range" min="0.05" max="1.0" step="0.05" value="0.25" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>分组零点 zero_point (offset)</span><span class="w-val" data-vz>8</span></span><input type="range" min="0" max="15" step="1" value="8" data-z /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const PACKED = [5, 11, 2, 13, 8, 15, 0, 9];
      const kEl = el.querySelector('[data-k]'), sEl = el.querySelector('[data-s]'), zEl = el.querySelector('[data-z]');
      const vk = el.querySelector('[data-vk]'), vs = el.querySelector('[data-vs]'), vz = el.querySelector('[data-vz]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const k = +kEl.value, sc = +sEl.value, zp = +zEl.value;
        const shift = k * 4;
        const raw = PACKED[k];
        const dequant = sc * (raw - zp);
        vk.textContent = `槽位 ${k} (右移 ${shift} bit)`; vs.textContent = sc.toFixed(2); vz.textContent = zp;
        badge.textContent = `(qw >> ${shift}) & 0xF = ${raw} → ${dequant.toFixed(2)}`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">位运算表达式</div><div class="w-kpi-val" style="font-size:0.84rem;">(qw >> ${shift}) & 0xF</div></div>
          <div class="w-kpi"><div class="w-kpi-label">解包整数 q (0..15)</div><div class="w-kpi-val">${raw} (0b${raw.toString(2).padStart(4, '0')})</div></div>
          <div class="w-kpi"><div class="w-kpi-label">反量化权重 w = s·(q-z)</div><div class="w-kpi-val" style="color:var(--primary)">${dequant.toFixed(2)}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">显存带宽压缩</div><div class="w-kpi-val" style="color:#16a34a">4× (vs FP16)</div></div>
        `;
      }
      [kEl, sEl, zEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
