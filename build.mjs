import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                     slug: '',                        part: '总览',       short: '双轨题库总览',             title: 'GPU Puzzles × Triton Puzzles 交互精学指南',            subtitle: '逐题精解 CUDA 线程级与 Triton 块级 GPU 编程核心机制',                                group: '总览与执行模型' },
  { file: 'gpu-p01-map.md',               slug: 'gpu-p01-map',             part: 'GPU P01',    short: 'GPU P1：Map',              title: 'GPU Puzzle 1：Map（逐元素并行映射）',                  subtitle: 'cuda.threadIdx.x 线性线程坐标映射与单块 SIMT 启动模型',                              group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p02-zip.md',               slug: 'gpu-p02-zip',             part: 'GPU P02',    short: 'GPU P2：Zip',              title: 'GPU Puzzle 2：Zip（双向量逐元素相加）',                subtitle: '双输入张量同索引对齐读取与全局内存合并访问基础',                                     group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p03-guards.md',            slug: 'gpu-p03-guards',          part: 'GPU P03',    short: 'GPU P3：Guards',           title: 'GPU Puzzle 3：Guards（越界保护与 Warp 掩码）',         subtitle: '线程数大于数组长度时的边界条件保护与 SIMT 执行掩码',                                  group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p04-map-2d.md',            slug: 'gpu-p04-map-2d',          part: 'GPU P04',    short: 'GPU P4：Map 2D',           title: 'GPU Puzzle 4：Map 2D（二维张量线程索引）',             subtitle: 'threadIdx.x/y 与行主序二维矩阵布局及双维越界保护',                                    group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p05-broadcast.md',         slug: 'gpu-p05-broadcast',       part: 'GPU P05',    short: 'GPU P5：Broadcast',        title: 'GPU Puzzle 5：Broadcast（二维广播外积加）',            subtitle: '不同形状张量在 2D 线程网格中的广播索引与内存复用',                                    group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p06-blocks.md',            slug: 'gpu-p06-blocks',          part: 'GPU P06',    short: 'GPU P6：Blocks',           title: 'GPU Puzzle 6：Blocks（1D 线程块全局寻址）',            subtitle: 'blockIdx.x × blockDim.x + threadIdx.x 跨块全局坐标推导',                              group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p07-blocks-2d.md',         slug: 'gpu-p07-blocks-2d',       part: 'GPU P07',    short: 'GPU P7：Blocks 2D',        title: 'GPU Puzzle 7：Blocks 2D（二维网格分块寻址）',          subtitle: '2D Grid × 2D Block 双维坐标展开与二维边界 Guard',                                    group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p08-shared.md',            slug: 'gpu-p08-shared',          part: 'GPU P08',    short: 'GPU P8：Shared',           title: 'GPU Puzzle 8：Shared Memory（片上共享内存与同步）',    subtitle: 'cuda.shared.array 声明、局部坐标拷贝与 cuda.syncthreads() 屏障',                      group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p09-pooling.md',           slug: 'gpu-p09-pooling',         part: 'GPU P09',    short: 'GPU P9：Pooling',          title: 'GPU Puzzle 9：Pooling（共享内存滑动窗口池化）',        subtitle: '相邻元素片上复用、全局内存读取压缩与边界窗口累加',                                    group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p10-dot-product.md',       slug: 'gpu-p10-dot-product',     part: 'GPU P10',    short: 'GPU P10：Dot Product',     title: 'GPU Puzzle 10：Dot Product（共享内存向量点积）',       subtitle: '并行乘积写入 Shared Memory、单线程/树形规约与写回竞态防护',                           group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p11-conv1d.md',            slug: 'gpu-p11-conv1d',          part: 'GPU P11',    short: 'GPU P11：1D Conv',         title: 'GPU Puzzle 11：1D Convolution（光晕边界与一维卷积）',  subtitle: '跨 Block 边界 Halo 光晕元素协作加载与卷积核片上缓存',                                 group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p12-prefix-sum.md',        slug: 'gpu-p12-prefix-sum',      part: 'GPU P12',    short: 'GPU P12：Prefix Sum',      title: 'GPU Puzzle 12：Prefix Sum（并行树形规约与扫描）',      subtitle: 'O(log N) 树形归约步长演化、同步屏障陷阱与 Bank Conflict 分析',                        group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p13-axis-sum.md',          slug: 'gpu-p13-axis-sum',        part: 'GPU P13',    short: 'GPU P13：Axis Sum',        title: 'GPU Puzzle 13：Axis Sum（批处理二维轴规约）',          subtitle: 'blockIdx.y 批次映射与按行独立共享内存规约',                                           group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'gpu-p14-matmul.md',            slug: 'gpu-p14-matmul',          part: 'GPU P14',    short: 'GPU P14：MatMul',          title: 'GPU Puzzle 14：Matrix Multiply（2D 分块矩阵乘法）',    subtitle: '分块滑窗 Tiled GEMM、双 syncthreads() 读写竞态消除与访存压缩推导',                    group: 'GPU Puzzles (CUDA 线程级)' },
  { file: 'triton-p01-const-add.md',      slug: 'triton-p01-const-add',    part: 'Triton P01', short: 'Triton P1：Const Add',     title: 'Triton Puzzle 1：Constant Add（单块向量加常数）',      subtitle: 'tl.arange 块级指针向量生成、tl.load/tl.store 与 SPMD 思维转换',                       group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p02-const-add-block.md',slug: 'triton-p02-const-add-block', part: 'Triton P02', short: 'Triton P2：Const Block', title: 'Triton Puzzle 2：Constant Add Block（多块分片与掩码）',subtitle: 'tl.program_id(0) 块偏移计算与 mask 越界保护机制',                                     group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p03-outer-add.md',      slug: 'triton-p03-outer-add',    part: 'Triton P03', short: 'Triton P3：Outer Add',     title: 'Triton Puzzle 3：Outer Vector Add（二维指针广播）',    subtitle: '[:, None] 与 [None, :] 升维广播构造 2D 地址网格',                                     group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p04-outer-add-block.md',slug: 'triton-p04-outer-add-block', part: 'Triton P04', short: 'Triton P4：Outer Block', title: 'Triton Puzzle 4：Outer Vector Add Block（2D 网格与双掩码）', subtitle: '2D Program Grid、双维联合掩码与行主序 stride 指针公式',                         group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p05-fused-outer-mul.md',slug: 'triton-p05-fused-outer-mul', part: 'Triton P05', short: 'Triton P5：Fused Mul',   title: 'Triton Puzzle 5：Fused Outer Multiplication（算子融合）', subtitle: '外积乘法与 ReLU 寄存器级融合、消除中间张量 HBM 读写',                              group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p06-fused-bwd.md',      slug: 'triton-p06-fused-bwd',    part: 'Triton P06', short: 'Triton P6：Backward',      title: 'Triton Puzzle 6：Fused Outer Mul Backward（反向传播核）', subtitle: '手写 ReLU 导数掩码、链式法则梯度与融合反向核设计',                                 group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p07-long-sum.md',       slug: 'triton-p07-long-sum',     part: 'Triton P07', short: 'Triton P7：Long Sum',      title: 'Triton Puzzle 7：Long Sum（超长维度循环分块规约）',    subtitle: '突破 SRAM 容量上限的块内循环累加与 tl.sum 轴规约',                                    group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p08-long-softmax.md',   slug: 'triton-p08-long-softmax', part: 'Triton P08', short: 'Triton P8：Long Softmax',  title: 'Triton Puzzle 8：Long Softmax（在线数值稳定 Softmax）',subtitle: 'Online Softmax 单遍扫描递推重缩放与防溢出数学证明',                                   group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p09-flashattn.md',      slug: 'triton-p09-flashattn',    part: 'Triton P09', short: 'Triton P9：FlashAttn',     title: 'Triton Puzzle 9：Simple FlashAttention（分块融合注意力）', subtitle: 'Q/K/V 分块流式计算、Online Softmax 修正与 HBM IO 复杂度证明',                     group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p10-conv2d.md',         slug: 'triton-p10-conv2d',       part: 'Triton P10', short: 'Triton P10：Conv2D',       title: 'Triton Puzzle 10：Two Dimensional Convolution（2D 卷积）', subtitle: '2D 特征图滑窗指针偏移、卷积核广播与双维边界越界掩码',                             group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p11-matmul.md',         slug: 'triton-p11-matmul',       part: 'Triton P11', short: 'Triton P11：MatMul',       title: 'Triton Puzzle 11：Matrix Multiplication（3D 批处理矩阵乘）', subtitle: 'B×M×K 与 B×K×N 3D 分块循环累加与 Tensor Core tl.dot 调用',                      group: 'Triton Puzzles (Block 级)' },
  { file: 'triton-p12-quant-matmul.md',   slug: 'triton-p12-quant-matmul', part: 'Triton P12', short: 'Triton P12：INT4 GEMM',    title: 'Triton Puzzle 12：Quantized Matrix Mult（W4A16 量化矩阵乘）', subtitle: 'INT4 位打包解包（>> / & 0xF）、分组 Scale/Offset 反量化与融合累加',            group: 'Triton Puzzles (Block 级)' }
];

const GPU_URL = 'https://github.com/srush/GPU-Puzzles';
const TRITON_URL = 'https://github.com/srush/Triton-Puzzles';
const REPO_URL = 'https://github.com/Seanium/gpu-triton-puzzles-interactive';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[([^\]]*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, prefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${prefix}index.html` : `${prefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part.replace('Part ', 'P')}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered) {
  const isRoot = ch.slug === '';
  const prefix = isRoot ? './' : '../';
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${prefix}index.html` : `${prefix}${prev.slug}/`) : null;
  const nextHref = next ? `${prefix}${next.slug}/` : null;
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · GPU & Triton Puzzles 交互精学版</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${prefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${prefix}index.html">GPU × Triton Puzzles<span>交互精学版</span></a>
    </div>
    <div class="header-right">
      <a class="icon-btn" href="https://seanium.github.io/ai-infra-learning-hub/" target="_blank" rel="noopener" aria-label="AI Infra 学习导航" title="AI Infra 学习导航">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="4.5" height="4.5" rx="1"/><rect x="9.5" y="2" width="4.5" height="4.5" rx="1"/><rect x="2" y="9.5" width="4.5" height="4.5" rx="1"/><rect x="9.5" y="9.5" width="4.5" height="4.5" rx="1"/></svg>
      </a>
      <a class="icon-btn" href="${GPU_URL}" target="_blank" rel="noopener">GPU-Puzzles ↗</a>
      <a class="icon-btn" href="${TRITON_URL}" target="_blank" rel="noopener">Triton-Puzzles ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, prefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · 交互精学版</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原仓库：<a href="${GPU_URL}" target="_blank" rel="noopener">srush/GPU-Puzzles ↗</a></span>
          <span>·</span>
          <span><a href="${TRITON_URL}" target="_blank" rel="noopener">srush/Triton-Puzzles ↗</a></span>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一章 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一章 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${prefix}assets/app.js"></script>
  <script src="${prefix}assets/widgets.js"></script>
</body>
</html>`;
}

function pruneStaleDirs(dir, allowed) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory() && !allowed.has(entry.name)) {
      fs.rmSync(path.join(dir, entry.name), { recursive: true, force: true });
    }
  }
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  const allowedSlugs = new Set(['assets', ...CHAPTERS.map(c => c.slug).filter(Boolean)]);
  pruneStaleDirs(OUT_DIR, allowedSlugs);
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let count = 0;
  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const srcPath = path.join(CONTENT_DIR, ch.file);
    if (!fs.existsSync(srcPath)) continue;
    const raw = stripFrontmatter(fs.readFileSync(srcPath, 'utf8'));
    const prefix = ch.slug === '' ? './' : '../';
    const rendered = processChapterContent(raw, prefix, mdEngine);
    const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered));
    count++;
    console.log(`[GUIDE] ${ch.part.padEnd(7)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
  }
  console.log(`\nBuilt ${count}/${CHAPTERS.length} chapters.`);
}

build();
