'use strict';

const COLORS = ['#ff453a', '#30d158', '#0a84ff', '#ffd60a', '#bf5af2', '#5ac8fa'];
const DEFAULT_BOX_SIZE = 34;
const MIN_BOX_SIZE = 5;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const loadingEl = document.getElementById('loading');
const statsEl = document.getElementById('stats');
const wordsEl = document.getElementById('words');
const statusEl = document.getElementById('status');
const sampleMetaEl = document.getElementById('sampleMeta');
const modelInfoEl = document.getElementById('modelInfo');
const jumpInput = document.getElementById('jumpInput');
const onlyUnlabeledEl = document.getElementById('onlyUnlabeled');

const state = {
  samples: [],
  total: 0,
  annotated: 0,
  model: '',
  index: 0,
  sample: null,
  boxes: [],
  active: 0,
  img: null,
  imgToken: 0,
  drag: null,
  busy: false,
  autoUsed: false,
  dirty: false,
  onlyUnlabeled: false,
  loadingCount: 0,
  defaultBoxSize: DEFAULT_BOX_SIZE,
  autoTried: new Set(),
};

const round1 = (n) => Math.round(n * 10) / 10;
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function sx() { return canvas.width / (state.sample?.width || 310); }
function sy() { return canvas.height / (state.sample?.height || 155); }

function setStatus(text, cls = '') {
  statusEl.className = 'status' + (cls ? ' ' + cls : '');
  statusEl.textContent = text || '';
}

function showLoading(text = '加载中…') {
  state.loadingCount += 1;
  loadingEl.textContent = text;
  loadingEl.hidden = false;
}

function hideLoading() {
  state.loadingCount = Math.max(0, state.loadingCount - 1);
  if (!state.loadingCount) loadingEl.hidden = true;
}

function setBusy(busy) {
  state.busy = busy;
  for (const id of ['btnAuto', 'btnSave', 'btnSkip', 'btnClear']) {
    const el = document.getElementById(id);
    if (el) el.disabled = busy;
  }
}

function updateStats() {
  if (!state.samples.length) {
    statsEl.textContent = '暂无样本';
    return;
  }
  const annotatedCount = state.samples.filter((s) => s.annotated).length;
  const pendingSamples = state.samples.filter((s) => !s.annotated);
  const pending = pendingSamples.length;
  const pendingReview = pendingSamples.filter((s) => s.prediction).length;
  const pendingRaw = pending - pendingReview;
  const pendingText = pendingReview > 0
    ? `待标注 ${pending}（待审核 ${pendingReview} · 未标注 ${pendingRaw}）`
    : `待标注 ${pending}`;
  let mark = '（未标注）';
  if (state.sample?.annotated) mark = '（已标注）';
  else if (state.autoUsed || state.sample?.prediction) mark = '（Codex 预标注 · 待审核）';
  statsEl.textContent = `已标注 ${annotatedCount} / ${state.samples.length} · ${pendingText} · 第 ${state.index + 1} / ${state.samples.length} 张${mark}`;
}

function renderWords() {
  wordsEl.innerHTML = '';
  if (!state.sample) return;
  state.sample.words.forEach((word, i) => {
    const box = state.boxes[i];
    const div = document.createElement('div');
    div.className = 'word-card' + (i === state.active ? ' active' : '') + (box ? ' done' : '');
    div.style.setProperty('--c', COLORS[i % COLORS.length]);
    div.innerHTML = `<span class="num">${i + 1}</span><span class="char">${esc(word)}</span><span class="state">${box ? '已框选' : '待标注'}</span>`;
    div.addEventListener('click', () => {
      state.active = i;
      renderWords();
      draw();
    });
    wordsEl.appendChild(div);
  });
}

function renderSampleMeta() {
  const s = state.sample;
  if (!s) {
    sampleMetaEl.innerHTML = '';
    return;
  }
  sampleMetaEl.innerHTML = [
    `<div><b>ID</b> ${esc(s.id)}</div>`,
    `<div><b>目标字</b> ${esc(s.words.join(' · '))}</div>`,
    `<div><b>尺寸</b> ${s.width} × ${s.height}</div>`,
    `<div><b>采集时间</b> ${esc(s.collectedAt || '-')}</div>`,
    `<div><b>状态</b> ${s.annotated ? '已标注（可修改后重新保存）' : (s.prediction || state.autoUsed ? 'Codex 预标注 · 待审核' : '未标注')}</div>`,
  ].join('');
}

function clampBox(raw) {
  const W = state.sample.width;
  const H = state.sample.height;
  let x1 = Math.max(0, Math.min(W, Number(raw.x1)));
  let y1 = Math.max(0, Math.min(H, Number(raw.y1)));
  let x2 = Math.max(0, Math.min(W, Number(raw.x2)));
  let y2 = Math.max(0, Math.min(H, Number(raw.y2)));
  if (x2 < x1) [x1, x2] = [x2, x1];
  if (y2 < y1) [y1, y2] = [y2, y1];
  return { char: raw.char, x1: round1(x1), y1: round1(y1), x2: round1(x2), y2: round1(y2) };
}

function defaultBoxAt(index, x, y) {
  const W = state.sample.width;
  const H = state.sample.height;
  const size = Math.min(state.defaultBoxSize, W, H);
  const x1 = Math.max(0, Math.min(W - size, x - size / 2));
  const y1 = Math.max(0, Math.min(H - size, y - size / 2));
  return {
    char: state.sample.words[index],
    x1: round1(x1), y1: round1(y1),
    x2: round1(x1 + size), y2: round1(y1 + size),
  };
}

function pickNewTarget() {
  if (!state.boxes[state.active]) return state.active;
  const missing = state.boxes.findIndex((b) => !b);
  if (missing >= 0) return missing;
  return state.active;
}

function drawHandles(box) {
  const x = box.x1 * sx();
  const y = box.y1 * sy();
  const w = (box.x2 - box.x1) * sx();
  const h = (box.y2 - box.y1) * sy();
  const pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
  ctx.fillStyle = '#ffffff';
  ctx.strokeStyle = '#111111';
  ctx.lineWidth = 1.5;
  for (const [hx, hy] of pts) {
    ctx.fillRect(hx - 4, hy - 4, 8, 8);
    ctx.strokeRect(hx - 4, hy - 4, 8, 8);
  }
}

function drawBox(box, i, selected) {
  const color = COLORS[i % COLORS.length];
  const x = box.x1 * sx();
  const y = box.y1 * sy();
  const w = (box.x2 - box.x1) * sx();
  const h = (box.y2 - box.y1) * sy();
  ctx.save();
  ctx.fillStyle = color + '22';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = color;
  ctx.lineWidth = selected ? 3 : 2;
  ctx.setLineDash(selected ? [] : [6, 4]);
  ctx.strokeRect(x, y, w, h);
  ctx.setLineDash([]);
  const label = `${i + 1} ${box.char}`;
  ctx.font = 'bold 14px -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
  const tw = ctx.measureText(label).width + 12;
  const ly = y - 22 >= 0 ? y - 22 : y + h + 2;
  ctx.fillStyle = color;
  ctx.fillRect(x, ly, tw, 20);
  ctx.fillStyle = '#111';
  ctx.fillText(label, x + 6, ly + 15);
  if (selected) drawHandles(box);
  ctx.restore();
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (state.img) {
    ctx.drawImage(state.img, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = '#14171b';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  state.boxes.forEach((box, i) => {
    if (!box) return;
    drawBox(box, i, i === state.active);
  });
  const d = state.drag;
  if (d && d.mode === 'new' && d.moved) {
    const x = Math.min(d.startX, d.curX) * sx();
    const y = Math.min(d.startY, d.curY) * sy();
    const w = Math.abs(d.curX - d.startX) * sx();
    const h = Math.abs(d.curY - d.startY) * sy();
    ctx.save();
    ctx.strokeStyle = COLORS[d.target % COLORS.length];
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }
}

function eventPos(e) {
  const r = canvas.getBoundingClientRect();
  const cx = (e.clientX - r.left) * (canvas.width / r.width);
  const cy = (e.clientY - r.top) * (canvas.height / r.height);
  return { cx, cy, x: cx / sx(), y: cy / sy() };
}

function hitTest(p) {
  const selected = state.boxes[state.active];
  if (selected) {
    const corners = [
      [selected.x1, selected.y1],
      [selected.x2, selected.y1],
      [selected.x2, selected.y2],
      [selected.x1, selected.y2],
    ];
    for (let k = 0; k < 4; k++) {
      const px = corners[k][0] * sx();
      const py = corners[k][1] * sy();
      if (Math.hypot(p.cx - px, p.cy - py) <= 12) return { type: 'resize', index: state.active, corner: k };
    }
  }
  for (let i = state.boxes.length - 1; i >= 0; i--) {
    const b = state.boxes[i];
    if (!b) continue;
    if (p.x >= b.x1 && p.x <= b.x2 && p.y >= b.y1 && p.y <= b.y2) return { type: 'move', index: i };
  }
  return null;
}

canvas.addEventListener('mousedown', (e) => {
  if (e.button !== 0 || state.busy || !state.sample || !state.img) return;
  e.preventDefault();
  const p = eventPos(e);
  const hit = hitTest(p);
  if (hit && hit.type === 'resize') {
    state.drag = {
      mode: 'resize', index: hit.index, corner: hit.corner,
      startX: p.x, startY: p.y, orig: { ...state.boxes[hit.index] }, moved: false,
    };
  } else if (hit && hit.type === 'move') {
    state.active = hit.index;
    state.drag = {
      mode: 'move', index: hit.index, startX: p.x, startY: p.y,
      orig: { ...state.boxes[hit.index] }, moved: false,
    };
    renderWords();
    draw();
  } else {
    const target = pickNewTarget();
    state.active = target;
    state.drag = {
      mode: 'new', target, startX: p.x, startY: p.y, curX: p.x, curY: p.y, moved: false,
    };
    renderWords();
    draw();
  }
});

window.addEventListener('mousemove', (e) => {
  const d = state.drag;
  if (!d || !state.sample) return;
  const p = eventPos(e);
  const W = state.sample.width;
  const H = state.sample.height;
  if (d.mode === 'move') {
    const dx = p.x - d.startX;
    const dy = p.y - d.startY;
    if (Math.abs(dx) > 0.3 || Math.abs(dy) > 0.3) d.moved = true;
    const w = d.orig.x2 - d.orig.x1;
    const h = d.orig.y2 - d.orig.y1;
    const x1 = Math.max(0, Math.min(W - w, d.orig.x1 + dx));
    const y1 = Math.max(0, Math.min(H - h, d.orig.y1 + dy));
    state.boxes[d.index] = clampBox({
      char: state.sample.words[d.index],
      x1, y1, x2: x1 + w, y2: y1 + h,
    });
    draw();
  } else if (d.mode === 'resize') {
    const o = d.orig;
    const min = MIN_BOX_SIZE;
    let x1 = o.x1, y1 = o.y1, x2 = o.x2, y2 = o.y2;
    if (d.corner === 0) {
      x1 = Math.min(x2 - min, Math.max(0, p.x));
      y1 = Math.min(y2 - min, Math.max(0, p.y));
    } else if (d.corner === 1) {
      x2 = Math.max(x1 + min, Math.min(W, p.x));
      y1 = Math.min(y2 - min, Math.max(0, p.y));
    } else if (d.corner === 2) {
      x2 = Math.max(x1 + min, Math.min(W, p.x));
      y2 = Math.max(y1 + min, Math.min(H, p.y));
    } else {
      x1 = Math.min(x2 - min, Math.max(0, p.x));
      y2 = Math.max(y1 + min, Math.min(H, p.y));
    }
    state.boxes[d.index] = clampBox({
      char: state.sample.words[d.index], x1, y1, x2, y2,
    });
    d.moved = true;
    draw();
  } else if (d.mode === 'new') {
    d.curX = p.x;
    d.curY = p.y;
    if (Math.hypot(p.x - d.startX, p.y - d.startY) > 2.5) d.moved = true;
    draw();
  }
});

window.addEventListener('mouseup', () => {
  const d = state.drag;
  if (!d || !state.sample) return;
  state.drag = null;
  if (d.mode === 'new') {
    let box;
    if (d.moved) {
      box = clampBox({
        char: state.sample.words[d.target],
        x1: Math.min(d.startX, d.curX), y1: Math.min(d.startY, d.curY),
        x2: Math.max(d.startX, d.curX), y2: Math.max(d.startY, d.curY),
      });
      if (box.x2 - box.x1 < MIN_BOX_SIZE || box.y2 - box.y1 < MIN_BOX_SIZE) {
        box = defaultBoxAt(d.target, d.startX, d.startY);
      }
    } else {
      box = defaultBoxAt(d.target, d.startX, d.startY);
    }
    state.boxes[d.target] = box;
    state.dirty = true;
    const nextMissing = state.boxes.findIndex((b) => !b);
    state.active = nextMissing >= 0 ? nextMissing : d.target;
    renderWords();
    draw();
  } else {
    if (d.moved && d.mode === 'resize') {
      const b = state.boxes[d.index];
      if (b) {
        const avg = Math.round(((b.x2 - b.x1) + (b.y2 - b.y1)) / 2);
        state.defaultBoxSize = Math.max(12, Math.min(120, avg));
      }
    }
    if (d.moved) state.dirty = true;
    renderWords();
    draw();
  }
});

canvas.addEventListener('wheel', (e) => {
  if (!state.sample || !state.img || state.busy) return;
  const p = eventPos(e);
  const hit = hitTest(p);
  const idx = hit ? hit.index : state.active;
  const b = state.boxes[idx];
  if (!b) return;
  e.preventDefault();
  const step = e.deltaY < 0 ? 2 : -2;
  const cx = (b.x1 + b.x2) / 2;
  const cy = (b.y1 + b.y2) / 2;
  const w = Math.max(8, (b.x2 - b.x1) + step * 2);
  const h = Math.max(8, (b.y2 - b.y1) + step * 2);
  state.boxes[idx] = clampBox({
    char: b.char, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2,
  });
  state.active = idx;
  state.dirty = true;
  renderWords();
  draw();
}, { passive: false });

function escapeHtml(s) { return esc(s); }

function moveActive(dx, dy) {
  const b = state.boxes[state.active];
  if (!b) return;
  const W = state.sample.width;
  const H = state.sample.height;
  const w = b.x2 - b.x1;
  const h = b.y2 - b.y1;
  const x1 = Math.max(0, Math.min(W - w, b.x1 + dx));
  const y1 = Math.max(0, Math.min(H - h, b.y1 + dy));
  state.boxes[state.active] = {
    char: b.char, x1: round1(x1), y1: round1(y1), x2: round1(x1 + w), y2: round1(y1 + h),
  };
  state.dirty = true;
  draw();
}

function selectIndex(i) {
  if (i < 0 || i >= state.samples.length) return;
  state.index = i;
  const sample = state.samples[i];
  state.sample = sample;
  const initialBoxes = sample.boxes || sample.prediction;
  state.boxes = sample.words.map((w, idx) => (initialBoxes && initialBoxes[idx] ? { ...initialBoxes[idx] } : null));
  const firstMissing = state.boxes.findIndex((b) => !b);
  state.active = firstMissing >= 0 ? firstMissing : 0;
  state.autoUsed = sample.source === 'codex+review' || (!sample.annotated && !!sample.prediction);
  state.dirty = false;
  state.drag = null;
  state.img = null;
  state.imgToken += 1;
  const token = state.imgToken;
  jumpInput.value = String(i + 1);
  updateStats();
  renderWords();
  renderSampleMeta();
  draw();
  if (!sample.annotated && sample.prediction) {
    setStatus('已加载 Codex 预标注（待审核），请核对/调整后按 Enter 保存', 'busy');
  } else {
    setStatus('');
  }
  showLoading('加载图片…');
  const img = new Image();
  img.onload = () => {
    hideLoading();
    if (state.imgToken !== token) return;
    state.img = img;
    draw();
    maybeAutoLabel();
  };
  img.onerror = () => {
    hideLoading();
    if (state.imgToken !== token) return;
    setStatus('图片加载失败', 'err');
  };
  img.src = '/api/image?id=' + encodeURIComponent(sample.id);
}

function sampleAllowed(i) {
  return !state.onlyUnlabeled || !state.samples[i].annotated;
}

function goNext(delta) {
  const n = state.samples.length;
  if (!n) return;
  for (let step = 1; step <= n; step++) {
    const i = state.index + delta * step;
    if (i < 0 || i >= n) break;
    if (sampleAllowed(i)) {
      selectIndex(i);
      return;
    }
  }
  if (delta > 0) {
    syncSamples().then((added) => {
      if (added > 0) {
        goNext(1);
        return;
      }
      setStatus('已经是最后一张符合条件的样本', 'warn');
    });
  } else {
    setStatus('已经是第一张符合条件的样本', 'warn');
  }
}

async function jumpToUnlabeled() {
  await syncSamples();
  const n = state.samples.length;
  if (!n) return;
  for (let step = 1; step < n; step++) {
    const i = (state.index + step) % n;
    if (!state.samples[i].annotated) {
      selectIndex(i);
      return;
    }
  }
  if (state.sample && !state.sample.annotated) {
    setStatus('当前已经是未标注样本', 'ok');
  } else {
    setStatus('全部样本都已标注', 'ok');
  }
}

function doJump() {
  const n = state.samples.length;
  if (!n) return;
  let v = parseInt(jumpInput.value, 10);
  if (!Number.isFinite(v)) { setStatus('请输入序号', 'warn'); return; }
  v = Math.max(1, Math.min(n, v));
  selectIndex(v - 1);
}

function skip() {
  if (!state.sample || state.busy) return;
  if (state.dirty && !window.confirm('当前样本有未保存的修改，确定跳过？')) return;
  state.dirty = false;
  goNext(1);
}

function clearBoxes() {
  if (!state.sample || state.busy) return;
  state.boxes = state.sample.words.map(() => null);
  state.active = 0;
  state.autoUsed = false;
  state.dirty = true;
  renderWords();
  draw();
  setStatus('已清除本张框选（未保存）', 'warn');
}

function maybeAutoLabel() {
  const sample = state.sample;
  if (!sample || state.busy || !state.img) return;
  if (sample.annotated || state.autoUsed || state.boxes.some(Boolean)) return;
  if (state.autoTried.has(sample.id)) return;
  state.autoTried.add(sample.id);
  autoLabel({ autoTrigger: true });
}

function upscaleToBase64(img, scale) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth * scale;
  c.height = img.naturalHeight * scale;
  const cctx = c.getContext('2d');
  cctx.imageSmoothingEnabled = true;
  cctx.imageSmoothingQuality = 'high';
  cctx.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL('image/png').split(',')[1];
}

async function autoLabel({ autoTrigger = false } = {}) {
  if (state.busy || !state.sample) return;
  if (!state.img) { setStatus('图片尚未加载完成', 'warn'); return; }
  if (!autoTrigger && state.dirty && !window.confirm('自动标注会覆盖当前框选，继续？')) return;
  const sample = state.sample;
  state.autoTried.add(sample.id);
  const scale = Math.max(1, Math.round(canvas.width / sample.width));
  setBusy(true);
  setStatus('Codex 识别中…（约 10–20 秒）', 'busy');
  showLoading('Codex 识别中…');
  try {
    const imageB64 = upscaleToBase64(state.img, scale);
    const res = await fetch('/api/auto-label', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: sample.id, image_b64: imageB64, scale }),
    });
    const data = await res.json();
    if (state.sample?.id !== sample.id) return;
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const boxes = Array.isArray(data.boxes) ? data.boxes : [];
    state.boxes = sample.words.map((w, i) => (boxes[i] ? { ...boxes[i] } : null));
    state.autoUsed = true;
    state.dirty = false;
    sample.prediction = state.boxes.map((b) => (b ? { ...b } : null));
    const firstMissing = state.boxes.findIndex((b) => !b);
    state.active = firstMissing >= 0 ? firstMissing : 0;
    renderWords();
    renderSampleMeta();
    updateStats();
    draw();
    const missing = state.boxes.filter((b) => !b).length;
    const secs = data.elapsedMs ? (data.elapsedMs / 1000).toFixed(1) + 's' : '';
    if (missing === 0) {
      setStatus(`Codex 已自动标注（${secs}，${data.model || ''}），请审核/调整后按 Enter 保存`, 'busy');
    } else {
      setStatus(`Codex 只找到 ${data.found ?? (boxes.length - missing)}/${sample.words.length} 个（${secs}），请手动补全剩余 ${missing} 个后按 Enter 保存`, 'warn');
    }
  } catch (err) {
    if (state.sample?.id === sample.id) {
      setStatus(`自动标注失败: ${err.message}${autoTrigger ? '（可手动框选或按 A 重试）' : ''}`, 'err');
    }
  } finally {
    hideLoading();
    setBusy(false);
    maybeAutoLabel();
  }
}

async function saveAndNext() {
  if (state.busy || !state.sample) return;
  const missing = state.boxes.map((b, i) => (b ? null : i)).filter((i) => i !== null);
  if (missing.length) {
    setStatus(`还有 ${missing.length} 个目标字未框选: ${missing.map((i) => state.sample.words[i]).join('、')}`, 'warn');
    return;
  }
  const sample = state.sample;
  setBusy(true);
  try {
    const res = await fetch('/api/annotations', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: sample.id,
        boxes: state.boxes,
        source: state.autoUsed ? 'codex+review' : 'manual',
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (state.sample?.id !== sample.id) return;
    sample.annotated = true;
    sample.boxes = state.boxes.map((b) => ({ ...b }));
    sample.source = state.autoUsed ? 'codex+review' : 'manual';
    sample.prediction = null;
    state.annotated = data.annotated;
    state.dirty = false;
    updateStats();
    goNext(1);
    if (state.sample?.id !== sample.id) setStatus('已保存', 'ok');
  } catch (err) {
    if (state.sample?.id === sample.id) setStatus(`保存失败: ${err.message}`, 'err');
  } finally {
    setBusy(false);
  }
}

let syncing = false;
async function syncSamples() {
  if (syncing) return 0;
  syncing = true;
  try {
    const res = await fetch('/api/samples');
    const data = await res.json();
    if (!res.ok) return 0;
    const fresh = data.samples || [];
    const byId = new Map(fresh.map((s) => [s.id, s]));
    const merged = [];
    for (const old of state.samples) {
      if (!byId.has(old.id)) continue;
      const next = byId.get(old.id);
      if (old === state.sample && (state.dirty || state.busy)) {
        old.words = next.words;
        old.width = next.width;
        old.height = next.height;
        old.collectedAt = next.collectedAt;
      } else {
        Object.assign(old, next);
      }
      merged.push(old);
      byId.delete(old.id);
    }
    for (const item of fresh) {
      if (byId.has(item.id)) merged.push(item);
    }
    merged.sort((a, b) => a.id.localeCompare(b.id));
    const prevTotal = state.samples.length;
    const currentId = state.sample?.id;
    state.samples = merged;
    state.total = data.total || 0;
    state.annotated = data.annotated || 0;
    if (state.model !== (data.model || '')) {
      state.model = data.model || '';
      modelInfoEl.textContent = `自动标注模型：${state.model || 'Codex 默认模型'}`;
    }
    if (currentId) {
      const idx = state.samples.findIndex((s) => s.id === currentId);
      if (idx >= 0) {
        state.index = idx;
        state.sample = state.samples[idx];
      }
    }
    if (state.sample && !state.sample.annotated && !state.boxes.some(Boolean) && !state.busy && state.sample.prediction) {
      state.boxes = state.sample.words.map((w, i) => (state.sample.prediction[i] ? { ...state.sample.prediction[i] } : null));
      state.autoUsed = true;
      state.dirty = false;
      const firstMissing = state.boxes.findIndex((b) => !b);
      state.active = firstMissing >= 0 ? firstMissing : 0;
      setStatus('已加载 Codex 预标注（待审核），请核对/调整后按 Enter 保存', 'busy');
      renderWords();
      draw();
    }
    jumpInput.max = String(state.samples.length || 1);
    updateStats();
    renderSampleMeta();
    return merged.length - prevTotal;
  } catch {
    return 0;
  } finally {
    syncing = false;
  }
}

async function refreshSamples({ initial = false } = {}) {
  try {
    const res = await fetch('/api/samples');
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const currentId = state.sample?.id;
    state.samples = data.samples || [];
    state.total = data.total || 0;
    state.annotated = data.annotated || 0;
    state.model = data.model || '';
    modelInfoEl.textContent = `自动标注模型：${data.model || 'Codex 默认模型'}`;
    if (!state.samples.length) {
      setStatus('data 目录下没有 clickword 样本', 'warn');
      updateStats();
      return;
    }
    if (initial || !state.sample) {
      const firstPending = state.samples.findIndex((s) => !s.annotated);
      selectIndex(firstPending >= 0 ? firstPending : 0);
    } else {
      let idx = state.samples.findIndex((s) => s.id === currentId);
      if (idx < 0) idx = Math.min(state.index, state.samples.length - 1);
      state.index = idx;
      const fresh = state.samples[idx];
      const keepBoxes = state.boxes;
      state.sample = fresh;
      if (!keepBoxes.some(Boolean)) {
        state.boxes = fresh.words.map((w, i) => (fresh.boxes && fresh.boxes[i] ? { ...fresh.boxes[i] } : null));
      }
      updateStats();
      renderSampleMeta();
    }
    if (initial && !(state.sample && (state.sample.prediction || state.autoUsed))) setStatus('就绪');
  } catch (err) {
    setStatus(`加载样本失败: ${err.message}`, 'err');
  }
}

document.getElementById('btnPrev').addEventListener('click', () => goNext(-1));
document.getElementById('btnNext').addEventListener('click', () => goNext(1));
document.getElementById('btnNextUnlabeled').addEventListener('click', jumpToUnlabeled);
document.getElementById('btnJump').addEventListener('click', doJump);
document.getElementById('btnRefresh').addEventListener('click', () => refreshSamples());
document.getElementById('btnAuto').addEventListener('click', autoLabel);
document.getElementById('btnSave').addEventListener('click', saveAndNext);
document.getElementById('btnSkip').addEventListener('click', skip);
document.getElementById('btnClear').addEventListener('click', clearBoxes);
jumpInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    doJump();
  }
});
onlyUnlabeledEl.addEventListener('change', () => {
  state.onlyUnlabeled = onlyUnlabeledEl.checked;
});

window.addEventListener('keydown', (e) => {
  const tag = (e.target?.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
  if (!state.sample) return;
  if (/^[1-9]$/.test(e.key)) {
    const idx = Number(e.key) - 1;
    if (idx < state.sample.words.length) {
      state.active = idx;
      renderWords();
      draw();
    }
    e.preventDefault();
    return;
  }
  if (e.key === 'Delete' || e.key === 'Backspace') {
    if (state.boxes[state.active]) {
      state.boxes[state.active] = null;
      state.dirty = true;
      renderWords();
      draw();
    }
    e.preventDefault();
    return;
  }
  if (e.key.startsWith('Arrow')) {
    const b = state.boxes[state.active];
    if (!b) return;
    e.preventDefault();
    const step = e.shiftKey ? 5 : 1;
    const dx = e.key === 'ArrowLeft' ? -step : e.key === 'ArrowRight' ? step : 0;
    const dy = e.key === 'ArrowUp' ? -step : e.key === 'ArrowDown' ? step : 0;
    moveActive(dx, dy);
    return;
  }
  if (e.key === 'Enter') {
    e.preventDefault();
    saveAndNext();
    return;
  }
  if (e.key === 'a' || e.key === 'A') {
    e.preventDefault();
    autoLabel();
    return;
  }
  if (e.key === 's' || e.key === 'S') {
    e.preventDefault();
    skip();
    return;
  }
  if (e.key === 'Escape') {
    state.drag = null;
    draw();
  }
});

refreshSamples({ initial: true });
setInterval(() => {
  if (!document.hidden) syncSamples();
}, 5000);
window.addEventListener('focus', () => syncSamples());
