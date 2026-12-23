'use strict';

const CHARWORD_RE = /^[0-9A-Za-z]{2,12}$/;
const UPSCALE = 4;

const statsEl = document.getElementById('stats');
const loadingEl = document.getElementById('loading');
const picEl = document.getElementById('pic');
const textInput = document.getElementById('textInput');
const charCountEl = document.getElementById('charCount');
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
  text: '',
  img: null,
  imgToken: 0,
  busy: false,
  autoUsed: false,
  dirty: false,
  onlyUnlabeled: false,
  loadingCount: 0,
  autoTried: new Set(),
};

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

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
  for (const id of ['btnAuto', 'btnSave', 'btnSkip']) {
    const el = document.getElementById(id);
    if (el) el.disabled = busy;
  }
}

function updateCount() {
  const v = textInput.value.trim();
  charCountEl.textContent = `${v.length} / 12`;
}

function updateStats() {
  if (!state.samples.length) {
    statsEl.textContent = '暂无样本';
    return;
  }
  const pending = state.samples.filter((s) => !s.annotated).length;
  let mark = '（未标注）';
  if (state.sample?.annotated) mark = '（已标注）';
  else if (state.autoUsed || state.sample?.prediction) mark = '（Codex 预识别 · 待审核）';
  statsEl.textContent = `已标注 ${state.annotated} / ${state.total} · 待标注 ${pending} · 第 ${state.index + 1} / ${state.samples.length} 张${mark}`;
}

function renderSampleMeta() {
  const s = state.sample;
  if (!s) {
    sampleMetaEl.innerHTML = '';
    return;
  }
  const statusText = s.annotated
    ? '已标注（可修改后重新保存）'
    : (s.prediction || state.autoUsed ? 'Codex 预识别 · 待审核' : '未标注');
  sampleMetaEl.innerHTML = [
    `<div><b>ID</b> ${esc(s.id)}</div>`,
    `<div><b>尺寸</b> ${s.width} × ${s.height}</div>`,
    `<div><b>采集时间</b> ${esc(s.collectedAt || '-')}</div>`,
    `<div><b>状态</b> ${statusText}</div>`,
  ].join('');
}

function sampleAllowed(i) {
  return !state.onlyUnlabeled || !state.samples[i].annotated;
}

function selectIndex(i) {
  if (i < 0 || i >= state.samples.length) return;
  state.index = i;
  const sample = state.samples[i];
  state.sample = sample;
  state.text = sample.text || sample.prediction || '';
  state.autoUsed = sample.source === 'codex+review' || (!sample.annotated && !!sample.prediction);
  state.dirty = false;
  state.img = null;
  state.imgToken += 1;
  const token = state.imgToken;
  textInput.value = state.text;
  updateCount();
  jumpInput.value = String(i + 1);
  updateStats();
  renderSampleMeta();
  if (!sample.annotated && sample.prediction) {
    setStatus('已加载 Codex 预识别（待审核），请核对/修改后按 Enter 保存', 'busy');
  } else {
    setStatus('');
  }
  showLoading('加载图片…');
  picEl.removeAttribute('src');
  picEl.onload = () => {
    hideLoading();
    if (state.imgToken !== token) return;
    state.img = picEl;
    maybeAutoLabel();
  };
  picEl.onerror = () => {
    hideLoading();
    if (state.imgToken !== token) return;
    setStatus('图片加载失败', 'err');
  };
  picEl.src = '/api/image?id=' + encodeURIComponent(sample.id);
}

function maybeAutoLabel() {
  const sample = state.sample;
  if (!sample || state.busy || !state.img) return;
  if (sample.annotated || state.autoUsed || state.text.trim()) return;
  if (state.autoTried.has(sample.id)) return;
  state.autoTried.add(sample.id);
  autoLabel({ autoTrigger: true });
}

function upscaleToBase64(img, scale) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth * scale;
  c.height = img.naturalHeight * scale;
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL('image/png').split(',')[1];
}

async function autoLabel({ autoTrigger = false } = {}) {
  if (state.busy || !state.sample) return;
  if (!state.img) { setStatus('图片尚未加载完成', 'warn'); return; }
  if (!autoTrigger && state.dirty && !window.confirm('重新自动识别会覆盖输入框内容，继续？')) return;
  const sample = state.sample;
  state.autoTried.add(sample.id);
  const scale = Math.max(1, Math.round(480 / sample.width));
  setBusy(true);
  setStatus('Codex 识别中…（约 8–15 秒）', 'busy');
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
    const text = typeof data.text === 'string' ? data.text : '';
    state.text = text;
    textInput.value = text;
    state.autoUsed = true;
    state.dirty = false;
    sample.prediction = text;
    updateCount();
    renderSampleMeta();
    updateStats();
    const secs = data.elapsedMs ? (data.elapsedMs / 1000).toFixed(1) + 's' : '';
    if (CHARWORD_RE.test(text)) {
      setStatus(`Codex 已识别（${secs}，${data.model || ''}），请核对/修改后按 Enter 保存`, 'busy');
    } else {
      setStatus(`Codex 返回的结果不符合格式（${text || '空'}），请手动修改后按 Enter 保存`, 'warn');
    }
  } catch (err) {
    if (state.sample?.id === sample.id) {
      setStatus(`自动识别失败: ${err.message}${autoTrigger ? '（可手动输入或按 A 重试）' : ''}`, 'err');
    }
  } finally {
    hideLoading();
    setBusy(false);
    maybeAutoLabel();
  }
}

async function saveAndNext() {
  if (state.busy || !state.sample) return;
  const text = textInput.value.trim();
  if (!CHARWORD_RE.test(text)) {
    setStatus('请输入 2–12 位数字或字母', 'warn');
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
        text,
        source: state.autoUsed ? 'codex+review' : 'manual',
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (state.sample?.id !== sample.id) return;
    state.text = text;
    sample.annotated = true;
    sample.text = text;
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
    maybeAutoLabel();
  }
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
  if (state.sample && !state.sample.annotated) setStatus('当前已经是未标注样本', 'ok');
  else setStatus('全部样本都已标注', 'ok');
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

let syncing = false;
async function syncSamples() {
  if (syncing) return 0;
  syncing = true;
  try {
    const res = await fetch('/api/samples?type=charword');
    const data = await res.json();
    if (!res.ok) return 0;
    const fresh = data.samples || [];
    const byId = new Map(fresh.map((s) => [s.id, s]));
    const merged = [];
    for (const old of state.samples) {
      if (!byId.has(old.id)) continue;
      const next = byId.get(old.id);
      if (old === state.sample && (state.dirty || state.busy)) {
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
    if (state.sample && !state.sample.annotated && !textInput.value.trim() && !state.busy && state.sample.prediction) {
      state.text = state.sample.prediction;
      textInput.value = state.text;
      state.autoUsed = true;
      state.dirty = false;
      updateCount();
      setStatus('已加载 Codex 预识别（待审核），请核对/修改后按 Enter 保存', 'busy');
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
    const res = await fetch('/api/samples?type=charword');
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const currentId = state.sample?.id;
    state.samples = data.samples || [];
    state.total = data.total || 0;
    state.annotated = data.annotated || 0;
    state.model = data.model || '';
    modelInfoEl.textContent = `自动标注模型：${data.model || 'Codex 默认模型'}`;
    if (!state.samples.length) {
      setStatus('data 目录下没有 charword 样本', 'warn');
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
      const keepText = textInput.value;
      state.sample = fresh;
      if (!keepText) {
        state.text = fresh.text || fresh.prediction || '';
        textInput.value = state.text;
        updateCount();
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
document.getElementById('btnAuto').addEventListener('click', () => autoLabel());
document.getElementById('btnSave').addEventListener('click', saveAndNext);
document.getElementById('btnSkip').addEventListener('click', skip);
textInput.addEventListener('input', () => {
  state.text = textInput.value;
  state.dirty = true;
  updateCount();
});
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
});

refreshSamples({ initial: true });
setInterval(() => {
  if (!document.hidden) syncSamples();
}, 5000);
window.addEventListener('focus', () => syncSamples());
