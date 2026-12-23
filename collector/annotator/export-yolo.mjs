#!/usr/bin/env node
// 把 clickword.jsonl 标注导出为 YOLO 检测格式（全部汉字共用 class 0），并另存每个框的字符标签。
import fs from 'node:fs';
import path from 'node:path';

const rootDir = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const args = process.argv.slice(2);
const opts = {
  dataDir: process.env.CNKI_DATA_DIR || path.resolve(rootDir, 'data'),
  annotations: process.env.CNKI_ANNOTATIONS_FILE || path.resolve(rootDir, 'annotations', 'clickword.jsonl'),
  out: process.env.CNKI_YOLO_OUT || path.resolve(rootDir, 'annotations', 'yolo-clickword'),
};
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--data') opts.dataDir = path.resolve(args[++i]);
  else if (args[i] === '--annotations') opts.annotations = path.resolve(args[++i]);
  else if (args[i] === '--out') opts.out = path.resolve(args[++i]);
  else if (args[i] === '--help' || args[i] === '-h') {
    console.log('用法: node annotator/export-yolo.mjs [--data 目录] [--annotations 文件] [--out 目录]');
    process.exit(0);
  } else {
    console.error(`未知参数: ${args[i]}`);
    process.exit(2);
  }
}

const imagesDir = path.join(opts.out, 'images');
const labelsDir = path.join(opts.out, 'labels');
fs.mkdirSync(imagesDir, { recursive: true });
fs.mkdirSync(labelsDir, { recursive: true });

const lines = fs.readFileSync(opts.annotations, 'utf8').split('\n').filter((l) => l.trim());
let exported = 0;
let skipped = 0;
const charsOut = [];
for (const line of lines) {
  let rec;
  try {
    rec = JSON.parse(line);
  } catch {
    skipped += 1;
    continue;
  }
  if (!rec.id || !Array.isArray(rec.boxes) || rec.boxes.length !== (rec.words || []).length) {
    skipped += 1;
    continue;
  }
  const imagePath = path.join(opts.dataDir, rec.id, 'image.png');
  if (!fs.existsSync(imagePath)) {
    skipped += 1;
    continue;
  }
  const width = Number(rec.width) || 310;
  const height = Number(rec.height) || 155;
  const stem = rec.id.replace(/[^A-Za-z0-9_-]+/g, '_');
  const imageFile = `${stem}.png`;
  fs.copyFileSync(imagePath, path.join(imagesDir, imageFile));
  const labelLines = [];
  for (const box of rec.boxes) {
    if (!box) continue;
    const x1 = Math.max(0, Math.min(width, Number(box.x1)));
    const y1 = Math.max(0, Math.min(height, Number(box.y1)));
    const x2 = Math.max(0, Math.min(width, Number(box.x2)));
    const y2 = Math.max(0, Math.min(height, Number(box.y2)));
    if (!(x2 > x1 && y2 > y1)) continue;
    const cx = (x1 + x2) / 2 / width;
    const cy = (y1 + y2) / 2 / height;
    const w = (x2 - x1) / width;
    const h = (y2 - y1) / height;
    labelLines.push(`0 ${cx.toFixed(6)} ${cy.toFixed(6)} ${w.toFixed(6)} ${h.toFixed(6)}`);
  }
  fs.writeFileSync(path.join(labelsDir, `${stem}.txt`), labelLines.join('\n') + (labelLines.length ? '\n' : ''));
  charsOut.push({ image: imageFile, words: rec.words, boxes: rec.boxes });
  exported += 1;
}
fs.writeFileSync(path.join(opts.out, 'classes.txt'), 'char\n');
fs.writeFileSync(
  path.join(opts.out, 'chars.jsonl'),
  charsOut.map((x) => JSON.stringify(x)).join('\n') + (charsOut.length ? '\n' : '')
);
console.log(`exported ${exported} samples, skipped ${skipped} -> ${opts.out}`);
