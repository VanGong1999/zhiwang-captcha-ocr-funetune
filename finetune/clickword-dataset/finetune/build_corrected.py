"""Build corrected annotations using exact glyph recovery + template verification.

Rules:
- All 4 glyph boxes are recovered pixel-exactly via background subtraction + solid-color split.
- If all 3 wordList words appear uniquely among the 4 glyph template predictions (high
  confidence), map word -> glyph by template prediction. This fixes annotations where a
  box was placed on the wrong (decoy) glyph or two boxes were swapped (62 samples).
- Otherwise keep the reviewed annotation mapping (template matching is unreliable for
  border-clipped / low-contrast / 已-己 glyphs).
- Boxes are replaced by exact tight glyph boxes; decoy gets a template pseudo-label when score >= 0.85.
"""
import json, sys, collections, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from synth import load_sprite_bank

bank = load_sprite_bank()
gl = [json.loads(l) for l in (ROOT / 'glyphs6.jsonl').read_text().splitlines() if l.strip()]
S = np.load(ROOT / 'char_scores.npy').astype(np.float32)
vocab = json.loads((ROOT / 'char_scores_vocab.json').read_text())
stoi = {c: i for i, c in enumerate(vocab)}
annrows = {json.loads(l)['id']: json.loads(l) for l in (ROOT.parent / 'annotations' / 'clickword.jsonl').read_text().splitlines() if l.strip()}
SL = [(13, 50), (74, 112), (136, 174), (198, 238)]


def slice_dist(ax):
    best = None
    for i, (lo, hi) in enumerate(SL):
        d = 0 if lo <= ax < hi else min(abs(ax - lo), abs(ax - hi))
        if best is None or d < best[0]:
            best = (d, i)
    return best


out, stats, corr = [], collections.Counter(), []
gidx = 0
for res in gl:
    sid = res['id']; r = annrows[sid]; words = r['words']; n = len(res['glyphs'])
    Sg = S[gidx:gidx + n]; gidx += n
    preds = [g['pred'] for g in res['glyphs']]
    # template-consistent mapping?
    rest = None
    if len(set(preds)) == n and set(words) <= set(preds):
        rest = [preds.index(w) for w in words]
        stats['template_consistent'] += 1
    ann_g = {g['ann_idx']: i for i, g in enumerate(res['glyphs']) if g.get('ann_idx') is not None}
    ann_rest = [ann_g.get(k) for k in range(3)]
    if rest is None:
        rest = ann_rest
        stats['annotation_kept'] += 1
    elif rest != ann_rest:
        stats['annotation_fixed'] += 1
    sls = []
    for g in res['glyphs']:
        sp = bank[(g['pred'], g['angle'])]
        sls.append(slice_dist(g['box'][0] - sp[1])[1])
    # verify monotonic slice order of assigned glyphs
    if not (sls[rest[0]] < sls[rest[1]] < sls[rest[2]]):
        stats['WARN_non_monotonic_after'] += 1
    hidden_slice = next(iter(set(range(4)) - set(sls[i] for i in rest)), -1)
    stats['hidden=%d' % hidden_slice] += 1
    if not (rest == ann_rest):
        corr.append({'id': sid, 'words': words,
                     'old_boxes': [(b['char'], [round(b['x1'], 1), round(b['y1'], 1), round(b['x2'], 1), round(b['y2'], 1)],
                                    res['glyphs'][ann_rest[k]]['pred'] if ann_rest[k] is not None else None)
                                   for k, b in enumerate(r['boxes'])],
                     'new_boxes': [(words[k], res['glyphs'][rest[k]]['box'],
                                    round(float(Sg[rest[k], stoi[words[k]]]), 4)) for k in range(3)],
                     'slices': [sls[i] for i in rest], 'hidden_slice': hidden_slice})
    glyphs_out = []
    for gi, g in enumerate(res['glyphs']):
        if gi in rest:
            k = rest.index(gi)
            glyphs_out.append({'slice': int(sls[gi]), 'box': g['box'], 'color': g['color'],
                               'char': words[k], 'is_target': True,
                               'score': round(float(Sg[gi, stoi[words[k]]]), 4),
                               'template_pred': g['pred'], 'template_score': g['score']})
        else:
            glyphs_out.append({'slice': int(sls[gi]), 'box': g['box'], 'color': g['color'],
                               'char': g['pred'] if g['score'] >= 0.85 else None,
                               'is_target': False, 'score': g['score'],
                               'template_pred': g['pred'], 'template_score': g['score']})
    boxes_out = []
    for k, gi in enumerate(rest):
        g = res['glyphs'][gi]
        boxes_out.append({'char': words[k], 'x1': g['box'][0], 'y1': g['box'][1], 'x2': g['box'][2],
                          'y2': g['box'][3], 'glyph': gi, 'slice': int(sls[gi]),
                          'score': round(float(Sg[gi, stoi[words[k]]]), 4)})
    out.append({'id': sid, 'words': words, 'boxes': boxes_out, 'glyphs': glyphs_out,
                'hidden_slice': int(hidden_slice), 'order_corrected': rest != ann_rest,
                'imageSha256': r.get('imageSha256'), 'width': r.get('width', 310),
                'height': r.get('height', 155), 'source': r.get('source'),
                'annotatedAt': r.get('annotatedAt')})

(ROOT / 'annotations_corrected.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False) for x in out) + '\n')
(ROOT / 'annotation_corrections.json').write_text(json.dumps(corr, ensure_ascii=False, indent=1))
print(json.dumps(stats, ensure_ascii=False))
print('corrected samples:', len(corr))
ts = [b['score'] for x in out for b in x['boxes']]
print('target score min/med', round(min(ts), 3), round(float(np.median(ts)), 3), 'n<0.8', sum(1 for s in ts if s < 0.8))
# verify all target boxes match glyph boxes and monotonic in slice
bad = [x['id'] for x in out if not all(x['boxes'][k]['slice'] < x['boxes'][k+1]['slice'] for k in range(2))]
print('non-monotonic targets after fix:', len(bad))
