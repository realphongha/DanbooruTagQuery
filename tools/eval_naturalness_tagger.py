"""Graveyard test: naturalness dedup applied to REAL tagger predictions.
B/16 tagger on a val miniset -> raw set @thr0.2 -> iterative worst-tag
removal by generator naturalness (tau = p1 / best from synthetic sweep).
Metrics: micro F1 vs GT (full vocab), set sizes, conflict violations.

    python tools/eval_naturalness_tagger.py [--n 500]
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
from PIL import Image
from src.transforms import val_transforms
from src.tag_generator import DanbooruTagGenerator
from eval_llm_naturalness import compute_delta

def conflict_pairs(vocab):
    import re
    cnt = re.compile(r'^(\d+)(girl|girls|boy|boys|other|others)$')
    by = {}
    for t in vocab:
        m = cnt.match(t)
        if m:
            kind = 'girl' if 'girl' in m.group(2) else 'boy' if 'boy' in m.group(2) else 'other'
            by.setdefault(kind, []).append(t)
    pairs = set()
    for tags in by.values():
        tags = sorted(tags)
        for i, a in enumerate(tags):
            for b in tags[i+1:]: pairs.add((a, b))
    for t in vocab:
        m = cnt.match(t)
        if m and int(m.group(1)) >= 2: pairs.add(('solo', t))
    for b in ('multiple_girls', 'multiple_boys'):
        if b in vocab: pairs.add(('solo', b))
    return pairs

def f1_counts(pred_sets, gt_sets):
    tp = fp = fn = 0
    for p, g in zip(pred_sets, gt_sets):
        tp += len(p & g); fp += len(p - g); fn += len(g - p)
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return dict(f1=round(2 * P * R / max(P + R, 1e-9), 4), precision=round(P, 4), recall=round(R, 4), tp=tp, fp=fp, fn=fn)

def iterative(model, pred_ids, tau, bos, eos, pad, K=8, max_rounds=12):
    cur = [list(s) for s in pred_ids]
    alive = list(range(len(cur)))
    for rnd in range(max_rounds):
        if not alive: break
        kept, deltas = compute_delta(model, [cur[i] for i in alive], K, bos, eos, pad, seed_base=7000 + rnd)
        nxt = []
        for ai, si in enumerate(alive):
            dmap = {t: d for t, d in zip(kept[ai], deltas[ai])}
            if not cur[si]: continue
            worst = min(cur[si], key=lambda t: dmap.get(t, 0.0))
            if dmap.get(worst, 0.0) < tau and len(cur[si]) > 1:
                cur[si].remove(worst); nxt.append(si)
        alive = nxt
    return [set(s) for s in cur]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--thr', type=float, default=0.2)
    args = ap.parse_args()
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    b16vocab = json.loads(Path('models/DanbooruTagQuery_b16_448x448.tag_to_id.json').read_text())
    assert b16vocab == vocab, 'B16 vocab order differs from data/tag_to_id.json'
    t = pq.read_table('data/danbooru2025_val.parquet', columns=['id', 'tags', 'image_path'])
    rows = list(zip(t.column('id').to_pylist(), t.column('tags').to_pylist(), t.column('image_path').to_pylist()))
    sel = np.random.default_rng(0).choice(len(rows), size=args.n, replace=False)
    sample = [rows[i] for i in sel]
    gt_sets = [set(vocab[x] for x in tags if x in vocab) for _, tags, _ in sample]
    sess = ort.InferenceSession('models/DanbooruTagQuery_b16_448x448.onnx', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    inp, outn = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    tf = val_transforms(448)
    probs = np.empty((args.n, len(vocab)), dtype=np.float32)
    t0 = time.time()
    for s in range(0, args.n, 4):
        chunk = sample[s:s+4]
        batch = torch.stack([tf(Image.open(p).convert('RGB')) for _, _, p in chunk]).numpy()
        probs[s:s+len(chunk)] = 1 / (1 + np.exp(-sess.run([outn], {inp: batch})[0]))
    print(f'tagger inference {time.time()-t0:.0f}s', flush=True)
    del sess; torch.cuda.empty_cache()
    raw_sets = [set(np.where(probs[r] >= args.thr)[0].tolist()) for r in range(args.n)]
    pairs = conflict_pairs(vocab)
    id2tag = {i: t for t, i in vocab.items()}
    def violations(sets):
        return sum(1 for s in sets for a, b in pairs if vocab[a] in s and vocab[b] in s)
    results = {'raw': {**f1_counts(raw_sets, gt_sets), 'mean_tags': round(float(np.mean([len(s) for s in raw_sets])), 2), 'conflicts': violations(raw_sets)}}
    print('raw:', results['raw'], flush=True)
    ck = torch.load('models/danbooru_tag_generator/epoch1.pt', map_location='cpu', weights_only=False)
    cfg = ck['config']; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad']).to(dev)
    model.load_state_dict(ck['state_dict']); model.eval()
    pred_ids = [sorted(s) for s in raw_sets]
    for tau in (-11.03, -9.25):
        t0 = time.time()
        cleaned = iterative(model, pred_ids, tau, cfg['bos'], cfg['eos'], cfg['pad'])
        res = {**f1_counts(cleaned, gt_sets), 'mean_tags': round(float(np.mean([len(s) for s in cleaned])), 2),
               'conflicts': violations(cleaned), 'images_changed': int(sum(1 for a, b in zip(cleaned, raw_sets) if a != b)),
               'seconds': round(time.time() - t0, 1)}
        results[str(tau)] = res
        print(f'tau={tau}: {res}', flush=True)
    Path('runs').mkdir(exist_ok=True)
    Path('runs/naturalness_tagger_eval.json').write_text(json.dumps(results, indent=1))
    print('saved runs/naturalness_tagger_eval.json')

if __name__ == '__main__':
    main()
