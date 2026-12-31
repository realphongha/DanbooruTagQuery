"""Paired benchmark of two tag generators on the same held-out val sets.

    python tools/compare_tag_generators.py OLD NEW [--n 4000]

OLD/NEW: a .pt checkpoint, or a directory with an exported model.onnx.
Rows come from the second half of val, which training never looks at. Reports
NLL, and hidden-tag F1 for greedy and the shipped sampling presets, with 95%
paired-bootstrap intervals on NEW - OLD. Sets that also appear verbatim in
train are excluded (about 5% of val).
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent)); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import torch
from src.tag_generator import DanbooruTagGenerator
from eval_gpt_sampling_sweep import gen_batch
from train_tag_generator import TagDataset, collate, load_flat, set_loss_sum

CONFIGS = {'greedy': dict(temperature=0, top_k=None, top_p=None),
           'balanced T0.9 k20': dict(temperature=0.9, top_k=20, top_p=None),
           'accurate T1.5 k20': dict(temperature=1.5, top_k=20, top_p=None)}

def load_onnx(d):
    """Rebuild the PyTorch model from an exported ONNX, checked against onnxruntime."""
    import onnx, onnxruntime as ort
    from onnx import numpy_helper
    d = Path(d); meta = json.loads((d / 'meta.json').read_text()); a = meta['arch']
    cfg = dict(vocab_size=meta['vocab_size'], eos=meta['eos'], pad=meta['pad'], bos=meta['bos'],
               d=a['d_model'], layers=a['layers'], heads=a['heads'], ff=a['ff'])
    ini = [torch.tensor(numpy_helper.to_array(t).astype(np.float32)) for t in onnx.load(str(d / 'model.onnx')).graph.initializer
           if len(t.dims) and t.dims[-1] in (cfg['d'], cfg['ff'], cfg['vocab_size'])]
    names = ['emb.weight'] + [f'blocks.{i}.{n}.weight' for i in range(cfg['layers'])
             for n in ('n1', 'attn.q', 'attn.k', 'attn.v', 'attn.o', 'n2', 'gate', 'up', 'down')] + ['norm.weight']
    ini = ini[:len(names)]      # drop the transposed copy of the tied head
    assert len(ini) == len(names)
    sd = {n: (w.T if w.ndim == 2 and n != 'emb.weight' else w) for n, w in zip(names, ini)}
    m = build(cfg); m.load_state_dict(sd)
    x = np.random.default_rng(0).integers(0, cfg['eos'], (4, 24))
    ref = ort.InferenceSession(str(d / 'model.onnx'), providers=['CPUExecutionProvider']).run(None, {'input_ids': x})[0]
    with torch.no_grad(): got = m(torch.tensor(x)).numpy()
    err = np.abs(ref - got).max(); print(f'{d}: ONNX vs PyTorch max|logit diff|={err:.3f}, argmax agreement={(ref.argmax(-1) == got.argmax(-1)).mean():.3f}')
    assert err < 0.2, 'weights mapped wrongly'
    return m, cfg

def build(cfg):
    return DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad']).eval()

def load(path):
    if Path(path).is_dir(): return load_onnx(path)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = build(ck['config']); m.load_state_dict(ck['state_dict'])
    return m, ck['config']

@torch.no_grad()
def nll_rows(model, cfg, ds, rows, dev):
    """Per-row (summed NLL, tokens)."""
    out = np.zeros((len(rows), 2)); order = np.argsort([-(ds.offs[i+1] - ds.offs[i]) for i in rows])
    for s in range(0, len(rows), 128):
        idx = order[s:s+128]
        x, y = collate([ds[int(rows[j])] for j in idx], cfg['pad']); x, y = x.to(dev), y.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda): lg = model(x)
        for k, j in enumerate(idx):
            a, b = set_loss_sum(lg[k:k+1], y[k:k+1]); out[j] = a.item(), b.item()
    return out

def f1(c):  # c[..., (tp, added, hidden)]
    return 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('old'); ap.add_argument('new')
    ap.add_argument('--n', type=int, default=4000); ap.add_argument('--out', default='runs/compare_tag_generators.json')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    models = {k: load(p) for k, p in (('old', args.old), ('new', args.new))}
    flat, offs, n = load_flat('data/danbooru2025_val.parquet', vocab)
    tf, to, tn = load_flat('data/danbooru2025_train.parquet', vocab)
    seen = {hash(np.sort(tf[to[i]:to[i+1]]).tobytes()) for i in range(tn)}
    pool = [i for i in range(n // 2, n) if offs[i+1] - offs[i] >= 2 and hash(np.sort(flat[offs[i]:offs[i+1]]).tobytes()) not in seen]
    rows = np.random.default_rng(7).choice(pool, size=min(args.n, len(pool)), replace=False)
    print(f'{len(rows)} val sets, none in train')
    boot = np.random.default_rng(1).integers(0, len(rows), (2000, len(rows)))
    res = {}
    def report(name, stat, per):
        o, w = (float(stat(per[k].sum(0))) for k in ('old', 'new'))
        diff = np.concatenate([stat(per['new'][b].sum(1)) - stat(per['old'][b].sum(1)) for b in np.split(boot, 20)])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        res[name] = dict(old=o, new=w, diff=w - o, ci95=[float(lo), float(hi)])
        print(f'{name:32s} old={o:.4f} new={w:.4f} diff={w-o:+.4f} [{lo:+.4f}, {hi:+.4f}]', flush=True)
    cfg = models['old'][1]
    for m, _ in models.values(): m.to(dev)
    ds = TagDataset(flat, offs, n, cfg['eos'], cfg['bos'], 128); ds.epoch = 10**6 + 1
    report('NLL (lower=better)', lambda c: c[..., 0] / c[..., 1], {k: nll_rows(m, c, ds, rows, dev) for k, (m, c) in models.items()})
    for reveal in (0.1, 0.5):
        rng = np.random.default_rng(123); prompts, hid = [], torch.zeros(len(rows), cfg['vocab_size'], dtype=torch.bool)
        for r, i in enumerate(rows):
            ids = flat[offs[i]:offs[i+1]].astype(np.int64).copy(); rng.shuffle(ids)
            cut = min(len(ids) - 1, max(1, int(round(len(ids) * reveal))))
            prompts.append([cfg['bos']] + ids[:cut].tolist()); hid[r, ids[cut:]] = True
        for name, kw in CONFIGS.items():
            per = {}
            for k, (m, c) in models.items():
                g = gen_batch(m, prompts, c, max_new=40, **kw)
                per[k] = torch.stack([(g & hid).sum(1), g.sum(1), hid.sum(1)], 1).numpy().astype(float)
            report(f'F1 reveal={reveal} {name}', f1, per)
            for k in per:
                t, a, h = per[k].sum(0); res[f'F1 reveal={reveal} {name}'][k + '_detail'] = dict(precision=t / a, recall=t / h, mean_added=a / len(rows))
                print(f'    {k}: P={t/a:.3f} R={t/h:.3f} added={a/len(rows):.1f} (hidden {h/len(rows):.1f})')
    Path(args.out).parent.mkdir(exist_ok=True); Path(args.out).write_text(json.dumps(res, indent=1))

if __name__ == '__main__':
    main()
