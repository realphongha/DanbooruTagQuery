"""LOO-vs-EOS dedup on realistic-size sets: real val GT sets (~40 tags)
with injected conflicts, iterative removal at delta=0 and delta=-1.5."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pyarrow.parquet as pq
import torch
import demo_loo_dedup as D
from src.tag_generator import DanbooruTagGenerator

vocab = json.loads(Path('data/tag_to_id.json').read_text())
D.REV = {i: t for t, i in vocab.items()}
ck = torch.load('models/danbooru_tag_generator/epoch1.pt', map_location='cpu', weights_only=False)
cfg = ck['config']; dev = 'cuda'
model = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad']).to(dev)
model.load_state_dict(ck['state_dict']); model.eval()
sets = pq.read_table('data/danbooru2025_val.parquet', columns=['tags']).column('tags').to_pylist()

def run_dedup(ids, delta_thr, K=8, seed=0):
    rng = np.random.default_rng(seed)
    cur = list(ids); removed = []
    for _ in range(10):
        if len(cur) <= 2: break
        sc = D.loo_eos_scores(model, cur, K, cfg['bos'], cfg['eos'], cfg['pad'], rng)
        worst = max(sc, key=sc.get)
        if sc[worst] <= delta_thr: break
        removed.append((D.REV[worst], round(sc[worst], 2))); cur.remove(worst)
    return cur, removed

rng = np.random.default_rng(5)
# pick 3 val sets containing 1girl solo-ish, ~40 tags
picked = []
for s in sets:
    if '1girl' in s and 'solo' in s and 30 <= len(s) <= 50:
        picked.append(s)
        if len(picked) >= 3: break
for gi, gt in enumerate(picked):
    base = [vocab[t] for t in gt if t in vocab]
    corrupted = base.copy()
    inj = []
    for t in ['2girls', 'black_hair', 'red_eyes']:
        if t in vocab and vocab[t] not in corrupted:
            corrupted.append(vocab[t]); inj.append(t)
    print(f'\n== case {gi}: GT {len(base)} tags, injected {inj}')
    for thr in (0.0, -1.5):
        kept, removed = run_dedup(corrupted, thr, seed=gi)
        kept_set = set(kept); gt_set = set(base)
        tp = len(kept_set & gt_set); fp = len(kept_set - gt_set); fn = len(gt_set - kept_set)
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        print(f'  thr={thr}: removed={removed}  restoredF1={2*P*R/max(P+R,1e-9):.3f} (missed_injected={fp}, false_removed={fn})')
    # clean control at thr=0
    kept, removed = run_dedup(base, 0.0, seed=gi)
    print(f'  clean control thr=0: removed={removed}')
