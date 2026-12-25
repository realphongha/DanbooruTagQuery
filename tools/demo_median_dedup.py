"""Median-relative LOO-EOS dedup demo: remove worst tag while
(max Delta - median Delta) > margin, recompute each round.
Small handcrafted cases + realistic ~40-tag val sets with injected fights."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pyarrow.parquet as pq
import torch
import demo_loo_dedup as D
from src.tag_generator import DanbooruTagGenerator

def dedup_median(model, ids, margin, cfg, K=8, seed=0, max_rounds=12):
    rng = np.random.default_rng(seed)
    cur = list(ids); removed = []
    for _ in range(max_rounds):
        if len(cur) <= 2: break
        sc = D.loo_eos_scores(model, cur, K, cfg['bos'], cfg['eos'], cfg['pad'], rng)
        vals = np.array(list(sc.values())); med = float(np.median(vals))
        worst = max(sc, key=sc.get); gap = sc[worst] - med
        print(f'    worst={D.REV[worst]} Delta={sc[worst]:+.2f} median={med:+.2f} gap={gap:.2f}')
        if gap <= margin: break
        removed.append(D.REV[worst]); cur.remove(worst)
    return cur, removed

def main():
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    D.REV = {i: t for t, i in vocab.items()}
    ck = torch.load('models/danbooru_tag_generator/epoch1.pt', map_location='cpu', weights_only=False)
    cfg = ck['config']; dev = 'cuda'
    model = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad']).to(dev)
    model.load_state_dict(ck['state_dict']); model.eval()
    cases = {
        'count fight': ['1girl', '2girls', 'smile', 'blush', 'long_hair'],
        'hair+eye fights': ['1girl', 'blonde_hair', 'black_hair', 'blue_eyes', 'red_eyes', 'smile', 'school_uniform'],
        'legit two girls': ['2girls', 'blonde_hair', 'black_hair', 'smile', 'blush'],
        'solo vs multiple': ['solo', 'multiple_girls', '1girl', 'smile'],
        'triple count': ['1girl', '2girls', '3girls', 'smile'],
        'clean control': ['1girl', 'long_hair', 'blue_eyes', 'smile', 'blush', 'school_uniform', 'sitting', 'looking_at_viewer'],
        'foreign junk': ['1girl', 'smile', 'school_uniform', 'gun', 'aircraft', 'mecha'],
        'overlapping web': ['solo', '2girls', 'multiple_girls', '1girl', 'smile'],
    }
    for name, tags in cases.items():
        ids = [vocab[t] for t in tags if t in vocab]
        print(f'\n== SMALL {name}: {[D.REV[i] for i in ids]}')
        for margin in (3.0,):
            kept, removed = dedup_median(model, ids, margin, cfg)
            print(f'  margin={margin} REMOVED={removed}')
    sets = pq.read_table('data/danbooru2025_val.parquet', columns=['tags']).column('tags').to_pylist()
    picked = []
    for s in sets:
        if '1girl' in s and 'solo' in s and 30 <= len(s) <= 50:
            picked.append(s)
            if len(picked) >= 3: break
    for gi, gt in enumerate(picked):
        base = [vocab[t] for t in gt if t in vocab]
        corrupted = base.copy(); inj = []
        for t in ['2girls', 'black_hair', 'red_eyes']:
            if t in vocab and vocab[t] not in corrupted:
                corrupted.append(vocab[t]); inj.append(t)
        print(f'\n== REALISTIC case {gi}: GT {len(base)} tags, injected {inj}')
        for margin in (2.0, 3.0, 4.0):
            kept, removed = dedup_median(model, corrupted, margin, cfg, seed=gi)
            ks, gs = set(kept), set(base)
            tp = len(ks & gs); fp = len(ks - gs); fn = len(gs - ks)
            P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
            print(f'  margin={margin}: removed={removed}')
            print(f'    restoredF1={2*P*R/max(P+R,1e-9):.3f} missed_injected={fp} false_removed={fn}')
        kept, removed = dedup_median(model, base, 3.0, cfg, seed=gi)
        print(f'  clean control margin=3: removed={removed}')

if __name__ == '__main__':
    main()
