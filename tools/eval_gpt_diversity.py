"""Creativity probe: for fixed seed prompts, sample K completions per config
and measure mean pairwise Jaccard of generated sets (lower = more diverse)
plus mean set size. Prompts: 200 val sets, 10% reveal (sweep protocol)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pyarrow.parquet as pq
import torch
from src.tag_generator import DanbooruTagGenerator
from eval_gpt_sampling_sweep import gen_batch

vocab = json.loads(Path('data/tag_to_id.json').read_text())
ck = torch.load('models/danbooru_tag_generator_taggerinit/epoch5.pt', map_location='cpu', weights_only=False)
cfg = ck['config']
model = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad']).cuda()
model.load_state_dict(ck['state_dict']); model.eval()
sets = pq.read_table('data/danbooru2025_val.parquet', columns=['tags']).column('tags').to_pylist()
sel = np.random.default_rng(0).choice(len(sets), size=200, replace=False)
prompts, hidden = [], []
rngm = np.random.default_rng(123)
for i in sel:
    ids = [vocab[t] for t in sets[i] if t in vocab]; rngm.shuffle(ids)
    cut = min(len(ids) - 1, max(1, int(round(len(ids) * 0.1)))) if len(ids) > 1 else 1
    prompts.append([cfg['bos']] + ids[:cut]); hidden.append(set(ids[cut:]))
hidden_mat = torch.zeros(len(prompts), cfg['vocab_size'], dtype=torch.bool)
for r, h in enumerate(hidden): hidden_mat[r, list(h)] = True

CONFIGS = [(0.0, 20, None), (0.7, 10, None), (0.9, 20, None), (1.2, 20, None),
           (1.5, 20, None), (0.7, None, None), (1.5, None, None), (1.0, 5, None)]
for T, k, p in CONFIGS:
    samples = []
    for s in range(8):
        g = gen_batch(model, prompts, cfg, temperature=T, top_k=k, top_p=p, seed=1000 + s)
        samples.append([set(np.where(row)[0].tolist()) for row in g.numpy()])
    jac, sizes = [], []
    for r in range(len(prompts)):
        sets_r = [samples[s][r] for s in range(8)]
        sizes += [len(x) for x in sets_r]
        for a in range(8):
            for b in range(a + 1, 8):
                u = sets_r[a] | sets_r[b]; inter = len(sets_r[a] & sets_r[b])
                jac.append(inter / len(u) if u else 1.0)
    gen0 = gen_batch(model, prompts, cfg, temperature=T, top_k=k, top_p=p, seed=1000)
    tp = int((gen0 & hidden_mat).sum()); fp = int((gen0 & ~hidden_mat).sum()); fn = int(hidden_mat.sum()) - tp
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); f1 = 2 * P * R / max(P + R, 1e-9)
    print(f'T={T} k={k}: mean_pairwise_Jaccard={np.mean(jac):.3f} mean_added={np.mean(sizes):.1f} F1={f1:.4f}', flush=True)
