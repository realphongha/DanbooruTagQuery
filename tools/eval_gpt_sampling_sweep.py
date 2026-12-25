"""Inference-param sweep for Danbooru Tag Generator (final checkpoint):
temperature x top-k x top-p generation vs hidden-tag F1 on val seeds
(10% reveal). Batched left-padded generation (NoPE makes this exact)."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pyarrow.parquet as pq
import torch
from src.tag_generator import DanbooruTagGenerator

@torch.no_grad()
def gen_batch(model, prompts, cfg, temperature, top_k, top_p, max_new=60, seed=999, batch=256):
    dev = next(model.parameters()).device
    eos, pad = cfg['eos'], cfg['pad']
    V = cfg['vocab_size']
    g = torch.Generator(device=dev).manual_seed(seed)
    gen_all = torch.zeros(len(prompts), V, dtype=torch.bool)
    for s0 in range(0, len(prompts), batch):
        chunk = prompts[s0:s0+batch]; B = len(chunk)
        L = max(len(c) for c in chunk)
        x = torch.full((B, L), pad, dtype=torch.long)
        valid = torch.zeros((B, L), dtype=torch.bool)
        present = torch.zeros((B, V), dtype=torch.bool)
        for i, c in enumerate(chunk):
            x[i, L-len(c):] = torch.tensor(c); valid[i, L-len(c):] = True
            present[i, c] = True
        x, valid, present = x.to(dev), valid.to(dev), present.to(dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        gen = torch.zeros((B, V), dtype=torch.bool, device=dev)
        for _ in range(max_new):
            T = x.shape[1]
            causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))
            mask = causal[None, None] & valid[:, None, None, :]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x, attn_mask=mask)[:, -1].float()
            active = ~done
            if temperature == 0:
                lg = logits.clone(); lg[present] = -1e9
                pick = lg.argmax(-1)
            else:
                p = torch.softmax(logits / temperature, dim=-1)
                p[present] = 0.0
                if top_k:
                    kth = torch.topk(p, top_k, dim=1).values[:, -1:]
                    p = torch.where(p >= kth, p, torch.zeros_like(p))
                p = p / p.sum(1, keepdim=True).clamp(min=1e-12)
                if top_p is not None and top_p < 1.0:
                    srt, idx = torch.sort(p, dim=1, descending=True)
                    cum = torch.cumsum(srt, dim=1)
                    keep_sorted = (cum - srt) < top_p
                    mask2 = torch.zeros_like(p, dtype=torch.bool).scatter(1, idx, keep_sorted)
                    p = torch.where(mask2, p, torch.zeros_like(p))
                    p = p / p.sum(1, keepdim=True).clamp(min=1e-12)
                u = torch.rand(B, 1, generator=g, device=dev)
                pick = (torch.cumsum(p, dim=1) < u).sum(1).clamp(max=V - 1)
            is_eos = pick == eos
            record = active & ~is_eos
            rows = torch.where(record)[0]
            gen[rows, pick[rows]] = True
            present[rows, pick[rows]] = True
            done = done | is_eos
            if done.all(): break
            x = torch.cat([x, pick[:, None]], dim=1)
            valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], dim=1)
        gen_all[s0:s0+batch] = gen.cpu()
    return gen_all

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--ckpt', default='models/danbooru_tag_generator_taggerinit/epoch5.pt')
    args = ap.parse_args()
    vocab = json.loads(Path('data/tag_to_id.json').read_text()); V = len(vocab)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False); cfg = ck['config']
    dev = 'cuda'
    model = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad']).to(dev)
    model.load_state_dict(ck['state_dict']); model.eval()
    sets = pq.read_table('data/danbooru2025_val.parquet', columns=['tags']).column('tags').to_pylist()
    sel = np.random.default_rng(0).choice(len(sets), size=args.n, replace=False)
    prompts, hidden = [], []
    rngm = np.random.default_rng(123)
    for i in sel:
        ids = [vocab[t] for t in sets[i] if t in vocab]; rngm.shuffle(ids)
        cut = min(len(ids) - 1, max(1, int(round(len(ids) * 0.1)))) if len(ids) > 1 else 1
        prompts.append([cfg['bos']] + ids[:cut]); hidden.append(set(ids[cut:]))
    hidden_mat = torch.zeros(args.n, cfg['vocab_size'], dtype=torch.bool)
    for r, h in enumerate(hidden): hidden_mat[r, list(h)] = True
    configs = []
    for T in [0.0, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5]:
        configs.append((f'T={T} k=20', dict(temperature=T, top_k=20, top_p=None)))
    for k in [3, 5, 10, 40, None]:
        configs.append((f'T=0.7 k={k}', dict(temperature=0.7, top_k=k, top_p=None)))
    for p in [0.5, 0.8, 0.9, 0.95]:
        configs.append((f'T=0.7 p={p}', dict(temperature=0.7, top_k=None, top_p=p)))
        configs.append((f'T=0.7 k=20 p={p}', dict(temperature=0.7, top_k=20, top_p=p)))
    results = {}
    for name, kw in configs:
        t0 = time.time()
        gen = gen_batch(model, prompts, cfg, **kw)
        tp = int((gen & hidden_mat).sum()); fp = int((gen & ~hidden_mat).sum()); fn = int(hidden_mat.sum()) - tp
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1); f1 = 2 * P * R / max(P + R, 1e-9)
        res = dict(f1=round(f1, 4), precision=round(P, 4), recall=round(R, 4),
                   mean_added=round(float(gen.sum(1).float().mean()), 2), seconds=round(time.time() - t0, 1))
        results[name] = {**kw, **res}
        print(f"{name:18s} F1={f1:.4f} P={P:.3f} R={R:.3f} added={res['mean_added']} ({res['seconds']}s)", flush=True)
    base = results['T=0.0 k=20']['f1']
    for r in results.values(): r['f1_vs_greedy_pct'] = round(100 * r['f1'] / base, 1) if base else None
    Path('runs').mkdir(exist_ok=True)
    Path('runs/gpt_sampling_sweep.json').write_text(json.dumps(results, indent=1))
    print('saved runs/gpt_sampling_sweep.json')

if __name__ == '__main__':
    main()
