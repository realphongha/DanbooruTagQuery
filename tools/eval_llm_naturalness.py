"""Zero-training dedup probe: can the Tag Generator's permutation-averaged
per-tag logprob (naturalness) detect injected tags in a set?

1. Score clean val sets -> Delta distribution (percentile anchors)
2. Corrupt sets (slot rivals + foreign), score again -> detection AUC,
   best-F1 threshold, precision/recall at clean-percentile thresholds
3. Iterative removal simulation at candidate thresholds -> restored-set F1

    python tools/eval_llm_naturalness.py [--n 4000] [--k 16]
"""
import argparse, json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from src.tag_generator import DanbooruTagGenerator

_COLORS = ['black','blonde','blue','brown','grey','gray','green','red','pink','purple','white','yellow','orange','aqua','multicolored']
_COUNT_RE = re.compile(r'^(\d+)(girl|girls|boy|boys|other|others)$')

def derive_slots(vocab):
    slots = {}
    for name, tags in {'breast_size': ['flat_chest','small_breasts','medium_breasts','large_breasts','huge_breasts'],
                       'hair_length': ['very_short_hair','short_hair','medium_hair','long_hair','very_long_hair']}.items():
        slots[name] = [vocab[t] for t in tags if t in vocab]
    for c in _COLORS:
        for suf, slot in (('_hair','hair_color'), ('_eyes','eye_color')):
            if c + suf in vocab: slots.setdefault(slot, []).append(vocab[c + suf])
    tag2slot = {}
    for t, i in vocab.items():
        m = _COUNT_RE.match(t)
        if m:
            kind = 'girl' if 'girl' in m.group(2) else 'boy' if 'boy' in m.group(2) else 'other'
            slots.setdefault(f'count_{kind}', []).append(i)
    for name, ids in slots.items():
        for i in ids: tag2slot.setdefault(i, name)
    return slots, tag2slot

def corrupt(ids, slots, tag2slot, freq_p, rng):
    present = set(ids); items = [(i, 1) for i in ids]
    my = [(tag2slot[i], slots[tag2slot[i]]) for i in present if i in tag2slot]
    rng.shuffle(my); used = set()
    for slot, pool in my:
        if slot in used: continue
        used.add(slot)
        cand = [x for x in pool if x not in present]
        if cand:
            j = int(rng.choice(cand)); present.add(j); items.append((j, 0))
        if len(used) >= 2: break
    for _ in range(int(rng.integers(2, 7))):
        j = int(rng.choice(len(freq_p), p=freq_p))
        if j not in present:
            present.add(j); items.append((j, 0))
    return items  # (tag_id, label 1=real 0=injected)

@torch.no_grad()
def compute_delta(model, sets_ids, K, bos, eos, pad, seed_base, batch=64, max_len=128):
    """sets_ids: list[list[int]]. Returns list of (ids kept, delta aligned)."""
    dev = next(model.parameters()).device
    V = model.vocab_size
    sums = np.zeros((len(sets_ids), V), dtype=np.float32)
    cnts = np.zeros((len(sets_ids), V), dtype=np.int16)
    seqs = []  # (set_idx, token list incl BOS/EOS)
    rng = np.random.default_rng(seed_base)
    kept_sets = []
    for si, ids in enumerate(sets_ids):
        ids = list(ids)
        if len(ids) > max_len:
            ids = list(rng.choice(ids, size=max_len, replace=False))
        kept_sets.append(ids)
        for _ in range(K):
            perm = ids.copy(); rng.shuffle(perm)
            seqs.append((si, [bos] + perm + [eos]))
    for s0 in range(0, len(seqs), batch):
        chunk = seqs[s0:s0+batch]
        mx = max(len(c[1]) for c in chunk)
        x = np.full((len(chunk), mx - 1), pad, dtype=np.int64)
        y = np.full((len(chunk), mx - 1), -100, dtype=np.int64)
        for i, (_, tok) in enumerate(chunk):
            x[i, :len(tok)-1] = tok[:-1]; y[i, :len(tok)-1] = tok[1:]
        xt = torch.tensor(x, device=dev); yt = torch.tensor(y, device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            logits = model(xt)
        lp = F.log_softmax(logits.float(), dim=-1)
        got = lp.gather(-1, yt.clamp(min=0)[..., None])[..., 0].cpu().numpy()
        valid = (y >= 0) & (y != eos)
        for bi, (si, tok) in enumerate(chunk):
            tg = y[bi][valid[bi]]
            np.add.at(sums[si], tg, got[bi][valid[bi]])
            np.add.at(cnts[si], tg, 1)
        del logits, lp, got
    out = []
    for si, ids in enumerate(kept_sets):
        d = sums[si, ids] / np.maximum(cnts[si, ids], 1)
        out.append(d.astype(np.float64))
    return kept_sets, out

def auc_score(pos_scores, neg_scores):
    """AUC with pos = higher score expected. rank-based Mann-Whitney."""
    allv = np.concatenate([pos_scores, neg_scores])
    r = rankdata(allv)
    rp = r[:len(pos_scores)].sum()
    return float((rp - len(pos_scores) * (len(pos_scores) + 1) / 2) / (len(pos_scores) * len(neg_scores)))

def iterative_sim(model, corr_items, tau, bos, eos, pad, K=8, max_rounds=12):
    """corr_items: list of list[(tag_id,label)] (1=real). Remove worst tag
    per round while its delta < tau. Returns micro restored-set counts."""
    cur = [[i for i, _ in items] for items in corr_items]
    lab = [{i: l for i, l in items} for items in corr_items]
    alive = list(range(len(cur)))
    for rnd in range(max_rounds):
        if not alive: break
        sub = [cur[i] for i in alive]
        kept, deltas = compute_delta(model, sub, K, bos, eos, pad, seed_base=9000 + rnd)
        # kept may truncate >128 (rare); map back by tag id
        new_alive = []
        for ai, si in enumerate(alive):
            dmap = {t: d for t, d in zip(kept[ai], deltas[ai])}
            worst_t = min(cur[si], key=lambda t: dmap.get(t, 0.0)) if cur[si] else None
            if worst_t is not None and dmap.get(worst_t, 0.0) < tau and len(cur[si]) > 1:
                cur[si].remove(worst_t); new_alive.append(si)
        alive = new_alive
    tp = fp = fn = 0
    for si, items in enumerate(corr_items):
        remain = set(cur[si])
        for t, l in items:
            if l == 1 and t in remain: tp += 1
            elif l == 1: fn += 1
            elif t in remain: fp += 1
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(restored_f1=round(2 * p * r / max(p + r, 1e-9), 4), precision=round(p, 4),
                recall=round(r, 4), false_removal_rate=round(fn / max(tp + fn, 1), 4),
                injected_remaining=fp)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=4000)
    ap.add_argument('--k', type=int, default=16); ap.add_argument('--iter-n', type=int, default=1000)
    args = ap.parse_args()
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    ck = torch.load('models/danbooru_tag_generator/epoch1.pt', map_location='cpu', weights_only=False)
    cfg = ck['config']; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad']).to(dev)
    model.load_state_dict(ck['state_dict']); model.eval()
    eos, pad, bos = cfg['eos'], cfg['pad'], cfg['bos']
    sets = pq.read_table('data/danbooru2025_val.parquet', columns=['tags']).column('tags').to_pylist()
    sel = np.random.default_rng(0).choice(len(sets), size=args.n, replace=False)
    clean_ids = [[vocab[t] for t in sets[i] if t in vocab] for i in sel]
    slots, tag2slot = derive_slots(vocab)
    from collections import Counter
    cnt = Counter(t for s in sets for t in s)
    freq = np.array([cnt.get(t, 0) for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])], dtype=np.float64)
    freq_p = np.sqrt(freq); freq_p /= freq_p.sum()
    t0 = time.time()
    kept_clean, d_clean = compute_delta(model, clean_ids, args.k, bos, eos, pad, seed_base=100)
    all_clean = np.concatenate(d_clean)
    pct = {f'p{q}': float(np.percentile(all_clean, q)) for q in (0.5, 1, 2, 5, 10)}
    print(f'clean scoring done ({time.time()-t0:.0f}s) clean delta pct: ' + ' '.join(f'{k}={v:.2f}' for k, v in pct.items()), flush=True)
    rng = np.random.default_rng(555)
    corr_items = [corrupt(ids, slots, tag2slot, freq_p, rng) for ids in clean_ids]
    kept_corr, d_corr = compute_delta(model, [[i for i, _ in items] for items in corr_items], args.k, bos, eos, pad, seed_base=200)
    d_real, d_inj = [], []
    for si, items in enumerate(corr_items):
        lab = dict(items); dmap = {t: d for t, d in zip(kept_corr[si], d_corr[si])}
        for t, d in dmap.items():
            (d_real if lab[t] == 1 else d_inj).append(d)
    d_real, d_inj = np.array(d_real), np.array(d_inj)
    auc_det = auc_score(-d_inj, -d_real)
    set_clean_mean = np.array([d.mean() for d in d_clean]); set_corr_mean = np.array([d.mean() for d in d_corr])
    auc_set = auc_score(set_clean_mean, set_corr_mean)
    print(f'injected-tag detection AUC={auc_det:.4f}  clean-vs-corrupted set AUC={auc_set:.4f}', flush=True)
    sweep = {}
    for tau in np.arange(-14, -0.9, 0.25):
        tp = int((d_inj < tau).sum()); fp = int((d_real < tau).sum()); fn = len(d_inj) - tp
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        sweep[round(float(tau), 2)] = dict(precision=round(p, 4), recall=round(r, 4),
                                           f1=round(2 * p * r / max(p + r, 1e-9), 4))
    best_tau = max(sweep, key=lambda k: sweep[k]['f1'])
    print(f'one-shot best tau={best_tau} {sweep[best_tau]}', flush=True)
    results = dict(clean_percentiles=pct, auc_detection=round(auc_det, 4), auc_set=round(auc_set, 4),
                   best_tau=best_tau, best=sweep[best_tau], sweep=sweep, iterative={})
    cand_taus = sorted({round(pct['p1'], 3), round(pct['p5'], 3), round(float(best_tau), 3)})
    for tau in cand_taus:
        r = iterative_sim(model, corr_items[:args.iter_n], tau, bos, eos, pad)
        results['iterative'][str(tau)] = r
        print(f'iterative tau={tau}: {r}', flush=True)
    Path('runs').mkdir(exist_ok=True)
    Path('runs/llm_naturalness_eval.json').write_text(json.dumps(results, indent=1))
    print('saved runs/llm_naturalness_eval.json')

if __name__ == '__main__':
    main()
