"""Demo: iterative leave-one-out vs EOS dedup on handcrafted synthetic sets.
For each tag t: Delta_t = mean_k[ logP(EOS | shuffle(rest)) - logP(t | shuffle(rest)) ]
Remove worst tag while Delta > 0 (model prefers ending the set without it),
recompute, repeat. No threshold tuning."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
from src.tag_generator import DanbooruTagGenerator

def loo_eos_scores(model, ids, K, bos, eos, pad, rng):
    """ids: list[int]. Returns dict tag -> Delta (EOS minus tag logprob)."""
    dev = next(model.parameters()).device
    seqs, meta = [], []
    for t in ids:
        rest = [x for x in ids if x != t]
        for _ in range(K):
            r = rest.copy(); rng.shuffle(r)
            seqs.append([bos] + r); meta.append(t)
    scores = {t: [] for t in ids}
    with torch.no_grad():
        for s0 in range(0, len(seqs), 64):
            chunk = seqs[s0:s0+64]
            mx = max(len(c) for c in chunk)
            x = torch.full((len(chunk), mx), pad, dtype=torch.long)
            for i, c in enumerate(chunk): x[i, :len(c)] = torch.tensor(c)
            xt = x.to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                logits = model(xt)
            lens = torch.tensor([len(c) for c in chunk], device=dev)
            last = logits[torch.arange(len(chunk), device=dev), lens - 1].float()
            lp = F.log_softmax(last, dim=-1).cpu().numpy()
            for bi, t in enumerate(meta[s0:s0+64]):
                scores[t].append(float(lp[bi, eos] - lp[bi, t]))
    return {t: float(np.mean(v)) for t, v in scores.items()}

def dedup(model, tag_names, vocab, bos, eos, pad, K=8, seed=0):
    rng = np.random.default_rng(seed)
    cur = [vocab[t] for t in tag_names if t in vocab]
    removed = []
    max_remove = max(1, int(0.34 * len(cur)))
    for step in range(max_remove + 1):
        if len(cur) <= 1 or step > max_remove:
            break
        sc = loo_eos_scores(model, cur, K, bos, eos, pad, rng)
        worst = max(sc, key=sc.get)
        print(f'    scores: ' + ', '.join(f'{tag_name(cur, vocab, t)}={sc[t]:+.2f}' for t in cur))
        if sc[worst] <= 0:
            break
        print(f'    -> remove {tag_name(cur, vocab, worst)} (Delta={sc[worst]:+.2f} > 0)')
        removed.append(tag_name(cur, vocab, worst)); cur.remove(worst)
    return [tag_name(cur, vocab, t) for t in cur], removed

def tag_name(cur, vocab, tid):
    return REV[tid]

REV = {}

def main():
    global REV
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    REV = {i: t for t, i in vocab.items()}
    ck = torch.load('models/danbooru_tag_generator/epoch1.pt', map_location='cpu', weights_only=False)
    cfg = ck['config']; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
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
        tags = [t for t in tags if t in vocab]
        print(f'\n== {name}: {tags}')
        kept, removed = dedup(model, tags, vocab, cfg['bos'], cfg['eos'], cfg['pad'])
        print(f'  KEPT:    {kept}')
        print(f'  REMOVED: {removed}')

if __name__ == '__main__':
    main()
