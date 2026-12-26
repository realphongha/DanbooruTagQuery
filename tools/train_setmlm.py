"""SetMLM: permutation-invariant multilabel tag imputation (BERT-sign-corrected).

Encode only the VISIBLE tags (bidirectional, no positional encoding, [CLS]
prepended), pool at CLS, predict hidden tags as multilabel sigmoid over the
vocab via tied embeddings. No MASK slots, so no slot collapse.

    python tools/train_setmlm.py --epochs 3 \
        --tagger-emb models/dtq_dinov3l16_448x448_ep13_bestmAP.pt
"""
import argparse, json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from src.tag_generator import Block, RMSNorm, count_params


class SetMLM(nn.Module):
    def __init__(self, ntags, d=384, layers=6, heads=6, ff=1024, pad_id=None, cls_id=None):
        super().__init__()
        self.ntags, self.d, self.pad_id, self.cls_id = ntags, d, pad_id, cls_id
        self.emb = nn.Embedding(ntags + 2, d, padding_idx=pad_id)  # + CLS, PAD rows
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                nn.init.zeros_(m.weight[m.padding_idx])

    def forward(self, x):
        valid = (x != self.pad_id)
        attn_mask = valid[:, None, None, :]
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, attn_mask=attn_mask)
        h_cls = self.norm(h[:, 0])                      # [B, d]
        return F.linear(h_cls, self.emb.weight[:self.ntags])  # [B, ntags]


def load_flat(parquet, vocab, limit=0):
    sets = pq.read_table(parquet, columns=['tags']).column('tags').to_pylist()
    if limit:
        sets = sets[:limit]
    offs = [0]; flat = []
    for s in sets:
        ids = [vocab[t] for t in s if t in vocab]
        flat.extend(ids); offs.append(len(flat))
    return np.array(flat, dtype=np.int32), np.array(offs, dtype=np.int64), len(sets)


class VisibleDataset(Dataset):
    def __init__(self, flat, offs, n, cls_id, max_len):
        self.flat, self.offs, self.n = flat, offs, n
        self.cls_id, self.max_len, self.epoch = cls_id, max_len, 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(3000007 * (self.epoch + 1) + i)
        ids = self.flat[self.offs[i]:self.offs[i + 1]].astype(np.int64).copy()
        if len(ids) > self.max_len:
            ids = rng.choice(ids, size=self.max_len, replace=False)
        rng.shuffle(ids)
        n = len(ids)
        if n < 2:
            return torch.tensor([self.cls_id]), []
        ratio = rng.uniform(0.1, 0.9)          # visible fraction
        k = int(np.clip(round(ratio * n), 1, n - 1))
        vis, hid = ids[:k], ids[k:]
        x = np.concatenate([[self.cls_id], vis])
        return torch.tensor(x), hid.tolist()


def collate(batch, pad_id, ntags):
    mx = max(len(x) for x, _ in batch)
    xs = torch.full((len(batch), mx), pad_id, dtype=torch.long)
    ys = torch.zeros((len(batch), ntags), dtype=torch.float32)
    for i, (x, hid) in enumerate(batch):
        xs[i, :len(x)] = x
        if hid:
            ys[i, hid] = 1.0
    return xs, ys


class LengthGroupedBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, seed=42):
        self.lengths, self.bs, self.seed, self.epoch = lengths, batch_size, seed, 0

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        perm = rng.permutation(len(self.lengths))
        batches = []
        for s in range(0, len(perm), 8192):
            chunk = perm[s:s + 8192]
            chunk = chunk[np.argsort(-self.lengths[chunk])]
            batches += [chunk[i:i + self.bs] for i in range(0, len(chunk), self.bs)]
        rng.shuffle(batches)
        return iter(batches)


@torch.no_grad()
def ml_eval(model, vflat, voffs, nval, ntags, cls_id, pad_id, reveal, n, device, batch=256, seed=11):
    rng = np.random.default_rng(seed)
    sel = rng.choice(nval, size=min(n, nval), replace=False)
    seqs, hiddens = [], []
    for i in sel:
        ids = vflat[voffs[i]:voffs[i + 1]].astype(np.int64)
        if len(ids) > 128:
            ids = rng.choice(ids, size=128, replace=False)
        ids = ids[rng.permutation(len(ids))]
        k = max(1, int(round(reveal * len(ids)))) if len(ids) > 1 else 0
        seqs.append(np.concatenate([[cls_id], ids[:k]]) if len(ids) else np.array([cls_id]))
        hiddens.append(set(ids[k:].tolist()))
    probs_all = []
    for s in range(0, len(seqs), batch):
        chunk = seqs[s:s + batch]
        mx = max(len(x) for x in chunk)
        xs = torch.full((len(chunk), mx), pad_id, dtype=torch.long)
        for i, x in enumerate(chunk):
            xs[i, :len(x)] = torch.tensor(x)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(device == 'cuda')):
            logits = model(xs.to(device))
        probs_all.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(probs_all) if probs_all else np.zeros((0, ntags))
    out = {}
    for thr in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        tp = fp = fn = added = 0
        for i in range(len(sel)):
            pred = set(np.where(probs[i] > thr)[0].tolist())
            vis = set(seqs[i][1:].tolist())
            pred -= vis
            tp += len(pred & hiddens[i]); fp += len(pred - hiddens[i]); fn += len(hiddens[i] - pred); added += len(pred)
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        out[f"thr{thr}"] = dict(f1_hidden=round(2 * p * r / max(p + r, 1e-9), 4), precision=round(p, 4),
                                recall=round(r, 4), mean_added=round(added / max(len(sel), 1), 2))
    # top-k-by-hidden-count (uses count info; compare with care)
    tp = fp = fn = 0
    for i in range(len(sel)):
        nh = len(hiddens[i])
        if nh == 0:
            continue
        top = np.argpartition(-probs[i], nh)[:nh]
        pred = set(top.tolist()) - set(seqs[i][1:].tolist())
        tp += len(pred & hiddens[i]); fp += len(pred - hiddens[i]); fn += len(hiddens[i] - pred)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    out["topk_count"] = dict(f1_hidden=round(2 * p * r / max(p + r, 1e-9), 4), precision=round(p, 4), recall=round(r, 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--d-model', type=int, default=384)
    ap.add_argument('--layers', type=int, default=6); ap.add_argument('--heads', type=int, default=6)
    ap.add_argument('--ff', type=int, default=1024); ap.add_argument('--max-len', type=int, default=128)
    ap.add_argument('--limit-train', type=int, default=0); ap.add_argument('--eval-n', type=int, default=2000)
    ap.add_argument('--pos-weight', type=float, default=30.0)
    ap.add_argument('--out', default='models/setmlm_15m'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tagger-emb', default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    NT = len(vocab)
    CLS, PAD = NT, NT + 1
    print('loading train sets...', flush=True)
    flat, offs, ntr = load_flat('data/danbooru2025_train.parquet', vocab, args.limit_train)
    vflat, voffs, nval = load_flat('data/danbooru2025_val.parquet', vocab)
    print(f'train={ntr:,} val={nval:,} tokens={len(flat)/1e6:.1f}M', flush=True)
    ds = VisibleDataset(flat, offs, ntr, CLS, args.max_len)
    lengths = np.diff(offs)
    sampler = LengthGroupedBatchSampler(lengths, args.batch, args.seed)
    dl = DataLoader(ds, batch_sampler=sampler,
                    collate_fn=lambda b: collate(b, PAD, NT), num_workers=0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SetMLM(NT, d=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff,
                   pad_id=PAD, cls_id=CLS).to(dev)
    if args.tagger_emb:
        _ck = torch.load(args.tagger_emb, map_location='cpu', weights_only=True, mmap=True)
        _W = (_ck.get('model_ema') or _ck['model'])['head.tag_queries'].numpy().astype(np.float32)
        _X = _W - _W.mean(0, keepdims=True)
        _cov = _X.T @ _X / len(_X)
        _evals, _evecs = np.linalg.eigh(_cov)
        _comps = _evecs[:, ::-1][:, :args.d_model]
        _proj = (_X @ _comps).astype(np.float32)
        _proj *= 0.02 / max(float(_proj.std()), 1e-8)
        with torch.no_grad():
            model.emb.weight[:NT] = torch.tensor(_proj)
        print(f'tagger embedding init: {_W.shape} -> PCA {args.d_model}d, explained={float(_evals[::-1][:args.d_model].sum()/_evals.sum()):.3f}', flush=True)
        del _ck, _W, _X, _cov, _proj
    print(f'params={count_params(model)/1e6:.2f}M device={dev}', flush=True)
    decay, nodecay = [], []
    for name, p in model.named_parameters():
        (nodecay if p.ndim < 2 or 'emb' in name else decay).append(p)
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=nodecay, weight_decay=0.0)],
                            lr=args.lr, betas=(0.9, 0.95))
    total_steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    warm = max(50, int(0.03 * total_steps)); decay_start = total_steps - int(0.2 * total_steps)
    def lr_at(step):
        if step < warm: return step / warm
        if step < decay_start: return 1.0
        return 1.0 - 0.9 * (step - decay_start) / max(total_steps - decay_start, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    cfg = dict(ntags=NT, d=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff,
               cls=CLS, pad=PAD, args=vars(args))
    pw = torch.tensor([args.pos_weight], device=dev)
    step = 0
    for ep in range(args.epochs):
        ds.epoch = ep; sampler.epoch = ep
        model.train(); t0 = time.time(); tot_loss, nb = 0.0, 0
        opt.zero_grad()
        for i, (x, y) in enumerate(dl):
            x, y = x.to(dev), y.to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw)
            (loss / args.grad_accum).backward()
            tot_loss += loss.item(); nb += 1
            if (i + 1) % args.grad_accum == 0 or i == len(dl) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 200 == 0:
                    print(f'ep{ep+1} step{step}/{total_steps} loss={tot_loss/nb:.4f} lr={sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s', flush=True)
        print(f'epoch {ep+1} done loss={tot_loss/max(nb,1):.4f} ({time.time()-t0:.0f}s)', flush=True)
        torch.cuda.empty_cache()
        metrics = {}
        model.eval()
        for reveal in (0.1, 0.5):
            metrics[str(reveal)] = ml_eval(model, vflat, voffs, nval, NT, CLS, PAD, reveal, args.eval_n, dev)
            print(f'  val reveal={reveal}: {metrics[str(reveal)]}', flush=True)
        ck = dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, config=cfg, epoch=ep + 1, metrics=metrics)
        torch.save(ck, f'{args.out}/epoch{ep+1}.pt'); torch.save(ck, f'{args.out}/last.pt')
        print(f'  saved {args.out}/epoch{ep+1}.pt', flush=True)


if __name__ == '__main__':
    main()
