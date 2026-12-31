"""Train DanbooruTagGenerator on the full train tag sets (shuffle augmentation).

    python tools/train_tag_generator.py                          # 3 epochs, d384x6
    python tools/train_tag_generator.py --limit-train 4000 --epochs 1 --eval-n 200  # smoke

Options that did not help: --loss set (score every remaining tag, not just the one
the shuffle picked) together with --sched cosine, 5 epochs, lost to the published
model: val NLL 4.991 vs 4.966 on 4,000 sets, F1 tied or slightly worse. The two
were not tested separately.

Eval each epoch: held-out NLL on fixed shuffles, plus batched greedy generation
on val sets (10%/50% revealed), F1 against hidden tags.
Checkpoints in models/danbooru_tag_generator/.
"""
import argparse, json, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from src.tag_generator import DanbooruTagGenerator, count_params

def load_flat(parquet, vocab, limit=0):
    sets = pq.read_table(parquet, columns=['tags']).column('tags').to_pylist()
    if limit: sets = sets[:limit]
    offs = [0]; flat = []
    for s in sets:
        ids = [vocab[t] for t in s if t in vocab]
        flat.extend(ids); offs.append(len(flat))
    return np.array(flat, dtype=np.int32), np.array(offs, dtype=np.int64), len(sets)

class TagDataset(Dataset):
    def __init__(self, flat, offs, n, eos, bos, max_len):
        self.flat, self.offs, self.n = flat, offs, n
        self.eos, self.bos, self.max_len, self.epoch = eos, bos, max_len, 0
    def __len__(self): return self.n
    def __getitem__(self, i):
        rng = np.random.default_rng(1000003 * (self.epoch + 1) + i)
        ids = self.flat[self.offs[i]:self.offs[i+1]]
        if len(ids) > self.max_len:
            ids = rng.choice(ids, size=self.max_len, replace=False)
        toks = np.concatenate([[self.bos], ids.astype(np.int64), [self.eos]])
        rng.shuffle(toks[1:-1])
        return torch.tensor(toks[:-1]), torch.tensor(toks[1:])

def collate(batch, pad_id):
    mx = max(len(x) for x, _ in batch)
    xs = torch.full((len(batch), mx), pad_id, dtype=torch.long)
    ys = torch.full((len(batch), mx), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        xs[i, :len(x)] = x; ys[i, :len(y)] = y
    return xs, ys

class LengthGroupedBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, seed=42):
        self.lengths, self.bs, self.seed, self.epoch = lengths, batch_size, seed, 0
    def __len__(self): return math.ceil(len(self.lengths) / self.bs)
    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        perm = rng.permutation(len(self.lengths))
        batches = []
        for s in range(0, len(perm), 8192):
            chunk = perm[s:s+8192]
            chunk = chunk[np.argsort(-self.lengths[chunk])]
            batches += [chunk[i:i+self.bs] for i in range(0, len(chunk), self.bs)]
        rng.shuffle(batches)
        return iter(batches)

def set_loss_sum(logits, y):
    """Summed set-target NLL and token count. y: tags..., EOS, then -100 padding."""
    B, T = y.shape
    valid = y != -100
    pos = torch.arange(T, device=y.device)
    is_tag = pos[None] < valid.sum(1, keepdim=True) - 1     # valid minus the EOS
    logp = logits.float().log_softmax(-1)
    lp = logp.gather(2, y.clamp(min=0)[:, None].expand(B, T, T))    # [b, t, j] = log p(y_j | prefix t)
    m = (pos[None] >= pos[:, None])[None] & is_tag[:, None]         # tags not in the prefix yet
    m = m | (torch.eye(T, dtype=torch.bool, device=y.device)[None] & (valid & ~is_tag)[:, None])  # EOS
    per_pos = -(lp * m).sum(-1) / m.sum(-1).clamp(min=1)
    return (per_pos * valid).sum(), valid.sum()

def loss_fn(logits, y, kind):
    if kind == 'set':
        tot, n = set_loss_sum(logits, y)
        return tot / n
    return F.cross_entropy(logits.view(-1, logits.shape[-1]).float(), y.view(-1), ignore_index=-100)

@torch.no_grad()
def val_nll(model, flat, offs, rows, eos, bos, pad, max_len, device, batch=128):
    """Nats/token on fixed shuffles: comparable across epochs, runs and loss kinds."""
    model.eval()
    ds = TagDataset(flat, offs, len(offs) - 1, eos, bos, max_len)
    ds.epoch = 10**6    # one fixed shuffle per set
    rows = np.asarray(rows)[np.argsort(-np.diff(offs)[rows], kind='stable')]
    tot, n = 0.0, 0
    for s in range(0, len(rows), batch):
        x, y = collate([ds[int(i)] for i in rows[s:s+batch]], pad)
        x, y = x.to(device), y.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = model(x)
        a, b = set_loss_sum(logits, y); tot += a.item(); n += b.item()
    return tot / n

@torch.no_grad()
def gen_eval(model, val_flat, val_offs, val_n, vocab_size, eos, bos, pad, reveal, n, device, max_new=60, batch=128):
    model.eval()
    rng = np.random.default_rng(0)
    sel = rng.choice(val_n, size=min(n, val_n), replace=False)
    tp = fp = fn = added = 0
    for s0 in range(0, len(sel), batch):
        rows = sel[s0:s0+batch]; B = len(rows)
        prompts, hiddens = [], []
        rngm = np.random.default_rng(123)
        for r in rows:
            ids = val_flat[val_offs[r]:val_offs[r+1]].astype(np.int64).copy()
            rngm.shuffle(ids)
            cut = min(len(ids) - 1, max(1, int(round(len(ids) * reveal)))) if len(ids) > 1 else 1
            prompts.append(np.concatenate([[bos], ids[:cut]])); hiddens.append(set(ids[cut:].tolist()))
        L = max(len(p) for p in prompts)
        x = torch.full((B, L), pad, dtype=torch.long)
        valid = torch.zeros((B, L), dtype=torch.bool)
        for i, p in enumerate(prompts):
            x[i, L-len(p):] = torch.tensor(p); valid[i, L-len(p):] = True
        x, valid = x.to(device), valid.to(device)
        present = torch.zeros((B, vocab_size), dtype=torch.bool, device=device)
        for i, p in enumerate(prompts): present[i, p] = True
        done = torch.zeros(B, dtype=torch.bool, device=device)
        gen = [[] for _ in range(B)]
        for _ in range(max_new):
            T = x.shape[1]
            causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
            mask = causal[None, None] & valid[:, None, None, :]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
                logits = model(x, attn_mask=mask)[:, -1]
            pick = logits.float().masked_fill(present, -torch.inf).argmax(-1)    # no repeats, as in deploy
            present[torch.arange(B, device=device), pick] = True
            present[:, eos] = False
            for i in range(B):
                if not done[i].item():
                    if int(pick[i]) == eos: done[i] = True
                    else: gen[i].append(int(pick[i]))
            if done.all(): break
            x = torch.cat([x, pick[:, None]], dim=1)
            valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=device)], dim=1)
        for i in range(B):
            g = set(gen[i]); tp += len(g & hiddens[i]); fp += len(g - hiddens[i]); fn += len(hiddens[i] - g); added += len(g)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(f1_hidden=round(2 * p * r / max(p + r, 1e-9), 4), precision=round(p, 4),
                recall=round(r, 4), mean_added=round(added / len(sel), 2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--d-model', type=int, default=384)
    ap.add_argument('--layers', type=int, default=6); ap.add_argument('--heads', type=int, default=6)
    ap.add_argument('--ff', type=int, default=1024); ap.add_argument('--max-len', type=int, default=128)
    ap.add_argument('--limit-train', type=int, default=0); ap.add_argument('--eval-n', type=int, default=2000)
    ap.add_argument('--out', default='models/danbooru_tag_generator'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--init-from', default=None, help='checkpoint to resume weights from')
    ap.add_argument('--tagger-emb', default=None, help='tagger ONNX with head.tag_queries to PCA-init embeddings')
    ap.add_argument('--start-epoch', type=int, default=0, help='epoch offset for save names/augmentation')
    ap.add_argument('--loss', choices=['sampled', 'set'], default='sampled')
    ap.add_argument('--sched', choices=['hold', 'cosine'], default='hold', help='hold: constant LR, linear decay over the last 20%%')
    ap.add_argument('--val-nll-n', type=int, default=5000)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    EOS, PAD, BOS = len(vocab), len(vocab) + 1, len(vocab) + 2
    V = len(vocab) + 3
    print('loading train sets...', flush=True)
    flat, offs, ntr = load_flat('data/danbooru2025_train.parquet', vocab, args.limit_train)
    vflat, voffs, nval = load_flat('data/danbooru2025_val.parquet', vocab)
    print(f'train={ntr:,} val={nval:,} tokens={len(flat)/1e6:.1f}M', flush=True)
    ds = TagDataset(flat, offs, ntr, EOS, BOS, args.max_len)
    lengths = np.diff(offs)
    sampler = LengthGroupedBatchSampler(lengths, args.batch, args.seed)
    dl = DataLoader(ds, batch_sampler=sampler, collate_fn=lambda b: collate(b, PAD), num_workers=0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DanbooruTagGenerator(V, d=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff, pad_id=PAD).to(dev)
    if args.tagger_emb:
        if args.tagger_emb.endswith('.pt'):
            _ck = torch.load(args.tagger_emb, map_location='cpu', weights_only=True, mmap=True)
            _W = (_ck.get('model_ema') or _ck['model'])['head.tag_queries'].numpy().astype(np.float32)
            assert _ck.get('tag_to_id') in (None, vocab), 'tagger vocab order mismatch'
            del _ck
        else:
            import onnx
            from onnx import numpy_helper
            _om = onnx.load(args.tagger_emb)
            _init = next(i for i in _om.graph.initializer if i.name == 'head.tag_queries')
            _W = numpy_helper.to_array(_init).astype(np.float32)
            del _om
        assert _W.shape[0] == len(vocab), (_W.shape, len(vocab))
        _X = _W - _W.mean(0, keepdims=True)
        _cov = _X.T @ _X / len(_X)
        _evals, _evecs = np.linalg.eigh(_cov)
        _comps = _evecs[:, ::-1][:, :args.d_model]
        _proj = (_X @ _comps).astype(np.float32)
        _proj *= 0.02 / max(float(_proj.std()), 1e-8)
        with torch.no_grad():
            model.emb.weight[:len(vocab)] = torch.tensor(_proj)
        print(f'tagger embedding init: {_W.shape} -> PCA {args.d_model}d, explained_var_top={float(_evals[::-1][:args.d_model].sum()/_evals.sum()):.3f}', flush=True)
        del _W, _X, _cov, _proj
    if args.init_from:
        _ck = torch.load(args.init_from, map_location='cpu', weights_only=False)
        model.load_state_dict(_ck['state_dict'])
        print(f'init weights from {args.init_from} (epoch {_ck.get("epoch")})', flush=True)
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
        if args.sched == 'cosine':
            return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(total_steps - warm, 1))))
        if step < decay_start: return 1.0
        return 1.0 - 0.9 * (step - decay_start) / max(total_steps - decay_start, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    cfg = dict(vocab_size=V, d=args.d_model, layers=args.layers, heads=args.heads, ff=args.ff,
               eos=EOS, pad=PAD, bos=BOS, args=vars(args))
    step = 0; win = []
    nll_rows = np.arange(min(args.val_nll_n, nval))
    for ep in range(args.epochs):
        ds.epoch = args.start_epoch + ep; sampler.epoch = args.start_epoch + ep
        model.train(); t0 = time.time(); tot_loss, nb = 0.0, 0
        opt.zero_grad()
        for i, (x, y) in enumerate(dl):
            x, y = x.to(dev), y.to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                logits = model(x)
            loss = loss_fn(logits, y, args.loss)
            (loss / args.grad_accum).backward()
            li = loss.item(); tot_loss += li; nb += 1; win.append(li)
            if (i + 1) % args.grad_accum == 0 or i == len(dl) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 200 == 0:
                    print(f'ep{ep+1} step{step}/{total_steps} loss={np.mean(win):.4f} lr={sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s', flush=True); win = []
        print(f'epoch {ep+1} done loss={tot_loss/max(nb,1):.4f} ({time.time()-t0:.0f}s)', flush=True)
        torch.cuda.empty_cache()
        ck_pre = dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, config=cfg, epoch=ep + 1, metrics={})
        torch.save(ck_pre, f'{args.out}/epoch{args.start_epoch+ep+1}.pt')
        print(f'  saved pre-eval checkpoint {args.out}/epoch{args.start_epoch+ep+1}.pt', flush=True)
        metrics = dict(val_nll=round(val_nll(model, vflat, voffs, nll_rows, EOS, BOS, PAD, args.max_len, dev), 4))
        print(f'  val nll={metrics["val_nll"]}', flush=True)
        for reveal in (0.1, 0.5):
            metrics[str(reveal)] = gen_eval(model, vflat, voffs, nval, V, EOS, BOS, PAD, reveal, args.eval_n, dev)
            print(f'  val reveal={reveal}: {metrics[str(reveal)]}', flush=True)
        ck = dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, config=cfg, epoch=ep + 1, metrics=metrics)
        torch.save(ck, f'{args.out}/epoch{args.start_epoch+ep+1}.pt'); torch.save(ck, f'{args.out}/last.pt')
        print(f'  saved {args.out}/epoch{args.start_epoch+ep+1}.pt', flush=True)

if __name__ == '__main__':
    main()
