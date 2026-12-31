"""Build a small train set that keeps the full set's tag distribution but protects rare tags.

    python tools/build_mini_trainset.py --size 150000 --min-per-tag 20

Every tag first gets --min-per-tag images (or all it has, if fewer), rarest tags
first; random images fill the rest. --min-per-tag 0 is a plain random sample.
Prints how the result compares with the full set and with a random sample.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

def pick(X, size, floor, rng):
    """Row indices: `floor` images per tag, rarest tag first, then random fill."""
    n = X.shape[0]; total = np.asarray(X.sum(0)).ravel(); by_tag = X.tocsc()
    chosen = np.zeros(n, dtype=bool); have = np.zeros(X.shape[1])
    for t in np.argsort(total):
        need = int(min(floor, total[t]) - have[t])
        if need <= 0: continue
        rows = by_tag.indices[by_tag.indptr[t]:by_tag.indptr[t+1]]
        new = rng.choice(rows[~chosen[rows]], size=need, replace=False)
        chosen[new] = True; have += np.asarray(X[new].sum(0)).ravel()
    forced = int(chosen.sum())
    if forced > size: raise SystemExit(f'--min-per-tag {floor} alone needs {forced:,} images; raise --size or lower it')
    chosen[rng.choice(np.where(~chosen)[0], size=size - forced, replace=False)] = True
    return np.where(chosen)[0], forced

def describe(name, X, rows):
    full = np.asarray(X.sum(0)).ravel(); c = np.asarray(X[rows].sum(0)).ravel()
    f, g = full / X.shape[0], c / len(rows); common = f >= 0.01
    print(f'{name:12s} images={len(rows):,} tags/image={c.sum()/len(rows):.1f} (full {full.sum()/X.shape[0]:.1f}) | '
          f'images per tag: min={c.min():.0f} p5={np.percentile(c, 5):.0f} median={np.median(c):.0f} | tags with <20: {(c < 20).sum():,} | '
          f'common tags, median frequency error {100*np.median(np.abs(g/f-1)[common]):.1f}%')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='data/danbooru2025_train.parquet'); ap.add_argument('--out', default=None)
    ap.add_argument('--size', type=int, default=150_000); ap.add_argument('--min-per-tag', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    from train_tag_generator import load_flat
    vocab = json.loads(Path('data/tag_to_id.json').read_text())
    flat, offs, n = load_flat(args.src, vocab)
    if args.size >= n: raise SystemExit(f'--size must be below {n:,}')
    X = sp.csr_matrix((np.ones(len(flat), np.float32), flat, offs), shape=(n, len(vocab)))
    rows, forced = pick(X, args.size, args.min_per_tag, np.random.default_rng(args.seed))
    describe('random', X, np.random.default_rng(args.seed).choice(n, args.size, replace=False))
    describe('mini', X, rows); print(f'images added for rare tags: {forced:,}')
    out = Path(args.out or f'data/danbooru2025_mini{args.size // 1000}k_train.parquet')
    if out.exists(): raise SystemExit(f'{out} already exists; pass --out or delete it first')
    pq.write_table(pq.read_table(args.src).take(pa.array(rows)), out, compression='zstd')
    print(f'wrote {out}')

if __name__ == '__main__':
    main()
