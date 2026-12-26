"""Naturalness scoring (#5): per-set mean log-prob under DanbooruTagGenerator_15M.

Score(tag set) = mean over R random shuffles of [mean logprob of each tag
token given BOS + preceding tags in that shuffle]. Sets the model finds
unlikely (incoherent combos, junk tags) score low. EOS logprob reported
separately. Compares train / val / after2024-test samples.

Usage: python tools/score_naturalness.py [--n 3000] [--shuffles 4] [--max-len 96]
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from src.tag_generator import DanbooruTagGenerator

ART = Path("models/DanbooruTagGenerator_15M")
CKPT = Path("models/danbooru_tag_generator_taggerinit/epoch5.pt")
SPLITS = {
    "train": "data/danbooru2025_train.parquet",
    "val": "data/danbooru2025_val.parquet",
    "test_after2024": "data/danbooru_after2024_testset.parquet",
}


def load_model(device):
    vocab = json.loads((ART / "vocab.json").read_text(encoding="utf-8"))
    meta = json.loads((ART / "meta.json").read_text(encoding="utf-8"))
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = ck["config"]
    m = DanbooruTagGenerator(vocab_size=cfg["vocab_size"], d=cfg["d"], layers=cfg["layers"],
                             heads=cfg["heads"], ff=cfg["ff"], pad_id=meta["pad"])
    m.load_state_dict(ck["state_dict"])
    m.to(device).eval()
    return m, vocab, meta


@torch.no_grad()
def score_sets(model, sets_ids, meta, shuffles, max_len, device, batch=256):
    """sets_ids: list[list[int]]. Returns (mean_tag_logprob[n], eos_logprob[n])."""
    bos, eos, pad = meta["bos"], meta["eos"], meta["pad"]
    rng = np.random.default_rng(1234)
    seqs = []  # (set_idx, tokens incl BOS..EOS) per shuffle
    for si, ids in enumerate(sets_ids):
        ids = list(ids)
        if len(ids) > max_len:
            ids = rng.choice(ids, size=max_len, replace=False).tolist()
        for _ in range(shuffles):
            perm = rng.permutation(ids) if ids else ids
            seqs.append((si, [bos] + [int(x) for x in perm] + [eos]))
    tag_lp = np.zeros(len(sets_ids)); tag_n = np.zeros(len(sets_ids))
    eos_lp = np.zeros(len(sets_ids)); eos_n = np.zeros(len(sets_ids))
    for s in range(0, len(seqs), batch):
        chunk = seqs[s:s + batch]
        mx = max(len(t) for _, t in chunk)
        xs = torch.full((len(chunk), mx - 1), pad, dtype=torch.long)
        ys = torch.full((len(chunk), mx - 1), -100, dtype=torch.long)
        for i, (_, t) in enumerate(chunk):
            xs[i, :len(t) - 1] = torch.tensor(t[:-1])
            ys[i, :len(t) - 1] = torch.tensor(t[1:])
        logits = model(xs.to(device))
        lp = F.log_softmax(logits.float(), dim=-1)
        tok_lp = lp.gather(-1, ys.clamp(min=0).to(device).unsqueeze(-1)).squeeze(-1).cpu().numpy()
        ys_np = ys.numpy()
        for i, (si, t) in enumerate(chunk):
            row_lp, row_y = tok_lp[i], ys_np[i]
            is_eos = row_y == eos
            is_tag = (row_y != -100) & (~is_eos)
            tag_lp[si] += row_lp[is_tag].sum(); tag_n[si] += is_tag.sum()
            eos_lp[si] += row_lp[is_eos].sum(); eos_n[si] += is_eos.sum()
    return tag_lp / np.maximum(tag_n, 1), eos_lp / np.maximum(eos_n, 1)


def stats(x):
    qs = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()),
            "p5": float(qs[0]), "p25": float(qs[1]), "median": float(qs[2]),
            "p75": float(qs[3]), "p95": float(qs[4]), "min": float(x.min()), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--shuffles", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab, meta = load_model(device)
    id2tag = {i: t for t, i in vocab.items()}
    rng = np.random.default_rng(42)
    out = {"args": vars(args), "splits": {}}
    for name, path in SPLITS.items():
        if args.only and name != args.only:
            continue
        t0 = time.time()
        sets = pq.read_table(path, columns=["tags"]).column("tags").to_pylist()
        n_all = len(sets)
        idx = rng.choice(n_all, size=min(args.n, n_all), replace=False) if name != "test_after2024" else np.arange(n_all)
        sample = [sets[i] for i in idx]
        sets_ids = [[vocab[t] for t in s if t in vocab] for s in sample]
        lens = np.array([len(x) for x in sets_ids])
        tag_score, eos_score = score_sets(model, sets_ids, meta, args.shuffles, args.max_len, device)
        out["splits"][name] = {"sampled_from": n_all, "n_scored": int(len(sample)),
                               "len_mean": float(lens.mean()), "len_median": float(np.median(lens)),
                               "tag_logprob": stats(tag_score), "eos_logprob": stats(eos_score)}
        print(f"\n== {name} (n={len(sample)} from {n_all}, {time.time()-t0:.0f}s) ==")
        print(f"  set len: mean {lens.mean():.1f} median {np.median(lens):.0f}")
        st = out["splits"][name]["tag_logprob"]
        print(f"  tag logprob/set: mean {st['mean']:.3f} std {st['std']:.3f} median {st['median']:.3f} p5 {st['p5']:.3f} p95 {st['p95']:.3f}")
        print(f"  EOS logprob/set: mean {out['splits'][name]['eos_logprob']['mean']:.3f}")
        order = np.argsort(tag_score)
        for label, inds in [("lowest", order[:3]), ("highest", order[-3:][::-1])]:
            for j in inds:
                tags = sample[j][:18]
                print(f"  {label} {tag_score[j]:.2f} ({len(sample[j])} tags): {', '.join(tags)}")
        np.savez(f"runs/naturalness_{name}.npz", tag_score=tag_score, eos_score=eos_score,
                 lens=lens, idx=idx)
    Path("runs/naturalness_scores.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwrote runs/naturalness_scores.json + per-split npz")


if __name__ == "__main__":
    main()
