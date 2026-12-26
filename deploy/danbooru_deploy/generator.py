"""Danbooru Tag Generator for the deploy package (ONNX, CPU-friendly).

Autoregressive tiny transformer over tag tokens: prompt with seed tags,
generate more tags until EOS. Temperature / top-k / top-p sampling.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


# Default blacklist shipped to the UI. Entries not in the artifact vocab
# (e.g. quality/rating meta tags, which this vocab excludes) are no-ops.
DEFAULT_BLACKLIST: list[str] = [
    "chromatic_aberration", "artistic_error", "sepia",
    "bad_anatomy", "bad_proportions", "bad_perspective", "bad_hands",
    "bad_feet", "bad_leg", "extra_ears",
    "censored", "guro", "scat", "furry",
]


def _normalize_tag(term) -> str:
    return str(term).strip().lower().replace(" ", "_")



class DanbooruTagGenerator:
    def __init__(self, session, vocab, eos, pad, bos, meta=None, model_dir=None, emb_n=None,
                 nbr_idx=None, nbr_sim=None):
        self.session = session
        self.vocab = vocab
        self.id2tag = {i: t for t, i in vocab.items()}
        self.eos, self.pad, self.bos = eos, pad, bos
        self._inp = session.get_inputs()[0].name
        self._out = session.get_outputs()[0].name
        self.meta = dict(meta or {})
        self.model_dir = Path(model_dir) if model_dir else None
        self.variant = self.model_dir.name if self.model_dir else None
        # Sampling presets ship with the artifact (meta.json "inference" block)
        # so they can be retuned without a code change.
        inference = self.meta.get("inference", {}) or {}
        self.presets: dict = inference.get("presets", {}) or {}
        self.default_preset = inference.get("default") or next(iter(self.presets), None)
        self.default_params = inference.get("defaults", {}) or {}
        # Stats from the most recent generate() call with blocking active.
        self.last_blocked_stats: dict = {"per_tag": {}, "seed_removed": []}
        # L2-normalized tied embeddings (rows in token-id order), if loaded.
        # Powers embedding-graph floodfill (BFS) blacklist expansion.
        self._emb_n = emb_n
        # Precomputed top-K neighbour index (shipped in the artifact as
        # neighbors.npz): rows in token-id order, sims descending. Preferred
        # over _emb_n — no onnx parse at load, ~3MB RAM instead of ~18MB.
        self._nbr_idx = nbr_idx
        self._nbr_sim = nbr_sim

    @classmethod
    def load(cls, model_dir, use_cuda=False):
        import onnxruntime as ort
        d = Path(model_dir)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(d / "model.onnx"), providers=providers)
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        eos = int(meta.get("eos", len(vocab)))
        pad = int(meta.get("pad", len(vocab) + 1))
        bos = int(meta.get("bos", len(vocab) + 2))
        emb_n = None
        nbr_idx = nbr_sim = None
        _nbr_path = d / "neighbors.npz"
        if _nbr_path.exists():
            try:
                _z = np.load(_nbr_path)
                nbr_idx, nbr_sim = _z["indices"], _z["sims"]
            except Exception:
                nbr_idx = nbr_sim = None
        if nbr_idx is None:
            try:
                import onnx as _onnx
                _m = _onnx.load(str(d / "model.onnx"), load_external_data=False)
                for _t in _m.graph.initializer:
                    if len(_t.dims) == 2 and _t.dims[0] >= len(vocab) and _t.dims[1] == 384:
                        _arr = _onnx.numpy_helper.to_array(_t).astype(np.float32)
                        _rows = _arr[:len(vocab)]  # token ids 0..len(vocab)-1 are tags
                        emb_n = _rows / np.maximum(np.linalg.norm(_rows, axis=1, keepdims=True), 1e-9)
                        break
            except Exception:
                emb_n = None  # floodfill unavailable; exact blacklist still works
        return cls(session, vocab, eos, pad, bos, meta=meta, model_dir=d, emb_n=emb_n,
                   nbr_idx=nbr_idx, nbr_sim=nbr_sim)

    def floodfill_expand(self, terms, threshold=0.60, hops=2, edge_topk=15):
        """Expand blacklist terms via bounded BFS on the embedding graph.

        Per seed term (present in vocab), BFS up to `hops` rounds; an edge
        from a frontier tag to a candidate counts only if the candidate is
        among the frontier tag's `edge_topk` nearest neighbours AND cosine
        >= threshold. The top-k constraint keeps the fill from percolating
        into the giant component. Returns (blocked_tags, info); the set
        includes the seed tags themselves.
        """
        if self._emb_n is None and self._nbr_idx is None:
            return set(), {"available": False}
        thr = float(threshold)
        visited: set[int] = set()
        seed_ids: set[int] = set()
        for raw in terms or ():
            t = _normalize_tag(raw)
            if t not in self.vocab:
                continue
            seed = self.vocab[t]
            seed_ids.add(seed)
            seen = {seed}
            frontier = [seed]
            for _ in range(max(1, int(hops or 1))):
                new_frontier = []
                for f in frontier:
                    if self._nbr_idx is not None:
                        pairs = zip(self._nbr_idx[f][:edge_topk].tolist(),
                                    self._nbr_sim[f][:edge_topk].tolist())
                    else:
                        sims = self._emb_n[f] @ self._emb_n.T
                        sims[f] = -2.0
                        cand = np.argpartition(-sims, edge_topk)[:edge_topk]
                        pairs = [(int(c), float(sims[c])) for c in cand.tolist()]
                    for c, s in pairs:
                        if s >= thr and c not in seen:
                            seen.add(c)
                            new_frontier.append(int(c))
                frontier = new_frontier
                if not frontier:
                    break
            visited |= seen
        blocked = {self.id2tag[i] for i in visited if i in self.id2tag}
        info = {"available": True, "threshold": thr, "hops": int(hops or 1),
                "edge_topk": int(edge_topk),
                "seeds": [self.id2tag[i] for i in sorted(seed_ids)], "size": len(blocked)}
        return blocked, info

    def _logits(self, seq_ids):
        x = np.array([seq_ids], dtype=np.int64)
        return self.session.run([self._out], {self._inp: x})[0][0, -1]

    def next_topk(self, seed_tags, k=20, blocked_tags=()):
        blocked_ids = {self.vocab[t] for t in blocked_tags if t in self.vocab}
        eff_seed = [t for t in seed_tags if t not in blocked_tags]
        seq = [self.bos] + [self.vocab[t] for t in eff_seed if t in self.vocab]
        logits = self._logits(seq).astype(np.float64)
        logits -= logits.max()
        probs = np.exp(logits); probs /= probs.sum()
        for t in eff_seed:
            if t in self.vocab:
                probs[self.vocab[t]] = 0.0
        for j in blocked_ids:
            probs[j] = 0.0
        probs[self.eos] = 0.0
        idx = np.argpartition(-probs, k - 1)[:k] if k > 1 else np.array([int(np.argmax(probs))])
        idx = idx[np.argsort(-probs[idx])]
        return [(self.id2tag[int(i)], float(probs[i])) for i in idx]

    def generate(self, seed_tags, temperature=0.7, top_k=10, top_p=None,
                 max_new=40, seed=None, blocked_tags=()):
        rng = np.random.default_rng(seed)
        blocked = {t for t in (blocked_tags or ()) if t in self.vocab}
        blocked_ids = {self.vocab[t] for t in blocked} - {self.eos, self.bos, self.pad}
        seed_removed = [t for t in seed_tags if t in blocked]
        eff_seed = [t for t in seed_tags if t not in blocked]
        blocked_stats: dict[str, float] = {}
        seq = [self.bos] + [self.vocab[t] for t in eff_seed if t in self.vocab]
        chosen = set(seq[1:])
        out = []
        for _ in range(max_new):
            logits = self._logits(seq)
            if temperature == 0:
                masked = logits.copy().astype(np.float64)
                for j in chosen:
                    masked[j] = -np.inf
                if blocked_ids:
                    zz = masked - masked.max()
                    pp = np.exp(zz); pp /= pp.sum()
                    for j in blocked_ids:
                        blocked_stats[self.id2tag[j]] = blocked_stats.get(self.id2tag[j], 0.0) + float(pp[j])
                for j in blocked_ids:
                    masked[j] = -np.inf
                pick = int(np.argmax(masked))
            else:
                z = logits.astype(np.float64) / float(temperature)
                z -= z.max(); probs = np.exp(z)
                for j in chosen:
                    probs[j] = 0.0
                if blocked_ids:
                    tot = probs.sum()
                    if tot > 0:
                        for j in blocked_ids:
                            blocked_stats[self.id2tag[j]] = blocked_stats.get(self.id2tag[j], 0.0) + float(probs[j] / tot)
                    for j in blocked_ids:
                        probs[j] = 0.0
                if top_k:
                    kth = np.partition(probs, -int(top_k))[-int(top_k)]
                    probs = np.where(probs >= kth, probs, 0.0)
                probs = probs / probs.sum()
                if top_p is not None and top_p < 1.0:
                    order = np.argsort(-probs)
                    cum = np.cumsum(probs[order])
                    keep = cum - probs[order] < top_p
                    mask = np.zeros_like(probs, dtype=bool); mask[order[keep]] = True
                    probs = np.where(mask, probs, 0.0); probs /= probs.sum()
                pick = int(rng.choice(len(probs), p=probs))
            if pick == self.eos:
                break
            seq.append(pick); chosen.add(pick); out.append(self.id2tag[pick])
        self.last_blocked_stats = {"per_tag": blocked_stats, "seed_removed": seed_removed}
        return out
