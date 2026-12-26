"""Danbooru Tag Generator for the deploy package (ONNX, CPU-friendly).

Autoregressive tiny transformer over tag tokens: prompt with seed tags,
generate more tags until EOS. Temperature / top-k / top-p sampling.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Curated blacklist groups: typing the group name OR any member tag blocks
# the whole cluster. Candidates are filtered to the artifact's vocab at
# runtime, so broad lists are safe (non-existent tags are ignored).
BLACKLIST_GROUPS: dict[str, list[str]] = {
    "naruto": [
        "naruto", "naruto_(series)", "naruto_(character)", "naruto_shippuuden",
        "boruto:_naruto_next_generations", "uzumaki_naruto", "uchiha_sasuke",
        "haruno_sakura", "hatake_kakashi", "hyuuga_hinata", "yamanaka_ino",
        "jiraiya", "orochimaru", "tsunade_(naruto)", "gaara", "uchiha_itachi",
        "uzumaki_kushina", "namikaze_minato", "pain_(naruto)", "akatsuki",
        "konohagakure_symbol", "byakugan",
    ],
    "censored": [
        "censored", "mosaic", "mosaic_censoring", "mosaic_censor", "censoring",
        "bar_censor", "censor_bar", "sensor_bar", "hair_censor",
        "out-of-frame_censoring",
    ],
}

# Default blacklist shipped to the UI. Entries not in the artifact vocab
# (e.g. quality/rating meta tags, which this vocab excludes) are no-ops.
DEFAULT_BLACKLIST: list[str] = [
    "worst_quality", "low_quality", "blurry", "jpeg_artifacts", "sepia",
    "censored", "guro", "scat", "furry",
    "rating:explicit", "rating:questionable",
]


def _normalize_tag(term) -> str:
    return str(term).strip().lower().replace(" ", "_")


def expand_blacklist(terms, vocab) -> tuple[set[str], list[str]]:
    """Resolve user blacklist terms to concrete vocab tags.

    A term expands to its whole group if it is a group name or a member of
    a group; otherwise it blocks itself if present in vocab.
    Returns (blocked_tags, group_names_hit).
    """
    vocab_tags = set(vocab.keys()) if isinstance(vocab, dict) else set(vocab)
    member_to_group = {}
    for gname, members in BLACKLIST_GROUPS.items():
        for m in members:
            member_to_group[m] = gname
    blocked: set[str] = set()
    groups_hit: list[str] = []
    for raw in terms or []:
        term = _normalize_tag(raw)
        if not term:
            continue
        gname = term if term in BLACKLIST_GROUPS else member_to_group.get(term)
        if gname:
            if gname not in groups_hit:
                groups_hit.append(gname)
            blocked.update(m for m in BLACKLIST_GROUPS[gname] if m in vocab_tags)
        elif term in vocab_tags:
            blocked.add(term)
    return blocked, groups_hit


class DanbooruTagGenerator:
    def __init__(self, session, vocab, eos, pad, bos, meta=None, model_dir=None, emb_n=None):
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
        # Powers embedding-graph floodfill blacklist expansion.
        self._emb_n = emb_n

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
            emb_n = None  # floodfill unavailable; curated blacklist still works
        return cls(session, vocab, eos, pad, bos, meta=meta, model_dir=d, emb_n=emb_n)

    def floodfill_expand(self, terms, threshold=0.55, hops=2):
        """Expand blacklist terms via bounded BFS on the embedding graph.

        From each seed term present in vocab, repeatedly add tags whose
        cosine similarity to any frontier tag is >= threshold, up to `hops`
        rounds. Returns (blocked_tags, info). Blocked set includes seeds.
        """
        if self._emb_n is None:
            return set(), {"available": False}
        seed_ids = {self.vocab[t] for t in (_normalize_tag(x) for x in (terms or ())) if t in self.vocab}
        visited = set(seed_ids)
        frontier = list(seed_ids)
        for _ in range(max(1, int(hops or 1))):
            if not frontier:
                break
            sims = self._emb_n[frontier] @ self._emb_n.T
            cand = np.where((sims >= float(threshold)).any(axis=0))[0].tolist()
            frontier = [int(c) for c in cand if int(c) not in visited]
            visited.update(frontier)
        blocked = {self.id2tag[i] for i in visited if i in self.id2tag}
        info = {"available": True, "threshold": float(threshold), "hops": int(hops or 1),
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
