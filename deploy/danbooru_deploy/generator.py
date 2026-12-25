"""Danbooru Tag Generator for the deploy package (ONNX, CPU-friendly).

Autoregressive tiny transformer over tag tokens: prompt with seed tags,
generate more tags until EOS. Temperature / top-k / top-p sampling.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class DanbooruTagGenerator:
    def __init__(self, session, vocab, eos, pad, bos, meta=None, model_dir=None):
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
        return cls(session, vocab, eos, pad, bos, meta=meta, model_dir=d)

    def _logits(self, seq_ids):
        x = np.array([seq_ids], dtype=np.int64)
        return self.session.run([self._out], {self._inp: x})[0][0, -1]

    def next_topk(self, seed_tags, k=20):
        seq = [self.bos] + [self.vocab[t] for t in seed_tags if t in self.vocab]
        logits = self._logits(seq).astype(np.float64)
        logits -= logits.max()
        probs = np.exp(logits); probs /= probs.sum()
        for t in seed_tags:
            if t in self.vocab:
                probs[self.vocab[t]] = 0.0
        probs[self.eos] = 0.0
        idx = np.argpartition(-probs, k - 1)[:k] if k > 1 else np.array([int(np.argmax(probs))])
        idx = idx[np.argsort(-probs[idx])]
        return [(self.id2tag[int(i)], float(probs[i])) for i in idx]

    def generate(self, seed_tags, temperature=0.7, top_k=10, top_p=None,
                 max_new=40, seed=None):
        rng = np.random.default_rng(seed)
        seq = [self.bos] + [self.vocab[t] for t in seed_tags if t in self.vocab]
        chosen = set(seq[1:])
        out = []
        for _ in range(max_new):
            logits = self._logits(seq)
            if temperature == 0:
                masked = logits.copy().astype(np.float64)
                for j in chosen:
                    masked[j] = -np.inf
                pick = int(np.argmax(masked))
            else:
                z = logits.astype(np.float64) / float(temperature)
                z -= z.max(); probs = np.exp(z)
                for j in chosen:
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
        return out
