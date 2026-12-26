"""Embedding-distance graph analysis for DanbooruTagGenerator_15M."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx

ART = Path("models/DanbooruTagGenerator_15M")
vocab = json.loads((ART / "vocab.json").read_text(encoding="utf-8"))
id2tag = {i: t for t, i in vocab.items()}
NTAGS = len(vocab)

m = onnx.load(str(ART / "model.onnx"), load_external_data=False)
emb = None
for t in m.graph.initializer:
    if list(t.dims) == [11427, 384]:
        emb = onnx.numpy_helper.to_array(t).astype(np.float32)
        break
assert emb is not None
E = emb[:NTAGS]
En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
print(f"embeddings {E.shape}, tags {NTAGS}")

lines = []
def out(s=""):
    print(s)
    lines.append(s)

def topk_neighbors(tag, k=15):
    if tag not in vocab:
        return None
    sims = (En[vocab[tag]:vocab[tag] + 1] @ En.T)[0]
    idx = np.argpartition(-sims, k + 1)[:k + 1]
    idx = idx[np.argsort(-sims[idx])]
    return [(id2tag[int(i)], float(sims[i])) for i in idx if id2tag[int(i)] != tag][:k]

out("## Nearest neighbours (exact cosine, tied embeddings)")
for q in ["naruto", "uzumaki_naruto", "hyuuga_hinata", "censored", "mosaic",
          "1girl", "blonde_hair", "school_uniform"]:
    nb = topk_neighbors(q)
    if nb is None:
        out(f"\n### {q}: NOT IN VOCAB")
        continue
    out(f"\n### {q}")
    for t, s in nb:
        out(f"  {s:.3f}  {t}")

def threshold_edges(thr):
    ei, ej = [], []
    B = 512
    for s0 in range(0, NTAGS, B):
        sims = En[s0:s0 + B] @ En.T
        ii, jj = np.where(sims >= thr)
        for a, b in zip(ii.tolist(), jj.tolist()):
            i = s0 + a
            if b > i:
                ei.append(i); ej.append(b)
    return np.array(ei, dtype=np.int64), np.array(ej, dtype=np.int64)

class DSU:
    def __init__(self, n):
        self.p = list(range(n)); self.r = [0] * n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.r[ra] < self.r[rb]: ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]: self.r[ra] += 1

for thr in (0.7, 0.6, 0.5, 0.4):
    ei, ej = threshold_edges(thr)
    dsu = DSU(NTAGS)
    for a, b in zip(ei.tolist(), ej.tolist()):
        dsu.union(a, b)
    roots = Counter(dsu.find(i) for i in range(NTAGS))
    sizes = sorted(roots.values(), reverse=True)
    deg = np.zeros(NTAGS, dtype=np.int64)
    np.add.at(deg, ei, 1); np.add.at(deg, ej, 1)
    out(f"\n## Threshold cosine >= {thr}")
    out(f"edges: {len(ei)}  components: {len(sizes)}  singletons: {sum(1 for s in sizes if s == 1)}")
    out(f"largest components: {sizes[:8]}")
    out(f"component size>=5: {sum(1 for s in sizes if s >= 5)}, size>=2: {sum(1 for s in sizes if s >= 2)}")
    out(f"degree: max={deg.max()} mean={deg.mean():.2f} median={int(np.median(deg))} nodes_with_0={int((deg==0).sum())}")
    out("top hubs (degree):")
    for i in np.argsort(-deg)[:15]:
        out(f"  deg {int(deg[i]):4d}  {id2tag[int(i)]} (component size {sizes and roots[dsu.find(int(i))]})")
    for q in ("naruto", "censored", "mosaic"):
        if q in vocab:
            qi = vocab[q]
            out(f"  query {q}: degree {int(deg[qi])}, component size {roots[dsu.find(qi)]}")

Path("runs/embedding_graph.md").write_text("\n".join(lines), encoding="utf-8")
print("\nwrote runs/embedding_graph.md")
