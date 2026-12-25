"""Quantization KL eval for the Danbooru Tag Generator ONNX artifact.

Builds fp16 / int8-dynamic / int4 variants of models/danbooru_tag_generator/
model.onnx, then against the fp32 reference measures on val sequences:
  - KL(ref || quant) per token (teacher-forced, shuffled tag order)
  - delta NLL on true next tokens, top-1 agreement with reference
  - greedy generation F1 (hidden tags, 10% reveal) per variant

    python tools/eval_quant_kl.py [--n 1000] [--gen-n 200]
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq

def make_variants(src, out_dir):
    out = {}
    out['f32'] = src
    try:
        from onnxconverter_common import float16
        import onnx
        m = onnx.load(src)
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
        p = str(Path(out_dir) / 'model.f16.onnx'); onnx.save(m16, p); out['fp16'] = p
    except Exception as e:
        print(f'fp16 failed: {e}', flush=True)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        p = str(Path(out_dir) / 'model.int8.onnx')
        quantize_dynamic(src, p, weight_type=QuantType.QInt8); out['int8'] = p
    except Exception as e:
        print(f'int8 failed: {e}', flush=True)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        p = str(Path(out_dir) / 'model.int4.onnx')
        quantize_dynamic(src, p, weight_type=QuantType.QInt4); out['int4'] = p
    except Exception as e:
        print(f'int4 failed: {e}', flush=True)
    return out

def load_sets(vocab, n, seed=0):
    sets = pq.read_table('data/danbooru2025_val.parquet', columns=['tags']).column('tags').to_pylist()
    sel = np.random.default_rng(seed).choice(len(sets), size=n, replace=False)
    return [[vocab[t] for t in sets[i] if t in vocab] for i in sel]

def _gather(lp, y):
    B, T = lp.shape[0], lp.shape[1]
    return lp[np.arange(B)[:, None], np.arange(T)[None, :], np.clip(y, 0, None)]

def teacher_forced(sessions, seqs, bos, eos, pad, batch=32):
    """Returns per-variant dict of KL sum, CE sum, top1 hits, token count."""
    names = list(sessions)
    agg = {n: dict(kl=0.0, ce=0.0, top1=0, ntok=0) for n in names}
    ref_ce = 0.0
    for s0 in range(0, len(seqs), batch):
        chunk = seqs[s0:s0+batch]
        mx = max(len(c) for c in chunk)
        x = np.full((len(chunk), mx - 1), pad, dtype=np.int64)
        y = np.full((len(chunk), mx - 1), -100, dtype=np.int64)
        for i, c in enumerate(chunk):
            x[i, :len(c)-1] = c[:-1]; y[i, :len(c)-1] = c[1:]
        valid = y >= 0
        logits = {}
        for n in names:
            lo = sessions[n].run(['logits'], {'input_ids': x})[0].astype(np.float32)
            logits[n] = lo
        def logp(lo):
            z = lo - lo.max(-1, keepdims=True)
            return z - np.log(np.exp(z).sum(-1, keepdims=True))
        lp_ref = logp(logits['f32'])
        p_ref = np.exp(lp_ref)
        tgt = np.where(valid, y, 0)
        ref_ce_b = -float(_gather(lp_ref, y)[valid].sum())
        ref_ce += ref_ce_b
        for n in names:
            if n == 'f32': continue
            lp = logp(logits[n])
            kl = (p_ref * (lp_ref - lp)).sum(-1)
            agg[n]['kl'] += float(kl[valid].sum())
            agg[n]['ce'] += -float(_gather(lp, y)[valid].sum())
            agg[n]['top1'] += int((logits[n].argmax(-1)[valid] == logits['f32'].argmax(-1)[valid]).sum())
            agg[n]['ntok'] += int(valid.sum())
        del logits, lp_ref, p_ref
    agg['f32'] = dict(kl=0.0, ce=ref_ce, top1=agg[names[-1]]['ntok'] if len(names) > 1 else 0, ntok=agg[names[-1]]['ntok'] if len(names) > 1 else 0)
    return agg

def make_sim_variants(src, out_dir, ckpt_path='models/danbooru_tag_generator/epoch1.pt'):
    """Fake-quant screening: quantize weights (fp16 / per-row int8 /
    group-128 int4), dequantize, export fp32 ONNX. Measures weight-noise
    KL; file sizes are fp32 but effective bits are reported separately."""
    import torch
    from src.tag_generator import DanbooruTagGenerator
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ck['config']; base = {k: v.clone() for k, v in ck['state_dict'].items()}
    def qsd(sd, scheme):
        out = {}
        for k, v in sd.items():
            if v.ndim < 2:
                out[k] = v; continue
            if scheme == 'fp16':
                out[k] = v.half().float()
            elif scheme == 'int8':
                scale = (v.abs().amax(1, keepdim=True) / 127).clamp(min=1e-8)
                out[k] = torch.round(v / scale).clamp(-127, 127) * scale
            elif scheme == 'int4':
                r, c = v.shape; g = 128
                if c % g == 0:
                    w = v.view(r, c // g, g)
                    scale = (w.abs().amax(2, keepdim=True) / 7).clamp(min=1e-8)
                    out[k] = (torch.round(w / scale).clamp(-8, 7) * scale).view(r, c)
                else:
                    scale = (v.abs().amax(1, keepdim=True) / 7).clamp(min=1e-8)
                    out[k] = torch.round(v / scale).clamp(-8, 7) * scale
        return out
    out = {'f32': src}
    for scheme in ('fp16', 'int8', 'int4'):
        m = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'], heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad'])
        m.load_state_dict(qsd(base, scheme)); m.eval()
        p = str(Path(out_dir) / f'model.{scheme}.onnx')
        torch.onnx.export(m, torch.randint(0, 1000, (1, 9)), p, input_names=['input_ids'],
                          output_names=['logits'], dynamic_axes={'input_ids': {0: 'batch', 1: 'seq'},
                          'logits': {0: 'batch', 1: 'seq'}}, opset_version=17, dynamo=False)
        out[scheme] = p
        print(f'simulated {scheme} -> {p}', flush=True)
    return out

def gen_f1(sess, test_ids, eos, bos, max_new=60):
    inp, outn = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    tp = fp = fn = added = 0
    rngm = np.random.default_rng(123)
    for ids in test_ids:
        ids = list(ids); rngm.shuffle(ids)
        cut = min(len(ids) - 1, max(1, int(round(len(ids) * 0.1)))) if len(ids) > 1 else 1
        seq = [bos] + ids[:cut]; hidden = set(ids[cut:]); gen = []
        for _ in range(max_new):
            lo = sess.run([outn], {inp: np.array([seq], dtype=np.int64)})[0][0, -1]
            lo[seq[1:]] = -np.inf
            pick = int(np.argmax(lo))
            if pick == eos: break
            gen.append(pick); seq.append(pick)
        g = set(gen); tp += len(g & hidden); fp += len(g - hidden); fn += len(hidden - g); added += len(g)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(gen_f1=round(2 * p * r / max(p + r, 1e-9), 4), precision=round(p, 4),
                recall=round(r, 4), mean_added=round(added / max(len(test_ids), 1), 2))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--gen-n', type=int, default=200)
    args = ap.parse_args()
    src = 'models/danbooru_tag_generator/model.onnx'
    Path('runs/quants').mkdir(parents=True, exist_ok=True)
    variants = make_sim_variants(src, 'runs/quants')
    meta = json.loads(Path('models/danbooru_tag_generator/meta.json').read_text())
    eos, pad, bos = meta['eos'], meta['pad'], meta['bos']
    vocab = json.loads(Path('models/danbooru_tag_generator/vocab.json').read_text())
    sessions = {}
    for name, path in variants.items():
        try:
            sessions[name] = ort.InferenceSession(path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        except Exception:
            sessions[name] = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        print(f'{name}: {Path(path).stat().st_size/1e6:.1f} MB', flush=True)
    test = load_sets(vocab, args.n)
    rng = np.random.default_rng(777)
    seqs = []
    for ids in test:
        ids = list(ids); rng.shuffle(ids)
        if len(ids) > 128: ids = ids[:128]
        seqs.append([bos] + ids + [eos])
    t0 = time.time()
    agg = teacher_forced(sessions, seqs, bos, eos, pad)
    print(f'teacher-forced done ({time.time()-t0:.0f}s) ntok={agg["f32"]["ntok"]}', flush=True)
    results = {}
    for name, path in variants.items():
        a = agg[name]; nt = max(a['ntok'], 1)
        _bits = {'f32': 32, 'fp16': 16, 'int8': 8, 'int4': 4}[name]
        res = dict(size_mb=round(Path(path).stat().st_size * _bits / 32 / 1e6, 1), effective_bits=_bits,
                   mean_kl=round(a['kl'] / nt, 5), ce=round(a['ce'] / nt, 4),
                   top1_agree=round(a['top1'] / nt, 4) if name != 'f32' else 1.0)
        if name != 'f32' and agg['f32']['ntok']:
            res['delta_ce_vs_f32'] = round(a['ce'] / nt - agg['f32']['ce'] / agg['f32']['ntok'], 5)
        res.update(gen_f1(sessions[name], test[:args.gen_n], eos, bos))
        results[name] = res
        print(f"{name:6s} KL={res['mean_kl']:.5f} dCE={res.get('delta_ce_vs_f32', 0):+.5f} top1={res['top1_agree']:.4f} genF1={res['gen_f1']:.4f} added={res['mean_added']} size={res['size_mb']}MB", flush=True)
    Path('runs').mkdir(exist_ok=True)
    Path('runs/quant_kl_eval.json').write_text(json.dumps(results, indent=1))
    print('saved runs/quant_kl_eval.json')

if __name__ == '__main__':
    main()
