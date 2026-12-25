"""Export Danbooru Tag Generator checkpoint to ONNX for the deploy package.

    python tools/export_tag_generator.py [--ckpt models/danbooru_tag_generator/epoch1.pt]

Writes models/danbooru_tag_generator/{model.onnx, vocab.json, meta.json}
and verifies ONNX logits match PyTorch at several sequence lengths.
"""
import argparse, json, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import torch
from src.tag_generator import DanbooruTagGenerator

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='models/danbooru_tag_generator/epoch1.pt')
ap.add_argument('--out', default='models/danbooru_tag_generator')
ap.add_argument('--half', action='store_true', help='export native fp16 weights')
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
cfg = ck['config']
model = DanbooruTagGenerator(cfg['vocab_size'], d=cfg['d'], layers=cfg['layers'],
                             heads=cfg['heads'], ff=cfg['ff'], pad_id=cfg['pad'])
model.load_state_dict(ck['state_dict']); model.eval()
if args.half: model = model.half()
out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
onnx_path = str(out_dir / 'model.onnx')
dummy = torch.randint(0, 1000, (1, 9))
torch.onnx.export(
    model, dummy, onnx_path, input_names=['input_ids'], output_names=['logits'],
    dynamic_axes={'input_ids': {0: 'batch', 1: 'seq'}, 'logits': {0: 'batch', 1: 'seq'}},
    opset_version=17, dynamo=False)
shutil.copy('data/tag_to_id.json', out_dir / 'vocab.json')
meta = dict(format='onnx', vocab_size=cfg['vocab_size'], eos=cfg['eos'], pad=cfg['pad'],
            bos=cfg['bos'], checkpoint=args.ckpt, epoch=ck.get('epoch'), metrics=ck.get('metrics'))
(out_dir / 'meta.json').write_text(json.dumps(meta, indent=1))
print(f'exported {onnx_path} ({Path(onnx_path).stat().st_size/1e6:.1f} MB)')

# verify parity at multiple lengths
import onnxruntime as ort
sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
for T in (3, 17, 64):
    x = torch.randint(0, cfg['vocab_size'], (2, T))
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(['logits'], {'input_ids': x.numpy().astype(np.int64)})[0]
    print(f'T={T} max|diff|={np.abs(ref-got).max():.2e}')
# quick generation parity smoke (greedy, both backends)
seed = [cfg['bos'], 0, 3]
for name, fn in [('torch', lambda x: model(torch.tensor([x]))[0, -1].argmax().item())]:
    seq = list(seed); out = []
    for _ in range(15):
        nxt = fn(seq)
        if nxt == cfg['eos']: break
        out.append(nxt); seq.append(nxt)
    print(name, out)
seq = list(seed); out = []
for _ in range(15):
    nxt = int(sess.run(['logits'], {'input_ids': np.array([seq], dtype=np.int64)})[0][0, -1].argmax())
    if nxt == cfg['eos']: break
    out.append(nxt); seq.append(nxt)
print('onnx ', out)
