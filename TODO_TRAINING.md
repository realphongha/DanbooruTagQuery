# TODO: next tagger training run (recipe v2)

Nothing here has been trained yet. The bug fixes are tested; the recipe changes are
hypotheses until step 3 says otherwise.

**Baseline to beat:** `models/dtq_dinov3l16_448x448_ep13_bestmAP.pt` (published L/16).
Never overwrite it. Its 13 epochs took about 30 h on 2 GPUs (8,344 s per epoch).

## What changed

### Bug fixes (always on)

| Fix | Before | Affects |
|---|---|---|
| EMA on every rank | Multi-GPU validation used EMA weights on rank 0 and raw weights elsewhere | val loss, mAP and `best.pt` choice in DDP runs |
| `.pt` inference | `src.infer` / `src.evaluate` crashed on `.pt` files | evaluation |
| Vocab order | `--resume` accepted reordered tags; `src.evaluate` labelled with `data/tag_to_id.json` instead of the model's map | silently wrong labels |
| Checkpoint reload | Checkpoints saved with mAP metrics could not be used for transfer or KD | transfer, KD |

DDP val losses and mAPs logged before this fix are not comparable with new ones.
Re-run `src.evaluate` on old checkpoints instead.

### Recipe switches

Defaults equal the old recipe, except `kd_loss`. Set in a config file or with `--set KEY=VALUE`.

| Field | Old | v2 | Why |
|---|---|---|---|
| `per_tag_head` | `false` | `true` | All tags share one classifier, so a query only decides *where* to look. Adds a weight and bias per tag (+11.7M params on L/16), zero-initialised, so it starts as exactly the old head. |
| `adam_eps` | `1e-8` | `1e-10` | BCE averages over 11k tags, so gradients are about as small as `eps`. In the L/16 optimizer state this shrank steps by ~12% on average in the backbone and ~78% in the head's output projection. |
| `decay_norm_bias` | `true` | `false` | No weight decay on norms, biases and tokens. Tag queries keep it (see "Query init" below). |
| `kd_loss` | `softmax` | `sigmoid` (**new default**) | Softmax ignores a constant shift of all logits, and its gradient was ~86x the BCE's in a synthetic test. Only matters with a teacher. |
| `grad_clip` | `0` | `0` | Available, off. Typical late gradient norm was 0.013, so `1.0` does nothing; start near `0.1`. |

## Plan

1. [ ] **Score the baseline** with the fixed evaluator:
   ```bash
   uv run python -m src.evaluate models/dtq_dinov3l16_448x448_ep13_bestmAP.pt --run-name l16_old --batch-size 16
   ```
2. [ ] **Ablate on S/16**, one change per run, same seed, epochs and GPU count:
   ```bash
   CFG=src/configs/config_dinov3_s16_fromscratch_litedata.py   # despite the name, uses the full parquet
   uv run python -m src.train --config $CFG --epochs 5                              # A: old recipe
   uv run python -m src.train --config $CFG --epochs 5 --set per_tag_head=true      # B
   uv run python -m src.train --config $CFG --epochs 5 --set adam_eps=1e-10         # C
   uv run python -m src.train --config $CFG --epochs 5 --set decay_norm_bias=false  # D
   ```
   Repeat A with `--set seed=43`. The A-to-A gap is the noise level: keep a switch only if it
   beats A by clearly more than that.
3. [ ] **Train L/16** with the switches that won (edit the v2 config first):
   ```bash
   uv run python -m src.train --config src/configs/config_dinov3_l16_recipe_v2_fulldata.py
   ```
   The baseline used 2 GPUs at batch 16 each: add `--batch-size 16` under `torchrun` to match.
4. [ ] **Compare** with `src.evaluate` on both checkpoints, then on the 2024 test set from
   `EVALUATION.md`. Ship only if mAP is higher on **both** and macro F1 does not drop.

## Rollback

Pick the smallest step that fixes the problem.

1. **One switch hurts:** set it back, e.g. `--set per_tag_head=false`.
2. **The whole v2 recipe loses:** train with `config_dinov3_l16_fromscratch_fulldata.py`. It uses the
   old recipe with the bug fixes. For a KD run, also add `--set kd_loss=softmax`.
3. **The new code itself is suspect:** use the code from before these changes, in a separate folder:
   ```bash
   git worktree add ../dtq-old 13392e9
   ```
4. **Deployment:** keep serving the published L/16. New code loads old checkpoints unchanged. Old code
   cannot load `per_tag_head=true` checkpoints, but their ONNX exports work with the current deploy package.

Resuming an old run keeps its old recipe, including softmax KD.

## Possible improvements

Roughly in order of expected value. Test each separately.

- [ ] **Isolate the head's contribution:** train the same S/16 with mean pooling + a linear layer (that
      head was removed in `3d102b6`). Without this run, we can't say how much of the lead over WD
      comes from the tag-query head and how much from DINOv3 and the data.
- [ ] **Query init:** tag queries start as random noise with std 1, and weight decay is what shrinks it. In the
      published L/16, leftover init noise still accounts for about 59% of the query variance (estimated from
      the LR schedule). Try std 0.02. Rollback: std 1.
- [ ] **SigLIP query init, retry:** the version removed in `3d102b6` did not help, but had problems. It padded
      to the longest tag, while SigLIP's text encoder needs `padding="max_length"`, so the embeddings were
      probably poor. It also hard-coded 384 dims, so it only fitted S/16. Compare with std 0.02 random
      queries at the same scale, so the test measures the text knowledge and not the scale.
- [ ] **Stronger head:** residual from the query + LayerNorm + MLP, then a second decoder block or
      self-attention between tags. Self-attention over 11k tags is expensive; group the queries.
- [ ] **Resolution:** training images are 360px thumbnails upscaled to 448. Try `--set image_size=352`
      (~1.6x fewer tokens), or download larger images and keep 448.
- [ ] **Missing labels:** Danbooru tags are incomplete, so some negatives are wrong. Try asymmetric loss.
- [ ] **Data:** remove near-duplicates across train and val; about 5% of val tag sets also appear
      exactly in train.
- [ ] **Regularisation:** stronger crops, drop path, layer-wise LR decay. L/16 ended at train loss
      0.0042 vs val 0.0053.
- [ ] **Validation precision:** logits are bf16 during training validation, which creates tied scores.
      Trust `src.evaluate` (fp32) for final numbers.
