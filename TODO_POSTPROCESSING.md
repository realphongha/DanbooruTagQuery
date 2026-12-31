# TODO: tag post-processing

Optional steps on the tagger's output. None of them needs tagger training. All are off by default, so
rollback is not enabling them. Training plans are in [TODO_TRAINING.md](TODO_TRAINING.md).

| | `clean` | `merge` |
|---|---|---|
| Problem | Two tags contradict each other | One tag already implies the other |
| Example | `large_breasts` + `huge_breasts` | `huge_breasts` + `breasts` |
| Rule shape | Group of alternatives: pick one | One-way link: child -> parent |
| Signal in the data | Rarely together (low lift) | Child almost never without parent |
| Rule source | Mined, sorted by Claude, reviewed by hand | Danbooru's official implications |
| Uses scores | Yes, the highest score wins | No |
| Depends on the image | Yes, solo only, with exceptions | No |
| File | `clean_groups.json` | `merge_implications.json` |
| Effect on F1 | Should improve it | Lowers it, so display only |

Order: rerank (if used) -> `clean` -> `merge`. Merging first would hide `breasts` because of a
`huge_breasts` that `clean` then removes.

Suggested build order: `merge` first (rules already exist, no logits needed), then `clean`, then reranking.

## 1. `clean`: drop tags that conflict

On images predicted `solo`, keep only the highest-scoring tag in each "pick one" group:

```json
{"breast_size": {"tags": ["flat_chest", "small_breasts", "medium_breasts", "large_breasts", "huge_breasts"]},
 "hair_colour": {"tags": ["black_hair", "blonde_hair", "..."], "unless": ["multicolored_hair", "two-tone_hair"]}}
```

1. [ ] Mine candidate pairs from solo train images: `lift = observed / expected co-occurrence`, low = suspicious.
       First look (572,509 images, expected >= 20): 72,932 pairs have lift < 0.1. Many are not
       contradictions (`blonde_hair` / `ganyu_(genshin_impact)`), and `large_breasts` / `huge_breasts` is
       at 0.12, so do not trust a cutoff alone.
2. [ ] Keep pairs the tagger really outputs together on val (needs saved val logits).
3. [ ] Turn those into ~10 groups with `unless` exceptions, following
       [Building the rule files with AI agents](#building-the-rule-files-with-ai-agents).
4. [ ] Measure on val: precision, recall, macro F1, and how often the dropped tag was the wrong one.
       Drop any group that is wrong more often than right.
5. [ ] Leave images with several people alone: `large_breasts` / `huge_breasts` has lift 0.57 with `2girls`.
       That is the job of the SetMLM reranking below.

## 2. `merge`: fold tags already implied by another tag

`huge_breasts` implies `breasts`, `serafuku` implies `school_uniform`, `cat_ears` implies `animal_ears`.
Show only the specific tag. About 9 of 39 tags per train image are implied by another one
(9,954 pairs with `P(parent given child) >= 0.99`, before adding very common parents such as `breasts`).

1. [ ] Build the child -> parent map from Danbooru's official tag implications. Use co-occurrence only as a
       cross-check: it also finds pairs that are merely correlated (`metroid` / `samus_aran`).
2. [ ] Keep character -> series pairs in a separate switch; people often want both tags.
3. [ ] **Display and captions only.** Ground truth contains the parents, so merged output scores worse on
       recall and F1. Never merge before `src.evaluate`, and do not merge the training vocabulary.
4. [ ] Separate idea to test, which can help scores: raise each parent to at least its child's score
       (`p(breasts) = max(p(breasts), p(huge_breasts))`). Compare mAP and F1 with and without it.

## Building the rule files with AI agents

Scripts count, agents judge, scripts check, a person approves. Never ask an agent to read all 11k tags or
to invent rules from memory: give it a short list with numbers, and make it return data.

### `clean_groups.json`

1. [ ] **Script: shortlist.** Pairs with low lift in solo images that the tagger also outputs together on
       val. Remove any pair linked by a Danbooru implication. Attach both train counts, the lift, and how
       often the tagger outputs both. Cluster pairs into candidate groups of up to ~20 tags.
2. [ ] **Agent: judge**, one candidate group per request, using this prompt:
   ```text
   These Danbooru tags rarely appear together on images of ONE character.
   Decide which are true alternatives: at most one can be correct for the same character.
   Low co-occurrence is not proof. Not alternatives: a character and a hair colour, two outfits that
   could be combined, tags that are only rare together. Use the Danbooru wiki text provided.
   If unsure, say "unsure"; do not guess. Use only tags from the list.

   Tags: {tag, count, wiki excerpt}   Pairs: {a, b, lift, times the tagger outputs both}

   Return JSON only:
   {"groups": [{"name": "...", "tags": ["..."], "unless": ["..."], "reason": "..."}],
    "not_alternatives": [["a", "b", "reason"]], "unsure": [["a", "b", "reason"]]}
   ```
   `unless` lists tags that make two answers valid, such as `multicolored_hair`.
3. [ ] **Second agent: review**, in a fresh session that sees the proposed groups but not the first
       agent's reasons. Ask it for a real single-character image that would break each group. Anything the
       two disagree on goes to a person.
4. [ ] **Script: check.** Reject the file if a tag is not in `tag_to_id.json`, a tag is in two groups, or a
       group contains an implication pair. For each group, report how many solo train images break it, with
       `unless` applied. Look at the most common breaking pairs: they show a wrong tag or a missing `unless`.
5. [ ] **Person: approve** each group, starting with the ones that change the most val images.
6. [ ] **Script: measure** on val, as in section 1. This decides what ships, not the agents.

Test the prompt first on ~20 pairs with known answers, half of them traps (`blonde_hair` /
`ganyu_(genshin_impact)`, `school_uniform` / `playboy_bunny`). If it falls for the traps, fix the prompt.

### `merge_implications.json`

Mostly no agent needed:

1. [ ] **Script:** download active implications from Danbooru (`/tag_implications.json`), keep pairs where
       both tags are in the vocabulary, add indirect links (A -> B -> C), and fail on cycles.
2. [ ] **Script:** split out character -> series pairs using `tag_category.json`.
3. [ ] **Script:** list official pairs where `P(parent given child) < 0.95` in train. They may be newer than
       the dataset, or the parent may be missing from old posts.
4. [ ] **Agent, then person:** review only that list, and choose keep or drop with a reason.

Do not add implications the agent suggests; high co-occurrence is not implication.

### For both

- Save the prompt, model name, date and input numbers next to the result, so it can be rebuilt.
- Commit the JSON and review its diff like code. The app only reads the JSON and never calls an AI.
- After a vocabulary change, rerun the scripts and send agents only the new or changed pairs.

## 3. Experiment: rerank tagger scores with a tag-set model

No tagger training needed. Goal: stop pairs like `large_breasts` + `huge_breasts` on one girl, while
allowing them when the other tags support it (`2girls`).

In train, `large_breasts` appears in 6.6% of `1girl` images that have `huge_breasts`, but in 25.9% of
such `2girls` images. It is a tendency, not a rule: 4,772 `1girl` images have both.

**Why the earlier attempts struggled** (`demo_*_dedup.py`, `eval_naturalness_tagger.py`):

- They rank tags by `log P(tag | rest)`, which is low for rare tags as well as contradictory ones.
- They cut the tagger's scores to a yes/no at 0.2 first, so a 0.95 tag is as easy to delete as a 0.21 one.
- They load `epoch1.pt`, not the published 5-epoch generator.

**Evidence for the first point:** one conflicting tag was added to each of 600 solo `1girl` val sets, and
each score had to rank it worst (published generator; chance is 3%). No images or tagger scores involved.

| Score | Breast size | Hair colour | Eye colour | Girl count | All |
|---|---|---|---|---|---|
| `log P(tag given rest)` | 58% | 73% | 75% | 99% | 76% |
| `log P(tag given rest) - log P(tag)` | 67% | 89% | 87% | 99% | **86%** |

**Method to try:** keep the tagger's score and add only what the other tags contribute:

```
new_logit(t) = tagger_logit(t) + lambda * ( logit P(t | context) - logit P(t) )
```

- `context`: the image's other tags the tagger is confident about (e.g. p >= 0.5), never `t` itself.
- `P(t)`: the tag's frequency in train.
- `P(t | context)`: use **SetMLM** (`tools/train_setmlm.py`). It outputs one probability per tag, like the
  tagger. The generator outputs "which tag comes next", where all tags compete with each other and EOS.
- Only rescore uncertain tags (e.g. 0.05 < p < 0.9): fast, and confident tags stay safe.

**Steps**

1. [ ] Save tagger logits for val once, so the rest needs no images.
2. [ ] Split val in half. Tune `lambda` (0 to 1) and the thresholds on one half only.
3. [ ] On the other half, compare with `lambda=0`: mAP, macro F1, micro F1, and F1 on just the images
       where two tags of one group (breast size, hair colour, ...) both pass the threshold. Few images
       change, so overall F1 alone can hide the effect.
4. [ ] Compare with the simple rule: on solo images, keep only the highest-scoring tag of each group.
5. [ ] Keep it only if conflict F1 improves and macro F1 does not drop. **Rollback:** `lambda=0`.

**If this is not enough:** the set models learned from clean tags but here they read noisy predictions.
Fine-tune SetMLM on tagger outputs, using images the tagger was not trained on.
